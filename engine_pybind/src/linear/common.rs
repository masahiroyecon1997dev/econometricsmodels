//! `linear`系統（OLS/WLS等）で共有するユーティリティ。
//!
//! `.claude/rules/rust-style.md`「ファイル・ディレクトリ構成」: 系統内で共有するロジックは
//! `<系統>/common.rs`に置く。`LeastSquaresError`のエラー変換等をOLSとWLSで共有する
//! （`docs/spec/wls-spec.md`「エラー型」）。
//!
//! `LeastSquaresError`はOLS単体ではなくWLSも含む`linear`系統共通のエラー型で、`engine`側の
//! `engine::linear::common::LeastSquaresError`に定義されている。
//!
//! `LeastSquaresError`は`engine::shared::error::ErrorInfo`を実装しており、`code`・`params`
//! （`Common`バリアントの`CommonError`も、nonlinear系統の`MleError`と同じ`report()`の経路）は
//! `engine`側の`report()`が決める。ここでは`crate::shared::errors::to_pyerr`に渡すだけで、
//! バリアントごとの分岐は持たない。

use engine::linear::common::LeastSquaresError;
use engine::linear::diagnostics::InterceptColumn;
use engine::linear::ols::CovType as EngineCovType;
use engine::shared::error::{ClusterSetting, CommonError};
use engine::shared::error_catalog::{ErrorCode, ParamValue};
use engine::shared::kernel::HacKernel;
use polars::prelude::DataFrame;
use pyo3::{Bound, Py, PyAny, PyErr, PyResult};

use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    extract_optional_cluster_groups, extract_prediction_x_columns, extract_time_order_ranks,
    select_model_x_columns,
};
use crate::shared::errors::{to_pyerr, user_error};
use crate::shared::hac_kernel::parse_kernel;
use crate::shared::option_values::parse_choice;
use crate::shared::validation::{reject_unused_option, require_cluster};

/// 事後診断（Breusch-Godfrey・RESET・Durbin-Watson）に渡す、元のモデルの切片列。切片なしのモデルは`Absent`、
/// OLSの定数列は全て1（`Ones`）、WLSは変換後のモデルの切片列`sqrt(w)`（`Values`。`sqrt_weights`は重みを
/// 使うモデルだけ`Some`）。
pub(crate) fn intercept_column(
    has_intercept: bool,
    sqrt_weights: Option<&[f64]>,
) -> InterceptColumn<'_> {
    match (has_intercept, sqrt_weights) {
        (false, _) => InterceptColumn::Absent,
        (true, None) => InterceptColumn::Ones,
        (true, Some(sqrt_weights)) => InterceptColumn::Values(sqrt_weights),
    }
}

/// `engine::linear::common::LeastSquaresError`をPython例外に変換する。
///
/// `LeastSquaresError`（`engine`クレート）と`PyErr`（`pyo3`クレート）はどちらもこのクレートの
/// 外で定義された型のため、orphan rule（`impl`の対象は自クレート内で定義された
/// トレイトか型のどちらかを含む必要がある）により`impl From<LeastSquaresError> for PyErr`は
/// 書けない。関数として実装し、呼び出し側で`.map_err(least_squares_error_to_pyerr)?`する。
///
/// 対応表は`docs/spec/ols-spec.md`「engine/engine_pybind間のデータ受け渡し・エラー変換」参照。
pub(crate) fn least_squares_error_to_pyerr(err: LeastSquaresError) -> PyErr {
    to_pyerr(&err)
}

/// `cov_type`の種類。列名や`hac_bandwidth`を持たない、文字列だけから決まる値。
///
/// `cov_type`の検査は、DataFrameを見ない順に3つに分ける
/// （`docs/guide/validation.md`「Order in which errors are reported」）。
///
/// - 値: [`parse_cov_kind`]が文字列を`CovKind`にする（未知の値は`ValidationError`）
/// - 組合せ: [`check_cov_options`]が`cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time`と`CovKind`の矛盾
///   （使われないオプションの指定、必須の`hac_time`の欠落）を検査する
/// - 列: [`resolve_cov_type`]が列を抽出して`engine`の`CovType`にする
///
/// 呼び出し側は、他のオプションの値の検査をすべて終えてから「組合せ」を、ロール構造・
/// `y`/`x`の列の検査を終えてから「列」を呼ぶ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CovKind {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Hac,
    Cluster,
}

impl CovKind {
    /// `*Result.cov_type`に格納する正規形の名前。
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Classical => "classical",
            Self::Hc0 => "hc0",
            Self::Hc1 => "hc1",
            Self::Hc2 => "hc2",
            Self::Hc3 => "hc3",
            Self::Hac => "hac",
            Self::Cluster => "cluster",
        }
    }
}

/// `cov_type`文字列（大文字小文字を区別しない）を[`CovKind`]にする。DataFrameは見ない。
///
/// 受け付ける綴りは正規形の大文字小文字違いだけで、別名は無い。
///
/// # Errors
/// 既知の値のいずれでもない場合は`ValidationError`。
pub(crate) fn parse_cov_kind(cov_type: &str) -> PyResult<CovKind> {
    parse_choice(
        "cov_type",
        cov_type,
        &[
            ("classical", CovKind::Classical),
            ("hc0", CovKind::Hc0),
            ("hc1", CovKind::Hc1),
            ("hc2", CovKind::Hc2),
            ("hc3", CovKind::Hc3),
            ("hac", CovKind::Hac),
            ("cluster", CovKind::Cluster),
        ],
    )
}

/// `*Options`のHACの指定。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HacArgs<'a> {
    /// `hac_bandwidth`
    pub(crate) bandwidth: Option<f64>,
    /// `hac_kernel`
    pub(crate) kernel: Option<&'a str>,
    /// `hac_time`
    pub(crate) time: Option<&'a str>,
}

/// 非整数の`hac_bandwidth`を、整数値だけを受けるカーネル（`HacKernel::accepts_bandwidth`）に指定して
/// いないことを検査する。DataFrameは見ない。値の範囲は観測数が要るので`engine`が検査する。
///
/// # Errors
/// 非整数の`bandwidth`でカーネルがBartlett・Parzenの場合は`ValidationError`。
pub(crate) fn check_hac_bandwidth_is_accepted(
    bandwidth: Option<f64>,
    kernel: HacKernel,
) -> PyResult<()> {
    match bandwidth {
        Some(bandwidth) if !kernel.accepts_bandwidth(bandwidth) => {
            Err(to_pyerr(&CommonError::HacBandwidthNotInteger { bandwidth }))
        }
        _ => Ok(()),
    }
}

/// `cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time`が`kind`と矛盾しないことを検査する。DataFrameは
/// 見ない。
///
/// `cluster`は`Cluster`、`hac_*`は`Hac`でなければ使われない。その状態で指定されていれば
/// `ValidationError`にする（黙って無視すると`cov_type="cluster"`の書き忘れに気づけないため）。
/// `Hac`では`hac_time`が必須（行順を時間順とみなす暗黙の既定は置かない、[`require_hac_time`]）。
/// `Cluster`では`cluster`が必須。順序は、`hac_kernel`の値 → 使われないオプション → 必須の欠落 →
/// `hac_bandwidth`の値とカーネルの組合せ（パネルの`dk_*`と同じ）。
///
/// IVは`gmm_weight_type`も同じ値を使い`cov_type`単独では判定できないため、
/// この関数ではなく`iv::common::check_iv_options`を使う。
///
/// # Errors
/// `hac_kernel`が未知の値の場合、使われないオプションが指定されている場合、`Hac`で`hac_time`が
/// 未指定の場合、`Cluster`で`cluster`が未指定の場合、または非整数の`hac_bandwidth`をBartlett・Parzenに
/// 指定した場合は`ValidationError`。
pub(crate) fn check_cov_options(
    kind: CovKind,
    cluster: Option<&str>,
    hac: HacArgs<'_>,
) -> PyResult<()> {
    let kernel = parse_kernel("hac_kernel", hac.kernel)?;
    let is_hac = kind == CovKind::Hac;
    reject_unused_option(
        "cluster",
        cluster.is_some(),
        kind == CovKind::Cluster,
        "cov_type=\"cluster\"",
    )?;
    for (name, specified) in [
        ("hac_bandwidth", hac.bandwidth.is_some()),
        ("hac_kernel", hac.kernel.is_some()),
        ("hac_time", hac.time.is_some()),
    ] {
        reject_unused_option(name, specified, is_hac, "cov_type=\"hac\"")?;
    }
    if is_hac {
        require_hac_time(hac.time, "cov_type")?;
    }
    if kind == CovKind::Cluster {
        require_cluster(cluster, ClusterSetting::CovType)?;
    }
    check_hac_bandwidth_is_accepted(hac.bandwidth, kernel)
}

/// HAC（`cov_type="hac"`・IV GMMの`gmm_weight_type="hac"`）の時間順序列`hac_time`が
/// 指定されていることを確かめ、その列名を返す。`setting`は`hac_time`を要求している設定名
/// （エラーメッセージ用）。
///
/// 行順を時間順とみなす暗黙の既定は置かない。データが時間順に並んでいなくてもエラーに
/// ならず、時系列順のHACに見える誤った結果が黙って返るため、時間順は常に列で明示させる。
///
/// # Errors
/// `hac_time`が未指定なら`ValidationError`。
pub(crate) fn require_hac_time<'a>(hac_time: Option<&'a str>, setting: &str) -> PyResult<&'a str> {
    hac_time.ok_or_else(|| {
        user_error(
            ErrorCode::HacTimeRequired,
            vec![("setting", ParamValue::from(setting))],
        )
    })
}

/// [`CovKind`]に対応する列（`cluster`・`hac_time`）をDataFrameから抽出して、
/// `engine::linear::ols::CovType`を組み立てる。該当する`CovKind`の分岐でのみ列抽出を行う。
///
/// 使われないオプションの検査は[`check_cov_options`]の責務で、ここでは行わない。
///
/// # Errors
/// 列の抽出時に発覚する問題（列が存在しない、dtypeが不正、欠損値、`hac_time`の同値等）は
/// `column_extraction`の責務で`ValidationError`。`Hac`で`hac_time`が未指定の場合も
/// `ValidationError`（`check_cov_options`を通していれば起きない）。
pub(crate) fn resolve_cov_type(
    df: &DataFrame,
    kind: CovKind,
    cluster: Option<&str>,
    hac: HacArgs<'_>,
) -> PyResult<EngineCovType> {
    Ok(match kind {
        CovKind::Classical => EngineCovType::Classical,
        CovKind::Hc0 => EngineCovType::Hc0,
        CovKind::Hc1 => EngineCovType::Hc1,
        CovKind::Hc2 => EngineCovType::Hc2,
        CovKind::Hc3 => EngineCovType::Hc3,
        CovKind::Hac => {
            let col_name = require_hac_time(hac.time, "cov_type")?;
            EngineCovType::Hac {
                kernel: parse_kernel("hac_kernel", hac.kernel)?,
                bandwidth: hac.bandwidth,
                time_order: extract_time_order_ranks(
                    df,
                    col_name,
                    ColumnSource::new("hac_time", "data"),
                )?,
            }
        }
        CovKind::Cluster => EngineCovType::Cluster {
            groups: extract_optional_cluster_groups(
                df,
                cluster,
                ColumnSource::new("cluster", "data"),
            )?,
        },
    })
}

/// `OLSResult`/`WLSResult`の`predict()`/`augment()`が`new_data`を受け取ったときに共有する、
/// out-of-sample予測（`x`列だけの取り込み→列の抽出→`predict_new_data`）。
///
/// 戻り値は`(SelectedData::source, 予測値)`。`augment()`は`new_data`ではなく、予測値を計算した
/// 浅いコピー`source`に列を足す（`new_data`は他のスレッドがその場で書き換えうるため。推定に使わない
/// 列も`source`に残る）。WLSでも重みは予測に関与しない（`x_i'β̂`）。
///
/// # Errors
/// `new_data`が`polars.DataFrame`でない場合は`TypeError`。必要な`x`列が無い、数値にキャスト
/// できない、欠損値・NaN・無限大を含む場合は`ValidationError`（`fit()`と同じ列抽出。ただし値の大きさの窓は掛けない）。
pub(crate) fn predict_out_of_sample(
    new_data: &Bound<'_, PyAny>,
    param_names: &[String],
    params: &[f64],
    has_intercept: bool,
) -> PyResult<(Py<PyAny>, Vec<f64>)> {
    let selected = select_model_x_columns(new_data, "new_data", param_names, has_intercept)?;
    let x_columns = extract_prediction_x_columns(
        &selected.frame,
        param_names,
        has_intercept,
        ColumnSource::new("x", "new_data"),
    )?;

    let predicted = engine::linear::ols::predict_new_data(params, has_intercept, &x_columns);
    Ok((selected.source, predicted))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(bandwidth: Option<f64>, time: Option<&str>) -> HacArgs<'_> {
        HacArgs {
            bandwidth,
            kernel: None,
            time,
        }
    }
    use polars::df;

    #[test]
    fn intercept_column_follows_has_intercept_and_sqrt_weights() {
        let sqrt_weights = [1.0, 2.0, 3.0];
        for weights in [None, Some(&sqrt_weights[..])] {
            assert!(matches!(
                intercept_column(false, weights),
                InterceptColumn::Absent
            ));
        }
        assert!(matches!(
            intercept_column(true, None),
            InterceptColumn::Ones
        ));
        let InterceptColumn::Values(values) = intercept_column(true, Some(&sqrt_weights)) else {
            panic!("expected Values for a weighted model with an intercept");
        };
        assert_eq!(values, &sqrt_weights);
    }

    /// `unwrap()`/`expect()`は使わない：`PyErr`の`Debug`実装（`unwrap()`失敗時の
    /// panicメッセージ生成に使われる）はGIL取得を要求し、GIL未初期化のこのテスト
    /// 環境では二重パニック（テストバイナリ全体がSIGABRTでクラッシュし、他のテスト
    /// 結果も失われる）を起こす（`validation.rs`と同じ制約、`docs/spec/nonlinear-common.md`
    /// 10章「テストの制約」参照。`let-else`のpanicメッセージ自体はErr値のDebug/Displayに
    /// 触れないため安全）。
    #[test]
    fn parse_cov_kind_is_case_insensitive_and_has_canonical_names() {
        for (input, expected) in [
            ("classical", "classical"),
            ("CLASSICAL", "classical"),
            ("Classical", "classical"),
            ("HC0", "hc0"),
            ("Hc1", "hc1"),
            ("HC2", "hc2"),
            ("hc3", "hc3"),
            ("CLUSTER", "cluster"),
            ("Hac", "hac"),
        ] {
            let Ok(kind) = parse_cov_kind(input) else {
                panic!("expected Ok for input={input}");
            };
            assert_eq!(kind.name(), expected, "input={input}");
        }
    }

    #[test]
    fn parse_cov_kind_returns_validation_error_for_unknown_value() {
        assert!(parse_cov_kind("bogus").is_err());
        // 別名は無い（`"nonrobust"`は`"classical"`の別名として受け付けない）。
        assert!(parse_cov_kind("nonrobust").is_err());
    }

    #[test]
    fn check_cov_options_rejects_options_the_kind_does_not_use() {
        assert!(check_cov_options(CovKind::Classical, Some("g"), args(None, None)).is_err());
        assert!(check_cov_options(CovKind::Cluster, None, args(Some(1.0), None)).is_err());
        assert!(check_cov_options(CovKind::Cluster, None, args(None, Some("t"))).is_err());
        assert!(check_cov_options(CovKind::Hac, Some("g"), args(None, Some("t"))).is_err());
        assert!(check_cov_options(CovKind::Cluster, Some("g"), args(None, None)).is_ok());
        // `Cluster`で`cluster`が未指定なのはここでは弾かない（engineの検証に委ねる）。
        assert!(check_cov_options(CovKind::Cluster, None, args(None, None)).is_err());
    }

    #[test]
    fn check_cov_options_requires_hac_time_for_hac() {
        // 行順を時間順とみなす暗黙の既定は置かない(`require_hac_time`参照)。
        assert!(check_cov_options(CovKind::Hac, None, args(None, None)).is_err());
        assert!(check_cov_options(CovKind::Hac, None, args(Some(1.0), Some("t"))).is_ok());
    }

    #[test]
    fn resolve_cov_type_passes_time_order_ranks_for_hac() {
        // engineの`time_order`は必須。pybindは`hac_time`の順位を渡す。
        let df = df!("t" => [30.0, 10.0, 20.0]).unwrap();
        let Ok(cov_type) = resolve_cov_type(&df, CovKind::Hac, None, args(Some(1.0), Some("t")))
        else {
            panic!("expected Ok");
        };
        assert!(matches!(
            cov_type,
            EngineCovType::Hac {
                kernel: HacKernel::Bartlett,
                bandwidth: Some(1.0),
                time_order: ref ranks,
            }
                if *ranks == vec![2.0, 0.0, 1.0]
        ));
    }

    #[test]
    fn resolve_cov_type_returns_error_for_missing_column() {
        let df = df!("t" => [1.0, 2.0, 3.0]).unwrap();
        assert!(resolve_cov_type(&df, CovKind::Cluster, Some("nope"), args(None, None)).is_err());
        assert!(resolve_cov_type(&df, CovKind::Hac, None, args(None, Some("nope"))).is_err());
    }

    #[test]
    fn resolve_cov_type_leaves_cluster_groups_unset_when_cluster_is_omitted() {
        // 未指定はここでは弾かず、engineの`MissingClusterColumn`検証に委ねる。
        let df = df!("g" => [1.0, 2.0, 3.0]).unwrap();
        let Ok(resolved) = resolve_cov_type(&df, CovKind::Cluster, None, args(None, None)) else {
            panic!("expected Ok");
        };
        assert!(matches!(resolved, EngineCovType::Cluster { groups: None }));
        let Ok(resolved) = resolve_cov_type(&df, CovKind::Cluster, Some("g"), args(None, None))
        else {
            panic!("expected Ok");
        };
        assert!(matches!(
            resolved,
            EngineCovType::Cluster { groups: Some(_) }
        ));
    }

    #[test]
    fn require_hac_time_returns_column_name_or_errors() {
        assert!(matches!(require_hac_time(Some("t"), "cov_type"), Ok("t")));
        assert!(require_hac_time(None, "cov_type").is_err());
    }
}
