//! `panel`系統（FE/RE）で共有するユーティリティ。
//!
//! `.claude/rules/rust-style.md`「ファイル・ディレクトリ構成」: 系統内で共有するロジックは
//! `<系統>/common.rs`に置く（`engine_pybind/src/iv/common/`と同じ位置づけ）。
//!
//! `PanelError`は`engine::shared::error::ErrorInfo`を実装しており、`code`・`params`
//! （`Common`バリアントの`CommonError`は`report()`が委譲する）は`engine`側が決める。
//! ここでは`crate::shared::errors::to_pyerr`に渡すだけで、バリアントごとの分岐は持たない。

use std::collections::HashMap;

use engine::panel::common::{PanelError, TimeKeys};
use engine::shared::error::ClusterSetting;
use engine::shared::error_catalog::{ErrorCode, ParamValue};
use engine::shared::group_codes::GroupCodes;
use engine::shared::kernel::HacKernel;
use polars::prelude::{DataFrame, DataType, IdxSize, NamedFrom, Series};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    FactorizedKey, KeyRole, checked_key_column, extract_entity_groups, factorize_checked_key,
    physical_f64, physical_i128, select_columns, with_group_labels,
};
use crate::shared::errors::{internal_error, to_pyerr, user_error};
use crate::shared::hac_kernel::parse_kernel;
use crate::shared::option_values::{allowed_names, parse_choice};
use crate::shared::series::float_series_owned;
use crate::shared::validation::{
    RoleValue, reject_unused_option, validate_no_duplicate_roles,
    validate_no_duplicate_within_role, validate_role_non_empty,
};

/// `cov_type`の検査でFEとREの文言を切り替えるためのモデル種別。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PanelModel {
    Fe,
    /// 固定効果つきの操作変数法（`FEIV`。2SLSとGMM）。`effects`の上限などはFEと同じ。
    FeIv,
    Re,
}

/// 固定効果の表（`fixed_effects`）の値の列名。
pub(crate) const FIXED_EFFECT_COLUMN: &str = "effect";

/// REのquasi-demeaningの重みの表（`theta_entity`・`theta_time`）の値の列名。
pub(crate) const THETA_COLUMN: &str = "theta";

impl PanelModel {
    /// 結果が`effects`の列の水準に付ける値の列名。`effects`の列はこの名前にできない。
    fn level_value_column(self) -> &'static str {
        match self {
            Self::Fe | Self::FeIv => FIXED_EFFECT_COLUMN,
            Self::Re => THETA_COLUMN,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Fe => "FE",
            Self::FeIv => "FEIV",
            Self::Re => "RE",
        }
    }
}

/// FE/REが受け付ける`cov_type`の値（`hc0`は含まない）。
const PANEL_COV_CHOICES: &[(&str, PanelCovKind)] = &[
    ("classical", PanelCovKind::Classical),
    ("hc1", PanelCovKind::Hc1),
    ("hc2", PanelCovKind::Hc2),
    ("hc3", PanelCovKind::Hc3),
    ("cluster", PanelCovKind::Cluster),
    ("dk", PanelCovKind::Dk),
];

/// FE/REの`cov_type`の種類。列名や`dk_bandwidth`を持たない、文字列だけから決まる値。
///
/// `cov_type`の検査は、DataFrameを見ない順に3つに分ける
/// （`docs/guide/validation.md`「Order in which errors are reported」。
/// `linear::common::CovKind`と同じ構成）。
///
/// - 値: [`parse_panel_cov_kind`]が文字列を`PanelCovKind`にする
/// - 組合せ: [`check_panel_cov_options`]が`cluster`/`dk_time`/`dk_bandwidth`/`dk_kernel`と
///   `PanelCovKind`の矛盾を検査する
/// - 列: `fe.rs`/`re.rs`の`resolve_*_cov_type`が列を抽出して`engine`の型にする
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PanelCovKind {
    Classical,
    Hc1,
    Hc2,
    Hc3,
    Cluster,
    Dk,
}

impl PanelCovKind {
    /// `*Result.cov_type`に格納する正規形の名前。
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Classical => "classical",
            Self::Hc1 => "hc1",
            Self::Hc2 => "hc2",
            Self::Hc3 => "hc3",
            Self::Cluster => "cluster",
            Self::Dk => "dk",
        }
    }
}

/// `cov_type`文字列（大文字小文字を区別しない）を[`PanelCovKind`]にする。DataFrameは見ない。
///
/// `hc0`は`engine`の`FeCovType`/`ReCovType`に無い（参照実装が無い）ため、他の未知の値と
/// 区別した専用のメッセージで弾く。`hc0`はOLS/WLS/IVでは有効な値で、利用者が混同しやすい。
///
/// # Errors
/// 既知の値のいずれでもない場合は`ValidationError`。
pub(crate) fn parse_panel_cov_kind(cov_type: &str, model: PanelModel) -> PyResult<PanelCovKind> {
    if cov_type.to_lowercase() == "hc0" {
        return Err(user_error(
            ErrorCode::CovTypeNotAvailableForModel,
            vec![
                ("value", ParamValue::from(cov_type)),
                ("model", ParamValue::from(model.name())),
                (
                    "allowed",
                    ParamValue::from(allowed_names(PANEL_COV_CHOICES)),
                ),
            ],
        ));
    }
    parse_choice("cov_type", cov_type, PANEL_COV_CHOICES)
}

/// `dk_kernel`文字列（大文字小文字を区別しない）を[`HacKernel`]にする。未指定はBartlett。
/// DataFrameは見ない。`cov_type`で使われるかどうかは[`check_panel_dk_options`]が検査する。
///
/// # Errors
/// 既知の値のいずれでもない場合は`ValidationError`。
pub(crate) fn parse_dk_kernel(dk_kernel: Option<&str>) -> PyResult<HacKernel> {
    parse_kernel("dk_kernel", dk_kernel)
}

/// DKの時点列`dk_time`が指定されていることを確かめ、その列名を返す。
///
/// DKの時点列は`dk_time`で明示する（必須）。2-wayの時点（`effects`の2つ目。固定効果・ランダム効果の
/// 構造）を暗黙に借用すると、意図と違う列が選ばれても気づけないため。
///
/// # Errors
/// `dk_time`が未指定なら`ValidationError`。
pub(crate) fn require_dk_time(dk_time: Option<&str>) -> PyResult<&str> {
    dk_time.ok_or_else(|| user_error(ErrorCode::DkTimeRequired, Vec::new()))
}

/// `setting`が要求する`cluster`が指定されていることを検査する。DataFrameは見ない。`effects`の列は
/// 補わず、1つ目の列名をヒントの例に載せる（`effects`が空なら他の手法と同じ例。列数の検査はこの後）。
///
/// # Errors
/// `cluster`が未指定なら`ValidationError`（`CLUSTER_REQUIRED`）。
pub(crate) fn require_panel_cluster(
    cluster: Option<&str>,
    setting: ClusterSetting,
    effects: &[String],
) -> PyResult<()> {
    if cluster.is_some() {
        return Ok(());
    }
    let example = effects.first().map_or("firm_id", String::as_str);
    Err(panel_error_to_pyerr(PanelError::ClusterColumnRequired {
        setting,
        example: example.to_string(),
    }))
}

/// `cluster`/`dk_time`/`dk_bandwidth`/`dk_kernel`が`kind`と矛盾しないことを検査する。DataFrameは見ない。
///
/// `cluster`は`Cluster`、`dk_time`/`dk_bandwidth`/`dk_kernel`は`Dk`でなければ使われない。その状態で
/// 指定されていれば`ValidationError`にする。`Dk`では`dk_time`、`Cluster`では`cluster`が必須。
/// 使われないオプションの検査が先で、必須の欠落、`dk_bandwidth`の値とカーネルの組合せの順。
///
/// # Errors
/// 使われないオプションが指定されている場合、`Dk`で`dk_time`が未指定の場合、`Cluster`で
/// `cluster`が未指定の場合、または非整数の`dk_bandwidth`をBartlett・Parzenに指定した場合は
/// `ValidationError`。
pub(crate) fn check_panel_cov_options(
    kind: PanelCovKind,
    cluster: Option<&str>,
    dk_time: Option<&str>,
    dk_bandwidth: Option<f64>,
    dk_kernel: Option<&str>,
    effects: &[String],
) -> PyResult<()> {
    reject_unused_option(
        "cluster",
        cluster.is_some(),
        kind == PanelCovKind::Cluster,
        "cov_type=\"cluster\"",
    )?;
    check_panel_dk_options(kind, dk_time, dk_bandwidth, dk_kernel)?;
    if kind == PanelCovKind::Cluster {
        require_panel_cluster(cluster, ClusterSetting::CovType, effects)?;
    }
    check_dk_bandwidth_is_accepted(dk_bandwidth, dk_kernel)
}

/// 非整数の`dk_bandwidth`を、整数値だけを受けるカーネル（`HacKernel::accepts_bandwidth`）に指定して
/// いないことを検査する。DataFrameは見ない。`cov_type`で使われない指定は[`check_panel_dk_options`]が
/// 先に弾くので、組合せの検査の最後に呼ぶ。値の範囲は時点数が要るので`engine`が検査する。
///
/// # Errors
/// 非整数の`dk_bandwidth`でカーネルがBartlett（`dk_kernel`の省略を含む）・Parzenの場合は
/// `ValidationError`。
pub(crate) fn check_dk_bandwidth_is_accepted(
    dk_bandwidth: Option<f64>,
    dk_kernel: Option<&str>,
) -> PyResult<()> {
    let kernel = parse_dk_kernel(dk_kernel)?;
    match dk_bandwidth {
        Some(bandwidth) if !kernel.accepts_bandwidth(bandwidth) => {
            Err(panel_error_to_pyerr(PanelError::DkBandwidthNotInteger {
                bandwidth,
            }))
        }
        _ => Ok(()),
    }
}

/// [`check_panel_cov_options`]のうち`dk_time`・`dk_bandwidth`・`dk_kernel`の部分（`Dk`でなければ使われない。`Dk`では`dk_time`が
/// 必須）。`cluster`の使われ方が`cov_type`だけで決まらない手法（`estimator="gmm"`のFEIV）が、`cluster`の検査だけを
/// 自分で行ってこちらを呼ぶ。
///
/// # Errors
/// 使われないオプションが指定されている場合、または`Dk`で`dk_time`が未指定の場合は`ValidationError`。
pub(crate) fn check_panel_dk_options(
    kind: PanelCovKind,
    dk_time: Option<&str>,
    dk_bandwidth: Option<f64>,
    dk_kernel: Option<&str>,
) -> PyResult<()> {
    let is_dk = kind == PanelCovKind::Dk;
    reject_unused_option("dk_time", dk_time.is_some(), is_dk, "cov_type=\"dk\"")?;
    reject_unused_option(
        "dk_bandwidth",
        dk_bandwidth.is_some(),
        is_dk,
        "cov_type=\"dk\"",
    )?;
    reject_unused_option("dk_kernel", dk_kernel.is_some(), is_dk, "cov_type=\"dk\"")?;
    if is_dk {
        require_dk_time(dk_time)?;
    }
    Ok(())
}

/// `dk_time`（Driscoll-Kraay HACの時点列、FE/RE共通）が`y`・`effects`の先頭の列（個体）と同じ列でないことを
/// 検証する。
///
/// `dk_time`が`y`や`effects`の先頭の列（個体）と同じ列だと、時点が数値の`y`の値や個体IDそのものになり、
/// DKの時点構造が意味を成さない（`dk_time`が個体の列と同じなら全個体が単一時点ずつになる退化入力）。
/// 一方、`x`との重複は許可する（年トレンドを説明変数に入れつつDKの時点にも使う、等は
/// 正当な使い方）。`effects`の2つ目（2-wayの時間次元）との重複も許可する（固定効果と
/// DKで同じ時間粒度を使うのが典型）。そのため`validate_no_duplicate_roles`に渡す
/// ロールを`y`・`effects`の先頭・`dk_time`だけに絞り、`x`・`effects`の2つ目は含めない。
fn validate_dk_time_role(y: &str, first_effect: &str, dk_time: Option<&str>) -> PyResult<()> {
    let Some(dk_time) = dk_time else {
        return Ok(());
    };
    validate_no_duplicate_roles(&[
        ("y", RoleValue::Single(y)),
        ("effects", RoleValue::Single(first_effect)),
        ("dk_time", RoleValue::Single(dk_time)),
    ])
}

/// `effects`の列数の上限。FEは1要素が1-way、2要素が2-way、3要素以上が高次元の固定効果で、
/// 5列まで受け付ける。REは1-wayと2-wayだけ（交差ランダム効果は標準的な推定量でない）。
fn max_effects(model: PanelModel) -> usize {
    match model {
        PanelModel::Fe | PanelModel::FeIv => MAX_FE_EFFECTS,
        PanelModel::Re => MAX_RE_EFFECTS,
    }
}

/// FEの`effects`の列数の上限。実務で想定する次元数に余裕を持たせ、極端な値を弾くために置く。
const MAX_FE_EFFECTS: usize = 5;

/// REの`effects`の列数の上限（1-wayと2-wayだけ）。
const MAX_RE_EFFECTS: usize = 2;

/// `effects`の列数を検査する。DataFrameは見ない。
///
/// 空は`ROLE_EMPTY`、[`max_effects`]を超える場合は`EFFECTS_TOO_MANY`。重複と`y`・`x`との
/// 重複は、列の役割の検査（`validate_no_duplicate_roles`等）が担う。
///
/// # Errors
/// 空、または[`max_effects`]を超える場合は`ValidationError`。
fn validate_effects(model: PanelModel, effects: &[String]) -> PyResult<()> {
    validate_role_non_empty("effects", effects)?;
    let max_columns = max_effects(model);
    if effects.len() > max_columns {
        return Err(user_error(
            ErrorCode::EffectsTooMany,
            vec![
                ("model", ParamValue::from(model.name())),
                ("n_columns", ParamValue::from(effects.len())),
                ("max_columns", ParamValue::from(max_columns)),
            ],
        ));
    }
    Ok(())
}

/// `effects`の列名が、結果の表の値の列名（FE/FEIVは`effect`、REは`theta`）でないことを検査する。
/// 水準の列は元の名前のまま表に入るので、同じ名前だと値の列と区別できない。
///
/// # Errors
/// 一致する列があれば`ValidationError`。
fn validate_effects_names(model: PanelModel, effects: &[String]) -> PyResult<()> {
    let reserved = model.level_value_column();
    if effects.iter().any(|column| column == reserved) {
        return Err(user_error(
            ErrorCode::EffectsNameCollision,
            vec![
                ("argument", ParamValue::from("effects")),
                ("column", ParamValue::from(reserved)),
            ],
        ));
    }
    Ok(())
}

/// `y`・`x`・`effects`・`dk_time`の列の役割（DataFrameを見ない構造）を検査する。FE/RE共通。
///
/// 次の順に検査し、最初の違反で返す。
///
/// 1. `effects`の列数（空→`ROLE_EMPTY`、上限（FE=5、RE=2）超→`EFFECTS_TOO_MANY`。[`validate_effects`]）
/// 2. `x`が空でない（`allow_empty_x`が`true`なら検査しない。REの`null_model=True`だけが指定する）。
///    空の場合、REは`NULL_MODEL_REQUIRED`、FEは`ROLE_EMPTY`
/// 3. `y`・`effects`・`x`の間に同じ列が無い
/// 4. `x`の内部に重複が無い
/// 5. `effects`の内部に重複が無い
/// 6. `dk_time`が`y`・`effects[0]`と同じ列でない（[`validate_dk_time_role`]）
/// 7. `effects`の列名が結果の表の値の列名でない（[`validate_effects_names`]）
///
/// `cov_type`・`variance_method`の値の検査と組合せの検査（[`parse_panel_cov_kind`]・
/// [`check_panel_cov_options`]）は呼び出し側で、これより前に行うこと（報告順は
/// `tests/cross_method/test_validation_order.py`が固定している）。手順6は手順1で空の`effects`を
/// 弾いた後に`effects[0]`を参照するため、手順の順序を入れ替えない。
///
/// # Errors
/// 上のいずれかに違反する場合は`ValidationError`。
pub(crate) fn validate_panel_roles(
    model: PanelModel,
    y: &str,
    x: &[String],
    effects: &[String],
    dk_time: Option<&str>,
    allow_empty_x: bool,
) -> PyResult<()> {
    // `effects`の列数（空・上限超過）を先に見る。
    validate_effects(model, effects)?;
    if !allow_empty_x {
        // REは説明変数の無いモデルを指定で受け付けるので、その指定を案内する別の`code`にする。
        if x.is_empty() && matches!(model, PanelModel::Re) {
            return Err(user_error(ErrorCode::NullModelRequired, vec![]));
        }
        validate_role_non_empty("x", x)?;
    }
    validate_no_duplicate_roles(&[
        ("y", RoleValue::Single(y)),
        ("effects", RoleValue::Multi(effects)),
        ("x", RoleValue::Multi(x)),
    ])?;
    validate_no_duplicate_within_role("x", x)?;
    validate_no_duplicate_within_role("effects", effects)?;
    // `dk_time`は`y`・`effects[0]`との重複だけ拒否する（`x`との重複は許可、`validate_dk_time_role`参照）。
    // `effects`が空でないことは手順1で確かめ済み。
    validate_dk_time_role(y, &effects[0], dk_time)?;
    validate_effects_names(model, effects)
}

/// FEIVの`y`・`x_exog`・`x_endog`・`instruments`・`effects`・`dk_time`の列の役割（DataFrameを見ない構造）を
/// 検査する。[`validate_panel_roles`]のFEIV版。
///
/// 次の順に検査し、最初の違反で返す。
///
/// 1. `effects`の列数（空→`ROLE_EMPTY`、上限超→`EFFECTS_TOO_MANY`）
/// 2. `x_endog`・`instruments`が空でない（`x_exog`は空でよい。固定効果が切片を吸収するので、
///    外生変数が無いモデルも成り立つ）
/// 3. `y`・`effects`・`x_exog`・`x_endog`・`instruments`の間に同じ列が無い
/// 4. 各役割の内部に重複が無い
/// 5. `dk_time`が`y`・`effects[0]`と同じ列でない
/// 6. `effects`の列名が`effect`でない（[`validate_effects_names`]）
///
/// # Errors
/// 上のいずれかに違反する場合は`ValidationError`。
pub(crate) fn validate_fe_iv_roles(
    model: PanelModel,
    y: &str,
    x_exog: &[String],
    x_endog: &[String],
    instruments: &[String],
    effects: &[String],
    dk_time: Option<&str>,
) -> PyResult<()> {
    validate_effects(model, effects)?;
    validate_role_non_empty("x_endog", x_endog)?;
    validate_role_non_empty("instruments", instruments)?;
    validate_no_duplicate_roles(&[
        ("y", RoleValue::Single(y)),
        ("effects", RoleValue::Multi(effects)),
        ("x_exog", RoleValue::Multi(x_exog)),
        ("x_endog", RoleValue::Multi(x_endog)),
        ("instruments", RoleValue::Multi(instruments)),
    ])?;
    validate_no_duplicate_within_role("x_exog", x_exog)?;
    validate_no_duplicate_within_role("x_endog", x_endog)?;
    validate_no_duplicate_within_role("instruments", instruments)?;
    validate_no_duplicate_within_role("effects", effects)?;
    validate_dk_time_role(y, &effects[0], dk_time)?;
    validate_effects_names(model, effects)
}

/// `effects`の列をDataFrameから取り出す。1つ目は個体（同一性だけが意味を持つキー）、
/// あれば2つ目は時点（値の順序を使うキー）として抽出する。
///
/// 列の型の規則は位置で決まる（1つ目は`KeyRole::Identity`、2つ目は`KeyRole::Time`）。
/// 呼び出し側が`validate_effects`で列数を検査済みであること。
///
/// # Errors
/// 列の抽出時に発覚する問題は`column_extraction`の責務で`ValidationError`。
pub(crate) fn extract_effects(
    df: &DataFrame,
    effects: &[String],
) -> PyResult<(GroupCodes, Option<TimeKeys>)> {
    let entity = extract_entity_groups(df, &effects[0], ColumnSource::new("effects", "data"))?;
    let time = effects
        .get(1)
        .map(|column| extract_time_keys(df, column, ColumnSource::new("effects", "data")))
        .transpose()?;
    Ok((entity, time))
}

/// FEの`effects`の列を、次元ごとのコードとしてDataFrameから取り出す（`effects`の順）。1つ目は個体
/// （同一性だけが意味を持つキー）、2つ目は時点（値の順序を使うキーを時間順のコードにしたもの）、
/// 3つ目以降は1つ目と同じ同一性だけのキー。
///
/// 列の型の規則は位置で決まる。呼び出し側が`validate_effects`で列数を検査済みであること。
///
/// # Errors
/// 列の抽出時に発覚する問題は`column_extraction`の責務で`ValidationError`。
pub(crate) fn extract_effect_groups(
    df: &DataFrame,
    effects: &[String],
) -> PyResult<Vec<GroupCodes>> {
    let source = || ColumnSource::new("effects", "data");
    effects
        .iter()
        .enumerate()
        .map(|(position, column)| match position {
            1 => Ok(extract_time_keys(df, column, source())?.into_codes()),
            _ => Ok(extract_entity_groups(df, column, source())?),
        })
        .collect()
}

/// `source`（結果が保持する`polars.DataFrame`）の`effects`の列`column`の水準を昇順に並べ、水準ごとの
/// 値を`value_name`の列に付けた2列の`polars.DataFrame`を作る。
///
/// `values`のキーは、engineが返すラベルと同じ水準の文字列表現。水準の列は元のデータの行を取り出して
/// 作るので、列名も型（整数・`Date`・`Enum`・`Categorical`等）もそのまま残る。順序はpolarsの`arg_sort`
/// （数値は大きさ、日時は時刻、`Enum`はカテゴリの定義順、文字列と`Categorical`は辞書順）で、時点の
/// 順序（[`extract_time_keys`]）と一致する。行の取り出しと並べ替えをPython側のpolarsで行うのは、
/// 型をRust側との受け渡しを経ずに保つため。浮動小数の列だけはRust側で並べる（polarsは`-0.0`と`0.0`を
/// 同順にするが、engineは別の水準として`-0.0`を先に置き、時点の基準もそれに従う）。
///
/// 行数に比例する分解はGILを保持したまま行う（推定し直さない軽い処理で、区間の無い`augment()`と同じ扱い）。
///
/// # Errors
/// 元のデータの水準と`values`が食い違う状態（壊れたpickle等）は`INTERNAL_ERROR`。
pub(crate) fn level_frame<'py>(
    source: &Bound<'py, PyAny>,
    column: &str,
    value_name: &str,
    mut values: HashMap<&str, f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = source.py();
    let selected = select_columns(source, "data", &[column.to_owned()])?;
    let key = selected
        .frame
        .column(column)
        .map_err(|_| internal_error("the retained data has no effects column"))?;
    let FactorizedKey {
        representatives,
        first_rows,
        ..
    } = factorize_checked_key(column, key, ColumnSource::new("effects", "data"))?;
    // (仮グループの番号, 値)。
    let mut picked = with_group_labels(column, &representatives, |labels| {
        let mut picked: Vec<(usize, f64)> = Vec::with_capacity(values.len());
        for (group, label) in labels.iter().enumerate() {
            // 同じ文字列になる水準はengineでは1つのグループなので、最初のものだけを使う。
            if let Some(value) = values.remove(*label) {
                picked.push((group, value));
            }
        }
        if !values.is_empty() {
            return Err(internal_error(
                "the levels of an effects column do not match the estimates",
            ));
        }
        Ok(picked)
    })?;
    let is_float = representatives.dtype().is_float();
    if is_float {
        let convert = |_| internal_error("a float effects column could not be read");
        let keys = representatives.cast(&DataType::Float64).map_err(convert)?;
        // 欠損値は`fit()`が拒否しているので無い。
        let keys: Vec<f64> = keys
            .f64()
            .map_err(convert)?
            .iter()
            .map(|key| key.unwrap_or(f64::NAN))
            .collect();
        picked.sort_by(|a, b| keys[a.0].total_cmp(&keys[b.0]));
    }
    let (rows, level_values): (Vec<IdxSize>, Vec<f64>) = picked
        .into_iter()
        .map(|(group, value)| (first_rows[group] as IdxSize, value))
        .unzip();

    let rows = pyo3_polars::PySeries(Series::new("rows".into(), rows));
    // polarsの`gather`・`arg_sort`は列名の式に展開して動くので、`^...$`の形の名前は正規表現と
    // 解釈される。並べ替えの間だけ固定の名前にし、最後に元の列名へ戻す（`rename`は名前をそのまま扱う）。
    let mut levels = selected
        .source
        .bind(py)
        .call_method1("get_column", (column,))?
        .call_method1("rename", ("level",))?
        .call_method1("gather", (rows,))?;
    let mut level_values = float_series_owned(value_name, level_values)
        .into_pyobject(py)?
        .into_any();
    if !is_float {
        let order = levels.call_method0("arg_sort")?;
        levels = levels.call_method1("gather", (&order,))?;
        level_values = level_values.call_method1("gather", (&order,))?;
    }
    levels
        .call_method1("rename", (column,))?
        .call_method0("to_frame")?
        .call_method1("hstack", (vec![level_values],))
}

/// 結果の`n_groups`ゲッターが返す`dict`（列名→グループ数、`effects`の順）を組み立てる。
pub(crate) fn groups_dict<'py>(
    py: Python<'py>,
    effects: &[String],
    counts: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (column, count) in effects.iter().zip(counts) {
        dict.set_item(column, count)?;
    }
    Ok(dict)
}

/// 結果の`n_groups`に載せる、`effects`の列ごとのグループ数（`effects`と同じ順）。
/// 1つ目は個体数、あれば2つ目は時点数。
pub(crate) fn group_counts(n_entities: usize, n_periods: Option<usize>) -> Vec<usize> {
    std::iter::once(n_entities).chain(n_periods).collect()
}

/// `engine::panel::common::PanelError`をPython例外に変換する。
///
/// `PanelError`（`engine`クレート）と`PyErr`（`pyo3`クレート）はどちらもこのクレートの外で
/// 定義された型のため、orphan ruleにより`impl From<PanelError> for PyErr`は書けない。関数
/// として実装し、呼び出し側で`.map_err(panel_error_to_pyerr)?`する（`iv_error_to_pyerr`と
/// 同じ理由、`engine_pybind/src/iv/common/`参照）。
///
/// `PanelError`の各バリアントは`ErrorInfo::report()`が`code`・`params`に変換する。
/// `WithinRegressionFailed`等の回帰の包みは原因の`code`に`stage`を付け、`ValidationError`/
/// `ComputationError`の別もカタログの`code`で決まる。
pub(crate) fn panel_error_to_pyerr(err: PanelError) -> PyErr {
    to_pyerr(&err)
}

/// `df`から`name`列を、時点を表すキー（FE/REの`effects`の2つ目・`dk_time`）として、ラベルと
/// **値の順序**を持つ`TimeKeys`で取り出す。行ごとの`String`は作らない
/// （`extract_cluster_groups`（`shared/column_extraction/`）と同じ分解）。
///
/// ラベルは文字列表現（同一性の判定と`fixed_effects`のキーに使う）。時点の順序は列の
/// dtypeの値の順序で決める。文字列表現の辞書順は`1, 10, 11, 2, ...`のように時間順と
/// ずれるため使わない。
///
/// | dtype | 時点の順序 |
/// |---|---|
/// | 整数・`Date`・`Datetime`（タイムゾーンなし） | 値の昇順（`Date`・`Datetime`は時系列順） |
/// | 浮動小数 | 数値の昇順 |
/// | `Enum` | カテゴリの定義順 |
/// | 文字列・`Categorical` | ラベルの辞書順（バイト順） |
///
/// # Errors
/// `extract_cluster_groups`（`shared/column_extraction/`）と同じ（許可するdtypeだけが異なる）。
pub(crate) fn extract_time_keys(
    df: &DataFrame,
    name: &str,
    source: ColumnSource<'_>,
) -> PyResult<TimeKeys> {
    let column = checked_key_column(df, name, KeyRole::Time, source)?;
    let FactorizedKey {
        codes,
        representatives,
        ..
    } = factorize_checked_key(name, column, source)?;
    let dtype = representatives.dtype().clone();

    with_group_labels(name, &representatives, |labels| {
        if dtype.is_float() {
            let values = physical_f64(name, &representatives)?;
            TimeKeys::by_float_factorized(codes, labels, &values).map_err(panel_error_to_pyerr)
        } else if dtype.is_integer()
            || matches!(
                dtype,
                DataType::Date | DataType::Datetime(..) | DataType::Enum(..)
            )
        {
            // 整数は値そのもの、`Date`は日数、`Datetime`は時間単位ごとの経過時間、`Enum`は
            // カテゴリの定義順の添字が内部表現の整数になっており、その大小がそのまま時間順になる。
            let values = physical_i128(name, &representatives)?;
            TimeKeys::by_integer_factorized(codes, labels, &values).map_err(panel_error_to_pyerr)
        } else {
            // 文字列・`Categorical`（順序を持たない型）はラベルの辞書順。
            TimeKeys::lexicographic_factorized(codes, labels).map_err(panel_error_to_pyerr)
        }
    })
}

/// `build_fe_input`/`build_re_input`のテストで使う、6行・3エンティティ・2期間の整った`DataFrame`
/// （`y`・`x1`・`id`・`t`）。
#[cfg(test)]
pub(super) fn well_formed_df() -> DataFrame {
    polars::df!(
        "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x1" => [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
        "id" => ["a", "a", "b", "b", "c", "c"],
        "t" => ["1", "2", "1", "2", "1", "2"],
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::column_extraction::extract_key_column;
    use polars::df;
    use polars::prelude::*;

    const SRC: ColumnSource<'static> = ColumnSource::new("x", "data");

    /// `unwrap()`/`expect()`は使わない：`PyErr`の`Debug`実装はGIL取得を要求し、GIL未初期化の
    /// この環境では二重パニックを起こす（`docs/spec/nonlinear-common.md`10章「テストの制約」参照）。
    #[test]
    fn parse_panel_cov_kind_is_case_insensitive_and_has_canonical_names() {
        for (input, expected) in [
            ("classical", "classical"),
            ("CLASSICAL", "classical"),
            ("Hc1", "hc1"),
            ("HC2", "hc2"),
            ("hc3", "hc3"),
            ("CLUSTER", "cluster"),
            ("Dk", "dk"),
        ] {
            let Ok(kind) = parse_panel_cov_kind(input, PanelModel::Fe) else {
                panic!("expected Ok for input={input}");
            };
            assert_eq!(kind.name(), expected, "input={input}");
        }
    }

    #[test]
    fn parse_panel_cov_kind_rejects_hc0_and_unknown_values() {
        for model in [PanelModel::Fe, PanelModel::Re] {
            // `hc0`は参照実装が無く非対応。他の未知の値とは別のメッセージで弾く。
            assert!(parse_panel_cov_kind("hc0", model).is_err());
            assert!(parse_panel_cov_kind("bogus", model).is_err());
            // 別名は無い（FE/REの`hac`は`dk`へ改名済み）。
            assert!(parse_panel_cov_kind("hac", model).is_err());
            assert!(parse_panel_cov_kind("nonrobust", model).is_err());
        }
    }

    #[test]
    fn check_panel_cov_options_rejects_options_the_kind_does_not_use() {
        assert!(
            check_panel_cov_options(PanelCovKind::Classical, Some("g"), None, None, None, &[])
                .is_err()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Cluster, None, Some("t"), None, None, &[])
                .is_err()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Cluster, None, None, Some(2.0), None, &[])
                .is_err()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Dk, Some("g"), Some("t"), None, None, &[])
                .is_err()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Cluster, Some("g"), None, None, None, &[])
                .is_ok()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Cluster, None, None, None, None, &[]).is_err()
        );
        assert!(
            check_panel_cov_options(PanelCovKind::Dk, None, Some("t"), Some(2.0), None, &[])
                .is_ok()
        );
    }

    #[test]
    fn check_panel_cov_options_rejects_every_option_for_kinds_that_use_none() {
        for kind in [
            PanelCovKind::Classical,
            PanelCovKind::Hc1,
            PanelCovKind::Hc2,
            PanelCovKind::Hc3,
        ] {
            assert!(check_panel_cov_options(kind, Some("g"), None, None, None, &[]).is_err());
            assert!(check_panel_cov_options(kind, None, Some("t"), None, None, &[]).is_err());
            assert!(check_panel_cov_options(kind, None, None, Some(2.0), None, &[]).is_err());
            assert!(check_panel_cov_options(kind, None, None, None, None, &[]).is_ok());
        }
    }

    #[test]
    fn check_panel_cov_options_requires_dk_time_for_dk() {
        assert!(check_panel_cov_options(PanelCovKind::Dk, None, None, None, None, &[]).is_err());
        assert!(
            check_panel_cov_options(PanelCovKind::Dk, None, Some("t"), None, None, &[]).is_ok()
        );
    }

    #[test]
    fn dk_kernel_is_used_only_with_dk() {
        for kind in [PanelCovKind::Classical, PanelCovKind::Cluster] {
            assert!(check_panel_dk_options(kind, None, None, Some("bartlett")).is_err());
        }
        assert!(check_panel_dk_options(PanelCovKind::Dk, Some("t"), None, Some("qs")).is_ok());
    }

    #[test]
    fn a_fractional_dk_bandwidth_is_accepted_only_by_quadratic_spectral() {
        for kernel in [None, Some("bartlett"), Some("parzen")] {
            assert!(check_dk_bandwidth_is_accepted(Some(2.5), kernel).is_err());
            assert!(check_dk_bandwidth_is_accepted(Some(2.0), kernel).is_ok());
            assert!(check_dk_bandwidth_is_accepted(None, kernel).is_ok());
            // 有限でない値はengineの範囲の検査に任せる。
            assert!(check_dk_bandwidth_is_accepted(Some(f64::NAN), kernel).is_ok());
        }
        assert!(check_dk_bandwidth_is_accepted(Some(2.5), Some("QS")).is_ok());
    }

    #[test]
    fn require_dk_time_returns_column_name_or_errors() {
        assert!(matches!(require_dk_time(Some("t")), Ok("t")));
        assert!(require_dk_time(None).is_err());
    }

    fn names(columns: &[&str]) -> Vec<String> {
        columns.iter().map(|c| c.to_string()).collect()
    }

    #[test]
    fn validate_effects_accepts_one_or_two_columns() {
        for columns in [vec!["a"], vec!["a", "b"]] {
            for model in [PanelModel::Fe, PanelModel::Re] {
                assert!(validate_effects(model, &names(&columns)).is_ok());
            }
        }
    }

    #[test]
    fn validate_effects_accepts_up_to_five_columns_for_fe_only() {
        let columns = names(&["a", "b", "c", "d", "e"]);
        for count in 3..=5 {
            assert!(validate_effects(PanelModel::Fe, &columns[..count]).is_ok());
            assert!(validate_effects(PanelModel::Re, &columns[..count]).is_err());
        }
    }

    #[test]
    fn validate_effects_rejects_empty_and_more_than_max_effects() {
        assert_eq!(
            (max_effects(PanelModel::Fe), max_effects(PanelModel::Re)),
            (5, 2)
        );
        for model in [PanelModel::Fe, PanelModel::Re] {
            assert!(validate_effects(model, &[]).is_err());
            assert!(validate_effects(model, &names(&["a", "b", "c", "d", "e", "f"])).is_err());
        }
    }

    /// `validate_panel_roles`がFE/REとも`ok`どおりの結果になることを確かめる。
    fn assert_roles(y: &str, x: &[&str], effects: &[&str], dk_time: Option<&str>, ok: bool) {
        for model in [PanelModel::Fe, PanelModel::Re] {
            let result = validate_panel_roles(model, y, &names(x), &names(effects), dk_time, false);
            assert_eq!(
                result.is_ok(),
                ok,
                "model={model:?} y={y} x={x:?} effects={effects:?} dk_time={dk_time:?}"
            );
        }
    }

    #[test]
    fn validate_panel_roles_rejects_empty_x() {
        // 固定効果・ランダム効果のみのモデル（`x=[]`）は拒否する。
        assert_roles("y", &[], &["id"], None, false);
    }

    #[test]
    fn validate_panel_roles_accepts_empty_x_only_when_allowed_and_keeps_the_other_checks() {
        let check = |y: &str, effects: &[&str]| {
            validate_panel_roles(PanelModel::Re, y, &[], &names(effects), None, true)
        };
        assert!(check("y", &["id"]).is_ok());
        assert!(check("y", &["id", "t"]).is_ok());
        assert!(check("y", &[]).is_err());
        assert!(check("id", &["id"]).is_err());
        assert!(check("y", &["id", "id"]).is_err());
    }

    #[test]
    fn validate_panel_roles_rejects_y_that_overlaps_effects() {
        assert_roles("y", &["x1"], &["y"], None, false);
    }

    #[test]
    fn validate_panel_roles_rejects_x_that_overlaps_effects() {
        // 個体の列、2つ目の列（2-wayの時点）のどちらとの重複も拒否する。
        assert_roles("y", &["x1", "id"], &["id"], None, false);
        assert_roles("y", &["x1", "t"], &["id", "t"], None, false);
    }

    #[test]
    fn validate_panel_roles_rejects_second_effect_that_duplicates_another_role() {
        for column in ["y", "id", "x1"] {
            assert_roles("y", &["x1"], &["id", column], None, false);
        }
    }

    #[test]
    fn validate_panel_roles_rejects_duplicates_within_x() {
        assert_roles("y", &["x1", "x1"], &["id"], None, false);
    }

    #[test]
    fn validate_panel_roles_dk_time_may_equal_second_effect_or_x_but_not_y_or_first_effect() {
        // 固定効果・ランダム効果と同じ時間粒度(`dk_time == effects[1]`)や、`x`との重複は
        // 正当な使い方。`y`・`effects[0]`と同じ列だけ拒否する(`validate_dk_time_role`参照)。
        let cases: [(&[&str], &str, bool); 5] = [
            (&["id", "t"], "t", true),
            (&["id"], "x1", true),
            (&["id"], "y", false),
            (&["id"], "id", false),
            (&["id", "t"], "id", false),
        ];
        for (effects, dk_time, ok) in cases {
            assert_roles("y", &["x1"], effects, Some(dk_time), ok);
        }
    }

    #[test]
    fn validate_panel_roles_rejects_an_effects_column_named_like_the_value_column() {
        // 予約名はモデルごと（FEは`effect`、REは`theta`）で、他方の名前は受け付ける。
        assert_effects_name(PanelModel::Fe, "effect", false);
        assert_effects_name(PanelModel::Fe, "theta", true);
        assert_effects_name(PanelModel::Re, "theta", false);
        assert_effects_name(PanelModel::Re, "effect", true);
    }

    /// `name`を`effects`の2つ目に置いた役割の検査が、`ok`のとおりになる。
    fn assert_effects_name(model: PanelModel, name: &str, ok: bool) {
        let result = validate_panel_roles(
            model,
            "y",
            &names(&["x1"]),
            &names(&["id", name]),
            None,
            false,
        );
        assert_eq!(result.is_ok(), ok, "{}: {name}", model.name());
    }

    #[test]
    fn validate_fe_iv_roles_rejects_an_effects_column_named_effect() {
        for (name, ok) in [("effect", false), ("theta", true)] {
            let result = validate_fe_iv_roles(
                PanelModel::FeIv,
                "y",
                &[],
                &names(&["a"]),
                &names(&["z"]),
                &names(&[name]),
                None,
            );
            assert_eq!(result.is_ok(), ok, "{name}");
        }
    }

    #[test]
    fn group_counts_has_one_entry_per_effect_in_order() {
        assert_eq!(group_counts(4, None), vec![4]);
        assert_eq!(group_counts(4, Some(3)), vec![4, 3]);
    }

    /// 行ごとの`String`を経由する素朴な`extract_time_keys`（比較対象の独立な参照実装）。
    fn extract_time_keys_via_row_strings(df: &DataFrame, name: &str) -> PyResult<TimeKeys> {
        let ids = extract_key_column(df, name, KeyRole::Time, SRC)?;
        let series = df.column(name).unwrap();
        let dtype = series.dtype();
        if dtype.is_float() {
            let as_f64 = series.cast(&DataType::Float64).unwrap();
            let values: Vec<f64> = as_f64.f64().unwrap().iter().map(|v| v.unwrap()).collect();
            Ok(TimeKeys::by_float(ids, &values).unwrap())
        } else if dtype.is_integer()
            || matches!(
                dtype,
                DataType::Date | DataType::Datetime(..) | DataType::Enum(..)
            )
        {
            let as_i128 = series.to_physical_repr().cast(&DataType::Int128).unwrap();
            let values: Vec<i128> = as_i128.i128().unwrap().iter().map(|v| v.unwrap()).collect();
            Ok(TimeKeys::by_integer(ids, &values).unwrap())
        } else {
            Ok(TimeKeys::lexicographic(ids))
        }
    }

    /// 時点列も、行ごとの`String`を経由する参照実装と同じ`TimeKeys`（コードと時点のラベル）になる。
    #[test]
    fn extract_time_keys_agrees_with_the_row_string_path_for_every_time_dtype() {
        let ints: [i64; 8] = [10, 9, 2, 10, -3, 100, 9, 2];
        let enum_dtype = {
            let categories = FrozenCategories::new(["z", "10", "9", "a"]).unwrap();
            DataType::Enum(categories.clone(), categories.mapping().clone())
        };
        let mut cases: Vec<(String, Series)> = vec![
            ("Int64".into(), Series::new("k".into(), ints)),
            (
                "Int8".into(),
                Series::new("k".into(), ints).cast(&DataType::Int8).unwrap(),
            ),
            (
                "UInt16".into(),
                Series::new("k".into(), ints.map(|v| v.unsigned_abs()))
                    .cast(&DataType::UInt16)
                    .unwrap(),
            ),
            (
                "Float64".into(),
                Series::new("k".into(), [1.5, -0.0, 0.0, 10.0, 2.5, 1.5, 9.0, 0.0]),
            ),
            (
                "Float32".into(),
                Series::new("k".into(), [1.5_f32, -0.0, 0.0, 10.0, 2.5, 1.5, 9.0, 0.1]),
            ),
            (
                "String".into(),
                Series::new("k".into(), ["b", "10", "a", "9", "b", "-", "10", "é"]),
            ),
            (
                "Date".into(),
                Series::new("k".into(), ints.map(|v| v as i32))
                    .cast(&DataType::Date)
                    .unwrap(),
            ),
            (
                "Enum".into(),
                Series::new("k".into(), ["10", "z", "a", "10", "9", "z", "a", "9"])
                    .cast(&enum_dtype)
                    .unwrap(),
            ),
            (
                "Categorical".into(),
                Series::new("k".into(), ["b", "10", "a", "9", "b", "c", "10", "a"])
                    .cast(&DataType::from_categories(Categories::global()))
                    .unwrap(),
            ),
        ];
        for unit in [
            TimeUnit::Milliseconds,
            TimeUnit::Microseconds,
            TimeUnit::Nanoseconds,
        ] {
            cases.push((
                format!("Datetime({unit:?})"),
                Series::new("k".into(), ints)
                    .cast(&DataType::Datetime(unit, None))
                    .unwrap(),
            ));
        }
        for (label, series) in cases {
            let df = frame_of(series);
            let Ok(expected) = extract_time_keys_via_row_strings(&df, "k") else {
                panic!("{label}: row string path failed");
            };
            let Ok(actual) = extract_time_keys(&df, "k", SRC) else {
                panic!("{label}: extract_time_keys failed");
            };
            assert_eq!(actual, expected, "{label}");
            assert_eq!(actual.periods(), expected.periods(), "{label}");
            assert_eq!(actual.len(), expected.len(), "{label}");
        }
    }

    fn frame_of(series: Series) -> DataFrame {
        DataFrame::new(series.len(), vec![series.into()]).unwrap()
    }

    fn periods_of(df: &DataFrame) -> Vec<String> {
        extract_time_keys(df, "t", SRC).unwrap().periods().to_vec()
    }

    #[test]
    fn extract_time_keys_orders_integers_numerically() {
        let df = df!("t" => [10i64, 2, 9, -3, 2]).unwrap();

        assert_eq!(periods_of(&df), ["-3", "2", "9", "10"]);
    }

    #[test]
    fn extract_time_keys_orders_every_integer_dtype_numerically() {
        for dtype in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Int128,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
        ] {
            let df = frame_of(
                Series::new("t".into(), [10i64, 2, 9, 2])
                    .cast(&dtype)
                    .unwrap(),
            );

            assert_eq!(periods_of(&df), ["2", "9", "10"], "{dtype}");
        }
    }

    #[test]
    fn extract_time_keys_orders_floats_numerically() {
        let df = df!("t" => [10.5, 2.0, -0.5, 9.25, 2.0]).unwrap();

        assert_eq!(periods_of(&df), ["-0.5", "2.0", "9.25", "10.5"]);
    }

    #[test]
    fn extract_time_keys_orders_dates_and_datetimes_chronologically() {
        let date_df = frame_of(
            Series::new("t".into(), [19_000i32, 18_000, 20_000])
                .cast(&DataType::Date)
                .unwrap(),
        );
        let datetime_df = frame_of(
            Series::new("t".into(), [3_000i64, 1_000, 2_000])
                .cast(&DataType::Datetime(TimeUnit::Milliseconds, None))
                .unwrap(),
        );

        let dates = periods_of(&date_df);
        let datetimes = periods_of(&datetime_df);

        // 日付・日時の文字列表現は桁数が固定で、辞書順も時系列順に一致する。1つずつ小さい値が
        // 先頭に来ていれば、内部表現の整数の順に並んでいる。
        assert_eq!(dates.len(), 3);
        assert!(dates.windows(2).all(|w| w[0] < w[1]), "{dates:?}");
        assert_eq!(datetimes.len(), 3);
        assert!(datetimes.windows(2).all(|w| w[0] < w[1]), "{datetimes:?}");
    }

    #[test]
    fn extract_time_keys_orders_strings_lexicographically() {
        let df = df!("t" => ["b", "10", "a", "9"]).unwrap();

        assert_eq!(periods_of(&df), ["10", "9", "a", "b"]);
    }

    #[test]
    fn extract_time_keys_rejects_unusable_columns_like_the_key_column() {
        let df = df!("t" => [1.0, f64::NAN]).unwrap();
        assert!(extract_time_keys(&df, "t", SRC).is_err());
        let df = df!("t" => [true, false]).unwrap();
        assert!(extract_time_keys(&df, "t", SRC).is_err());
        assert!(extract_time_keys(&df, "missing", SRC).is_err());
    }
}
