//! オプションの検査と列の抽出をして、`HeckmanInput`を組み立てる。
//!
//! 欠損値の扱いは他の手法と違う。`y`と`x`は選択されない行のnullを許す（`y`は選択されない行では
//! nullでなければならない）ので、`selected`の値を読んでから行ごとに検査する。

use engine::nonlinear::common::{CovType, SolverType};
use engine::nonlinear::heckman::{HeckmanCovType, HeckmanEstimatorKind, HeckmanInput};
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use super::options::HeckmanOptions;
use crate::nonlinear::common::{
    CovKind, check_cov_options, mle_error_to_pyerr, parse_cov_kind, parse_solver_type,
    resolve_cov_type,
};
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    check_selected_rows, check_unselected_rows_are_null, extract_f64_column, extract_f64_columns,
    extract_nullable_f64_column, extract_optional_cluster_groups, reject_non_finite_values,
};
use crate::shared::errors::internal_error;
use crate::shared::option_values::parse_choice;
use crate::shared::validation::{
    RoleValue, validate_no_const_collision, validate_no_duplicate_roles,
    validate_no_duplicate_within_role, validate_role_non_empty,
};

/// 推定量と、その推定量のエンジンに渡す`cov_type`（`cluster`のグループを持つ）。
#[derive(Debug)]
pub(super) enum EstimatorCov {
    TwoStep(HeckmanCovType),
    Mle(CovType),
}

/// [`build_heckman_input`]の結果。
#[derive(Debug)]
pub(super) struct BuiltHeckmanInput {
    pub(super) input: HeckmanInput,
    pub(super) estimator_cov: EstimatorCov,
    /// `HeckmanResult.cov_type`に格納する正規形の名前。
    pub(super) cov_type_name: &'static str,
    pub(super) solver: SolverType,
}

/// `HeckmanResult.estimator`・`HeckmanOptions.estimator`の正規形の名前。
pub(super) fn estimator_name(kind: HeckmanEstimatorKind) -> &'static str {
    match kind {
        HeckmanEstimatorKind::TwoStep => "two_step",
        HeckmanEstimatorKind::Mle => "mle",
    }
}

/// `estimator`文字列（大文字小文字を区別しない）を`HeckmanEstimatorKind`にする。
///
/// # Errors
/// 既知の値のいずれでもない: `ValidationError`
pub(super) fn parse_estimator(estimator: &str) -> PyResult<HeckmanEstimatorKind> {
    parse_choice(
        "estimator",
        estimator,
        &[HeckmanEstimatorKind::TwoStep, HeckmanEstimatorKind::Mle]
            .map(|kind| (estimator_name(kind), kind)),
    )
}

/// 列の役割の検査。`x`と`x_select`は重なってよい。
///
/// 順序は他の手法と同じく「役割の空 → 役割間の重複 → 役割内の重複 → `"const"`の衝突」。
/// pickleの復元は`y`を読まないので`y = None`にする（`y`との重複は調べない）。
pub(super) fn validate_heckman_roles(
    y: Option<&str>,
    x: &[String],
    selected: &str,
    x_select: &[String],
    include_intercept: bool,
) -> PyResult<()> {
    validate_role_non_empty("x", x)?;
    validate_role_non_empty("x_select", x_select)?;
    if let Some(y) = y {
        for other in [
            ("x", RoleValue::Multi(x)),
            ("x_select", RoleValue::Multi(x_select)),
            ("selected", RoleValue::Single(selected)),
        ] {
            validate_no_duplicate_roles(&[("y", RoleValue::Single(y)), other])?;
        }
    }
    for other in [
        ("x", RoleValue::Multi(x)),
        ("x_select", RoleValue::Multi(x_select)),
    ] {
        validate_no_duplicate_roles(&[("selected", RoleValue::Single(selected)), other])?;
    }
    validate_no_duplicate_within_role("x", x)?;
    validate_no_duplicate_within_role("x_select", x_select)?;
    validate_no_const_collision("x", x, include_intercept)?;
    validate_no_const_collision("x_select", x_select, include_intercept)?;
    Ok(())
}

/// `x`と`selected`の列。`x`は選択されない行の欠損を持ちうる。
pub(super) struct OutcomeColumns {
    pub(super) x: Vec<Vec<Option<f64>>>,
    pub(super) selected: Vec<f64>,
}

/// `x`・`selected`の列を取り出す。`x`の行ごとの検査は呼び出し側が[`check_selected_regressors`]で行う。
pub(super) fn extract_outcome_columns(
    df: &DataFrame,
    x: &[String],
    selected: &str,
) -> PyResult<OutcomeColumns> {
    let x_source = ColumnSource::new("x", "data");
    let x_values = x
        .iter()
        .map(|name| {
            let values = extract_nullable_f64_column(df, name, x_source)?;
            reject_non_finite_values(name, &values, x_source)?;
            Ok(values)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let selected_values = extract_f64_column(df, selected, ColumnSource::new("selected", "data"))?;
    Ok(OutcomeColumns {
        x: x_values,
        selected: selected_values,
    })
}

/// 選択された行の`x`に欠損が無く、値が大きさの窓の中にあることを確かめる。
///
/// `x_select`の列（全行で値が要り、汎用の欠損エラーになる）を読む前に呼ぶ。両方の式にある列の
/// 選択された行の欠損を、選択された行の欠損として報告するため。
pub(super) fn check_selected_regressors(
    columns: &OutcomeColumns,
    x: &[String],
    selected: &str,
) -> PyResult<()> {
    for (name, values) in x.iter().zip(&columns.x) {
        check_selected_rows(
            name,
            values,
            selected,
            &columns.selected,
            ColumnSource::new("x", "data"),
        )?;
    }
    Ok(())
}

/// `x_select`の列を取り出す（全行で欠損なし）。
pub(super) fn extract_selection_columns(
    df: &DataFrame,
    x_select: &[String],
) -> PyResult<Vec<Vec<f64>>> {
    extract_f64_columns(df, x_select, ColumnSource::new("x_select", "data"))
}

/// Pythonから渡された引数を検証し、`HeckmanInput`を組み立てる。
///
/// 報告の順は、オプションの値（`estimator` → `cov_type` → `solver`）→ オプションの組合せ →
/// 役割の構造 → `y`の存在とdtype → `x`の列（存在・dtype・非有限値）→ `selected`の列 →
/// 行ごとの検査（`y`、`x`）→ `x_select`の列 → `cluster`の列 → エンジン。
///
/// # Errors
/// 上の順に最初に見つかった問題が`ValidationError`。
pub(super) fn build_heckman_input(
    df: &DataFrame,
    y: String,
    x: Vec<String>,
    selected: String,
    x_select: Vec<String>,
    options: &HeckmanOptions,
) -> PyResult<BuiltHeckmanInput> {
    let estimator = parse_estimator(&options.estimator)?;
    // two-stepには尤度のスコアが無いので、`opg`は受け付けない。
    let cov_kind = match estimator {
        HeckmanEstimatorKind::TwoStep => parse_choice(
            "cov_type",
            &options.cov_type,
            &[
                CovKind::Classical,
                CovKind::Hc0,
                CovKind::Hc1,
                CovKind::Cluster,
            ]
            .map(|kind| (kind.name(), kind)),
        )?,
        HeckmanEstimatorKind::Mle => parse_cov_kind(&options.cov_type)?,
    };
    let solver = parse_solver_type(&options.solver)?;
    check_cov_options(cov_kind, options.cluster.as_deref())?;
    validate_heckman_roles(
        Some(&y),
        &x,
        &selected,
        &x_select,
        options.include_intercept,
    )?;

    let y_source = ColumnSource::new("y", "data");
    let y_values = extract_nullable_f64_column(df, &y, y_source)?;
    let columns = extract_outcome_columns(df, &x, &selected)?;
    check_selected_rows(&y, &y_values, &selected, &columns.selected, y_source)?;
    check_unselected_rows_are_null(&y, &y_values, &selected, &columns.selected, y_source)?;
    check_selected_regressors(&columns, &x, &selected)?;
    let x_select_values = extract_selection_columns(df, &x_select)?;

    let cluster = options.cluster.as_deref();
    let estimator_cov = match estimator {
        HeckmanEstimatorKind::TwoStep => EstimatorCov::TwoStep(match cov_kind {
            CovKind::Classical => HeckmanCovType::Classical,
            CovKind::Hc0 => HeckmanCovType::Hc0,
            CovKind::Hc1 => HeckmanCovType::Hc1,
            CovKind::Cluster => HeckmanCovType::Cluster {
                groups: extract_optional_cluster_groups(
                    df,
                    cluster,
                    ColumnSource::new("cluster", "data"),
                )?,
            },
            CovKind::Opg => {
                return Err(internal_error(
                    "\"opg\" is not an accepted value here".to_string(),
                ));
            }
        }),
        HeckmanEstimatorKind::Mle => EstimatorCov::Mle(resolve_cov_type(df, cov_kind, cluster)?),
    };

    let OutcomeColumns {
        x: x_values,
        selected: selected_values,
    } = columns;
    let input = HeckmanInput::from_columns(
        y_values,
        x_values,
        x,
        selected_values,
        x_select_values,
        x_select,
        options.include_intercept,
        y,
        selected,
    )
    .map_err(mle_error_to_pyerr)?;

    Ok(BuiltHeckmanInput {
        input,
        estimator_cov,
        cov_type_name: cov_kind.name(),
        solver,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::df;

    fn default_options() -> HeckmanOptions {
        HeckmanOptions::new(
            "two_step".to_string(),
            "classical".to_string(),
            true,
            0.95,
            None,
            "newton".to_string(),
            35,
            None,
            true,
        )
    }

    fn well_formed_df() -> DataFrame {
        df!(
            "y" => [Some(1.0), Some(2.0), None, Some(3.0), None],
            "x1" => [Some(1.0), Some(2.0), None, Some(4.0), Some(5.0)],
            "s" => [true, true, false, true, false],
            "z1" => [0.5, -1.0, 2.0, 0.0, 1.0],
        )
        .unwrap()
    }

    fn build(df: &DataFrame, options: &HeckmanOptions) -> PyResult<BuiltHeckmanInput> {
        build_heckman_input(
            df,
            "y".to_string(),
            vec!["x1".to_string()],
            "s".to_string(),
            vec!["x1".to_string(), "z1".to_string()],
            options,
        )
    }

    /// 選択されない行の`y`と`x`のnull、`Boolean`の`selected`を受け付ける。
    #[test]
    fn nulls_on_unselected_rows_are_accepted() {
        // `x_select`の`x1`はnullを含むので、選択式に使わない形で組み立てる。
        let built = build_heckman_input(
            &well_formed_df(),
            "y".to_string(),
            vec!["x1".to_string()],
            "s".to_string(),
            vec!["z1".to_string()],
            &default_options(),
        );
        assert!(built.is_ok());
    }

    /// `x_select`にも指定した`x`の列は、全行で値が要る。
    #[test]
    fn x_select_columns_must_have_no_nulls_on_any_row() {
        assert!(build(&well_formed_df(), &default_options()).is_err());
    }

    #[test]
    fn unknown_option_values_are_rejected() {
        // 前提: 既定のオプションなら組み立てられる引数。
        let build_valid = |options: &HeckmanOptions| {
            build_heckman_input(
                &well_formed_df(),
                "y".to_string(),
                vec!["x1".to_string()],
                "s".to_string(),
                vec!["z1".to_string()],
                options,
            )
        };
        assert!(build_valid(&default_options()).is_ok());
        for (estimator, cov_type) in [("twostep", "classical"), ("two_step", "opg")] {
            let mut options = default_options();
            options.estimator = estimator.to_string();
            options.cov_type = cov_type.to_string();
            assert!(build_valid(&options).is_err(), "{estimator} {cov_type}");
        }
    }

    /// `estimator`で`cov_type`の型が決まる。`opg`は最尤推定だけが受け付ける。
    #[test]
    fn estimator_selects_the_covariance_type() {
        let build_with = |estimator: &str, cov_type: &str| {
            let mut options = default_options();
            options.estimator = estimator.to_string();
            options.cov_type = cov_type.to_string();
            build_heckman_input(
                &well_formed_df(),
                "y".to_string(),
                vec!["x1".to_string()],
                "s".to_string(),
                vec!["z1".to_string()],
                &options,
            )
            .unwrap_or_else(|_| panic!("{estimator} {cov_type}"))
            .estimator_cov
        };
        assert!(matches!(
            build_with("TWO_STEP", "hc0"),
            EstimatorCov::TwoStep(HeckmanCovType::Hc0)
        ));
        assert!(matches!(
            build_with("Mle", "opg"),
            EstimatorCov::Mle(CovType::Opg)
        ));
    }
}
