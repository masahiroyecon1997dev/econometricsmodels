//! OLS・WLSの事後診断（White・Breusch-Pagan・Breusch-Godfrey・Jarque-Bera・RESET・Durbin-Watson）の出力型と、
//! 結果クラスの診断メソッドの本体。
//!
//! `OLSResult`・`WLSResult`の`#[pymethods]`は、それぞれ`ols/result.rs`・`wls.rs`に1つだけ置く
//! （`multiple-pymethods`を使わない）ので、メソッドの中身はここの自由関数（`run_*`）に置き、各メソッドが
//! `guard`で包んで呼ぶ。`run_*`は[`DiagnosticModel`]に対して汎用で、WLSの結果は`source_data`の重みの列から
//! `sqrt(w)`を作り直し、重み付き残差・重み付き`X`で検定する（`docs/spec/wls-spec.md`の事後診断の節）。

use std::borrow::Cow;

use crate::linear::common::{intercept_column, least_squares_error_to_pyerr};
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    extract_column_list, extract_f64_column, extract_f64_columns, extract_model_x_columns,
    extract_time_order_ranks, select_columns, type_name_of, x_column_names,
};
use crate::shared::option_values::{extract_strict_int, extract_strict_text, parse_choice};
use crate::shared::validation::{validate_no_duplicate_within_role, validate_role_non_empty};
use engine::linear::diagnostics::{
    AuxRegressionTest, DurbinWatsonAlternative, DurbinWatsonMethod, breusch_godfrey_test,
    breusch_pagan_test, durbin_watson_test, jarque_bera_test, reset_test, white_test,
};
use polars::prelude::DataFrame;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

/// 事後診断が結果から読む値。`OLSResult`と`WLSResult`が実装する。`py.detach`のクロージャに借用で
/// 持ち込むため`Sync`を要求する。
pub(crate) trait DiagnosticModel: Sync {
    /// `param_names`（`has_intercept`なら先頭が定数`"const"`）。
    fn param_names(&self) -> &[String];
    /// 元のモデルが切片を持つか（`param_names[0]`から推定しない）。
    fn has_intercept(&self) -> bool;
    /// 元のスケールの残差`y - Xb`（WLSも重みを掛けない値）。
    fn residuals(&self) -> &[f64];
    /// 元のスケールの当てはめ値`Xb`。
    fn fitted_values(&self) -> &[f64];
    /// `fit()`に渡されたDataFrame。保持していなければ到達不能で`INTERNAL_ERROR`。
    fn retained_source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
    /// 重みの列名。重みを使うモデル（WLS）だけ`Some`で、診断は重み付き残差・重み付き`X`で行う。
    fn weight_name(&self) -> Option<&str>;
}

/// 診断が取り込む列の名前（`names`に、重みを使うモデルでは重みの列を足す）。
fn with_weight_column<M: DiagnosticModel>(model: &M, mut names: Vec<String>) -> Vec<String> {
    names.extend(model.weight_name().map(str::to_string));
    names
}

/// 重みを使うモデルの`sqrt(w)`（観測順）。重みを使わないモデルは`None`。重みは`fit()`が正の有限値だけを
/// 受理しているので、`sqrt`は定義できる。
fn read_sqrt_weights<M: DiagnosticModel>(model: &M, df: &DataFrame) -> PyResult<Option<Vec<f64>>> {
    model
        .weight_name()
        .map(|name| {
            extract_f64_column(df, name, ColumnSource::new("weight", "data"))
                .map(|weights| weights.iter().map(|w| w.sqrt()).collect())
        })
        .transpose()
}

/// `values`を`sqrt(w)`倍する（重みを使わないモデルは借用のまま返す）。
/// 重みは`fit()`と同じデータから読むので`values`と同じ長さ（`zip`が短い方に切り詰めないための前提）。
fn weighted<'a>(values: &'a [f64], sqrt_weights: Option<&[f64]>) -> Cow<'a, [f64]> {
    match sqrt_weights {
        Some(sw) => {
            debug_assert_eq!(values.len(), sw.len());
            Cow::Owned(values.iter().zip(sw).map(|(v, w)| v * w).collect())
        }
        None => Cow::Borrowed(values),
    }
}

/// 説明変数の各列を`sqrt(w)`倍する（重みを使わないモデルは何もしない）。各列は重みと同じ長さ。
fn scale_columns(columns: &mut [Vec<f64>], sqrt_weights: Option<&[f64]>) {
    if let Some(sw) = sqrt_weights {
        for column in columns {
            debug_assert_eq!(column.len(), sw.len());
            for (v, w) in column.iter_mut().zip(sw) {
                *v *= w;
            }
        }
    }
}

/// Raw result of `OLSResult.white_test()` and `WLSResult.white_test()`; the Python package wraps it in its
/// `WhiteTestResult` dataclass.
///
/// `statistic`/`p_value`/`df`/`df_denom`/`distribution` describe the selected version
/// (`"lm"` or `"f"`). `aux_terms` lists the auxiliary-regression terms actually used (the
/// first entry is always the auxiliary regression's constant, `"const"`), `dropped_terms`
/// the terms removed because they were constant, numerically identical to an earlier term, or
/// nearly a linear combination of the constant and earlier terms.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct WhiteTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// Degrees of freedom of the LM test (chi-squared), or the numerator degrees of
    /// freedom of the F test.
    #[pyo3(get)]
    pub df: usize,
    /// Denominator degrees of freedom of the F test (`None` for the LM version).
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// `"chi2"` for the LM version, `"f"` for the F version.
    #[pyo3(get)]
    pub distribution: String,
    #[pyo3(get)]
    pub aux_terms: Vec<String>,
    #[pyo3(get)]
    pub dropped_terms: Vec<String>,
}

/// Raw result of `OLSResult.breusch_pagan_test()` and `WLSResult.breusch_pagan_test()`; the Python package wraps it in its
/// `BreuschPaganTestResult` dataclass.
///
/// `statistic`/`p_value`/`df`/`df_denom`/`distribution` describe the selected version
/// (`"lm"` or `"f"`). `aux_terms` lists the auxiliary-regression terms actually used (the
/// first entry is always the auxiliary regression's constant, `"const"`), `dropped_terms`
/// the variables removed because they were constant, numerically identical to an earlier one,
/// or nearly a linear combination of the constant and earlier ones.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct BreuschPaganTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// Degrees of freedom of the LM test (chi-squared), or the numerator degrees of
    /// freedom of the F test.
    #[pyo3(get)]
    pub df: usize,
    /// Denominator degrees of freedom of the F test (`None` for the LM version).
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// `"chi2"` for the LM version, `"f"` for the F version.
    #[pyo3(get)]
    pub distribution: String,
    #[pyo3(get)]
    pub aux_terms: Vec<String>,
    #[pyo3(get)]
    pub dropped_terms: Vec<String>,
}

/// 診断検定（`white_test`・`breusch_pagan_test`・`breusch_godfrey_test`）の`statistic`引数で選ぶ検定統計量の版。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatisticVersion {
    Lm,
    F,
}

/// 診断検定の`statistic`引数（`"lm"`/`"f"`、大文字小文字を区別しない）をパースする。
///
/// # Errors
/// `statistic`が`"lm"`でも`"f"`でもない: `ValidationError`
fn parse_statistic_version(statistic: &str) -> PyResult<StatisticVersion> {
    parse_choice(
        "statistic",
        statistic,
        &[("lm", StatisticVersion::Lm), ("f", StatisticVersion::F)],
    )
}

/// 選んだ版（LM/F）の統計量・p値・分母自由度・分布名を取り出す（White検定・Breusch-Pagan検定
/// の結果の詰め替えで共通）。
fn select_statistic(
    result: &AuxRegressionTest,
    version: StatisticVersion,
) -> (f64, f64, Option<usize>, String) {
    match version {
        StatisticVersion::F => (
            result.f_statistic,
            result.f_p_value,
            Some(result.f_df_denom),
            "f".to_string(),
        ),
        StatisticVersion::Lm => (
            result.lm_statistic,
            result.lm_p_value,
            None,
            "chi2".to_string(),
        ),
    }
}

/// `AuxRegressionTest`と版から`WhiteTestOutput`・`BreuschPaganTestOutput`を組み立てる（2つは
/// Pythonへ別のクラスとして公開するが、フィールドは同じ）。
macro_rules! aux_test_output {
    ($output:ident, $result:expr, $version:expr) => {{
        let result = $result;
        let (statistic, p_value, df_denom, distribution) = select_statistic(&result, $version);
        $output {
            statistic,
            p_value,
            df: result.df,
            df_denom,
            distribution,
            aux_terms: result.aux_terms,
            dropped_terms: result.dropped_terms,
        }
    }};
}

/// Raw result of `OLSResult.breusch_godfrey_test()` and `WLSResult.breusch_godfrey_test()`; the Python package wraps it in its
/// `BreuschGodfreyTestResult` dataclass.
///
/// `statistic`/`p_value`/`df`/`df_denom`/`distribution` describe the selected version
/// (`"lm"` or `"f"`); `nlags` is the number of residual lags used.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct BreuschGodfreyTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// Degrees of freedom of the LM test (chi-squared), or the numerator degrees of
    /// freedom of the F test. Equal to `nlags`.
    #[pyo3(get)]
    pub df: usize,
    /// Denominator degrees of freedom of the F test (`None` for the LM version).
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// `"chi2"` for the LM version, `"f"` for the F version.
    #[pyo3(get)]
    pub distribution: String,
    #[pyo3(get)]
    pub nlags: usize,
}

/// Raw result of `OLSResult.jarque_bera_test()` and `WLSResult.jarque_bera_test()`; the Python package wraps it in its
/// `JarqueBeraTestResult` dataclass.
///
/// `distribution` is always `"chi2"` with `df = 2`; `df_denom` is `None`. `skewness` and
/// `kurtosis` are those of the residuals (`kurtosis` is 3 for a normal distribution, not
/// the excess kurtosis).
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct JarqueBeraTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    #[pyo3(get)]
    pub df: usize,
    /// Always `None`: the test is chi-squared.
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// Always `"chi2"`.
    #[pyo3(get)]
    pub distribution: String,
    #[pyo3(get)]
    pub skewness: f64,
    #[pyo3(get)]
    pub kurtosis: f64,
}

/// Raw result of `OLSResult.reset_test()` and `WLSResult.reset_test()`; the Python package wraps it in its
/// `ResetTestResult` dataclass.
///
/// `statistic`/`p_value`/`df`/`df_denom`/`distribution` describe the selected version
/// (`"lm"` or `"f"`). `df` is the rank of the added columns, which is smaller than the number
/// of `powers` when some power is dropped; `dropped_powers` lists those powers.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct ResetTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// Degrees of freedom of the LM test (chi-squared), or the numerator degrees of
    /// freedom of the F test.
    #[pyo3(get)]
    pub df: usize,
    /// Denominator degrees of freedom of the F test (`None` for the LM version).
    #[pyo3(get)]
    pub df_denom: Option<usize>,
    /// `"chi2"` for the LM version, `"f"` for the F version.
    #[pyo3(get)]
    pub distribution: String,
    /// The powers of the fitted values that were requested, in the given order.
    #[pyo3(get)]
    pub powers: Vec<i64>,
    /// Powers whose column was left out because it is a linear combination of the model's
    /// columns or of an earlier power.
    #[pyo3(get)]
    pub dropped_powers: Vec<i64>,
}

pub(crate) fn run_white_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
    statistic: &str,
) -> PyResult<WhiteTestOutput> {
    let version = parse_statistic_version(statistic)?;
    let source = model.retained_source(py)?;

    // 補助回帰の説明変数は元の`x`（WLSも重みを掛けない）。残差だけ重み付き残差を使う。
    let x_names = x_column_names(model.param_names(), model.has_intercept());
    let needed = with_weight_column(model, x_names.to_vec());
    let df = select_columns(&source, "data", &needed)?.frame;
    // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
    py.detach(|| {
        let x_columns = extract_f64_columns(&df, x_names, ColumnSource::new("x", "data"))?;
        let sqrt_weights = read_sqrt_weights(model, &df)?;
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let result =
            white_test(&x_columns, x_names, &residuals).map_err(least_squares_error_to_pyerr)?;

        Ok(aux_test_output!(WhiteTestOutput, result, version))
    })
}

pub(crate) fn run_breusch_pagan_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
    variables: Option<&Bound<'_, PyAny>>,
    statistic: &str,
    studentize: bool,
) -> PyResult<BreuschPaganTestOutput> {
    let version = parse_statistic_version(statistic)?;
    let variables = variables
        .map(|ob| extract_column_list(ob, "variables"))
        .transpose()?;
    let source = model.retained_source(py)?;

    let z_names = match variables.as_deref() {
        Some(names) => {
            validate_role_non_empty("variables", names)?;
            validate_no_duplicate_within_role("variables", names)?;
            names
        }
        None => x_column_names(model.param_names(), model.has_intercept()),
    };
    let z_argument = if variables.is_some() {
        "variables"
    } else {
        "x"
    };
    // 補助回帰の説明変数は元の列（WLSも重みを掛けない）。残差だけ重み付き残差を使う。
    let needed = with_weight_column(model, z_names.to_vec());
    let df = select_columns(&source, "data", &needed)?.frame;
    // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
    py.detach(|| {
        let z_columns = extract_f64_columns(&df, z_names, ColumnSource::new(z_argument, "data"))?;
        let sqrt_weights = read_sqrt_weights(model, &df)?;
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let result = breusch_pagan_test(&z_columns, z_names, &residuals, studentize)
            .map_err(least_squares_error_to_pyerr)?;

        Ok(aux_test_output!(BreuschPaganTestOutput, result, version))
    })
}

pub(crate) fn run_breusch_godfrey_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    nlags: &Bound<'_, PyAny>,
    statistic: Option<&Bound<'_, PyAny>>,
) -> PyResult<BreuschGodfreyTestOutput> {
    let time = extract_strict_text(time, "time")?;
    let nlags = extract_strict_int(nlags, "nlags")?;
    let statistic = match statistic {
        Some(value) => extract_strict_text(value, "statistic")?,
        None => "lm".to_string(),
    };
    let version = parse_statistic_version(&statistic)?;
    let source = model.retained_source(py)?;

    let mut needed = x_column_names(model.param_names(), model.has_intercept()).to_vec();
    needed.push(time.clone());
    let needed = with_weight_column(model, needed);
    let df = select_columns(&source, "data", &needed)?.frame;
    // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
    py.detach(|| {
        let mut x_columns = extract_model_x_columns(
            &df,
            model.param_names(),
            model.has_intercept(),
            ColumnSource::new("x", "data"),
        )?;
        let time_order = extract_time_order_ranks(&df, &time, ColumnSource::new("time", "data"))?;
        // 重みを使うモデルは、変換後のモデル（`sqrt(w)`倍の`X`・切片列・残差）で検定する。
        let sqrt_weights = read_sqrt_weights(model, &df)?;
        scale_columns(&mut x_columns, sqrt_weights.as_deref());
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let result = breusch_godfrey_test(
            &x_columns,
            intercept_column(model.has_intercept(), sqrt_weights.as_deref()),
            &residuals,
            &time_order,
            nlags,
        )
        .map_err(least_squares_error_to_pyerr)?;

        Ok(match version {
            StatisticVersion::F => BreuschGodfreyTestOutput {
                statistic: result.f_statistic,
                p_value: result.f_p_value,
                df: result.df,
                df_denom: Some(result.f_df_denom),
                distribution: "f".to_string(),
                nlags: result.df,
            },
            StatisticVersion::Lm => BreuschGodfreyTestOutput {
                statistic: result.lm_statistic,
                p_value: result.lm_p_value,
                df: result.df,
                df_denom: None,
                distribution: "chi2".to_string(),
                nlags: result.df,
            },
        })
    })
}

pub(crate) fn run_jarque_bera_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
) -> PyResult<JarqueBeraTestOutput> {
    // 残差だけから計算する。重みを使うモデルだけ、重みの列を読んで重み付き残差にする。
    let weight_names = with_weight_column(model, Vec::new());
    let weight_frame = if weight_names.is_empty() {
        None
    } else {
        let source = model.retained_source(py)?;
        Some(select_columns(&source, "data", &weight_names)?.frame)
    };
    py.detach(|| {
        let sqrt_weights = match &weight_frame {
            Some(df) => read_sqrt_weights(model, df)?,
            None => None,
        };
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let result = jarque_bera_test(&residuals).map_err(least_squares_error_to_pyerr)?;
        Ok(JarqueBeraTestOutput {
            statistic: result.statistic,
            p_value: result.p_value,
            df: result.df,
            df_denom: None,
            distribution: "chi2".to_string(),
            skewness: result.skewness,
            kurtosis: result.kurtosis,
        })
    })
}

/// `powers`引数（`list`または`tuple`の`int`）を取り出す。値の範囲（2以上・重複なし・非空）は
/// engineが検査する。
///
/// # Errors
/// `list`・`tuple`でない、または要素が`int`でない（`bool`・`float`を含む）: `TypeError`
fn extract_powers(ob: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let not_a_sequence = || {
        PyTypeError::new_err(format!(
            "powers must be a list or tuple of int, got {}. \
             Pass a tuple, for example powers=(2, 3).",
            type_name_of(ob)
        ))
    };
    let items: Vec<Bound<'_, PyAny>> = if let Ok(list) = ob.cast::<PyList>() {
        list.iter().collect()
    } else if let Ok(tuple) = ob.cast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        return Err(not_a_sequence());
    };
    items
        .iter()
        .enumerate()
        .map(|(i, item)| extract_strict_int(item, &format!("powers[{i}]")))
        .collect()
}

pub(crate) fn run_reset_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
    powers: &Bound<'_, PyAny>,
    statistic: &str,
) -> PyResult<ResetTestOutput> {
    let powers = extract_powers(powers)?;
    let version = parse_statistic_version(statistic)?;
    let source = model.retained_source(py)?;

    let x_names = x_column_names(model.param_names(), model.has_intercept());
    let needed = with_weight_column(model, x_names.to_vec());
    let df = select_columns(&source, "data", &needed)?.frame;
    // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
    py.detach(|| {
        let mut x_columns = extract_model_x_columns(
            &df,
            model.param_names(),
            model.has_intercept(),
            ColumnSource::new("x", "data"),
        )?;
        // 重みを使うモデルは、変換後のモデルの`X`・切片列・残差・当てはめ値（`sqrt(w)·ŷ`）で検定する。
        let sqrt_weights = read_sqrt_weights(model, &df)?;
        scale_columns(&mut x_columns, sqrt_weights.as_deref());
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let fitted_values = weighted(model.fitted_values(), sqrt_weights.as_deref());
        let result = reset_test(
            &x_columns,
            intercept_column(model.has_intercept(), sqrt_weights.as_deref()),
            &residuals,
            &fitted_values,
            &powers,
        )
        .map_err(least_squares_error_to_pyerr)?;

        let (statistic, p_value, df_denom, distribution) = match version {
            StatisticVersion::F => (
                result.f_statistic,
                result.f_p_value,
                Some(result.f_df_denom),
                "f",
            ),
            StatisticVersion::Lm => (result.lm_statistic, result.lm_p_value, None, "chi2"),
        };
        Ok(ResetTestOutput {
            statistic,
            p_value,
            df: result.df,
            df_denom,
            distribution: distribution.to_string(),
            powers,
            dropped_powers: result.dropped_powers,
        })
    })
}

/// Raw result of `OLSResult.durbin_watson_test()` and `WLSResult.durbin_watson_test()`; the Python package wraps it in its
/// `DurbinWatsonTestResult` dataclass.
///
/// The statistic has no chi-squared or F reference distribution, so there is no `df`.
/// `distribution` is `"dw_exact"` for `method="exact"` and `"normal"` for
/// `method="normal"`.
#[pyclass(skip_from_py_object, module = "econometricsmodels._lib")]
#[derive(Debug, Clone)]
pub struct DurbinWatsonTestOutput {
    #[pyo3(get)]
    pub statistic: f64,
    #[pyo3(get)]
    pub p_value: f64,
    /// `"dw_exact"` or `"normal"`.
    #[pyo3(get)]
    pub distribution: String,
    #[pyo3(get)]
    pub nobs: usize,
    /// `"exact"` or `"normal"`.
    #[pyo3(get)]
    pub method: String,
    /// `"greater"`, `"less"` or `"two-sided"`.
    #[pyo3(get)]
    pub alternative: String,
}

pub(crate) fn run_durbin_watson_test<M: DiagnosticModel>(
    model: &M,
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    alternative: Option<&Bound<'_, PyAny>>,
    method: Option<&Bound<'_, PyAny>>,
) -> PyResult<DurbinWatsonTestOutput> {
    let time = extract_strict_text(time, "time")?;
    let alternative = match alternative {
        Some(value) => extract_strict_text(value, "alternative")?,
        None => "greater".to_string(),
    };
    let method = match method {
        Some(value) => extract_strict_text(value, "method")?,
        None => "exact".to_string(),
    };
    let alternative_value = parse_choice(
        "alternative",
        &alternative,
        &[
            ("greater", DurbinWatsonAlternative::Greater),
            ("less", DurbinWatsonAlternative::Less),
            ("two-sided", DurbinWatsonAlternative::TwoSided),
        ],
    )?;
    let method_value = parse_choice(
        "method",
        &method,
        &[
            ("exact", DurbinWatsonMethod::Exact),
            ("normal", DurbinWatsonMethod::Normal),
        ],
    )?;
    let source = model.retained_source(py)?;

    let mut needed = x_column_names(model.param_names(), model.has_intercept()).to_vec();
    needed.push(time.clone());
    let needed = with_weight_column(model, needed);
    let df = select_columns(&source, "data", &needed)?.frame;
    // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
    py.detach(|| {
        let mut x_columns = extract_model_x_columns(
            &df,
            model.param_names(),
            model.has_intercept(),
            ColumnSource::new("x", "data"),
        )?;
        let time_order = extract_time_order_ranks(&df, &time, ColumnSource::new("time", "data"))?;
        // 重みを使うモデルは、変換後のモデル（`sqrt(w)`倍の`X`・切片列・残差）で検定する。
        let sqrt_weights = read_sqrt_weights(model, &df)?;
        scale_columns(&mut x_columns, sqrt_weights.as_deref());
        let residuals = weighted(model.residuals(), sqrt_weights.as_deref());
        let result = durbin_watson_test(
            &x_columns,
            intercept_column(model.has_intercept(), sqrt_weights.as_deref()),
            &residuals,
            &time_order,
            alternative_value,
            method_value,
        )
        .map_err(least_squares_error_to_pyerr)?;
        Ok(DurbinWatsonTestOutput {
            statistic: result.statistic,
            p_value: result.p_value,
            distribution: match method_value {
                DurbinWatsonMethod::Exact => "dw_exact",
                DurbinWatsonMethod::Normal => "normal",
            }
            .to_string(),
            nobs: result.nobs,
            method: match method_value {
                DurbinWatsonMethod::Exact => "exact",
                DurbinWatsonMethod::Normal => "normal",
            }
            .to_string(),
            alternative: match alternative_value {
                DurbinWatsonAlternative::Greater => "greater",
                DurbinWatsonAlternative::Less => "less",
                DurbinWatsonAlternative::TwoSided => "two-sided",
            }
            .to_string(),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_statistic_version_accepts_lm_and_f_case_insensitively() {
        assert_eq!(parse_statistic_version("lm").unwrap(), StatisticVersion::Lm);
        assert_eq!(parse_statistic_version("LM").unwrap(), StatisticVersion::Lm);
        assert_eq!(parse_statistic_version("f").unwrap(), StatisticVersion::F);
        assert_eq!(parse_statistic_version("F").unwrap(), StatisticVersion::F);
    }

    #[test]
    fn parse_statistic_version_rejects_unknown_value() {
        assert!(parse_statistic_version("chi2").is_err());
        assert!(parse_statistic_version("").is_err());
    }

    #[test]
    fn select_statistic_picks_the_requested_version() {
        let result = AuxRegressionTest {
            lm_statistic: 1.0,
            lm_p_value: 0.1,
            f_statistic: 2.0,
            f_p_value: 0.2,
            df: 3,
            f_df_denom: 11,
            aux_terms: vec!["const".to_string()],
            dropped_terms: Vec::new(),
        };
        assert_eq!(
            select_statistic(&result, StatisticVersion::Lm),
            (1.0, 0.1, None, "chi2".to_string())
        );
        assert_eq!(
            select_statistic(&result, StatisticVersion::F),
            (2.0, 0.2, Some(11), "f".to_string())
        );
    }
}
