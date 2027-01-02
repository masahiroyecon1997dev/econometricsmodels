//! 固定効果つきGMMのC統計量（difference-in-Hansen統計量）。
//!
//! 定義と計算は`iv::gmm`と共有する`shared::gmm_c_statistic`（`Z_full`・`Z_c`の2通りの推定、`S_e`の
//! 部分行列`S_c`を重みにした`J_c`、`C = J_e − J_c`の`χ²(|B|)`検定）で、within変換した行列に適用する。
//! 疑わしい変数を利用者が選ぶ事後診断なので`fit()`では計算せず、呼び出し時に`input`をwithin変換し直す
//! （推定量は変換後の行列を持たない）。`fit()`の`cov_type`には依存せず、`S_e`の種類は`weight`で
//! 明示する（`OneStep`相当は`Classical`）。`cue`が`Some`のときは`J_e`・`J_c`をCUEの最小値にする
//! （`fit()`が`gmm_type="cue"`のときの呼び出し側が、`fit()`と同じ`gmm_max_iter`・`gmm_tol`で渡す）。
//!
//! `Classical`・`Robust`の重みでは`S_e`を`n/(n − neffects)`倍する（`FeWeightType::s_scale`。
//! `fe_hansen_j`と同じ理由と規則）。`J_e`・`J_c`が同じ`S_e`から作られるので、`C`は補正なしの
//! `(n − neffects)/n`倍になる。`Cluster`の`S`は補正しない（`hansen_j.rs`参照）。
//!
//! 検査は軽いものから重いものへ並べる。`cue`の設定値を最初に調べ、続いて固定効果の設定値・操作変数の数・singleton・生の定数列（`check_before_within`）
//! の次に、`target`だけで決まる検査（空の`target`・順序条件・添字。列数だけで判定できる）、その後に全列の
//! within変換とその後の検査（自由度・変換後の分散ゼロ。`transform_and_check`）、最後に`weight`の検査
//! （クラスター列・クラスター数など、行列が要るもの）を行う。`target`が不正なときに重い変換を払わず、
//! `InsufficientInstruments`は`CStatisticNothingToTest`より先に報告する（`fit`と同じ）。

use faer::Mat;

use super::FeWeightType;
use crate::panel::common::PanelError;
use crate::panel::fe::{FeAbsorption, FeEffects};
use crate::panel::fe_iv::common::{
    FeIvInput, PrepareFor, WithinPrepared, check_before_within, mat_from_columns,
    structural_fit_is_perfect, transform_and_check,
};
use crate::shared::gmm_c_statistic::{
    CStatistic, CStatisticMatrices, CStatisticSettings, CStatisticTarget, CueSettings,
    gmm_c_statistic, validate_c_statistic_target,
};

/// 固定効果つきGMMのC統計量。`target`の添字は`x_endog`・`instruments`の列の位置（昇順・重複なし）。
///
/// # Errors
/// - `cue`の`max_iter`・`tol`が範囲外なら`CommonError::InvalidGmmMaxIter`・`InvalidGmmTol`
///   （他の検査より先）
/// - `prepare_within`の検査（`FeGmmEstimator::fit`と同じ。操作変数の数・singleton・定数列・自由度・
///   `absorption`など）。`confidence_level`は使わない。`target`の検査は、変換より前の検査の後、全列の
///   within変換の前に行う。
/// - `CommonError::CStatisticNothingToTest`・`CStatisticTooManyTestedInstruments`（変換の前）・
///   `CStatisticUndefined`（`shared::gmm_c_statistic::gmm_c_statistic`と同じ。クラスター数が`Z_full`の
///   列数に足りない（`cue`が`Some`なら列数以下の）場合を含む）
/// - `weight`の`Cluster`の列の長さが観測数と違うとき`CommonError::ClusterDimensionMismatch`等
/// - `target`の添字が範囲外・重複なら`CommonError::Internal`（呼び出し側の誤り）
pub fn fe_gmm_c_statistic(
    input: &FeIvInput,
    effects: FeEffects,
    absorption: &FeAbsorption,
    target: &CStatisticTarget,
    weight: &FeWeightType,
    cue: Option<CueSettings>,
) -> Result<CStatistic, PanelError> {
    crate::shared::parallelism::ensure_serial();
    // 核も同じ検査をするが、within変換より前に返す。
    if let Some(cue) = &cue {
        cue.validate()?;
    }

    let n = input.nobs();
    let WithinPrepared {
        tilde,
        noise,
        neffects,
        exog_range,
        endog_range,
        instrument_range,
        ..
    } = {
        let levels = check_before_within(input, effects, absorption, None)?;
        validate_c_statistic_target(target, input.k_endog(), input.k_instruments())?;
        transform_and_check(input, levels, absorption, PrepareFor::CStatistic)?
    };

    let column = |range: &std::ops::Range<usize>| -> Mat<f64> {
        let columns: Vec<&[f64]> = tilde[range.clone()].iter().map(Vec::as_slice).collect();
        mat_from_columns(n, &columns)
    };
    let y = mat_from_columns(n, &[tilde[0].as_slice()]);
    let (x_exog, x_endog, instruments) = (
        column(&exog_range),
        column(&endog_range),
        column(&instrument_range),
    );

    let sst_within: f64 = tilde[0].iter().map(|v| v * v).sum();
    // 変換後の列は行列に写したので、核が`Z_full`などを作る前に手放す。
    drop(tilde);
    let is_perfect = |beta0: &Mat<f64>, ssr0: f64| {
        structural_fit_is_perfect(input, beta0, ssr0, sst_within, noise)
    };
    let s_scale = weight.s_scale(n, neffects);
    let c_statistic = gmm_c_statistic(
        &CStatisticMatrices {
            y: &y,
            x_exog: &x_exog,
            x_endog: &x_endog,
            instruments: &instruments,
        },
        target,
        &CStatisticSettings {
            weight: &weight.to_weight_type(),
            s_scale,
            cue,
            is_perfect_fit: &is_perfect,
        },
    )?;
    Ok(c_statistic)
}
