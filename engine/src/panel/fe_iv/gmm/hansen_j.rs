//! 固定効果つきGMMのHansen J過剰識別検定。
//!
//! `J = (Z̃'ẽ)'S⁻¹(Z̃'ẽ)`（`n`で割らない。計算は`shared::gmm::GmmSolution::hansen_j_test`。白色化した空間の内積）を`χ²(df)`と比べる。
//! `S`は点推定に使った重み行列（`weight_type`依存）で、`iv::gmm`と同じ定義。違いは尺度だけで、`Cluster`以外
//! （`OneStep`・`Classical`・`Robust`）の`S`を`n/(n − neffects)`倍する（`FeGmmType::s_scale`）。

use faer::Mat;

use crate::shared::error::CommonError;
use crate::shared::gmm::GmmSolution;

/// [`fe_hansen_j`]の戻り値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FeHansenJ {
    pub(super) statistic: f64,
    pub(super) p_value: f64,
    pub(super) df: usize,
}

/// 固定効果つきGMMのHansen J検定。`solution`は最終の係数の白色化した解（`J = ‖Z̃'ẽ‖²/c`を
/// 白色化した空間の内積で求める）、`residuals`は構造残差、`df = len(instruments) − len(x_endog)`は
/// 呼び出し側が決める（丁度識別・内生変数なしは検定が無いので呼ばない）。
///
/// `s_scale`は`S`に掛ける倍率（[`super::FeGmmType::s_scale`]）で、`J`は`1/s_scale`倍になる。
/// within変換後の残差の二乗和の期待値は`σ²(n − neffects)`なので、`n`で割った尺度の`S`（`Classical`の
/// `σ̂²Z̃'Z̃`、`Robust`の`Σ ẽ²z̃z̃'`）のままでは`J`が`n/(n − neffects)`倍に膨らみ、小さい`T`で棄却に偏る。
/// `Cluster`は、クラスターが個体を含むとき（個体自身か、個体を入れ子に含むより粗い列）`Σ_t z̃ẽ = Σ_t z̃ε`
/// （`z̃`は個体内で和0）なので補正しない。個体と交差するクラスター（時点など）では近似も成り立たない。
///
/// # Errors
/// `df`が0のとき（呼び出し側の誤り）。重みの特異性は点推定（`gmm_solve`）が先に報告する。
pub(super) fn fe_hansen_j(
    solution: &GmmSolution,
    residuals: &Mat<f64>,
    s_scale: f64,
    df: usize,
) -> Result<FeHansenJ, CommonError> {
    let test = solution.hansen_j_test(residuals, s_scale, df)?;
    Ok(FeHansenJ {
        statistic: test.statistic,
        p_value: test.p_value,
        df,
    })
}
