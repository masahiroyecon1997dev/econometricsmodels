//! FE-2SLSのSargan過剰識別検定（`cov_type=Classical`）。

use faer::Mat;

use super::overid::FeOverIdTest;
use crate::shared::error::CommonError;
use crate::shared::instrumental_variables::sargan_test;
use crate::shared::overid_kind::OverIdKind;

/// within変換後のデータのSargan過剰識別検定。構造残差`e`を、変換後の全操作変数
/// `Z̃ = [x̃_exog, z̃]`に回帰した`e'Z̃(Z̃'Z̃)⁻¹Z̃'e / σ̂²`を`χ²(df)`と比べる。
///
/// **`σ̂² = e'e/(n − n_absorbed)`**。within変換後の残差の二乗和の期待値は`σ²(n − n_absorbed)`なので、
/// `n`で割ると統計量が`T/(T − 1)`倍（1-wayのとき）に膨らみ、小さい`T`で棄却に偏る
/// （名目5%に対し`T = 3`で約10〜12%）。`n_absorbed = 0`のIV本体は`e'e/n`で同じ式になる。
/// 構造係数`k`個の自由度は引かない（IV本体と同じ。漸近的には同じ）。
/// `fixest`（0.14.2）の`sargan`は`n(1 − SSR_r/SSR_null)`、つまり`σ̂² = e'e/n`の尺度なので、固定効果が
/// あると値が異なる。
///
/// `n_absorbed`は`absorbed_parameters`の数え方（連結成分が複数ある不均衡な2-wayでは実際のランクより
/// 多い）なので、その場合は統計量がわずかに小さい（保守的な）側にずれる。
///
/// 等分散（古典的）前提。`cov_type`がそれ以外のときは`overid.rs`がHansen Jにする。
/// `df = len(instruments) − len(x_endog)`は呼び出し側が決める（丁度識別は検定が無いので呼ばない）。
/// `z_tilde.nrows() > n_absorbed`は呼び出し側（`fit_fe_two_sls`の自由度の検査）が保証する。
///
/// 分子は`Z̃`のQR分解で求める（`Z̃'Z̃`を作らない）ので、`z_tilde`を1回複製する（`Z̃`は第一段階の
/// 設計行列で、呼び出し側が持ち続ける）。`Z̃`のフルカラムランクは第一段階が検証済み。
///
/// # Errors
/// `df == 0`、または形の不一致のとき`CommonError::Internal`。呼び出し側が丁度識別を先に除き、`Z̃`と
/// 残差は同じ行数なので到達しない。
pub(super) fn fe_sargan_test(
    z_tilde: &Mat<f64>,
    residuals: &Mat<f64>,
    ssr: f64,
    n_absorbed: usize,
    df: usize,
) -> Result<FeOverIdTest, CommonError> {
    debug_assert!(z_tilde.nrows() > n_absorbed);
    let sigma2 = ssr / (z_tilde.nrows() - n_absorbed) as f64;
    let test = sargan_test(z_tilde.clone(), residuals, sigma2, df)?;
    Ok(FeOverIdTest {
        kind: OverIdKind::Sargan,
        statistic: test.statistic,
        p_value: test.p_value,
        df,
    })
}
