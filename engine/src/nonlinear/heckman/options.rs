//! `HeckmanCovType`・`HeckmanFitOptions`。

use crate::nonlinear::common::SolverType;

/// two-step推定量の標準誤差の種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeckmanCovType {
    /// Heckman(1979)の解析的な補正（1段目の推定誤差と不均一分散を反映する）。
    Classical,
}

/// `HeckmanEstimator::fit`のオプション。
#[derive(Debug, Clone)]
pub struct HeckmanFitOptions {
    /// 1段目のProbitのソルバー。
    pub solver: SolverType,
    /// 1段目のProbitの最大反復回数。
    pub max_iter: i64,
    /// 1段目のProbitの収束判定閾値。
    pub tol: f64,
    /// `true`なら1段目が収束しない（または分離がある）ときエラーにする。`false`ならそのまま2段目へ
    /// 進み、結果の`converged`を`false`にする。
    pub raise_on_non_convergence: bool,
    /// 標準誤差の種別。
    pub cov_type: HeckmanCovType,
    /// 信頼区間の信頼水準、`(0, 1)`の範囲。
    pub confidence_level: f64,
}
