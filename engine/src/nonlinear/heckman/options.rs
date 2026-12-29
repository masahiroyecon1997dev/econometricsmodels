//! `HeckmanCovType`・`HeckmanFitOptions`。

use crate::nonlinear::common::SolverType;
use crate::shared::group_codes::GroupCodes;

/// two-step推定量の標準誤差の種別。`Hc0`・`Hc1`・`Cluster`は、1段目のスコアと2段目の正規方程式を
/// 積み上げたモーメント条件のサンドイッチ分散。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeckmanCovType {
    /// Heckman(1979)の解析的な補正（1段目の推定誤差と不均一分散を反映する）。
    Classical,
    /// 不均一分散・定式化の誤りに頑健なサンドイッチ分散。
    Hc0,
    /// `Hc0`に小標本補正`n/(n-k)`を掛ける（`n`は全行数、`k`は両方の式の全パラメータ数）。
    Hc1,
    /// クラスターロバスト。小標本補正`G/(G-1)·(n-1)/(n-k)`を掛ける（`n`・`k`は`Hc1`と同じ）。
    Cluster {
        /// クラスターのグループ。全行（選択されない行を含む）の長さ`n`。`None`なら`fit`は
        /// `CommonError::MissingClusterColumn`を返す。
        groups: Option<GroupCodes>,
    },
}

impl HeckmanCovType {
    /// `Cluster`のクラスター数`G`。他の種類と、グループ未指定は`None`。
    pub(crate) fn n_clusters(&self) -> Option<usize> {
        match self {
            HeckmanCovType::Cluster {
                groups: Some(groups),
            } => Some(groups.n_groups()),
            _ => None,
        }
    }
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
