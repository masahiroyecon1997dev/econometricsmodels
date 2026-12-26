//! `cov_params`のWindmeijer（2005）補正（`FeGmmEstimator::fit_with_windmeijer`）。補正の代数は共有の
//! `shared::gmm_windmeijer`をwithin変換後の行列で呼ぶだけで、ここは`cov_type`との対応・小標本補正・全体Wald用の
//! 直交座標をつなぐ（`iv::gmm`の`windmeijer.rs`に対応）。
//!
//! 定義は`docs/methods/fe_iv.md`、判断とその理由は`docs/spec/fe-iv-spec.md`。

use faer::Mat;

use super::{FeGmmType, FeWeightType};
use crate::panel::common::{PanelCovType, PanelError, PanelMomentInput, panel_moment_factor};
use crate::panel::fe::FeCovType;
use crate::shared::error::CommonError;
use crate::shared::gmm::GmmSolution;
use crate::shared::gmm_weight::WeightType;
use crate::shared::gmm_windmeijer::windmeijer_cov_params;
use crate::shared::group_codes::GroupCodes;
use crate::shared::orthonormal::WaldCoordinates;

/// 補正が定義される`gmm_type`・`cov_type`の組み合わせかを確かめる。
/// 利用者向けの検証は`engine_pybind`が先に行うので、不適合はRust APIの誤用（`INTERNAL_ERROR`）。
///
/// - `gmm_type`は`TwoStep`で、`weight`は`Robust`・`Cluster`（理由は`iv::gmm`の同じ関数と同じ）。
/// - `cov_type`は重みと対応するもの（`Hc1`↔`Robust`、同じグループの`Cluster`↔`Cluster`）。固定効果つきGMMに
///   `Hc0`は無い。
pub(super) fn check_applicable(
    gmm_type: &FeGmmType,
    cov_type: &FeCovType,
) -> Result<(), PanelError> {
    let FeGmmType::TwoStep { weight } = gmm_type else {
        return Err(not_applicable("the weight must come from a two-step GMM"));
    };
    let matches = match (weight, cov_type) {
        (FeWeightType::Robust, PanelCovType::Hc1) => true,
        (FeWeightType::Cluster { groups: weight }, PanelCovType::Cluster { groups: cov }) => {
            cov.as_ref() == Some(weight)
        }
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(not_applicable(
            "the weight type is not robust or cluster, or cov_type does not match it",
        ))
    }
}

fn not_applicable(detail: &str) -> PanelError {
    CommonError::internal(format!(
        "the Windmeijer correction is not defined here: {detail}"
    ))
    .into()
}

/// [`fe_windmeijer_covariance`]の結果。
pub(super) struct FeWindmeijerCovariance {
    /// 補正済みの`cov_params = c · V_c`。
    pub(super) cov_params: Mat<f64>,
    /// 全体Waldの直交座標。
    pub(super) wald: WaldCoordinates,
    /// `cov_type=Cluster`のとき、クラスター数`G`。
    pub(super) n_clusters: Option<usize>,
}

/// 補正済みの`cov_params = c · V_c`と、全体Waldの直交座標。`c`は補正なしの`Ω̂`に掛けているのと同じ
/// 小標本補正（`panel_moment_factor`。丸識別で補正の有無が一致する）。
///
/// `z`・`x`・`y`はwithin変換後の行列、`first_residuals`は1段階目の残差`ê₁`。`moment`は`Ω̂`の計算に渡すのと
/// 同じ自由度・効果の情報（`z`は行数だけを使い、`ztz`・`residuals`は使わない）。
#[allow(clippy::too_many_arguments)]
pub(super) fn fe_windmeijer_covariance(
    weight_type: &WeightType,
    cov_type: &FeCovType,
    moment: &PanelMomentInput<'_>,
    weight_cluster_codes: Option<&GroupCodes>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    first_residuals: &Mat<f64>,
    solution: &GmmSolution,
    residuals: &Mat<f64>,
) -> Result<FeWindmeijerCovariance, PanelError> {
    // `cov_type`の検証（クラスター数など）を、補正の計算より先に行う。
    let (factor, n_clusters) = panel_moment_factor(cov_type, moment)?;
    let v_c = windmeijer_cov_params(
        weight_type,
        weight_cluster_codes,
        None,
        z,
        x,
        y,
        first_residuals,
        solution,
        residuals,
    )?;
    let k = x.ncols();
    let cov_params = Mat::from_fn(k, k, |a, b| factor * *v_c.get(a, b));
    let wald = solution.wald_coordinates_for(&cov_params);
    Ok(FeWindmeijerCovariance {
        cov_params,
        wald,
        n_clusters,
    })
}
