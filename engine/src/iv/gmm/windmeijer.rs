//! `cov_params`のWindmeijer（2005）補正（`GmmEstimator::fit_with_windmeijer`）。補正の代数は共有の
//! `shared::gmm_windmeijer`で、ここは`cov_type`との対応・小標本補正・全体Wald用の直交座標をつなぐ。
//!
//! 定義は`docs/methods/iv.md`、判断とその理由は`docs/spec/iv-spec.md`。

use faer::Mat;

use super::GmmType;
use super::sandwich::GmmCovariance;
use crate::iv::common::IvError;
use crate::linear::ols::CovType;
use crate::shared::covariance::{ResolvedHac, cluster_correction, time_ordering};
use crate::shared::error::CommonError;
use crate::shared::gmm::GmmSolution;
use crate::shared::gmm_weight::WeightType;
use crate::shared::gmm_windmeijer::windmeijer_cov_params;
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;

/// 補正が定義される`gmm_type`・`cov_type`の組み合わせかを確かめる。`windmeijer_cov_params`の
/// `Classical`の検査と二重なのは意図的（核は`fit`以外からも呼べる）。
/// 利用者向けの検証は`engine_pybind`が先に行うので、不適合はRust APIの誤用（`INTERNAL_ERROR`）。
///
/// - `gmm_type`は`TwoStep`で、`weight`は`Robust`・`Cluster`・`Hac`（`Classical`は`S`がスカラー倍に
///   しか依存せず補正が恒等的に0）。`OneStep`には2段階目が無く、`Iterated`は1段階目への依存が
///   補正の前提と違う。
/// - `cov_type`は重みと対応するもの（`Hc0`・`Hc1`↔`Robust`、`Cluster`↔`Cluster`、`Hac`↔`Hac`）。
///   補正は`Ω̂ = S`の効率的GMMの分散への補正なので、`Ω̂`が`S`と違う`cov_type`（`Classical`・`Hc2`・`Hc3`
///   や、別のクラスター・カーネル・バンド幅・時系列順）には定義されない。
pub(super) fn check_applicable(gmm_type: &GmmType, cov_type: &CovType) -> Result<(), IvError> {
    let GmmType::TwoStep { weight } = gmm_type else {
        return Err(not_applicable("the weight must come from a two-step GMM"));
    };
    let matches = match (weight, cov_type) {
        (WeightType::Robust, CovType::Hc0 | CovType::Hc1) => true,
        (WeightType::Cluster { groups: weight }, CovType::Cluster { groups: cov }) => weight == cov,
        (
            WeightType::Hac {
                kernel,
                bandwidth,
                time_order,
            },
            CovType::Hac {
                kernel: cov_kernel,
                bandwidth: cov_bandwidth,
                time_order: cov_time_order,
            },
        ) => kernel == cov_kernel && bandwidth == cov_bandwidth && time_order == cov_time_order,
        _ => false,
    };
    if matches {
        Ok(())
    } else {
        Err(not_applicable(
            "the weight type is not robust, cluster or hac, or cov_type does not match it",
        ))
    }
}

fn not_applicable(detail: &str) -> IvError {
    CommonError::internal(format!(
        "the Windmeijer correction is not defined here: {detail}"
    ))
    .into()
}

/// 補正済みの`cov_params = c · V_c`と、全体Waldの直交座標。`c`は`cov_type`の小標本補正
/// （`Hc1`は`n/(n-k)`、`Cluster`は`(G/(G-1))((n-1)/(n-k))`、`Hc0`・`Hac`は1。`V₂`・`V₁`は`S`に比例し
/// `D`は`S`のスケールに依らないので、`V_c`全体に掛けることは`S`に`c`を掛けるのと同じ）。
///
/// `weight_cluster_codes`は`validate_weight_type`が返した重みのグループ、`hac_used`は`gmm_iterate`が
/// 解決した重みのカーネルとバンド幅。`first_residuals`は1段階目の残差`ê₁`。
#[allow(clippy::too_many_arguments)]
pub(super) fn windmeijer_covariance(
    weight_type: &WeightType,
    cov_type: &CovType,
    weight_cluster_codes: Option<&GroupCodes>,
    hac_used: Option<(HacKernel, f64)>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    first_residuals: &Mat<f64>,
    solution: &GmmSolution,
    residuals: &Mat<f64>,
) -> Result<GmmCovariance, IvError> {
    let (n, k) = (x.nrows(), x.ncols());
    let hac = match (weight_type, hac_used) {
        (WeightType::Hac { time_order, .. }, Some((kernel, bandwidth))) => Some(ResolvedHac {
            kernel,
            bandwidth,
            order: time_ordering(time_order, n),
        }),
        _ => None,
    };
    let v_c = windmeijer_cov_params(
        weight_type,
        weight_cluster_codes,
        hac.as_ref(),
        z,
        x,
        y,
        first_residuals,
        solution,
        residuals,
    )?;
    let (factor, n_clusters) = match cov_type {
        CovType::Hc0 | CovType::Hac { .. } => (1.0, None),
        CovType::Hc1 => ((n as f64) / ((n - k) as f64), None),
        CovType::Cluster { groups } => {
            let groups = groups.as_ref().ok_or(CommonError::MissingClusterColumn {
                setting: crate::shared::error::ClusterSetting::CovType,
            })?;
            let n_groups = groups.n_groups();
            (cluster_correction(n_groups, n, k), Some(n_groups))
        }
        _ => return Err(not_applicable("cov_type has no matching weight matrix")),
    };
    let cov_params = Mat::from_fn(k, k, |a, b| factor * *v_c.get(a, b));
    let wald = solution.wald_coordinates_for(&cov_params);
    Ok(GmmCovariance {
        cov_params,
        wald,
        hac_used: hac.as_ref().map(|hac| (hac.kernel, hac.bandwidth)),
        n_clusters,
    })
}
