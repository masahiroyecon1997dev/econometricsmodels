//! FEIVの単体テストが共有するオプション。

use engine::panel::fe::FeAbsorption;

use super::options::FEIVOptions;

/// 既定値の`FEIVOptions`（2SLS・`cov_type="classical"`）。
pub(super) fn default_options() -> FEIVOptions {
    FEIVOptions {
        estimator: "2sls".to_string(),
        cov_type: "classical".to_string(),
        confidence_level: 0.95,
        cluster: None,
        dk_time: None,
        dk_bandwidth: None,
        dk_kernel: None,
        gmm_type: None,
        gmm_weight_type: None,
        gmm_max_iter: None,
        gmm_tol: None,
        raise_on_non_convergence: None,
        tol: FeAbsorption::default().tol,
        max_iter: 10000,
        windmeijer: false,
    }
}

/// [`default_options`]の`estimator="gmm"`版。
pub(super) fn gmm_options() -> FEIVOptions {
    FEIVOptions {
        estimator: "gmm".to_string(),
        ..default_options()
    }
}
