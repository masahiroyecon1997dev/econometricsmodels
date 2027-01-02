//! 閾値での値の分散。`V = Σ (ω_i ẽ_i)²`（`ẽ_i`は分散の種類ごとに補正した残差）。

use crate::causal::common::CausalError;
use crate::shared::covariance::{HcScale, hc_scales};

use super::local_fit::SideRow;
use super::options::CovType;

/// 片側の分散。`hc2`・`hc3`はてこ比が1の観測がないことを呼び出し側が確かめていること。
pub(super) fn side_variance(row: &SideRow, cov_type: CovType) -> Result<f64, CausalError> {
    let scale = match cov_type {
        CovType::Nn | CovType::Hc0 => HcScale::Hc0,
        CovType::Hc1 => HcScale::Hc1 {
            factor: (row.n_used as f64 / (row.n_used - row.n_params) as f64).sqrt(),
        },
        CovType::Hc2 => HcScale::Hc2 {
            leverage: &row.leverage,
        },
        CovType::Hc3 => HcScale::Hc3 {
            leverage: &row.leverage,
        },
    };
    let residuals = hc_scales(row.residuals.len(), |i| row.residuals[i], scale)?;
    Ok(row
        .influence
        .iter()
        .zip(residuals)
        .map(|(w, e)| (w * e).powi(2))
        .sum())
}
