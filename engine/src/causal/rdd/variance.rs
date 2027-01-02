//! 閾値での値の分散。`V = Σ (ω_i ẽ_i)²`（`ẽ_i`は分散の種類ごとに補正した残差）。クラスターは
//! `V = c Σ_g (Σ_{i∈g} ω_i e_i)²`（`c`は小標本の補正）。

use crate::causal::common::CausalError;
use crate::shared::covariance::{HcScale, cluster_correction, cluster_meat, hc_scales};
use crate::shared::error::CommonError;

use super::local_fit::SideRow;
use super::options::CovType;

/// 片側の分散。`hc2`・`hc3`はてこ比が1の観測がないことを、`Cluster`はクラスターが2つ以上ある
/// ことを、呼び出し側が確かめていること。
pub(super) fn side_variance(row: &SideRow, cov_type: &CovType) -> Result<f64, CausalError> {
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
        CovType::Cluster { .. } => return cluster_variance(row),
    };
    let residuals = hc_scales(row.residuals.len(), |i| row.residuals[i], scale)?;
    Ok(row
        .influence
        .iter()
        .zip(residuals)
        .map(|(w, e)| (w * e).powi(2))
        .sum())
}

fn cluster_variance(row: &SideRow) -> Result<f64, CausalError> {
    let clusters = row
        .clusters
        .as_ref()
        .ok_or_else(|| CommonError::internal("the row has no cluster codes"))?;
    let (meat, n_clusters) = cluster_meat(&clusters.groups, 1, |i, _| {
        let member = clusters.members[i];
        row.influence[member] * row.residuals[member]
    });
    Ok(*meat.get(0, 0) * cluster_correction(n_clusters, row.n_used, row.n_params))
}

/// 処置（0/1）の段差や係数が0とみなせるか。処置は尺度が固定なので、絶対値で比べる。丸め誤差は
/// 観測数とともに増えるので、標準誤差の判定（[`is_rounding_noise`]）のように重みから尺度を作ると、
/// 大きいデータで数学的に0の段差をすり抜ける。
pub(super) fn is_zero_treatment_effect(value: f64) -> bool {
    value.abs() <= f64::EPSILON.sqrt()
}

/// `rows`の分散を足した標準誤差が、丸め誤差の大きさしかないか。残差が0でない観測があっても、
/// その重み`ω_i`が丸め誤差なら標準誤差は丸め誤差になり、クラスターの中で`ω_i e_i`が打ち消し合う
/// 場合も同じなので、残差だけを見る判定（[`SideRow::perfect_fit`]）では見つからない。尺度は、
/// `y`の丸め誤差が重み`ω`を通って標準誤差に入る大きさ。
pub(super) fn is_rounding_noise(std_error: f64, rows: &[&SideRow]) -> bool {
    let y_spread = rows
        .iter()
        .fold(0.0, |max, row| f64::max(max, row.y_spread));
    let scale: f64 = rows.iter().map(|row| squared_weights(row)).sum();
    std_error <= 64.0 * f64::EPSILON * scale.sqrt() * y_spread
}

/// 分散の項ごとの`|ω|`の2乗和。クラスターは和を取ってから2乗するので、和の中の`|ω|`を足して
/// から2乗する。
fn squared_weights(row: &SideRow) -> f64 {
    match &row.clusters {
        None => row.influence.iter().map(|w| w * w).sum(),
        Some(clusters) => {
            let mut sums = vec![0.0_f64; clusters.groups.n_groups()];
            for (&code, &member) in clusters.groups.codes().iter().zip(&clusters.members) {
                sums[code] += row.influence[member].abs();
            }
            sums.iter().map(|s| s * s).sum()
        }
    }
}
