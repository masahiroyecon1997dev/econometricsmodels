//! 影響関数からの標準誤差。

use crate::shared::covariance::cluster_meat;
use crate::shared::group_codes::GroupCodes;

/// 抽出の単位ごとの影響関数`psi`（`ATT̂ - ATT ≈ Σψ_i / n`）から標準誤差を求める。
/// 単位を独立とみなすと`sqrt(Σψ_i²) / n`、クラスターを独立とみなすと
/// `sqrt(Σ_c (Σ_{i∈c} ψ_i)²) / n`。小標本の補正はしない。
///
/// `clusters`は単位ごとのコード（長さは単位数）。
pub(super) fn std_error(psi: &[f64], clusters: Option<&GroupCodes>) -> f64 {
    let sum_of_squares = match clusters {
        None => psi.iter().map(|p| p * p).sum::<f64>(),
        Some(groups) => {
            let (meat, _) = cluster_meat(groups, 1, |unit, _| psi[unit]);
            *meat.get(0, 0)
        }
    };
    sum_of_squares.sqrt() / psi.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robust_std_error_is_the_root_sum_of_squares_over_n() {
        let se = std_error(&[3.0, -2.0, -3.0, 2.0], None);

        assert_eq!(se, 26.0_f64.sqrt() / 4.0);
    }

    #[test]
    fn cluster_std_error_sums_the_entities_within_each_cluster() {
        // クラスターaは個体0と2、bは個体1と3。
        let labels: Vec<String> = ["a", "b", "a", "b"].iter().map(|s| s.to_string()).collect();
        let groups = GroupCodes::from_labels_without_keys(&labels);

        let se = std_error(&[3.0, -2.0, 1.0, 5.0], Some(&groups));

        assert_eq!(se, (4.0_f64 * 4.0 + 3.0 * 3.0).sqrt() / 4.0);
    }
}
