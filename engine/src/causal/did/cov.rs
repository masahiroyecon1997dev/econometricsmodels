//! 影響関数からの標準誤差・共分散・推論の値。

use faer::Mat;

use super::att_gt::EffectInference;
use crate::shared::covariance::cluster_meat;
use crate::shared::group_codes::GroupCodes;
use crate::shared::inference::compute_inference_stat;
use crate::shared::normal::StandardNormal;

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

/// 複数の推定値の共分散行列。`psi`は`(単位数, 推定値の数)`で、列が各推定値の影響関数。
/// 尺度と`clusters`の意味は[`std_error`]と同じ。
pub(super) fn covariance(psi: &Mat<f64>, clusters: Option<&GroupCodes>) -> Mat<f64> {
    let (n, k) = (psi.nrows(), psi.ncols());
    let meat = match clusters {
        None => psi.transpose() * psi,
        Some(groups) => cluster_meat(groups, k, |unit, a| *psi.get(unit, a)).0,
    };
    let scale = (n as f64).powi(2);
    Mat::from_fn(k, k, |a, b| *meat.get(a, b) / scale)
}

/// 標準誤差`std_error`が、丸め誤差の範囲で0か。
///
/// 群内の変化がすべて同じ値のときや、群や対照がそれぞれ1つのクラスターに収まるとき、
/// 標準誤差は数学的には0だが、浮動小数点では`1e-16`程度の値になりうる。そのまま検定すると
/// 巨大な統計量になる。`scale`（比較した値の大きさ）の`64 × 機械イプシロン`倍以下を0とする。
/// 丸め誤差は値の大きさで決まり件数に依存しない（群の平均の補正）ので、判定は`y`の単位、
/// 件数、比較に使わない行に依らない。
fn is_zero_up_to_rounding(std_error: f64, scale: f64) -> bool {
    std_error <= 64.0 * f64::EPSILON * scale
}

/// 推定値の推論の値。標準誤差が丸め誤差の範囲で0なら、検定できないので`None`。
pub(super) fn inference(
    effect: f64,
    std_error: f64,
    scale: f64,
    critical_value: f64,
) -> Option<EffectInference> {
    (!is_zero_up_to_rounding(std_error, scale)).then(|| EffectInference {
        std_error,
        stat: compute_inference_stat(&StandardNormal, effect, std_error, critical_value),
    })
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

    #[test]
    fn covariance_has_the_squared_std_errors_on_its_diagonal() {
        let columns = [[3.0, -2.0, 1.0, 5.0], [1.0, 1.0, -1.0, 2.0]];
        let psi = Mat::from_fn(4, 2, |i, j| columns[j][i]);
        let labels: Vec<String> = ["a", "b", "a", "b"].iter().map(|s| s.to_string()).collect();
        let groups = GroupCodes::from_labels_without_keys(&labels);

        for clusters in [None, Some(&groups)] {
            let cov = covariance(&psi, clusters);

            for (j, column) in columns.iter().enumerate() {
                let se = std_error(column, clusters);
                assert!((cov.get(j, j).sqrt() - se).abs() < 1e-15);
            }
            assert_eq!(cov.get(0, 1), cov.get(1, 0));
        }
        // 個体を独立とみなすと、(3-2-1+10)/16。
        assert_eq!(*covariance(&psi, None).get(0, 1), 10.0 / 16.0);
    }
}
