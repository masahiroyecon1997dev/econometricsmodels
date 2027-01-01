//! 順序モデルの説明変数の標準化スケール（`CenteredScale`）。切片が無くても平均を引く。

use faer::Mat;

use crate::nonlinear::common::standardize::column_mean_and_std;

/// 切片の無い順序モデル（閾値が切片の役割をする）の、説明変数の標準化スケール（平均と標準偏差）。
///
/// 説明変数`x`（切片列なし、`k`列）を`x̃ⱼ = (xⱼ - x̄ⱼ)/stdⱼ`に標準化する。パラメータは傾き`β`（`k`個）の
/// 後に閾値`τ`（`c`個）が並ぶ。`x'β = x̃'β̃ + x̄'β`なので、`τⱼ - x'β = τ̃ⱼ - x̃'β̃`となる対応は
///
/// - 傾き: `βₘ = β̃ₘ/stdₘ`
/// - 閾値: `τⱼ = τ̃ⱼ + Σₘ x̄ₘβₘ`（全閾値が同じ量だけ平行移動する）
///
/// で、尤度は厳密に同じ（再パラメータ化）。平均を引く理由は[`ColumnScale`](crate::nonlinear::common::ColumnScale)の切片ありと同じ
/// （平均の大きい列が閾値の方向とほぼ共線になり、標準化後のHessianが悪条件になる）。切片の代わりに
/// 閾値が平均を吸収するので、切片が無くても逆変換が成り立つ。
///
/// 標準偏差0の列（定数列）は`std`を`1.0`のままにする（順序モデルは定数列を最適化の前に弾く）。
#[derive(Debug, Clone)]
pub(crate) struct CenteredScale {
    means: Vec<f64>,
    stds: Vec<f64>,
}

impl CenteredScale {
    /// `x`（切片列なし）の各列の平均・標準偏差を求める。
    pub(crate) fn fit(x: &Mat<f64>) -> Self {
        let (means, stds) = (0..x.ncols())
            .map(|j| {
                let (mean, sd) = column_mean_and_std(x, j);
                (mean, if sd > 0.0 { sd } else { 1.0 })
            })
            .unzip();
        Self { means, stds }
    }

    /// `x`を標準化する: `x̃ᵢⱼ = (xᵢⱼ - x̄ⱼ)/stdⱼ`。`fit`と同じ列構成の行列に適用する。
    pub(crate) fn standardize(&self, x: &Mat<f64>) -> Mat<f64> {
        debug_assert_eq!(
            x.ncols(),
            self.stds.len(),
            "pass a matrix with the same columns as `fit`"
        );
        Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
            (*x.get(i, j) - self.means[j]) / self.stds[j]
        })
    }

    /// 列ごとの平均（分離検出の行の中心化に使う）。
    pub(crate) fn means(&self) -> &[f64] {
        &self.means
    }

    /// 列ごとの標準偏差（分離検出の行の尺度に使う）。
    pub(crate) fn stds(&self) -> &[f64] {
        &self.stds
    }

    /// 標準化空間のパラメータ`(β̃, τ̃)`から元のスケールの`(β, τ)`への線形変換の行列`J`
    /// （`θ = Jθ̃`、`(k+c)×(k+c)`）。`β`の行は`diag(1/std)`、`τⱼ`の行は傾きの列に`x̄ₘ/stdₘ`、
    /// 自分の列に`1`。
    fn param_jacobian(&self, n_cutpoints: usize) -> Mat<f64> {
        let k = self.stds.len();
        Mat::from_fn(k + n_cutpoints, k + n_cutpoints, |i, m| {
            if i == m {
                if i < k { 1.0 / self.stds[i] } else { 1.0 }
            } else if i >= k && m < k {
                self.means[m] / self.stds[m]
            } else {
                0.0
            }
        })
    }

    /// 標準化空間のパラメータ`(β̃, τ̃)`を元のスケールへ戻す（構造体のdocコメントの式）。
    /// 長さ`k`以降は全て閾値として扱う。
    pub(crate) fn destandardize_params(&self, params_std: &[f64]) -> Vec<f64> {
        let k = self.stds.len();
        let (slopes_std, cutpoints_std) = params_std.split_at(k.min(params_std.len()));
        let slopes: Vec<f64> = slopes_std
            .iter()
            .zip(&self.stds)
            .map(|(b, s)| b / s)
            .collect();
        let shift: f64 = slopes.iter().zip(&self.means).map(|(b, m)| b * m).sum();
        slopes
            .iter()
            .copied()
            .chain(cutpoints_std.iter().map(|t| t + shift))
            .collect()
    }

    /// 標準化空間の共分散行列`cov_std`を元のスケールへ戻す（`J Σ Jᵀ`。理由は
    /// [`destandardize_cov_params`](crate::nonlinear::common::destandardize_cov_params)のdocコメントと同じ）。
    pub(crate) fn destandardize_cov_params(&self, cov_std: &Mat<f64>) -> Mat<f64> {
        let n_cutpoints = cov_std.nrows().saturating_sub(self.stds.len());
        let j = self.param_jacobian(n_cutpoints);
        &j * cov_std * j.transpose()
    }

    /// 元のスケールのパラメータを標準化空間へ変換する（`destandardize_params`の逆。限界効果は
    /// 標準化した座標で求める）。
    pub(crate) fn standardize_params(&self, params: &[f64]) -> Vec<f64> {
        let k = self.stds.len();
        let (slopes, cutpoints) = params.split_at(k);
        let shift: f64 = slopes.iter().zip(&self.means).map(|(b, m)| b * m).sum();
        slopes
            .iter()
            .zip(&self.stds)
            .map(|(b, s)| b * s)
            .chain(cutpoints.iter().map(|t| t - shift))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centered_input() -> Mat<f64> {
        Mat::from_fn(5, 2, |i, j| {
            [
                [10.0, 1.0],
                [12.0, 0.0],
                [15.0, 1.0],
                [11.0, 1.0],
                [17.0, 0.0],
            ][i][j]
        })
    }

    /// 標準化した列は平均0・分散1で、パラメータの往復（標準化→逆変換）は元に戻る。
    /// 線形予測子の差`τⱼ - x'β`は標準化空間でも同じ値になる（再パラメータ化）。
    #[test]
    fn centered_scale_round_trips_and_preserves_the_cutpoint_differences() {
        let x = centered_input();
        let scale = CenteredScale::fit(&x);
        let x_std = scale.standardize(&x);
        for j in 0..2 {
            let col: Vec<f64> = (0..5).map(|i| *x_std.get(i, j)).collect();
            let mean = col.iter().sum::<f64>() / 5.0;
            let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 5.0;
            assert!(mean.abs() < 1e-12 && (var - 1.0).abs() < 1e-12, "{j}");
        }

        let params = vec![0.4, -1.3, -2.0, 0.5, 3.0];
        let params_std = scale.standardize_params(&params);
        let back = scale.destandardize_params(&params_std);
        for (a, b) in params.iter().zip(&back) {
            assert!((a - b).abs() < 1e-12, "{params:?} vs {back:?}");
        }
        for i in 0..5 {
            let xb = params[0] * *x.get(i, 0) + params[1] * *x.get(i, 1);
            let xb_std = params_std[0] * *x_std.get(i, 0) + params_std[1] * *x_std.get(i, 1);
            for j in 2..5 {
                assert!(((params[j] - xb) - (params_std[j] - xb_std)).abs() < 1e-12);
            }
        }
    }

    /// 共分散の逆変換は、ヤコビアン`J`（`θ = Jθ̃`）を差分で求めた行列と一致する`JΣJᵀ`。
    #[test]
    fn centered_scale_destandardizes_the_covariance_with_the_finite_difference_jacobian() {
        let scale = CenteredScale::fit(&centered_input());
        let base = vec![0.1, 0.2, -1.0, 0.0, 1.0];
        let numeric_j = Mat::from_fn(5, 5, |i, m| {
            let mut bumped = base.clone();
            bumped[m] += 1.0;
            scale.destandardize_params(&bumped)[i] - scale.destandardize_params(&base)[i]
        });
        let j = scale.param_jacobian(3);
        for a in 0..5 {
            for b in 0..5 {
                assert!(
                    (*j.get(a, b) - *numeric_j.get(a, b)).abs() < 1e-12,
                    "({a},{b})"
                );
            }
        }
        let cov_std = Mat::from_fn(5, 5, |a, b| if a == b { 1.0 + a as f64 } else { 0.1 });
        let expected = &numeric_j * &cov_std * numeric_j.transpose();
        let cov = scale.destandardize_cov_params(&cov_std);
        for a in 0..5 {
            for b in 0..5 {
                assert!(
                    (*cov.get(a, b) - *expected.get(a, b)).abs() < 1e-12,
                    "({a},{b})"
                );
            }
        }
    }
}
