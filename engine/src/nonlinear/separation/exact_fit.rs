//! Tobitの`σ→0`の退化（尤度が非有界）を判定するLPに渡す行。
//!
//! 非打ち切りの観測を厳密に当てはめる係数`β`があり、打ち切られた観測がその当てはめと矛盾しない
//! （下限に打ち切られた観測は`xᵢ'β ≤ lower`、上限は`xᵢ'β ≥ upper`）なら、`σ→0`で非打ち切りの
//! 項`-log σ`が発散し、打ち切りの項は有界のままなので、有限の最尤推定量は存在しない。条件は
//! 等式と不等式のアフィン制約なので、尺度の変数`t`を足して同次化する:
//!
//! ```text
//! xᵢ'β - t·yᵢ = 0   （非打ち切りの観測）
//! t·lower - xᵢ'β ≥ 0   （下限に打ち切られた観測）
//! xᵢ'β - t·upper ≥ 0   （上限に打ち切られた観測）
//! ```
//!
//! を満たす`(β, t)`で`t > 0`のものがあれば退化している（`β/t`が元の条件の解）。`t`の最大化は
//! 原点が許容解の錐のLPで、分離検出（`censored.rs`）と同じ制約生成で解ける。`t = 0`の解は
//! 分離の方向なので、判定は`t`の値だけで行い、分離は`censored.rs`が別に判定する。
//!
//! **座標**: `x`の列は`fit()`の標準化と同じく平均を引いて標準偏差で割り（切片なしでは引かない）、
//! 切片ありのときは`y`・`lower`・`upper`に共通の定数（`y`の平均）を引く。切片の列が吸収するので
//! 厳密な当てはめの有無は変わらず、`y`の平均が標準偏差に比べて桁違いに大きいデータでも
//! 切片の係数が`O(1)`になる（箱`[-1,1]`が`t`を押さえつけて退化を見逃すのを避ける）。
//!
//! 等式は`censored.rs`と同じく、観測ごとに`+`の行と`-`の行の2本の不等式で表す。`yᵢ`・`lower`・
//! `upper`は`fit()`が最適化に使うスケーリングをした値。`t`は`θ`の最後の成分。前提: 設計行列が
//! 列フルランクであること。

use faer::Mat;
use std::borrow::Cow;

use super::rows::{BLOCK_ROWS, SeparationRows, column_values};
use crate::nonlinear::common::ColumnScale;

/// 厳密な当てはまりのLPの行。行`r`は観測`r/2`の`+`の行（`r`が偶数）または`-`の行（奇数）。
pub(super) struct ExactFitRows<'a> {
    columns: Vec<Cow<'a, [f64]>>,
    inv_std: Vec<f64>,
    /// 列ごとの平均（切片ありのときの切片以外の列。それ以外は0）。
    means: Vec<f64>,
    /// 観測ごとの、`t`にかかる右辺の値（非打ち切りは`yᵢ`、下限は`lower`、上限は`upper`。
    /// いずれもスケーリング後）。行の中では`-bᵢ`が`t`の係数になる。
    rhs_value: Vec<f64>,
    /// 行ごとの`±1/‖(x_stdᵢ, bᵢ)‖`。無効な行（零ベクトル・非有限、打ち切りの向きと逆の行）は`0.0`。
    row_scale: Vec<f64>,
    /// 目的関数（`t`の係数だけが1）。
    objective: Vec<f64>,
}

impl<'a> ExactFitRows<'a> {
    /// `y`・`lower`・`upper`は元のスケール（観測の分類用）、`y_std`・`lower_std`・`upper_std`は
    /// スケーリング後の値。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        x: &'a Mat<f64>,
        scale: &ColumnScale,
        y: &Mat<f64>,
        lower: Option<f64>,
        upper: Option<f64>,
        y_std: &Mat<f64>,
        lower_std: Option<f64>,
        upper_std: Option<f64>,
    ) -> Self {
        let n = x.nrows();
        let k = x.ncols();
        let columns: Vec<_> = (0..k).map(|j| column_values(x, j)).collect();
        let inv_std: Vec<f64> = scale.stds().iter().map(|s| 1.0 / s).collect();

        let mut rhs_value = vec![0.0_f64; n];
        // 0: 非打ち切り（両方の行）、-1: 下限（奇数の行だけ）、+1: 上限（偶数の行だけ）。
        let mut side = vec![0_i8; n];
        for i in 0..n {
            let value = *y.get(i, 0);
            if lower.is_some_and(|l| value == l) {
                rhs_value[i] = lower_std.unwrap_or(0.0);
                side[i] = -1;
            } else if upper.is_some_and(|u| value == u) {
                rhs_value[i] = upper_std.unwrap_or(0.0);
                side[i] = 1;
            } else {
                rhs_value[i] = *y_std.get(i, 0);
            }
        }

        // 切片の列が吸収するので、`y`と境界から共通の定数を引いてよい。
        if scale.has_intercept() && n > 0 {
            let shift = rhs_value.iter().sum::<f64>() / n as f64;
            for b in &mut rhs_value {
                *b -= shift;
            }
        }
        let means = scale.means().to_vec();

        let mut norm_sq = rhs_value.iter().map(|b| b * b).collect::<Vec<_>>();
        for ((column, &inv), &mean) in columns.iter().zip(&inv_std).zip(&means) {
            for (acc, &xv) in norm_sq.iter_mut().zip(column.iter()) {
                let v = (xv - mean) * inv;
                *acc += v * v;
            }
        }

        let mut row_scale = vec![0.0_f64; 2 * n];
        for i in 0..n {
            let norm = norm_sq[i].sqrt();
            if !(norm > 0.0 && norm.is_finite()) {
                continue;
            }
            let inv_norm = 1.0 / norm;
            match side[i] {
                -1 => row_scale[2 * i + 1] = -inv_norm,
                1 => row_scale[2 * i] = inv_norm,
                _ => {
                    row_scale[2 * i] = inv_norm;
                    row_scale[2 * i + 1] = -inv_norm;
                }
            }
        }
        let mut objective = vec![0.0_f64; k + 1];
        objective[k] = 1.0;
        Self {
            columns,
            inv_std,
            means,
            rhs_value,
            row_scale,
            objective,
        }
    }
}

impl SeparationRows for ExactFitRows<'_> {
    fn n_rows(&self) -> usize {
        self.row_scale.len()
    }

    fn rows_per_observation(&self) -> usize {
        2
    }

    fn is_active(&self, r: usize) -> bool {
        self.row_scale[r] != 0.0
    }

    fn margins_into(&self, theta: &[f64], start: usize, out: &mut [f64]) {
        let k = self.columns.len();
        let first_obs = start / 2;
        let n_obs = out.len().div_ceil(2);
        let mut dots = [0.0_f64; BLOCK_ROWS / 2];
        let dots = &mut dots[..n_obs];
        // 平均は要素ごとに引く（和の後に引くと、平均の大きい列で桁落ちする）。
        for (((column, &mean), &inv), &t) in self
            .columns
            .iter()
            .zip(&self.means)
            .zip(&self.inv_std)
            .zip(theta)
        {
            let w = inv * t;
            if w == 0.0 {
                continue;
            }
            for (acc, &xv) in dots.iter_mut().zip(&column[first_obs..first_obs + n_obs]) {
                *acc += (xv - mean) * w;
            }
        }
        let scale_t = theta[k];
        for (acc, &b) in dots
            .iter_mut()
            .zip(&self.rhs_value[first_obs..first_obs + n_obs])
        {
            *acc -= b * scale_t;
        }
        for (m, a) in out.iter_mut().enumerate() {
            *a = dots[m / 2] * self.row_scale[start + m];
        }
    }

    fn unit_row(&self, r: usize) -> Vec<f64> {
        let i = r / 2;
        let mut row: Vec<f64> = self
            .columns
            .iter()
            .zip(&self.inv_std)
            .zip(&self.means)
            .map(|((column, &inv), &mean)| (column[i] - mean) * inv * self.row_scale[r])
            .collect();
        row.push(-self.rhs_value[i] * self.row_scale[r]);
        row
    }

    fn objective(&self) -> &[f64] {
        &self.objective
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::nonlinear::common::standardize_columns;

    #[test]
    fn blockwise_margins_match_the_unit_rows() {
        let n = BLOCK_ROWS + 5;
        let mut rng = Lcg(11);
        let a: Vec<f64> = (0..n).map(|_| 10.0 * rng.next_unit()).collect();
        let y: Vec<f64> = (0..n).map(|i| [0.0, 1.0, 0.5][i % 3]).collect();
        let x = design(&[&a]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = ExactFitRows::new(
            &x,
            &scale,
            &y,
            Some(0.0),
            Some(1.0),
            &y,
            Some(0.0),
            Some(1.0),
        );
        let theta = [0.3, -0.7, 0.4];
        let margins = rows.margins(&theta);
        for (r, &margin) in margins.iter().enumerate() {
            if !rows.is_active(r) {
                assert_eq!(margin, 0.0, "row {r}");
                continue;
            }
            let u = rows.unit_row(r);
            let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "row {r}: norm {norm}");
            let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
            assert!((margin - dot).abs() < 1e-12, "row {r}: {margin} vs {dot}");
        }
    }

    /// 走査のマージンは、平均の大きい列でも単位行との内積に一致する。平均を和の後に引くと、
    /// 丸め誤差が違反判定の許容幅を超えて、判定が完了しなくなる。
    #[test]
    fn blockwise_margins_keep_precision_with_a_large_column_mean() {
        let n = 64;
        let mut rng = Lcg(11);
        let a: Vec<f64> = (0..n).map(|_| 1e12 + rng.next_unit()).collect();
        let y: Vec<f64> = (0..n).map(|i| [0.0, 1.0, 0.5][i % 3]).collect();
        let x = design(&[&a]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = ExactFitRows::new(
            &x,
            &scale,
            &y,
            Some(0.0),
            Some(1.0),
            &y,
            Some(0.0),
            Some(1.0),
        );
        let theta = [0.3, -0.7, 0.4];
        for (r, &margin) in rows.margins(&theta).iter().enumerate() {
            if !rows.is_active(r) {
                continue;
            }
            let u = rows.unit_row(r);
            let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
            assert!((margin - dot).abs() < 1e-12, "row {r}: {margin} vs {dot}");
        }
    }
}
