//! Tobitの分離のLPに渡す行。
//!
//! 打ち切りの有無が分離している（有限の最尤推定量が存在しない）必要十分条件は、係数の変化方向
//! `θ ≠ 0`で
//!
//! ```text
//! xᵢ'θ = 0   （非打ち切りの観測）
//! xᵢ'θ ≤ 0   （下限`lower`に打ち切られた観測）
//! xᵢ'θ ≥ 0   （上限`upper`に打ち切られた観測）
//! ```
//!
//! を全観測で満たし、打ち切られた観測のどれかが厳密な不等号になるものが存在すること。`β+tθ`に
//! 沿って、非打ち切りの項（`σ`を固定すると`xᵢ'β`について狭義凹で、動かすと必ず減る）は変わらず、
//! 打ち切りの項`log Φ((lower-xᵢ'β)/σ)`等は減らない（厳密な不等号の観測では増え続ける）ので、有限の
//! 最大化点は存在しない。逆に、そのような`θ`が無ければ尤度は`β`の無限遠で下がる。`σ`はこの方向の
//! 影響を受けないので条件に現れない。Logit/Probitの符号条件（`Zθ ≥ 0`）と違い、非打ち切りの観測には
//! 等式が要る。
//!
//! 等式は、観測ごとに`+xᵢ`の行と`-xᵢ`の行の2本の不等式`uᵣ'θ ≥ 0`にして表す。下限に打ち切られた観測は
//! `-xᵢ`の行だけ、上限に打ち切られた観測は`+xᵢ`の行だけを置く（もう1本は無効）。目的関数の係数
//! `Σᵣ uᵣ`では非打ち切りの観測の2本が打ち消し合い、打ち切られた観測の和だけが残る。分離の有無の
//! 判定（最大マージン`>1e-6`）はLP（`lp.rs`）がそのまま行う。
//!
//! `x`は`ColumnScale`の平均を引いて標準偏差で割る。切片ありでは`fit()`が最適化に使う標準化と同じで、
//! 切片の列はそのまま。平均を引いても分離の有無は変わらないが、引かないと、平均が標準偏差に比べて
//! 大きい列があるときに行がほぼ平行になって見逃す（`rows.rs`の`SignedRows`と同じ）。切片なしでは
//! 平均を引けないので、`fit()`は直交座標`Q`を恒等変換で渡す（分離の有無は列の線形変換で変わらない）。
//! 標準化後の行列は複製せず、渡された`x`から都度計算する。前提: 設計行列が列フルランクで
//! あること（そうでないと`xᵢ'θ`が恒等的に0になる`θ`が分離と判定される）。ランクチェックの後に呼ぶ。

use faer::Mat;
use std::borrow::Cow;

use super::rows::{BLOCK_ROWS, SeparationRows, column_values};
use crate::nonlinear::common::ColumnScale;

/// Tobitの分離のLPの行。行`r`は観測`r/2`の`+xᵢ`の行（`r`が偶数）または`-xᵢ`の行（奇数）。
pub(super) struct CensoredRows<'a> {
    /// `x`の列。
    columns: Vec<Cow<'a, [f64]>>,
    /// 列ごとの平均（切片ありのときの切片以外の列。それ以外は0）。
    means: Vec<f64>,
    inv_std: Vec<f64>,
    /// 行ごとの`±1/‖x_stdᵢ‖`。無効な行（`x`が零ベクトル・非有限、打ち切りの向きと逆の行）は`0.0`。
    row_scale: Vec<f64>,
    /// `Σᵣ uᵣ`。
    objective: Vec<f64>,
}

impl<'a> CensoredRows<'a> {
    pub(super) fn new(
        x: &'a Mat<f64>,
        scale: &ColumnScale,
        y: &Mat<f64>,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Self {
        let n = x.nrows();
        let columns: Vec<_> = (0..x.ncols()).map(|j| column_values(x, j)).collect();
        let means = scale.means().to_vec();
        let inv_std: Vec<f64> = scale.stds().iter().map(|s| 1.0 / s).collect();

        let mut norm_sq = vec![0.0_f64; n];
        for ((column, &mean), &inv) in columns.iter().zip(&means).zip(&inv_std) {
            for (acc, &xv) in norm_sq.iter_mut().zip(column.iter()) {
                let v = (xv - mean) * inv;
                *acc += v * v;
            }
        }

        let mut row_scale = vec![0.0_f64; 2 * n];
        // 観測ごとの`uᵣ`の和の係数（非打ち切りは0）。
        let mut net_weight = vec![0.0_f64; n];
        for i in 0..n {
            let norm = norm_sq[i].sqrt();
            if !(norm > 0.0 && norm.is_finite()) {
                continue;
            }
            let inv_norm = 1.0 / norm;
            let value = *y.get(i, 0);
            if lower.is_some_and(|l| value == l) {
                row_scale[2 * i + 1] = -inv_norm;
                net_weight[i] = -inv_norm;
            } else if upper.is_some_and(|u| value == u) {
                row_scale[2 * i] = inv_norm;
                net_weight[i] = inv_norm;
            } else {
                row_scale[2 * i] = inv_norm;
                row_scale[2 * i + 1] = -inv_norm;
            }
        }
        let objective = columns
            .iter()
            .zip(&means)
            .zip(&inv_std)
            .map(|((column, &mean), &inv)| {
                inv * column
                    .iter()
                    .zip(&net_weight)
                    .map(|(&xv, &w)| (xv - mean) * w)
                    .sum::<f64>()
            })
            .collect();
        Self {
            columns,
            means,
            inv_std,
            row_scale,
            objective,
        }
    }
}

impl SeparationRows for CensoredRows<'_> {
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
        // `start`は偶数（`BLOCK_ROWS`の倍数）なので、行のブロックは観測の境界から始まる。
        let first_obs = start / 2;
        let n_obs = out.len().div_ceil(2);
        let mut dots = [0.0_f64; BLOCK_ROWS / 2];
        let dots = &mut dots[..n_obs];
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
        for (k, a) in out.iter_mut().enumerate() {
            *a = dots[k / 2] * self.row_scale[start + k];
        }
    }

    fn unit_row(&self, r: usize) -> Vec<f64> {
        let i = r / 2;
        self.columns
            .iter()
            .zip(&self.means)
            .zip(&self.inv_std)
            .map(|((column, &mean), &inv)| (column[i] - mean) * inv * self.row_scale[r])
            .collect()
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
    fn blockwise_margins_and_objective_match_the_unit_rows() {
        // 複数のブロックにまたがり、末尾のブロックが短い観測数（行数は偶数）。
        let n = BLOCK_ROWS + 7;
        let mut rng = Lcg(5);
        let a: Vec<f64> = (0..n).map(|_| 3.0 + rng.next_unit()).collect();
        let b: Vec<f64> = (0..n).map(|_| 10.0 * rng.next_unit()).collect();
        // 0は下限・1は上限に打ち切られ、それ以外は非打ち切り。
        let y: Vec<f64> = (0..n).map(|i| [0.0, 1.0, 0.5][i % 3]).collect();
        let x = design(&[&a, &b]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = CensoredRows::new(&x, &scale, &y, Some(0.0), Some(1.0));

        let theta = [0.3, -0.7, 0.2];
        let margins = rows.margins(&theta);
        assert_eq!(margins.len(), 2 * n);
        let mut objective = [0.0; 3];
        for (r, &margin) in margins.iter().enumerate() {
            let (i, side) = (r / 2, r % 2);
            let expect_active = match i % 3 {
                0 => side == 1,
                1 => side == 0,
                _ => true,
            };
            assert_eq!(rows.is_active(r), expect_active, "row {r}: active");
            if !rows.is_active(r) {
                assert_eq!(margin, 0.0, "row {r}");
                continue;
            }
            let u = rows.unit_row(r);
            let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "row {r}: norm {norm}");
            let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
            assert!((margin - dot).abs() < 1e-12, "row {r}: {margin} vs {dot}");
            for (o, v) in objective.iter_mut().zip(&u) {
                *o += v;
            }
        }
        for (a, b) in objective.iter().zip(rows.objective()) {
            assert!((a - b).abs() < 1e-9, "objective {a} vs {b}");
        }
    }

    /// 行の有効・無効と符号を、打ち切りの境界の組ごとに固定する。観測は順に
    /// 下限（0）・上限（1）・内部（0.5）。
    fn active_rows(lower: Option<f64>, upper: Option<f64>, has_intercept: bool) -> Vec<bool> {
        let a = [1.0, 2.0, 3.0];
        let x = if has_intercept {
            design(&[&a])
        } else {
            Mat::from_fn(3, 1, |i, _| a[i])
        };
        let y = response(&[0.0, 1.0, 0.5]);
        let (_, scale) = standardize_columns(&x, has_intercept);
        let rows = CensoredRows::new(&x, &scale, &y, lower, upper);
        (0..rows.n_rows()).map(|r| rows.is_active(r)).collect()
    }

    #[test]
    fn rows_follow_the_censoring_side_of_each_observation() {
        // 各観測の行は（`+x`の行, `-x`の行）。下限は`-x`だけ、上限は`+x`だけ、内部は両方。
        let both = [false, true, true, false, true, true];
        assert_eq!(active_rows(Some(0.0), Some(1.0), true), both);
        assert_eq!(active_rows(Some(0.0), Some(1.0), false), both);
        // 上限が無いと、`y=1`は内部の観測として両方の行が有効になる。
        assert_eq!(
            active_rows(Some(0.0), None, true),
            [false, true, true, true, true, true]
        );
        // 下限が無いと、`y=0`は内部の観測になる。
        assert_eq!(
            active_rows(None, Some(1.0), true),
            [true, true, true, false, true, true]
        );
    }

    #[test]
    fn zero_rows_are_inactive_and_have_zero_margin() {
        // 切片なしで`x=0`の観測は零ベクトルの行になり、制約にもマージンにも使わない。
        let x = Mat::from_fn(3, 1, |i, _| [0.0, 2.0, 3.0][i]);
        let y = response(&[0.5, 0.0, 0.5]);
        let (_, scale) = standardize_columns(&x, false);
        let rows = CensoredRows::new(&x, &scale, &y, Some(0.0), None);
        assert!(!rows.is_active(0) && !rows.is_active(1));
        assert_eq!(rows.margins(&[1.0])[..2], [0.0, 0.0]);
    }

    /// 走査のマージンは、平均の大きい列でも単位行との内積に一致する。平均を和の後に引くと、
    /// 丸め誤差が違反判定の許容幅を超える。
    #[test]
    fn blockwise_margins_keep_precision_with_a_large_column_mean() {
        let n = 64;
        let mut rng = Lcg(11);
        let a: Vec<f64> = (0..n).map(|_| 1e12 + rng.next_unit()).collect();
        let y: Vec<f64> = (0..n).map(|i| [0.0, 1.0, 0.5][i % 3]).collect();
        let x = design(&[&a]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = CensoredRows::new(&x, &scale, &y, Some(0.0), Some(1.0));
        let theta = [0.3, -0.7];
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
