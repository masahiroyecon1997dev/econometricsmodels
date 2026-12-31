//! 多項ロジットの分離のLPに渡す行。
//!
//! 有限の最尤推定量が存在しない必要十分条件は、基準カテゴリの`d`を0として、全観測`i`と全ての
//! `j ≠ yᵢ`で
//!
//! ```text
//! xᵢ'(d_{yᵢ} - d_j) ≥ 0
//! ```
//!
//! を満たす`(d_0, ..., d_{J-2}) ≠ 0`が存在すること（基準の選び方に依らない）。対数尤度は凹で上に
//! 有界で、この方向に沿ってはどの観測の確率も下がらず、どれかが厳密に正なら尤度が増え続ける。
//! `J = 2`では2値モデルの分離条件と一致する。
//!
//! 観測ごとに`J-1`本の行`(e_{yᵢ} - e_j) ⊗ x̃ᵢ`（基準の成分は落とす）を置き、単位長にそろえる。
//! `x̃`はフィットと同じく列を標準化したもの。切片ありでは列の平均も引く（切片の列が平均を吸収する
//! ので錐は線形同型に写るだけで分離の有無は変わらず、平均の大きい列があるときにLPが速い）。
//! 切片なしでは引けない。標準化後の行列は複製せず、元の`x`から都度計算し、平均は要素ごとに引く。
//!
//! 前提: `x`の列は線形独立（ランク検査の後に呼ぶ。落ちていると、`x̃'d`が恒等的に0になる非自明な
//! `d`が分離と判定される）。

use faer::Mat;
use std::borrow::Cow;

use super::rows::{BLOCK_ROWS, SeparationRows, column_values};

/// 多項ロジットの分離のLPの行。行`r`は観測`r / (J-1)`の、`r % (J-1)`番目の「観測されなかった
/// カテゴリ」との比較。
pub(super) struct MultinomialRows<'a> {
    /// `x`の列。
    columns: Vec<Cow<'a, [f64]>>,
    /// 列ごとに引く値（切片の列と、切片なしのモデルは0）。
    means: &'a [f64],
    inv_std: Vec<f64>,
    /// 観測ごとのカテゴリ（方程式の番号`0..J-1`。基準カテゴリは`J-1`）。
    outcome: &'a [usize],
    /// 方程式の数`J-1`。
    n_equations: usize,
    /// 観測ごとの`1/‖x̃ᵢ‖`。零ベクトル・非有限なら`0.0`（その観測の行は制約にしない）。
    inv_norm: Vec<f64>,
    /// `Σᵣ uᵣ`（長さは`(J-1)k`）。
    objective: Vec<f64>,
}

impl<'a> MultinomialRows<'a> {
    pub(super) fn new(
        x: &'a Mat<f64>,
        means: &'a [f64],
        stds: &[f64],
        outcome: &'a [usize],
        n_equations: usize,
    ) -> Self {
        debug_assert_eq!(means.len(), x.ncols(), "one mean per column of x");
        debug_assert_eq!(stds.len(), x.ncols(), "one scale per column of x");
        debug_assert_eq!(outcome.len(), x.nrows(), "one outcome per observation");
        debug_assert!(outcome.iter().all(|&c| c <= n_equations));
        let columns: Vec<_> = (0..x.ncols()).map(|j| column_values(x, j)).collect();
        let mut rows = Self {
            columns,
            means,
            inv_std: stds.iter().map(|s| 1.0 / s).collect(),
            outcome,
            n_equations,
            inv_norm: vec![0.0; x.nrows()],
            objective: Vec::new(),
        };
        rows.fill_norms();
        rows.objective = rows.sum_of_unit_rows();
        rows
    }

    fn k(&self) -> usize {
        self.columns.len()
    }

    fn fill_norms(&mut self) {
        for (block, norms) in self.inv_norm.chunks_mut(BLOCK_ROWS).enumerate() {
            let start = block * BLOCK_ROWS;
            let range = start..start + norms.len();
            for ((column, &mean), &inv) in self.columns.iter().zip(self.means).zip(&self.inv_std) {
                for (acc, &xv) in norms.iter_mut().zip(&column[range.clone()]) {
                    let v = (xv - mean) * inv;
                    *acc += v * v;
                }
            }
            for value in norms.iter_mut() {
                *value = if *value > 0.0 && value.is_finite() {
                    1.0 / value.sqrt()
                } else {
                    0.0
                };
            }
        }
    }

    /// 行の番号から`(観測, 観測されたカテゴリ, 比べるカテゴリ)`。
    fn row_categories(&self, r: usize) -> (usize, usize, usize) {
        let i = r / self.n_equations;
        let t = r % self.n_equations;
        let observed = self.outcome[i];
        // 観測されたカテゴリを飛ばした`t`番目。
        let other = if t < observed { t } else { t + 1 };
        (i, observed, other)
    }

    /// `(e_c - e_j) ⊗ x̃ᵢ`を単位長にする係数。基準の成分は落ちるので、長さは両方が基準以外なら
    /// `√2‖x̃ᵢ‖`、片方が基準なら`‖x̃ᵢ‖`。
    fn row_scale(&self, i: usize, observed: usize, other: usize) -> f64 {
        if observed < self.n_equations && other < self.n_equations {
            self.inv_norm[i] * std::f64::consts::FRAC_1_SQRT_2
        } else {
            self.inv_norm[i]
        }
    }

    fn sum_of_unit_rows(&self) -> Vec<f64> {
        let (n, k, m) = (self.outcome.len(), self.k(), self.n_equations);
        let mut sums = vec![0.0; m * k];
        let block_size = BLOCK_ROWS.min(n);
        // 観測ごと・方程式ごとの`x̃ᵢ`の係数。
        let mut weights = vec![0.0; block_size * m];
        for start in (0..n).step_by(BLOCK_ROWS) {
            let len = block_size.min(n - start);
            weights.fill(0.0);
            for r in start * m..(start + len) * m {
                let (i, observed, other) = self.row_categories(r);
                let scale = self.row_scale(i, observed, other);
                if observed < m {
                    weights[observed * block_size + i - start] += scale;
                }
                if other < m {
                    weights[other * block_size + i - start] -= scale;
                }
            }
            for a in 0..m {
                let weights = &weights[a * block_size..a * block_size + len];
                for ((sum, column), &mean) in sums[a * k..(a + 1) * k]
                    .iter_mut()
                    .zip(&self.columns)
                    .zip(self.means)
                {
                    *sum = column[start..start + len]
                        .iter()
                        .zip(weights)
                        .fold(*sum, |acc, (&xv, &w)| acc + (xv - mean) * w);
                }
            }
        }
        for (sum, &inv) in sums.iter_mut().zip(self.inv_std.iter().cycle()) {
            *sum *= inv;
        }
        sums
    }
}

impl SeparationRows for MultinomialRows<'_> {
    fn n_rows(&self) -> usize {
        self.n_equations * self.outcome.len()
    }

    fn rows_per_observation(&self) -> usize {
        self.n_equations
    }

    fn is_active(&self, r: usize) -> bool {
        self.inv_norm[r / self.n_equations] != 0.0
    }

    /// `BLOCK_ROWS`は`J-1`で割り切れないことがあるので、ブロックの端の観測は行が分かれる。
    fn margins_into(&self, theta: &[f64], start: usize, out: &mut [f64]) {
        if out.is_empty() {
            return;
        }
        let (k, m) = (self.k(), self.n_equations);
        let first = start / m;
        let last = (start + out.len() - 1) / m;
        let n_observations = last - first + 1;
        // このブロックにかかる観測の`x̃ᵢ'd_a`（方程式ごとに連続）。
        let mut index = vec![0.0; n_observations * m];
        for (a, index) in index.chunks_mut(n_observations).enumerate() {
            for (((column, &mean), &inv), &d) in self
                .columns
                .iter()
                .zip(self.means)
                .zip(&self.inv_std)
                .zip(&theta[a * k..(a + 1) * k])
            {
                let w = inv * d;
                if w == 0.0 {
                    continue;
                }
                for (value, &xv) in index.iter_mut().zip(&column[first..=last]) {
                    *value += (xv - mean) * w;
                }
            }
        }
        for (r, margin) in (start..).zip(out.iter_mut()) {
            let (i, observed, other) = self.row_categories(r);
            let value = |a: usize| {
                if a < m {
                    index[a * n_observations + i - first]
                } else {
                    0.0
                }
            };
            *margin = (value(observed) - value(other)) * self.row_scale(i, observed, other);
        }
    }

    fn unit_row(&self, r: usize) -> Vec<f64> {
        let (k, m) = (self.k(), self.n_equations);
        let (i, observed, other) = self.row_categories(r);
        let scale = self.row_scale(i, observed, other);
        let mut row = vec![0.0; m * k];
        for (c, ((column, &mean), &inv)) in self
            .columns
            .iter()
            .zip(self.means)
            .zip(&self.inv_std)
            .enumerate()
        {
            let value = (column[i] - mean) * inv * scale;
            if observed < m {
                row[observed * k + c] = value;
            }
            if other < m {
                row[other * k + c] = -value;
            }
        }
        row
    }

    fn objective(&self) -> &[f64] {
        &self.objective
    }
}

#[cfg(test)]
mod tests {
    use super::super::SeparationVerdict;
    use super::super::lp::{
        detect_multinomial_separation, detect_separation, detect_separation_with_dual_simplex,
    };
    use super::super::test_support::*;
    use super::*;
    use crate::nonlinear::common::ColumnScale;
    use crate::shared::linear_program::DenseSimplex;

    /// 切片+`k`変数のデータ。`slope_scale`が大きいほど、カテゴリが説明変数で分かれる（`None`は
    /// 雑音なしで、線形予測子が最大のカテゴリになる＝完全分離）。
    fn simulated(
        n: usize,
        k: usize,
        n_categories: usize,
        slope_scale: Option<f64>,
        seed: u64,
    ) -> (Mat<f64>, Vec<usize>) {
        let mut rng = Lcg(seed);
        let x = Mat::from_fn(n, k + 1, |_, j| {
            let v = rng.next_unit();
            if j == 0 { 1.0 } else { v }
        });
        let beta: Vec<f64> = (0..n_categories * (k + 1))
            .map(|_| rng.next_unit())
            .collect();
        let outcome = (0..n)
            .map(|i| {
                let utility = |c: usize, noise: f64| {
                    let eta: f64 = (0..=k).map(|j| *x.get(i, j) * beta[c * (k + 1) + j]).sum();
                    slope_scale.unwrap_or(1.0) * eta + noise
                };
                (0..n_categories)
                    .map(|c| {
                        // Gumbelの誤差を足した最大は、多項ロジットの確率に従う。
                        let u = 0.5 * (rng.next_unit() + 1.0);
                        let noise = match slope_scale {
                            Some(_) => -(-(u.max(1e-12)).ln()).ln(),
                            None => 0.0,
                        };
                        (c, utility(c, noise))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(0, |(c, _)| c)
            })
            .collect();
        (x, outcome)
    }

    fn rows_of<'a>(
        x: &'a Mat<f64>,
        scale: &'a ColumnScale,
        outcome: &'a [usize],
        n_equations: usize,
    ) -> MultinomialRows<'a> {
        MultinomialRows::new(x, scale.means(), scale.stds(), outcome, n_equations)
    }

    fn is_separated(x: &Mat<f64>, outcome: &[usize], n_equations: usize) -> bool {
        let scale = ColumnScale::fit(x, true);
        let rows = rows_of(x, &scale, outcome, n_equations);
        detect_separation_with_dual_simplex(&rows).unwrap() == SeparationVerdict::Separated
    }

    /// ブロックの境界が観測の途中に来ても、走査の値と目的関数は単位長の行から作ったものと一致する。
    #[test]
    fn blockwise_margins_and_objective_match_the_unit_rows() {
        let (x, outcome) = simulated(BLOCK_ROWS / 2 + 7, 2, 4, Some(1.0), 3);
        assert!(!BLOCK_ROWS.is_multiple_of(3));
        let scale = ColumnScale::fit(&x, true);
        let rows = rows_of(&x, &scale, &outcome, 3);
        assert_eq!(rows.n_rows(), 3 * x.nrows());
        assert!(rows.n_rows() > BLOCK_ROWS);

        let theta: Vec<f64> = (0..9).map(|j| 0.1 * j as f64 - 0.4).collect();
        let margins = rows.margins(&theta);
        let mut objective = [0.0; 9];
        for (r, &margin) in margins.iter().enumerate() {
            let u = rows.unit_row(r);
            let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "row {r}: norm {norm}");
            let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
            assert!((margin - dot).abs() < 1e-12, "row {r}: {margin} vs {dot}");
            for (sum, v) in objective.iter_mut().zip(&u) {
                *sum += v;
            }
        }
        for (a, b) in objective.iter().zip(rows.objective()) {
            assert!((a - b).abs() < 1e-9, "objective {a} vs {b}");
        }
    }

    /// 行は観測されたカテゴリと他のカテゴリの比較で、基準の成分は落ちる。
    #[test]
    fn a_row_compares_the_observed_category_with_one_other_category() {
        let x = Mat::from_fn(3, 1, |_, _| 1.0);
        let scale = ColumnScale::fit(&x, true);
        // 方程式2個（基準は番号2）。観測のカテゴリは0, 1, 2。
        let outcome = [0, 1, 2];
        let rows = rows_of(&x, &scale, &outcome, 2);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let expected = [
            [h, -h],
            [1.0, 0.0],
            [-h, h],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ];
        for (r, expected) in expected.iter().enumerate() {
            assert!(rows.is_active(r));
            for (a, b) in rows.unit_row(r).iter().zip(expected) {
                assert!((a - b).abs() < 1e-15, "row {r}");
            }
        }
    }

    /// 2カテゴリは2値モデルの分離の判定と一致する。
    #[test]
    fn two_categories_match_the_binary_check() {
        let mut seen = [false; 2];
        for (n, slope, seed) in [(40, Some(1.0), 1), (40, Some(30.0), 2), (60, None, 3)] {
            let (x, outcome) = simulated(n, 2, 2, slope, seed);
            let y = Mat::from_fn(n, 1, |i, _| f64::from(outcome[i] == 0));
            let scale = ColumnScale::fit(&x, true);
            let binary = detect_separation(&x, &scale, &y, &DenseSimplex).unwrap();
            let separated = is_separated(&x, &outcome, 1);
            assert_eq!(separated, binary == SeparationVerdict::Separated);
            seen[usize::from(separated)] = true;
        }
        assert_eq!(seen, [true, true]);
    }

    #[test]
    fn detects_complete_separation_and_accepts_overlapping_data() {
        for (n_categories, seed) in [(3, 11), (5, 12), (10, 13)] {
            let (x, outcome) = simulated(600, 3, n_categories, None, seed);
            assert!(
                is_separated(&x, &outcome, n_categories - 1),
                "{n_categories}"
            );
            let (x, outcome) = simulated(600, 3, n_categories, Some(1.0), seed);
            assert!(
                !is_separated(&x, &outcome, n_categories - 1),
                "{n_categories}"
            );
        }
    }

    /// ダミーが1の観測が1つのカテゴリだけに現れる準完全分離は、そのカテゴリが基準でも基準以外でも
    /// 検出する。
    #[test]
    fn detects_quasi_complete_separation_of_a_single_category() {
        let n = 90;
        for separated_category in 0..3 {
            let x = Mat::from_fn(n, 3, |i, j| match j {
                0 => 1.0,
                1 => f64::from(i < 9),
                _ => ((i * 37 % 101) as f64) / 50.0 - 1.0,
            });
            // ダミーが1の観測は`separated_category`だけ。残りは3カテゴリが混在する。
            let outcome: Vec<usize> = (0..n)
                .map(|i| if i < 9 { separated_category } else { i % 3 })
                .collect();
            assert!(is_separated(&x, &outcome, 2), "{separated_category}");

            // ダミーが1の観測に別のカテゴリが1つでもあれば分離しない（カテゴリ3つとも混ぜる）。
            let mixed: Vec<usize> = (0..n)
                .map(|i| if i < 9 { i % 3 } else { (i + 1) % 3 })
                .collect();
            assert!(!is_separated(&x, &mixed, 2), "{separated_category}");
        }
    }

    /// 変数が180個（`J=10`・説明変数19個と切片）でも、分離の有無にかかわらず判定が終わる。
    #[test]
    fn handles_180_variables() {
        for (slope, separated) in [(Some(1.0), false), (None, true)] {
            let (x, outcome) = simulated(1500, 19, 10, slope, 5);
            assert_eq!(is_separated(&x, &outcome, 9), separated);
        }
    }

    /// `x`の区間でカテゴリが決まるデータに、両方の境界を`overlap`だけ越える観測を1つずつ足す。
    /// `overlap>0`なら有限の最尤推定量がある。重なりが大きければ分離とみなさず、LPの閾値
    /// （マージン`1e-6`）に届かないほど小さければ分離とみなす。
    #[test]
    fn overlapping_observations_are_flagged_only_when_the_overlap_is_tiny() {
        let data = |overlap: f64| {
            let mut x: Vec<f64> = (-200..200).map(|i| 0.01 * f64::from(i)).collect();
            let mut outcome: Vec<usize> = x
                .iter()
                .map(|&v| usize::from(v >= -1.0) + usize::from(v >= 1.0))
                .collect();
            // 下の区間の右端より左に中央のカテゴリを、中央の右端より左に上のカテゴリを置く。
            x.extend([-1.01 - overlap, 0.99 - overlap]);
            outcome.extend([1, 2]);
            let x = Mat::from_fn(x.len(), 2, |i, j| if j == 0 { 1.0 } else { x[i] });
            (x, outcome)
        };
        for overlap in [1e-1, 1e-2, 1e-3] {
            let (x, outcome) = data(overlap);
            assert!(!is_separated(&x, &outcome, 2), "overlap={overlap}");
        }
        for overlap in [1e-7, 1e-9, 1e-12] {
            let (x, outcome) = data(overlap);
            assert!(is_separated(&x, &outcome, 2), "overlap={overlap}");
        }
    }

    /// ほぼ同じ列（相対差`1e-8`）があるデータ。双対の単体法だけでは数値的に完了しないことがあるので、
    /// 解き直しを含む判定が、ほぼ同じ列を除いたデータと同じ結果になることを確かめる。
    #[test]
    fn near_duplicate_columns_do_not_stop_the_check() {
        let mut dual_failures = 0;
        for (n_categories, k, seed) in [(10, 5, 1), (10, 5, 2), (5, 20, 2), (3, 20, 2)] {
            let (x, outcome) = simulated(200, k, n_categories, Some(1.0), seed);
            let mut rng = Lcg(seed + 100);
            let extra: Vec<f64> = (0..x.nrows())
                .map(|i| *x.get(i, 1) + 1e-8 * rng.next_unit())
                .collect();
            let with_duplicate = Mat::from_fn(x.nrows(), x.ncols() + 1, |i, j| {
                if j < x.ncols() {
                    *x.get(i, j)
                } else {
                    extra[i]
                }
            });
            let scale = ColumnScale::fit(&with_duplicate, true);
            let rows = rows_of(&with_duplicate, &scale, &outcome, n_categories - 1);
            assert_eq!(
                detect_multinomial_separation(&rows),
                Ok(SeparationVerdict::NotSeparated),
                "J={n_categories}, k={k}, seed={seed}"
            );
            assert!(!is_separated(&x, &outcome, n_categories - 1));
            dual_failures += usize::from(detect_separation_with_dual_simplex(&rows).is_err());
        }
        // 解き直しを通らなくなったら、このテストは解き直しを守れていない。
        assert!(dual_failures > 0, "no case needs the second check");
    }

    /// 切片なしで`x`が全て0の観測は制約にならない。
    #[test]
    fn ignores_all_zero_rows_without_an_intercept() {
        let x = Mat::from_fn(7, 1, |i, _| [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5][i]);
        let outcome = [0, 0, 0, 1, 1, 2, 2];
        let scale = ColumnScale::fit(&x, false);
        let rows = rows_of(&x, &scale, &outcome, 2);
        assert!(!rows.is_active(0));
        assert!(!rows.is_active(1));
        assert!(rows.is_active(2));
        assert_eq!(
            detect_separation_with_dual_simplex(&rows).unwrap(),
            SeparationVerdict::NotSeparated
        );
    }

    /// 制約生成の判定が、全行を一度に制約に入れて解いた判定と一致する。
    #[test]
    fn matches_solving_with_all_rows_at_once() {
        use super::super::dual_simplex::DualSimplex;

        let mut seen = [false; 2];
        for trial in 0..8 {
            // 傾きが大きいほど分離に近づく。
            let slope = [1.0, 8.0, 40.0, 400.0][trial % 4];
            let (x, outcome) = simulated(500, 3, 4, Some(slope), 40 + trial as u64);
            let scale = ColumnScale::fit(&x, true);
            let rows = rows_of(&x, &scale, &outcome, 3);
            let c = rows.objective();
            let c_scale = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let scaled: Vec<f64> = c.iter().map(|v| v / c_scale).collect();
            let mut lp = DualSimplex::new(&scaled, 1.0).unwrap();
            for r in 0..rows.n_rows() {
                let row: Vec<f64> = rows.unit_row(r).into_iter().map(|v| -v).collect();
                lp.add_constraint(&row, 0.0).unwrap();
            }
            let theta = lp.maximize().unwrap();
            let all_at_once = rows.margins(&theta).into_iter().any(|m| m > 1e-6);
            assert_eq!(is_separated(&x, &outcome, 3), all_at_once, "trial {trial}");
            seen[usize::from(all_at_once)] = true;
        }
        assert_eq!(seen, [true, true]);
    }
}
