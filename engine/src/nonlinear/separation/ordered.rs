//! 順序モデル（OrderedLogit/OrderedProbit）の分離のLPに渡す行。
//!
//! 有限の最尤推定量が存在しない必要十分条件は、全観測`i`（カテゴリ`c`、0始まり）で
//!
//! ```text
//! η_{c-1} ≤ x̃ᵢ'δ ≤ η_c     （η_{-1}=-∞、η_{K-1}=+∞）
//! ```
//!
//! を満たす`(δ, η) ≠ 0`が存在すること（`δ`は傾き`k`個、`η`は閾値`K-1`個）。対数尤度は凹で上に
//! 有界で、この方向に沿って各観測の区間`(τ_{c-1}-x'β, τ_c-x'β]`が広がる（どれも縮まない）ので尤度が
//! 減らず、どれかが厳密に広がれば増え続ける。`K=2`では2値モデルの分離条件と一致する。
//!
//! 観測ごとに、上側の行`(-x̃ᵢ, e_c)`（`c<K-1`）と下側の行`(x̃ᵢ, -e_{c-1})`（`c>0`）を置き、
//! それぞれ単位長にそろえる（端のカテゴリは片方だけ）。制約`uᵣ'(δ, η) ≥ 0`の錐は2値と同じ形で、
//! 制約生成のLP（`lp.rs`）と閾値をそのまま使う。
//!
//! `x̃`はフィットと同じく、列の平均を引いて標準偏差で割ったもの（切片が無いので閾値が平均を
//! 吸収する。中心化は錐を線形同型に写すだけで分離の有無を変えず、`η`の尺度との釣り合いが良くなる）。
//! 標準化後の行列は複製せず、元の`x`から都度計算する。平均は和を取った後でなく要素ごとに引く
//! （平均が標準偏差より大きい列で桁落ちしないため）。
//!
//! 前提: `y`の値は`categories`（連続した整数、昇順）のどれか（`validate_categorical_y`・
//! `validate_consecutive_categories`を通った後）、`x`の列は定数でない（標準偏差が正）。
//! 中心化した`x`が列フルランクでないと、`x̃'δ`が恒等的に0になる非自明な`δ`が分離と判定されるので、
//! ランクチェックの後に呼ぶ。

use faer::Mat;

use std::borrow::Cow;

use super::rows::{BLOCK_ROWS, SeparationRows, column_values};

/// 観測`i`のカテゴリ番号（0始まり）。
fn category_index(y: &Mat<f64>, lowest: i64, i: usize) -> usize {
    // 前提（モジュールdoc）により`yᵢ`は`lowest`以上の整数で、差は閾値の数以下。
    (*y.get(i, 0) as i64 - lowest) as usize
}

/// 観測ごとの行のノルムの逆数と、目的関数の係数`Σᵣ uᵣ`を、行列を1回読んで作る。
fn norms_and_objective(
    columns: &[Cow<'_, [f64]>],
    means: &[f64],
    inv_std: &[f64],
    y: &Mat<f64>,
    lowest: i64,
    n_cutpoints: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut inv_norm = vec![0.0_f64; y.nrows()];
    // 観測ごとの`x̃ᵢ`の係数（下側の行で+、上側の行で-）を持つ、1ブロック分の作業領域。
    let mut weights = [0.0_f64; BLOCK_ROWS];
    let mut sums = vec![0.0_f64; columns.len()];
    let mut cutpoint_sums = vec![0.0_f64; n_cutpoints];
    for (block, norms) in inv_norm.chunks_mut(BLOCK_ROWS).enumerate() {
        let start = block * BLOCK_ROWS;
        let range = start..start + norms.len();
        norms.fill(1.0);
        for ((column, &mean), &inv) in columns.iter().zip(means).zip(inv_std) {
            for (acc, &xv) in norms.iter_mut().zip(&column[range.clone()]) {
                let v = (xv - mean) * inv;
                *acc += v * v;
            }
        }
        for value in norms.iter_mut() {
            *value = if value.is_finite() {
                1.0 / value.sqrt()
            } else {
                0.0
            };
        }

        let weights = &mut weights[..norms.len()];
        for ((i, weight), &inv) in range.clone().zip(weights.iter_mut()).zip(norms.iter()) {
            let c = category_index(y, lowest, i);
            *weight = 0.0;
            if c < n_cutpoints {
                *weight -= inv;
                cutpoint_sums[c] += inv;
            }
            if c > 0 {
                *weight += inv;
                cutpoint_sums[c - 1] -= inv;
            }
        }
        for ((sum, column), &mean) in sums.iter_mut().zip(columns).zip(means) {
            *sum = column[range.clone()]
                .iter()
                .zip(weights.iter())
                .fold(*sum, |acc, (&xv, &w)| acc + (xv - mean) * w);
        }
    }
    let objective = sums
        .iter()
        .zip(inv_std)
        .map(|(&s, &inv)| s * inv)
        .chain(cutpoint_sums)
        .collect();
    (inv_norm, objective)
}

/// 順序モデルの分離のLPの行。行`r`は観測`r/2`の上側（`r`が偶数）または下側（奇数）。
pub(super) struct OrderedRows<'a> {
    /// `x`の列。
    columns: Vec<Cow<'a, [f64]>>,
    y: &'a Mat<f64>,
    means: &'a [f64],
    inv_std: Vec<f64>,
    /// 最小のカテゴリのコード。観測のカテゴリ番号（0始まり）は`yᵢ - lowest`。
    lowest: i64,
    /// 閾値の数`K-1`。
    n_cutpoints: usize,
    /// 観測ごとの行のノルムの逆数`1/√(‖x̃ᵢ‖²+1)`（上側・下側で同じ）。非有限なら`0.0`（制約にしない）。
    inv_norm: Vec<f64>,
    /// `Σᵣ uᵣ`（長さは傾きの数+閾値の数）。
    objective: Vec<f64>,
}

impl<'a> OrderedRows<'a> {
    pub(super) fn new(
        x: &'a Mat<f64>,
        means: &'a [f64],
        stds: &[f64],
        y: &'a Mat<f64>,
        categories: &[i64],
    ) -> Self {
        debug_assert_eq!(means.len(), x.ncols(), "one mean per column of x");
        debug_assert_eq!(
            stds.len(),
            x.ncols(),
            "one standard deviation per column of x"
        );
        debug_assert!(
            stds.iter().all(|&s| s > 0.0 && s.is_finite()),
            "standard deviations must be positive (constant columns are rejected before)"
        );
        debug_assert!(
            categories.windows(2).all(|pair| pair[1] == pair[0] + 1),
            "categories must be consecutive and ascending"
        );
        debug_assert!(
            (0..y.nrows()).all(|i| categories.contains(&(*y.get(i, 0) as i64))),
            "every y must be one of the categories"
        );
        let columns: Vec<_> = (0..x.ncols()).map(|j| column_values(x, j)).collect();
        let inv_std: Vec<f64> = stds.iter().map(|s| 1.0 / s).collect();
        let lowest = categories.first().copied().unwrap_or(0);
        let n_cutpoints = categories.len().saturating_sub(1);
        let (inv_norm, objective) =
            norms_and_objective(&columns, means, &inv_std, y, lowest, n_cutpoints);
        Self {
            columns,
            y,
            means,
            inv_std,
            lowest,
            n_cutpoints,
            inv_norm,
            objective,
        }
    }

    fn k(&self) -> usize {
        self.columns.len()
    }

    /// 観測`i`のカテゴリ番号（0始まり）。
    fn category(&self, i: usize) -> usize {
        category_index(self.y, self.lowest, i)
    }

    /// 観測`i`の上側（`upper=true`）・下側の行が存在するか。
    fn has_side(&self, i: usize, upper: bool) -> bool {
        let c = self.category(i);
        if upper { c < self.n_cutpoints } else { c > 0 }
    }
}

impl SeparationRows for OrderedRows<'_> {
    fn n_rows(&self) -> usize {
        2 * self.inv_norm.len()
    }

    fn rows_per_observation(&self) -> usize {
        2
    }

    fn is_active(&self, r: usize) -> bool {
        let i = r / 2;
        self.inv_norm[i] != 0.0 && self.has_side(i, r.is_multiple_of(2))
    }

    fn margins_into(&self, theta: &[f64], start: usize, out: &mut [f64]) {
        debug_assert!(
            start.is_multiple_of(2) && out.len().is_multiple_of(2) && out.len() <= BLOCK_ROWS,
            "a block holds both rows of each observation"
        );
        let (delta, eta) = theta.split_at(self.k());
        let first = start / 2;
        // このブロックの観測の`x̃ᵢ'δ`。
        let mut index = [0.0_f64; BLOCK_ROWS / 2];
        let index = &mut index[..out.len() / 2];
        let range = first..first + index.len();
        for (((column, &mean), &inv), &d) in self
            .columns
            .iter()
            .zip(self.means)
            .zip(&self.inv_std)
            .zip(delta)
        {
            let w = inv * d;
            if w == 0.0 {
                continue;
            }
            for (a, &xv) in index.iter_mut().zip(&column[range.clone()]) {
                *a += (xv - mean) * w;
            }
        }
        for ((i, pair), &s) in range.zip(out.as_chunks_mut::<2>().0).zip(index.iter()) {
            let c = self.category(i);
            pair[0] = if c < self.n_cutpoints {
                (eta[c] - s) * self.inv_norm[i]
            } else {
                0.0
            };
            pair[1] = if c > 0 {
                (s - eta[c - 1]) * self.inv_norm[i]
            } else {
                0.0
            };
        }
    }

    fn unit_row(&self, r: usize) -> Vec<f64> {
        debug_assert!(
            self.is_active(r),
            "unit_row is only defined for active rows"
        );
        let i = r / 2;
        let upper = r.is_multiple_of(2);
        // 上側は`(-x̃ᵢ, e_c)`、下側は`(x̃ᵢ, -e_{c-1})`。
        let sign = if upper { -1.0 } else { 1.0 };
        let scale = sign * self.inv_norm[i];
        let mut row: Vec<f64> = self
            .columns
            .iter()
            .zip(self.means)
            .zip(&self.inv_std)
            .map(|((column, &mean), &inv)| (column[i] - mean) * inv * scale)
            .collect();
        row.resize(self.k() + self.n_cutpoints, 0.0);
        let c = self.category(i);
        let cutpoint = if upper { c } else { c - 1 };
        row[self.k() + cutpoint] = -scale;
        row
    }

    fn objective(&self) -> &[f64] {
        &self.objective
    }
}

#[cfg(test)]
mod tests {
    use super::super::lp::{detect_separation, detect_separation_in_rows};
    use super::super::test_support::*;
    use super::*;

    use crate::nonlinear::common::{
        CenteredScale, FeasibleRegion, LogisticLink, NormalLink, OrderedProblem, SolverOutput,
        SolverType, run_solver_keeping_problem_in_region, standardize_columns,
    };
    use crate::nonlinear::separation::SeparationVerdict;
    use crate::shared::linear_program::{BoxBoundedLp, DenseSimplex, LinearProgramSolver};
    use argmin::core::{CostFunction, Gradient, Hessian};
    use faer::linalg::solvers::Solve;

    /// 列の平均と標準偏差（`fit`の標準化と同じ、`n-1`で割る標本標準偏差）。
    fn moments(x: &Mat<f64>) -> (Vec<f64>, Vec<f64>) {
        let n = x.nrows() as f64;
        (0..x.ncols())
            .map(|j| {
                let column: Vec<f64> = (0..x.nrows()).map(|i| *x.get(i, j)).collect();
                let mean = column.iter().sum::<f64>() / n;
                let var = column.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
                (mean, var.sqrt())
            })
            .unzip()
    }

    fn verdict(x: &Mat<f64>, y: &Mat<f64>, categories: &[i64]) -> SeparationVerdict {
        let (means, stds) = moments(x);
        let rows = OrderedRows::new(x, &means, &stds, y, categories);
        detect_separation_in_rows(&rows, &DenseSimplex).unwrap()
    }

    fn columns(cols: &[Vec<f64>]) -> Mat<f64> {
        Mat::from_fn(cols[0].len(), cols.len(), |i, j| cols[j][i])
    }

    /// 連続変数`x`（平均の大きい列を含む）と、ノイズの大きい潜在変数をカテゴリ`1..=n_categories`に
    /// 切ったデータ（どのカテゴリにも多数の観測があり、分離しない）。
    fn overlapping_data(
        n: usize,
        k: usize,
        n_categories: usize,
        seed: u64,
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut rng = Lcg(seed);
        let means: Vec<f64> = (0..k)
            .map(|j| if j % 3 == 2 { 50.0 + j as f64 } else { 0.0 })
            .collect();
        let cols: Vec<Vec<f64>> = means
            .iter()
            .map(|&mean| (0..n).map(|_| mean + rng.next_unit()).collect())
            .collect();
        let y = (0..n)
            .map(|i| {
                let index: f64 = cols.iter().zip(&means).map(|(c, m)| 0.3 * (c[i] - m)).sum();
                let latent = index + 3.0 * rng.next_unit();
                // `[-3.5, 3.5]`を等幅に切り、外側は端のカテゴリに入れる。
                let position = ((latent + 3.5) / 7.0 * n_categories as f64).floor();
                position.clamp(0.0, n_categories as f64 - 1.0) + 1.0
            })
            .collect();
        (cols, y)
    }

    fn codes(n_categories: usize) -> Vec<i64> {
        (1..=n_categories as i64).collect()
    }

    /// ダミー`d`を、最上位（`top=true`）または最下位のカテゴリの観測の一部だけで1にする（準完全分離）。
    fn with_dummy_in_extreme_category(
        cols: &mut Vec<Vec<f64>>,
        y: &[f64],
        n_categories: usize,
        top: bool,
    ) -> Vec<usize> {
        let target = if top { n_categories as f64 } else { 1.0 };
        let rows: Vec<usize> = (0..y.len())
            .filter(|&i| y[i] == target)
            .step_by(2)
            .collect();
        let mut d = vec![0.0; y.len()];
        for &i in &rows {
            d[i] = 1.0;
        }
        cols.push(d);
        rows
    }

    #[test]
    fn overlapping_categories_are_not_separated() {
        for n_categories in [3, 5, 12] {
            let (cols, y) = overlapping_data(1500, 2, n_categories, 11);
            let categories = codes(n_categories);
            assert_eq!(
                verdict(&columns(&cols), &response(&y), &categories),
                SeparationVerdict::NotSeparated,
                "K={n_categories}"
            );
        }
    }

    #[test]
    fn a_dummy_only_in_the_top_or_bottom_category_is_separated_until_one_observation_moves() {
        for n_categories in [3, 5, 12] {
            for top in [true, false] {
                let (mut cols, mut y) = overlapping_data(1500, 2, n_categories, 5);
                let rows = with_dummy_in_extreme_category(&mut cols, &y, n_categories, top);
                assert!(rows.len() > 10, "K={n_categories}, top={top}");
                let categories = codes(n_categories);
                assert_eq!(
                    verdict(&columns(&cols), &response(&y), &categories),
                    SeparationVerdict::Separated,
                    "K={n_categories}, top={top}"
                );
                // ダミーが1の観測を1つだけ隣のカテゴリへ移すと、分離は無くなる。
                y[rows[0]] += if top { -1.0 } else { 1.0 };
                assert_eq!(
                    verdict(&columns(&cols), &response(&y), &categories),
                    SeparationVerdict::NotSeparated,
                    "K={n_categories}, top={top}, one observation moved"
                );
            }
        }
    }

    #[test]
    fn categories_ordered_exactly_by_a_linear_index_are_separated() {
        // `y`が`x`の線形結合の順に完全に並ぶ（ノイズなし）。
        let (cols, _) = overlapping_data(400, 3, 4, 3);
        let index: Vec<f64> = (0..400).map(|i| cols[0][i] - 0.5 * cols[1][i]).collect();
        let y: Vec<f64> = index
            .iter()
            .map(|&s| 1.0 + f64::from(s > -0.5) + f64::from(s > 0.0) + f64::from(s > 0.5))
            .collect();
        assert_eq!(
            verdict(&columns(&cols), &response(&y), &codes(4)),
            SeparationVerdict::Separated
        );
    }

    #[test]
    fn two_categories_agree_with_the_binary_check_with_an_intercept() {
        // `K=2`の順序モデルの条件は、切片ありの2値モデルの分離条件と一致する。
        let mut cases: Vec<(Mat<f64>, Mat<f64>)> = vec![quasi_complete_dummy_data(90)];
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0]]);
        cases.push((x, response(&[0.0, 0.0, 1.0, 1.0])));
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0, 0.5, -0.5]]);
        cases.push((x, response(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0])));
        let mut rng = Lcg(21);
        for _ in 0..20 {
            let x1: Vec<f64> = (0..12).map(|_| rng.next_unit()).collect();
            let x2: Vec<f64> = (0..12).map(|_| rng.next_unit()).collect();
            let y: Vec<f64> = (0..12)
                .map(|i| f64::from(x1[i] + 0.3 * x2[i] + 0.4 * rng.next_unit() > 0.0))
                .collect();
            cases.push((design(&[&x1, &x2]), response(&y)));
        }
        let mut seen = [false; 2];
        for (x, y) in cases {
            let (_, scale) = standardize_columns(&x, true);
            let binary = detect_separation(&x, &scale, &y, &DenseSimplex).unwrap();
            // 切片の列を除いた`x`で、`y`の0/1をカテゴリ0/1とみなす。
            let slopes = Mat::from_fn(x.nrows(), x.ncols() - 1, |i, j| *x.get(i, j + 1));
            assert_eq!(verdict(&slopes, &y, &[0, 1]), binary);
            seen[usize::from(binary == SeparationVerdict::Separated)] = true;
        }
        assert_eq!(seen, [true, true], "both verdicts must occur");
    }

    #[test]
    fn handles_about_fifty_variables_without_numerical_failure() {
        // カテゴリ数の上限30と傾き20で、変数は49個。
        const N: usize = 3000;
        let n_categories = 30;
        let categories = codes(n_categories);
        for seed in 1..=2 {
            let (mut cols, y) = overlapping_data(N, 20, n_categories, seed);
            for c in 1..=n_categories {
                assert!(
                    y.contains(&(c as f64)),
                    "seed={seed}: category {c} is empty"
                );
            }
            let check = |cols: &[Vec<f64>], y: &[f64]| {
                let x = columns(cols);
                let (means, stds) = moments(&x);
                let y = response(y);
                let rows = OrderedRows::new(&x, &means, &stds, &y, &categories);
                detect_separation_in_rows(&rows, &DenseSimplex).map_err(|e| e.to_string())
            };
            assert_eq!(
                check(&cols, &y),
                Ok(SeparationVerdict::NotSeparated),
                "seed={seed}"
            );

            // 同じ`x`で、`y`を線形結合の順位で30等分すると分離する（全ての閾値の近くで制約が
            // 効く最悪の形。作業集合は約800行で、上限`MAX_WORKING_ROWS`の範囲内）。デバッグビルドで
            // 十数秒かかるので1つの種だけで見る。
            if seed == 1 {
                let index: Vec<f64> = (0..N)
                    .map(|i| {
                        cols.iter()
                            .enumerate()
                            .map(|(j, c)| c[i] * (1.0 + j as f64 * 0.1))
                            .sum()
                    })
                    .collect();
                let mut order: Vec<usize> = (0..N).collect();
                order.sort_by(|&a, &b| index[a].total_cmp(&index[b]));
                let mut ordered_y = vec![0.0; N];
                for (rank, &i) in order.iter().enumerate() {
                    ordered_y[i] = (rank * n_categories / N + 1) as f64;
                }
                assert_eq!(
                    check(&cols, &ordered_y),
                    Ok(SeparationVerdict::Separated),
                    "seed={seed}"
                );
            }

            // 現実に多い形: 最上位のカテゴリにだけ現れるダミー（準完全分離）。
            with_dummy_in_extreme_category(&mut cols, &y, n_categories, true);
            assert_eq!(
                check(&cols, &y),
                Ok(SeparationVerdict::Separated),
                "seed={seed}, dummy"
            );
        }
    }

    #[test]
    fn rows_are_unit_vectors_consistent_with_margins_and_objective() {
        // 2つ目は、行が複数のブロックにまたがり末尾のブロックが短い観測数。
        for n in [30, BLOCK_ROWS + 5] {
            let (cols, y) = overlapping_data(n, 2, 3, 9);
            let x = columns(&cols);
            let (means, stds) = moments(&x);
            let y = response(&y);
            let categories = codes(3);
            let rows = OrderedRows::new(&x, &means, &stds, &y, &categories);
            let theta = [0.3, -0.7, -0.2, 0.4];
            let margins = rows.margins(&theta);
            assert_eq!(margins.len(), 2 * x.nrows());
            let mut objective = [0.0; 4];
            for (r, &margin) in margins.iter().enumerate() {
                if !rows.is_active(r) {
                    assert_eq!(margin, 0.0);
                    continue;
                }
                let u = rows.unit_row(r);
                let norm: f64 = u.iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!((norm - 1.0).abs() < 1e-12);
                let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
                assert!((dot - margin).abs() < 1e-12);
                for (o, v) in objective.iter_mut().zip(&u) {
                    *o += v;
                }
            }
            for (a, b) in objective.iter().zip(rows.objective()) {
                assert!((a - b).abs() < 1e-10, "{a} vs {b}");
            }
            // 最下位のカテゴリには上側の行だけ、最上位には下側の行だけがある。
            for i in 0..x.nrows() {
                let c = *y.get(i, 0);
                assert_eq!(rows.is_active(2 * i), c < 3.0);
                assert_eq!(rows.is_active(2 * i + 1), c > 1.0);
            }
        }
    }

    #[test]
    fn shifted_codes_give_the_same_verdict_as_codes_starting_at_one() {
        // コードの開始値（負・0）は判定を変えない（カテゴリ番号は`y - lowest`）。
        for (shift, top) in [(-3.0, true), (-1.0, false), (0.0, true)] {
            let (mut cols, y) = overlapping_data(600, 2, 4, 13);
            let shifted: Vec<f64> = y.iter().map(|v| v + shift - 1.0).collect();
            let categories: Vec<i64> = (0..4).map(|c| c + shift as i64).collect();
            assert_eq!(
                verdict(&columns(&cols), &response(&shifted), &categories),
                SeparationVerdict::NotSeparated,
                "shift={shift}"
            );
            with_dummy_in_extreme_category(&mut cols, &y, 4, top);
            assert_eq!(
                verdict(&columns(&cols), &response(&shifted), &categories),
                SeparationVerdict::Separated,
                "shift={shift}, top={top}"
            );
        }
    }

    /// `[0, 1)`の一様乱数。
    fn uniform01(rng: &mut Lcg) -> f64 {
        (rng.next_unit() + 1.0) / 2.0
    }

    /// 無作為な小標本（`n`は10〜40、`x`は1〜2列で先頭は半分の確率で0/1のダミー、カテゴリは3〜5個、
    /// 効果の大きさは3水準）。返り値は`x`、カテゴリ番号（`0..K`）、`K`。どのカテゴリにも観測があるように、
    /// 潜在変数`x'β + ε`の順位で等分する。ダミーが定数になったら`None`。
    fn random_small_sample(rng: &mut Lcg) -> Option<(Mat<f64>, Vec<usize>, usize)> {
        let n = 10 + (uniform01(rng) * 31.0) as usize;
        let k = 1 + (uniform01(rng) * 2.0) as usize;
        let n_categories = 3 + (uniform01(rng) * 3.0) as usize;
        let mut cols: Vec<Vec<f64>> = (0..k)
            .map(|_| (0..n).map(|_| rng.next_unit()).collect())
            .collect();
        if uniform01(rng) < 0.5 {
            for v in &mut cols[0] {
                *v = f64::from(*v > 0.0);
            }
        }
        let effect = [1.0, 6.0, 20.0][(uniform01(rng) * 3.0) as usize];
        let beta: Vec<f64> = (0..k).map(|_| effect * rng.next_unit()).collect();
        let latent: Vec<f64> = (0..n)
            .map(|i| {
                let u = uniform01(rng).clamp(1e-9, 1.0 - 1e-9);
                let index: f64 = cols.iter().zip(&beta).map(|(c, b)| c[i] * b).sum();
                index + (u / (1.0 - u)).ln()
            })
            .collect();
        if cols.iter().any(|c| c.iter().all(|&v| v == c[0])) {
            return None;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| latent[a].total_cmp(&latent[b]));
        let mut category = vec![0; n];
        for (rank, &i) in order.iter().enumerate() {
            category[i] = rank * n_categories / n;
        }
        Some((columns(&cols), category, n_categories))
    }

    /// `fit`と同じ直接のパラメータ化のNewtonを、`(max_iter, tol)`まで進めた停止点（未収束でも返す）。
    /// 初期値は傾き0・閾値は累積比率のロジット（probitでも単調増加の初期値なら足りる）。
    fn newton_stop<O>(
        problem: O,
        category: &[usize],
        k: usize,
        n_categories: usize,
        (max_iter, tol): (u64, f64),
    ) -> (SolverOutput, O)
    where
        O: CostFunction<Param = Vec<f64>, Output = f64>
            + Gradient<Param = Vec<f64>, Gradient = Vec<f64>>
            + Hessian<Param = Vec<f64>, Hessian = Vec<Vec<f64>>>,
    {
        let n = category.len();
        let mut initial = vec![0.0; k];
        for j in 1..n_categories {
            let share = category.iter().filter(|&&c| c < j).count() as f64 / n as f64;
            initial.push((share / (1.0 - share)).ln());
        }
        run_solver_keeping_problem_in_region(
            problem,
            FeasibleRegion::IncreasingFrom(k),
            SolverType::Newton,
            initial,
            max_iter,
            tol,
            n,
            false,
        )
        .unwrap()
    }

    /// 停止点でのNewtonステップ（コストのHessianの逆×勾配）の最大絶対値。有限の最大点があれば
    /// 反復を進めるほど0に近づき、無ければ（係数が発散する方向に進み続けるので）小さくならない。
    fn newton_step_size<O>(problem: &O, output: &SolverOutput) -> f64
    where
        O: Gradient<Param = Vec<f64>, Gradient = Vec<f64>>,
    {
        let p = output.params.len();
        // `SolverOutput`のHessianは対数尤度のものなので符号を反転する。
        let cost_hessian = Mat::from_fn(p, p, |i, j| -output.hessian[i][j]);
        let gradient = problem.gradient(&output.params).unwrap();
        let step = cost_hessian
            .partial_piv_lu()
            .solve(&Mat::from_fn(p, 1, |i, _| gradient[i]));
        (0..p).map(|i| step.get(i, 0).abs()).fold(0.0, f64::max)
    }

    /// 全制約を一度に入れたLPの解（分離の方向`(δ, η)`の候補）。
    fn full_lp_solution(rows: &OrderedRows, n: usize) -> Vec<f64> {
        let constraint_rows: Vec<Vec<f64>> = (0..2 * n)
            .filter(|&r| rows.is_active(r))
            .map(|r| rows.unit_row(r).into_iter().map(|v| -v).collect())
            .collect();
        DenseSimplex
            .maximize(&BoxBoundedLp {
                objective: rows.objective(),
                constraint_rows: &constraint_rows,
                rhs: &vec![0.0; constraint_rows.len()],
                bound: 1.0,
            })
            .unwrap()
    }

    /// 停止点から分離の方向へ進むと尤度が増え続ける（停止点は最大点ではない）。
    fn assert_likelihood_improves_along<O>(problem: &O, stop: &[f64], direction: &[f64], what: &str)
    where
        O: CostFunction<Param = Vec<f64>, Output = f64>,
    {
        let cost_at = |t: f64| {
            let point: Vec<f64> = stop.iter().zip(direction).map(|(s, d)| s + t * d).collect();
            problem.cost(&point).unwrap()
        };
        let (here, one, two) = (cost_at(0.0), cost_at(1.0), cost_at(2.0));
        assert!(
            one < here && two <= one,
            "{what}: cost {here} -> {one} -> {two}"
        );
    }

    /// 無作為な小標本600件で、LPの判定とMLEの存在が一致する。MLEの存在はLPの判定を使わずに確かめる。
    ///
    /// - 分離: LPの方向が錐の条件を満たすことを確かめ、`fit`の既定の設定の停止点からその方向へ進むと
    ///   尤度が増えることを両リンクで見る。分離データでもNewtonの収束の判定は成り立つことが多く、停止点の
    ///   Hessianの条件数も大きいとは限らないので、収束や条件数は判定に使わない。
    /// - 分離なし: logitのNewtonを締めた`tol`まで進めると、ステップが0に近づく。分離の有無はリンクに
    ///   依らないので、この確認はlogitだけで行う（probitは裾が軽く、端のカテゴリが大きく離れたデータでは
    ///   最大点があっても閾値の周りが数値的に平らになる）。probitは収束することを見る。
    #[test]
    fn lp_verdict_matches_the_existence_of_the_mle_on_random_small_samples() {
        /// `fit`の`newton`の既定の`(max_iter, tol)`。
        const DEFAULT: (u64, f64) = (35, 1e-6);
        const TIGHT: (u64, f64) = (200, 1e-11);

        let mut rng = Lcg(5);
        let (mut separated, mut overlapping) = (0, 0);
        let mut case = 0;
        while case < 600 {
            let Some((x, category, n_categories)) = random_small_sample(&mut rng) else {
                continue;
            };
            case += 1;
            let (n, k) = (x.nrows(), x.ncols());
            let y = response(&category.iter().map(|&c| c as f64).collect::<Vec<_>>());
            let categories: Vec<i64> = (0..n_categories as i64).collect();
            let scale = CenteredScale::fit(&x);
            let rows = OrderedRows::new(&x, scale.means(), scale.stds(), &y, &categories);
            let verdict = detect_separation_in_rows(&rows, &DenseSimplex).unwrap();

            let logit = || {
                OrderedProblem::<LogisticLink>::new(
                    scale.standardize(&x),
                    category.clone(),
                    n_categories - 1,
                )
            };
            let probit = || {
                OrderedProblem::<NormalLink>::new(
                    scale.standardize(&x),
                    category.clone(),
                    n_categories - 1,
                )
            };
            let (logit_out, logit_problem) =
                newton_stop(logit(), &category, k, n_categories, DEFAULT);
            let (probit_out, probit_problem) =
                newton_stop(probit(), &category, k, n_categories, DEFAULT);

            match verdict {
                SeparationVerdict::Separated => {
                    separated += 1;
                    let direction = full_lp_solution(&rows, n);
                    let margins = rows.margins(&direction);
                    let active = || (0..2 * n).filter(|&r| rows.is_active(r));
                    assert!(
                        active().all(|r| margins[r] >= -1e-9),
                        "case {case}: the direction leaves the cone"
                    );
                    assert!(
                        active().any(|r| margins[r] > 1e-6),
                        "case {case}: the direction widens no interval"
                    );
                    assert_likelihood_improves_along(
                        &logit_problem,
                        &logit_out.params,
                        &direction,
                        &format!("case {case} logit"),
                    );
                    assert_likelihood_improves_along(
                        &probit_problem,
                        &probit_out.params,
                        &direction,
                        &format!("case {case} probit"),
                    );
                }
                SeparationVerdict::NotSeparated => {
                    overlapping += 1;
                    assert!(logit_out.converged, "case {case} logit");
                    assert!(probit_out.converged, "case {case} probit");
                    let (out, problem) = newton_stop(logit(), &category, k, n_categories, TIGHT);
                    let step = newton_step_size(&problem, &out);
                    assert!(
                        step < 1e-4,
                        "case {case}: Newton step {step} does not vanish"
                    );
                }
            }
        }
        // どちらの判定も十分な件数がある（データの生成が片方に偏っていない）。
        assert!(
            separated >= 50 && overlapping >= 400,
            "separated={separated}, overlapping={overlapping}"
        );
    }
}
