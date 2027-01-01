//! 分離検出のLPに渡す行。LPが行に求める操作（[`SeparationRows`]）と、2値モデルの行
//! （[`SignedRows`]。標準化後の符号付き設計行列の行を、行列を複製せず元の`x`・列の平均・`1/std`から
//! 都度計算する）。
//!
//! 行列を走査する処理は[`BLOCK_ROWS`]行ずつ進める。1ブロックの中で全ての列とそこから作る量を
//! 使い切るので、行ノルムと目的関数のような依存する2つの量も、行列を1回読むだけで作れる。

use faer::Mat;
use std::borrow::Cow;

use crate::nonlinear::common::ColumnScale;

/// 行列を走査する処理が一度に扱う数。[`SeparationRows::margins_into`]ではLPの行数（順序モデルは
/// 観測ごとに2行なので偶数にする）、行ノルムと目的関数を作る処理では観測数。
pub(super) const BLOCK_ROWS: usize = 2048;

/// 分離のLP（`lp.rs`）が制約の行に求める操作。行は単位長にそろえたベクトル`uᵣ`で、制約は
/// `uᵣ'θ ≥ 0`。行の番号は`0..n_rows()`で、無効な行（零ベクトル・存在しない行）は
/// `is_active`が偽を返し、制約にもマージンの判定にも使わない。
pub(super) trait SeparationRows {
    /// 行の数（無効な行を含む）。
    fn n_rows(&self) -> usize;

    /// 観測ごとの行の数。観測`i`の行は`i * rows_per_observation()`から連続して並ぶ。
    fn rows_per_observation(&self) -> usize;

    /// 行`r`が制約になるか。
    fn is_active(&self, r: usize) -> bool;

    /// 行`start..start + out.len()`の`uᵣ'θ`を`out`に書く（無効な行は`0.0`）。`start`は
    /// [`BLOCK_ROWS`]の倍数で、`out`の長さは[`BLOCK_ROWS`]以下（末尾のブロックだけ短い）。
    fn margins_into(&self, theta: &[f64], start: usize, out: &mut [f64]);

    /// 行`r`の単位ベクトル`uᵣ`。有効な行（`is_active(r)`が真）にだけ呼ぶ。
    fn unit_row(&self, r: usize) -> Vec<f64>;

    /// LPの目的関数の係数`c = Σᵣ uᵣ`（有効な行の和）。
    fn objective(&self) -> &[f64];

    /// 全ての行の`uᵣ'θ`。LPはブロックごとに走査して全行分のマージン配列を持たないので、テスト専用。
    #[cfg(test)]
    fn margins(&self, theta: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_rows()];
        for (block, chunk) in out.chunks_mut(BLOCK_ROWS).enumerate() {
            self.margins_into(theta, block * BLOCK_ROWS, chunk);
        }
        out
    }
}

/// 設計行列の第`j`列の値。`Mat`は列方向に連続しているので通常は借用でき、要素ごとの境界チェックを
/// 避けられる（行列を走査する各パスが`O(nk)`で、大標本ではこのコストが目立つ）。連続でない場合
/// （通常は起きない）だけコピーする。
pub(super) fn column_values(x: &Mat<f64>, j: usize) -> Cow<'_, [f64]> {
    match x.col(j).try_as_col_major() {
        Some(col) => Cow::Borrowed(col.as_slice()),
        None => Cow::Owned((0..x.nrows()).map(|i| *x.get(i, j)).collect()),
    }
}

/// 標準化空間の符号付き設計行列の行`zᵢ = (2yᵢ-1)·x_stdᵢ`を、単位長にそろえて扱う。
/// `x_std`は`fit()`の標準化と同じで、切片ありでは列の平均を引く。標準化後の行列は持たず、
/// `x`・平均・`1/std`から都度計算する。
///
/// **平均を引く理由**: 引いても分離の有無は変わらない（切片の係数が吸収する）が、引かないと、
/// 平均が標準偏差に比べて大きい列があるときに行が互いにほぼ平行になり、分離のマージンがLPの
/// 閾値を下回って見逃す。平均は要素ごとに引く（和の後に引くと桁落ちする）。
pub(super) struct SignedRows<'a> {
    /// `x`の列。
    columns: Vec<Cow<'a, [f64]>>,
    /// 列ごとの平均（切片ありのときの切片以外の列。それ以外は0）。
    means: Vec<f64>,
    inv_std: Vec<f64>,
    /// `(2yᵢ-1)/‖x_stdᵢ‖`。零ベクトルの行（制約にならない）は`0.0`。
    row_scale: Vec<f64>,
    /// `Σᵢ uᵢ`。
    objective: Vec<f64>,
}

impl<'a> SignedRows<'a> {
    pub(super) fn new(x: &'a Mat<f64>, scale: &ColumnScale, y: &Mat<f64>) -> Self {
        let n = x.nrows();
        let columns: Vec<_> = (0..x.ncols()).map(|j| column_values(x, j)).collect();
        let means = scale.means().to_vec();
        let inv_std: Vec<f64> = scale.stds().iter().map(|s| 1.0 / s).collect();
        let y = column_values(y, 0);

        let mut row_scale = vec![0.0_f64; n];
        let mut sums = vec![0.0_f64; columns.len()];
        for (block, scales) in row_scale.chunks_mut(BLOCK_ROWS).enumerate() {
            let start = block * BLOCK_ROWS;
            let range = start..start + scales.len();
            // まず`scales`に行の2乗ノルムを積み、次に符号付きの`1/ノルム`へ置き換える。
            for ((column, &mean), &inv) in columns.iter().zip(&means).zip(&inv_std) {
                for (acc, &xv) in scales.iter_mut().zip(&column[range.clone()]) {
                    let v = (xv - mean) * inv;
                    *acc += v * v;
                }
            }
            for (value, &yv) in scales.iter_mut().zip(&y[range.clone()]) {
                let norm = value.sqrt();
                *value = if norm > 0.0 && norm.is_finite() {
                    let sign = if yv > 0.5 { 1.0 } else { -1.0 };
                    sign / norm
                } else {
                    0.0
                };
            }
            for ((sum, column), &mean) in sums.iter_mut().zip(&columns).zip(&means) {
                *sum = column[range.clone()]
                    .iter()
                    .zip(scales.iter())
                    .fold(*sum, |acc, (&xv, &s)| acc + (xv - mean) * s);
            }
        }
        let objective = sums
            .iter()
            .zip(&inv_std)
            .map(|(&s, &inv)| s * inv)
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

impl SeparationRows for SignedRows<'_> {
    fn n_rows(&self) -> usize {
        self.row_scale.len()
    }

    fn rows_per_observation(&self) -> usize {
        1
    }

    fn is_active(&self, i: usize) -> bool {
        self.row_scale[i] != 0.0
    }

    fn margins_into(&self, theta: &[f64], start: usize, out: &mut [f64]) {
        let range = start..start + out.len();
        out.fill(0.0);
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
            for (a, &xv) in out.iter_mut().zip(&column[range.clone()]) {
                *a += (xv - mean) * w;
            }
        }
        for (a, &s) in out.iter_mut().zip(&self.row_scale[range]) {
            *a *= s;
        }
    }

    fn unit_row(&self, i: usize) -> Vec<f64> {
        self.columns
            .iter()
            .zip(&self.means)
            .zip(&self.inv_std)
            .map(|((column, &mean), &inv)| (column[i] - mean) * inv * self.row_scale[i])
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
        // 複数のブロックにまたがり、末尾のブロックが短い行数。
        let n = 2 * BLOCK_ROWS + 7;
        let mut rng = Lcg(5);
        let a: Vec<f64> = (0..n).map(|_| 3.0 + rng.next_unit()).collect();
        let b: Vec<f64> = (0..n).map(|_| 10.0 * rng.next_unit()).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
        let x = design(&[&a, &b]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = SignedRows::new(&x, &scale, &y);

        let theta = [0.3, -0.7, 0.2];
        let margins = rows.margins(&theta);
        assert_eq!(margins.len(), n);
        let mut objective = [0.0; 3];
        for (r, &margin) in margins.iter().enumerate() {
            let u = rows.unit_row(r);
            // 上の量は全て`row_scale`から作るので、`row_scale`自体は行ごとの性質で確かめる:
            // 単位長で、切片の成分の符号が`2y-1`。
            let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-12, "row {r}: norm {norm}");
            assert_eq!(u[0] > 0.0, *y.get(r, 0) > 0.5, "row {r}: sign");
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

    /// 走査のマージンは、平均の大きい列でも単位行との内積に一致する。平均を和の後に引くと、
    /// 丸め誤差が違反判定の許容幅を超える。
    #[test]
    fn blockwise_margins_keep_precision_with_a_large_column_mean() {
        let n = 64;
        let mut rng = Lcg(11);
        let a: Vec<f64> = (0..n).map(|_| 1e12 + rng.next_unit()).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
        let x = design(&[&a]);
        let y = response(&y);
        let (_, scale) = standardize_columns(&x, true);
        let rows = SignedRows::new(&x, &scale, &y);
        let theta = [0.3, -0.7];
        for (r, &margin) in rows.margins(&theta).iter().enumerate() {
            let u = rows.unit_row(r);
            let dot: f64 = u.iter().zip(&theta).map(|(a, b)| a * b).sum();
            assert!((margin - dot).abs() < 1e-12, "row {r}: {margin} vs {dot}");
        }
    }
}
