//! 複数のファイルのテストが共有するフィクスチャ。

use super::MultinomialLogitInput;

/// 決定的な一様乱数（xorshift64*）。`(0, 1)`の値を返す。
pub(super) struct Uniform(u64);

impl Uniform {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// 多項ロジットの確率で作った`(y, x の列)`。`coefficients`は2番目以降のカテゴリの
/// `[切片, 傾き...]`（1番目のカテゴリの係数は0）。`x`の列`j`は平均`means[j]`・幅2の一様乱数で、
/// `y`のコードは`first_code`から始まる。欠番があっても検査しない（呼び出し側が十分な`n`を選ぶ）。
pub(super) fn simulated_columns(
    n: usize,
    coefficients: &[&[f64]],
    means: &[f64],
    first_code: i64,
    seed: u64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut rng = Uniform::new(seed);
    let mut x_columns = vec![Vec::with_capacity(n); means.len()];
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let row: Vec<f64> = means
            .iter()
            .map(|&m| m + 2.0 * (rng.next() - 0.5))
            .collect();
        for (column, &v) in x_columns.iter_mut().zip(&row) {
            column.push(v);
        }
        let weights: Vec<f64> = std::iter::once(1.0)
            .chain(coefficients.iter().map(|b| {
                let eta: f64 = b[1..].iter().zip(&row).map(|(b, x)| b * x).sum();
                (b[0] + eta).exp()
            }))
            .collect();
        let target = rng.next() * weights.iter().sum::<f64>();
        let mut total = 0.0;
        let mut code = weights.len() - 1;
        for (c, w) in weights.iter().enumerate() {
            total += w;
            if target <= total {
                code = c;
                break;
            }
        }
        y.push((first_code + code as i64) as f64);
    }
    (y, x_columns)
}

/// `y`・`x`を列で渡して入力を作る（列名は`x1`, `x2`, …）。
pub(super) fn input_from(
    y: &[f64],
    x_columns: &[Vec<f64>],
    include_intercept: bool,
    base_category: Option<i64>,
) -> MultinomialLogitInput {
    let names = (1..=x_columns.len()).map(|j| format!("x{j}")).collect();
    MultinomialLogitInput::from_columns(
        y,
        x_columns,
        names,
        include_intercept,
        "y".to_string(),
        base_category,
    )
    .unwrap()
}

/// n=600・説明変数2個（`x2`は平均3で中心化の効果が出る）・4カテゴリ（コード1〜4）のデータ。
pub(super) fn baseline_columns() -> (Vec<f64>, Vec<Vec<f64>>) {
    simulated_columns(
        600,
        &[&[0.3, 0.8, -0.4], &[1.0, -0.5, -0.3], &[-1.2, 0.4, 0.5]],
        &[0.0, 3.0],
        1,
        7,
    )
}
