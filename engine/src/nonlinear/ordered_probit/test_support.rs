//! 複数のファイルのテストが共有するフィクスチャ。

use super::OrderedProbitInput;
use crate::shared::normal::StandardNormal;
use statrs::distribution::ContinuousCDF;

/// n=12・k=1・K=3（コード1〜3）の小さなデータ。カテゴリが`x1`の区間で重なるので分離しない。
pub(super) fn three_category_input() -> OrderedProbitInput {
    let x1 = vec![
        -1.5, -1.0, -0.6, -0.2, 0.1, 0.4, 0.7, 1.0, 1.3, 1.8, -0.3, 0.9,
    ];
    let y = vec![1.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 3.0, 1.0];
    OrderedProbitInput::from_columns(&y, &[x1], vec!["x1".to_string()], "y".to_string()).unwrap()
}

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

/// 潜在変数`y* = x'β + ε`（`ε`は標準正規分布）を閾値`cutpoints`で切った順序データ。
/// `x`の列`j`は平均`means[j]`・幅1の一様乱数（`β`は`slopes`）。`y`のコードは`first_code`から始まる。
/// 生成したデータに欠番があっても検査しない（呼び出し側が十分な`n`を選ぶ）。
pub(super) fn simulated_input(
    n: usize,
    slopes: &[f64],
    means: &[f64],
    cutpoints: &[f64],
    first_code: i64,
    seed: u64,
) -> OrderedProbitInput {
    let mut rng = Uniform::new(seed);
    let k = slopes.len();
    let mut x_columns = vec![Vec::with_capacity(n); k];
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut latent = 0.0;
        for j in 0..k {
            let v = means[j] + 2.0 * (rng.next() - 0.5);
            x_columns[j].push(v);
            latent += slopes[j] * v;
        }
        let u = rng.next();
        latent += StandardNormal.inverse_cdf(u);
        let r = cutpoints.iter().filter(|&&t| latent > t).count();
        y.push((first_code + r as i64) as f64);
    }
    let names = (1..=k).map(|j| format!("x{j}")).collect();
    OrderedProbitInput::from_columns(&y, &x_columns, names, "y".to_string()).unwrap()
}
