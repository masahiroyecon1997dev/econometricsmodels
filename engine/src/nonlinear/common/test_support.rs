//! Logit・Probit・順序モデルのテストが共有するフィクスチャ（2値データと条件数）。

/// 対称行列（`Vec<Vec<f64>>`）の条件数（最大固有値/最小固有値。正定値を仮定）。
pub(crate) fn condition_number(matrix: &[Vec<f64>]) -> f64 {
    let k = matrix.len();
    let m = faer::Mat::from_fn(k, k, |i, j| matrix[i][j]);
    let eig = m.self_adjoint_eigenvalues(faer::Side::Lower).unwrap();
    let (min, max) = eig
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
    max / min
}

/// 平均が標準偏差に比べて大きい説明変数4個（平均÷標準偏差が約12〜16）と、ロジスティック形の
/// 2値`y`を決定的に作る（標準化で平均を引く処理の回帰テスト用）。
pub(crate) fn large_means_binary_data() -> (Vec<f64>, Vec<Vec<f64>>) {
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }
    let n = 600;
    let mut seed = 7u64;
    // (平均, 標準偏差, 標準化した値に対する真の係数)
    let spec = [
        (20.0, 1.5, 0.6),
        (12.0, 1.0, -0.4),
        (30.0, 2.0, 0.5),
        (8.0, 0.5, -0.3),
    ];
    let columns: Vec<Vec<f64>> = spec
        .iter()
        .map(|&(mean, sd, _)| {
            (0..n)
                .map(|_| {
                    // 12個の一様乱数の和-6で近似した標準正規乱数
                    let z: f64 = (0..12).map(|_| lcg(&mut seed)).sum::<f64>() - 6.0;
                    mean + sd * z
                })
                .collect()
        })
        .collect();
    let y = (0..n)
        .map(|i| {
            let eta: f64 = -0.2
                + spec
                    .iter()
                    .zip(&columns)
                    .map(|(&(mean, sd, b), col)| b * (col[i] - mean) / sd)
                    .sum::<f64>();
            if lcg(&mut seed) < 1.0 / (1.0 + (-eta).exp()) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    (y, columns)
}

/// 等相関`ρ`の説明変数`k`個（各列は平均0・分散1）と、ロジスティック形の2値`y`を決定的に
/// 作る（Logit/Probitの`lbfgs`回帰テスト用。相関が強いと標準化後Hessianの条件数が大きくなる）。
/// 乱数は線形合同法、正規乱数は12個の一様乱数の和-6で近似する。
pub(crate) fn equicorrelated_binary_data(
    n: usize,
    k: usize,
    rho: f64,
    seed: u64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn normal(seed: &mut u64) -> f64 {
        (0..12).map(|_| lcg(seed)).sum::<f64>() - 6.0
    }
    let mut seed = seed;
    let common: Vec<f64> = (0..n).map(|_| normal(&mut seed)).collect();
    let columns: Vec<Vec<f64>> = (0..k)
        .map(|_| {
            common
                .iter()
                .map(|z0| rho.sqrt() * z0 + (1.0 - rho).sqrt() * normal(&mut seed))
                .collect()
        })
        .collect();
    let y = (0..n)
        .map(|i| {
            let eta: f64 = -0.2
                + columns
                    .iter()
                    .enumerate()
                    .map(|(j, col)| {
                        0.5 * (1.0 + 0.3 * j as f64) * col[i] / (k as f64).sqrt()
                            * if j % 2 == 0 { 1.0 } else { -1.0 }
                    })
                    .sum::<f64>();
            if lcg(&mut seed) < 1.0 / (1.0 + (-eta).exp()) {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    (y, columns)
}
