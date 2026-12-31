//! 2-way REのGLS変換の対称平方根`M = σ_ε Ω^{-1/2}`（`Ω = σ_ε² I + σ_u² D_u D_u' + σ_λ² D_t D_t'`）を
//! 列に掛ける。不均衡パネルは重みの閉形式が無いので、数値積分で計算する。
//!
//! `A = Ω/σ_ε² = I + ρ_a D_a D_a' + ρ_b D_b D_b'`（`ρ = σ²/σ_ε²`）に対して
//! `A^{-1/2} = (2/π)∫_0^∞ (A + s²I)^{-1} ds`を、Hale, Higham and Trefethen (2008) の楕円関数の変数変換と
//! 中点則で離散化する（`A`の固有値は`[1, κ]`、`κ = 1 + ρ_a max T_g + ρ_b max N_h`）。
//!
//! 節点`s`ごとの`(cI + ρ_a D_a D_a' + ρ_b D_b D_b')⁻¹`（`c = 1 + s²`）は、`a`の準偏差変換と、`b`の水準数`n_b`の
//! 密行列`S = I + ρ_b D_b' Ω_a⁻¹ D_b`の分解で解ける（Woodbury）。`a`は水準数の多い方の次元、`b`は少ない方の
//! 次元にする（対称平方根は一意なので、役割の入れ替えで値は変わらない）。
//!
//! 節点ごとの重みは`a`の水準の観測数`τ`にしか依存しないので、行の走査は節点の外にまとめ、水準は`τ`の
//! 等しいものどうしで処理する（`τ`の種類が多いときは節点ごとに直接作る）。保持するのは`節点数 × n_b × 列数`の右辺と、`node_budget`で抑えた
//! `n_b × n_b`の行列だけで、`n_a × n_b`や`τ`の種類の数に比例する行列は作らない。

use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::linalg::solvers::Solve;
use faer::{Accum, Mat, Par, Scale, Side};

use super::transform::compute_theta;
use crate::panel::common::quasi_demean_column;
use crate::shared::group_codes::{GroupCodes, GroupIndices};

/// 同時に保持する節点ごとの`n_b × n_b`行列の要素数の上限（約100MB）。超える分は節点を分けて、
/// `τ`ごとの外積の和を作り直す。
const NODE_BUDGET: usize = 12_500_000;

/// 経路の選択に使う演算量の重み。密な行列積の1要素を1とした、組を直接足し込む1組と、保持した外積の和の
/// 加算1要素の重み（どちらもメモリへの飛び飛び・往復の書き込みで遅い。実測から丸めた値）。
const SPARSE_PAIR_COST: f64 = 40.0;
const ACCUMULATE_COST: f64 = 30.0;

/// 外積の和を密な行列積で作るときの、一度に並べる`a`の水準数。
const DENSE_BLOCK: usize = 1024;

/// `S`の分解が数値的に正定値でない（分散比が倍精度で扱えないほど大きい）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NotPositiveDefinite;

/// `columns`の各列に`M = σ_ε Ω^{-1/2}`を掛けた列を返す。
///
/// `σ_u²`・`σ_λ²`の片方が0なら残る次元の準偏差変換、両方0なら恒等変換になる（積分しない）。
/// `sigma2_eps > 0`、他の2つは0以上であること（分散成分の推定が保証する）。
///
/// # Errors
/// 節点の密行列が数値的に正定値でなければ`NotPositiveDefinite`。
pub(super) fn symmetric_root_two_way(
    columns: &[&[f64]],
    entity: &GroupCodes,
    time: &GroupCodes,
    sigma2_eps: f64,
    sigma2_u: f64,
    sigma2_lambda: f64,
) -> Result<Vec<Vec<f64>>, NotPositiveDefinite> {
    crate::shared::parallelism::ensure_serial();

    let quasi_demean = |groups: &GroupCodes, sigma2: f64| {
        let theta = compute_theta(groups, sigma2_eps, sigma2);
        columns
            .iter()
            .map(|col| quasi_demean_column(col, groups, &theta))
            .collect()
    };
    if sigma2_lambda == 0.0 {
        // `σ_u² = 0`もここに入り、`θ = 0`で恒等変換になる。
        return Ok(quasi_demean(entity, sigma2_u));
    }
    if sigma2_u == 0.0 {
        return Ok(quasi_demean(time, sigma2_lambda));
    }

    let (rho_u, rho_lambda) = (sigma2_u / sigma2_eps, sigma2_lambda / sigma2_eps);
    let entity_term = Dimension {
        groups: entity,
        rho: rho_u,
    };
    let time_term = Dimension {
        groups: time,
        rho: rho_lambda,
    };
    let (a, b) = if entity.n_groups() >= time.n_groups() {
        (entity_term, time_term)
    } else {
        (time_term, entity_term)
    };
    inverse_square_root(columns, a, b, NODE_BUDGET)
}

/// 1つの次元のグループと分散比。
#[derive(Clone, Copy)]
struct Dimension<'a> {
    groups: &'a GroupCodes,
    rho: f64,
}

impl Dimension<'_> {
    /// `ρ · max n_g`
    fn largest(&self) -> f64 {
        self.rho * self.groups.counts().iter().copied().max().unwrap_or(0) as f64
    }
}

/// 数値積分の節点。
#[derive(Debug, Clone, Copy)]
struct Node {
    /// `1 + s²`
    c: f64,
    weight: f64,
}

fn agm(mut a: f64, mut b: f64) -> f64 {
    while (a - b).abs() > 4.0 * f64::EPSILON * a {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    0.5 * (a + b)
}

/// Jacobiの楕円関数`(sn, cn, dn)`（母数`m = k²`、`kp = k'`）。AGMの下降Landen変換
/// （Abramowitz and Stegun 16.4）。
fn jacobi_elliptic(u: f64, m: f64, kp: f64) -> (f64, f64, f64) {
    const MAX_STEPS: usize = 40;
    let mut ratios = [0.0; MAX_STEPS];
    let (mut a, mut b, mut c) = (1.0_f64, kp, m.sqrt());
    let mut steps = 0;
    while c.abs() > f64::EPSILON && steps < MAX_STEPS {
        (a, b, c) = (0.5 * (a + b), (a * b).sqrt(), 0.5 * (a - b));
        ratios[steps] = c / a;
        steps += 1;
    }
    let mut phi = 2.0_f64.powi(steps as i32) * a * u;
    for ratio in ratios[..steps].iter().rev() {
        phi = 0.5 * (phi + (ratio * phi.sin()).asin());
    }
    let (sn, cn) = phi.sin_cos();
    (sn, cn, (cn * cn + kp * kp * sn * sn).sqrt())
}

/// 固有値が`[1, kappa]`の`A`に対する`A^{-1/2} ≈ Σ w_j (A + s_j² I)⁻¹`の節点。
///
/// 中点則の誤差はおよそ`exp(-2π² N / (ln κ + 3))`なので、目標の相対誤差`1e-16`に要る`N`を取る。
fn quadrature_nodes(kappa: f64) -> Vec<Node> {
    let pi = std::f64::consts::PI;
    let count = ((kappa.ln() + 3.0) * 16.0 * std::f64::consts::LN_10 / (2.0 * pi * pi)).ceil();
    let count = count as usize;
    let kp = kappa.sqrt().recip();
    let m = 1.0 - kappa.recip();
    let quarter_period = std::f64::consts::FRAC_PI_2 / agm(1.0, kp);
    let step = quarter_period / count as f64;
    (0..count)
        .map(|j| {
            let u = (j as f64 + 0.5) * step;
            // `u`が`K`に近いと`cn`が桁落ちするので、`K - u`の値から恒等式で求める。
            let (sn, cn, dn) = if u <= 0.5 * quarter_period {
                jacobi_elliptic(u, m, kp)
            } else {
                let (s, c, d) = jacobi_elliptic(quarter_period - u, m, kp);
                (c / d, kp * s / d, kp / d)
            };
            let s = sn / cn;
            Node {
                c: 1.0 + s * s,
                weight: std::f64::consts::FRAC_2_PI * dn / (cn * cn) * step,
            }
        })
        .collect()
}

/// 観測数が`tau`の`a`の水準。
struct TauGroup {
    tau: usize,
    levels: Vec<usize>,
}

fn tau_groups(groups: &GroupCodes) -> Vec<TauGroup> {
    let counts = groups.counts();
    let mut levels: Vec<usize> = (0..groups.n_groups()).collect();
    levels.sort_by_key(|&g| counts[g]);
    levels
        .chunk_by(|&g, &h| counts[g] == counts[h])
        .map(|chunk| TauGroup {
            tau: counts[chunk[0]],
            levels: chunk.to_vec(),
        })
        .collect()
}

/// `add_gram`が使う、`levels`の組の数`Σ n_g²`と、組を直接足し込むか（密な行列積より要素数が十分
/// 少ないか）。
fn gram_plan(levels: &[usize], nb: usize, a_rows: &GroupIndices) -> (usize, bool) {
    let pairs = levels.iter().fold(0_usize, |sum, &g| {
        let rows = a_rows.rows(g).len();
        sum.saturating_add(rows.saturating_mul(rows))
    });
    let dense = levels.len().saturating_mul(nb.saturating_mul(nb));
    (pairs, pairs.saturating_mul(8) < dense)
}

/// `out`に`Σ_{g ∈ levels} w_g n_g n_g'`を足す（`n_g`は`a`の水準`g`の行が現れる`b`の水準ごとの行数、
/// `w_g = weight(g) > 0`）。使うのは下三角だけで、上三角の値は不定。
///
/// 水準あたりの行数が`n_b`に比べて少なければ組を直接足し込み、多ければ水準を区切って密な行列積にする。
fn add_gram(
    out: &mut Mat<f64>,
    levels: &[usize],
    weight: impl Fn(usize) -> f64,
    a_rows: &GroupIndices,
    b_codes: &[usize],
) {
    let nb = out.nrows();
    if gram_plan(levels, nb, a_rows).1 {
        for &g in levels {
            let rows = a_rows.rows(g);
            let value = weight(g);
            for &i in rows {
                let column = out.col_as_slice_mut(b_codes[i]);
                for &r in rows {
                    column[b_codes[r]] += value;
                }
            }
        }
        return;
    }
    for chunk in levels.chunks(DENSE_BLOCK) {
        let mut block = Mat::<f64>::zeros(chunk.len(), nb);
        for (l, &g) in chunk.iter().enumerate() {
            let value = weight(g).sqrt();
            for &i in a_rows.rows(g) {
                block[(l, b_codes[i])] += value;
            }
        }
        // 分解は下三角しか読まないので、下三角だけを足し込む。
        matmul(
            out.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Add,
            block.transpose(),
            BlockStructure::Rectangular,
            block.as_ref(),
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );
    }
}

/// `sum`の下三角に`factor · gram`を足す。
fn add_scaled_lower(sum: &mut Mat<f64>, gram: &Mat<f64>, factor: f64) {
    for q in 0..sum.ncols() {
        let source = &gram.col_as_slice(q)[q..];
        for (target, value) in sum.col_as_slice_mut(q)[q..].iter_mut().zip(source) {
            *target += factor * value;
        }
    }
}

/// `add_gram`が`levels`に費やす演算量の見積もり（密な行列積の1要素を1とする）。
fn gram_cost(levels: &[usize], nb: usize, a_rows: &GroupIndices) -> f64 {
    let (pairs, direct) = gram_plan(levels, nb, a_rows);
    if direct {
        SPARSE_PAIR_COST * pairs as f64
    } else {
        levels.len() as f64 * (nb as f64).powi(2)
    }
}

/// `τ`ごとの外積の和を作って全節点で使い回す方が、節点ごとに直接作るより速いか。
///
/// 使い回すと`τ`の種類ごとに`n_b × n_b`の行列の初期化と節点数回の加算が要るので、`τ`の種類が多く
/// 水準が分散していると、直接作る方が速い。
fn reusing_tau_sums_pays_off(
    n_nodes: usize,
    nb: usize,
    taus: &[TauGroup],
    a_rows: &GroupIndices,
) -> bool {
    let n_nodes = n_nodes as f64;
    let accumulate = ACCUMULATE_COST * (nb as f64) * (nb as f64 + 1.0) / 2.0;
    let (mut shared, mut direct) = (0.0, 0.0);
    for group in taus {
        let cost = gram_cost(&group.levels, nb, a_rows);
        shared += cost + (n_nodes + 1.0) * accumulate;
        direct += n_nodes * cost;
    }
    shared < direct
}

/// `τ`ごとの`Σ_g n_g n_g'`を一度作り、全節点に重み付きで足す。
fn grams_from_tau_sums(
    nodes: &[Node],
    rho_a: f64,
    nb: usize,
    taus: &[TauGroup],
    a_rows: &GroupIndices,
    b_codes: &[usize],
) -> Vec<Mat<f64>> {
    let mut sums: Vec<Mat<f64>> = nodes.iter().map(|_| Mat::<f64>::zeros(nb, nb)).collect();
    let mut gram = Mat::<f64>::zeros(nb, nb);
    for group in taus {
        gram.fill(0.0);
        add_gram(&mut gram, &group.levels, |_| 1.0, a_rows, b_codes);
        for (node, sum) in nodes.iter().zip(&mut sums) {
            add_scaled_lower(sum, &gram, rho_a / (node.c + rho_a * group.tau as f64));
        }
    }
    sums
}

/// 節点ごとに、重み付きの和を直接作る。
fn grams_per_node(
    nodes: &[Node],
    rho_a: f64,
    nb: usize,
    taus: &[TauGroup],
    a_rows: &GroupIndices,
    b_codes: &[usize],
) -> Vec<Mat<f64>> {
    let levels: Vec<usize> = taus.iter().flat_map(|g| g.levels.iter().copied()).collect();
    nodes
        .iter()
        .map(|node| {
            let mut sum = Mat::<f64>::zeros(nb, nb);
            let weight = |g: usize| rho_a / (node.c + rho_a * a_rows.rows(g).len() as f64);
            add_gram(&mut sum, &levels, weight, a_rows, b_codes);
            sum
        })
        .collect()
}

/// 節点`nodes`ごとの`Σ_g f_g n_g n_g'`（`f_g = ρ_a / (c + ρ_a n_g)`、下三角）。
///
/// 重みは観測数`τ`にしか依存しないので、`τ`ごとの外積の和を全節点で使い回せる。演算量の見積もりで、
/// 使い回すか節点ごとに直接作るかを選ぶ。
fn weighted_grams(
    nodes: &[Node],
    rho_a: f64,
    nb: usize,
    taus: &[TauGroup],
    a_rows: &GroupIndices,
    b_codes: &[usize],
) -> Vec<Mat<f64>> {
    let build = if reusing_tau_sums_pays_off(nodes.len(), nb, taus, a_rows) {
        grams_from_tau_sums
    } else {
        grams_per_node
    };
    build(nodes, rho_a, nb, taus, a_rows, b_codes)
}

/// `A^{-1/2} v`（`a.rho > 0`・`b.rho > 0`）。
fn inverse_square_root(
    columns: &[&[f64]],
    a: Dimension<'_>,
    b: Dimension<'_>,
    node_budget: usize,
) -> Result<Vec<Vec<f64>>, NotPositiveDefinite> {
    let kappa = 1.0 + a.largest() + b.largest();
    if !kappa.is_finite() {
        return Err(NotPositiveDefinite);
    }
    let nodes = quadrature_nodes(kappa);
    let n = a.groups.nobs();
    let nb = b.groups.n_groups();
    let k = columns.len();
    let a_rows = a.groups.group_indices();
    let b_codes = b.groups.codes();
    let taus = tau_groups(a.groups);

    // 節点によらない前処理: `a`の水準平均と、`D_b' (v - 水準平均)`。
    let mut means = Mat::<f64>::zeros(a.groups.n_groups(), k);
    let mut within_sums = Mat::<f64>::zeros(nb, k);
    for (g, rows) in a_rows.iter().enumerate() {
        for (j, column) in columns.iter().enumerate() {
            let mean = rows.iter().map(|&i| column[i]).sum::<f64>() / rows.len() as f64;
            means[(g, j)] = mean;
            for &i in rows {
                within_sums[(b_codes[i], j)] += column[i] - mean;
            }
        }
    }

    // 右辺`D_b' Ω_a⁻¹ v`を全節点ぶん作る。
    let mut solutions: Vec<Mat<f64>> = nodes
        .iter()
        .map(|node| &within_sums * Scale(node.c.recip()))
        .collect();
    let mut tau_sums = Mat::<f64>::zeros(nb, k);
    for group in &taus {
        tau_sums.fill(0.0);
        for &g in &group.levels {
            for &i in a_rows.rows(g) {
                for j in 0..k {
                    tau_sums[(b_codes[i], j)] += means[(g, j)];
                }
            }
        }
        for (node, rhs) in nodes.iter().zip(&mut solutions) {
            *rhs += &tau_sums * Scale((node.c + a.rho * group.tau as f64).recip());
        }
    }

    // 節点ごとに`S z = D_b' Ω_a⁻¹ v`を解く。
    let batch = (node_budget / nb.saturating_mul(nb).max(1)).clamp(1, nodes.len());
    for (batch_nodes, batch_solutions) in nodes.chunks(batch).zip(solutions.chunks_mut(batch)) {
        let weighted = weighted_grams(batch_nodes, a.rho, nb, &taus, &a_rows, b_codes);
        for ((node, mut system), solution) in batch_nodes.iter().zip(weighted).zip(batch_solutions)
        {
            // `S = I + (ρ_b/c)(diag(n_h) - Σ_τ ρ_a/(c + ρ_a τ) G_τ)`
            let scale = b.rho / node.c;
            for q in 0..nb {
                for v in system.col_as_slice_mut(q) {
                    *v *= -scale;
                }
                system[(q, q)] += 1.0 + scale * b.groups.counts()[q] as f64;
            }
            let llt = system.llt(Side::Lower).map_err(|_| NotPositiveDefinite)?;
            llt.solve_in_place(solution.as_mut());
        }
    }

    // `Σ_j w_j (A + s_j² I)⁻¹ v`を、行の走査1回で組み立てる。
    let within_weight: f64 = nodes.iter().map(|node| node.weight / node.c).sum();
    let mut shared = Mat::<f64>::zeros(nb, k);
    for (node, solution) in nodes.iter().zip(&solutions) {
        shared += solution * Scale(node.weight * b.rho / node.c);
    }
    let mut out = vec![vec![0.0; n]; k];
    let mut by_tau = Mat::<f64>::zeros(nb, k);
    for group in &taus {
        let size = a.rho * group.tau as f64;
        let mean_weight: f64 = nodes.iter().map(|node| node.weight / (node.c + size)).sum();
        by_tau.fill(0.0);
        for (node, solution) in nodes.iter().zip(&solutions) {
            let weight = node.weight * b.rho * a.rho / (node.c * (node.c + size));
            by_tau += solution * Scale(weight);
        }
        for &g in &group.levels {
            let rows = a_rows.rows(g);
            for (j, column) in columns.iter().enumerate() {
                let mean = means[(g, j)];
                let level_sum: f64 = rows.iter().map(|&i| by_tau[(b_codes[i], j)]).sum();
                for &i in rows {
                    out[j][i] = within_weight * (column[i] - mean) + mean_weight * mean
                        - (shared[(b_codes[i], j)] - level_sum);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::common::quasi_demean_two_way;
    use crate::panel::re::transform::compute_two_way_theta;
    use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

    /// `(個体, 時点)`の行の一覧。
    type Rows = Vec<(usize, usize)>;

    struct Panel {
        entity: GroupCodes,
        time: GroupCodes,
        columns: Vec<Vec<f64>>,
    }

    impl Panel {
        fn new(rows: &Rows) -> Self {
            let codes = |values: Vec<usize>| {
                let labels: Vec<String> = values.iter().map(|v| format!("{v:06}")).collect();
                GroupCodes::from_labels(&labels)
            };
            let entity = codes(rows.iter().map(|r| r.0).collect());
            let time = codes(rows.iter().map(|r| r.1).collect());
            let wave = |i: usize, a: f64, b: f64| (a * i as f64 + b).sin() * 3.0;
            let n = rows.len();
            let columns = vec![
                vec![1.0; n],
                (0..n).map(|i| wave(i, 0.7, 0.1)).collect(),
                (0..n)
                    .map(|i| {
                        wave(i, 2.3, 1.0) + wave(rows[i].0, 1.1, 0.0) + wave(rows[i].1, 0.9, 2.0)
                    })
                    .collect(),
            ];
            Self {
                entity,
                time,
                columns,
            }
        }

        fn slices(&self) -> Vec<&[f64]> {
            self.columns.iter().map(Vec::as_slice).collect()
        }

        fn transform(&self, ratios: (f64, f64)) -> Vec<Vec<f64>> {
            symmetric_root_two_way(
                &self.slices(),
                &self.entity,
                &self.time,
                SIGMA2_EPS,
                ratios.0 * SIGMA2_EPS,
                ratios.1 * SIGMA2_EPS,
            )
            .unwrap()
        }

        /// `A = I + ρ_u D_u D_u' + ρ_λ D_λ D_λ'`
        fn dense_a(&self, ratios: (f64, f64)) -> Mat<f64> {
            let (e, t) = (self.entity.codes(), self.time.codes());
            Mat::from_fn(e.len(), e.len(), |i, j| {
                f64::from(u8::from(i == j))
                    + ratios.0 * f64::from(u8::from(e[i] == e[j]))
                    + ratios.1 * f64::from(u8::from(t[i] == t[j]))
            })
        }
    }

    const SIGMA2_EPS: f64 = 1.7;

    const RATIOS: [(f64, f64); 6] = [
        (0.01, 0.02),
        (0.1, 3.0),
        (1.0, 0.5),
        (10.0, 5.0),
        (1e3, 1e2),
        (1e6, 1e4),
    ];

    /// 分散比`κ`が大きいほど丸め誤差が拡大する。
    fn tolerance(ratios: (f64, f64)) -> f64 {
        if ratios.0.max(ratios.1) > 1e4 {
            1e-9
        } else {
            1e-11
        }
    }

    fn balanced(n_entities: usize, n_periods: usize) -> Rows {
        (0..n_entities)
            .flat_map(|e| (0..n_periods).map(move |t| (e, t)))
            .collect()
    }

    /// 欠落のあるパネル・観測数の偏ったパネル・ほぼ非連結の輪・2つの非連結成分・重複行。
    fn unbalanced_panels() -> Vec<(&'static str, Rows)> {
        let missing: Rows = balanced(30, 7)
            .into_iter()
            .filter(|&(e, t)| (e * 3 + t * 5) % 7 > 1)
            .collect();
        let uneven: Rows = (0..25)
            .flat_map(|e| {
                let periods = if e % 8 == 0 { 12 } else { 2 };
                (0..periods).map(move |k| (e, (e * 5 + k) % 12))
            })
            .collect();
        // 各個体は隣り合う2時点だけで、全体で輪を1つ作る（閉路が無いとwithin残差が恒等的に0になる）。
        let chain: Rows = (0..20).flat_map(|e| [(e, e), (e, (e + 1) % 20)]).collect();
        let disconnected: Rows = balanced(5, 3)
            .into_iter()
            .chain(balanced(6, 4).into_iter().map(|(e, t)| (e + 5, t + 3)))
            .collect();
        let mut repeated = missing.clone();
        repeated.extend(missing.iter().step_by(3).copied().collect::<Vec<_>>());
        // 時点の方が水準が多い（役割が入れ替わる向き）。
        let wide: Rows = missing.iter().map(|&(e, t)| (t, e)).collect();
        vec![
            ("missing", missing),
            ("uneven", uneven),
            ("chain", chain),
            ("disconnected", disconnected),
            ("repeated", repeated),
            ("wide", wide),
        ]
    }

    /// 列ごとの`‖actual - expected‖ / ‖expected‖`を確かめる。
    fn assert_columns(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}");
        for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
            let difference: f64 = a.iter().zip(e).map(|(x, y)| (x - y).powi(2)).sum();
            let size: f64 = e.iter().map(|y| y * y).sum();
            let relative = (difference / size).sqrt();
            assert!(relative <= tol, "{label} column {j}: {relative:e}");
        }
    }

    #[test]
    fn matches_the_closed_form_on_balanced_panels() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "matches_the_closed_form_on_balanced_panels",
            || {
                // 2つ目は`τ`の水準が多く、外積の和を区切った行列積で作る経路。
                for (n_entities, n_periods) in [(12, 5), (DENSE_BLOCK + 300, 4), (4, 30)] {
                    let panel = Panel::new(&balanced(n_entities, n_periods));
                    for ratios in RATIOS {
                        let theta = compute_two_way_theta(
                            SIGMA2_EPS,
                            ratios.0 * SIGMA2_EPS,
                            ratios.1 * SIGMA2_EPS,
                            n_entities,
                            n_periods,
                        );
                        let expected: Vec<Vec<f64>> = panel
                            .columns
                            .iter()
                            .map(|c| quasi_demean_two_way(c, &panel.entity, &panel.time, theta))
                            .collect();
                        assert_columns(
                            &panel.transform(ratios),
                            &expected,
                            tolerance(ratios),
                            &format!("{n_entities}x{n_periods} {ratios:?}"),
                        );
                    }
                }
            },
        );
    }

    #[test]
    fn matches_the_eigendecomposition_of_the_dense_covariance() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "matches_the_eigendecomposition_of_the_dense_covariance",
            || {
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    for ratios in &RATIOS[..5] {
                        let eigen = panel
                            .dense_a(*ratios)
                            .self_adjoint_eigen(Side::Lower)
                            .unwrap();
                        let (u, lambda) = (eigen.U(), eigen.S().column_vector());
                        let n = rows.len();
                        let expected: Vec<Vec<f64>> = panel
                            .columns
                            .iter()
                            .map(|column| {
                                let v = Mat::from_fn(n, 1, |i, _| column[i]);
                                let mut coordinates = u.transpose() * &v;
                                for i in 0..n {
                                    coordinates[(i, 0)] /= lambda[i].sqrt();
                                }
                                let back = u * &coordinates;
                                (0..n).map(|i| back[(i, 0)]).collect()
                            })
                            .collect();
                        // 固有値分解の側にも`κ`倍の丸め誤差があるので、閉形式との比較より緩める。
                        assert_columns(
                            &panel.transform(*ratios),
                            &expected,
                            1e-10,
                            &format!("{label} {ratios:?}"),
                        );
                    }
                }
            },
        );
    }

    #[test]
    fn applying_the_root_twice_solves_the_covariance_system() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "applying_the_root_twice_solves_the_covariance_system",
            || {
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    for ratios in &RATIOS[..4] {
                        let once = panel.transform(*ratios);
                        let slices: Vec<&[f64]> = once.iter().map(Vec::as_slice).collect();
                        let twice = symmetric_root_two_way(
                            &slices,
                            &panel.entity,
                            &panel.time,
                            SIGMA2_EPS,
                            ratios.0 * SIGMA2_EPS,
                            ratios.1 * SIGMA2_EPS,
                        )
                        .unwrap();
                        let a = panel.dense_a(*ratios);
                        let n = rows.len();
                        let llt = a.llt(Side::Lower).unwrap();
                        let expected: Vec<Vec<f64>> = panel
                            .columns
                            .iter()
                            .map(|column| {
                                let x = llt.solve(&Mat::from_fn(n, 1, |i, _| column[i]));
                                (0..n).map(|i| x[(i, 0)]).collect()
                            })
                            .collect();
                        assert_columns(&twice, &expected, 1e-10, &format!("{label} {ratios:?}"));
                    }
                }
            },
        );
    }

    #[test]
    fn leaves_columns_orthogonal_to_all_dummies_unchanged() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "leaves_columns_orthogonal_to_all_dummies_unchanged",
            || {
                // 2-way within変換した列は`D_u`・`D_λ`に直交するので、`M x̃ = x̃`。
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    let mut within = panel.columns[2].clone();
                    for _ in 0..20_000 {
                        for groups in [&panel.entity, &panel.time] {
                            within =
                                quasi_demean_column(&within, groups, &vec![1.0; groups.n_groups()]);
                        }
                    }
                    for ratios in RATIOS {
                        let out = symmetric_root_two_way(
                            &[&within],
                            &panel.entity,
                            &panel.time,
                            SIGMA2_EPS,
                            ratios.0 * SIGMA2_EPS,
                            ratios.1 * SIGMA2_EPS,
                        )
                        .unwrap();
                        assert_columns(
                            &out,
                            std::slice::from_ref(&within),
                            tolerance(ratios),
                            &format!("{label} {ratios:?}"),
                        );
                    }
                }
            },
        );
    }

    #[test]
    fn does_not_depend_on_which_dimension_is_called_the_entity() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "does_not_depend_on_which_dimension_is_called_the_entity",
            || {
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    let swapped = symmetric_root_two_way(
                        &panel.slices(),
                        &panel.time,
                        &panel.entity,
                        SIGMA2_EPS,
                        3.0,
                        0.4,
                    )
                    .unwrap();
                    let direct = symmetric_root_two_way(
                        &panel.slices(),
                        &panel.entity,
                        &panel.time,
                        SIGMA2_EPS,
                        0.4,
                        3.0,
                    )
                    .unwrap();
                    assert_columns(&swapped, &direct, 1e-12, label);
                }
                // 水準数が同じなら、どちらを密行列にしても同じ値になる。
                let square: Rows = balanced(9, 9)
                    .into_iter()
                    .filter(|&(e, t)| (e + 2 * t) % 5 != 0)
                    .collect();
                let panel = Panel::new(&square);
                let term = |groups, rho| Dimension { groups, rho };
                let one = inverse_square_root(
                    &panel.slices(),
                    term(&panel.entity, 0.4),
                    term(&panel.time, 3.0),
                    NODE_BUDGET,
                )
                .unwrap();
                let other = inverse_square_root(
                    &panel.slices(),
                    term(&panel.time, 3.0),
                    term(&panel.entity, 0.4),
                    NODE_BUDGET,
                )
                .unwrap();
                assert_columns(&one, &other, 1e-12, "square");
            },
        );
    }

    #[test]
    fn the_node_budget_does_not_change_the_result() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "the_node_budget_does_not_change_the_result",
            || {
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    let run = |budget| {
                        inverse_square_root(
                            &panel.slices(),
                            Dimension {
                                groups: &panel.entity,
                                rho: 2.0,
                            },
                            Dimension {
                                groups: &panel.time,
                                rho: 0.7,
                            },
                            budget,
                        )
                        .unwrap()
                    };
                    let all_at_once = run(usize::MAX);
                    let n_periods = panel.time.n_groups();
                    for budget in [0, 3 * n_periods * n_periods] {
                        assert_columns(&run(budget), &all_at_once, 1e-13, label);
                    }
                }
            },
        );
    }

    #[test]
    fn reusing_tau_sums_and_summing_per_node_give_the_same_grams() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "reusing_tau_sums_and_summing_per_node_give_the_same_grams",
            || {
                let nodes = quadrature_nodes(50.0);
                for (label, rows) in unbalanced_panels() {
                    let panel = Panel::new(&rows);
                    let a_rows = panel.entity.group_indices();
                    let taus = tau_groups(&panel.entity);
                    let nb = panel.time.n_groups();
                    let codes = panel.time.codes();
                    let reused = grams_from_tau_sums(&nodes, 1.3, nb, &taus, &a_rows, codes);
                    let direct = grams_per_node(&nodes, 1.3, nb, &taus, &a_rows, codes);
                    for (one, other) in reused.iter().zip(&direct) {
                        for q in 0..nb {
                            for r in q..nb {
                                let (x, y) = (one[(r, q)], other[(r, q)]);
                                assert!(
                                    (x - y).abs() <= 1e-13 * y.abs(),
                                    "{label} ({r},{q}) {x} {y}"
                                );
                            }
                        }
                    }
                }
            },
        );
    }

    #[test]
    fn tau_sums_are_reused_only_when_it_saves_work() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "tau_sums_are_reused_only_when_it_saves_work",
            || {
                // 個体ごとに`count(e)`行を、時点にずらして置いたパネル。
                let panel =
                    |n_entities: usize, n_periods: usize, count: &dyn Fn(usize) -> usize| {
                        let rows: Rows = (0..n_entities)
                            .flat_map(|e| (0..count(e)).map(move |k| (e, (e * 31 + k) % n_periods)))
                            .collect();
                        Panel::new(&rows)
                    };
                let pays_off = |panel: &Panel| {
                    reusing_tau_sums_pays_off(
                        12,
                        panel.time.n_groups(),
                        &tau_groups(&panel.entity),
                        &panel.entity.group_indices(),
                    )
                };
                // 観測数の種類が少なく、種類あたりの個体が多い: 使い回す。
                assert!(pays_off(&panel(4000, 20, &|e| 2 + e % 3)));
                // 観測数の種類が多く、時点も多い: 節点ごとに直接作る。
                assert!(!pays_off(&panel(300, 200, &|e| 2 + e % 150)));
            },
        );
    }

    #[test]
    fn a_zero_component_reduces_to_one_way_quasi_demeaning() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "a_zero_component_reduces_to_one_way_quasi_demeaning",
            || {
                let (_, rows) = unbalanced_panels().swap_remove(0);
                let panel = Panel::new(&rows);
                let one_way = |groups: &GroupCodes, sigma2: f64| -> Vec<Vec<f64>> {
                    let theta = compute_theta(groups, SIGMA2_EPS, sigma2);
                    panel
                        .columns
                        .iter()
                        .map(|c| quasi_demean_column(c, groups, &theta))
                        .collect()
                };
                assert_columns(
                    &panel.transform((2.0, 0.0)),
                    &one_way(&panel.entity, 2.0 * SIGMA2_EPS),
                    0.0,
                    "entity only",
                );
                assert_columns(
                    &panel.transform((0.0, 2.0)),
                    &one_way(&panel.time, 2.0 * SIGMA2_EPS),
                    0.0,
                    "time only",
                );
                assert_eq!(panel.transform((0.0, 0.0)), panel.columns);
                // 積分の式も、分散比が0に近づくと準偏差変換につながる。
                assert_columns(
                    &panel.transform((2.0, 1e-12)),
                    &panel.transform((2.0, 0.0)),
                    1e-10,
                    "limit",
                );
            },
        );
    }

    #[test]
    fn a_ratio_beyond_double_precision_is_reported() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "a_ratio_beyond_double_precision_is_reported",
            || {
                let (_, rows) = unbalanced_panels().swap_remove(0);
                let panel = Panel::new(&rows);
                let result = symmetric_root_two_way(
                    &panel.slices(),
                    &panel.entity,
                    &panel.time,
                    1e-300,
                    1e300,
                    1e300,
                );
                assert_eq!(result, Err(NotPositiveDefinite));
            },
        );
    }

    #[test]
    fn jacobi_elliptic_satisfies_its_identities() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "jacobi_elliptic_satisfies_its_identities",
            || {
                for m in [0.0_f64, 0.3, 0.9, 0.999_999] {
                    let kp = (1.0 - m).sqrt();
                    let quarter_period = std::f64::consts::FRAC_PI_2 / agm(1.0, kp);
                    let (sn, cn, dn) = jacobi_elliptic(0.5 * quarter_period, m, kp);
                    // `sn(K/2) = 1 / √(1 + k')`
                    assert!((sn - (1.0 + kp).sqrt().recip()).abs() < 1e-14, "m={m}");
                    assert!((sn * sn + cn * cn - 1.0).abs() < 1e-14, "m={m}");
                    assert!((dn * dn + m * sn * sn - 1.0).abs() < 1e-14, "m={m}");
                }
            },
        );
    }
}
