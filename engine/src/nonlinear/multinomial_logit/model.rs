//! softmaxの確率・対数確率と、対数尤度。
//!
//! 係数は「基準以外の`m = J-1`個の方程式」を外側に並べた長さ`m·k`のベクトルで、基準カテゴリの
//! 線形予測子は0。カテゴリは方程式の番号`0..m`で表し、基準カテゴリは`m`とする。

use faer::Mat;

use crate::nonlinear::common::compensated_sum;
use crate::shared::avx_state::clear_upper_avx_state;

/// 行列の行を一度に扱う数。線形予測子とHessianの作業領域を`n`に依らない大きさにする。
pub(super) const BLOCK_ROWS: usize = 1024;

/// 1観測の確率。
pub(super) struct RowProbabilities<'a> {
    /// 観測の番号
    pub(super) row: usize,
    /// 基準以外の方程式の線形予測子（`m`個）
    eta: &'a [f64],
    /// 確率（`m + 1`個。最後が基準カテゴリ）
    probabilities: &'a [f64],
    /// 線形予測子（基準の0を含む）の最大値
    max_eta: f64,
    /// `ln Σ exp(η - max_eta)`
    ln_total: f64,
}

impl RowProbabilities<'_> {
    /// カテゴリ`j`の確率。
    pub(super) fn probability(&self, j: usize) -> f64 {
        self.probabilities[j]
    }

    /// `1 - P_j`。他のカテゴリの和で作るので、`P_j`が1に近くても桁落ちしない。
    pub(super) fn complement(&self, j: usize) -> f64 {
        self.probabilities
            .iter()
            .enumerate()
            .filter(|&(l, _)| l != j)
            .map(|(_, &p)| p)
            .sum()
    }

    /// `ln P_j`。確率を経由しないので、`P_j`が0にアンダーフローしても有限。
    pub(super) fn log_probability(&self, j: usize) -> f64 {
        let eta = self.eta.get(j).copied().unwrap_or(0.0);
        (eta - self.max_eta) - self.ln_total
    }
}

/// 確率を`probabilities`（`eta.len() + 1`個。最後が基準）に書き、`(max_eta, ln_total)`を返す。
/// 最大の項を`ln_1p`の外に出すので、1つのカテゴリの確率が1に近いときも`ln P`が正確。
pub(super) fn softmax(eta: &[f64], probabilities: &mut [f64]) -> (f64, f64) {
    let mut max_eta = 0.0;
    let mut largest = eta.len();
    for (j, &value) in eta.iter().enumerate() {
        if value > max_eta {
            max_eta = value;
            largest = j;
        }
    }
    let mut rest = 0.0;
    for (j, p) in probabilities.iter_mut().enumerate() {
        *p = (eta.get(j).copied().unwrap_or(0.0) - max_eta).exp();
        if j != largest {
            rest += *p;
        }
    }
    let total = 1.0 + rest;
    for p in probabilities.iter_mut() {
        *p /= total;
    }
    (max_eta, rest.ln_1p())
}

/// `categories`の中の位置（コードの昇順）から方程式の番号にする。基準以外は昇順に`0..m`、基準は`m`。
pub(super) fn equation_of(position: usize, base_index: usize, n_equations: usize) -> usize {
    match position.cmp(&base_index) {
        std::cmp::Ordering::Less => position,
        std::cmp::Ordering::Equal => n_equations,
        std::cmp::Ordering::Greater => position - 1,
    }
}

/// 行`start..start + n_rows`の確率を、行の順に`f`へ渡す。`params`の長さは`x.ncols()`の倍数。
pub(super) fn visit_rows(
    x: &Mat<f64>,
    params: &[f64],
    start: usize,
    n_rows: usize,
    mut f: impl FnMut(RowProbabilities<'_>),
) {
    let k = x.ncols();
    let m = params.len() / k;
    let coefficients = Mat::from_fn(k, m, |c, j| params[j * k + c]);
    let eta_block = x.as_ref().subrows(start, n_rows) * &coefficients;
    // 下の行ごとのループは`exp`を呼ぶ（`shared::avx_state`）。
    clear_upper_avx_state();
    let mut eta = vec![0.0; m];
    let mut probabilities = vec![0.0; m + 1];
    for r in 0..n_rows {
        for (j, value) in eta.iter_mut().enumerate() {
            *value = *eta_block.get(r, j);
        }
        let (max_eta, ln_total) = softmax(&eta, &mut probabilities);
        f(RowProbabilities {
            row: start + r,
            eta: &eta,
            probabilities: &probabilities,
            max_eta,
            ln_total,
        });
    }
}

/// 行ブロックの`(開始行, 行数)`。
pub(super) fn blocks(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n)
        .step_by(BLOCK_ROWS)
        .map(move |start| (start, BLOCK_ROWS.min(n - start)))
}

/// 対数尤度`Σᵢ ln P(y = yᵢ | xᵢ)`。`outcome`は観測ごとのカテゴリ（基準は`m`）。
pub(super) fn log_likelihood(x: &Mat<f64>, outcome: &[usize], params: &[f64]) -> f64 {
    compensated_sum(blocks(x.nrows()).flat_map(|(start, n_rows)| {
        let mut terms = Vec::with_capacity(n_rows);
        visit_rows(x, params, start, n_rows, |row| {
            terms.push(row.log_probability(outcome[row.row]));
        });
        terms
    }))
}

#[cfg(test)]
mod tests {

    use super::*;

    /// 行ごとのループに入る時点で、AVXの上位を使用中のまま残さない（`shared::avx_state`）。速度だけの
    /// 問題なので、値の比較では検出できない。
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn visit_rows_clears_upper_avx_state_before_the_row_loop() {
        use crate::shared::avx_state::detect::Detector;

        let Some(detector) = Detector::new() else {
            return;
        };
        crate::shared::parallelism::ensure_serial();
        // 線形予測子の積がアセンブリのカーネルを通る大きさ。方程式3個では、作業用の配列の確保が
        // libcの`memset`（`vzeroupper`を含む）を通らないので、偶然には掃除されない。
        let x = Mat::from_fn(BLOCK_ROWS, 5, |i, j| ((i + j) % 7) as f64 / 3.0 - 1.0);
        let params = [0.1; 15];

        // ループの中で確保すると`memcpy`等が掃除するので、値を集めずに論理和をとる。
        let mut in_use = false;
        visit_rows(&x, &params, 0, BLOCK_ROWS, |_| {
            in_use |= detector.upper_state_in_use();
        });
        assert!(!in_use);
    }

    #[test]
    fn probabilities_match_the_direct_formula() {
        let eta = [0.3, -1.2, 2.0];
        let mut probabilities = [0.0; 4];
        let (max_eta, ln_total) = softmax(&eta, &mut probabilities);

        let denominator = 1.0 + eta.iter().map(|v| v.exp()).sum::<f64>();
        for (j, p) in probabilities.iter().enumerate() {
            let expected = eta.get(j).map_or(1.0, |v| v.exp()) / denominator;
            assert!((p - expected).abs() < 1e-15, "j={j}: {p} vs {expected}");
        }
        assert_eq!(max_eta, 2.0);
        assert!((max_eta + ln_total - denominator.ln()).abs() < 1e-15);
    }

    /// 線形予測子が`exp`の範囲を超えても、確率は有限で、対数確率は`-∞`にならない。
    #[test]
    fn large_linear_predictors_do_not_overflow() {
        for eta in [[800.0, -800.0], [-800.0, -900.0], [800.0, 800.0]] {
            let mut probabilities = [0.0; 3];
            let (max_eta, ln_total) = softmax(&eta, &mut probabilities);
            let row = RowProbabilities {
                row: 0,
                eta: &eta,
                probabilities: &probabilities,
                max_eta,
                ln_total,
            };
            assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-15);
            for j in 0..3 {
                assert!(row.log_probability(j).is_finite(), "{eta:?} j={j}");
            }
        }
    }

    /// 確率が1に丸まるカテゴリでも、`1 - P`と`ln P`は0にならない。
    #[test]
    fn complement_and_log_probability_keep_precision_near_one() {
        let eta = [40.0, 0.0];
        let mut probabilities = [0.0; 3];
        let (max_eta, ln_total) = softmax(&eta, &mut probabilities);
        let row = RowProbabilities {
            row: 0,
            eta: &eta,
            probabilities: &probabilities,
            max_eta,
            ln_total,
        };
        let rest = 2.0 * (-40.0_f64).exp();
        assert_eq!(row.probability(0), 1.0);
        assert!((row.complement(0) / rest - 1.0).abs() < 1e-12);
        assert!((row.log_probability(0) / -rest - 1.0).abs() < 1e-12);
    }

    /// 行ブロックに分けても、行の順と値は1行ずつの計算と同じ。
    #[test]
    fn log_likelihood_covers_every_row_across_blocks() {
        let n = 2 * BLOCK_ROWS + 3;
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                (i % 7) as f64 / 3.0 - 1.0
            }
        });
        let outcome: Vec<usize> = (0..n).map(|i| i % 3).collect();
        let params = [0.2, -0.5, -0.1, 0.8];

        let expected: f64 = (0..n)
            .map(|i| {
                let eta = [
                    params[0] + params[1] * *x.get(i, 1),
                    params[2] + params[3] * *x.get(i, 1),
                    0.0,
                ];
                eta[outcome[i]] - eta.iter().map(|v: &f64| v.exp()).sum::<f64>().ln()
            })
            .sum();
        let actual = log_likelihood(&x, &outcome, &params);
        assert!((actual / expected - 1.0).abs() < 1e-12, "{actual}");
    }
}
