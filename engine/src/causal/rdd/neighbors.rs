//! 最近傍法の残差。

use super::options::NN_MATCHES;

/// 距離の差がこの割合以内なら同じ距離とみなす（`sqrt(f64::EPSILON)`）。丸めた値の`running`では、
/// 10進では同じ距離が2進では食い違うため、厳密に比べると隣の数が変わる。
fn tied_within(distance: f64, limit: f64) -> bool {
    distance <= limit + limit * f64::EPSILON.sqrt()
}

/// `running`（昇順）の各観測の最近傍法の残差 `sqrt(J/(J+1)) (y_i - 隣のyの平均)`。
///
/// 隣は自分を除いて近い順に[`NN_MATCHES`]個（観測がそれより少なければ全て）で、最も遠い隣と同じ距離の
/// 観測は全て含める（`J`は含めた数）。平均は`y_i`との偏差で求めるので、`y`が一定の部分の残差は
/// 厳密に0になる。観測が1つだけのときは0。
///
/// 隣は`running`の値ごとに決まるので、同じ値の観測はまとめて数える（同じ値が大量にあっても、
/// 計算量が値の重複の2乗にならない）。
pub(super) fn nn_residuals(running: &[f64], y: &[f64]) -> Vec<f64> {
    let n = running.len();
    let mut residuals = vec![0.0; n];
    if n < 2 {
        return residuals;
    }
    let target = NN_MATCHES.min(n - 1);

    // 同じ値の観測の範囲と、組の最初の`y`からの偏差の和。組ごとの基準にするので、一定の`y`の偏差は
    // 丸め誤差なしで0になり、隣でない観測の値は残差に影響しない。
    let mut groups: Vec<(usize, usize, f64)> = Vec::new();
    let mut start = 0;
    for end in 1..=n {
        if end == n || running[end] != running[start] {
            groups.push((start, end, y[start..end].iter().map(|v| v - y[start]).sum()));
            start = end;
        }
    }

    for (g, &(start, end, _)) in groups.iter().enumerate() {
        let value = running[start];
        let distance = |h: usize| (running[groups[h].0] - value).abs();
        // `groups[lo..hi]`が、自分の値の組と、隣に含める値の組。
        let (mut lo, mut hi) = (g, g + 1);
        let mut count = end - start - 1;
        let mut limit = 0.0;
        while count < target {
            let left = (lo > 0).then(|| distance(lo - 1));
            let right = (hi < groups.len()).then(|| distance(hi));
            limit = match (left, right) {
                (Some(l), Some(r)) => l.min(r),
                (Some(l), None) => l,
                (None, Some(r)) => r,
                (None, None) => break,
            };
            if left.is_some_and(|l| l <= limit) {
                lo -= 1;
                count += groups[lo].1 - groups[lo].0;
            }
            if right.is_some_and(|r| r <= limit) {
                count += groups[hi].1 - groups[hi].0;
                hi += 1;
            }
        }
        // 丸めの差しかない距離の組を足す。
        while lo > 0 && tied_within(distance(lo - 1), limit) {
            lo -= 1;
            count += groups[lo].1 - groups[lo].0;
        }
        while hi < groups.len() && tied_within(distance(hi), limit) {
            count += groups[hi].1 - groups[hi].0;
            hi += 1;
        }

        let scale = (count as f64 / (count as f64 + 1.0)).sqrt();
        for i in start..end {
            // `count`は自分を除いた数。自分との偏差は0なので、和に自分が入っていても変わらない。
            let deviation: f64 = groups[lo..hi]
                .iter()
                .map(|&(a, b, sum)| sum + (b - a) as f64 * (y[a] - y[i]))
                .sum();
            residuals[i] = -scale * deviation / count as f64;
        }
    }
    residuals
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 定義どおりに全ての組を調べる`O(n²)`の計算。
    fn brute_force(running: &[f64], y: &[f64]) -> Vec<f64> {
        let n = running.len();
        (0..n)
            .map(|i| {
                let mut distances: Vec<f64> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| (running[j] - running[i]).abs())
                    .collect();
                distances.sort_by(f64::total_cmp);
                let limit = distances[NN_MATCHES.min(n - 1) - 1];
                let near: Vec<usize> = (0..n)
                    .filter(|&j| j != i && tied_within((running[j] - running[i]).abs(), limit))
                    .collect();
                let mean = near.iter().map(|&j| y[j]).sum::<f64>() / near.len() as f64;
                (near.len() as f64 / (near.len() as f64 + 1.0)).sqrt() * (y[i] - mean)
            })
            .collect()
    }

    fn assert_matches_brute_force(running: &[f64]) {
        let y: Vec<f64> = (0..running.len())
            .map(|i| ((i * 37 % 11) as f64).sin() + i as f64 * 0.01)
            .collect();
        for (i, (got, want)) in nn_residuals(running, &y)
            .iter()
            .zip(brute_force(running, &y))
            .enumerate()
        {
            assert!((got - want).abs() < 1e-12, "row {i}: {got} vs {want}");
        }
    }

    #[test]
    fn matches_the_definition_with_distinct_values_ties_and_small_samples() {
        let spread: Vec<f64> = (0..40).map(|i| (i as f64).powf(1.3)).collect();
        assert_matches_brute_force(&spread);
        let mut heavy: Vec<f64> = (0..60).map(|i| (i / 7) as f64).collect();
        assert_matches_brute_force(&heavy);
        heavy.truncate(3);
        assert_matches_brute_force(&heavy);
        assert_matches_brute_force(&[0.0, 1.0]);
    }

    #[test]
    fn distances_that_differ_only_by_rounding_are_tied() {
        // 2桁に丸めた値では、0.13-0.12と0.12-0.11が2進で食い違う。
        let running: Vec<f64> = (0..50).map(|i| (i / 2) as f64 / 100.0).collect();
        assert!(running[26] - running[24] != running[24] - running[22]);
        assert_matches_brute_force(&running);

        // 中央の観測の隣は、両側の2つずつ（3番目と4番目の距離が同じ）。
        let running = [0.11, 0.115, 0.12, 0.125, 0.13];
        let y = [1.0, 2.0, 10.0, 3.0, 5.0];
        let expected = (4.0_f64 / 5.0).sqrt() * (10.0 - 11.0 / 4.0);
        assert!((nn_residuals(&running, &y)[2] - expected).abs() < 1e-12);
    }

    #[test]
    fn a_constant_outcome_gives_exactly_zero_residuals() {
        let running: Vec<f64> = (0..30).map(|i| (i % 9) as f64).collect::<Vec<_>>();
        let mut sorted = running.clone();
        sorted.sort_by(f64::total_cmp);
        let residuals = nn_residuals(&sorted, &[0.1; 30]);
        assert!(residuals.iter().all(|&r| r == 0.0), "{residuals:?}");
    }

    #[test]
    fn a_single_observation_has_no_neighbor() {
        assert_eq!(nn_residuals(&[1.0], &[2.0]), [0.0]);
    }
}
