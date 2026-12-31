//! クラスターのmeat・小標本補正・共分散のテスト。

use super::single_regressor_case;
use crate::shared::covariance::{cluster_correction, cluster_cov_params, cluster_meat};
use crate::shared::group_codes::GroupCodes;
use faer::Mat;

fn codes(ids: &[&str]) -> GroupCodes {
    let ids: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
    GroupCodes::from_labels(&ids)
}

#[test]
fn cluster_meat_sums_scores_within_clusters_before_taking_outer_products() {
    // クラスター a = {行0, 行2}、b = {行1}。スコア s = [1, 2, 3] → S_a = 4、S_b = 2。
    let groups = codes(&["a", "b", "a"]);
    let s = [1.0, 2.0, 3.0];

    let (meat, n_groups) = cluster_meat(&groups, 1, |i, _| s[i]);

    assert_eq!(n_groups, 2);
    assert!((*meat.get(0, 0) - (16.0 + 4.0)).abs() < 1e-12);
}

#[test]
fn cluster_meat_handles_zero_columns_and_a_single_row_per_cluster() {
    // 列数0（スコアが無い）でもパニックせず0×0の行列とクラスター数を返す。
    let groups = codes(&["a", "b", "a"]);
    let (meat, n_groups) = cluster_meat(&groups, 0, |_, _| unreachable!());
    assert_eq!((meat.nrows(), meat.ncols(), n_groups), (0, 0, 2));

    // クラスターが全て1行（G = n）なら、行ごとのスコアの外積の和になる。
    let singles = codes(&["x", "y", "z"]);
    let (meat, n_groups) = cluster_meat(&singles, 2, |i, a| (i + 1) as f64 * (a + 1) as f64);
    assert_eq!(n_groups, 3);
    // s_i = (i+1)·[1, 2] → Σ (i+1)² · [[1, 2], [2, 4]] = 14 · [[1, 2], [2, 4]]
    assert_eq!(*meat.get(0, 0), 14.0);
    assert_eq!(*meat.get(0, 1), 28.0);
    assert_eq!(*meat.get(1, 1), 56.0);
}

#[test]
fn cluster_meat_with_one_observation_per_cluster_equals_the_hc0_outer_product() {
    let (x, residuals, _) = single_regressor_case();
    let groups = codes(&["g0", "g1", "g2"]);

    let (meat, n_groups) = cluster_meat(&groups, 1, |i, a| (*residuals.get(i, 0)) * (*x.get(i, a)));

    let outer: f64 = (0..3)
        .map(|i| ((*residuals.get(i, 0)) * (*x.get(i, 0))).powi(2))
        .sum();
    assert_eq!(n_groups, 3);
    assert!((*meat.get(0, 0) - outer).abs() < 1e-12);
}

#[test]
fn cluster_correction_is_the_stata_small_sample_factor() {
    // G/(G-1) * (n-1)/(n-k) = (4/3) * (9/7)
    let expected = (4.0 / 3.0) * (9.0 / 7.0);
    assert!((cluster_correction(4, 10, 3) - expected).abs() < 1e-15);
}

#[test]
fn cluster_cov_params_applies_the_correction_to_the_sandwich() {
    let (x, residuals, xtx_inv) = single_regressor_case();
    let groups = codes(&["a", "b", "a"]);

    let cov = cluster_cov_params(&x, &residuals, &xtx_inv, &groups);

    // S_a = e₀x₀ + e₂x₂ = 1 + 6 = 7、S_b = e₁x₁ = -2 → Ŝ = 49 + 4 = 53。
    let inv = *xtx_inv.get(0, 0);
    let expected = cluster_correction(2, 3, 1) * inv * 53.0 * inv;
    assert!((*cov.get(0, 0) - expected).abs() < 1e-12 * expected);
}

/// 旧実装（`String`ラベルの`BTreeMap`で集計）をそのまま残した独立なoracle。
/// `GroupCodes`のコード順（辞書順）・グループ内の観測順が、旧実装とビット単位で同じ
/// 加算順になることを固定する。
fn btree_cluster_meat(
    labels: &[String],
    k: usize,
    score: impl Fn(usize, usize) -> f64,
) -> (Mat<f64>, usize) {
    let mut indices: std::collections::BTreeMap<&str, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, label) in labels.iter().enumerate() {
        indices.entry(label.as_str()).or_default().push(i);
    }
    let mut s_hat = Mat::<f64>::zeros(k, k);
    for rows in indices.values() {
        let mut s_g = vec![0.0_f64; k];
        for &i in rows {
            for (a, s_g_a) in s_g.iter_mut().enumerate() {
                *s_g_a += score(i, a);
            }
        }
        for a in 0..k {
            for b in 0..k {
                *s_hat.get_mut(a, b) += s_g[a] * s_g[b];
            }
        }
    }
    (s_hat, indices.len())
}

#[test]
fn cluster_meat_is_bit_identical_to_the_string_keyed_btreemap_implementation() {
    // 数値文字列のラベル（"10" < "9" の辞書順）で、加算順の違いがあれば丸め誤差として表れる
    // ようにする。クラスター数（1、少数、多数、全行が別クラスター）・列数・行の並び
    // （ランダム／クラスターごとに整列）を変えて確かめる。
    let n = 400;
    // (ラベルの種類数, 列数, ラベルを整列するか)。種類数 n は全行が別クラスター（G = n）。
    for (n_labels, k, sorted) in [
        (37, 3, false),
        (1, 3, false),
        (5, 1, false),
        (150, 8, false),
        (n, 3, false),
        (37, 3, true),
        (n, 2, true),
    ] {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut ids: Vec<usize> = (0..n).map(|_| next() as usize % n_labels).collect();
        if sorted {
            ids.sort_unstable();
        }
        let labels: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        let scores: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                (0..k)
                    .map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 * 1e3 - 5e2)
                    .collect()
            })
            .collect();
        let score = |i: usize, a: usize| scores[i][a];

        let (expected, expected_groups) = btree_cluster_meat(&labels, k, score);
        let (actual, actual_groups) = cluster_meat(&GroupCodes::from_labels(&labels), k, score);
        let (actual_keyless, _) =
            cluster_meat(&GroupCodes::from_labels_without_keys(&labels), k, score);

        let case = format!("labels={n_labels} k={k} sorted={sorted}");
        assert_eq!(actual_groups, expected_groups, "{case}");
        for a in 0..k {
            for b in 0..k {
                assert_eq!(
                    actual.get(a, b).to_bits(),
                    expected.get(a, b).to_bits(),
                    "{case}"
                );
                assert_eq!(
                    actual_keyless.get(a, b).to_bits(),
                    expected.get(a, b).to_bits(),
                    "{case}"
                );
            }
        }
    }
}
