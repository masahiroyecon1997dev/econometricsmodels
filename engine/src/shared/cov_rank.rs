//! クラスターロバスト・Driscoll-Kraayの係数の分散共分散行列の、ランクの上限。
//!
//! ミートは群（クラスター、DKは時点）ごとのスコアの和の外積和なので、ランクは群の数を超えない。
//! スコアの総和が0になる推定量では、群の和が1次従属になるので、上限がさらに1つ下がる。
//! 条件は群の数とパラメータ数だけで決まり、数値的な閾値は使わない。上限がパラメータ数以上でも、
//! フルランクとは限らない（1つのクラスターでだけ非ゼロの列がある場合など）。

/// ランクの上限がパラメータ数を下回るときの、上限と群の数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CovRankBound {
    /// ランクの上限。
    pub bound: usize,
    /// クラスター数`G`（`cov_type`がクラスター）、または時点数`T`（Driscoll-Kraay）。
    pub n_groups: usize,
}

impl CovRankBound {
    /// ランクの上限が`n_params`未満なら`Some`。
    ///
    /// `scores_sum_to_zero`は、ミートに使うスコアの総和が推定値で0になるか。最尤推定が未収束の
    /// とき、`κ ≠ 1`のk-class、過剰識別のCUEでは0にならない。
    pub(crate) fn below_params(
        n_groups: usize,
        n_params: usize,
        scores_sum_to_zero: bool,
    ) -> Option<Self> {
        let bound = if scores_sum_to_zero {
            n_groups.saturating_sub(1)
        } else {
            n_groups
        };
        (bound < n_params).then_some(Self { bound, n_groups })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_is_one_below_the_groups_when_the_scores_sum_to_zero() {
        assert_eq!(
            CovRankBound::below_params(5, 7, true),
            Some(CovRankBound {
                bound: 4,
                n_groups: 5
            })
        );
        // `G = p`は上限が`p - 1`。`G = p + 1`で上限が`p`に届く。
        assert!(CovRankBound::below_params(3, 3, true).is_some());
        assert_eq!(CovRankBound::below_params(4, 3, true), None);
    }

    #[test]
    fn bound_is_the_groups_when_the_scores_do_not_sum_to_zero() {
        assert_eq!(
            CovRankBound::below_params(2, 3, false),
            Some(CovRankBound {
                bound: 2,
                n_groups: 2
            })
        );
        assert_eq!(CovRankBound::below_params(3, 3, false), None);
    }
}
