//! RDDの入力。閾値の左右に分け、`running`の昇順に並べて持つ。

use crate::causal::common::CausalError;
use crate::shared::error::CommonError;

use super::options::{BySide, Side, TreatedSide};

/// エラーの文面に使う利用者の列名。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RddColumnNames {
    pub y: String,
    pub running: String,
}

/// 閾値の片側の観測。`running`の昇順（同じ値は入力の順）。
#[derive(Debug)]
pub(super) struct SideData {
    pub(super) running: Vec<f64>,
    pub(super) y: Vec<f64>,
    /// 各観測の入力の行番号（0始まり）。
    pub(super) rows: Vec<usize>,
}

impl SideData {
    /// `running`の異なる値の数。
    pub(super) fn n_unique(&self) -> usize {
        count_distinct(&self.running)
    }
}

/// 昇順の列の、異なる値の数。
pub(super) fn count_distinct(sorted: &[f64]) -> usize {
    sorted.len() - sorted.windows(2).filter(|w| w[0] == w[1]).count()
}

/// RDDの入力。
#[derive(Debug)]
pub struct RddInput {
    pub(super) sides: BySide<SideData>,
    pub(super) cutoff: f64,
    pub(super) treated_side: TreatedSide,
    pub(super) names: RddColumnNames,
}

impl RddInput {
    /// `y`と`running`は有限の値であること（呼び出し側が保証する）。
    ///
    /// # Errors
    /// `cutoff`が有限でない、閾値の片側に観測がない、または2列の長さが違う（呼び出し側の誤り）。
    pub fn new(
        y: &[f64],
        running: &[f64],
        cutoff: f64,
        treated_side: TreatedSide,
        names: RddColumnNames,
    ) -> Result<Self, CausalError> {
        if y.len() != running.len() {
            return Err(CommonError::internal(format!(
                "running has {} rows but y has {}",
                running.len(),
                y.len()
            ))
            .into());
        }
        if !cutoff.is_finite() {
            return Err(CausalError::CutoffNotFinite { value: cutoff });
        }

        let mut order: Vec<usize> = (0..running.len()).collect();
        order.sort_by(|&a, &b| running[a].total_cmp(&running[b]));
        // 閾値ちょうどの値は、処置される側に入る。
        let n_left = order.partition_point(|&i| match treated_side {
            TreatedSide::Above => running[i] < cutoff,
            TreatedSide::Below => running[i] <= cutoff,
        });

        let take = |rows: &[usize], side: Side| {
            if rows.is_empty() {
                return Err(CausalError::CutoffSideEmpty {
                    column: names.running.clone(),
                    side: side.as_str(),
                    cutoff,
                });
            }
            Ok(SideData {
                running: rows.iter().map(|&i| running[i]).collect(),
                y: rows.iter().map(|&i| y[i]).collect(),
                rows: rows.to_vec(),
            })
        };
        let sides = BySide {
            left: take(&order[..n_left], Side::Left)?,
            right: take(&order[n_left..], Side::Right)?,
        };
        Ok(Self {
            sides,
            cutoff,
            treated_side,
            names,
        })
    }

    /// 観測数。
    pub(super) fn n_obs(&self) -> usize {
        self.sides.left.rows.len() + self.sides.right.rows.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(running: &[f64], treated_side: TreatedSide) -> Result<RddInput, CausalError> {
        let y: Vec<f64> = (0..running.len()).map(|i| i as f64).collect();
        let names = RddColumnNames {
            y: "y".to_string(),
            running: "score".to_string(),
        };
        RddInput::new(&y, running, 0.0, treated_side, names)
    }

    #[test]
    fn a_value_at_the_cutoff_belongs_to_the_treated_side() {
        let running = [1.0, -1.0, 0.0, 2.0, -2.0, 0.0];
        let above = input(&running, TreatedSide::Above).unwrap();
        assert_eq!(above.sides.left.running, [-2.0, -1.0]);
        assert_eq!(above.sides.right.rows, [2, 5, 0, 3]);
        assert_eq!(above.sides.right.y, [2.0, 5.0, 0.0, 3.0]);
        assert_eq!(above.sides.right.n_unique(), 3);

        let below = input(&running, TreatedSide::Below).unwrap();
        assert_eq!(below.sides.left.rows, [4, 1, 2, 5]);
        assert_eq!(below.sides.right.running, [1.0, 2.0]);
    }

    #[test]
    fn a_side_without_observations_is_rejected() {
        for (running, side) in [([1.0, 2.0], Side::Left), ([-2.0, -1.0], Side::Right)] {
            assert!(matches!(
                input(&running, TreatedSide::Above),
                Err(CausalError::CutoffSideEmpty { side: s, .. }) if s == side.as_str()
            ));
        }
        // 全部が閾値ちょうどのときは、処置される側でないほうが空。
        assert!(matches!(
            input(&[0.0, 0.0], TreatedSide::Below),
            Err(CausalError::CutoffSideEmpty { side: "right", .. })
        ));
    }

    #[test]
    fn a_cutoff_that_is_not_finite_is_rejected() {
        let names = RddColumnNames {
            y: "y".to_string(),
            running: "score".to_string(),
        };
        let result = RddInput::new(
            &[1.0, 2.0],
            &[-1.0, 1.0],
            f64::NAN,
            TreatedSide::Above,
            names,
        );
        assert!(matches!(result, Err(CausalError::CutoffNotFinite { .. })));
    }
}
