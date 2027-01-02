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

/// fuzzyの、実際の処置の列（0/1）。
#[derive(Debug, Clone, Copy)]
pub struct RddTreatment<'a> {
    /// 利用者の列名。
    pub column: &'a str,
    pub values: &'a [f64],
}

/// 閾値の片側の観測。`running`の昇順（同じ値は入力の順）。
#[derive(Debug)]
pub(super) struct SideData {
    pub(super) running: Vec<f64>,
    pub(super) y: Vec<f64>,
    /// fuzzyの実際の処置（0/1）。sharpは`None`。
    pub(super) treated: Option<Vec<f64>>,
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
    /// fuzzyの処置の列名。sharpは`None`。
    pub(super) treatment_column: Option<String>,
}

impl RddInput {
    /// `y`と`running`は有限の値であること（呼び出し側が保証する）。`treatment`を渡すとfuzzyになる。
    ///
    /// # Errors
    /// `treatment`に0と1以外の値がある、`cutoff`が有限でない、閾値の片側に観測がない、または列の
    /// 長さが違う（呼び出し側の誤り）。
    pub fn new(
        y: &[f64],
        running: &[f64],
        treatment: Option<RddTreatment<'_>>,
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
        if let Some(RddTreatment { column, values }) = treatment {
            if values.len() != y.len() {
                return Err(CommonError::internal(format!(
                    "the treatment indicator has {} rows but y has {}",
                    values.len(),
                    y.len()
                ))
                .into());
            }
            if let Some(row) = values.iter().position(|&v| v != 0.0 && v != 1.0) {
                return Err(CausalError::TreatmentIndicatorNotBinary {
                    column: column.to_string(),
                    row,
                    value: values[row],
                });
            }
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
                treated: treatment.map(|t| rows.iter().map(|&i| t.values[i]).collect()),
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
            treatment_column: treatment.map(|t| t.column.to_string()),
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
        RddInput::new(&y, running, None, 0.0, treated_side, names)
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
    fn the_treatment_indicator_is_split_with_the_other_columns() {
        let names = RddColumnNames {
            y: "y".to_string(),
            running: "score".to_string(),
        };
        let treatment = RddTreatment {
            column: "enrolled",
            values: &[1.0, 0.0, 0.0, 1.0],
        };
        let input = RddInput::new(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, -1.0, 2.0, -2.0],
            Some(treatment),
            0.0,
            TreatedSide::Above,
            names,
        )
        .unwrap();
        assert_eq!(input.sides.left.treated, Some(vec![1.0, 0.0]));
        assert_eq!(input.sides.right.treated, Some(vec![1.0, 0.0]));
        assert_eq!(input.treatment_column.as_deref(), Some("enrolled"));
    }

    #[test]
    fn a_treatment_indicator_that_is_not_binary_is_rejected() {
        let names = RddColumnNames {
            y: "y".to_string(),
            running: "score".to_string(),
        };
        let treatment = RddTreatment {
            column: "enrolled",
            values: &[1.0, 0.0, 0.5, 2.0],
        };
        let result = RddInput::new(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, -1.0, 2.0, -2.0],
            Some(treatment),
            0.0,
            TreatedSide::Above,
            names,
        );
        assert!(matches!(
            result,
            Err(CausalError::TreatmentIndicatorNotBinary { row: 2, value, .. }) if value == 0.5
        ));
    }

    #[test]
    fn a_treatment_indicator_of_the_wrong_length_or_not_a_number_is_rejected() {
        let short: &[f64] = &[1.0];
        for values in [short, &[1.0, f64::NAN]] {
            let names = RddColumnNames {
                y: "y".to_string(),
                running: "score".to_string(),
            };
            let treatment = RddTreatment {
                column: "enrolled",
                values,
            };
            let result = RddInput::new(
                &[1.0, 2.0],
                &[-1.0, 1.0],
                Some(treatment),
                0.0,
                TreatedSide::Above,
                names,
            );
            match result {
                Err(CausalError::Common(CommonError::Internal { .. })) => {
                    assert_eq!(values.len(), 1);
                }
                Err(CausalError::TreatmentIndicatorNotBinary { column, row: 1, .. }) => {
                    assert_eq!(column, "enrolled");
                }
                other => panic!("{other:?}"),
            }
        }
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
            None,
            f64::NAN,
            TreatedSide::Above,
            names,
        );
        assert!(matches!(result, Err(CausalError::CutoffNotFinite { .. })));
    }
}
