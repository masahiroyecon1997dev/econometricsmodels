//! DIDの入力の検査と、個体×時点の形への組み替え。

use crate::causal::common::CausalError;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

/// エラーに載せる利用者の列名。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DidColumnNames {
    pub y: String,
    pub treated: String,
    pub treatment_time: String,
    pub entity: String,
    pub time: String,
}

/// 検査済みのDIDの入力（バランスパネル）。
#[derive(Debug, Clone)]
pub struct DidInput {
    /// 個体×時点の被説明変数（`outcomes[unit * T + t]`）。
    pub(super) outcomes: Vec<f64>,
    /// データに現れる時点（昇順）。長さ`T`。
    pub(super) periods: Vec<i64>,
    /// 個体ごとの、処置が始まる時点の添字。処置されない個体は`None`。
    pub(super) cohorts: Vec<Option<usize>>,
    /// 行ごとの個体のコード。
    pub(super) entity: GroupCodes,
    /// 個体ごとの、入力で最初に現れる行。
    pub(super) first_rows: Vec<usize>,
    pub(super) names: DidColumnNames,
}

impl DidInput {
    /// 列ごとの値から作る。`time`と`treatment_time`は、大小が時間順になる同じ尺度の整数
    /// （整数の時点ならその値、日付なら日数、順序のない型なら順位）。`treatment_time`は
    /// 処置が始まる時点の値で、処置群の行は`Some`、対照群の行は`None`。観測された時点の間に
    /// ある値は、それ以降の最初の時点から処置とする。
    ///
    /// # Errors
    /// - `treated`が0と1以外、処置群が無い、`treated`・`treatment_time`が個体内で変わる
    /// - `treatment_time`の欠損が`treated`と合わない、最終期より後の値がある
    /// - 同じ個体の同じ時点の行が2つ以上ある
    /// - 長さの食い違い・不均衡パネル（`INTERNAL_ERROR`。不均衡パネルは未対応）
    pub fn new(
        y: &[f64],
        treated: &[f64],
        treatment_time: &[Option<i64>],
        entity: GroupCodes,
        time: &[i64],
        names: DidColumnNames,
    ) -> Result<Self, CausalError> {
        let n = y.len();
        if [
            treated.len(),
            treatment_time.len(),
            entity.nobs(),
            time.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err(CommonError::internal(
                "the columns of a difference-in-differences model differ in length",
            )
            .into());
        }
        let codes = entity.codes();
        let n_units = entity.n_groups();
        let mut first_rows = vec![usize::MAX; n_units];
        for (row, &unit) in codes.iter().enumerate() {
            first_rows[unit] = first_rows[unit].min(row);
        }

        check_treatment(treated, treatment_time, codes, &first_rows, &names)?;

        let mut periods = time.to_vec();
        periods.sort_unstable();
        periods.dedup();
        let n_periods = periods.len();
        // 密な配列を確保する前に調べる（行ごとに違う値の列を`time`に渡すと、個体数×時点の数が
        // 行数の2乗の規模になる）。
        let unbalanced = || CommonError::internal("unbalanced panels are not supported yet");
        if n_units.checked_mul(n_periods).is_none_or(|cells| cells > n) {
            return Err(unbalanced().into());
        }

        let mut outcomes = vec![0.0; n_units * n_periods];
        let mut seen = vec![false; n_units * n_periods];
        for row in 0..n {
            // `periods`は`time`の値から作ったので、下限の位置がその値の添字になる。
            let t = periods.partition_point(|&p| p < time[row]);
            let cell = codes[row] * n_periods + t;
            if seen[cell] {
                return Err(CausalError::TimeDuplicatedWithinEntity {
                    column: names.time,
                    row,
                });
            }
            seen[cell] = true;
            outcomes[cell] = y[row];
        }
        let cohorts = cohorts(treatment_time, &first_rows, &periods, &names)?;

        Ok(Self {
            outcomes,
            periods,
            cohorts,
            entity,
            first_rows,
            names,
        })
    }

    /// 個体数。
    pub(super) fn n_units(&self) -> usize {
        self.cohorts.len()
    }

    /// 時点の数。
    pub(super) fn n_periods(&self) -> usize {
        self.periods.len()
    }
}

/// `treated`と`treatment_time`の値の組み合わせを検査する。
fn check_treatment(
    treated: &[f64],
    treatment_time: &[Option<i64>],
    codes: &[usize],
    first_rows: &[usize],
    names: &DidColumnNames,
) -> Result<(), CausalError> {
    if let Some(row) = treated.iter().position(|&v| v != 0.0 && v != 1.0) {
        return Err(CausalError::TreatmentIndicatorNotBinary {
            column: names.treated.clone(),
            row,
            value: treated[row],
        });
    }
    // `treated`を処置後の指標として渡す誤りは、欠損の食い違いより先にここで報告する。
    if let Some(row) =
        (0..treated.len()).find(|&row| treated[row] != treated[first_rows[codes[row]]])
    {
        return Err(CausalError::ColumnVariesWithinEntity {
            column: names.treated.clone(),
            argument: "treated",
            row,
        });
    }
    if !treated.contains(&1.0) {
        return Err(CausalError::TreatedGroupEmpty {
            column: names.treated.clone(),
        });
    }

    let missing = treated
        .iter()
        .zip(treatment_time)
        .filter(|(d, g)| **d == 1.0 && g.is_none())
        .count();
    if missing > 0 {
        return Err(CausalError::TreatmentTimeMissing {
            column: names.treatment_time.clone(),
            treated: names.treated.clone(),
            count: missing,
        });
    }
    let mut on_control =
        (0..treated.len()).filter(|&row| treated[row] == 0.0 && treatment_time[row].is_some());
    if let Some(row) = on_control.next() {
        return Err(CausalError::TreatmentTimeOnControlRows {
            column: names.treatment_time.clone(),
            treated: names.treated.clone(),
            count: 1 + on_control.count(),
            row,
        });
    }
    if let Some(row) = (0..treated.len())
        .find(|&row| treatment_time[row] != treatment_time[first_rows[codes[row]]])
    {
        return Err(CausalError::ColumnVariesWithinEntity {
            column: names.treatment_time.clone(),
            argument: "treatment_time",
            row,
        });
    }
    Ok(())
}

/// 個体ごとの`treatment_time`を、処置が始まる時点の添字にする。
fn cohorts(
    treatment_time: &[Option<i64>],
    first_rows: &[usize],
    periods: &[i64],
    names: &DidColumnNames,
) -> Result<Vec<Option<usize>>, CausalError> {
    if let Some(&last) = periods.last() {
        let mut after =
            (0..treatment_time.len()).filter(|&row| treatment_time[row].is_some_and(|g| g > last));
        if let Some(row) = after.next() {
            return Err(CausalError::TreatmentTimeAfterLastPeriod {
                column: names.treatment_time.clone(),
                treated: names.treated.clone(),
                count: 1 + after.count(),
                row,
            });
        }
    }
    Ok(first_rows
        .iter()
        .map(|&row| treatment_time[row].map(|g| periods.partition_point(|&p| p < g)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::did::test_support::Columns;

    /// 3個体×3期。個体2だけが時点2012から処置。
    fn columns() -> Columns {
        Columns::balanced(
            &[2010, 2012, 2014],
            &[None, None, Some(2012)],
            &[
                vec![1.0, 2.0, 3.0],
                vec![4.0, 5.0, 6.0],
                vec![7.0, 8.0, 9.0],
            ],
        )
    }

    #[test]
    fn new_reshapes_rows_in_any_order_into_entity_by_period() {
        let sorted = columns();
        let mut reversed = sorted.clone();
        reversed.y.reverse();
        reversed.treated.reverse();
        reversed.treatment_time.reverse();
        reversed.entity.reverse();
        reversed.time.reverse();

        let a = sorted.input().unwrap();
        let b = reversed.input().unwrap();

        assert_eq!(a.periods, vec![2010, 2012, 2014]);
        assert_eq!(a.cohorts, vec![None, None, Some(1)]);
        assert_eq!(a.outcomes, b.outcomes);
        assert_eq!(a.cohorts, b.cohorts);
        assert_eq!(a.first_rows, vec![0, 3, 6]);
        assert_eq!(b.first_rows, vec![6, 3, 0]);
    }

    #[test]
    fn treatment_time_between_periods_starts_at_the_next_period() {
        let mut data = columns();
        data.treatment_time[6..].fill(Some(2011));

        assert_eq!(data.input().unwrap().cohorts, vec![None, None, Some(1)]);
    }

    #[test]
    fn treated_must_be_zero_or_one() {
        let mut data = columns();
        data.treated[4] = 2.0;

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TreatmentIndicatorNotBinary {
                column: "treated".to_string(),
                row: 4,
                value: 2.0,
            }
        );
    }

    #[test]
    fn a_post_treatment_indicator_is_reported_as_varying_within_entity() {
        let mut data = columns();
        data.treated[6] = 0.0;
        data.treatment_time[6] = None;

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::ColumnVariesWithinEntity {
                column: "treated".to_string(),
                argument: "treated",
                row: 7,
            }
        );
    }

    #[test]
    fn at_least_one_entity_must_be_treated() {
        let mut data = columns();
        data.treated.fill(0.0);
        data.treatment_time.fill(None);

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TreatedGroupEmpty {
                column: "treated".to_string()
            }
        );
    }

    #[test]
    fn treated_rows_need_a_treatment_time() {
        let mut data = columns();
        data.treatment_time[6..8].fill(None);

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TreatmentTimeMissing {
                column: "adopt".to_string(),
                treated: "treated".to_string(),
                count: 2,
            }
        );
    }

    #[test]
    fn control_rows_must_not_have_a_treatment_time() {
        let mut data = columns();
        data.treatment_time[1] = Some(2012);
        data.treatment_time[2] = Some(2012);

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TreatmentTimeOnControlRows {
                column: "adopt".to_string(),
                treated: "treated".to_string(),
                count: 2,
                row: 1,
            }
        );
    }

    #[test]
    fn treatment_time_must_be_constant_within_entity() {
        let mut data = columns();
        data.treatment_time[8] = Some(2014);

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::ColumnVariesWithinEntity {
                column: "adopt".to_string(),
                argument: "treatment_time",
                row: 8,
            }
        );
    }

    #[test]
    fn treatment_time_after_the_last_period_is_rejected() {
        let mut data = columns();
        data.treatment_time[6..].fill(Some(2015));

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TreatmentTimeAfterLastPeriod {
                column: "adopt".to_string(),
                treated: "treated".to_string(),
                count: 3,
                row: 6,
            }
        );
    }

    #[test]
    fn a_repeated_time_period_within_an_entity_is_rejected() {
        let mut data = columns();
        data.time[2] = 2012;

        assert_eq!(
            data.input().unwrap_err(),
            CausalError::TimeDuplicatedWithinEntity {
                column: "year".to_string(),
                row: 2,
            }
        );
    }

    #[test]
    fn an_unbalanced_panel_is_not_supported() {
        let mut data = columns();
        data.y.pop();
        data.treated.pop();
        data.treatment_time.pop();
        data.entity.pop();
        data.time.pop();

        assert!(matches!(
            data.input().unwrap_err(),
            CausalError::Common(CommonError::Internal { .. })
        ));
    }

    #[test]
    fn a_time_column_with_a_value_per_row_is_rejected_before_reshaping() {
        let mut data = columns();
        data.time = (0..9).collect();
        data.treatment_time[6..].fill(Some(7));

        assert!(matches!(
            data.input().unwrap_err(),
            CausalError::Common(CommonError::Internal { .. })
        ));
    }

    #[test]
    fn columns_of_different_lengths_are_an_internal_error() {
        let mut data = columns();
        data.time.pop();

        assert!(matches!(
            data.input().unwrap_err(),
            CausalError::Common(CommonError::Internal { .. })
        ));
    }
}
