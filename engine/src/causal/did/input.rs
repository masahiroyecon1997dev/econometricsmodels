//! DIDの入力の検査と、推定で使う形への組み替え。パネルと反復クロスセクションの2つの形がある。

use crate::causal::common::CausalError;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

/// エラーに載せる利用者の列名。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DidColumnNames {
    pub y: String,
    pub treated: String,
    pub treatment_time: String,
    pub time: String,
}

/// 検査済みのDIDの入力。
///
/// 抽出の単位（独立とみなす単位）は、パネルでは個体、反復クロスセクションでは行。
#[derive(Debug, Clone)]
pub struct DidInput {
    /// データに現れる時点（昇順）。
    pub(super) periods: Vec<i64>,
    /// 単位ごとの、処置が始まる時点の添字。処置されない単位は`None`。
    pub(super) cohorts: Vec<Option<usize>>,
    /// 単位ごとの、入力で最初に現れる行。
    pub(super) first_rows: Vec<usize>,
    pub(super) sample: Sample,
    pub(super) names: DidColumnNames,
    /// 共変量。無ければ`None`。
    pub(super) covariates: Option<Covariates>,
}

/// 共変量の値。
#[derive(Debug, Clone)]
pub(super) struct Covariates {
    /// 列名。
    pub(super) names: Vec<String>,
    /// 行ごとに列の数だけ並べた値（入力の行の順）。
    values: Vec<f64>,
}

impl Covariates {
    /// 列が無い（切片だけの）共変量。共変量を使わない推定との一致の確認に使う。
    #[cfg(test)]
    pub(super) fn intercept_only() -> Self {
        Self {
            names: Vec::new(),
            values: Vec::new(),
        }
    }

    /// `row`行目の値（`names`の順）。
    pub(super) fn row(&self, row: usize) -> &[f64] {
        let k = self.names.len();
        &self.values[row * k..(row + 1) * k]
    }
}

/// データの形ごとの観測。時点は`periods`の添字。
#[derive(Debug, Clone)]
pub(super) enum Sample {
    Panel {
        /// 行ごとの個体のコード。
        row_units: Vec<usize>,
        /// 個体`u`の観測は`times`・`outcomes`の`offsets[u]..offsets[u + 1]`。
        offsets: Vec<usize>,
        /// 個体ごとに昇順。
        times: Vec<usize>,
        outcomes: Vec<f64>,
        /// `times`・`outcomes`の各要素の、入力の行番号。
        rows: Vec<usize>,
    },
    CrossSection {
        /// 行ごと。
        times: Vec<usize>,
        outcomes: Vec<f64>,
        /// 時点`t`の行は`rows[offsets[t]..offsets[t + 1]]`（行の順）。(g,t)ごとの比較が、
        /// 全行ではなく2期の行だけを走査するために持つ。
        rows: Vec<usize>,
        offsets: Vec<usize>,
    },
}

impl DidInput {
    /// パネルを列ごとの値から作る。個体がすべての時点で観測されていなくてよい。
    ///
    /// `time`と`treatment_time`は、大小が時間順になる同じ尺度の整数（整数の時点ならその値、
    /// 日付なら日数、順序のない型なら順位）。`treatment_time`は処置が始まる時点の値で、
    /// 処置群の行は`Some`、対照群の行は`None`。観測された時点の間にある値は、それ以降の
    /// 最初の時点から処置とする。
    ///
    /// # Errors
    /// - `treated`が0と1以外、処置群が無い、`treated`・`treatment_time`が個体内で変わる
    /// - `treatment_time`の欠損が`treated`と合わない、最終期より後の値がある
    /// - 同じ個体の同じ時点の行が2つ以上ある
    /// - 列の長さの食い違い（`INTERNAL_ERROR`）
    pub fn new(
        y: &[f64],
        treated: &[f64],
        treatment_time: &[Option<i64>],
        entity: GroupCodes,
        time: &[i64],
        names: DidColumnNames,
    ) -> Result<Self, CausalError> {
        check_lengths(
            &[
                treated.len(),
                treatment_time.len(),
                entity.nobs(),
                time.len(),
            ],
            y.len(),
        )?;
        let codes = entity.codes();
        let n_units = entity.n_groups();
        let mut first_rows = vec![usize::MAX; n_units];
        for (row, &unit) in codes.iter().enumerate() {
            first_rows[unit] = first_rows[unit].min(row);
        }

        check_treatment(treated, treatment_time, Some((codes, &first_rows)), &names)?;

        let periods = sorted_periods(time);
        // 個体、時点の順に並べた行。
        let mut order: Vec<usize> = (0..y.len()).collect();
        order.sort_unstable_by_key(|&row| (codes[row], time[row], row));
        if let Some(pair) = order
            .windows(2)
            .filter(|pair| codes[pair[0]] == codes[pair[1]] && time[pair[0]] == time[pair[1]])
            .min_by_key(|pair| pair[1])
        {
            return Err(CausalError::TimeDuplicatedWithinEntity {
                column: names.time,
                row: pair[1],
            });
        }
        let mut offsets = vec![0; n_units + 1];
        for (unit, &count) in entity.counts().iter().enumerate() {
            offsets[unit + 1] = offsets[unit] + count;
        }
        let sample = Sample::Panel {
            row_units: codes.to_vec(),
            offsets,
            times: order
                .iter()
                .map(|&row| period_index(&periods, time[row]))
                .collect(),
            outcomes: order.iter().map(|&row| y[row]).collect(),
            rows: order,
        };

        let cohorts = cohorts(treatment_time, &first_rows, &periods, &names)?;

        Ok(Self {
            periods,
            cohorts,
            first_rows,
            sample,
            names,
            covariates: None,
        })
    }

    /// 反復クロスセクションを列ごとの値から作る。行がそのまま抽出の単位になる。
    /// 引数の意味は[`DidInput::new`]と同じ。
    ///
    /// # Errors
    /// - `treated`が0と1以外、処置群が無い
    /// - `treatment_time`の欠損が`treated`と合わない、最終期より後の値がある
    /// - 列の長さの食い違い（`INTERNAL_ERROR`）
    pub fn repeated_cross_section(
        y: &[f64],
        treated: &[f64],
        treatment_time: &[Option<i64>],
        time: &[i64],
        names: DidColumnNames,
    ) -> Result<Self, CausalError> {
        check_lengths(&[treated.len(), treatment_time.len(), time.len()], y.len())?;
        check_treatment(treated, treatment_time, None, &names)?;

        let periods = sorted_periods(time);
        let first_rows: Vec<usize> = (0..y.len()).collect();
        let cohorts = cohorts(treatment_time, &first_rows, &periods, &names)?;
        let times: Vec<usize> = time.iter().map(|&t| period_index(&periods, t)).collect();
        let mut rows: Vec<usize> = (0..times.len()).collect();
        rows.sort_by_key(|&row| times[row]);
        let mut offsets = vec![0; periods.len() + 1];
        for &t in &times {
            offsets[t + 1] += 1;
        }
        for t in 0..periods.len() {
            offsets[t + 1] += offsets[t];
        }
        let sample = Sample::CrossSection {
            times,
            outcomes: y.to_vec(),
            rows,
            offsets,
        };

        Ok(Self {
            periods,
            cohorts,
            first_rows,
            sample,
            names,
            covariates: None,
        })
    }

    /// 共変量を加える。`columns`は共変量ごとの行の値で、行の順は[`DidInput::new`]に渡した
    /// 列と同じ。値は有限であること（呼び出し側が保証する）。空なら共変量なしと同じ。
    ///
    /// 推定は、(g,t)ごとの二重頑健推定（Sant'Anna–Zhao 2020）になる。パネルは比較する2期の
    /// うち早い方の値を使い、反復クロスセクションは各行の値を使う。切片は推定の側で加える。
    ///
    /// # Errors
    /// 列の数が`names`と違うか、長さが行数と違う（`INTERNAL_ERROR`）。
    pub fn with_covariates(
        mut self,
        columns: &[Vec<f64>],
        names: Vec<String>,
    ) -> Result<Self, CausalError> {
        if columns.len() != names.len() {
            return Err(CommonError::internal(
                "the covariate columns and names of a difference-in-differences model differ in number",
            )
            .into());
        }
        let n_obs = self.n_obs();
        check_lengths(&columns.iter().map(Vec::len).collect::<Vec<_>>(), n_obs)?;
        self.covariates = (!names.is_empty()).then(|| Covariates {
            values: (0..n_obs)
                .flat_map(|row| columns.iter().map(move |column| column[row]))
                .collect(),
            names,
        });
        Ok(self)
    }

    /// 抽出の単位の数（パネルは個体数、反復クロスセクションは行数）。
    pub(super) fn n_units(&self) -> usize {
        self.cohorts.len()
    }

    /// 行数。
    pub(super) fn n_obs(&self) -> usize {
        match &self.sample {
            Sample::Panel { row_units, .. } => row_units.len(),
            Sample::CrossSection { outcomes, .. } => outcomes.len(),
        }
    }

    /// `row`行目が属する抽出の単位。
    pub(super) fn unit_of(&self, row: usize) -> usize {
        match &self.sample {
            Sample::Panel { row_units, .. } => row_units[row],
            Sample::CrossSection { .. } => row,
        }
    }

    /// 時点の数。
    pub(super) fn n_periods(&self) -> usize {
        self.periods.len()
    }
}

/// すべての列の長さが`n`かを調べる。
fn check_lengths(lengths: &[usize], n: usize) -> Result<(), CausalError> {
    if lengths.iter().any(|&len| len != n) {
        return Err(CommonError::internal(
            "the columns of a difference-in-differences model differ in length",
        )
        .into());
    }
    Ok(())
}

fn sorted_periods(time: &[i64]) -> Vec<i64> {
    let mut periods = time.to_vec();
    periods.sort_unstable();
    periods.dedup();
    periods
}

/// `value`以降の最初の時点の添字。`value`が時点の値なら、その添字。
fn period_index(periods: &[i64], value: i64) -> usize {
    periods.partition_point(|&p| p < value)
}

/// `treated`と`treatment_time`の値の組み合わせを検査する。`within`は、パネルの行ごとの
/// 個体のコードと、個体ごとの最初の行（反復クロスセクションは`None`）。
fn check_treatment(
    treated: &[f64],
    treatment_time: &[Option<i64>],
    within: Option<(&[usize], &[usize])>,
    names: &DidColumnNames,
) -> Result<(), CausalError> {
    if let Some(row) = treated.iter().position(|&v| v != 0.0 && v != 1.0) {
        return Err(CausalError::TreatmentIndicatorNotBinary {
            column: names.treated.clone(),
            row,
            value: treated[row],
        });
    }
    // 個体内で値が変わる最初の行。
    let varies = |differs: &dyn Fn(usize, usize) -> bool| {
        within.and_then(|(codes, first_rows)| {
            (0..codes.len()).find(|&row| differs(row, first_rows[codes[row]]))
        })
    };
    // `treated`を処置後の指標として渡す誤りは、欠損の食い違いより先にここで報告する。
    if let Some(row) = varies(&|row, first| treated[row] != treated[first]) {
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
    if let Some(row) = varies(&|row, first| treatment_time[row] != treatment_time[first]) {
        return Err(CausalError::ColumnVariesWithinEntity {
            column: names.treatment_time.clone(),
            argument: "treatment_time",
            row,
        });
    }
    Ok(())
}

/// 単位ごとの`treatment_time`を、処置が始まる時点の添字にする。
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
        .map(|&row| treatment_time[row].map(|g| period_index(periods, g)))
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

    /// パネルの個体ごとの`(時点の添字, 値)`。
    fn observations(input: &DidInput) -> Vec<Vec<(usize, f64)>> {
        let Sample::Panel {
            offsets,
            times,
            outcomes,
            ..
        } = &input.sample
        else {
            panic!("a panel");
        };
        offsets
            .windows(2)
            .map(|w| (w[0]..w[1]).map(|i| (times[i], outcomes[i])).collect())
            .collect()
    }

    #[test]
    fn new_orders_the_observations_of_each_entity_by_period() {
        let sorted = columns();
        let mut reversed = sorted.clone();
        reversed.reverse();

        let a = sorted.input().unwrap();
        let b = reversed.input().unwrap();

        assert_eq!(a.periods, vec![2010, 2012, 2014]);
        assert_eq!(a.cohorts, vec![None, None, Some(1)]);
        assert_eq!(observations(&a)[1], vec![(0, 4.0), (1, 5.0), (2, 6.0)]);
        assert_eq!(observations(&a), observations(&b));
        assert_eq!(a.cohorts, b.cohorts);
        assert_eq!(a.first_rows, vec![0, 3, 6]);
        assert_eq!(b.first_rows, vec![6, 3, 0]);
        assert_eq!((a.n_units(), a.n_obs()), (3, 9));
    }

    #[test]
    fn an_unbalanced_panel_keeps_only_the_observed_periods() {
        let mut data = columns();
        data.remove(4);

        let input = data.input().unwrap();

        assert_eq!(observations(&input)[1], vec![(0, 4.0), (2, 6.0)]);
        assert_eq!((input.n_units(), input.n_obs()), (3, 8));
        assert_eq!(input.n_periods(), 3);
    }

    #[test]
    fn a_repeated_cross_section_samples_rows() {
        let mut data = columns();
        // 行ごとに抽出するので、同じ名前の行の間で値が違ってもよい。
        data.treated[6] = 0.0;
        data.treatment_time[6] = None;

        let input = data.cross_section().unwrap();

        assert_eq!((input.n_units(), input.n_obs()), (9, 9));
        assert_eq!(input.cohorts[6..], [None, Some(1), Some(1)]);
        let Sample::CrossSection { times, .. } = &input.sample else {
            panic!("a cross section");
        };
        assert_eq!(times[..3], [0, 1, 2]);
    }

    #[test]
    fn a_repeated_cross_section_checks_the_treatment_columns() {
        let mut data = columns();
        data.treatment_time[6] = None;

        assert_eq!(
            data.cross_section().unwrap_err(),
            CausalError::TreatmentTimeMissing {
                column: "adopt".to_string(),
                treated: "treated".to_string(),
                count: 1,
            }
        );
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
    fn a_repeated_cross_section_rejects_the_same_values_as_a_panel() {
        let with = |change: fn(&mut Columns)| {
            let mut data = columns();
            change(&mut data);
            data.cross_section().unwrap_err()
        };

        assert!(matches!(
            with(|d| d.treated[4] = 2.0),
            CausalError::TreatmentIndicatorNotBinary { row: 4, .. }
        ));
        assert!(matches!(
            with(|d| {
                d.treated.fill(0.0);
                d.treatment_time.fill(None);
            }),
            CausalError::TreatedGroupEmpty { .. }
        ));
        assert!(matches!(
            with(|d| d.treatment_time[0] = Some(2012)),
            CausalError::TreatmentTimeOnControlRows { row: 0, .. }
        ));
        assert!(matches!(
            with(|d| d.treatment_time[8] = Some(2015)),
            CausalError::TreatmentTimeAfterLastPeriod { row: 8, .. }
        ));
        assert!(matches!(
            with(|d| {
                d.time.pop();
            }),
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
