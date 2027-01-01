//! 時点の列`time`と処置時点の列`treatment_time`を、同じ尺度の整数にする（DID）。
//!
//! 2列の値は大小を比べるので、順位は列ごとではなく2列を合わせた集合で付ける。`treatment_time`の
//! うち比べるのは処置群の行だけで、対照群の行は値の有無だけをエンジンに渡す（値があれば
//! エンジンがエラーにする）。

use polars::prelude::*;
use pyo3::prelude::*;

use super::dtype::{KeyRole, check_key_dtype, dtype_label};
use super::frame::{missing_column_error, present_value};
use super::keys::{checked_key_column, factorize_checked_key};
use super::numeric::{physical_f64, physical_i128, reject_non_finite_values};
use crate::shared::column_error::{ColumnExtractionError, ColumnRole, ColumnSource};
use crate::shared::errors::user_error;
use engine::shared::error_catalog::{ErrorCode, ParamValue};

const TIME: ColumnSource<'static> = ColumnSource::new("time", "data");
const TREATMENT_TIME: ColumnSource<'static> = ColumnSource::new("treatment_time", "data");

/// [`extract_event_times`]の結果。どちらも行ごと。
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EventTimes {
    pub(crate) time: Vec<i64>,
    /// 値の無い行は`None`。対照群の行の値は比べないので、値があれば`Some(0)`。
    pub(crate) treatment_time: Vec<Option<i64>>,
}

/// `df`の`time`列と`treatment_time`列を、大小が時間順になる同じ尺度の整数にする。
///
/// `treated`は行ごとの処置群かどうか（1が処置群）。`as_values`が偽なら、2列の値を合わせた
/// 集合の中の順位（値が同じなら同じ順位）。真なら、時点の値の差をそのまま数えられるように、
/// 整数の値から最小値を引いたもの（整数の列に限る）。
///
/// # Errors（すべて`ValidationError`）
/// - 列が存在しない、時点に使えないdtype
/// - `time`に欠損値・非有限値・空のラベルがある
/// - `treatment_time`のdtypeが`time`と違う（全行がnullの`Null`型は受け付ける）
/// - 処置群の行の`treatment_time`に非有限値・空のラベルがある
/// - `as_values`で`time`が整数でない
pub(crate) fn extract_event_times(
    df: &DataFrame,
    time: &str,
    treatment_time: &str,
    treated: &[f64],
    as_values: bool,
) -> PyResult<EventTimes> {
    let time_column = checked_key_column(df, time, KeyRole::Time, TIME)?;
    let time_dtype = time_column.dtype();
    // 空のラベルは、`time`の列の行番号で報告する。
    if matches!(
        time_dtype,
        DataType::String | DataType::Categorical(..) | DataType::Enum(..)
    ) {
        factorize_checked_key(time, time_column, TIME)?;
    }

    let column = df
        .column(treatment_time)
        .map_err(|_| missing_column_error(df, treatment_time, ColumnRole::Time, TREATMENT_TIME))?;
    let dtype = column.dtype();
    // 全行がnullの列（対照群だけのデータ）は`Null`型になる。処置群の行の欠損はエンジンが報告する。
    let all_null = *dtype == DataType::Null;
    if !all_null {
        check_key_dtype(treatment_time, dtype, KeyRole::Time, TREATMENT_TIME)?;
        if dtype != time_dtype {
            return Err(user_error(
                ErrorCode::TreatmentTimeDtypeMismatch,
                vec![
                    ("column", ParamValue::from(treatment_time)),
                    ("argument", ParamValue::from(TREATMENT_TIME.argument)),
                    (
                        "data_argument",
                        ParamValue::from(TREATMENT_TIME.data_argument),
                    ),
                    ("dtype", ParamValue::from(compared_label(dtype))),
                    ("time_column", ParamValue::from(time)),
                    ("time_dtype", ParamValue::from(compared_label(time_dtype))),
                ],
            ));
        }
    }
    let values_unsupported = || {
        user_error(
            ErrorCode::RelativeTimeValuesUnsupported,
            vec![
                ("column", ParamValue::from(time)),
                ("argument", ParamValue::from(TIME.argument)),
                ("data_argument", ParamValue::from(TIME.data_argument)),
                ("dtype", ParamValue::from(dtype_label(time_dtype))),
            ],
        )
    };
    if as_values && !time_dtype.is_integer() {
        return Err(values_unsupported());
    }

    let series = column.as_materialized_series();
    let present: Vec<bool> = series
        .is_not_null()
        .iter()
        .map(|v| present_value(treatment_time, v))
        .collect::<Result<_, _>>()?;
    // 比べる`treatment_time`の行（処置群で値がある行）。
    let compared: Vec<bool> = present
        .iter()
        .zip(treated)
        .map(|(&present, &treated)| present && treated == 1.0)
        .collect();
    check_compared_values(treatment_time, series, &compared)?;

    let n = df.height();
    let mut combined = time_column.as_materialized_series().clone();
    if !all_null {
        let mask = BooleanChunked::from_slice("compared".into(), &compared);
        let values = series
            .filter(&mask)
            .map_err(|e| ColumnExtractionError::conversion_failed(treatment_time, e))?;
        combined
            .append(&values)
            .map_err(|e| ColumnExtractionError::conversion_failed(treatment_time, e))?;
    }
    let key = factorize_checked_key(time, &combined.into_column(), TIME)?;
    let values =
        ordering_values(time, &key.representatives, as_values)?.ok_or_else(values_unsupported)?;
    let mut codes = key.codes.iter().map(|&code| values[code]);
    let time_values: Vec<i64> = codes.by_ref().take(n).collect();
    // `codes`の残りは、比べる行の`treatment_time`（行の順）。
    let treatment_values = present
        .iter()
        .zip(&compared)
        .map(|(&present, &compared)| {
            if compared {
                codes.next()
            } else {
                present.then_some(0)
            }
        })
        .collect();
    Ok(EventTimes {
        time: time_values,
        treatment_time: treatment_values,
    })
}

/// dtypeの不一致のエラーに出す名前。`Datetime`は、時間単位だけが違うと同じ名前になって
/// 違いが分からないので、単位まで出す。
fn compared_label(dtype: &DataType) -> String {
    match dtype {
        DataType::Datetime(unit, _) => {
            let unit = match unit {
                TimeUnit::Milliseconds => "ms",
                TimeUnit::Microseconds => "us",
                TimeUnit::Nanoseconds => "ns",
            };
            format!("Datetime({unit})")
        }
        other => dtype_label(other),
    }
}

/// 比べる行の`treatment_time`に、非有限値・空のラベルが無いことを確かめる。行番号は`data`の行。
fn check_compared_values(
    name: &str,
    series: &Series,
    compared: &[bool],
) -> Result<(), ColumnExtractionError> {
    let dtype = series.dtype();
    if dtype.is_float() {
        let values = series
            .cast(&DataType::Float64)
            .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
        let values = values
            .f64()
            .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
        let values: Vec<Option<f64>> = values
            .iter()
            .zip(compared)
            .map(|(value, &compared)| value.filter(|_| compared))
            .collect();
        return reject_non_finite_values(name, &values, TREATMENT_TIME);
    }
    if !matches!(
        dtype,
        DataType::String | DataType::Categorical(..) | DataType::Enum(..)
    ) {
        return Ok(());
    }
    let strings = series
        .cast(&DataType::String)
        .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
    let strings = strings
        .str()
        .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
    let mut blank = strings
        .iter()
        .zip(compared)
        .enumerate()
        .filter(|(_, (label, compared))| {
            **compared && label.is_some_and(|label| label.trim().is_empty())
        });
    match blank.next() {
        Some((row, _)) => Err(ColumnExtractionError::blank_label(
            name,
            1 + blank.count(),
            row,
            TREATMENT_TIME,
        )),
        None => Ok(()),
    }
}

/// ユニークな値`representatives`（欠損値なし）を、[`extract_event_times`]の整数にする。
///
/// 順序は、整数・`Date`・`Datetime`・`Enum`は内部表現の整数（`Enum`はカテゴリの定義順）、
/// 浮動小数は数値、文字列・`Categorical`はラベルの辞書順（バイト順）。`as_values`で値の差が
/// `i64`に収まらなければ`None`（丸めると、別の期が同じ期になる）。
fn ordering_values(
    name: &str,
    representatives: &Series,
    as_values: bool,
) -> Result<Option<Vec<i64>>, ColumnExtractionError> {
    let dtype = representatives.dtype();
    if dtype.is_float() {
        return Ok(Some(dense_ranks(&physical_f64(name, representatives)?)));
    }
    if dtype.is_integer()
        || matches!(
            dtype,
            DataType::Date | DataType::Datetime(..) | DataType::Enum(..)
        )
    {
        let values = physical_i128(name, representatives)?;
        if as_values {
            let min = values.iter().copied().min().unwrap_or(0);
            return Ok(values
                .iter()
                .map(|&v| v.checked_sub(min).and_then(|d| i64::try_from(d).ok()))
                .collect());
        }
        return Ok(Some(dense_ranks(&values)));
    }
    let strings = representatives
        .cast(&DataType::String)
        .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
    let strings = strings
        .str()
        .map_err(|e| ColumnExtractionError::conversion_failed(name, e))?;
    let labels: Vec<&str> = strings
        .iter()
        .map(|v| present_value(name, v))
        .collect::<Result<_, _>>()?;
    Ok(Some(dense_ranks(&labels)))
}

/// 昇順の順位（0始まり）。等しい値は同じ順位で、順位に抜けは無い。`values`はNaNを含まないこと。
fn dense_ranks<T: PartialOrd>(values: &[T]) -> Vec<i64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut ranks = vec![0; values.len()];
    let mut rank = 0;
    for pair in order.windows(2) {
        if values[pair[1]] != values[pair[0]] {
            rank += 1;
        }
        ranks[pair[1]] = rank;
    }
    ranks
}

#[cfg(test)]
mod tests {
    use super::*;

    const TREATED: [f64; 6] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];

    fn frame(time: Series, treatment: Series) -> DataFrame {
        DataFrame::new(
            time.len(),
            vec![time.into_column(), treatment.into_column()],
        )
        .unwrap()
    }

    /// `PyErr`の`Debug`はGILを要求するので、`unwrap`を使わない。
    fn event_times(df: &DataFrame, as_values: bool) -> EventTimes {
        let Ok(times) = extract_event_times(df, "t", "g", &TREATED, as_values) else {
            panic!("extract_event_times failed");
        };
        times
    }

    fn years() -> Series {
        Series::new("t".into(), [2000_i64, 2002, 2004, 2000, 2002, 2004])
    }

    #[test]
    fn the_ranks_are_shared_by_both_columns() {
        // 2001はどの行の時点でもないが、2000と2002の間の順位になる。
        let g = [Some(2001_i64), Some(2001), Some(2001), None, None, None];
        let df = frame(years(), Series::new("g".into(), g));

        let times = event_times(&df, false);

        assert_eq!(times.time, vec![0, 2, 3, 0, 2, 3]);
        assert_eq!(
            times.treatment_time,
            vec![Some(1), Some(1), Some(1), None, None, None]
        );
    }

    #[test]
    fn values_are_counted_from_the_smallest_one() {
        let g = [Some(2002_i64), Some(2002), Some(2002), None, None, None];
        let df = frame(years(), Series::new("g".into(), g));

        let times = event_times(&df, true);

        assert_eq!(times.time, vec![0, 2, 4, 0, 2, 4]);
        assert_eq!(times.treatment_time[0], Some(2));
    }

    #[test]
    fn a_value_on_a_control_row_is_kept_as_present_without_being_ranked() {
        let g = [
            Some(2002_i64),
            Some(2002),
            Some(2002),
            Some(9999),
            None,
            None,
        ];
        let df = frame(years(), Series::new("g".into(), g));

        let times = event_times(&df, false);

        assert_eq!(times.time, vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(times.treatment_time[3], Some(0));
    }

    #[test]
    fn each_treated_row_gets_the_rank_of_its_own_value() {
        let time = Series::new("t".into(), [2004_i64, 2000, 2002, 2000, 2004, 2002]);
        let g = [Some(2004_i64), Some(2000), Some(2003), None, None, None];
        let df = frame(time, Series::new("g".into(), g));

        let times = event_times(&df, false);

        assert_eq!(times.time, vec![3, 0, 1, 0, 3, 1]);
        assert_eq!(
            times.treatment_time,
            vec![Some(3), Some(0), Some(2), None, None, None]
        );
    }

    #[test]
    fn values_too_far_apart_cannot_be_counted() {
        let time = Series::new("t".into(), [i64::MIN, 0, i64::MAX, i64::MIN, 0, i64::MAX]);
        let g = [Some(0_i64), Some(0), Some(0), None, None, None];
        let df = frame(time, Series::new("g".into(), g));

        assert!(extract_event_times(&df, "t", "g", &TREATED, true).is_err());
        assert_eq!(event_times(&df, false).time, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn strings_dates_and_floats_are_ranked_in_their_own_order() {
        let cases = [
            (
                Series::new("t".into(), ["a", "b", "c", "a", "b", "c"]),
                Series::new(
                    "g".into(),
                    [Some("b"), Some("b"), Some("b"), None, None, None],
                ),
            ),
            (
                Series::new("t".into(), [1.5, 2.5, 10.0, 1.5, 2.5, 10.0]),
                Series::new(
                    "g".into(),
                    [Some(2.5), Some(2.5), Some(2.5), None, None, None],
                ),
            ),
            (
                Series::new("t".into(), [1_i32, 2, 30, 1, 2, 30])
                    .cast(&DataType::Date)
                    .unwrap(),
                Series::new(
                    "g".into(),
                    [Some(2_i32), Some(2), Some(2), None, None, None],
                )
                .cast(&DataType::Date)
                .unwrap(),
            ),
        ];
        for (time, treatment) in cases {
            let dtype = time.dtype().clone();

            let times = event_times(&frame(time, treatment), false);

            assert_eq!(times.time, vec![0, 1, 2, 0, 1, 2], "{dtype}");
            assert_eq!(times.treatment_time[0], Some(1), "{dtype}");
        }
    }

    #[test]
    fn an_all_null_treatment_column_has_no_values() {
        let df = frame(years(), Series::new_null("g".into(), 6));

        let times = event_times(&df, false);

        assert_eq!(times.treatment_time, vec![None; 6]);
    }

    #[test]
    fn unusable_columns_are_rejected() {
        let g = || {
            Series::new(
                "g".into(),
                [Some(2002_i64), Some(2002), Some(2002), None, None, None],
            )
        };
        let fails = |df: &DataFrame, as_values: bool| {
            extract_event_times(df, "t", "g", &TREATED, as_values).is_err()
        };
        // dtypeの違い。
        let narrow = g().cast(&DataType::Int32).unwrap();
        assert!(fails(&frame(years(), narrow), false));
        // 値で数えるのは整数の時点だけ。
        let float_years = years().cast(&DataType::Float64).unwrap();
        let float_g = g().cast(&DataType::Float64).unwrap();
        assert!(fails(&frame(float_years.clone(), float_g.clone()), true));
        assert!(!fails(&frame(float_years.clone(), float_g), false));
        // 処置群の行の非有限値と空のラベル。
        let nan = Series::new("g".into(), [f64::NAN, 2002.0, 2002.0, 0.0, 0.0, 0.0]);
        assert!(fails(&frame(float_years, nan), false));
        let labels = Series::new("t".into(), ["a", "b", "c", "a", "b", "c"]);
        let blank = Series::new("g".into(), ["b", " ", "b", "b", "b", "b"]);
        assert!(fails(&frame(labels, blank), false));
    }

    #[test]
    fn dense_ranks_give_equal_values_the_same_rank() {
        assert_eq!(
            dense_ranks(&[3.0, -0.0, 0.0, 3.0, 1.0]),
            vec![2, 0, 0, 2, 1]
        );
        assert_eq!(dense_ranks::<i64>(&[]), Vec::<i64>::new());
    }
}
