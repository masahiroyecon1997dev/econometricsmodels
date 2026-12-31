//! `causal`系統のエラー型`CausalError`。

use thiserror::Error;

use crate::shared::error::{CommonError, ErrorInfo};
use crate::shared::error_catalog::{ErrorCode, ErrorReport};

/// エラーの`data_argument`パラメータ。推定に使う表は`data`だけ。
const DATA: &str = "data";

/// 因果推論の推定で発生しうるエラー。
///
/// `column`は利用者の列名、`row`は入力の行番号（0始まり）。`engine`はPyO3を知らないため、
/// Python例外への変換は`engine_pybind`側で行う。
#[derive(Debug, Error, PartialEq)]
pub enum CausalError {
    /// 系統をまたいで共通のバリデーション・計算エラー。
    #[error(transparent)]
    Common(#[from] CommonError),

    /// `treated`に0と1以外の値がある。
    #[error("{}", self.catalog_message())]
    TreatmentIndicatorNotBinary {
        column: String,
        row: usize,
        value: f64,
    },

    /// `treated`が1の観測が1つもない。
    #[error("{}", self.catalog_message())]
    TreatedGroupEmpty { column: String },

    /// 個体内で一定であるべき列（`treated`・`treatment_time`・`cluster`）が、個体内で変わる。
    #[error("{}", self.catalog_message())]
    ColumnVariesWithinEntity {
        column: String,
        argument: &'static str,
        row: usize,
    },

    /// 処置群の行の`treatment_time`が欠損している。
    #[error("{}", self.catalog_message())]
    TreatmentTimeMissing {
        column: String,
        treated: String,
        count: usize,
    },

    /// 対照群の行の`treatment_time`に値がある。
    #[error("{}", self.catalog_message())]
    TreatmentTimeOnControlRows {
        column: String,
        treated: String,
        count: usize,
        row: usize,
    },

    /// `treatment_time`がデータの最終期より後。
    #[error("{}", self.catalog_message())]
    TreatmentTimeAfterLastPeriod {
        column: String,
        treated: String,
        count: usize,
        row: usize,
    },

    /// 同じ個体の同じ時点の行が2つ以上ある。
    #[error("{}", self.catalog_message())]
    TimeDuplicatedWithinEntity { column: String, row: usize },

    /// 処置の開始（予期の期間を含む）より前の期がない処置群の観測がある。`count`は行数。
    #[error("{}", self.catalog_message())]
    TreatedObservationsWithoutBasePeriod {
        column: String,
        count: usize,
        row: usize,
        anticipation: usize,
    },

    /// `control_group="never_treated"`なのに、処置されない観測がない。
    #[error("{}", self.catalog_message())]
    NeverTreatedGroupEmpty { column: String },

    /// 処置後の(g,t)が1つも推定できない。
    #[error("{}", self.catalog_message())]
    PostTreatmentEffectsNotEstimable { column: String },
}

/// 列の特定（`column`・`argument`・`data_argument`）を持つ`ErrorReport`。
fn column_report(code: ErrorCode, column: &str, argument: &str) -> ErrorReport {
    ErrorReport::new(code)
        .param("column", column)
        .param("argument", argument)
        .param("data_argument", DATA)
}

impl ErrorInfo for CausalError {
    fn report(&self) -> ErrorReport {
        match self {
            Self::Common(source) => source.report(),
            Self::TreatmentIndicatorNotBinary { column, row, value } => {
                column_report(ErrorCode::TreatmentIndicatorNotBinary, column, "treated")
                    .param("row", *row)
                    .param("value", *value)
            }
            Self::TreatedGroupEmpty { column } => {
                column_report(ErrorCode::TreatedGroupEmpty, column, "treated")
            }
            Self::ColumnVariesWithinEntity {
                column,
                argument,
                row,
            } => column_report(ErrorCode::ColumnVariesWithinEntity, column, argument)
                .param("row", *row),
            Self::TreatmentTimeMissing {
                column,
                treated,
                count,
            } => column_report(
                ErrorCode::ColumnNullOnSelectedRows,
                column,
                "treatment_time",
            )
            .param("selected", treated.as_str())
            .param("count", *count),
            Self::TreatmentTimeOnControlRows {
                column,
                treated,
                count,
                row,
            } => column_report(
                ErrorCode::ColumnNotNullOnUnselectedRows,
                column,
                "treatment_time",
            )
            .param("selected", treated.as_str())
            .param("count", *count)
            .param("row", *row),
            Self::TreatmentTimeAfterLastPeriod {
                column,
                treated,
                count,
                row,
            } => column_report(
                ErrorCode::TreatmentTimeAfterLastPeriod,
                column,
                "treatment_time",
            )
            .param("selected", treated.as_str())
            .param("count", *count)
            .param("row", *row),
            Self::TimeDuplicatedWithinEntity { column, row } => {
                column_report(ErrorCode::TimeDuplicatedWithinEntity, column, "time")
                    .param("row", *row)
            }
            Self::TreatedObservationsWithoutBasePeriod {
                column,
                count,
                row,
                anticipation,
            } => column_report(
                ErrorCode::TreatedObservationsWithoutBasePeriod,
                column,
                "treatment_time",
            )
            .param("count", *count)
            .param("row", *row)
            .param("anticipation", *anticipation),
            Self::NeverTreatedGroupEmpty { column } => {
                column_report(ErrorCode::NeverTreatedGroupEmpty, column, "treated")
            }
            Self::PostTreatmentEffectsNotEstimable { column } => column_report(
                ErrorCode::PostTreatmentEffectsNotEstimable,
                column,
                "treatment_time",
            ),
        }
    }
}

impl CausalError {
    /// `Display`が使う`message`。
    fn catalog_message(&self) -> String {
        self.report().message()
    }
}
