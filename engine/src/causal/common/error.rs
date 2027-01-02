//! `causal`系統のエラー型`CausalError`。

use thiserror::Error;

use crate::nonlinear::common::MleError;
use crate::shared::error::{CommonError, ErrorInfo, staged_report};
use crate::shared::error_catalog::{ErrorCode, ErrorReport, Stage};

/// エラーの`data_argument`パラメータ。推定に使う表は`data`だけ。
const DATA: &str = "data";

/// 共変量のある(g,t)の、失敗した推定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellModel {
    /// 傾向スコアのロジット。
    PropensityScore,
    /// 対照の、結果変数の回帰。
    ControlRegression,
    /// 処置群の、結果変数の回帰（反復クロスセクションだけ）。
    TreatedRegression,
}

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

    /// 共変量のある(g,t)の推定の失敗。`cohort`と`time`は[`DidInput`]に渡した時点の値。
    ///
    /// [`DidInput`]: crate::causal::did::DidInput
    #[error("{}", self.catalog_message())]
    CellEstimation {
        cohort: i64,
        time: i64,
        model: CellModel,
        source: MleError,
    },

    /// どちらかの期の対照が、傾向スコアの打ち切りですべて除かれた。`cohort`と`time`の
    /// 意味は[`CausalError::CellEstimation`]と同じ。
    #[error("{}", self.catalog_message())]
    PropensityScoreControlsAllTrimmed { cohort: i64, time: i64 },

    /// 傾向スコアのロジットが収束しない。`cohort`と`time`の意味は
    /// [`CausalError::CellEstimation`]と同じ。DIDは反復の指定を持たないので、
    /// `max_iter`を案内する`NOT_CONVERGED`は使わない。
    #[error("{}", self.catalog_message())]
    PropensityScoreNotConverged {
        cohort: i64,
        time: i64,
        n_iter: usize,
    },

    /// 事前トレンド検定の対象（処置前の(g,t)を含むイベントスタディの係数）が無い。
    #[error("{}", self.catalog_message())]
    PreTrendPeriodsEmpty,

    /// 事前トレンド検定の対象の係数がすべて除かれた。`mixed`は予期の期も平均している相対時点、
    /// `zero_std_error`は標準誤差が丸め誤差の範囲で0の相対時点。
    #[error("{}", self.catalog_message())]
    PreTrendCoefficientsAllExcluded {
        mixed: Vec<i64>,
        zero_std_error: Vec<i64>,
    },

    /// 事前トレンド検定で検定する係数の共分散行列が特異。`n_units`は抽出の単位の数。
    #[error("{}", self.catalog_message())]
    PreTrendCovarianceSingular {
        n_coefficients: usize,
        n_units: usize,
    },

    /// `bandwidth`・`bias_bandwidth`（`option`）が正の有限の値でない。
    #[error("{}", self.catalog_message())]
    BandwidthNotPositiveFinite { option: &'static str, value: f64 },

    /// 2つの帯域幅の片方（`given`）だけが指定された。
    #[error("{}", self.catalog_message())]
    BandwidthPairIncomplete {
        given: &'static str,
        missing: &'static str,
    },

    /// `cutoff`が有限の値でない。
    #[error("{}", self.catalog_message())]
    CutoffNotFinite { value: f64 },

    /// 閾値の片側（`side`は`left`か`right`）に観測がない。
    #[error("{}", self.catalog_message())]
    CutoffSideEmpty {
        column: String,
        side: &'static str,
        cutoff: f64,
    },

    /// 片側の帯域幅（`option`）の窓の観測が、当てはめに足りない。
    #[error("{}", self.catalog_message())]
    WindowObservationsInsufficient {
        side: &'static str,
        option: &'static str,
        n_obs: usize,
        min_obs: usize,
    },

    /// 片側の帯域幅（`option`）の窓の`running`の異なる値が、当てはめに足りない。
    #[error("{}", self.catalog_message())]
    WindowDistinctValuesInsufficient {
        side: &'static str,
        option: &'static str,
        n_unique: usize,
        min_unique: usize,
    },

    /// 片側の帯域幅（`option`）の窓の`running`の値が互いに近すぎて、当てはめられない
    /// （異なる値の数は足りる）。当てはめの分解で分かる。
    #[error("{}", self.catalog_message())]
    WindowValuesNearlyTied {
        side: &'static str,
        option: &'static str,
    },

    /// 帯域幅の自動選択で、途中の当てはめか選んだ幅の当てはめが、片側の窓の観測では推定できない。
    #[error("{}", self.catalog_message())]
    BandwidthSelectionFailed {
        side: &'static str,
        n_obs: usize,
        n_unique: usize,
    },

    /// fuzzyで、第1段階の段差が丸め誤差の範囲で0。
    #[error("{}", self.catalog_message())]
    FirstStageJumpZero { column: String },
    /// fuzzyの帯域幅の自動選択で、片側の窓の処置の変化が足りず、比を線形化できない。
    #[error("{}", self.catalog_message())]
    BandwidthSelectionTreatmentVariationInsufficient { column: String, side: &'static str },
    /// 片側の帯域幅（`option`）の窓のクラスターが、当てはめの係数の数以下。
    #[error("{}", self.catalog_message())]
    WindowClusterCountTooSmall {
        side: &'static str,
        option: &'static str,
        n_clusters: usize,
        min_clusters: usize,
    },

    /// 帯域幅の自動選択で、途中の当てはめか選んだ幅の窓のクラスターが足りない。
    #[error("{}", self.catalog_message())]
    BandwidthSelectionClusterCountTooSmall {
        side: &'static str,
        n_clusters: usize,
        min_clusters: usize,
    },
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
        self.report_with_period_labels(|period| period.to_string())
    }
}

impl CausalError {
    /// `report()`と同じ`ErrorReport`を、群と時点の表記を`label`で置き換えて作る。
    ///
    /// `cohort`と`time`は[`DidInput`]に渡した整数（順位等）なので、利用者の列の値で示す
    /// 呼び出し側（`engine_pybind`）が使う。
    ///
    /// [`DidInput`]: crate::causal::did::DidInput
    pub fn report_with_period_labels(&self, label: impl Fn(i64) -> String) -> ErrorReport {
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
            Self::CellEstimation {
                cohort,
                time,
                model,
                source,
            } => {
                let (cohort, time) = (label(*cohort), label(*time));
                let stage = match model {
                    CellModel::PropensityScore => Stage::PropensityScoreModel { cohort, time },
                    CellModel::ControlRegression | CellModel::TreatedRegression => {
                        let group = if *model == CellModel::ControlRegression {
                            "control"
                        } else {
                            "treated"
                        };
                        Stage::OutcomeRegression {
                            group: group.to_string(),
                            cohort,
                            time,
                        }
                    }
                };
                staged_report(source.report(), stage)
            }
            Self::PropensityScoreControlsAllTrimmed { cohort, time } => {
                ErrorReport::new(ErrorCode::PropensityScoreControlsAllTrimmed)
                    .param("cohort", label(*cohort))
                    .param("time", label(*time))
            }
            Self::PropensityScoreNotConverged {
                cohort,
                time,
                n_iter,
            } => ErrorReport::new(ErrorCode::PropensityScoreNotConverged)
                .param("cohort", label(*cohort))
                .param("time", label(*time))
                .param("n_iter", *n_iter),
            Self::PreTrendPeriodsEmpty => ErrorReport::new(ErrorCode::PreTrendPeriodsEmpty),
            Self::PreTrendCoefficientsAllExcluded {
                mixed,
                zero_std_error,
            } => {
                let mut all: Vec<i64> = mixed.iter().chain(zero_std_error).copied().collect();
                all.sort_unstable();
                ErrorReport::new(ErrorCode::PreTrendCoefficientsAllExcluded)
                    .param("relative_times", labels(&all))
                    .param("mixed_relative_times", labels(mixed))
                    .param("zero_std_error_relative_times", labels(zero_std_error))
            }
            Self::PreTrendCovarianceSingular {
                n_coefficients,
                n_units,
            } => ErrorReport::new(ErrorCode::PreTrendCovarianceSingular)
                .param("n_coefficients", *n_coefficients)
                .param("n_units", *n_units),
            Self::FirstStageJumpZero { column } => {
                column_report(ErrorCode::FirstStageJumpZero, column, "treated")
            }
            Self::BandwidthSelectionTreatmentVariationInsufficient { column, side } => {
                column_report(
                    ErrorCode::BandwidthSelectionTreatmentVariationInsufficient,
                    column,
                    "treated",
                )
                .param("side", *side)
            }
            Self::BandwidthNotPositiveFinite { option, value } => {
                ErrorReport::new(ErrorCode::BandwidthNotPositiveFinite)
                    .param("option", *option)
                    .param("value", *value)
            }
            Self::BandwidthPairIncomplete { given, missing } => {
                ErrorReport::new(ErrorCode::BandwidthPairIncomplete)
                    .param("given", *given)
                    .param("missing", *missing)
            }
            Self::CutoffNotFinite { value } => {
                ErrorReport::new(ErrorCode::CutoffNotFinite).param("value", *value)
            }
            Self::CutoffSideEmpty {
                column,
                side,
                cutoff,
            } => column_report(ErrorCode::CutoffSideEmpty, column, "running")
                .param("side", *side)
                .param("cutoff", *cutoff),
            Self::WindowObservationsInsufficient {
                side,
                option,
                n_obs,
                min_obs,
            } => ErrorReport::new(ErrorCode::WindowObservationsInsufficient)
                .param("side", *side)
                .param("option", *option)
                .param("n_obs", *n_obs)
                .param("min_obs", *min_obs),
            Self::WindowDistinctValuesInsufficient {
                side,
                option,
                n_unique,
                min_unique,
            } => ErrorReport::new(ErrorCode::WindowDistinctValuesInsufficient)
                .param("side", *side)
                .param("option", *option)
                .param("n_unique", *n_unique)
                .param("min_unique", *min_unique),
            Self::BandwidthSelectionFailed {
                side,
                n_obs,
                n_unique,
            } => ErrorReport::new(ErrorCode::BandwidthSelectionFailed)
                .param("side", *side)
                .param("n_obs", *n_obs)
                .param("n_unique", *n_unique),
            Self::WindowValuesNearlyTied { side, option } => {
                ErrorReport::new(ErrorCode::WindowValuesNearlyTied)
                    .param("side", *side)
                    .param("option", *option)
            }
            Self::WindowClusterCountTooSmall {
                side,
                option,
                n_clusters,
                min_clusters,
            } => ErrorReport::new(ErrorCode::WindowClusterCountTooSmall)
                .param("side", *side)
                .param("option", *option)
                .param("n_clusters", *n_clusters)
                .param("min_clusters", *min_clusters),
            Self::BandwidthSelectionClusterCountTooSmall {
                side,
                n_clusters,
                min_clusters,
            } => ErrorReport::new(ErrorCode::BandwidthSelectionClusterCountTooSmall)
                .param("side", *side)
                .param("n_clusters", *n_clusters)
                .param("min_clusters", *min_clusters),
        }
    }
}

/// 相対時点を、`event_study_cov`のキーと同じ文字列にする。
fn labels(relative_times: &[i64]) -> Vec<String> {
    relative_times.iter().map(i64::to_string).collect()
}

impl CausalError {
    /// `Display`が使う`message`。
    fn catalog_message(&self) -> String {
        self.report().message()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::error_catalog::ParamValue;

    /// `(エラー, code, argument, 整数のparams)`。
    type Case = (
        CausalError,
        ErrorCode,
        &'static str,
        &'static [(&'static str, usize)],
    );

    #[test]
    fn every_variant_reports_its_code_and_parameters() {
        let column = || "c".to_string();
        let treated = || "d".to_string();
        let cases: [Case; 10] = [
            (
                CausalError::TreatmentIndicatorNotBinary {
                    column: column(),
                    row: 3,
                    value: 2.0,
                },
                ErrorCode::TreatmentIndicatorNotBinary,
                "treated",
                &[("row", 3)],
            ),
            (
                CausalError::TreatedGroupEmpty { column: column() },
                ErrorCode::TreatedGroupEmpty,
                "treated",
                &[],
            ),
            (
                CausalError::ColumnVariesWithinEntity {
                    column: column(),
                    argument: "cluster",
                    row: 4,
                },
                ErrorCode::ColumnVariesWithinEntity,
                "cluster",
                &[("row", 4)],
            ),
            (
                CausalError::TreatmentTimeMissing {
                    column: column(),
                    treated: treated(),
                    count: 5,
                },
                ErrorCode::ColumnNullOnSelectedRows,
                "treatment_time",
                &[("count", 5)],
            ),
            (
                CausalError::TreatmentTimeOnControlRows {
                    column: column(),
                    treated: treated(),
                    count: 6,
                    row: 7,
                },
                ErrorCode::ColumnNotNullOnUnselectedRows,
                "treatment_time",
                &[("count", 6), ("row", 7)],
            ),
            (
                CausalError::TreatmentTimeAfterLastPeriod {
                    column: column(),
                    treated: treated(),
                    count: 8,
                    row: 9,
                },
                ErrorCode::TreatmentTimeAfterLastPeriod,
                "treatment_time",
                &[("count", 8), ("row", 9)],
            ),
            (
                CausalError::TimeDuplicatedWithinEntity {
                    column: column(),
                    row: 2,
                },
                ErrorCode::TimeDuplicatedWithinEntity,
                "time",
                &[("row", 2)],
            ),
            (
                CausalError::TreatedObservationsWithoutBasePeriod {
                    column: column(),
                    count: 10,
                    row: 11,
                    anticipation: 1,
                },
                ErrorCode::TreatedObservationsWithoutBasePeriod,
                "treatment_time",
                &[("count", 10), ("row", 11), ("anticipation", 1)],
            ),
            (
                CausalError::NeverTreatedGroupEmpty { column: column() },
                ErrorCode::NeverTreatedGroupEmpty,
                "treated",
                &[],
            ),
            (
                CausalError::PostTreatmentEffectsNotEstimable { column: column() },
                ErrorCode::PostTreatmentEffectsNotEstimable,
                "treatment_time",
                &[],
            ),
        ];
        for (error, code, argument, numbers) in cases {
            let report = error.report();

            assert_eq!(report.validate(), Ok(()), "{error:?}");
            assert_eq!(report.code(), code, "{error:?}");
            assert_eq!(error.to_string(), report.message());
            let params = report.all_params();
            let value_of = |name: &str| params.iter().find(|(n, _)| n == name).map(|(_, v)| v);
            let expected = ParamValue::from(argument);
            assert_eq!(value_of("argument"), Some(&expected), "{error:?}");
            for &(name, number) in numbers {
                let expected = ParamValue::from(number);
                assert_eq!(value_of(name), Some(&expected), "{error:?} {name}");
            }
        }
    }

    #[test]
    fn pre_trend_errors_report_their_code_and_parameters() {
        let all_excluded = CausalError::PreTrendCoefficientsAllExcluded {
            mixed: vec![-3],
            zero_std_error: vec![-5, -2],
        };
        let cases = [
            (
                CausalError::PreTrendPeriodsEmpty,
                ErrorCode::PreTrendPeriodsEmpty,
            ),
            (all_excluded, ErrorCode::PreTrendCoefficientsAllExcluded),
            (
                CausalError::PreTrendCovarianceSingular {
                    n_coefficients: 3,
                    n_units: 2,
                },
                ErrorCode::PreTrendCovarianceSingular,
            ),
        ];
        for (error, code) in &cases {
            let report = error.report();

            assert_eq!(report.validate(), Ok(()), "{error:?}");
            assert_eq!(report.code(), *code, "{error:?}");
            assert_eq!(error.to_string(), report.message());
        }
        let message = cases[1].0.to_string();
        assert!(
            message.contains(r#"relative time(s) "-5", "-3", "-2" either"#),
            "{message}"
        );
        let params = cases[1].0.report().all_params();
        let value_of = |name: &str| params.iter().find(|(n, _)| n == name).map(|(_, v)| v);
        for (name, labels) in [
            ("relative_times", vec!["-5", "-3", "-2"]),
            ("mixed_relative_times", vec!["-3"]),
            ("zero_std_error_relative_times", vec!["-5", "-2"]),
        ] {
            assert_eq!(value_of(name), Some(&ParamValue::from(labels)), "{name}");
        }
        let units = cases[2].0.to_string();
        assert!(
            units.contains("3 coefficient(s) with 2 sampling unit(s)"),
            "{units}"
        );
    }

    #[test]
    fn cell_errors_name_the_periods_with_the_labels_of_the_caller() {
        let label = |period: i64| format!("p{period}");
        let cases = [
            CausalError::CellEstimation {
                cohort: 2,
                time: 3,
                model: CellModel::PropensityScore,
                source: MleError::SeparationDetected,
            },
            CausalError::CellEstimation {
                cohort: 2,
                time: 3,
                model: CellModel::TreatedRegression,
                source: MleError::SingularDesignMatrix {
                    columns: vec!["const".to_string()],
                },
            },
            CausalError::PropensityScoreControlsAllTrimmed { cohort: 2, time: 3 },
            CausalError::PropensityScoreNotConverged {
                cohort: 2,
                time: 3,
                n_iter: 100,
            },
        ];
        for error in &cases {
            let report = error.report_with_period_labels(label);

            assert_eq!(report.validate(), Ok(()), "{error:?}");
            let message = report.message();
            assert!(message.contains("cohort 'p2' at time 'p3'"), "{message}");
            let params = report.all_params();
            for (name, value) in [("cohort", "p2"), ("time", "p3")] {
                let found = params.iter().find(|(n, _)| n == name).map(|(_, v)| v);
                assert_eq!(found, Some(&ParamValue::from(value)), "{error:?} {name}");
            }
        }
    }

    #[test]
    fn cell_errors_report_the_cell_and_the_stage() {
        let cell = |model, source| CausalError::CellEstimation {
            cohort: 2015,
            time: 2016,
            model,
            source,
        };
        let separation = cell(CellModel::PropensityScore, MleError::SeparationDetected);
        let singular = cell(
            CellModel::ControlRegression,
            MleError::SingularDesignMatrix {
                columns: vec!["const".to_string(), "x".to_string()],
            },
        );
        // 段階を付けられない`code`は、そのまま返す。
        let unstaged = cell(
            CellModel::TreatedRegression,
            CommonError::internal("x").into(),
        );
        for (error, code, stage) in [
            (
                &separation,
                ErrorCode::SeparationDetected,
                Some("PROPENSITY_SCORE_MODEL"),
            ),
            (
                &singular,
                ErrorCode::DesignMatrixSingular,
                Some("OUTCOME_REGRESSION"),
            ),
            (&unstaged, ErrorCode::InternalError, None),
        ] {
            let report = error.report();

            assert_eq!(report.validate(), Ok(()), "{error:?}");
            assert_eq!(report.code(), code, "{error:?}");
            assert_eq!(report.stage().map(Stage::as_str), stage, "{error:?}");
            assert_eq!(error.to_string(), report.message());
        }
        assert!(
            singular.to_string().starts_with(
                "In the outcome regression of the control units for cohort '2015' at time '2016': "
            ),
            "{singular}"
        );

        for (error, code) in [
            (
                CausalError::PropensityScoreControlsAllTrimmed {
                    cohort: 2015,
                    time: 2016,
                },
                ErrorCode::PropensityScoreControlsAllTrimmed,
            ),
            (
                CausalError::PropensityScoreNotConverged {
                    cohort: 2015,
                    time: 2016,
                    n_iter: 100,
                },
                ErrorCode::PropensityScoreNotConverged,
            ),
        ] {
            let report = error.report();

            assert_eq!(report.validate(), Ok(()), "{error:?}");
            assert_eq!(report.code(), code, "{error:?}");
            assert_eq!(error.to_string(), report.message());
            let message = error.to_string();
            assert!(
                message.contains("cohort '2015' at time '2016'"),
                "{message}"
            );
        }
    }

    #[test]
    fn rdd_variants_report_their_code_and_the_side() {
        let cases = [
            (
                CausalError::BandwidthNotPositiveFinite {
                    option: "bandwidth",
                    value: 0.0,
                },
                ErrorCode::BandwidthNotPositiveFinite,
                "bandwidth must be a positive finite number, got 0.",
            ),
            (
                CausalError::BandwidthPairIncomplete {
                    given: "bandwidth",
                    missing: "bias_bandwidth",
                },
                ErrorCode::BandwidthPairIncomplete,
                "bandwidth was set without bias_bandwidth",
            ),
            (
                CausalError::CutoffNotFinite { value: f64::NAN },
                ErrorCode::CutoffNotFinite,
                "cutoff must be a finite number",
            ),
            (
                CausalError::CutoffSideEmpty {
                    column: "score".to_string(),
                    side: "left",
                    cutoff: 60.0,
                },
                ErrorCode::CutoffSideEmpty,
                "Column 'score' (given as running) in data has no observation on the left side",
            ),
            (
                CausalError::WindowObservationsInsufficient {
                    side: "right",
                    option: "bandwidth",
                    n_obs: 2,
                    min_obs: 3,
                },
                ErrorCode::WindowObservationsInsufficient,
                "The right side of the cutoff has 2 observations within bandwidth",
            ),
            (
                CausalError::WindowDistinctValuesInsufficient {
                    side: "left",
                    option: "bias_bandwidth",
                    n_unique: 2,
                    min_unique: 3,
                },
                ErrorCode::WindowDistinctValuesInsufficient,
                "has 2 distinct values of the running variable within bias_bandwidth",
            ),
            (
                CausalError::WindowValuesNearlyTied {
                    side: "left",
                    option: "bandwidth",
                },
                ErrorCode::WindowValuesNearlyTied,
                "within bandwidth on the left side of the cutoff are too close",
            ),
            (
                CausalError::BandwidthSelectionFailed {
                    side: "right",
                    n_obs: 5,
                    n_unique: 4,
                },
                ErrorCode::BandwidthSelectionFailed,
                "on the right side of the cutoff cannot be estimated from 5 observation",
            ),
            (
                CausalError::WindowClusterCountTooSmall {
                    side: "left",
                    option: "bias_bandwidth",
                    n_clusters: 3,
                    min_clusters: 4,
                },
                ErrorCode::WindowClusterCountTooSmall,
                "has 3 cluster(s) within bias_bandwidth, and at least 4 are needed",
            ),
            (
                CausalError::BandwidthSelectionClusterCountTooSmall {
                    side: "right",
                    n_clusters: 1,
                    min_clusters: 2,
                },
                ErrorCode::BandwidthSelectionClusterCountTooSmall,
                "the right side of the cutoff has 1 cluster(s)",
            ),
            (
                CausalError::FirstStageJumpZero {
                    column: "enrolled".to_string(),
                },
                ErrorCode::FirstStageJumpZero,
                "from column 'enrolled' (given as treated) in data is the same on both sides",
            ),
            (
                CausalError::BandwidthSelectionTreatmentVariationInsufficient {
                    column: "enrolled".to_string(),
                    side: "right",
                },
                ErrorCode::BandwidthSelectionTreatmentVariationInsufficient,
                "does not vary enough near the cutoff on the right side",
            ),
        ];
        for (error, code, text) in cases {
            let report = error.report();
            assert_eq!(report.code(), code);
            assert_eq!(report.validate(), Ok(()), "{code:?}");
            assert!(report.message().contains(text), "{}", report.message());
        }
    }
}
