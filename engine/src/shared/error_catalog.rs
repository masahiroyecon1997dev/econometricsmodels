//! エラーカタログ: `ValidationError`/`ComputationError`に出す全エラーの`code`・クラス・`params`・`message`・`hint`。
//!
//! 利用者向けの文面（`message`/`hint`のテンプレート）は英語で、ここだけに置く。各エラー型の`Display`（`to_string()`）は
//! [`ErrorReport::message`]を返し、`hint`は[`ErrorReport::hint`]で別に取り出す（`engine_pybind`が例外の`message`/`hint`属性にする）。
//! 同じ`code`なら、クラス・`message`・`hint`のテンプレート・`params`のキー集合は常に同じ。
//!
//! テンプレートの`{`・`}`は置換の記号なので、文中にそのまま書けない（エスケープは無い）。
//!
//! 新しいエラーを足すときは、[`ErrorCode`]・[`CATALOG`]に追加し（順序を一致させる）、`cargo test`のカタログ検査を通す。
//! 文面の規則（引用符・用語・1文の`hint`・`params`は6個まで等）はテンプレートに対する検査（`tests`）で強制される。

use std::fmt::Write as _;

/// エラーの`code`。`as_str()`が公開される識別子（UPPER_SNAKE_CASE）。[`CATALOG`]と同じ並びにする。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    ColumnNotFound,
    ColumnContainsNull,
    ColumnNullOnSelectedRows,
    ColumnNotNullOnUnselectedRows,
    ColumnNonFinite,
    ColumnMagnitudeOutOfRange,
    ColumnBlankLabel,
    ColumnUnsupportedDtype,
    ColumnTimezoneNotSupported,
    ColumnValuesTied,
    RoleEmpty,
    RoleDuplicateColumn,
    RoleColumnOverlap,
    InterceptNameCollision,
    TobitSigmaNameCollision,
    EffectsNameCollision,
    AugmentColumnExists,
    OptionUnknownValue,
    OptionUnused,
    KappaRequired,
    KappaOutOfRange,
    FullerAlphaNotPositiveFinite,
    FullerAlphaTooLargeForData,
    KappaTooLargeForData,
    HacTimeRequired,
    DkTimeRequired,
    ClusterRequired,
    NullModelRequired,
    ConfidenceLevelOutOfRange,
    AlphaOutOfRange,
    EffectiveFEndogenousCount,
    WeakInstrumentStatisticUndefined,
    CStatisticNothingToTest,
    CStatisticTooManyTestedInstruments,
    CStatisticUnknownVariable,
    CStatisticUndefined,
    CStatisticCovTypeNotSupported,
    CStatisticWeightNotSupported,
    PredictionIntervalCovTypeNotClassical,
    WindmeijerCovTypeMismatch,
    ToleranceNotPositiveFinite,
    MaxIterOutOfRange,
    GmmMaxIterOutOfRange,
    HacBandwidthOutOfRange,
    HacBandwidthNotInteger,
    HacQsBandwidthTooLarge,
    DkBandwidthOutOfRange,
    DkBandwidthNotInteger,
    DkQsBandwidthTooLarge,
    NlagsNotPositive,
    ResetPowersInvalid,
    CovTypeNotAvailableForModel,
    InsufficientObservations,
    ClusterCountTooSmall,
    ClusterCountNotAboveSlopes,
    DesignMatrixSingular,
    MatrixNearSingular,
    PerfectFit,
    UnitLeverageObservation,
    UnitLeverageSlopeCovariance,
    NotConverged,
    AbsorptionNotConverged,
    LineSearchFailed,
    SeparationDetected,
    CensoringSeparationDetected,
    LikelihoodUnbounded,
    SelectionCorrelationAtBound,
    SeparationCheckFailed,
    UncensoredIntervalTooNarrow,
    InternalError,
    WeightNotPositive,
    InsufficientObservationsForDiagnostic,
    DiagnosticVariablesConstant,
    DiagnosticVariableDegenerate,
    DiagnosticStatisticUndefined,
    BreuschGodfreyMatrixTooLarge,
    DurbinWatsonMatrixTooLarge,
    PickleFormatMismatch,
    OutcomeConstant,
    OutcomeNotBinary,
    SelectionIndicatorConstant,
    ExclusionRestrictionMissing,
    CensoringBoundsMissing,
    CensoringBoundsNotOrdered,
    CensoringBoundNotFinite,
    OutcomeOutsideCensoringBounds,
    NoUncensoredObservations,
    OutcomeNotInteger,
    OutcomeCategoryCountOutOfRange,
    OutcomeCategoriesNotConsecutive,
    CutpointNameCollision,
    RegressorConstantWithCutpoints,
    BaseCategoryNotInOutcome,
    InsufficientInstruments,
    InsufficientObservationsForFirstStage,
    GmmWeightClusterCountTooSmall,
    InsufficientDegreesOfFreedom,
    SingletonGroup,
    EffectGroupsTooFew,
    EffectGroupsNotAboveCoefficients,
    EffectsTooMany,
    TwoWayRandomEffectsDimensionTooLarge,
    TwoWayTransformSingular,
    LeverageDimensionTooLarge,
    RegressorConstant,
    RegressorNoWithinVariation,
    OutcomeConstantWithinEntity,
    DkPeriodsTooFew,
    DkPeriodsNotAboveCoefficients,
    DkTwoPeriodsDegenerate,
    ClusterTwoGroupsDegenerate,
    AmemiyaRequiresWithinVariation,
    NonPositiveIdiosyncraticVariance,
    VarianceComponentsMomentsSingular,
    TreatmentIndicatorNotBinary,
    TreatedGroupEmpty,
    ColumnVariesWithinEntity,
    TreatmentTimeAfterLastPeriod,
    TimeDuplicatedWithinEntity,
    TreatedObservationsWithoutBasePeriod,
    NeverTreatedGroupEmpty,
    PostTreatmentEffectsNotEstimable,
    PreTrendPeriodsEmpty,
    PreTrendCoefficientsAllExcluded,
    PreTrendCovarianceSingular,
    PropensityScoreControlsAllTrimmed,
    PropensityScoreNotConverged,
    RepeatedCrossSectionRequired,
    TreatmentTimeDtypeMismatch,
    RelativeTimeValuesUnsupported,
    AnticipationNegative,
    BandwidthNotPositiveFinite,
    BandwidthPairIncomplete,
    CutoffNotFinite,
    CutoffSideEmpty,
    WindowObservationsInsufficient,
    WindowDistinctValuesInsufficient,
    WindowValuesNearlyTied,
    BandwidthSelectionFailed,
    FirstStageJumpZero,
    BandwidthSelectionTreatmentVariationInsufficient,
    WindowClusterCountTooSmall,
    BandwidthSelectionClusterCountTooSmall,
}

impl ErrorCode {
    /// 全ての`code`（[`CATALOG`]と同じ並び）。
    pub const ALL: &'static [ErrorCode] = &[
        Self::ColumnNotFound,
        Self::ColumnContainsNull,
        Self::ColumnNullOnSelectedRows,
        Self::ColumnNotNullOnUnselectedRows,
        Self::ColumnNonFinite,
        Self::ColumnMagnitudeOutOfRange,
        Self::ColumnBlankLabel,
        Self::ColumnUnsupportedDtype,
        Self::ColumnTimezoneNotSupported,
        Self::ColumnValuesTied,
        Self::RoleEmpty,
        Self::RoleDuplicateColumn,
        Self::RoleColumnOverlap,
        Self::InterceptNameCollision,
        Self::TobitSigmaNameCollision,
        Self::EffectsNameCollision,
        Self::AugmentColumnExists,
        Self::OptionUnknownValue,
        Self::OptionUnused,
        Self::KappaRequired,
        Self::KappaOutOfRange,
        Self::FullerAlphaNotPositiveFinite,
        Self::FullerAlphaTooLargeForData,
        Self::KappaTooLargeForData,
        Self::HacTimeRequired,
        Self::DkTimeRequired,
        Self::ClusterRequired,
        Self::NullModelRequired,
        Self::ConfidenceLevelOutOfRange,
        Self::AlphaOutOfRange,
        Self::EffectiveFEndogenousCount,
        Self::WeakInstrumentStatisticUndefined,
        Self::CStatisticNothingToTest,
        Self::CStatisticTooManyTestedInstruments,
        Self::CStatisticUnknownVariable,
        Self::CStatisticUndefined,
        Self::CStatisticCovTypeNotSupported,
        Self::CStatisticWeightNotSupported,
        Self::PredictionIntervalCovTypeNotClassical,
        Self::WindmeijerCovTypeMismatch,
        Self::ToleranceNotPositiveFinite,
        Self::MaxIterOutOfRange,
        Self::GmmMaxIterOutOfRange,
        Self::HacBandwidthOutOfRange,
        Self::HacBandwidthNotInteger,
        Self::HacQsBandwidthTooLarge,
        Self::DkBandwidthOutOfRange,
        Self::DkBandwidthNotInteger,
        Self::DkQsBandwidthTooLarge,
        Self::NlagsNotPositive,
        Self::ResetPowersInvalid,
        Self::CovTypeNotAvailableForModel,
        Self::InsufficientObservations,
        Self::ClusterCountTooSmall,
        Self::ClusterCountNotAboveSlopes,
        Self::DesignMatrixSingular,
        Self::MatrixNearSingular,
        Self::PerfectFit,
        Self::UnitLeverageObservation,
        Self::UnitLeverageSlopeCovariance,
        Self::NotConverged,
        Self::AbsorptionNotConverged,
        Self::LineSearchFailed,
        Self::SeparationDetected,
        Self::CensoringSeparationDetected,
        Self::LikelihoodUnbounded,
        Self::SelectionCorrelationAtBound,
        Self::SeparationCheckFailed,
        Self::UncensoredIntervalTooNarrow,
        Self::InternalError,
        Self::WeightNotPositive,
        Self::InsufficientObservationsForDiagnostic,
        Self::DiagnosticVariablesConstant,
        Self::DiagnosticVariableDegenerate,
        Self::DiagnosticStatisticUndefined,
        Self::BreuschGodfreyMatrixTooLarge,
        Self::DurbinWatsonMatrixTooLarge,
        Self::PickleFormatMismatch,
        Self::OutcomeConstant,
        Self::OutcomeNotBinary,
        Self::SelectionIndicatorConstant,
        Self::ExclusionRestrictionMissing,
        Self::CensoringBoundsMissing,
        Self::CensoringBoundsNotOrdered,
        Self::CensoringBoundNotFinite,
        Self::OutcomeOutsideCensoringBounds,
        Self::NoUncensoredObservations,
        Self::OutcomeNotInteger,
        Self::OutcomeCategoryCountOutOfRange,
        Self::OutcomeCategoriesNotConsecutive,
        Self::CutpointNameCollision,
        Self::RegressorConstantWithCutpoints,
        Self::BaseCategoryNotInOutcome,
        Self::InsufficientInstruments,
        Self::InsufficientObservationsForFirstStage,
        Self::GmmWeightClusterCountTooSmall,
        Self::InsufficientDegreesOfFreedom,
        Self::SingletonGroup,
        Self::EffectGroupsTooFew,
        Self::EffectGroupsNotAboveCoefficients,
        Self::EffectsTooMany,
        Self::TwoWayRandomEffectsDimensionTooLarge,
        Self::TwoWayTransformSingular,
        Self::LeverageDimensionTooLarge,
        Self::RegressorConstant,
        Self::RegressorNoWithinVariation,
        Self::OutcomeConstantWithinEntity,
        Self::DkPeriodsTooFew,
        Self::DkPeriodsNotAboveCoefficients,
        Self::DkTwoPeriodsDegenerate,
        Self::ClusterTwoGroupsDegenerate,
        Self::AmemiyaRequiresWithinVariation,
        Self::NonPositiveIdiosyncraticVariance,
        Self::VarianceComponentsMomentsSingular,
        Self::TreatmentIndicatorNotBinary,
        Self::TreatedGroupEmpty,
        Self::ColumnVariesWithinEntity,
        Self::TreatmentTimeAfterLastPeriod,
        Self::TimeDuplicatedWithinEntity,
        Self::TreatedObservationsWithoutBasePeriod,
        Self::NeverTreatedGroupEmpty,
        Self::PostTreatmentEffectsNotEstimable,
        Self::PreTrendPeriodsEmpty,
        Self::PreTrendCoefficientsAllExcluded,
        Self::PreTrendCovarianceSingular,
        Self::PropensityScoreControlsAllTrimmed,
        Self::PropensityScoreNotConverged,
        Self::RepeatedCrossSectionRequired,
        Self::TreatmentTimeDtypeMismatch,
        Self::RelativeTimeValuesUnsupported,
        Self::AnticipationNegative,
        Self::BandwidthNotPositiveFinite,
        Self::BandwidthPairIncomplete,
        Self::CutoffNotFinite,
        Self::CutoffSideEmpty,
        Self::WindowObservationsInsufficient,
        Self::WindowDistinctValuesInsufficient,
        Self::WindowValuesNearlyTied,
        Self::BandwidthSelectionFailed,
        Self::FirstStageJumpZero,
        Self::BandwidthSelectionTreatmentVariationInsufficient,
        Self::WindowClusterCountTooSmall,
        Self::BandwidthSelectionClusterCountTooSmall,
    ];

    /// 公開される識別子（例: `"COLUMN_NOT_FOUND"`）。
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColumnNotFound => "COLUMN_NOT_FOUND",
            Self::ColumnContainsNull => "COLUMN_CONTAINS_NULL",
            Self::ColumnNullOnSelectedRows => "COLUMN_NULL_ON_SELECTED_ROWS",
            Self::ColumnNotNullOnUnselectedRows => "COLUMN_NOT_NULL_ON_UNSELECTED_ROWS",
            Self::ColumnNonFinite => "COLUMN_NON_FINITE",
            Self::ColumnMagnitudeOutOfRange => "COLUMN_MAGNITUDE_OUT_OF_RANGE",
            Self::ColumnBlankLabel => "COLUMN_BLANK_LABEL",
            Self::ColumnUnsupportedDtype => "COLUMN_UNSUPPORTED_DTYPE",
            Self::ColumnTimezoneNotSupported => "COLUMN_TIMEZONE_NOT_SUPPORTED",
            Self::ColumnValuesTied => "COLUMN_VALUES_TIED",
            Self::RoleEmpty => "ROLE_EMPTY",
            Self::RoleDuplicateColumn => "ROLE_DUPLICATE_COLUMN",
            Self::RoleColumnOverlap => "ROLE_COLUMN_OVERLAP",
            Self::InterceptNameCollision => "INTERCEPT_NAME_COLLISION",
            Self::TobitSigmaNameCollision => "TOBIT_SIGMA_NAME_COLLISION",
            Self::EffectsNameCollision => "EFFECTS_NAME_COLLISION",
            Self::AugmentColumnExists => "AUGMENT_COLUMN_EXISTS",
            Self::OptionUnknownValue => "OPTION_UNKNOWN_VALUE",
            Self::OptionUnused => "OPTION_UNUSED",
            Self::KappaRequired => "KAPPA_REQUIRED",
            Self::KappaOutOfRange => "KAPPA_OUT_OF_RANGE",
            Self::FullerAlphaNotPositiveFinite => "FULLER_ALPHA_NOT_POSITIVE_FINITE",
            Self::FullerAlphaTooLargeForData => "FULLER_ALPHA_TOO_LARGE_FOR_DATA",
            Self::KappaTooLargeForData => "KAPPA_TOO_LARGE_FOR_DATA",
            Self::HacTimeRequired => "HAC_TIME_REQUIRED",
            Self::DkTimeRequired => "DK_TIME_REQUIRED",
            Self::ClusterRequired => "CLUSTER_REQUIRED",
            Self::NullModelRequired => "NULL_MODEL_REQUIRED",
            Self::ConfidenceLevelOutOfRange => "CONFIDENCE_LEVEL_OUT_OF_RANGE",
            Self::AlphaOutOfRange => "ALPHA_OUT_OF_RANGE",
            Self::EffectiveFEndogenousCount => "EFFECTIVE_F_ENDOGENOUS_COUNT",
            Self::WeakInstrumentStatisticUndefined => "WEAK_INSTRUMENT_STATISTIC_UNDEFINED",
            Self::CStatisticNothingToTest => "C_STATISTIC_NOTHING_TO_TEST",
            Self::CStatisticTooManyTestedInstruments => "C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS",
            Self::CStatisticUnknownVariable => "C_STATISTIC_UNKNOWN_VARIABLE",
            Self::CStatisticUndefined => "C_STATISTIC_UNDEFINED",
            Self::CStatisticCovTypeNotSupported => "C_STATISTIC_COV_TYPE_NOT_SUPPORTED",
            Self::CStatisticWeightNotSupported => "C_STATISTIC_WEIGHT_NOT_SUPPORTED",
            Self::PredictionIntervalCovTypeNotClassical => {
                "PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL"
            }
            Self::WindmeijerCovTypeMismatch => "WINDMEIJER_COV_TYPE_MISMATCH",
            Self::ToleranceNotPositiveFinite => "TOLERANCE_NOT_POSITIVE_FINITE",
            Self::MaxIterOutOfRange => "MAX_ITER_OUT_OF_RANGE",
            Self::GmmMaxIterOutOfRange => "GMM_MAX_ITER_OUT_OF_RANGE",
            Self::HacBandwidthOutOfRange => "HAC_BANDWIDTH_OUT_OF_RANGE",
            Self::HacBandwidthNotInteger => "HAC_BANDWIDTH_NOT_INTEGER",
            Self::HacQsBandwidthTooLarge => "HAC_QS_BANDWIDTH_TOO_LARGE",
            Self::DkBandwidthOutOfRange => "DK_BANDWIDTH_OUT_OF_RANGE",
            Self::DkBandwidthNotInteger => "DK_BANDWIDTH_NOT_INTEGER",
            Self::DkQsBandwidthTooLarge => "DK_QS_BANDWIDTH_TOO_LARGE",
            Self::NlagsNotPositive => "NLAGS_NOT_POSITIVE",
            Self::ResetPowersInvalid => "RESET_POWERS_INVALID",
            Self::CovTypeNotAvailableForModel => "COV_TYPE_NOT_AVAILABLE_FOR_MODEL",
            Self::InsufficientObservations => "INSUFFICIENT_OBSERVATIONS",
            Self::ClusterCountTooSmall => "CLUSTER_COUNT_TOO_SMALL",
            Self::ClusterCountNotAboveSlopes => "CLUSTER_COUNT_NOT_ABOVE_SLOPES",
            Self::DesignMatrixSingular => "DESIGN_MATRIX_SINGULAR",
            Self::MatrixNearSingular => "MATRIX_NEAR_SINGULAR",
            Self::PerfectFit => "PERFECT_FIT",
            Self::UnitLeverageObservation => "UNIT_LEVERAGE_OBSERVATION",
            Self::UnitLeverageSlopeCovariance => "UNIT_LEVERAGE_SLOPE_COVARIANCE",
            Self::NotConverged => "NOT_CONVERGED",
            Self::AbsorptionNotConverged => "ABSORPTION_NOT_CONVERGED",
            Self::LineSearchFailed => "LINE_SEARCH_FAILED",
            Self::SeparationDetected => "SEPARATION_DETECTED",
            Self::CensoringSeparationDetected => "CENSORING_SEPARATION_DETECTED",
            Self::LikelihoodUnbounded => "LIKELIHOOD_UNBOUNDED",
            Self::SelectionCorrelationAtBound => "SELECTION_CORRELATION_AT_BOUND",
            Self::SeparationCheckFailed => "SEPARATION_CHECK_FAILED",
            Self::UncensoredIntervalTooNarrow => "UNCENSORED_INTERVAL_TOO_NARROW",
            Self::InternalError => "INTERNAL_ERROR",
            Self::WeightNotPositive => "WEIGHT_NOT_POSITIVE",
            Self::InsufficientObservationsForDiagnostic => {
                "INSUFFICIENT_OBSERVATIONS_FOR_DIAGNOSTIC"
            }
            Self::DiagnosticVariablesConstant => "DIAGNOSTIC_VARIABLES_CONSTANT",
            Self::DiagnosticVariableDegenerate => "DIAGNOSTIC_VARIABLE_DEGENERATE",
            Self::DiagnosticStatisticUndefined => "DIAGNOSTIC_STATISTIC_UNDEFINED",
            Self::BreuschGodfreyMatrixTooLarge => "BREUSCH_GODFREY_MATRIX_TOO_LARGE",
            Self::DurbinWatsonMatrixTooLarge => "DURBIN_WATSON_MATRIX_TOO_LARGE",
            Self::PickleFormatMismatch => "PICKLE_FORMAT_MISMATCH",
            Self::OutcomeConstant => "OUTCOME_CONSTANT",
            Self::OutcomeNotBinary => "OUTCOME_NOT_BINARY",
            Self::SelectionIndicatorConstant => "SELECTION_INDICATOR_CONSTANT",
            Self::ExclusionRestrictionMissing => "EXCLUSION_RESTRICTION_MISSING",
            Self::CensoringBoundsMissing => "CENSORING_BOUNDS_MISSING",
            Self::CensoringBoundsNotOrdered => "CENSORING_BOUNDS_NOT_ORDERED",
            Self::CensoringBoundNotFinite => "CENSORING_BOUND_NOT_FINITE",
            Self::OutcomeOutsideCensoringBounds => "OUTCOME_OUTSIDE_CENSORING_BOUNDS",
            Self::NoUncensoredObservations => "NO_UNCENSORED_OBSERVATIONS",
            Self::OutcomeNotInteger => "OUTCOME_NOT_INTEGER",
            Self::OutcomeCategoryCountOutOfRange => "OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE",
            Self::OutcomeCategoriesNotConsecutive => "OUTCOME_CATEGORIES_NOT_CONSECUTIVE",
            Self::CutpointNameCollision => "CUTPOINT_NAME_COLLISION",
            Self::RegressorConstantWithCutpoints => "REGRESSOR_CONSTANT_WITH_CUTPOINTS",
            Self::BaseCategoryNotInOutcome => "BASE_CATEGORY_NOT_IN_OUTCOME",
            Self::InsufficientInstruments => "INSUFFICIENT_INSTRUMENTS",
            Self::InsufficientObservationsForFirstStage => {
                "INSUFFICIENT_OBSERVATIONS_FOR_FIRST_STAGE"
            }
            Self::GmmWeightClusterCountTooSmall => "GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL",
            Self::InsufficientDegreesOfFreedom => "INSUFFICIENT_DEGREES_OF_FREEDOM",
            Self::SingletonGroup => "SINGLETON_GROUP",
            Self::EffectGroupsTooFew => "EFFECT_GROUPS_TOO_FEW",
            Self::EffectGroupsNotAboveCoefficients => "EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS",
            Self::EffectsTooMany => "EFFECTS_TOO_MANY",
            Self::TwoWayRandomEffectsDimensionTooLarge => {
                "TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE"
            }
            Self::TwoWayTransformSingular => "TWO_WAY_TRANSFORM_SINGULAR",
            Self::LeverageDimensionTooLarge => "LEVERAGE_DIMENSION_TOO_LARGE",
            Self::RegressorConstant => "REGRESSOR_CONSTANT",
            Self::RegressorNoWithinVariation => "REGRESSOR_NO_WITHIN_VARIATION",
            Self::OutcomeConstantWithinEntity => "OUTCOME_CONSTANT_WITHIN_ENTITY",
            Self::DkPeriodsTooFew => "DK_PERIODS_TOO_FEW",
            Self::DkPeriodsNotAboveCoefficients => "DK_PERIODS_NOT_ABOVE_COEFFICIENTS",
            Self::DkTwoPeriodsDegenerate => "DK_TWO_PERIODS_DEGENERATE",
            Self::ClusterTwoGroupsDegenerate => "CLUSTER_TWO_GROUPS_DEGENERATE",
            Self::AmemiyaRequiresWithinVariation => "AMEMIYA_REQUIRES_WITHIN_VARIATION",
            Self::NonPositiveIdiosyncraticVariance => "NON_POSITIVE_IDIOSYNCRATIC_VARIANCE",
            Self::VarianceComponentsMomentsSingular => "VARIANCE_COMPONENTS_MOMENTS_SINGULAR",
            Self::TreatmentIndicatorNotBinary => "TREATMENT_INDICATOR_NOT_BINARY",
            Self::TreatedGroupEmpty => "TREATED_GROUP_EMPTY",
            Self::ColumnVariesWithinEntity => "COLUMN_VARIES_WITHIN_ENTITY",
            Self::TreatmentTimeAfterLastPeriod => "TREATMENT_TIME_AFTER_LAST_PERIOD",
            Self::TimeDuplicatedWithinEntity => "TIME_DUPLICATED_WITHIN_ENTITY",
            Self::TreatedObservationsWithoutBasePeriod => {
                "TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD"
            }
            Self::NeverTreatedGroupEmpty => "NEVER_TREATED_GROUP_EMPTY",
            Self::PostTreatmentEffectsNotEstimable => "POST_TREATMENT_EFFECTS_NOT_ESTIMABLE",
            Self::PreTrendPeriodsEmpty => "PRE_TREND_PERIODS_EMPTY",
            Self::PreTrendCoefficientsAllExcluded => "PRE_TREND_COEFFICIENTS_ALL_EXCLUDED",
            Self::PreTrendCovarianceSingular => "PRE_TREND_COVARIANCE_SINGULAR",
            Self::PropensityScoreControlsAllTrimmed => "PROPENSITY_SCORE_CONTROLS_ALL_TRIMMED",
            Self::PropensityScoreNotConverged => "PROPENSITY_SCORE_NOT_CONVERGED",
            Self::RepeatedCrossSectionRequired => "REPEATED_CROSS_SECTION_REQUIRED",
            Self::TreatmentTimeDtypeMismatch => "TREATMENT_TIME_DTYPE_MISMATCH",
            Self::RelativeTimeValuesUnsupported => "RELATIVE_TIME_VALUES_UNSUPPORTED",
            Self::AnticipationNegative => "ANTICIPATION_NEGATIVE",
            Self::BandwidthNotPositiveFinite => "BANDWIDTH_NOT_POSITIVE_FINITE",
            Self::BandwidthPairIncomplete => "BANDWIDTH_PAIR_INCOMPLETE",
            Self::CutoffNotFinite => "CUTOFF_NOT_FINITE",
            Self::CutoffSideEmpty => "CUTOFF_SIDE_EMPTY",
            Self::WindowObservationsInsufficient => "WINDOW_OBSERVATIONS_INSUFFICIENT",
            Self::WindowDistinctValuesInsufficient => "WINDOW_DISTINCT_VALUES_INSUFFICIENT",
            Self::WindowValuesNearlyTied => "WINDOW_VALUES_NEARLY_TIED",
            Self::BandwidthSelectionFailed => "BANDWIDTH_SELECTION_FAILED",
            Self::FirstStageJumpZero => "FIRST_STAGE_JUMP_ZERO",
            Self::BandwidthSelectionTreatmentVariationInsufficient => {
                "BANDWIDTH_SELECTION_TREATMENT_VARIATION_INSUFFICIENT"
            }
            Self::WindowClusterCountTooSmall => "WINDOW_CLUSTER_COUNT_TOO_SMALL",
            Self::BandwidthSelectionClusterCountTooSmall => {
                "BANDWIDTH_SELECTION_CLUSTER_COUNT_TOO_SMALL"
            }
        }
    }

    /// この`code`の定義。
    #[must_use]
    pub fn spec(self) -> &'static ErrorSpec {
        &CATALOG[self as usize]
    }
}

/// 例外のクラス。`Validation`=`ValidationError`、`Computation`=`ComputationError`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorClass {
    Validation,
    Computation,
}

/// `params`の値の型。`StrList`はAPIの値のリスト（二重引用符で描画）、`ColumnList`は列名のリスト（単一引用符で描画）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamType {
    Int,
    Float,
    FloatOrNone,
    Str,
    StrList,
    ColumnList,
    Bool,
}

/// `params`の1項目の定義。`in_text`が偽の項目は文に出さない補助値。
#[derive(Debug)]
pub struct ParamSpec {
    pub name: &'static str,
    pub ty: ParamType,
    pub in_text: bool,
}

/// 1つの`code`の定義。`message`/`hint`は`{name}`だけを置換するテンプレート。
#[derive(Debug)]
pub struct ErrorSpec {
    pub code: ErrorCode,
    pub class: ErrorClass,
    pub params: &'static [ParamSpec],
    pub message: &'static str,
    pub hint: Option<&'static str>,
    /// 入れ子の回帰で起きたときに[`Stage`]を付けてよいか。
    pub stage_allowed: bool,
}

/// 入れ子の回帰・補助の計算で起きた失敗の文脈。`message`の先頭に文脈句が付く。
/// 文脈句が使う補助値（`endog_name`等）はバリアントのフィールドとして持つ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage {
    FirstStage {
        endog_name: String,
    },
    SecondStage,
    WuHausmanRegression,
    WithinRegression,
    VarianceComponentWithinRegression,
    OverallFTest,
    OverallWaldTest,
    BetweenRegressionEntity,
    BetweenRegressionTime,
    PooledRegression,
    QuasiDemeanedRegression,
    HausmanRegression,
    DiagnosticAuxiliaryRegression {
        test: String,
    },
    SelectionEquation,
    OutcomeEquation,
    PropensityScoreModel {
        cohort: String,
        time: String,
    },
    OutcomeRegression {
        group: String,
        cohort: String,
        time: String,
    },
}

impl Stage {
    /// 公開される識別子（例: `"FIRST_STAGE"`）。
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::FirstStage { .. } => "FIRST_STAGE",
            Self::SecondStage => "SECOND_STAGE",
            Self::WuHausmanRegression => "WU_HAUSMAN_REGRESSION",
            Self::WithinRegression => "WITHIN_REGRESSION",
            Self::VarianceComponentWithinRegression => "VARIANCE_COMPONENT_WITHIN_REGRESSION",
            Self::OverallFTest => "OVERALL_F_TEST",
            Self::OverallWaldTest => "OVERALL_WALD_TEST",
            Self::BetweenRegressionEntity => "BETWEEN_REGRESSION_ENTITY",
            Self::BetweenRegressionTime => "BETWEEN_REGRESSION_TIME",
            Self::PooledRegression => "POOLED_REGRESSION",
            Self::QuasiDemeanedRegression => "QUASI_DEMEANED_REGRESSION",
            Self::HausmanRegression => "HAUSMAN_REGRESSION",
            Self::DiagnosticAuxiliaryRegression { .. } => "DIAGNOSTIC_AUXILIARY_REGRESSION",
            Self::SelectionEquation => "SELECTION_EQUATION",
            Self::OutcomeEquation => "OUTCOME_EQUATION",
            Self::PropensityScoreModel { .. } => "PROPENSITY_SCORE_MODEL",
            Self::OutcomeRegression { .. } => "OUTCOME_REGRESSION",
        }
    }

    /// `message`の先頭に付ける文脈句のテンプレート（`{name}`は[`Stage::aux_params`]の値）。
    #[must_use]
    pub const fn prefix(&self) -> &'static str {
        match self {
            Self::FirstStage { .. } => r#"In the first stage regression for '{endog_name}': "#,
            Self::SecondStage => r#"In the second stage regression: "#,
            Self::WuHausmanRegression => r#"In the Wu-Hausman test regression: "#,
            Self::WithinRegression => r#"In the within-transformed regression: "#,
            Self::VarianceComponentWithinRegression => {
                r#"In the within regression used to estimate a variance component: "#
            }
            Self::OverallFTest => r#"In the overall F test of the slope coefficients: "#,
            Self::OverallWaldTest => r#"In the overall Wald test of the slope coefficients: "#,
            Self::BetweenRegressionEntity => {
                r#"In the between regression on entity means used to estimate a variance component: "#
            }
            Self::BetweenRegressionTime => {
                r#"In the between regression on time means used to estimate a variance component: "#
            }
            Self::PooledRegression => {
                r#"In the pooled regression used to estimate a variance component: "#
            }
            Self::QuasiDemeanedRegression => r#"In the quasi-demeaned regression: "#,
            Self::HausmanRegression => r#"In the Hausman test auxiliary regression: "#,
            Self::DiagnosticAuxiliaryRegression { .. } => {
                r#"In the auxiliary regression of the {test_label}: "#
            }
            Self::SelectionEquation => r#"In the selection equation: "#,
            Self::OutcomeEquation => r#"In the outcome equation: "#,
            Self::PropensityScoreModel { .. } => {
                r#"In the propensity score model for cohort '{cohort}' at time '{time}': "#
            }
            Self::OutcomeRegression { .. } => {
                r#"In the outcome regression of the {group} units for cohort '{cohort}' at time '{time}': "#
            }
        }
    }

    /// 全バリアントの見本（補助値は空文字列と先頭の診断検定）。対照表の書き出しと網羅の検査に使う。
    #[must_use]
    pub fn samples() -> Vec<Stage> {
        vec![
            Self::FirstStage {
                endog_name: String::new(),
            },
            Self::SecondStage,
            Self::WuHausmanRegression,
            Self::WithinRegression,
            Self::VarianceComponentWithinRegression,
            Self::OverallFTest,
            Self::OverallWaldTest,
            Self::BetweenRegressionEntity,
            Self::BetweenRegressionTime,
            Self::PooledRegression,
            Self::QuasiDemeanedRegression,
            Self::HausmanRegression,
            Self::DiagnosticAuxiliaryRegression {
                test: TEST_LABELS[0].0.to_string(),
            },
            Self::SelectionEquation,
            Self::OutcomeEquation,
            Self::PropensityScoreModel {
                cohort: String::new(),
                time: String::new(),
            },
            Self::OutcomeRegression {
                group: String::new(),
                cohort: String::new(),
                time: String::new(),
            },
        ]
    }

    /// 文脈句が使う補助`params`（`stage`の次に`params`へ並ぶ）。
    #[must_use]
    pub fn aux_params(&self) -> Vec<(&'static str, ParamValue)> {
        match self {
            Self::FirstStage { endog_name } => {
                vec![("endog_name", ParamValue::Str(endog_name.clone()))]
            }
            Self::SecondStage => Vec::new(),
            Self::WuHausmanRegression => Vec::new(),
            Self::WithinRegression => Vec::new(),
            Self::VarianceComponentWithinRegression => Vec::new(),
            Self::OverallFTest => Vec::new(),
            Self::OverallWaldTest => Vec::new(),
            Self::BetweenRegressionEntity => Vec::new(),
            Self::BetweenRegressionTime => Vec::new(),
            Self::PooledRegression => Vec::new(),
            Self::QuasiDemeanedRegression => Vec::new(),
            Self::HausmanRegression => Vec::new(),
            Self::SelectionEquation => Vec::new(),
            Self::OutcomeEquation => Vec::new(),
            Self::PropensityScoreModel { cohort, time } => vec![
                ("cohort", ParamValue::Str(cohort.clone())),
                ("time", ParamValue::Str(time.clone())),
            ],
            Self::OutcomeRegression {
                group,
                cohort,
                time,
            } => vec![
                ("group", ParamValue::Str(group.clone())),
                ("cohort", ParamValue::Str(cohort.clone())),
                ("time", ParamValue::Str(time.clone())),
            ],
            Self::DiagnosticAuxiliaryRegression { test } => {
                vec![("test", ParamValue::Str(test.clone()))]
            }
        }
    }
}

/// 診断検定の識別子と、文に出す英語名の対照表。
pub const TEST_LABELS: &[(&str, &str)] = &[
    ("WHITE", "White test"),
    ("BREUSCH_PAGAN", "Breusch-Pagan test"),
    ("BREUSCH_GODFREY", "Breusch-Godfrey test"),
    ("JARQUE_BERA", "Jarque-Bera test"),
    ("RESET", "RESET test"),
    ("DURBIN_WATSON", "Durbin-Watson test"),
];

/// 診断検定の識別子（`WHITE`等）から、文に出す英語名（`White test`等）を引く。
#[must_use]
pub fn test_label(test: &str) -> Option<&'static str> {
    TEST_LABELS
        .iter()
        .find(|(id, _)| *id == test)
        .map(|(_, label)| *label)
}

/// `params`の値。
#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    StrList(Vec<String>),
    None,
}

impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

/// `i64`に収まらない値は`i64::MAX`に飽和する。
impl From<usize> for ParamValue {
    fn from(v: usize) -> Self {
        Self::Int(i64::try_from(v).unwrap_or(i64::MAX))
    }
}

impl From<i32> for ParamValue {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<u32> for ParamValue {
    fn from(v: u32) -> Self {
        Self::Int(i64::from(v))
    }
}

/// `i64`に収まらない値は`i64::MAX`に飽和する。
impl From<u64> for ParamValue {
    fn from(v: u64) -> Self {
        Self::Int(i64::try_from(v).unwrap_or(i64::MAX))
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<Option<f64>> for ParamValue {
    fn from(v: Option<f64>) -> Self {
        v.map_or(Self::None, Self::Float)
    }
}

impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_string())
    }
}

impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}

impl From<Vec<String>> for ParamValue {
    fn from(v: Vec<String>) -> Self {
        Self::StrList(v)
    }
}

impl From<Vec<&str>> for ParamValue {
    fn from(v: Vec<&str>) -> Self {
        Self::StrList(v.into_iter().map(str::to_string).collect())
    }
}

/// 1件のエラーの内容: `code`・`params`・（あれば）`stage`。文面は[`ErrorReport::message`]等でカタログから描画する。
///
/// `PartialEq`は`NaN`を含む`Float`の`params`で偽になる（`NaN != NaN`）ので、比較には文面か`code`を使うこと。
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorReport {
    code: ErrorCode,
    params: Vec<(&'static str, ParamValue)>,
    stage: Option<Stage>,
}

impl ErrorReport {
    /// `params`の無い`ErrorReport`を作る。`param`で値を足す。
    #[must_use]
    pub fn new(code: ErrorCode) -> Self {
        Self {
            code,
            params: Vec::new(),
            stage: None,
        }
    }

    /// `params`の1項目を足す。
    #[must_use]
    pub fn param(mut self, name: &'static str, value: impl Into<ParamValue>) -> Self {
        self.params.push((name, value.into()));
        self
    }

    /// `params`の1項目の値を置き換える（無ければ足す）。入れ子の回帰の中で、同じ`code`でも
    /// どの引数の列かが変わる場合（IVの第一段階では被説明変数が`x_endog`の列）に使う。
    #[must_use]
    pub fn set_param(mut self, name: &'static str, value: impl Into<ParamValue>) -> Self {
        let value = value.into();
        match self.params.iter_mut().find(|(n, _)| *n == name) {
            Some((_, v)) => *v = value,
            None => self.params.push((name, value)),
        }
        self
    }

    /// 入れ子の回帰の文脈を付ける。
    #[must_use]
    pub fn with_stage(mut self, stage: Stage) -> Self {
        self.stage = Some(stage);
        self
    }

    /// この`ErrorReport`の`code`。
    #[must_use]
    pub fn code(&self) -> ErrorCode {
        self.code
    }

    /// 例外のクラス（`code`の定義から決まる）。
    #[must_use]
    pub fn class(&self) -> ErrorClass {
        self.code.spec().class
    }

    /// 入れ子の回帰の文脈（あれば）。
    #[must_use]
    pub fn stage(&self) -> Option<&Stage> {
        self.stage.as_ref()
    }

    /// `message`（文脈句があれば先頭に付く）。`hint`は含まない。
    ///
    /// デバッグビルドでは`params`が定義と一致しない（綴り違い・不足・型違い）ことを`debug_assert`で検出する。
    #[must_use]
    pub fn message(&self) -> String {
        debug_assert!(self.validate().is_ok(), "{:?}", self.validate());
        let spec = self.code.spec();
        let body = self.render(spec.message, spec);
        match &self.stage {
            Some(s) => format!("{}{body}", self.render_stage_prefix(s)),
            None => body,
        }
    }

    /// `hint`。
    #[must_use]
    pub fn hint(&self) -> Option<String> {
        debug_assert!(self.validate().is_ok(), "{:?}", self.validate());
        let spec = self.code.spec();
        spec.hint.map(|h| self.render(h, spec))
    }

    /// `message`と`hint`を空白1つでつないだ全文（Pythonの`str(e)`）。
    #[must_use]
    pub fn full_text(&self) -> String {
        match self.hint() {
            Some(h) => format!("{} {h}", self.message()),
            None => self.message(),
        }
    }

    /// Pythonに渡す`params`。`code`の定義の並び→`stage`→`stage`の補助値の順。
    #[must_use]
    pub fn all_params(&self) -> Vec<(String, ParamValue)> {
        let spec = self.code.spec();
        let mut out = Vec::new();
        for p in spec.params {
            if let Some((_, v)) = self.params.iter().find(|(n, _)| *n == p.name) {
                out.push((p.name.to_string(), v.clone()));
            }
        }
        if let Some(s) = &self.stage {
            out.push(("stage".to_string(), ParamValue::Str(s.as_str().to_string())));
            for (n, v) in s.aux_params() {
                out.push((n.to_string(), v));
            }
        }
        out
    }

    /// `params`が`code`の定義と一致するか（キー集合・重複・型・診断検定の識別子・`stage`の可否）を検査する。
    ///
    /// # Errors
    /// 不一致の内容を文字列で返す。
    pub fn validate(&self) -> Result<(), String> {
        let spec = self.code.spec();
        let code = self.code.as_str();
        for p in spec.params {
            let mut found = self.params.iter().filter(|(n, _)| *n == p.name);
            let Some((_, v)) = found.next() else {
                return Err(format!("{code}: missing param {}", p.name));
            };
            if found.next().is_some() {
                return Err(format!("{code}: param {} is given more than once", p.name));
            }
            if !value_matches(p.ty, v) {
                return Err(format!(
                    "{code}: param {} has the wrong type ({v:?} for {:?})",
                    p.name, p.ty
                ));
            }
            if p.name == "test"
                && let ParamValue::Str(t) = v
                && test_label(t).is_none()
            {
                return Err(format!("{code}: unknown test {t:?}"));
            }
        }
        for (n, _) in &self.params {
            if !spec.params.iter().any(|p| p.name == *n) {
                return Err(format!("{code}: unexpected param {n}"));
            }
        }
        if let Some(s) = &self.stage {
            if !spec.stage_allowed {
                return Err(format!("{code}: stage not allowed"));
            }
            for (n, v) in s.aux_params() {
                if n == "test"
                    && let ParamValue::Str(t) = &v
                    && test_label(t).is_none()
                {
                    return Err(format!("{code}: unknown test {t:?} in stage"));
                }
            }
        }
        Ok(())
    }

    fn render_stage_prefix(&self, s: &Stage) -> String {
        let aux = s.aux_params();
        render_template(s.prefix(), &|name| {
            if name == "test_label" {
                let (_, v) = aux.iter().find(|(n, _)| *n == "test")?;
                return match v {
                    ParamValue::Str(t) => test_label(t).map(str::to_string),
                    _ => None,
                };
            }
            let (_, v) = aux.iter().find(|(n, _)| *n == name)?;
            Some(format_value(v, None))
        })
    }

    fn render(&self, template: &str, spec: &ErrorSpec) -> String {
        render_template(template, &|name| {
            if name == "test_label" {
                let (_, v) = self.params.iter().find(|(n, _)| *n == "test")?;
                return match v {
                    ParamValue::Str(t) => test_label(t).map(str::to_string),
                    _ => None,
                };
            }
            let (_, v) = self.params.iter().find(|(n, _)| *n == name)?;
            let ty = spec.params.iter().find(|p| p.name == name).map(|p| p.ty);
            Some(format_value(v, ty))
        })
    }
}

fn value_matches(ty: ParamType, v: &ParamValue) -> bool {
    matches!(
        (ty, v),
        (ParamType::Int, ParamValue::Int(_))
            | (ParamType::Float, ParamValue::Float(_))
            | (
                ParamType::FloatOrNone,
                ParamValue::Float(_) | ParamValue::None
            )
            | (ParamType::Str, ParamValue::Str(_))
            | (
                ParamType::StrList | ParamType::ColumnList,
                ParamValue::StrList(_)
            )
            | (ParamType::Bool, ParamValue::Bool(_))
    )
}

/// 非有限の`f64`の表記（`"nan"`・`"inf"`・`"-inf"`）。有限なら`None`。
///
/// `params`はJSONにできることを契約にしている（`NaN`は`json.dumps`が不正なJSONにする）ので、
/// `engine_pybind`は非有限の`Float`をこの文字列で`params`に入れ、文に埋め込む表記も同じにする。
#[must_use]
pub fn non_finite_label(value: f64) -> Option<&'static str> {
    if value.is_nan() {
        Some("nan")
    } else if value == f64::INFINITY {
        Some("inf")
    } else if value == f64::NEG_INFINITY {
        Some("-inf")
    } else {
        None
    }
}

/// 値を文に埋め込む表記にする。`Float`はRustの`{:?}`（`1.0`は`1.0`）、非有限は[`non_finite_label`]（`nan`・`inf`・`-inf`）、`None`は`None`、
/// `Bool`は`True`/`False`、リストは各要素を引用符で囲み`, `でつなぐ（`ColumnList`は単一引用符、他は二重引用符）。
fn format_value(v: &ParamValue, ty: Option<ParamType>) -> String {
    match v {
        ParamValue::Int(i) => i.to_string(),
        ParamValue::Float(f) => {
            non_finite_label(*f).map_or_else(|| format!("{f:?}"), str::to_string)
        }
        ParamValue::Str(s) => s.clone(),
        ParamValue::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        ParamValue::None => "None".to_string(),
        ParamValue::StrList(items) => {
            let quote = if ty == Some(ParamType::ColumnList) {
                '\''
            } else {
                '"'
            };
            let mut out = String::new();
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{quote}{item}{quote}");
            }
            out
        }
    }
}

/// `{name}`だけを置換する。`lookup`が`None`を返す名前は`{name}`のまま残す（検査テストが検出する）。
fn render_template(template: &str, lookup: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(template.len() + 32);
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        match after.find('}') {
            Some(end)
                if after[..end]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
                    && end > 0 =>
            {
                let name = &after[..end];
                match lookup(name) {
                    Some(v) => out.push_str(&v),
                    None => {
                        out.push('{');
                        out.push_str(name);
                        out.push('}');
                    }
                }
                rest = &after[end + 1..];
            }
            _ => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// カタログの本体。[`ErrorCode`]と同じ並び（`CATALOG[code as usize].code == code`をテストが検査する）。
pub static CATALOG: &[ErrorSpec] = &[
    ErrorSpec {
        code: ErrorCode::ColumnNotFound,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) does not exist in {data_argument}."#,
        hint: Some(r#"Check the spelling against {data_argument}.columns."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnContainsNull,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} contains {count} missing value(s) (null), and missing values are never dropped automatically."#,
        hint: Some(
            r#"Check why column '{column}' has missing values, then handle them, for example by removing the rows or imputing the values."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnNullOnSelectedRows,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "selected",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} contains {count} missing value(s) (null) on rows that column '{selected}' marks as selected."#,
        hint: Some(
            r#"Check why column '{column}' has missing values, then handle those rows, for example by filling in or removing them."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnNotNullOnUnselectedRows,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "selected",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {count} value(s) that are not null on rows that column '{selected}' marks as not selected, the first at row {row} (0-based)."#,
        hint: Some(
            r#"Set those values to null, for example with fill_nan(None) when they are NaN."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnNonFinite,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} contains {count} non-finite value(s), the first being {value} at row {row} (0-based), and non-finite values are never dropped automatically."#,
        hint: Some(
            r#"Check how column '{column}' got NaN or infinite values, then handle them, for example by removing or replacing them."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnMagnitudeOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "lower",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has a largest absolute value of {value}, outside the supported range from {lower} to {upper}, so the squares of its values overflow or underflow."#,
        hint: Some(r#"Rescale the column, for example by changing its unit, to fit the range."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnBlankLabel,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} contains {count} empty or whitespace-only label(s), the first at row {row} (0-based), and blank labels are never treated as missing automatically."#,
        hint: Some(r#"Remove the rows with blank labels, or correct the labels first."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnUnsupportedDtype,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "dtype",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "allowed",
                ty: ParamType::StrList,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has dtype {dtype}, which cannot be used for {argument}."#,
        hint: Some(
            r#"Use a column with one of these dtypes: {allowed}, or cast the column first."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnTimezoneNotSupported,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "time_zone",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} is a Datetime with time zone '{time_zone}', which cannot be used for {argument}."#,
        hint: Some(
            r#"Remove the time zone first, for example with .dt.replace_time_zone(None) after converting to the zone you want to keep."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnValuesTied,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "first_row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "second_row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has the same value at rows {first_row} and {second_row} (0-based), so the observations cannot be put in time order."#,
        hint: Some(
            r#"Make the values distinct, or add an index column such as df.with_row_index("t") if the rows are already in time order."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RoleEmpty,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "argument",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"{argument} must contain at least one column name."#,
        hint: Some(r#"Pass a non-empty list, for example {argument}=["x1"]."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RoleDuplicateColumn,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' is listed more than once in {argument}."#,
        hint: Some(r#"List each column once."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RoleColumnOverlap,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "other_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' is used both as {argument} and as {other_argument}."#,
        hint: Some(
            r#"Use a different column for each role, or remove the column from one of them."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InterceptNameCollision,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "argument",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"{argument} contains a column named "const", which collides with the intercept that is added automatically."#,
        hint: Some(
            r#"Rename the column, or set include_intercept=False if it already is your constant."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TobitSigmaNameCollision,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"x contains a column named "sigma", which collides with the error standard deviation that the result reports as "sigma"."#,
        hint: Some(r#"Rename the column."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::EffectsNameCollision,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"{argument} contains a column named "{column}", which collides with the value column of the tables that the result reports for each level."#,
        hint: Some(r#"Rename the column."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::AugmentColumnExists,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "column",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The data already has a column named '{column}', and augment() would overwrite it."#,
        hint: Some(r#"Rename or drop that column before calling augment()."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OptionUnknownValue,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "allowed",
                ty: ParamType::StrList,
                in_text: true,
            },
        ],
        message: r#"Unknown value "{value}" for {option}."#,
        hint: Some(r#"Use one of: {allowed}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OptionUnused,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "condition",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"{option} is only used when {condition}, so it would be silently ignored."#,
        hint: Some(r#"Set {condition}, or remove {option}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::KappaRequired,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"estimator="kclass" requires the kappa option."#,
        hint: Some(r#"Pass kappa, or use estimator="liml" to estimate it from the data."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::KappaOutOfRange,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"kappa must be a non-negative finite number, got {value}."#,
        hint: Some(
            r#"Pass 0 for the OLS coefficients, 1 for the 2SLS estimator, or a value near 1."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::FullerAlphaNotPositiveFinite,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"fuller_alpha must be a positive finite number, got {value}."#,
        hint: Some(r#"Omit fuller_alpha for plain LIML, or pass a value such as 1 or 4."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::FullerAlphaTooLargeForData,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"fuller_alpha={value} makes kappa negative for this data; fuller_alpha can be at most {upper}."#,
        hint: Some(r#"Pass a smaller fuller_alpha, or omit it for plain LIML."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::KappaTooLargeForData,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "kappa",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"The k-class matrix is not positive definite at kappa={kappa}, so the estimator is not computed for this data."#,
        hint: Some(r#"Use a smaller kappa."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::HacTimeRequired,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "setting",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"{setting}="hac" requires the hac_time option, the column that gives the time order of the observations; the row order of the data is never assumed to be the time order."#,
        hint: Some(
            r#"Pass hac_time, using an index column such as df.with_row_index("t") if the rows are already in time order."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DkTimeRequired,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"cov_type="dk" requires the dk_time option, the column that defines the time periods of the Driscoll-Kraay estimator; it is not taken from the columns in effects."#,
        hint: Some(r#"Pass dk_time explicitly."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ClusterRequired,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "setting",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "example",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"{setting}="cluster" requires the cluster option, the column that identifies the clusters."#,
        hint: Some(r#"Pass the column name, for example cluster="{example}"."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::NullModelRequired,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"x is empty, and a model without regressors is fitted only with null_model=True."#,
        hint: Some(r#"Pass a non-empty list, for example x=["x1"], or set null_model=True."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ConfidenceLevelOutOfRange,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"confidence_level must be strictly between 0 and 1, got {value}."#,
        hint: Some(r#"Use a value such as 0.95."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::AlphaOutOfRange,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"alpha must be strictly between 0 and 1, got {value}."#,
        hint: Some(r#"Use a value such as 0.05."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::EffectiveFEndogenousCount,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "n_endog",
            ty: ParamType::Int,
            in_text: true,
        }],
        message: r#"The effective F statistic is defined for one endogenous variable, but the model has {n_endog}."#,
        hint: Some(
            r#"Use cragg_donald() or kleibergen_paap(), which allow several endogenous variables."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WeakInstrumentStatisticUndefined,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "statistic",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The {statistic} statistic is undefined for these data: a matrix it needs is singular (collinear instruments, a first stage that fits perfectly, an observation with leverage one, or too few clusters)."#,
        hint: Some(
            r#"Check the instruments for collinearity and the covariance settings (cov_type, cluster, hac_bandwidth, hac_time)."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticNothingToTest,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"The C statistic needs at least one endogenous variable or instrument to test, but none was given."#,
        hint: Some(
            r#"Pass the endogenous variables or the instruments whose exogeneity you want to test."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticTooManyTestedInstruments,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_tested",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_instruments",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_endog",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Testing {n_tested} of the {n_instruments} excluded instruments leaves fewer than the {n_endog} needed to identify the {n_endog} endogenous variable(s) (order condition)."#,
        hint: Some(r#"Remove some instruments from the test, or add instruments to the model."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticUnknownVariable,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "name",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "role",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"'{name}' (given as {argument}) is not in {role} of this model."#,
        hint: Some(r#"Use a name from {role}, as passed to the model."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticUndefined,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"The C statistic is undefined for these data: a matrix it needs is singular (collinear instruments, a perfect fit, or too few clusters or observations for the covariance of the moment conditions)."#,
        hint: Some(
            r#"Check the instruments for collinearity and the covariance options (cov_type, gmm_weight_type, cluster)."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticCovTypeNotSupported,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "cov_type",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "allowed",
                ty: ParamType::StrList,
                in_text: true,
            },
        ],
        message: r#"The C statistic of a model fitted with estimator="2sls" takes its weight matrix from cov_type, and cov_type="{cov_type}" has no weight matrix."#,
        hint: Some(r#"Use one of these cov_type values: {allowed}, or fit with estimator="gmm"."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CStatisticWeightNotSupported,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"The C statistic is not available for a model fitted with a weight column, because its weight matrix is not defined for weighted data."#,
        hint: Some(r#"Omit the weight option when fitting the model to compute the C statistic."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PredictionIntervalCovTypeNotClassical,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "cov_type",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"A prediction interval adds the error variance of a new observation, which assumes errors with a constant variance, but the model was fitted with cov_type="{cov_type}"."#,
        hint: Some(r#"Use interval="confidence", or fit the model with cov_type="classical"."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WindmeijerCovTypeMismatch,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "cov_type",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "weight_type",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "allowed",
                ty: ParamType::StrList,
                in_text: true,
            },
        ],
        message: r#"The Windmeijer correction applies to the covariance that matches the weight matrix, and cov_type="{cov_type}" does not match gmm_weight_type="{weight_type}"."#,
        hint: Some(r#"Use one of these cov_type values: {allowed}, or set windmeijer to False."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ToleranceNotPositiveFinite,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"{option} must be a positive finite number, got {value}."#,
        hint: Some(r#"Omit the option to use the default, or pass a small positive number."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::MaxIterOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"max_iter must be an integer from {min} to {max}, got {value}."#,
        hint: Some(r#"Pass a value from {min} to {max}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::GmmMaxIterOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"gmm_max_iter must be an integer from {min} to {max} (the initial estimate counts as one iteration), got {value}."#,
        hint: Some(
            r#"Pass a value from {min} to {max}, or use gmm_type="two_step" for a two-step estimate without iteration."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::HacBandwidthOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"hac_bandwidth must be from 0 to {max}, one less than the number of observations ({n_obs}), got {value}."#,
        hint: Some(r#"Pass a value from 0 to {max}, or omit hac_bandwidth to use the default."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::HacBandwidthNotInteger,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"hac_bandwidth must be a whole number unless hac_kernel is "qs", got {value}."#,
        hint: Some(r#"Pass a whole number, or omit hac_bandwidth to use the default."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::HacQsBandwidthTooLarge,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_coefficients",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_bandwidth",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"hac_bandwidth {value} is too large for the "qs" kernel with {n_obs} observations and {n_coefficients} coefficient(s) or moment condition(s): the HAC covariance would be close to singular."#,
        hint: Some(
            r#"Pass a hac_bandwidth below {max_bandwidth}, or use the "bartlett" or "parzen" kernel."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::DkBandwidthOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "n_periods",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"dk_bandwidth must be from 0 to {max}, one less than the number of unique time periods in dk_time ({n_periods}), got {value}."#,
        hint: Some(r#"Pass a value from 0 to {max}, or omit dk_bandwidth to use the default."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DkBandwidthNotInteger,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"dk_bandwidth must be a whole number unless dk_kernel is "qs", got {value}."#,
        hint: Some(r#"Pass a whole number, or omit dk_bandwidth to use the default."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DkQsBandwidthTooLarge,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "n_periods",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_coefficients",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_bandwidth",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"dk_bandwidth {value} is too large for the "qs" kernel with {n_periods} time periods and {n_coefficients} slope coefficient(s): the Driscoll-Kraay covariance would be close to singular."#,
        hint: Some(
            r#"Pass a dk_bandwidth below {max_bandwidth}, or use the "bartlett" or "parzen" kernel."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::NlagsNotPositive,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Int,
            in_text: true,
        }],
        message: r#"nlags must be a positive integer, got {value}."#,
        hint: Some(r#"Pass nlags of 1 or more."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ResetPowersInvalid,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"powers must be a non-empty list of distinct integers, each 2 or more, got {value}."#,
        hint: Some(r#"Pass distinct integers of 2 or more, for example powers=(2, 3)."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CovTypeNotAvailableForModel,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "value",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "model",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "allowed",
                ty: ParamType::StrList,
                in_text: true,
            },
        ],
        message: r#"cov_type="{value}" is not available for {model}."#,
        hint: Some(r#"Use one of: {allowed}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InsufficientObservations,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_params",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_obs",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Not enough observations: {n_obs} observation(s) for {n_params} parameter(s); at least {min_obs} are needed."#,
        hint: Some(r#"Add observations or remove regressors."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::ClusterCountTooSmall,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "setting",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"{setting}="cluster" needs at least {min_clusters} clusters, but the cluster column has {n_clusters}."#,
        hint: Some(
            r#"Use a cluster column with more distinct values, or set a different {setting}."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::ClusterCountNotAboveSlopes,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "setting",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_slopes",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"{setting}="cluster" needs more clusters than slope coefficients: with {n_clusters} clusters for {n_slopes} slope coefficient(s), the cluster covariance of the slopes can be singular. At least {min_clusters} clusters are needed."#,
        hint: Some(
            r#"Use a cluster column with more distinct values, remove regressors, or set a different {setting}."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::DesignMatrixSingular,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "columns",
            ty: ParamType::ColumnList,
            in_text: true,
        }],
        message: r#"The design matrix is singular: the columns {columns} are perfectly collinear."#,
        hint: Some(
            r#"Remove or combine the collinear columns, for example duplicated columns or a constant column together with the intercept."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::MatrixNearSingular,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "matrix",
            ty: ParamType::Str,
            in_text: false,
        }],
        message: r#"A matrix needed to compute the estimates or their covariance is numerically singular."#,
        hint: Some(
            r#"Remove or combine nearly collinear regressors, or rescale the variables so that they are on similar scales."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::PerfectFit,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"The model fits the data perfectly: the residuals are zero up to rounding, so standard errors and test statistics are not defined."#,
        hint: Some(r#"Check that the outcome is not an exact function of the regressors."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::UnitLeverageObservation,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_affected",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "first_row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"cov_type="hc2" and "hc3" are not defined: {n_affected} observation(s) have leverage 1 up to rounding, the first at row {first_row} (0-based), so the model fits them exactly."#,
        hint: Some(
            r#"Check for a regressor or instrument that takes a distinct value in only one observation, or set a different cov_type."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::UnitLeverageSlopeCovariance,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_affected",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "first_row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"A combination of the slope coefficients has a covariance of zero: {n_affected} observation(s) have leverage 1 up to rounding, the first at row {first_row} (0-based), so the model fits them exactly."#,
        hint: Some(
            r#"Remove a regressor or instrument that takes a distinct value in only one observation, or set cov_type="classical"."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::NotConverged,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_iter",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "iter_option",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The optimizer did not converge after {n_iter} iteration(s)."#,
        hint: Some(
            r#"Increase {iter_option}, or pass raise_on_non_convergence=False to receive the last iteration (check converged before using it)."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::AbsorptionNotConverged,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_sweeps",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "relative_change",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"Removing the fixed effects did not converge after {n_sweeps} pass(es); the last pass still changed the data by {relative_change} relative to its scale."#,
        hint: Some(r#"Increase tol, or max_iter if it is below its maximum."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::LineSearchFailed,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "n_evaluations",
            ty: ParamType::Int,
            in_text: false,
        }],
        message: r#"The optimizer's line search did not converge."#,
        hint: Some(r#"Try a different solver, or rescale the regressors."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::SeparationDetected,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"The outcome is perfectly predicted by some combination of the regressors (complete or quasi-complete separation), so no finite maximum likelihood estimate exists."#,
        hint: Some(
            r#"Remove or combine the offending regressors, or add observations that break the separation."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::CensoringSeparationDetected,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"Whether an observation is censored is perfectly predicted by some combination of the regressors (quasi-complete separation), so no finite maximum likelihood estimate exists."#,
        hint: Some(
            r#"Remove or combine the offending regressors, or add observations that break the separation."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::LikelihoodUnbounded,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"The likelihood is unbounded: the uncensored observations can be fitted exactly, consistently with the censored ones, so sigma would shrink to zero and no finite maximum likelihood estimate exists."#,
        hint: Some(
            r#"Add uncensored observations that the regressors cannot fit exactly, or remove regressors."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::SelectionCorrelationAtBound,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "rho",
            ty: ParamType::Float,
            in_text: false,
        }],
        message: r#"The correlation between the errors of the selection and outcome equations reached -1 or 1 during the optimization, so no estimate is returned."#,
        hint: Some(
            r#"Use estimator="two_step", try another solver, or change the regressors of the two equations."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::SeparationCheckFailed,
        class: ErrorClass::Computation,
        params: &[],
        message: r#"The check for separation in the data could not be completed."#,
        hint: Some(
            r#"Rescale the regressors so that they are on similar scales, or remove nearly collinear regressors."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::UncensoredIntervalTooNarrow,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "lower",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "sigma",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"The uncensored interval [{lower}, {upper}] is narrower than 1% of the estimated sigma ({sigma}), so the expected value among uncensored observations cannot be computed reliably."#,
        hint: Some(r#"Use another target."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InternalError,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "detail",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"An internal error occurred: {detail}. This should not happen."#,
        hint: Some(r#"Report it as a bug, with the data or a minimal example that reproduces it."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WeightNotPositive,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"The weight at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be positive, got {value}."#,
        hint: Some(r#"Drop or correct the rows with zero or negative weights."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InsufficientObservationsForDiagnostic,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "test",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_params",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_obs",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The {test_label} needs at least {min_obs} observations for its auxiliary regression ({n_params} coefficient(s)), but there are {n_obs}."#,
        hint: Some(r#"Add observations, or reduce the number of variables or lags."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DiagnosticVariablesConstant,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "test",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The {test_label} cannot be computed: all of its variables are constant."#,
        hint: Some(r#"Use variables that vary across observations."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DiagnosticVariableDegenerate,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "test",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The {test_label} cannot be computed: values in the auxiliary regression are too large or too small to scale."#,
        hint: Some(r#"Rescale the variables so that they are on similar scales."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DiagnosticStatisticUndefined,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "test",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The {test_label} statistic is undefined: the residuals or the auxiliary regression are degenerate (zero or constant residuals, a perfect fit or non-finite values)."#,
        hint: Some(
            r#"Check the model for a perfect fit, constant residuals or non-finite values."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BreuschGodfreyMatrixTooLarge,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_columns",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The auxiliary regression matrix of the Breusch-Godfrey test ({n_obs} rows by {n_columns} columns) is too large to allocate."#,
        hint: Some(r#"Use a smaller nlags."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DurbinWatsonMatrixTooLarge,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "n_obs",
            ty: ParamType::Int,
            in_text: true,
        }],
        message: r#"The matrices of the exact Durbin-Watson test ({n_obs} rows by {n_obs} columns) are too large to allocate."#,
        hint: Some(r#"Use method normal."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PickleFormatMismatch,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "object",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The pickled {object} was written by an incompatible version of econometricsmodels and cannot be restored."#,
        hint: Some(
            r#"Use the version of econometricsmodels that wrote the pickle, or create the object again."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeConstant,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The outcome in column '{column}' (given as {argument}) in {data_argument} has the same value in every row up to rounding, so a model with an intercept, or an ordered or multinomial model, has nothing to explain."#,
        hint: Some(r#"Use an outcome that varies across observations."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeNotBinary,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be 0 or 1, got {value}."#,
        hint: Some(
            r#"Code the outcome as 0 and 1, for example by casting a boolean column to an integer."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::SelectionIndicatorConstant,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The selection indicator in column '{column}' (given as {argument}) in {data_argument} has the same value in every row, so there is no selection to model."#,
        hint: Some(r#"Use data that contain both selected (1) and unselected (0) rows."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ExclusionRestrictionMissing,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "other_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"{argument} has no column that is not also in {other_argument}, so there is no exclusion restriction."#,
        hint: Some(
            r#"Add to {argument} a variable that affects selection but does not belong in {other_argument}."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CensoringBoundsMissing,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"Both censoring bounds are None."#,
        hint: Some(r#"Set lower, upper, or both."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CensoringBoundsNotOrdered,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "lower",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"lower ({lower}) must be less than upper ({upper})."#,
        hint: Some(r#"Swap or correct the bounds."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CensoringBoundNotFinite,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "lower",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
        ],
        message: r#"The censoring bounds must be finite numbers or None, got lower={lower}, upper={upper}."#,
        hint: Some(r#"Pass finite numbers, or None for a side that is not censored."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeOutsideCensoringBounds,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "lower",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
        ],
        message: r#"The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} is {value}, outside the censoring bounds (lower={lower}, upper={upper})."#,
        hint: Some(
            r#"Correct the outcome, or set lower and upper to the actual censoring points."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::NoUncensoredObservations,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "lower",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
            ParamSpec {
                name: "upper",
                ty: ParamType::FloatOrNone,
                in_text: true,
            },
        ],
        message: r#"No observation lies strictly between the censoring bounds (lower={lower}, upper={upper}), so the model cannot be identified."#,
        hint: Some(r#"Check the bounds: at least one y must be strictly between them."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeNotInteger,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"The outcome at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be a whole number small enough to code a category exactly, got {value}."#,
        hint: Some(r#"Code the outcome as integers, one per category, for example 0, 1 and 2."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeCategoryCountOutOfRange,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_categories",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_categories",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_categories",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {n_categories} categories (distinct values), but this model needs from {min_categories} to {max_categories}."#,
        hint: Some(
            r#"Use Logit or Probit if the outcome has only 2 categories, or combine categories so that at most {max_categories} remain."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeCategoriesNotConsecutive,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "missing",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "lowest",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "highest",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The categories in column '{column}' (given as {argument}) in {data_argument} must be consecutive integers from {lowest} to {highest}, but {missing}, the smallest missing code, does not occur."#,
        hint: Some(
            r#"Code the outcome as consecutive integers, for example by replacing each value with its rank among the distinct values."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CutpointNameCollision,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has the same name as a cutpoint; cutpoints are named after the 2 categories they separate, for example 1|2."#,
        hint: Some(r#"Rename the column."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RegressorConstantWithCutpoints,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "columns",
                ty: ParamType::ColumnList,
                in_text: true,
            },
        ],
        message: r#"These columns of {argument} in {data_argument} have the same value in every row up to rounding: {columns}. Their coefficients cannot be told apart from a shift of the cutpoints, which take the place of an intercept."#,
        hint: Some(r#"Remove these columns from {argument}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BaseCategoryNotInOutcome,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "base_category",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "lowest",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "highest",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"base_category is {base_category}, which does not occur in column '{column}' (given as {argument}) in {data_argument}; its categories are the integers from {lowest} to {highest}."#,
        hint: Some(
            r#"Set base_category to a code that occurs in the outcome, or leave it as None to use the smallest code."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InsufficientInstruments,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_instruments",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_endog",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The model has {n_endog} endogenous regressor(s) but only {n_instruments} instrument(s); it needs at least as many instruments as endogenous regressors (order condition)."#,
        hint: Some(r#"Add instruments, or reduce the number of endogenous regressors."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InsufficientObservationsForFirstStage,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_params",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_obs",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The first stage needs more observations than its {n_params} coefficient(s) (instruments, exogenous regressors and the intercept): {n_obs} observation(s), at least {min_obs} needed."#,
        hint: Some(r#"Add observations, or remove instruments or exogenous regressors."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::GmmWeightClusterCountTooSmall,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_instruments",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"gmm_weight_type="cluster" needs at least {min_clusters} clusters for {n_instruments} instrument(s) (including exogenous regressors), but the cluster column has {n_clusters}."#,
        hint: Some(
            r#"Use a cluster column with more distinct values, or set a different gmm_weight_type."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::InsufficientDegreesOfFreedom,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_params",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_effects",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_obs",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Not enough observations for the panel model: {n_obs} observation(s), but {n_params} coefficient(s) and {n_effects} fixed-effect parameter(s) (the groups of every column in effects, less one for each column after the first) must be estimated; at least {min_obs} are needed."#,
        hint: Some(r#"Add observations, or remove regressors."#),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::SingletonGroup,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "group",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_dropped_rows",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The group '{group}' of column '{column}' (given as {argument}) in {data_argument} has only one observation, and singleton groups are not dropped automatically; removing them repeatedly would drop {n_dropped_rows} row(s)."#,
        hint: Some(
            r#"Remove its rows from the input, and repeat while removing rows leaves new singleton groups."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::EffectGroupsTooFew,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has only 1 distinct value, so the variance of its effect cannot be estimated."#,
        hint: Some(
            r#"Use data with at least 2 distinct values in column '{column}', or use a different column in {argument}."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::EffectGroupsNotAboveCoefficients,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_groups",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {n_groups} distinct value(s), too few for the between regression, which needs more distinct values than coefficients."#,
        hint: Some(
            r#"Use data with more distinct values in column '{column}', or remove regressors."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::EffectsTooMany,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "model",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_columns",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_columns",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"{model} supports at most {max_columns} columns in effects, but {n_columns} were given."#,
        hint: Some(r#"Pass at most {max_columns} columns in effects."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TwoWayRandomEffectsDimensionTooLarge,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_levels",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_levels",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {n_levels} levels, but two-way random effects on an unbalanced panel support at most {max_levels} in the smaller effect."#,
        hint: Some(r#"Pass a single column in effects, or reduce the levels of that column."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TwoWayTransformSingular,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "variance_ratio",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"The two-way GLS transformation cannot be computed: an estimated effect variance is {variance_ratio} times the idiosyncratic variance, too large for double precision."#,
        hint: Some(
            r#"Check whether the outcome is almost entirely determined by the effects, or estimate fixed effects instead."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::LeverageDimensionTooLarge,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_levels",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "max_levels",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The HC2 and HC3 covariances need a dense matrix over the levels of all effects except the largest, which have {n_levels} levels in total, but at most {max_levels} are supported."#,
        hint: Some(
            r#"Use another cov_type, or reduce the number of levels of the effects other than the largest."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RegressorConstant,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "columns",
                ty: ParamType::ColumnList,
                in_text: true,
            },
        ],
        message: r#"These columns of {argument} in {data_argument} have the same value in every row up to rounding, so they are collinear with the fixed effects: {columns}."#,
        hint: Some(r#"Remove these columns from {argument}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RegressorNoWithinVariation,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "columns",
                ty: ParamType::ColumnList,
                in_text: true,
            },
        ],
        message: r#"These columns of {argument} in {data_argument} have no variation left after the within transformation, because each is time-invariant or collinear with the fixed effects: {columns}. Fixed effects absorb time-invariant variables, and Hausman-Taylor estimation is not available."#,
        hint: Some(r#"Remove these columns from {argument}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::OutcomeConstantWithinEntity,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The outcome in column '{column}' (given as {argument}) in {data_argument} has no variation left after the fixed effects are removed: it is constant within every entity, or fully explained by the effects together."#,
        hint: Some(r#"Use an outcome that varies within entities."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DkPeriodsTooFew,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_periods",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_periods",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"cov_type="dk" needs at least {min_periods} unique time periods in dk_time, but there are {n_periods}."#,
        hint: Some(
            r#"Use a dk_time column with more distinct periods, or set a different cov_type."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::DkPeriodsNotAboveCoefficients,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "n_periods",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_coefficients",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_periods",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"cov_type="dk" needs more time periods than slope coefficients: with {n_periods} periods for {n_coefficients} slope coefficient(s), the Driscoll-Kraay covariance of the slopes can be singular. At least {min_periods} periods are needed."#,
        hint: Some(
            r#"Use a dk_time column with more distinct periods, remove regressors, or set a different cov_type."#,
        ),
        stage_allowed: true,
    },
    ErrorSpec {
        code: ErrorCode::DkTwoPeriodsDegenerate,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"With 2 time periods, every entity (and with two-way effects every period) is observed exactly once in each, so the within transformation cancels the two per-period scores and the Driscoll-Kraay covariance is zero."#,
        hint: Some(r#"Use more time periods or another cov_type."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ClusterTwoGroupsDegenerate,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"With 2 clusters, every entity (and with two-way effects every period) is observed exactly once in each, so the within transformation cancels the two cluster scores and the cluster-robust covariance is zero."#,
        hint: Some(r#"Use more clusters or another cov_type."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::AmemiyaRequiresWithinVariation,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "columns",
                ty: ParamType::ColumnList,
                in_text: true,
            },
        ],
        message: r#"variance_method="amemiya" needs every regressor to vary within the effects, but these columns of {argument} in {data_argument} do not: {columns}."#,
        hint: Some(
            r#"Use variance_method="swamy_arora" or "wallace_hussain", which accept such regressors."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::NonPositiveIdiosyncraticVariance,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "sigma2_eps",
                ty: ParamType::Float,
                in_text: true,
            },
            ParamSpec {
                name: "variance_method",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The estimated idiosyncratic variance is not positive ({sigma2_eps}) with variance_method="{variance_method}", so the random-effects weights are undefined."#,
        hint: Some(r#"Try a different variance_method."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::VarianceComponentsMomentsSingular,
        class: ErrorClass::Computation,
        params: &[ParamSpec {
            name: "variance_method",
            ty: ParamType::Str,
            in_text: true,
        }],
        message: r#"The moment equations that estimate the variance components are singular with variance_method="{variance_method}"."#,
        hint: Some(
            r#"Check the effects columns, for example whether two of them define the same groups."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TreatmentIndicatorNotBinary,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"The treatment indicator at row {row} (0-based) of column '{column}' (given as {argument}) in {data_argument} must be 0 or 1, got {value}."#,
        hint: Some(
            r#"Code the treatment indicator as 0 and 1, for example by casting a boolean column to an integer."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TreatedGroupEmpty,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} marks no observation as treated, so there is no treatment effect to estimate."#,
        hint: Some(r#"Use data that contain treated observations."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::ColumnVariesWithinEntity,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} must have one value within each entity, but the value changes at row {row} (0-based)."#,
        hint: Some(r#"Make column '{column}' constant within each entity."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TreatmentTimeAfterLastPeriod,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "selected",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {count} value(s) after the last time period in the data, the first at row {row} (0-based)."#,
        hint: Some(
            r#"Set column '{selected}' to 0 and leave column '{column}' missing for observations not treated within the data."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TimeDuplicatedWithinEntity,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} repeats a time period within an entity at row {row} (0-based)."#,
        hint: Some(r#"Remove rows until each entity has one row per time period."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TreatedObservationsWithoutBasePeriod,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "count",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "row",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "anticipation",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has {count} treated observation(s) that start treatment too early, the first at row {row} (0-based): no time period comes before the treatment and its {anticipation} anticipation period(s)."#,
        hint: Some(r#"Remove those rows."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::NeverTreatedGroupEmpty,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} marks every observation as treated, so there are no never treated observations to use as controls with control_group="never_treated"."#,
        hint: Some(r#"Add observations that are never treated to the data."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PostTreatmentEffectsNotEstimable,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"No group in column '{column}' (given as {argument}) in {data_argument} has a time period after the start of treatment in which it can be compared with controls, so no treatment effect can be estimated."#,
        hint: Some(
            r#"Use data in which a treated group and controls are both observed before and after the treatment starts."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PreTrendPeriodsEmpty,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"The pre-trend test has nothing to test: no treated group can be compared with controls in a time period before its base period."#,
        hint: Some(
            r#"Use data with more time periods before the treatment starts, or set a smaller anticipation."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PreTrendCoefficientsAllExcluded,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "relative_times",
                ty: ParamType::StrList,
                in_text: true,
            },
            ParamSpec {
                name: "mixed_relative_times",
                ty: ParamType::StrList,
                in_text: false,
            },
            ParamSpec {
                name: "zero_std_error_relative_times",
                ty: ParamType::StrList,
                in_text: false,
            },
        ],
        message: r#"Every pre-treatment coefficient of the event study was left out of the pre-trend test: each of relative time(s) {relative_times} either averages anticipation periods or has a standard error of zero."#,
        hint: Some(r#"Check these relative times in event_study."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PreTrendCovarianceSingular,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "n_coefficients",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_units",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The covariance matrix of the pre-trend test is singular for {n_coefficients} coefficient(s) with {n_units} sampling unit(s), which are clusters with cov_type="cluster" and otherwise entities or observations."#,
        hint: Some(
            r#"Use data with more clusters, entities, or observations, or check for time periods with repeated outcomes."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PropensityScoreControlsAllTrimmed,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "cohort",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "time",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The effect of cohort '{cohort}' at time '{time}' cannot be estimated: in at least one of the two periods compared, every control unit has a propensity score of at least 0.995 and is trimmed."#,
        hint: Some(
            r#"Add control units that resemble the treated units, or remove covariates that almost separate the two groups."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::PropensityScoreNotConverged,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "cohort",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "time",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_iter",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The propensity score model for cohort '{cohort}' at time '{time}' did not converge after {n_iter} iteration(s)."#,
        hint: Some(
            r#"Remove covariates that almost separate the treated units from the control units."#,
        ),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RepeatedCrossSectionRequired,
        class: ErrorClass::Validation,
        params: &[],
        message: r#"entity is None, and data without an entity column are estimated only with repeated_cross_section=True."#,
        hint: Some(r#"Pass the entity column as entity, or set repeated_cross_section=True."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::TreatmentTimeDtypeMismatch,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "dtype",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "time_column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "time_dtype",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has dtype {dtype}, but the time column '{time_column}' has dtype {time_dtype}. These columns are compared, so they need the same dtype, including the time unit of a Datetime and the categories of an Enum."#,
        hint: Some(r#"Make the dtypes match, for example by casting one column."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::RelativeTimeValuesUnsupported,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "dtype",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"relative_time="values" counts time from the values of column '{column}' (given as {argument}) in {data_argument}, which needs integers whose differences fit in a signed 64-bit integer. The column has dtype {dtype}."#,
        hint: Some(r#"Use an integer time column, or set relative_time="periods"."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::AnticipationNegative,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Int,
            in_text: true,
        }],
        message: r#"anticipation is a number of periods and must be 0 or more, got {value}."#,
        hint: Some(r#"Use 0, or a positive number of periods."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BandwidthNotPositiveFinite,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "value",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"{option} must be a positive finite number, got {value}."#,
        hint: Some(r#"Pass a positive finite number as {option}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BandwidthPairIncomplete,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "given",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "missing",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"{given} was set without {missing}, and the two bandwidths are set together."#,
        hint: Some(r#"Set {missing}, or remove {given}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CutoffNotFinite,
        class: ErrorClass::Validation,
        params: &[ParamSpec {
            name: "value",
            ty: ParamType::Float,
            in_text: true,
        }],
        message: r#"cutoff must be a finite number, got {value}."#,
        hint: Some(r#"Pass the threshold value of the running variable as cutoff."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::CutoffSideEmpty,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "cutoff",
                ty: ParamType::Float,
                in_text: true,
            },
        ],
        message: r#"Column '{column}' (given as {argument}) in {data_argument} has no observation on the {side} side of the cutoff {cutoff}."#,
        hint: Some(r#"Set cutoff to a value inside the range of the running variable."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WindowObservationsInsufficient,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_obs",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The {side} side of the cutoff has {n_obs} observations within {option}, and at least {min_obs} are needed."#,
        hint: Some(r#"Increase {option}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WindowDistinctValuesInsufficient,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_unique",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_unique",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The {side} side of the cutoff has {n_unique} distinct values of the running variable within {option}, and at least {min_unique} are needed."#,
        hint: Some(r#"Increase {option}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WindowValuesNearlyTied,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The values of the running variable within {option} on the {side} side of the cutoff are too close to each other to fit the local polynomial."#,
        hint: Some(r#"Increase {option}."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BandwidthSelectionFailed,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_obs",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "n_unique",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The bandwidths cannot be selected: a fit on the {side} side of the cutoff cannot be estimated from {n_obs} observation(s) with {n_unique} distinct value(s) of the running variable."#,
        hint: Some(r#"Set bandwidth and bias_bandwidth."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::FirstStageJumpZero,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The first stage has no jump at the cutoff: the probability of treatment estimated from column '{column}' (given as {argument}) in {data_argument} is the same on both sides of the cutoff, so the fuzzy estimate is not defined."#,
        hint: None,
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BandwidthSelectionTreatmentVariationInsufficient,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "column",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "data_argument",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
        ],
        message: r#"The bandwidths cannot be selected: column '{column}' (given as {argument}) in {data_argument} does not vary enough near the cutoff on the {side} side."#,
        hint: Some(r#"Set bandwidth and bias_bandwidth."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::WindowClusterCountTooSmall,
        class: ErrorClass::Validation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "option",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The {side} side of the cutoff has {n_clusters} cluster(s) within {option}, and at least {min_clusters} are needed."#,
        hint: Some(r#"Increase {option}, or use a cluster column with more distinct values."#),
        stage_allowed: false,
    },
    ErrorSpec {
        code: ErrorCode::BandwidthSelectionClusterCountTooSmall,
        class: ErrorClass::Computation,
        params: &[
            ParamSpec {
                name: "side",
                ty: ParamType::Str,
                in_text: true,
            },
            ParamSpec {
                name: "n_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
            ParamSpec {
                name: "min_clusters",
                ty: ParamType::Int,
                in_text: true,
            },
        ],
        message: r#"The bandwidths cannot be selected: the {side} side of the cutoff has {n_clusters} cluster(s) within a window of the selection, and at least {min_clusters} are needed."#,
        hint: Some(
            r#"Set bandwidth and bias_bandwidth, or use a cluster column with more distinct values."#,
        ),
        stage_allowed: false,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    const FORBIDDEN: &[&str] = &[
        "Please",
        "please",
        "failed to",
        "Error:",
        "Invalid",
        "invalid",
        "!",
        "Hessian",
        "OPG",
        "simplex",
        "GroupCodes",
        "statsmodels",
        "linearmodels",
        "fixest",
        "faer",
        "argmin",
        "statrs",
        "bread",
        "e.g.",
        "i.e.",
        "etc.",
        "greater than or equal",
        "<=",
    ];

    /// `hint`の先頭に置ける動詞（スタイルガイド6章）。
    const HINT_VERBS: &[&str] = &[
        "Use", "Pass", "Set", "Remove", "Add", "Rename", "Drop", "Check", "Rescale", "Try", "Make",
        "Call", "List", "Correct", "Code", "Swap", "Report", "Increase", "Omit", "Reduce",
    ];

    /// 文に出す`params`の数の上限（`docs/spec/error-handling.md`4章）。列の特定（`column`・`argument`・
    /// `data_argument`）と、位置・値（`row`・`value`）と、その`code`固有の量2つで7個になる。
    const MAX_PARAMS: usize = 7;

    /// `column`・`columns`を持つが、`data`の列の問題ではないため`argument`・`data_argument`の組を持たない`code`。
    const NO_DATA_COLUMN_TRIPLE: &[(&str, &str)] = &[
        (
            "ROLE_DUPLICATE_COLUMN",
            "the same column named twice in an argument; data is not read",
        ),
        (
            "ROLE_COLUMN_OVERLAP",
            "the same column named in two arguments; data is not read",
        ),
        (
            "EFFECTS_NAME_COLLISION",
            "a column of effects with the name of a result column; data is not read",
        ),
        (
            "AUGMENT_COLUMN_EXISTS",
            "the name of an output column of augment() that new_data already has",
        ),
        (
            "DESIGN_MATRIX_SINGULAR",
            "names of the columns of the design matrix, which has a derived name such as const",
        ),
    ];

    /// `message`と`hint`の固定の文（`{name}`を除く）の長さの上限。値の長さはテンプレートだけ
    /// では決まらないので数えない。
    const MAX_TEXT_LEN: usize = 300;

    fn placeholders(t: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut rest = t;
        while let Some(s) = rest.find('{') {
            let after = &rest[s + 1..];
            if let Some(e) = after.find('}') {
                out.push(&after[..e]);
                rest = &after[e + 1..];
            } else {
                break;
            }
        }
        out
    }

    fn upper_snake(camel: &str) -> String {
        let mut out = String::new();
        for (i, c) in camel.chars().enumerate() {
            if c.is_ascii_uppercase() && i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_uppercase());
        }
        out
    }

    /// 型ごとの既定値で、定義に合う`ErrorReport`を作る。
    fn sample(spec: &ErrorSpec) -> ErrorReport {
        let mut r = ErrorReport::new(spec.code);
        for p in spec.params {
            let v = match p.name {
                "test" => ParamValue::Str("WHITE".into()),
                _ => match p.ty {
                    ParamType::Int => ParamValue::Int(3),
                    ParamType::Float => ParamValue::Float(1.5),
                    ParamType::FloatOrNone => ParamValue::Float(0.5),
                    ParamType::Str => ParamValue::Str("abc".into()),
                    ParamType::StrList | ParamType::ColumnList => {
                        ParamValue::StrList(vec!["a".into(), "b".into()])
                    }
                    ParamType::Bool => ParamValue::Bool(true),
                },
            };
            r = r.param(p.name, v);
        }
        r
    }

    fn all_stages() -> Vec<Stage> {
        vec![
            Stage::FirstStage {
                endog_name: "educ".into(),
            },
            Stage::SecondStage,
            Stage::WuHausmanRegression,
            Stage::WithinRegression,
            Stage::VarianceComponentWithinRegression,
            Stage::OverallFTest,
            Stage::OverallWaldTest,
            Stage::BetweenRegressionEntity,
            Stage::BetweenRegressionTime,
            Stage::PooledRegression,
            Stage::QuasiDemeanedRegression,
            Stage::HausmanRegression,
            Stage::DiagnosticAuxiliaryRegression {
                test: "BREUSCH_GODFREY".into(),
            },
            Stage::SelectionEquation,
            Stage::OutcomeEquation,
            Stage::PropensityScoreModel {
                cohort: "2015".into(),
                time: "2016".into(),
            },
            Stage::OutcomeRegression {
                group: "control".into(),
                cohort: "2015".into(),
                time: "2016".into(),
            },
        ]
    }

    #[test]
    fn stage_samples_cover_every_stage_once() {
        let samples: Vec<&str> = Stage::samples().iter().map(Stage::as_str).collect();
        let expected: Vec<&str> = all_stages().iter().map(Stage::as_str).collect();
        assert_eq!(samples, expected);
        for s in Stage::samples() {
            for (n, v) in s.aux_params() {
                if n == "test" {
                    assert!(matches!(&v, ParamValue::Str(t) if test_label(t).is_some()));
                }
            }
        }
    }

    #[test]
    fn test_labels_resolve_every_listed_test() {
        for (id, label) in TEST_LABELS {
            assert_eq!(test_label(id), Some(*label));
        }
        assert_eq!(test_label("NOPE"), None);
    }

    #[test]
    fn catalog_and_all_list_every_code_in_the_same_order() {
        assert_eq!(ErrorCode::ALL.len(), CATALOG.len());
        for (i, code) in ErrorCode::ALL.iter().enumerate() {
            assert_eq!(
                *code as usize,
                i,
                "{} is out of order in ALL",
                code.as_str()
            );
            assert_eq!(
                code.spec().code,
                *code,
                "{} is out of order in CATALOG",
                code.as_str()
            );
            assert!(std::ptr::eq(code.spec(), &CATALOG[i]));
        }
        let mut names: Vec<&str> = CATALOG.iter().map(|s| s.code.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), CATALOG.len(), "duplicate code strings");
    }

    #[test]
    fn code_strings_are_upper_snake_case_and_match_the_variant_names() {
        for code in ErrorCode::ALL {
            let s = code.as_str();
            assert!(
                s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && s.chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                    && !s.contains("__")
                    && !s.ends_with('_'),
                "{s}"
            );
            assert_eq!(
                s,
                upper_snake(&format!("{code:?}")),
                "as_str does not match the variant name"
            );
        }
        assert_eq!(all_stages().len(), 17, "all_stages() must list every Stage");
        for stage in all_stages() {
            let debug = format!("{stage:?}");
            let name = debug.split([' ', '{']).next().unwrap_or("");
            assert_eq!(
                stage.as_str(),
                upper_snake(name),
                "Stage::as_str does not match the variant name"
            );
        }
    }

    /// `data`の列の問題を報告する`code`は、列の特定（`column`または`columns`、`argument`、
    /// `data_argument`）を持つ。行番号（`row`）を持つ`code`は、その行がどの列のものかを示す。
    #[test]
    fn codes_about_a_data_column_name_the_column_the_same_way() {
        let mut problems: Vec<String> = Vec::new();
        for spec in CATALOG {
            let code = spec.code.as_str();
            let names: Vec<&str> = spec.params.iter().map(|p| p.name).collect();
            let has = |n: &str| names.contains(&n);
            let has_column = has("column") || has("columns");
            let exempt = NO_DATA_COLUMN_TRIPLE.iter().any(|(c, _)| *c == code);
            if has_column && !exempt && !(has("argument") && has("data_argument")) {
                problems.push(format!(
                    "{code}: has a column but not both argument and data_argument"
                ));
            }
            if has("row") && !(has("column") && has("argument") && has("data_argument")) {
                problems.push(format!(
                    "{code}: has row but not column, argument, data_argument"
                ));
            }
            if has("column") && has("columns") {
                problems.push(format!("{code}: has both column and columns"));
            }
            // 被説明変数の値の問題（`OUTCOME_*`）は、`y`の列を特定する。
            if code.starts_with("OUTCOME_")
                && !(has("column") && has("argument") && has("data_argument"))
            {
                problems.push(format!(
                    "{code}: an outcome code needs column, argument, data_argument"
                ));
            }
            // `data_argument`は、どの引数の列かを示す`argument`と組で使う。
            if has("data_argument") && !has("argument") {
                problems.push(format!("{code}: data_argument without argument"));
            }
            // 列の特定のキーは、全`code`で同じ型を持つ（`column`・`argument`・`data_argument`は`Str`、
            // `columns`は`ColumnList`）。型が違うと、アプリが同じ処理で列を扱えない。
            for p in spec.params {
                let expected = match p.name {
                    "column" | "argument" | "data_argument" => Some(ParamType::Str),
                    "columns" => Some(ParamType::ColumnList),
                    _ => None,
                };
                if let Some(ty) = expected
                    && p.ty != ty
                {
                    problems.push(format!("{code}: {} should be {ty:?}", p.name));
                }
                if matches!(p.name, "column" | "columns" | "argument" | "data_argument")
                    && !p.in_text
                {
                    problems.push(format!("{code}: {} should appear in the text", p.name));
                }
            }
            if has("role") && !has("argument") {
                // `role`は`C_STATISTIC_UNKNOWN_VARIABLE`のように引数名とは別の概念にだけ使う。
                problems.push(format!("{code}: role without argument"));
            }
        }
        assert!(problems.is_empty(), "{problems:#?}");
        for (code, _) in NO_DATA_COLUMN_TRIPLE {
            assert!(
                CATALOG.iter().any(|s| s.code.as_str() == *code),
                "{code} in NO_DATA_COLUMN_TRIPLE is not in the catalog"
            );
        }
    }

    #[test]
    fn templates_follow_the_style_rules() {
        let mut problems: Vec<String> = Vec::new();
        for spec in CATALOG {
            let code = spec.code.as_str();
            let names: Vec<&str> = spec.params.iter().map(|p| p.name).collect();
            let mut used: Vec<&str> = Vec::new();
            let texts =
                std::iter::once(("message", spec.message)).chain(spec.hint.map(|h| ("hint", h)));
            for (field, t) in texts {
                if !t.is_ascii() {
                    problems.push(format!("{code} {field}: non-ASCII"));
                }
                if t.contains('`') {
                    problems.push(format!("{code} {field}: backtick"));
                }
                if !t.ends_with('.') {
                    problems.push(format!("{code} {field}: no final period"));
                }
                for w in FORBIDDEN {
                    if t.contains(w) {
                        problems.push(format!("{code} {field}: forbidden text {w:?}"));
                    }
                }
                for ph in placeholders(t) {
                    let resolved = if ph == "test_label" { "test" } else { ph };
                    if names.contains(&resolved) {
                        used.push(resolved);
                    } else {
                        problems.push(format!("{code} {field}: unknown placeholder {{{ph}}}"));
                    }
                }
            }
            if let Some(h) = spec.hint {
                let first = h.split(' ').next().unwrap_or("");
                if !HINT_VERBS.contains(&first) {
                    problems.push(format!(
                        "{code} hint: starts with {first:?}, not an allowed verb"
                    ));
                }
                // 1文: ピリオド/疑問符の後に空白と続きがあれば2文目とみなす（"df.with_row_index" のような途中のピリオドは空白が続かない）。
                if h.contains(". ") || h.contains("? ") {
                    problems.push(format!("{code} hint: more than one sentence"));
                }
            }
            for p in spec.params {
                if p.in_text && !used.contains(&p.name) {
                    problems.push(format!(
                        "{code}: param {} is declared in_text but unused",
                        p.name
                    ));
                }
                if !p.in_text && used.contains(&p.name) {
                    problems.push(format!(
                        "{code}: param {} is supplementary but used in the text",
                        p.name
                    ));
                }
            }
            // 7個までの目安は、文に出す`params`の数（`stage`とその補助値、文に出さない補助値は数えない）。
            let counted = spec.params.iter().filter(|p| p.in_text).count();
            if counted > MAX_PARAMS {
                problems.push(format!(
                    "{code}: {counted} params exceed the limit of {MAX_PARAMS}"
                ));
            }
            let len: usize = std::iter::once(spec.message)
                .chain(spec.hint)
                .map(|t| {
                    let in_braces: usize = placeholders(t).iter().map(|ph| ph.len() + 2).sum();
                    t.len() - in_braces
                })
                .sum();
            if len > MAX_TEXT_LEN {
                problems.push(format!("{code}: text is {len} characters"));
            }
        }
        for stage in all_stages() {
            let prefix = stage.prefix();
            let name = stage.as_str();
            if !prefix.is_ascii() || prefix.contains('`') || !prefix.ends_with(": ") {
                problems.push(format!("{name} prefix: style"));
            }
            for w in FORBIDDEN {
                if prefix.contains(w) {
                    problems.push(format!("{name} prefix: forbidden text {w:?}"));
                }
            }
            let aux: Vec<&str> = stage.aux_params().iter().map(|(n, _)| *n).collect();
            let mut want: Vec<&str> = placeholders(prefix)
                .into_iter()
                .map(|p| if p == "test_label" { "test" } else { p })
                .collect();
            want.sort_unstable();
            let mut got = aux.clone();
            got.sort_unstable();
            if want != got {
                problems.push(format!(
                    "{name}: prefix placeholders {want:?} differ from aux params {got:?}"
                ));
            }
        }
        assert!(problems.is_empty(), "{problems:#?}");
    }

    #[test]
    fn every_code_renders_without_leftover_placeholders() {
        for spec in CATALOG {
            let r = sample(spec);
            r.validate().unwrap();
            let full = r.full_text();
            assert!(!full.contains('{') && !full.contains('}'), "{full}");
        }
    }

    #[test]
    fn every_stage_renders_on_every_code_that_allows_a_stage() {
        for spec in CATALOG.iter().filter(|s| s.stage_allowed) {
            for stage in all_stages() {
                let r = sample(spec).with_stage(stage.clone());
                r.validate().unwrap();
                let m = r.message();
                assert!(m.starts_with("In the "), "{m}");
                assert!(!m.contains('{') && !m.contains('}'), "{m}");
            }
        }
    }

    #[test]
    fn stage_messages_have_the_documented_shape() {
        let r = ErrorReport::new(ErrorCode::DesignMatrixSingular)
            .param("columns", vec!["x1", "x2"])
            .with_stage(Stage::FirstStage {
                endog_name: "educ".into(),
            });
        r.validate().unwrap();
        assert_eq!(
            r.message(),
            "In the first stage regression for 'educ': The design matrix is singular: the columns 'x1', 'x2' are perfectly collinear."
        );
        let r = ErrorReport::new(ErrorCode::DesignMatrixSingular)
            .param("columns", vec!["x1", "x2"])
            .with_stage(Stage::DiagnosticAuxiliaryRegression {
                test: "BREUSCH_GODFREY".into(),
            });
        assert!(
            r.message()
                .starts_with("In the auxiliary regression of the Breusch-Godfrey test: ")
        );
    }

    #[test]
    fn validate_rejects_missing_extra_duplicate_and_mistyped_params() {
        let missing = ErrorReport::new(ErrorCode::ColumnNotFound).param("column", "x");
        assert!(missing.validate().is_err());
        let extra = ErrorReport::new(ErrorCode::DkTimeRequired).param("column", "x");
        assert!(extra.validate().is_err());
        let wrong = ErrorReport::new(ErrorCode::ConfidenceLevelOutOfRange).param("value", "0.5");
        assert!(wrong.validate().is_err());
        let duplicate = ErrorReport::new(ErrorCode::ConfidenceLevelOutOfRange)
            .param("value", 0.5)
            .param("value", 0.6);
        assert!(duplicate.validate().is_err());
        let stage_not_allowed = ErrorReport::new(ErrorCode::ColumnNotFound)
            .param("column", "x")
            .param("argument", "x")
            .param("data_argument", "data")
            .with_stage(Stage::SecondStage);
        assert!(stage_not_allowed.validate().is_err());
        let unknown_test =
            ErrorReport::new(ErrorCode::DiagnosticVariablesConstant).param("test", "WHITE ");
        assert!(unknown_test.validate().is_err());
        let unknown_stage_test = ErrorReport::new(ErrorCode::DesignMatrixSingular).with_stage(
            Stage::DiagnosticAuxiliaryRegression {
                test: "nope".into(),
            },
        );
        assert!(unknown_stage_test.validate().is_err());
    }

    #[test]
    fn renders_the_documented_examples() {
        let r = ErrorReport::new(ErrorCode::ColumnNotFound)
            .param("column", "x2")
            .param("argument", "x")
            .param("data_argument", "new_data");
        r.validate().unwrap();
        assert_eq!(
            r.full_text(),
            "Column 'x2' (given as x) does not exist in new_data. Check the spelling against new_data.columns."
        );
        let r = ErrorReport::new(ErrorCode::OutcomeOutsideCensoringBounds)
            .param("column", "y")
            .param("argument", "y")
            .param("data_argument", "data")
            .param("row", 17_usize)
            .param("value", -2.5)
            .param("lower", Some(0.0))
            .param("upper", None::<f64>);
        r.validate().unwrap();
        assert_eq!(
            r.message(),
            "The outcome at row 17 (0-based) of column 'y' (given as y) in data is -2.5, outside the censoring bounds (lower=0.0, upper=None)."
        );
        let r = ErrorReport::new(ErrorCode::OptionUnknownValue)
            .param("option", "cov_type")
            .param("value", "robust")
            .param("allowed", vec!["classical", "hc0", "cluster"]);
        assert_eq!(
            r.full_text(),
            "Unknown value \"robust\" for cov_type. Use one of: \"classical\", \"hc0\", \"cluster\"."
        );
        let r = ErrorReport::new(ErrorCode::AmemiyaRequiresWithinVariation)
            .param("argument", "x")
            .param("data_argument", "data")
            .param("columns", vec!["z", "w"]);
        assert!(
            r.message()
                .ends_with("columns of x in data do not: 'z', 'w'.")
        );
        let r = ErrorReport::new(ErrorCode::InsufficientDegreesOfFreedom)
            .param("n_obs", 6)
            .param("n_params", 2)
            .param("n_effects", 5)
            .param("min_obs", 8);
        r.validate().unwrap();
        assert!(
            r.full_text()
                .ends_with("at least 8 are needed. Add observations, or remove regressors.")
        );
    }

    #[test]
    fn values_with_braces_are_not_rescanned() {
        let r = ErrorReport::new(ErrorCode::ColumnNotFound)
            .param("column", "{argument}")
            .param("argument", "x")
            .param("data_argument", "data");
        assert!(r.message().starts_with("Column '{argument}' (given as x)"));
    }

    #[test]
    fn non_finite_label_names_only_non_finite_values() {
        assert_eq!(non_finite_label(f64::NAN), Some("nan"));
        assert_eq!(non_finite_label(f64::INFINITY), Some("inf"));
        assert_eq!(non_finite_label(f64::NEG_INFINITY), Some("-inf"));
        assert_eq!(non_finite_label(0.0), None);
        assert_eq!(non_finite_label(f64::MAX), None);
    }

    #[test]
    fn floats_follow_the_debug_format_with_lowercase_non_finite_spellings() {
        for (v, want) in [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(
                format_value(&ParamValue::Float(v), Some(ParamType::Float)),
                want
            );
        }
        assert_eq!(
            format_value(&ParamValue::None, Some(ParamType::FloatOrNone)),
            "None"
        );
        assert_eq!(format_value(&ParamValue::Bool(true), None), "True");
    }

    #[test]
    fn all_params_lists_code_params_then_stage() {
        let r = ErrorReport::new(ErrorCode::InsufficientObservations)
            .param("min_obs", 4)
            .param("n_obs", 3)
            .param("n_params", 3)
            .with_stage(Stage::FirstStage {
                endog_name: "e".into(),
            });
        let names: Vec<String> = r.all_params().into_iter().map(|(n, _)| n).collect();
        assert_eq!(
            names,
            ["n_obs", "n_params", "min_obs", "stage", "endog_name"]
        );
    }

    #[test]
    fn unknown_placeholders_are_left_in_place() {
        assert_eq!(
            render_template("a {x} b {y}", &|n| (n == "x").then(|| "1".to_string())),
            "a 1 b {y}"
        );
        assert_eq!(render_template("no braces", &|_| None), "no braces");
        assert_eq!(render_template("{", &|_| None), "{");
    }

    /// 全`code`のクラス（`[Validation]`/`[Computation]`）と文面（既定値で描画）を固定する。文面を意図して変えたときは、環境変数
    /// `UPDATE_ERROR_CATALOG_GOLDEN=1`を付けてこのテストを実行すると`error_catalog_golden.txt`が更新される。
    #[test]
    fn rendered_texts_match_the_golden_file() {
        let mut current = String::new();
        for spec in CATALOG {
            current.push_str(spec.code.as_str());
            current.push_str(&format!(" [{:?}]: ", spec.class));
            current.push_str(&sample(spec).full_text());
            current.push('\n');
        }
        if std::env::var("UPDATE_ERROR_CATALOG_GOLDEN").is_ok() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/shared/error_catalog_golden.txt"
            );
            std::fs::write(path, &current).unwrap();
        }
        assert_eq!(
            current,
            include_str!("error_catalog_golden.txt"),
            "rendered texts changed; if intended, rerun with UPDATE_ERROR_CATALOG_GOLDEN=1"
        );
    }
}
