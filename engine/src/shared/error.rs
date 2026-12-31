//! 系統をまたいで共有するバリデーションエラー型。
//!
//! `DimensionMismatch`/`InsufficientObservations`/`InvalidConfidenceLevel`/`MissingClusterColumn`/
//! `InsufficientClusters`/`InvalidHacBandwidth`/`NearSingularMatrix`/`Internal`等、系統をまたいで同じ意味・文面になる
//! バリアントをここに集約し、各系統のエラー型はthiserrorの`#[error(transparent)] Common(#[from] CommonError)`で
//! 包む（系統ごとに重複させると、文面や条件が片方だけずれる）。
//!
//! 文面と`ValidationError`/`ComputationError`の別は、各バリアントの[`ErrorInfo::report()`]が返す
//! `code`を引いてカタログ（`shared::error_catalog`）が決める。
//!
//! 各系統固有の追加バリアント（例: OLSの`WeightDimensionMismatch`、nonlinearの
//! `SingularHessian`）はこの型に含めず、従来通り各系統のエラー型に直接定義する。
//! 将来ある系統で「意味は同じだが追加フィールドが要る」ケースが出てきた場合も、
//! `CommonError`を拡張せずその系統独自のバリアントとして追加すればよい
//! （`CommonError`を使うかどうかは系統ごとに選べる。無理に全バリアントを
//! ここへ集約する設計にはしない）。
use thiserror::Error;

use crate::shared::error_catalog::{ErrorCode, ErrorReport, Stage};
use crate::shared::validation::{GMM_MAX_ITER_MIN, MAX_ITER_LIMIT};

/// 利用者向けのエラー内容（`code`・`params`・文面）を返せるエラー型。
///
/// 文面は[`crate::shared::error_catalog::CATALOG`]のテンプレートから[`ErrorReport`]が描画する。`engine_pybind`は
/// `report()`の結果から、Pythonの例外（`code`・`message`・`hint`・`params`）を作る。
pub trait ErrorInfo {
    fn report(&self) -> ErrorReport;
}

/// クラスターのグループキーを要求した設定。エラーの`setting`パラメータになる。
///
/// `cov_type="cluster"`と、IVのGMMの`gmm_weight_type="cluster"`は、どちらも同じ`cluster`列を
/// 使うため、どちらが原因かをエラーが伝える必要がある。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterSetting {
    /// `cov_type="cluster"`（共分散の推定量）。
    CovType,
    /// `gmm_weight_type="cluster"`（GMMの重み行列）。
    GmmWeightType,
}

impl ClusterSetting {
    /// 利用者が指定するオプション名。
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::CovType => "cov_type",
            Self::GmmWeightType => "gmm_weight_type",
        }
    }
}

/// 数値的にほぼ特異だった行列。エラーの`matrix`パラメータ（開発者・アプリ向けの識別子）になる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixKind {
    /// 係数の共分散行列のうち、全体F/Wald検定の対象にする傾き係数の部分行列。
    CoefficientCovariance,
    /// 設計行列（QRのランク判定は通ったが、列を単位ノルムに揃えた条件数が上限を超えた。
    /// `OrthonormalDesign::new_checked`。`X'X`のCholeskyの失敗でもこの種別になる）。
    DesignGram,
    /// 最尤推定の（負の）Hessian。
    Hessian,
    /// 外積勾配（OPG）行列。
    Opg,
    /// GMMのモーメント条件の重み行列（`S`）。
    GmmWeight,
    /// GMMの重みで白色化した構造方程式のモーメント行列`Ĝ = Z̃'X`（`X'ZWZ'X = Ĝ'Ĝ`のパンの因子）の、
    /// 列を揃えた条件数・ランクの判定。
    GmmBread,
    /// k-classの行列`X'(I − κM_Z)X`（列を`X̂`で正規化した形）と、LIMLの`κ`を求める
    /// `W'M_X1 W`（`M_X1`は外生変数の残差化）。
    KClassMoment,
}

impl MatrixKind {
    /// `matrix`パラメータの値。
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CoefficientCovariance => "COEFFICIENT_COVARIANCE",
            Self::DesignGram => "DESIGN_GRAM",
            Self::Hessian => "HESSIAN",
            Self::Opg => "OPG",
            Self::GmmWeight => "GMM_WEIGHT",
            Self::GmmBread => "GMM_BREAD",
            Self::KClassMoment => "K_CLASS_MOMENT",
        }
    }
}

/// 系統をまたいで共通のバリデーション・計算エラー。
///
/// `engine`はPyO3を知らないため、Python例外への変換は`engine_pybind`側で行う
/// （`.claude/rules/rust-style.md`「エラーハンドリング」参照）。`engine_pybind`側は
/// [`ErrorInfo::report()`]の結果（`code`・`params`）を`to_pyerr`で例外にするだけで、
/// バリアントごとの分岐は持たない。
#[derive(Debug, Clone, Error, PartialEq)]
pub enum CommonError {
    /// yとxの行数が一致しない。`engine_pybind`は同じ`DataFrame`の列から作るため、Python APIからは
    /// 起こらない（起きたら実装の誤りなので`INTERNAL_ERROR`として報告する）。
    #[error("{}", self.catalog_message())]
    DimensionMismatch { y_rows: usize, x_rows: usize },

    /// 観測数nが推定するパラメータの数k以下（定数項があれば含む。Tobitは`log σ`も数えた`k+1`を渡す）。`k>=1`であることが前提
    /// （`k=0`は別バリアント`NoRegressors`で扱う。`.claude/rules/rust-style.md`
    /// 「エラーハンドリング」参照）。
    #[error("{}", self.catalog_message())]
    InsufficientObservations { n: usize, k: usize },

    /// 定数項も説明変数も無い（`include_intercept=false`かつ説明変数0個、`k=0`）。
    /// `InsufficientObservations`（`n<=k`）とは原因が異なる別の不正のため区別する
    /// （`k=0`だと`n`の値に関わらず不等式`n>k`は常に成立してしまい、
    /// `InsufficientObservations`のメッセージを流用すると「条件を満たしているのに
    /// エラーになる」という誤解を招くメッセージになっていた）。
    ///
    /// Python APIは`x=[]`を先に拒否する（`ROLE_EMPTY`）ため、そこからは起こらない。
    #[error("{}", self.catalog_message())]
    NoRegressors { n: usize },

    /// `confidence_level`が`(0, 1)`の範囲外。
    #[error("{}", self.catalog_message())]
    InvalidConfidenceLevel { confidence_level: f64 },

    /// クラスターが要求されている（`setting`が`"cluster"`）のに、クラスターのグループキーが
    /// 渡されていない。
    #[error("{}", self.catalog_message())]
    MissingClusterColumn { setting: ClusterSetting },

    /// `cov_type="cluster"`のクラスターのグループ（整数コード）の行数が、データの行数`n`と
    /// 一致しない。`engine_pybind`は同じ`DataFrame`から作るため起こらないが、`GroupCodes`を
    /// 公開しているので、呼び出し側が別の長さのコードを渡しても誤った標準誤差を返さず
    /// ここで弾く。
    #[error("{}", self.catalog_message())]
    ClusterDimensionMismatch { groups_rows: usize, n: usize },

    /// クラスターが要求されている（`setting`が`"cluster"`）ときのクラスター数が2未満。
    #[error("{}", self.catalog_message())]
    InsufficientClusters { setting: ClusterSetting, g: usize },

    /// `cov_type="cluster"`で、クラスター数`g`が全体Wald/F検定の対象となる傾き係数の
    /// 数`q`（= `k - k_constant`）以下。クラスターロバスト共分散`Ŝ = Σ_g S_g S_g'`は、
    /// クラスター寄与スコアの総和がゼロ（OLSの正規方程式`X'e = 0`、MLEの一次条件
    /// `Σ_i s_i = 0`）になるため`rank(Ŝ) ≤ g - 1`であり、`g <= q`だと検定の`q×q`
    /// 部分行列が構造的に特異になる。スコアの総和が0にならない推定量（`κ ≠ 1`のk-class、
    /// 過剰識別のCUE、未収束の最尤推定）は上限が`g`で、`g == q`では特異とは限らないが、同じ
    /// 条件で弾く（`docs/spec/inference-conventions.md`7章）。`g`（クラスター列のユニーク数）も
    /// `q`（説明変数の列数）も入力だけから判定できるため、行列計算を待たず`fit()`冒頭で弾く。
    /// `InsufficientClusters`（`g < 2`）とはメッセージが異なるため
    /// 別バリアントに分ける。
    ///
    /// この検証は共分散の推定量（`cov_type`）だけが受ける。
    #[error("{}", self.catalog_message())]
    InsufficientClustersForInference { g: usize, q: usize },

    /// `gmm_type="iterated"`の`gmm_max_iter`が3未満。
    ///
    /// 上限を初回推定を含めて数えるため、2回以下の反復は2段階GMMに収束判定を付けただけに
    /// なり紛らわしい。2段階が欲しい場合は`gmm_type="two_step"`を使う。
    #[error("{}", self.catalog_message())]
    InvalidGmmMaxIter { max_iter: i64 },

    /// `gmm_type="iterated"`の`gmm_tol`が正の有限値でない（0以下・NaN・inf）。
    ///
    /// 収束判定の許容誤差として意味を持たないため。
    #[error("{}", self.catalog_message())]
    InvalidGmmTol { gmm_tol: f64 },

    /// `estimator="gmm"`かつ`gmm_weight_type=Cluster`で、クラスター数`g`がモーメント条件の重み行列
    /// `S`（l×l、`l`は全操作変数`x_exog ++ instruments`の数）を非特異にするのに足りない。
    ///
    /// `S = Σ_g S_g S_g'`はG個のランク1行列の和なので`rank(S) ≤ g`。丁度識別（`l == k`）の
    /// ときは`Z'ê = 0`（`Σ_g S_g = 0`）が成り立つため`rank(S) ≤ g-1`となり、`g <= l`で
    /// 特異になる。過剰識別（`l > k`）では`Z'ê = 0`が成り立たないため`g < l`で特異になる。
    /// 過剰識別の`gmm_type="iterated"`・`"cue"`は`g == l`も退化する（`validate_weight_type`）。
    /// `cov_type=Cluster`の[`CommonError::InsufficientClustersForInference`]（係数共分散の
    /// Wald部分行列、閾値は`q`）とは対象・閾値が異なる別軸のため別のバリアントとする。IV・固定効果つきGMMが共有する。
    /// `g`・`l`は入力だけから判定できるため、行列計算を待たず`fit()`冒頭で弾く。
    #[error("{}", self.catalog_message())]
    InsufficientClustersForWeightMatrix {
        g: usize,
        l: usize,
        /// 必要なクラスター数の下限（過剰識別の`two_step`は`l`、丁度識別と`iterated`・`cue`は
        /// `l + 1`）。
        min_clusters: usize,
    },

    /// `raise_on_non_convergence=true`（既定）かつ`gmm_type="iterated"`で、`gmm_max_iter`回
    /// （初回推定を含む上限回数）以内に係数が収束しなかった。
    ///
    /// `nonlinear::common::MleError::NonConvergence`と同型のメッセージ・意味論
    /// （`raise_on_non_convergence=false`にすると`converged=false`のまま結果を返す）。
    /// 文言は`MleError::NonConvergence`（"failed to converge after {n_iter} iterations.
    /// Set raise_on_non_convergence=False to receive the result anyway, or increase
    /// max_iter"）とほぼ揃えているが、カタログの文面は`gmm_max_iter`を名指しする。
    #[error("{}", self.catalog_message())]
    GmmNonConvergence { n_iter: usize },

    /// C統計量で検定する内生変数も操作変数も指定されていない。IV・固定効果つきGMMが共有する。
    #[error("{}", self.catalog_message())]
    CStatisticNothingToTest,

    /// C統計量で検定する除外操作変数が多すぎて、外した後の操作変数が内生変数の数に足りない
    /// （順序条件を満たさず、元の構造方程式が識別できない）。IV・固定効果つきGMMが共有する。
    #[error("{}", self.catalog_message())]
    CStatisticTooManyTestedInstruments {
        n_tested: usize,
        n_instruments: usize,
        n_endog: usize,
    },

    /// C統計量が、このデータでは定義できない（必要な行列が特異: 操作変数の共線、完全フィット、
    /// モーメント条件の共分散のランク落ち等）。診断なので`fit()`は失敗させず、診断のメソッドを
    /// 呼んだときにだけ返す。IV・固定効果つきGMMが共有する。
    #[error("{}", self.catalog_message())]
    CStatisticUndefined,

    /// `cov_type="hac"`（GMMの`weight_type="hac"`を含む）の`hac_bandwidth`が`[0, n - 1]`の範囲外
    /// （`n`は観測数。NaN・無限大を含む）。
    ///
    /// OLS/WLS・2SLS・GMMのHACが共有する検証（`shared::covariance::resolve_hac_bandwidth`）。
    /// パネルのDriscoll-Kraay型HACは上限が観測数`n`ではなく時点数`t`なので、同型でも
    /// 別のバリアント（`PanelError::InvalidDkBandwidth`）にしてある。
    #[error("{}", self.catalog_message())]
    InvalidHacBandwidth { bandwidth: f64, n: usize },

    /// 非整数の`hac_bandwidth`を、整数値だけを受けるカーネル（Bartlett・Parzen）に指定した
    /// （`HacKernel::accepts_bandwidth`）。
    #[error("{}", self.catalog_message())]
    HacBandwidthNotInteger { bandwidth: f64 },

    /// `hac_kernel="qs"`のバンド幅が大きく、共分散の実効的なランク（約`1.2 n / L`）が、支えるべき
    /// `dimensions`個（検定する傾き係数、またはGMMの重み行列のモーメント条件）以下になる
    /// （`HacKernel::rank_deficient_bandwidth_limit`）。`max_bandwidth`はこれ未満なら受け入れる値。
    #[error("{}", self.catalog_message())]
    HacQsBandwidthTooLarge {
        bandwidth: f64,
        n: usize,
        dimensions: usize,
        max_bandwidth: f64,
    },

    /// `matrix`が数値的にほぼ特異で、推定量や共分散の計算を続けられない（設計行列の列を単位長に
    /// 揃えた条件数が上限を超える場合（`DESIGN_GRAM`。列の単位を変えても合否は動かない）、共分散や
    /// ヘッセ行列の条件数が倍精度の限界を超える場合等）。`hint`は同じ`code`で一つなので、共線な
    /// 回帰変数を除く対処とスケールを揃える対処の両方を挙げる。
    #[error("{}", self.catalog_message())]
    NearSingularMatrix { matrix: MatrixKind },

    /// 被説明変数が（丸め誤差の範囲で）全行で同じ値で、切片のあるモデルが説明するものを持たない
    /// （総平方和が0で、R-squaredが定義できない）。判定は
    /// [`crate::shared::validation::has_no_variation`]。推定を走らせずに入力だけから分かるため`ValidationError`。
    /// 切片なしのモデルでは定数でも非中心化の総平方和が正なので対象外。
    #[error("{}", self.catalog_message())]
    OutcomeConstant {
        /// 被説明変数の列名。
        column: String,
    },

    /// 残差が丸め誤差の範囲で0（`SSR <= k * epsilon * SST`）で、標準誤差と検定統計量が
    /// 定義できない。判定は[`crate::shared::goodness_of_fit::is_perfect_fit`]の1か所。
    #[error("{}", self.catalog_message())]
    PerfectFit,

    /// HC2・HC3の行スケール`1/(1-h_ii)`・`1/√(1-h_ii)`が定義できない: `n_affected`行のレバレッジ`h_ii`が
    /// 丸め誤差の範囲で1以上（または非有限）で、その行はモデルに完全にあてはまり残差が情報を持たない。
    /// `first_row`は最初の該当行（0始まり）。判定は[`crate::shared::covariance::hc_scales`]の1か所。
    /// レバレッジは設計行列の分解を経て初めて分かるため`ComputationError`。
    #[error("{}", self.catalog_message())]
    UnitLeverage { n_affected: usize, first_row: usize },

    /// 傾き係数のある組み合わせの（残差に基づく）ロバスト共分散が0になり、全体のF/Wald検定
    /// （とREのHausman補助回帰）が定義できない: `n_affected`行のレバレッジが丸め誤差の範囲で1で、その行は
    /// モデルに完全にあてはまり残差が0のため、その行にだけ値がある方向の分散が0になる。
    /// `UnitLeverage`と同じ行の検出（`crate::shared::covariance::unit_leverage_rows`）で、
    /// `crate::shared::wald::name_unit_leverage_cause`が`NearSingularMatrix`を置き換える
    /// （全体検定が特異で失敗したときだけ。係数・標準誤差が計算できる推定は止めない）。
    #[error("{}", self.catalog_message())]
    UnitLeverageSlopeCovariance { n_affected: usize, first_row: usize },

    /// 実装の誤りでだけ起きるはずの状態（不変条件の破れ）。`detail`は開発者向けの英語。
    #[error("{}", self.catalog_message())]
    Internal { detail: String },
}

/// 入れ子の回帰（`stage`）の中で起きた失敗の`report`に、必要なら`stage`を付けて返す。
///
/// `report`の`code`が`stage`を付けてよいもの（`stage_allowed`）なら`stage`を付け、そうでなければ
/// （例: `confidence_level`の範囲違反のように、どの回帰で起きても同じ入力の誤り）`stage`を付けずに
/// そのまま返す。
pub(crate) fn staged_report(report: ErrorReport, stage: Stage) -> ErrorReport {
    if report.code().spec().stage_allowed {
        report.with_stage(stage)
    } else {
        report
    }
}

/// Python APIからは到達しない（実装の誤りでだけ起きる）エラーの[`ErrorReport`]。
fn internal(detail: String) -> ErrorReport {
    ErrorReport::new(ErrorCode::InternalError).param("detail", detail)
}

impl ErrorInfo for CommonError {
    fn report(&self) -> ErrorReport {
        match self {
            Self::InvalidConfidenceLevel { confidence_level } => {
                ErrorReport::new(ErrorCode::ConfidenceLevelOutOfRange)
                    .param("value", *confidence_level)
            }
            Self::InvalidHacBandwidth { bandwidth, n } => {
                ErrorReport::new(ErrorCode::HacBandwidthOutOfRange)
                    .param("value", *bandwidth)
                    .param("n_obs", *n)
                    .param("max", n.saturating_sub(1))
            }
            Self::HacBandwidthNotInteger { bandwidth } => {
                ErrorReport::new(ErrorCode::HacBandwidthNotInteger).param("value", *bandwidth)
            }
            Self::HacQsBandwidthTooLarge {
                bandwidth,
                n,
                dimensions,
                max_bandwidth,
            } => ErrorReport::new(ErrorCode::HacQsBandwidthTooLarge)
                .param("value", *bandwidth)
                .param("n_obs", *n)
                .param("n_coefficients", *dimensions)
                .param("max_bandwidth", *max_bandwidth),
            Self::InsufficientObservations { n, k } => {
                ErrorReport::new(ErrorCode::InsufficientObservations)
                    .param("n_obs", *n)
                    .param("n_params", *k)
                    .param("min_obs", k + 1)
            }
            Self::MissingClusterColumn { setting } => ErrorReport::new(ErrorCode::ClusterRequired)
                .param("setting", setting.name())
                .param("example", "firm_id"),
            Self::InsufficientClusters { setting, g } => {
                ErrorReport::new(ErrorCode::ClusterCountTooSmall)
                    .param("setting", setting.name())
                    .param("n_clusters", *g)
                    .param("min_clusters", 2_usize)
            }
            Self::InsufficientClustersForInference { g, q } => {
                ErrorReport::new(ErrorCode::ClusterCountNotAboveSlopes)
                    .param("setting", ClusterSetting::CovType.name())
                    .param("n_clusters", *g)
                    .param("n_slopes", *q)
                    .param("min_clusters", q + 1)
            }
            Self::InsufficientClustersForWeightMatrix { g, l, min_clusters } => {
                ErrorReport::new(ErrorCode::GmmWeightClusterCountTooSmall)
                    .param("n_clusters", *g)
                    .param("n_instruments", *l)
                    .param("min_clusters", *min_clusters)
            }
            Self::InvalidGmmMaxIter { max_iter } => {
                ErrorReport::new(ErrorCode::GmmMaxIterOutOfRange)
                    .param("value", *max_iter)
                    .param("min", GMM_MAX_ITER_MIN)
                    .param("max", MAX_ITER_LIMIT)
            }
            Self::InvalidGmmTol { gmm_tol } => {
                ErrorReport::new(ErrorCode::ToleranceNotPositiveFinite)
                    .param("option", "gmm_tol")
                    .param("value", *gmm_tol)
            }
            Self::GmmNonConvergence { n_iter } => ErrorReport::new(ErrorCode::NotConverged)
                .param("n_iter", *n_iter)
                .param("iter_option", "gmm_max_iter"),
            Self::CStatisticNothingToTest => ErrorReport::new(ErrorCode::CStatisticNothingToTest),
            Self::CStatisticTooManyTestedInstruments {
                n_tested,
                n_instruments,
                n_endog,
            } => ErrorReport::new(ErrorCode::CStatisticTooManyTestedInstruments)
                .param("n_tested", *n_tested)
                .param("n_instruments", *n_instruments)
                .param("n_endog", *n_endog),
            Self::CStatisticUndefined => ErrorReport::new(ErrorCode::CStatisticUndefined),
            Self::DimensionMismatch { y_rows, x_rows } => {
                internal(format!("y has {y_rows} rows but x has {x_rows} rows"))
            }
            Self::NoRegressors { n } => {
                internal(format!("the design matrix has no columns (n={n})"))
            }
            Self::ClusterDimensionMismatch { groups_rows, n } => internal(format!(
                "cluster identifiers have {groups_rows} rows but the data has {n} rows"
            )),
            Self::NearSingularMatrix { matrix } => {
                ErrorReport::new(ErrorCode::MatrixNearSingular).param("matrix", matrix.as_str())
            }
            Self::OutcomeConstant { column } => ErrorReport::new(ErrorCode::OutcomeConstant)
                .param("column", column.as_str())
                .param("argument", "y")
                .param("data_argument", "data"),
            Self::PerfectFit => ErrorReport::new(ErrorCode::PerfectFit),
            Self::UnitLeverage {
                n_affected,
                first_row,
            } => ErrorReport::new(ErrorCode::UnitLeverageObservation)
                .param("n_affected", *n_affected)
                .param("first_row", *first_row),
            Self::UnitLeverageSlopeCovariance {
                n_affected,
                first_row,
            } => ErrorReport::new(ErrorCode::UnitLeverageSlopeCovariance)
                .param("n_affected", *n_affected)
                .param("first_row", *first_row),
            Self::Internal { detail } => internal(detail.clone()),
        }
    }
}

impl CommonError {
    /// 実装の誤りでだけ起きる状態を表すエラー。
    #[must_use]
    pub fn internal(detail: impl Into<String>) -> Self {
        Self::Internal {
            detail: detail.into().trim_end_matches('.').to_string(),
        }
    }

    /// `Display`が使う`message`。
    fn catalog_message(&self) -> String {
        self.report().message()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_report_adds_the_stage_only_to_codes_that_allow_it() {
        let allowed = ErrorReport::new(ErrorCode::InsufficientObservations)
            .param("n_obs", 3_usize)
            .param("n_params", 4_usize)
            .param("min_obs", 5_usize);
        let report = staged_report(allowed, Stage::SecondStage);
        assert_eq!(report.stage(), Some(&Stage::SecondStage));
        assert!(report.validate().is_ok());

        let not_allowed =
            ErrorReport::new(ErrorCode::ConfidenceLevelOutOfRange).param("value", 2.0);
        let report = staged_report(not_allowed, Stage::SecondStage);
        assert!(report.stage().is_none());
    }

    #[test]
    fn display_of_cataloged_variants_is_the_catalog_message() {
        for err in [
            CommonError::InvalidConfidenceLevel {
                confidence_level: f64::NAN,
            },
            CommonError::InvalidHacBandwidth {
                bandwidth: f64::NAN,
                n: usize::MAX,
            },
            CommonError::InvalidHacBandwidth {
                bandwidth: 5.0,
                n: 5,
            },
            CommonError::HacBandwidthNotInteger { bandwidth: 2.5 },
            CommonError::HacQsBandwidthTooLarge {
                bandwidth: 12.0,
                n: 200,
                dimensions: 21,
                max_bandwidth: 240.0 / 21.0,
            },
        ] {
            let report = err.report();
            assert!(report.validate().is_ok());
            assert_eq!(err.to_string(), report.message());
        }
        assert!(
            CommonError::InvalidConfidenceLevel {
                confidence_level: f64::NAN
            }
            .to_string()
            .ends_with("got nan.")
        );
    }

    #[test]
    fn range_errors_map_to_catalog_codes_with_valid_params() {
        let level = CommonError::InvalidConfidenceLevel {
            confidence_level: 1.5,
        }
        .report();
        assert_eq!(level.code(), ErrorCode::ConfidenceLevelOutOfRange);
        assert!(level.validate().is_ok());

        let bandwidth = CommonError::InvalidHacBandwidth {
            bandwidth: 100.0,
            n: 100,
        }
        .report();
        assert_eq!(bandwidth.code(), ErrorCode::HacBandwidthOutOfRange);
        assert!(bandwidth.validate().is_ok());
        assert_eq!(
            bandwidth.message(),
            "hac_bandwidth must be from 0 to 99, one less than the number of observations (100), got 100.0."
        );

        let fraction = CommonError::HacBandwidthNotInteger { bandwidth: 2.5 }.report();
        assert_eq!(fraction.code(), ErrorCode::HacBandwidthNotInteger);
        assert!(fraction.validate().is_ok());
        assert_eq!(
            fraction.message(),
            "hac_bandwidth must be a whole number unless hac_kernel is \"qs\", got 2.5."
        );
    }

    #[test]
    fn observation_and_cluster_errors_map_to_catalog_codes_with_valid_params() {
        let cases = [
            (
                CommonError::InsufficientObservations { n: 2, k: 3 },
                ErrorCode::InsufficientObservations,
                "Not enough observations: 2 observation(s) for 3 parameter(s); at least 4 are needed.",
            ),
            (
                CommonError::MissingClusterColumn {
                    setting: ClusterSetting::GmmWeightType,
                },
                ErrorCode::ClusterRequired,
                r#"gmm_weight_type="cluster" requires the cluster option, the column that identifies the clusters."#,
            ),
            (
                CommonError::InsufficientClusters {
                    setting: ClusterSetting::CovType,
                    g: 1,
                },
                ErrorCode::ClusterCountTooSmall,
                r#"cov_type="cluster" needs at least 2 clusters, but the cluster column has 1."#,
            ),
            (
                CommonError::InsufficientClustersForInference { g: 2, q: 3 },
                ErrorCode::ClusterCountNotAboveSlopes,
                r#"cov_type="cluster" needs more clusters than slope coefficients: with 2 clusters for 3 slope coefficient(s), the cluster covariance of the slopes can be singular. At least 4 clusters are needed."#,
            ),
        ];
        for (err, code, message) in cases {
            let report = err.report();
            assert_eq!(report.code(), code);
            assert!(report.validate().is_ok());
            assert_eq!(report.message(), message);
            assert_eq!(err.to_string(), message);
        }
    }

    #[test]
    fn unreachable_errors_map_to_internal_error_with_the_original_text() {
        let cases = [
            (
                CommonError::DimensionMismatch {
                    y_rows: 10,
                    x_rows: 8,
                },
                "y has 10 rows but x has 8 rows",
            ),
            (
                CommonError::NoRegressors { n: 5 },
                "the design matrix has no columns (n=5)",
            ),
            (
                CommonError::ClusterDimensionMismatch {
                    groups_rows: 2,
                    n: 5,
                },
                "cluster identifiers have 2 rows but the data has 5 rows",
            ),
        ];
        for (err, detail) in cases {
            let report = err.report();
            assert_eq!(report.code(), ErrorCode::InternalError);
            assert!(report.validate().is_ok());
            assert_eq!(
                report.message(),
                format!("An internal error occurred: {detail}. This should not happen.")
            );
            assert_eq!(err.to_string(), report.message());
        }
    }

    #[test]
    fn common_error_messages_are_human_readable() {
        assert_eq!(
            CommonError::InvalidConfidenceLevel {
                confidence_level: 1.5
            }
            .to_string(),
            "confidence_level must be strictly between 0 and 1, got 1.5."
        );
        assert_eq!(
            CommonError::InvalidHacBandwidth {
                bandwidth: -1.0,
                n: 100
            }
            .to_string(),
            "hac_bandwidth must be from 0 to 99, one less than the number of observations (100), got -1.0."
        );
    }

    #[test]
    fn common_error_implements_partial_eq() {
        assert_eq!(
            CommonError::DimensionMismatch {
                y_rows: 10,
                x_rows: 10
            },
            CommonError::DimensionMismatch {
                y_rows: 10,
                x_rows: 10
            }
        );
        assert_ne!(
            CommonError::DimensionMismatch {
                y_rows: 10,
                x_rows: 10
            },
            CommonError::DimensionMismatch {
                y_rows: 10,
                x_rows: 8
            }
        );
        assert_eq!(
            CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 1
            },
            CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 1
            }
        );
        assert_ne!(
            CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 1
            },
            CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 0
            }
        );
        assert_eq!(
            CommonError::InsufficientClustersForInference { g: 2, q: 2 },
            CommonError::InsufficientClustersForInference { g: 2, q: 2 }
        );
        assert_ne!(
            CommonError::InsufficientClustersForInference { g: 2, q: 2 },
            CommonError::InsufficientClustersForInference { g: 2, q: 3 }
        );
    }

    #[test]
    fn insufficient_clusters_report_keeps_the_gmm_weight_setting() {
        let report = CommonError::InsufficientClusters {
            setting: ClusterSetting::GmmWeightType,
            g: 1,
        }
        .report();
        assert_eq!(
            report.message(),
            r#"gmm_weight_type="cluster" needs at least 2 clusters, but the cluster column has 1."#
        );
    }

    #[test]
    fn cluster_required_is_not_tagged_with_a_stage() {
        let report = staged_report(
            CommonError::MissingClusterColumn {
                setting: ClusterSetting::CovType,
            }
            .report(),
            Stage::SecondStage,
        );
        assert!(report.stage().is_none());
    }

    #[test]
    fn near_singular_matrix_reports_every_matrix_kind() {
        let kinds = [
            MatrixKind::CoefficientCovariance,
            MatrixKind::DesignGram,
            MatrixKind::Hessian,
            MatrixKind::Opg,
            MatrixKind::GmmWeight,
            MatrixKind::GmmBread,
        ];
        let mut names = std::collections::HashSet::new();
        for matrix in kinds {
            assert!(
                names.insert(matrix.as_str()),
                "duplicate {}",
                matrix.as_str()
            );
            let err = CommonError::NearSingularMatrix { matrix };
            let report = err.report();
            assert_eq!(report.code(), ErrorCode::MatrixNearSingular);
            assert!(report.validate().is_ok());
            assert_eq!(err.to_string(), report.message());
        }
    }

    #[test]
    fn internal_error_drops_the_trailing_period_of_its_detail() {
        let err = CommonError::internal("something broke.");
        let report = err.report();
        assert!(report.validate().is_ok());
        assert_eq!(
            report.message(),
            "An internal error occurred: something broke. This should not happen."
        );
        assert_eq!(err.to_string(), report.message());
    }
}
