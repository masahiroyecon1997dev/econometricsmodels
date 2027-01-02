//! `MleError`（Logit/Probit/Tobit共有のエラー型）。バリアントの方針はファサード`common.rs`のモジュールdoc参照。

use thiserror::Error;

use crate::nonlinear::common::MAX_DISTANCE_TO_MAXIMUM;
use crate::shared::error::{CommonError, ErrorInfo, MatrixKind};
use crate::shared::error_catalog::{ErrorCode, ErrorReport, Stage};
use crate::shared::validation::{MAX_ITER_LIMIT, MAX_ITER_MIN};

/// Logit/Probit/Tobitの計算過程で発生しうるエラー。
///
/// `engine`はPyO3を知らないため、Python例外への変換は`engine_pybind`側で行う
/// （`.claude/rules/rust-style.md`「エラーハンドリング」参照）。
#[derive(Debug, Clone, Error, PartialEq)]
pub enum MleError {
    /// 系統をまたいで共通のバリデーション・計算エラー（`CommonError`参照）。
    #[error(transparent)]
    Common(#[from] CommonError),

    /// `raise_on_non_convergence=true`（既定）かつ`max_iter`回で収束しなかった。
    #[error("{}", self.catalog_message())]
    NonConvergence { n_iter: usize },

    /// ソルバーの停止基準は満たしたが、停止点が最尤解から遠い（`distance`が
    /// `MAX_DISTANCE_TO_MAXIMUM`を超える）。`max_iter`を増やしても直らないので`NonConvergence`と分ける。
    #[error("{}", self.catalog_message())]
    StoppedShortOfMaximum { n_iter: usize, distance: f64 },

    /// `max_iter`が`1..=MAX_ITER_LIMIT`の範囲外。
    #[error("{}", self.catalog_message())]
    InvalidMaxIter { max_iter: i64 },

    /// `tol`が0以下、またはNaN・無限大。勾配ノルムに基づく収束判定`‖∇ℓ(θ)‖ < tol`が
    /// 理論上満たされない（NaNは常に偽、`0`以下は到達不能）ため、常に`max_iter`まで反復して
    /// `NonConvergence`（または`converged=false`）になる（`InvalidMaxIter`と同じ形の
    /// 早期バリデーション）。
    #[error("{}", self.catalog_message())]
    InvalidTol { tol: f64 },

    /// Hessianが特異で逆行列が計算できない。Newton法のステップ求解中（収束前の任意の点）、
    /// および収束点での観測情報行列・サンドイッチ型・クラスターロバストSE計算
    /// （いずれもHessianの逆行列を使う）の両方で発生しうる。
    #[error("{}", self.catalog_message())]
    SingularHessian,

    /// OPG（`Σᵢ sᵢsᵢ'`、outer product of gradients）行列が特異で逆行列が計算できない。
    /// `cov_type="opg"`（BHHH）でのみ発生しうる。Hessianではなくスコアの外積和が
    /// 特異という別の原因のため、`SingularHessian`とは区別する。
    #[error("{}", self.catalog_message())]
    SingularOpgMatrix,

    /// Tobit専用: 最適化前のランク判定（直交座標`Q`の分解、`tobit::coordinates`参照）で、設計行列が
    /// 特異（完全な多重共線性等）と分かった。
    /// `SingularHessian`（最適化中・収束後のHessianの逆行列計算）とは、Newton法が
    /// 一度も反復していない段階で発生しうる点・Hessianを一切評価していない点が異なるため
    /// 区別する（`SingularOpgMatrix`を`SingularHessian`と区別しているのと同じ考え方）。
    #[error("{}", self.catalog_message())]
    SingularDesignMatrix { columns: Vec<String> },

    /// Tobit専用: 打ち切り境界が両方とも`None`（少なくとも片側の指定が必要）。
    #[error("{}", self.catalog_message())]
    CensoringBoundsMissing,

    /// Tobit専用: 両側の境界が有限で、下限が上限以上（`lower >= upper`）。
    #[error("{}", self.catalog_message())]
    CensoringBoundsNotOrdered { lower: f64, upper: f64 },

    /// Tobit専用: 指定された境界にNaNまたは無限大が含まれる。
    #[error("{}", self.catalog_message())]
    CensoringBoundNotFinite {
        lower: Option<f64>,
        upper: Option<f64>,
    },

    /// Logit/Probit専用: `y`（被説明変数）が`{0.0, 1.0}`の2値でない値を含む。
    ///
    /// statsmodelsの`Logit`はコンストラクタ時点で単位区間`[0,1]`を要求する
    /// （比率データ／frequency weights的な用途も許容する設計）が、本実装は
    /// 常に真の2値アウトカムのみを想定するため、より厳格に`{0.0, 1.0}`の完全一致を
    /// 要求する。Tobit専用の境界エラー（`CensoringBoundsMissing`等）
    /// と対称的に、Tobit（連続な打ち切り被説明変数）の`fit()`はこのバリアントを
    /// 構築しない（`common.rs`のモジュールdocコメント「別のenumに分離せず同じ`MleError`に
    /// 含める」の方針通り）。
    #[error("{}", self.catalog_message())]
    InvalidBinaryY {
        /// 被説明変数の列名。
        column: String,
        row: usize,
        value: f64,
    },

    /// Tobit専用: `y`の実測値が、指定された打ち切り境界の範囲外にある行を含む。
    ///
    /// `CensoringBoundsMissing`/`CensoringBoundsNotOrdered`/`CensoringBoundNotFinite`（境界の指定自体が不正）とは異なり、境界の指定自体は
    /// 妥当だが実測`y`との整合性が取れないケース（`lower`指定時に`y < lower`の行がある、
    /// または`upper`指定時に`y > upper`の行がある）。`InvalidBinaryY`と同型の
    /// 「行番号+値」パターンで、`TobitInput::from_columns`が構築する
    /// （`engine/src/nonlinear/tobit.rs`と`tobit/`参照）。
    #[error("{}", self.catalog_message())]
    YOutOfCensoringBounds {
        /// 被説明変数の列名。
        column: String,
        row: usize,
        value: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    },

    /// Tobit専用: 非打ち切り観測（`y`が`lower`/`upper`いずれの境界にも一致しない、
    /// 厳密に内部の観測）が1件も無い。
    ///
    /// **厳密な非識別条件は「打ち切りカテゴリ（`y==lower` vs `y==upper`）が`x`の線形結合で
    /// 完全分離可能」であること**（Logit/Probitの完全分離と同型の現象。分離可能な`β`の
    /// 方向に沿って`σ→0`とすると、各観測の対数尤度が`log Φ(±∞)=0`に近づき、尤度の上限
    /// （有限値）には到達するが真に最大化する有限の`(β,σ)`が存在しない）。「非打ち切り
    /// 観測が0件」はこの分離が**必ず**成立する（分離を妨げる内部観測が存在しないため）
    /// 十分条件だが、逆に「0件でなければ常に識別可能」という必要条件ではない——理論上は
    /// 非打ち切り観測が0件でも、打ち切りカテゴリが`x`で分離不能な配置（例: 同一の`x`が
    /// 異なるカテゴリに属する）であれば有限のMLEが存在しうる。
    /// 連続変数`x`でこの非分離配置が実務データに現れることは考えにくいため、実装は
    /// 「0件なら一律エラー」という保守的な単純化を採用している（分離可能性を厳密に
    /// 判定するロジック——線形計画法的な実行可能性判定に相当——は複雑さに見合わないと
    /// 判断した）。
    ///
    /// [`SeparationDetected`](Self::SeparationDetected)（Logit/Probitの準/完全分離）と
    /// 同様の「有限のMLEが存在しない」病理だが、Tobitでは係数が±∞へ発散せず`σ`が小さくなる
    /// 形で退化するため、Logit/Probitの分離検出（`nonlinear::separation`）では捕捉できない。実測で確認済み: 全件打ち切りデータ（`x`が単調増加で
    /// 完全分離が成立するケース）で`fit()`が`converged=true`のまま統計的に無意味な
    /// 巨大SE（標準誤差が実測で100万倍オーダー）を返す退化収束を起こす。参照実装
    /// `survival::survreg`（`AER::tobit`のエンジン）は同種のデータで初期反復に失敗し
    /// エラーを返す（"initial iteration failed"）。`fit()`冒頭でのバリデーションとして
    /// 早期に検出する（`docs/spec/tobit-spec.md`1章「非識別データの検出」参照）。
    #[error("{}", self.catalog_message())]
    NoUncensoredObservations {
        lower: Option<f64>,
        upper: Option<f64>,
    },

    /// Logit/Probit専用: データが完全分離または準完全分離している。説明変数の線形結合が
    /// （全観測または一部の観測について）2値の被説明変数を完全に予測するため、有限の
    /// 最尤推定量は存在せず、係数が発散する方向に尤度が増え続ける。
    ///
    /// 収束後に`nonlinear::separation`が厳密に判定する（`Zθ ≥ 0`かつどれかが厳密に正となる`θ`が
    /// 存在するか、という線形計画）。閾値を持たないため標本サイズ・説明変数の数・リンク関数に
    /// 依らず、分離は「疑い」ではなく確定した事実として扱う。
    ///
    /// 旧来の標準化パラメータのL2ノルム（閾値`100`）による検出は、この判定に置き換えて廃止した。
    /// ノルムは分離の有無ではなく停止時のマージンと点の幾何配置で決まる量で、小標本（`n≲20`）
    /// では分離解を見逃し、強い多重共線性では有限のMLEを誤って棄却していた。
    ///
    /// `Tobit`では発火しない（[`CensoringSeparationDetected`](Self::CensoringSeparationDetected)参照）。
    #[error("{}", self.catalog_message())]
    SeparationDetected,

    /// Tobit専用: 打ち切りの有無が説明変数の線形結合で（準）完全に分離している。係数の変化方向`θ`で
    /// 非打ち切り観測の`xᵢ'θ`が全て0、左打ち切りが`≤0`・右打ち切りが`≥0`で、どれかが厳密な不等号に
    /// なるものがあると、`β+tθ`に沿って非打ち切りの項は変わらず打ち切りの項だけが増え続けるので、
    /// 有限の最尤推定量は存在しない。収束後ではなく最適化の前に`nonlinear::separation`が厳密に判定する
    /// （`SeparationDetected`と同じ線形計画、行だけが違う）。
    ///
    /// `SeparationDetected`と別にするのは、分離する対象が被説明変数そのものではなく打ち切りの有無で、
    /// 利用者向けのメッセージが変わるため。
    #[error("{}", self.catalog_message())]
    CensoringSeparationDetected,

    /// Tobit専用: 非打ち切りの観測を厳密に当てはめる係数があり、打ち切られた観測がその当てはめと
    /// 矛盾しない（`σ→0`で尤度が非有界になり、有限の最尤推定量が存在しない）。非打ち切りの観測数が
    /// 設計行列のランク以下のとき、または非打ち切りの`y`がノイズなしで`x`の線形結合のときに起きる。
    /// 収束後ではなく最適化の前に`nonlinear::separation`が厳密に判定する。
    #[error("{}", self.catalog_message())]
    LikelihoodUnbounded,

    /// Tobit専用: `target="expected_uncensored"`（`E[y|lower<y<upper,x]`）の非打ち切り区間の幅
    /// `(upper-lower)/σ̂`が小さすぎ（`MIN_UNCENSORED_WIDTH_RATIO`未満）、`W=Φ(zb)-Φ(za)`で
    /// 割る量が桁落ちで信頼できない（`w`の相対誤差が約`12ε/δ⁴`、デルタ法の`s`はさらに悪い）。
    /// 推定済みの`σ̂`で決まる条件で入力そのものは不正ではないため`ComputationError`
    /// （`ValidationError`ではない）。`lower`/`upper`が`None`の片側打ち切りでは発生しない。
    #[error("{}", self.catalog_message())]
    UncensoredIntervalTooNarrow { lower: f64, upper: f64, sigma: f64 },

    /// Heckmanの最尤推定専用: 2つの誤差の相関の推定値`ρ̂`が境界`±1`に向かい、`|atanh ρ̂|`が上限を
    /// 超えた。尤度が`ρ = ±1`に向かって増え続けていて内点の最大点が無く、漸近的な標準誤差も
    /// 使えない。
    #[error("{}", self.catalog_message())]
    SelectionCorrelationAtBound {
        /// 打ち切った点の`ρ̂`
        rho: f64,
    },

    /// `bfgs`/`lbfgs`のline search（`MoreThuenteLineSearch`）が、収束判定を一度も満たさない
    /// まま目的関数・勾配の評価回数の総枠（`BudgetedProblem`）を使い切った。
    ///
    /// **背景**: `bfgs`（自前実装`FaerBfgs`）・`lbfgs`（自前実装`FaerLbfgs`。
    /// 導入当初はargmin組み込み`LBFGS`だった）はいずれも、line searchを走らせる内側
    /// `Executor`に（当時は）反復回数の上限を設定しておらず（argminの既定値
    /// `u64::MAX`）、`MoreThuenteLineSearch`自体もステップ幅の上限（`stpmax`）を設定して
    /// いない。探索方向・勾配の組み合わせが退化し、line search内部の収束判定
    /// （`info`フラグ1〜6のいずれか）もNaN/Infガードも一度も発火しない状況に嵌ると、
    /// この内側ループは理論上終了しない（devビルドで80分超のCPU時間を消費し続ける
    /// ケースを実測で確認済み）。`BudgetedProblem`による評価回数の総枠は、この
    /// 退化状況を有限時間で検出しエラーに変換するための安全弁。`lbfgs`が当時argmin
    /// 組み込みだった間は、フォーク不可能な固定バージョン依存を変更せずに保護する
    /// 手段でもあった（`FaerLbfgs`に置き換えた後も、`LINE_SEARCH_MAX_ITERS`
    /// による個別のline search反復上限とは別の、複数のline search呼び出しを横断する
    /// 粗い安全網として引き続き適用する）。
    ///
    /// メッセージは「objective/gradient」の評価回数と表現しているが、実際には
    /// `newton`のHessian評価（最適化ループ内で毎反復呼ばれる分。収束後1回だけの最終
    /// Hessian評価は`BudgetedProblem::into_inner`でバジェット対象から除外している）も
    /// 同じ総枠を共有する。`newton`は`MAX_LM_ATTEMPTS`で頭打ちのLMラダーによりこの
    /// バリアントが実質発火しないため、メッセージは主な発火源である`bfgs`/`lbfgs`の
    /// line search（cost/gradient評価）に絞って表現している。
    #[error("{}", self.catalog_message())]
    EvaluationBudgetExceeded { budget: u64 },

    /// 1回のline searchが、反復の上限`max_iters`回で収束しなかった（`lbfgs`）。
    #[error("{}", self.catalog_message())]
    LineSearchFailed { max_iters: u64 },

    /// 完全分離・準完全分離が無いことを、線形計画が数値的に完了せず確認できなかった。
    /// `detail`は原因（開発者向け。利用者に見せるメッセージには含めない）。
    #[error("{}", self.catalog_message())]
    SeparationCheckFailed { detail: String },

    /// カテゴリの`y`（順序モデル・多項ロジット）: 値が整数でない行がある（最初の1行）。元の整数を一意に決められる
    /// 絶対値`2^53-1`以下の整数だけを整数とみなし、それを超える値も同じエラーにする（`2^53`以上では
    /// 別の整数が同じ`f64`に丸まりうるので、カテゴリの数も連続性も判定できないため）。
    #[error("{}", self.catalog_message())]
    OutcomeNotInteger {
        /// 被説明変数の列名。
        column: String,
        row: usize,
        value: f64,
    },

    /// カテゴリの`y`: 異なる値の数が手法の範囲（`min_categories..=max_categories`）の外。
    /// 値が1種類（定数の`y`）は対象外で、手法横断の`OutcomeConstant`に任せる。
    #[error("{}", self.catalog_message())]
    OutcomeCategoryCountOutOfRange {
        /// 被説明変数の列名。
        column: String,
        n_categories: usize,
        min_categories: usize,
        max_categories: usize,
    },

    /// カテゴリの`y`（順序モデル・多項ロジット）: コードが連続していない（欠番がある）。欠番を自動で
    /// 詰めないのは、空のカテゴリ（データの誤りの可能性）を隠し、閾値の名前や方程式のキーが利用者の
    /// コードとずれるため。
    #[error("{}", self.catalog_message())]
    OutcomeCategoriesNotConsecutive {
        /// 被説明変数の列名。
        column: String,
        /// 欠けている最小のコード。
        missing: i64,
        lowest: i64,
        highest: i64,
    },

    /// 順序モデル: `x`の列名が閾値の名前（隣り合う2つのコードを`|`でつないだもの）と同じ。
    /// 閾値の名前は`y`のコードで決まるので、衝突した`x`の列名（`x`の並びで最初のもの）を返す。
    #[error("{}", self.catalog_message())]
    CutpointNameCollision {
        /// 衝突した`x`の列名。
        column: String,
    },

    /// 順序モデル: `x`に（丸め誤差の範囲で）定数の列がある。閾値が常に切片の役割をするので、
    /// 定数列は常に推定できない（FEの`RegressorConstant`と同じ構造）。該当する列を全て、`x`の並び順で持つ。
    #[error("{}", self.catalog_message())]
    RegressorConstantWithCutpoints { columns: Vec<String> },

    /// 多項ロジット: 指定した基準カテゴリが`y`のコードに無い。`lowest`・`highest`は`y`のコードの
    /// 最小・最大（欠番の検査の後なので、この範囲の整数は全て`y`に現れる）。
    #[error("{}", self.catalog_message())]
    BaseCategoryNotInOutcome {
        /// 被説明変数の列名。
        column: String,
        base_category: i64,
        lowest: i64,
        highest: i64,
    },

    /// Heckman専用: 選択の指示（`selected`）が`{0.0, 1.0}`以外の値を含む（最初の1行）。`InvalidBinaryY`と
    /// 同じ`code`で、引数名（`selected`）だけが違う。
    #[error("{}", self.catalog_message())]
    InvalidSelectionIndicator {
        /// 選択の指示の列名。
        column: String,
        row: usize,
        value: f64,
    },

    /// Heckman専用: 選択の指示が全行で0、または全行で1。
    #[error("{}", self.catalog_message())]
    SelectionIndicatorConstant {
        /// 選択の指示の列名。
        column: String,
    },

    /// Heckman専用: 選択式の説明変数が、全てアウトカム式の説明変数にも含まれる（除外制約が無い）。
    #[error("{}", self.catalog_message())]
    ExclusionRestrictionMissing,

    /// 方程式を2本持つ手法（Heckman）で、どちらの式で起きた失敗かを`stage`で示す。`code`と`params`は
    /// 原因のもの。[`MleError::in_stage`]で作る。
    #[error("{}", self.catalog_message())]
    InStage { stage: Stage, source: Box<MleError> },
}

impl ErrorInfo for MleError {
    fn report(&self) -> ErrorReport {
        match self {
            Self::Common(common) => common.report(),
            Self::InvalidMaxIter { max_iter } => ErrorReport::new(ErrorCode::MaxIterOutOfRange)
                .param("value", *max_iter)
                .param("min", MAX_ITER_MIN)
                .param("max", MAX_ITER_LIMIT),
            Self::InvalidTol { tol } => ErrorReport::new(ErrorCode::ToleranceNotPositiveFinite)
                .param("option", "tol")
                .param("value", *tol),
            Self::NonConvergence { n_iter } => ErrorReport::new(ErrorCode::NotConverged)
                .param("n_iter", *n_iter)
                .param("iter_option", "max_iter"),
            Self::StoppedShortOfMaximum { n_iter, distance } => {
                ErrorReport::new(ErrorCode::OptimizerStoppedShortOfMaximum)
                    .param("n_iter", *n_iter)
                    .param("distance", *distance)
                    .param("limit", MAX_DISTANCE_TO_MAXIMUM)
            }
            Self::SingularHessian => ErrorReport::new(ErrorCode::MatrixNearSingular)
                .param("matrix", MatrixKind::Hessian.as_str()),
            Self::SingularOpgMatrix => ErrorReport::new(ErrorCode::MatrixNearSingular)
                .param("matrix", MatrixKind::Opg.as_str()),
            Self::SingularDesignMatrix { columns } => {
                ErrorReport::new(ErrorCode::DesignMatrixSingular).param("columns", columns.clone())
            }
            Self::SeparationDetected => ErrorReport::new(ErrorCode::SeparationDetected),
            Self::CensoringSeparationDetected => {
                ErrorReport::new(ErrorCode::CensoringSeparationDetected)
            }
            Self::LikelihoodUnbounded => ErrorReport::new(ErrorCode::LikelihoodUnbounded),
            Self::SelectionCorrelationAtBound { rho } => {
                ErrorReport::new(ErrorCode::SelectionCorrelationAtBound).param("rho", *rho)
            }
            Self::UncensoredIntervalTooNarrow {
                lower,
                upper,
                sigma,
            } => ErrorReport::new(ErrorCode::UncensoredIntervalTooNarrow)
                .param("lower", *lower)
                .param("upper", *upper)
                .param("sigma", *sigma),
            Self::EvaluationBudgetExceeded { budget } => {
                ErrorReport::new(ErrorCode::LineSearchFailed).param("n_evaluations", *budget)
            }
            Self::LineSearchFailed { max_iters } => {
                ErrorReport::new(ErrorCode::LineSearchFailed).param("n_evaluations", *max_iters)
            }
            Self::SeparationCheckFailed { .. } => {
                ErrorReport::new(ErrorCode::SeparationCheckFailed)
            }
            Self::CensoringBoundsMissing => ErrorReport::new(ErrorCode::CensoringBoundsMissing),
            Self::CensoringBoundsNotOrdered { lower, upper } => {
                ErrorReport::new(ErrorCode::CensoringBoundsNotOrdered)
                    .param("lower", *lower)
                    .param("upper", *upper)
            }
            Self::CensoringBoundNotFinite { lower, upper } => {
                ErrorReport::new(ErrorCode::CensoringBoundNotFinite)
                    .param("lower", *lower)
                    .param("upper", *upper)
            }
            Self::InvalidBinaryY { column, row, value } => {
                ErrorReport::new(ErrorCode::OutcomeNotBinary)
                    .param("column", column.as_str())
                    .param("argument", "y")
                    .param("data_argument", "data")
                    .param("row", *row)
                    .param("value", *value)
            }
            Self::YOutOfCensoringBounds {
                column,
                row,
                value,
                lower,
                upper,
            } => ErrorReport::new(ErrorCode::OutcomeOutsideCensoringBounds)
                .param("column", column.as_str())
                .param("argument", "y")
                .param("data_argument", "data")
                .param("row", *row)
                .param("value", *value)
                .param("lower", *lower)
                .param("upper", *upper),
            Self::NoUncensoredObservations { lower, upper } => {
                ErrorReport::new(ErrorCode::NoUncensoredObservations)
                    .param("lower", *lower)
                    .param("upper", *upper)
            }
            Self::OutcomeNotInteger { column, row, value } => {
                ErrorReport::new(ErrorCode::OutcomeNotInteger)
                    .param("column", column.as_str())
                    .param("argument", "y")
                    .param("data_argument", "data")
                    .param("row", *row)
                    .param("value", *value)
            }
            Self::OutcomeCategoryCountOutOfRange {
                column,
                n_categories,
                min_categories,
                max_categories,
            } => ErrorReport::new(ErrorCode::OutcomeCategoryCountOutOfRange)
                .param("column", column.as_str())
                .param("argument", "y")
                .param("data_argument", "data")
                .param("n_categories", *n_categories)
                .param("min_categories", *min_categories)
                .param("max_categories", *max_categories),
            Self::OutcomeCategoriesNotConsecutive {
                column,
                missing,
                lowest,
                highest,
            } => ErrorReport::new(ErrorCode::OutcomeCategoriesNotConsecutive)
                .param("column", column.as_str())
                .param("argument", "y")
                .param("data_argument", "data")
                .param("missing", *missing)
                .param("lowest", *lowest)
                .param("highest", *highest),
            Self::CutpointNameCollision { column } => {
                ErrorReport::new(ErrorCode::CutpointNameCollision)
                    .param("column", column.as_str())
                    .param("argument", "x")
                    .param("data_argument", "data")
            }
            Self::RegressorConstantWithCutpoints { columns } => {
                ErrorReport::new(ErrorCode::RegressorConstantWithCutpoints)
                    .param("argument", "x")
                    .param("data_argument", "data")
                    .param("columns", columns.clone())
            }
            Self::BaseCategoryNotInOutcome {
                column,
                base_category,
                lowest,
                highest,
            } => ErrorReport::new(ErrorCode::BaseCategoryNotInOutcome)
                .param("column", column.as_str())
                .param("argument", "y")
                .param("data_argument", "data")
                .param("base_category", *base_category)
                .param("lowest", *lowest)
                .param("highest", *highest),
            Self::InvalidSelectionIndicator { column, row, value } => {
                ErrorReport::new(ErrorCode::OutcomeNotBinary)
                    .param("column", column.as_str())
                    .param("argument", "selected")
                    .param("data_argument", "data")
                    .param("row", *row)
                    .param("value", *value)
            }
            Self::SelectionIndicatorConstant { column } => {
                ErrorReport::new(ErrorCode::SelectionIndicatorConstant)
                    .param("column", column.as_str())
                    .param("argument", "selected")
                    .param("data_argument", "data")
            }
            Self::ExclusionRestrictionMissing => {
                ErrorReport::new(ErrorCode::ExclusionRestrictionMissing)
                    .param("argument", "x_select")
                    .param("other_argument", "x")
            }
            Self::InStage { stage, source } => source.report().with_stage(stage.clone()),
        }
    }
}

impl MleError {
    /// このエラーを、起きた式（`stage`）つきで包む。`stage`を付けられない`code`（設定値の範囲違反等）は
    /// 包まずそのまま返す。
    pub(crate) fn in_stage(self, stage: Stage) -> Self {
        if !self.report().code().spec().stage_allowed {
            return self;
        }
        Self::InStage {
            stage,
            source: Box::new(self),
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

    use crate::shared::error::ClusterSetting;

    #[test]
    fn mle_cataloged_variants_display_the_catalog_message_and_common_delegates() {
        let nan_tol = MleError::InvalidTol { tol: f64::NAN };
        assert_eq!(
            nan_tol.to_string(),
            "tol must be a positive finite number, got nan."
        );
        assert_eq!(
            MleError::InvalidTol { tol: f64::INFINITY }.to_string(),
            "tol must be a positive finite number, got inf."
        );
        let max_iter = MleError::InvalidMaxIter {
            max_iter: MAX_ITER_LIMIT + 1,
        };
        assert_eq!(max_iter.to_string(), max_iter.report().message());
        let wrapped = MleError::Common(CommonError::InvalidHacBandwidth {
            bandwidth: 9.0,
            n: 9,
        });
        assert_eq!(wrapped.report().code(), ErrorCode::HacBandwidthOutOfRange);
    }

    #[test]
    fn option_range_errors_map_to_catalog_codes_with_valid_params() {
        let max_iter = MleError::InvalidMaxIter { max_iter: 0 }.report();
        assert_eq!(max_iter.code(), ErrorCode::MaxIterOutOfRange);
        assert!(max_iter.validate().is_ok());

        let tol = MleError::InvalidTol { tol: -1.0 }.report();
        assert_eq!(tol.code(), ErrorCode::ToleranceNotPositiveFinite);
        assert!(tol.validate().is_ok());
        assert_eq!(
            tol.message(),
            "tol must be a positive finite number, got -1.0."
        );
    }

    #[test]
    fn numerical_errors_map_to_catalog_codes_with_valid_params() {
        let cases = [
            (
                MleError::NonConvergence { n_iter: 35 },
                ErrorCode::NotConverged,
                "The optimizer did not converge after 35 iteration(s).",
            ),
            (
                MleError::StoppedShortOfMaximum {
                    n_iter: 2,
                    distance: 0.25,
                },
                ErrorCode::OptimizerStoppedShortOfMaximum,
                "The optimizer stopped after 2 iteration(s) without reaching the maximum of the likelihood: the estimated distance to the maximum is 0.25 standard errors, and at most 0.01 is accepted.",
            ),
            (
                MleError::SingularHessian,
                ErrorCode::MatrixNearSingular,
                "A matrix needed to compute the estimates or their covariance is numerically singular.",
            ),
            (
                MleError::SingularOpgMatrix,
                ErrorCode::MatrixNearSingular,
                "A matrix needed to compute the estimates or their covariance is numerically singular.",
            ),
            (
                MleError::SingularDesignMatrix {
                    columns: vec!["x1".to_string(), "x2".to_string()],
                },
                ErrorCode::DesignMatrixSingular,
                "The design matrix is singular: the columns 'x1', 'x2' are perfectly collinear.",
            ),
            (
                MleError::EvaluationBudgetExceeded { budget: 4000 },
                ErrorCode::LineSearchFailed,
                "The optimizer's line search did not converge.",
            ),
            (
                MleError::LineSearchFailed { max_iters: 100 },
                ErrorCode::LineSearchFailed,
                "The optimizer's line search did not converge.",
            ),
            (
                MleError::SeparationCheckFailed {
                    detail: "x".to_string(),
                },
                ErrorCode::SeparationCheckFailed,
                "The check for separation in the data could not be completed.",
            ),
        ];
        for (err, code, message) in cases {
            let report = err.report();
            assert_eq!(report.code(), code);
            assert!(report.validate().is_ok());
            assert_eq!(report.message(), message);
            assert_eq!(err.to_string(), message);
        }
        let matrices: Vec<_> = [MleError::SingularHessian, MleError::SingularOpgMatrix]
            .iter()
            .map(|e| e.report().all_params())
            .collect();
        assert_ne!(matrices[0], matrices[1]);
        for err in [
            MleError::SeparationDetected,
            MleError::CensoringSeparationDetected,
            MleError::LikelihoodUnbounded,
            MleError::SelectionCorrelationAtBound { rho: 1.0 },
            MleError::UncensoredIntervalTooNarrow {
                lower: 0.0,
                upper: 0.001,
                sigma: 1.0,
            },
        ] {
            let report = err.report();
            assert!(report.validate().is_ok());
            assert_eq!(err.to_string(), report.message());
        }
    }

    #[test]
    fn outcome_and_censoring_errors_map_to_catalog_codes_with_valid_params() {
        let cases = [
            (
                MleError::InvalidBinaryY {
                    column: "y".to_string(),
                    row: 3,
                    value: 1.5,
                },
                ErrorCode::OutcomeNotBinary,
                "The outcome at row 3 (0-based) of column 'y' (given as y) in data must be 0 or 1, got 1.5.",
            ),
            (
                MleError::CensoringBoundsMissing,
                ErrorCode::CensoringBoundsMissing,
                "Both censoring bounds are None.",
            ),
            (
                MleError::CensoringBoundsNotOrdered {
                    lower: 2.0,
                    upper: 1.0,
                },
                ErrorCode::CensoringBoundsNotOrdered,
                "lower (2.0) must be less than upper (1.0).",
            ),
            (
                MleError::CensoringBoundNotFinite {
                    lower: Some(f64::NAN),
                    upper: None,
                },
                ErrorCode::CensoringBoundNotFinite,
                "The censoring bounds must be finite numbers or None, got lower=nan, upper=None.",
            ),
            (
                MleError::YOutOfCensoringBounds {
                    column: "y".to_string(),
                    row: 1,
                    value: -1.0,
                    lower: Some(0.0),
                    upper: None,
                },
                ErrorCode::OutcomeOutsideCensoringBounds,
                "The outcome at row 1 (0-based) of column 'y' (given as y) in data is -1.0, outside the censoring bounds (lower=0.0, upper=None).",
            ),
            (
                MleError::NoUncensoredObservations {
                    lower: Some(0.0),
                    upper: Some(1.0),
                },
                ErrorCode::NoUncensoredObservations,
                "No observation lies strictly between the censoring bounds (lower=0.0, upper=1.0), so the model cannot be identified.",
            ),
            (
                MleError::OutcomeNotInteger {
                    column: "y".to_string(),
                    row: 2,
                    value: 1.5,
                },
                ErrorCode::OutcomeNotInteger,
                "The outcome at row 2 (0-based) of column 'y' (given as y) in data must be a whole number small enough to code a category exactly, got 1.5.",
            ),
            (
                MleError::OutcomeCategoryCountOutOfRange {
                    column: "y".to_string(),
                    n_categories: 2,
                    min_categories: 3,
                    max_categories: 30,
                },
                ErrorCode::OutcomeCategoryCountOutOfRange,
                "Column 'y' (given as y) in data has 2 categories (distinct values), but this model needs from 3 to 30.",
            ),
            (
                MleError::OutcomeCategoriesNotConsecutive {
                    column: "y".to_string(),
                    missing: -1,
                    lowest: -2,
                    highest: 1,
                },
                ErrorCode::OutcomeCategoriesNotConsecutive,
                "The categories in column 'y' (given as y) in data must be consecutive integers from -2 to 1, but -1, the smallest missing code, does not occur.",
            ),
            (
                MleError::CutpointNameCollision {
                    column: "1|2".to_string(),
                },
                ErrorCode::CutpointNameCollision,
                "Column '1|2' (given as x) in data has the same name as a cutpoint; cutpoints are named after the 2 categories they separate, for example 1|2.",
            ),
            (
                MleError::RegressorConstantWithCutpoints {
                    columns: vec!["c".to_string(), "d".to_string()],
                },
                ErrorCode::RegressorConstantWithCutpoints,
                "These columns of x in data have the same value in every row up to rounding: 'c', 'd'. Their coefficients cannot be told apart from a shift of the cutpoints, which take the place of an intercept.",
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
    fn mle_error_messages_are_human_readable() {
        // 6種の共通バリアント（DimensionMismatch等）のメッセージ検証は
        // `engine::shared::error`側のテストに集約済み。ここではnonlinear固有の
        // バリアントに加え、`Common`が`CommonError`のDisplayをtransparentに転送する
        // ことだけを確認する。
        assert_eq!(
            MleError::InvalidMaxIter { max_iter: 0 }.to_string(),
            "max_iter must be an integer from 1 to 10000, got 0."
        );
        assert_eq!(
            MleError::CensoringBoundsNotOrdered {
                lower: 10.0,
                upper: 5.0,
            }
            .to_string(),
            "lower (10.0) must be less than upper (5.0)."
        );
        assert_eq!(
            MleError::Common(CommonError::MissingClusterColumn {
                setting: ClusterSetting::CovType,
            })
            .to_string(),
            r#"cov_type="cluster" requires the cluster option, the column that identifies the clusters."#
        );
    }

    #[test]
    fn mle_error_implements_partial_eq() {
        assert_eq!(MleError::SingularHessian, MleError::SingularHessian);
        assert_ne!(MleError::SingularHessian, MleError::SingularOpgMatrix);
        assert_ne!(
            MleError::Common(CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 1
            }),
            MleError::Common(CommonError::InsufficientClusters {
                setting: ClusterSetting::CovType,
                g: 0
            })
        );
        assert_eq!(
            MleError::NonConvergence { n_iter: 35 },
            MleError::NonConvergence { n_iter: 35 }
        );
        assert_ne!(
            MleError::NonConvergence { n_iter: 35 },
            MleError::NonConvergence { n_iter: 10 }
        );
    }

    #[test]
    fn heckman_variants_map_to_catalog_codes_and_messages() {
        let cases = [
            (
                MleError::InvalidSelectionIndicator {
                    column: "s".to_string(),
                    row: 2,
                    value: 0.5,
                },
                ErrorCode::OutcomeNotBinary,
                "The outcome at row 2 (0-based) of column 's' (given as selected) in data must \
                 be 0 or 1, got 0.5.",
            ),
            (
                MleError::SelectionIndicatorConstant {
                    column: "s".to_string(),
                },
                ErrorCode::SelectionIndicatorConstant,
                "The selection indicator in column 's' (given as selected) in data has the same \
                 value in every row, so there is no selection to model.",
            ),
            (
                MleError::ExclusionRestrictionMissing,
                ErrorCode::ExclusionRestrictionMissing,
                "x_select has no column that is not also in x, so there is no exclusion \
                 restriction.",
            ),
        ];
        for (err, code, message) in cases {
            let report = err.report();
            assert_eq!(report.code(), code);
            assert!(report.validate().is_ok());
            assert_eq!(err.to_string(), message);
        }
    }

    #[test]
    fn in_stage_wraps_only_codes_that_can_carry_a_stage() {
        let wrapped = MleError::SeparationDetected.in_stage(Stage::SelectionEquation);
        let report = wrapped.report();
        assert!(report.validate().is_ok());
        assert_eq!(report.stage(), Some(&Stage::SelectionEquation));
        assert!(
            wrapped
                .to_string()
                .starts_with("In the selection equation: ")
        );

        let option = MleError::InvalidTol { tol: -1.0 };
        assert_eq!(
            MleError::InvalidTol { tol: -1.0 }.in_stage(Stage::OutcomeEquation),
            option
        );
    }
}
