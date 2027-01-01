//! REの推定量（`ReEstimator`）。入力データ型（`ReInput`）・分散成分・準偏差変換・`fit`の本体は子モジュール`re/`に置く。
//!
//! `engine`はpolars/PyO3を知らないので、列の抽出は`engine_pybind`が行って`ReInput`に渡す。`ReInput`は
//! `FeInput`と同じ型（`PanelInput`）で、準偏差変換前の生データを持つだけで`faer::Mat`を組み立てない。
//! 2つ目の次元は2-way RE（`ReEffects::TwoWay`）の時間次元で、Driscoll-Kraayの時点列は`ReCovType::Dk.time`で別に渡す。
//!
//! 定義式は`docs/methods/re.md`、導出と実装上の判断は`docs/spec/re-spec.md`が正本。ここには各部品の契約と、
//! コードを読むだけでは分からない理由だけを置く。
//!
//! ## `ReEstimator::fit`のパイプライン
//!
//! `confidence_level`の検査 → 分散成分の推定 → `cov_type`の要件の検査 → θの計算・準偏差変換 →
//! `OlsEstimator::fit_auxiliary`への委譲（`CovType::Classical`。`β̂`・残差を得るだけ） → `cov_type`別の
//! 共分散・F統計量・パネル固有R²・ハウスマン検定の計算。
//!
//! `cov_type`の要件（`check_cov_requirements`）は分散成分の推定の直後に調べる。分散成分の推定が特異行列・
//! 完全適合で失敗したときは、要件の違反があればそちらを返す（singleton・定数の`y`・自由度のエラーは
//! 要件より先のまま）。
//!
//! - **分散成分**（`re-spec.md`3.1節）: σ_ε²は内部FE推定（`FeEstimator`。RE本体と同じ個体効果構造）の
//!   within回帰、σ_u²はbetween回帰（`between_regression`。`OlsEstimator`は経由しない）から求める。
//!   自由度は式を組み立て直さず、委譲先が使った値をそのまま使う。
//! - **推定法**（`VarianceMethod`、3.1.2節）: 既定はSwamy-Arora。`fit_with_variance_method`で
//!   Wallace-Hussain・Amemiyaを選べる。内部FEと準偏差変換以降は推定法によらず共通。
//! - **時間不変の説明変数**を許容する（FEは拒否する）。内部FEには時間変化のある列だけを渡し、
//!   `VarianceComponents.time_varying`がその添字を返す。最終回帰・`df_model`・F統計量・`cov_type`・
//!   between/overall R²は全列、within R²とハウスマン検定は時間変化のある列だけを使う。
//! - **θと準偏差変換**（3.2節）: 1-wayは`T_i`を直接使う式なので不均衡パネルも扱える。2-wayは、バランスなら
//!   3つの重みの閉形式、不均衡なら対称平方根`σ_ε Ω^{-1/2}`の数値積分（`symmetric_root.rs`）。
//! - **切片**: REはFEと違い切片を持つが、`include_intercept=true`は変換されない`1.0`の列を足すので使えない。
//!   `1.0`の列を`y`・`x`と同じθで変換して設計行列の先頭に加え、`include_intercept=false`で委譲する。
//!   `param_names`は`["const", x_names...]`。
//!
//! ## 自由度・標準誤差・F統計量
//!
//! - `df_resid = n - k`・`df_model = k`（`k`は変換済み定数列を含む設計行列の列数）。固定効果ぶんの自由度は
//!   引かない。
//! - 共分散は`cov_type`（`ReCovType`）ごとに`panel_cov_params`（`PanelStructure::RandomEffects`）で計算し直す。
//!   固定効果ダミーが無いので、`extra_df`は0で、HC2・HC3は素のレバレッジ（`shared::covariance::leverages`）。
//!   `Cluster`・`Dk`の補正はfixest型で、`K = df_model`（3.4節）。
//! - t値・p値・信頼区間・F検定の自由度は、`Cluster`なら`G-1`、`Dk`なら`t_periods-1`、それ以外は`df_resid`。
//! - **F統計量は`estimator().f_statistic()`を使わない**（変換済み定数項も検定してしまう）。傾き
//!   `df_model - 1`個のWald検定を`cov_type`の共分散で行い、傾きが無ければ`None`。`linearmodels`の
//!   SST/SSR型は極端な不均衡パネルで負値になるので使わない（3.5節）。
//!
//! ## パネル固有R²（`r_squared_within`/`between`/`overall`）
//!
//! FEと式が違うので`re_r_squared_*`として独自に実装する（3.6節）。
//!
//! - TSSは中心化する。`between`・`overall`の当てはめ値は切片`β0`を含める。
//! - `between`は観測数`T_i`で重み付けする（FEの`fe_r_squared_between`は重みなし）。負値になりうる。
//! - `within`はFEと同じ定義（θ=1のwithin変換）で、内部FEの`within_input()`を再利用する。
//! - 傾きが無い（`df_model==1`）場合と`TSS <= 0.0`は`0.0`。
//!
//! ## ハウスマン検定（`hausman_statistic`/`hausman_p_value`/`hausman_df`）
//!
//! 回帰ベースの検定（`plm::phtest(method = "aux")`相当、`re_hausman_test`。3.7節）。`y*`を、**未変換の`1`**・
//! `X*`・within変換した`X̃`に回帰し、`X̃`の係数が同時にゼロかをWald検定する。
//!
//! - **識別できない`X̃`の列は検定対象から外す**（定数項・`X*`・前の`x̃`の線形結合になる列）。落ちるのは
//!   `x̃`だけで、`hausman_df`は残った列の数。
//! - **共分散はRE本体の`cov_type`に連動する**。`Cluster`・`Dk`は`OlsEstimator`のクラスター共分散
//!   （`String`列で毎回グループ化する）やNewey-West型HACを使わず、整数コード版の
//!   `panel_cluster_cov_params`・`panel_driscoll_kraay_cov_params`で計算する。
//! - **`None`になるのは検定できる傾き係数が無い場合のみ**。補助回帰やWald検定が計算できない場合は
//!   `PanelError::HausmanTestFailed`で`fit()`全体を失敗させる。DKの時点数が足りない入力は、数値的な特異性
//!   判定に任せず、補助回帰の前に`InsufficientDkPeriodsForInference`で弾く。
//!
//! # ファイル構成
//!
//! このファイルは外から見える面（`ReEstimator`の構造体・getter・`fit`と`fit_with_variance_method`の
//! 契約と委譲・再エクスポート）だけを持つ。ロジックは子モジュールに置き、テストは各ロジックと
//! 同じファイルの`mod tests`に置く（`fit`を通すテストと、テストが大きいファイルは
//! `<ファイル名>/tests/`にテーマ別で置く）。
//!
//! - `input.rs`: `ReInput`・`ReEffects`・`ReCovType`
//! - `variance.rs`: Swamy-Arora分散成分、内部のFE推定、エンティティ平均、between回帰
//! - `variance_method.rs`: `VarianceMethod`と、Wallace-Hussain・Amemiyaの分散成分、3法の振り分け
//! - `variance_two_way.rs`: 不均衡パネルの2-wayの分散成分（3法）
//! - `transform.rs`: θの計算と準偏差変換
//! - `symmetric_root.rs`: 不均衡パネルの2-wayのGLS変換（対称平方根の数値積分）
//! - `fit.rs`: `fit`の本体（共分散・F統計量・R²・ハウスマン検定のオーケストレーション）
//! - `r_squared.rs`: within・between・overall R²
//! - `hausman.rs`: ハウスマン検定
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

use faer::Mat;

use crate::linear::ols::OlsEstimator;
use crate::panel::common::PanelError;
use crate::panel::fe::FeAbsorption;
use crate::shared::cov_rank::CovRankBound;
use crate::shared::inference;
use crate::shared::kernel::HacKernel;

mod fit;
mod hausman;
mod input;
mod r_squared;
mod symmetric_root;
#[cfg(test)]
mod test_support;
mod transform;
mod variance;
mod variance_method;
mod variance_two_way;

pub use input::{ReCovType, ReEffects, ReInput};
pub use variance_method::VarianceMethod;

/// REの推定結果。Swamy-Arora分散成分推定→θ計算・準偏差変換
/// →`OlsEstimator::fit_auxiliary`への委譲というパイプラインで
/// `θ変換済み`データの係数推定（`β̂`）を求め、その上で`cov_type`別の標準誤差・t値・
/// p値・信頼区間を計算する。`FeEstimator`と同型の構成——`OlsEstimator`
/// 自身の`std_errors()`/`test_stats()`等は使わず、`ReEstimator`が常に自前で計算し直した
/// 値を保持する（`estimator()`のdocコメント参照。「一部cov_typeだけ`estimator()`委譲・
/// 残りは独自計算」という非対称な設計を避けるため）。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」）。
#[derive(Debug)]
pub struct ReEstimator {
    input: ReInput,
    estimator: OlsEstimator,
    cov_type: ReCovType,
    /// `cov_type`別の標準誤差。
    std_errors: Mat<f64>,
    /// `cov_type`別の係数の分散共分散行列 `(df_model, df_model)`。`std_errors`はこの対角成分の平方根。
    cov_params: Mat<f64>,
    /// `cov_type`別のt統計量。
    test_stats: Mat<f64>,
    /// `cov_type`別のp値（自由度は`df_inference`、`panel-common.md`3.3節）。
    p_values: Mat<f64>,
    /// 信頼区間の下限。
    conf_lower: Mat<f64>,
    /// 信頼区間の上限。
    conf_upper: Mat<f64>,
    /// t検定・信頼区間に使う自由度。`cov_type=Cluster`のとき`G-1`、`Dk`のとき
    /// `t_periods-1`（fixestの`ssc()`既定`t.df="min"`）。それ以外
    /// （Classical/HC1-3）は`df_resid`と同じ値。
    df_inference: usize,
    /// 個体効果の方向（`fit`に渡された`ReEffects`）。
    effects: ReEffects,
    /// 分散成分の推定法（`fit`に渡された`VarianceMethod`、`fit()`は`SwamyArora`）。
    variance_method: VarianceMethod,
    /// 推定した分散成分`σ_ε²`・`σ_u²`と、2-wayの`σ_λ²`（1-wayは`None`）。`σ_u²`・`σ_λ²`は
    /// 負の推定値を0に切り上げた値（`re-spec.md`3.1節）。
    sigma2_eps: f64,
    sigma2_u: f64,
    sigma2_lambda: Option<f64>,
    /// 級内相関`σ_u² / (σ_u² + σ_ε²)`。説明変数の無い1-way（null model）だけ`Some`。2-wayは
    /// 分散の割合が複数定義でき、説明変数があると条件付きの別の量になるので`None`。
    icc: Option<f64>,
    /// 個体方向の準偏差変換の重み`θ_i = 1 - sqrt(σ_ε² / (T_i σ_u² + σ_ε²))`（エンティティのコード順、
    /// `input.entity_labels()`と同順）。2-wayのバランスパネルでは全個体で`θ₁`になる。不均衡の2-wayでは説明用の値で、変換は再現できない。
    theta_by_entity: Vec<f64>,
    /// 時点方向の重み`1 - sqrt(σ_ε² / (N_t σ_λ² + σ_ε²))`（時点のコード順＝時間順）。2-wayの
    /// バランスパネルでは全時点で`θ₂`になる（不均衡は説明用の値）。1-wayは`None`。
    theta_by_time: Option<Vec<f64>>,
    /// 2-wayのときのユニークな時点数（`input.time`、FEの`n_periods`と同じ定義）。1-wayは`None`
    /// （`dk_time`だけの指定でも`None`）。
    n_periods: Option<usize>,
    /// `cov_type=Dk`のとき、実際に使われたバンド幅（`bandwidth`の明示指定値、または未指定時に
    /// `floor(4*(t/100)^(2/9))`で自動計算した値）。`ReCovType::Dk`の`bandwidth`はユーザー指定値の
    /// まま変更しないため別フィールドで保持する。`Dk`以外では`None`。
    dk_bandwidth_used: Option<f64>,
    /// `cov_type=Cluster`のとき、クラスター数`G`（`df_inference`は`G-1`）。`Cluster`以外では`None`。
    n_clusters: Option<usize>,
    /// 残差自由度`n - k`（`re-spec.md`3.3節）。`k`は変換済み定数列を含む設計行列の
    /// 全列数（`estimator.input().k()`）。委譲する`OlsEstimator::fit_auxiliary`には`include_intercept=false`
    /// の入力（切片も含めて`x_all`に組み立て済みのため）を渡すが、`OlsInput::k()`は
    /// `include_intercept`の値によらず設計行列の実際の列数（`x.ncols()`）を返すため、
    /// 追加の計算をせず`estimator.input()`からそのまま導出できる（`linearmodels`ソースの
    /// `df_resid = wy.shape[0] - wx.shape[1]`と同じ値になることを確認済み、`re-spec.md`3.3節）。
    df_resid: usize,
    /// 自由度を消費した総パラメータ数（`= k`。`df_resid + df_model = n`となる対の値、
    /// `FeEstimator::df_model()`の「消費した総自由度」という定義と揃える。F統計量の
    /// 分子自由度（`k - 1`、定数項を除く）とは異なる値なので混同しないこと）。
    df_model: usize,
    /// 傾き係数`df_model - 1`個（定数項を除く）が同時にゼロという帰無仮説のF検定の
    /// `(F統計量, p値)`（`panel-common.md`2.1節）。`estimator().f_statistic()`とは異なりREの切片を正しく
    /// 除外している（モジュールdoc「自由度・標準誤差・F統計量」参照）。傾き係数が無ければ`None`。
    f_test: Option<(f64, f64)>,
    /// パネル固有R²（`panel-common.md`2.3節）。θ=1固定の通常のwithin変換（RE自身の
    /// Swamy-Arora準偏差変換とは無関係）での適合度。`df_model==1`（傾き係数0個）なら
    /// `0.0`（モジュールdoc「パネル固有R²」参照）。
    r_squared_within: f64,
    /// パネル固有R²（`panel-common.md`2.3節）。エンティティ平均への適合度（中心化TSS、
    /// 切片`β0`込みの当てはめ）。`df_model==1`なら`0.0`。
    r_squared_between: f64,
    /// パネル固有R²（`panel-common.md`2.3節）。変換前の元データへの適合度（中心化TSS、
    /// 切片`β0`込みの当てはめ）。`df_model==1`なら`0.0`。
    r_squared_overall: f64,
    /// ハウスマン検定統計量（`re-spec.md`3.7節）。検定できる傾き係数が無い（時間変化のある列が
    /// 0個、または残りがすべて識別できない列）場合は`None`
    /// （モジュールdoc「ハウスマン検定」参照。RE本体の推定結果自体は`None`でも正常に返る）。
    /// 補助回帰の失敗は`None`ではなく`fit()`のエラーになる。
    hausman_statistic: Option<f64>,
    /// `hausman_statistic()`のp値（自由度`hausman_df()`のカイ二乗分布の上側確率）。
    hausman_p_value: Option<f64>,
    /// ハウスマン検定の自由度（検定したスロープ係数の数。時間不変の列と、識別できない列
    /// （バランスパネルで時点間でのみ変わる列）の分だけ`df_model - 1`より小さい）。
    hausman_df: Option<usize>,
}

impl ReEstimator {
    /// 分散成分を推定し、θで準偏差変換した`y`・`x`（切片のための定数列を含む）の最小二乗でREを推定する。
    /// 分散成分の推定法はSwamy-Arora。計算の順序・`cov_type`・自由度はモジュールdoc参照。
    ///
    /// # Errors
    /// - 効果の次元が3つ以上の入力は`CommonError::Internal`（呼び出し側の実装誤り。`engine_pybind`は
    ///   `effects`を2列までに制限する）。
    /// - 水準が1つだけの効果（個体、2-wayは時点も）があれば`PanelError::EffectGroupsTooFew`。
    /// - 分散成分の推定が失敗した場合（内部FE推定のsingleton検出・自由度不足、between回帰の単位数不足
    ///   （`PanelError::EffectGroupsNotAboveCoefficients`）・失敗）は、その`PanelError`をそのまま伝播する。
    /// - 準偏差変換済みデータへの委譲が失敗した場合（観測数不足・特異行列等）は
    ///   `PanelError::QuasiDemeanedRegressionFailed`。
    /// - `cov_type=Cluster`で`groups`が`None`なら`PanelError::ClusterColumnRequired`（`effects`の列で
    ///   補わない）。クラスター数が不足する場合は`CommonError::InsufficientClusters`/
    ///   `InsufficientClustersForInference`（`PanelError::Common`経由）。
    /// - `cov_type=Dk`で`Dk.time`の長さが`n`と食い違う場合は`PanelError::IdentifierDimensionMismatch`、
    ///   時点数が2未満なら`PanelError::InsufficientDkPeriods`、非整数の`bandwidth`をBartlett・Parzenに
    ///   指定した場合は`PanelError::DkBandwidthNotInteger`、`bandwidth`が範囲外の場合は
    ///   `PanelError::InvalidDkBandwidth`、時点数がハウスマン検定の対象数`k`以下なら
    ///   `PanelError::InsufficientDkPeriodsForInference`。
    /// - ハウスマン検定の補助回帰・Wald検定が失敗した場合は`PanelError::HausmanTestFailed`。
    /// - F統計量のWald検定が失敗した場合（傾き係数の共分散部分行列が数値的にほぼ特異）は
    ///   `PanelError::FTestFailed`（backstop。`Cluster`/`Dk`の構造的な特異性は事前検証で弾かれるため、
    ///   通常は傾き係数間の準多重共線性等でのみ起こる。列の単位だけでは起きない）。
    pub fn fit(
        input: ReInput,
        effects: ReEffects,
        cov_type: ReCovType,
        confidence_level: f64,
    ) -> Result<Self, PanelError> {
        Self::fit_with_variance_method(
            input,
            effects,
            cov_type,
            VarianceMethod::SwamyArora,
            confidence_level,
        )
    }

    /// `fit`の分散成分の推定法`variance_method`を選べる版（`fit`は`SwamyArora`）。
    /// 推定法ごとの式・不均衡パネルの扱い・拒否する入力は`re-spec.md`3.1節・3.1.2節。
    ///
    /// # Errors
    /// `fit`と同じ。加えて`variance_method`に応じて`PanelError::PooledRegressionFailed`
    /// （`WallaceHussain`の1段目の特異性）・`PanelError::AmemiyaRequiresWithinVariation`・
    /// `PanelError::NonPositiveIdiosyncraticVariance`（`WallaceHussain`・`Amemiya`）。
    pub fn fit_with_variance_method(
        input: ReInput,
        effects: ReEffects,
        cov_type: ReCovType,
        variance_method: VarianceMethod,
        confidence_level: f64,
    ) -> Result<Self, PanelError> {
        Self::fit_with_absorption(
            input,
            effects,
            cov_type,
            variance_method,
            confidence_level,
            &FeAbsorption::default(),
        )
    }

    /// `fit_with_variance_method`の、内部の2-way FE推定の交互射影の設定`absorption`を指定する版。
    /// `absorption`が効くのは不均衡パネルの2-wayだけ（値の範囲は常に検査する）。
    ///
    /// # Errors
    /// `fit_with_variance_method`と同じ。加えて`absorption`の値が範囲外なら
    /// `PanelError::InvalidMaxIter`・`InvalidTol`、交互射影が収束しなければ
    /// `PanelError::AbsorptionNotConverged`（`stage`付き）。不均衡の2-wayでは
    /// `PanelError::TwoWayRandomEffectsDimensionTooLarge`・`TwoWayTransformSingular`。
    pub fn fit_with_absorption(
        input: ReInput,
        effects: ReEffects,
        cov_type: ReCovType,
        variance_method: VarianceMethod,
        confidence_level: f64,
        absorption: &FeAbsorption,
    ) -> Result<Self, PanelError> {
        fit::fit_re(
            input,
            effects,
            cov_type,
            variance_method,
            confidence_level,
            absorption,
        )
    }

    /// 準偏差変換前の入力データ。
    pub fn input(&self) -> &ReInput {
        &self.input
    }

    /// 準偏差変換済みデータに対する`OlsEstimator`本体。`params()`の先頭が切片
    /// （`param_names()[0] == "const"`）、以降が`input().x_names()`と同じ並びの
    /// 傾き係数。
    ///
    /// **`params()`・`residuals()`・`aic()`/`bic()`はこの時点で既に正しいRE推定量に
    /// なっている**（係数・残差・対数尤度は`cov_type`に依存しないため。`aic`/`bic`は
    /// `log_likelihood`（`SSR/n`のみに依存）に`k`（変換済み定数列を含む全列数）を
    /// 掛けるだけの式で`has_intercept`フラグに依存しない）。
    ///
    /// **一方`estimator().std_errors()`/`test_stats()`/`p_values()`/`conf_lower()`/
    /// `conf_upper()`/`f_statistic()`/`f_p_value()`・`r_squared()`/`adj_r_squared()`は
    /// このオブジェクト単体では正しくない**——`OlsInput::from_columns`に
    /// `include_intercept=false`で渡している（モジュールdoc「`ReEstimator::fit`のパイプライン」）
    /// ため`has_intercept()==false`扱いになる（`f_statistic`は変換済み定数項も含めて
    /// 同時検定してしまい、`r_squared`は非中心化TSSを使ってしまう）ことに加え、
    /// `OlsEstimator::fit_auxiliary`が常に`CovType::Classical`固定で呼ばれているため
    /// （モジュールdoc「`ReEstimator::fit`のパイプライン」）、`ReCovType::Hc1`等の非Classicalな
    /// `cov_type`を指定して`ReEstimator::fit`を呼んでいても`estimator()`側は
    /// Classicalのままである。正しい標準誤差・検定統計量は`ReEstimator`自身の
    /// `std_errors()`/`test_stats()`/`p_values()`/`conf_lower()`/`conf_upper()`
    /// ・`f_statistic()`/`f_p_value()`を使うこと、正しい
    /// 適合度（`r_squared_within`/`between`/`overall`）は別途実装済み。
    pub fn estimator(&self) -> &OlsEstimator {
        &self.estimator
    }

    /// `fit()`に渡された`cov_type`。
    pub fn cov_type(&self) -> &ReCovType {
        &self.cov_type
    }

    /// `cov_type`別の標準誤差。
    pub fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    /// クラスターロバスト・Driscoll-Kraayの`cov_params`のランクの上限がパラメータ数を下回る
    /// ときの上限。
    pub fn cov_rank_bound(&self) -> Option<CovRankBound> {
        CovRankBound::below_params(self.cov_type.score_groups()?, self.cov_params.nrows(), true)
    }

    /// `cov_type`別の係数の分散共分散行列（切片を含む`(df_model, df_model)`、`params()`と対応）。
    ///
    /// `estimator().cov_params()`は`OlsEstimator`が`CovType::Classical`固定で計算した行列で、
    /// `std_errors()`の元になっていない。公開する行列はこちらを使うこと。
    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// `cov_type`別のt統計量。
    pub fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    /// `test_stats`の従う分布（t分布、自由度は`df_inference`）。
    pub fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::T {
            df: self.df_inference,
        }
    }

    /// `cov_type`別のp値（自由度は`df_inference`、`panel-common.md`3.3節）。
    pub fn p_values(&self) -> &Mat<f64> {
        &self.p_values
    }

    /// 信頼区間の下限。
    pub fn conf_lower(&self) -> &Mat<f64> {
        &self.conf_lower
    }

    /// 信頼区間の上限。
    pub fn conf_upper(&self) -> &Mat<f64> {
        &self.conf_upper
    }

    /// 残差自由度`n - k`（`re-spec.md`3.3節）。FEの`n - n_entities - k`とは異なる式
    /// （REはGLS変換でFEのように個体ダミー相当の自由度を消費しないため、通常のOLSと
    /// 同じ式になる）。
    pub fn df_resid(&self) -> usize {
        self.df_resid
    }

    /// 個体効果の方向（`fit`に渡された`ReEffects`）。
    pub fn effects(&self) -> ReEffects {
        self.effects
    }

    /// 分散成分の推定法（`fit`に渡した`VarianceMethod`）。`sigma2_*`・`theta_by_*`がどの推定法の値かを示す。
    pub fn variance_method(&self) -> VarianceMethod {
        self.variance_method
    }

    /// 個体特有でない誤差の分散`σ_ε²`（`re-spec.md`3.1節）。`SwamyArora`はwithin回帰の残差分散
    /// （分母は`df_resid`）。`WallaceHussain`・`Amemiya`は1段目の残差のwithin二乗和を、バランスなら
    /// `O - N`（2-wayは`O - N - T + 1`。説明変数の数を引かない）、不均衡の1-wayならトレース形の
    /// 連立で割る（3.1.2節）。
    pub fn sigma2_eps(&self) -> f64 {
        self.sigma2_eps
    }

    /// 個体効果の分散`σ_u²`（負の推定値は0に切り上げ済み、`re-spec.md`3.1節）。
    pub fn sigma2_u(&self) -> f64 {
        self.sigma2_u
    }

    /// 時点効果の分散`σ_λ²`（2-wayのみ。負の推定値は0に切り上げ済み、`re-spec.md`3.1.1節）。
    /// 1-wayは`None`。
    pub fn sigma2_lambda(&self) -> Option<f64> {
        self.sigma2_lambda
    }

    /// 級内相関`σ_u² / (σ_u² + σ_ε²)`。説明変数の無い1-way（null model）だけ`Some`で、
    /// `variance_method`で推定した分散成分から求める。`σ_u²`が0に切り上げられた場合は0。
    pub fn icc(&self) -> Option<f64> {
        self.icc
    }

    /// 個体方向の重み`θ_i`（`input().entity_labels()`と同じ順）。2-wayでは全個体で`θ₁`。
    /// 全体平均の重み`θ₃`はGLS変換の内部でだけ使い、公開しない。
    pub fn theta_by_entity(&self) -> &[f64] {
        &self.theta_by_entity
    }

    /// 時点方向の重み（`input().time_periods()`と同じ順＝時間順）。2-wayでは全時点で`θ₂`。
    /// 1-wayは`None`。
    pub fn theta_by_time(&self) -> Option<&[f64]> {
        self.theta_by_time.as_deref()
    }

    /// 2-wayのときのユニークな時点数（入力の2つ目の次元）。1-wayは`None`。
    pub fn n_periods(&self) -> Option<usize> {
        self.n_periods
    }

    /// `cov_type=Dk`のとき、実際に使われたバンド幅（`bandwidth`の明示指定値、または未指定時に
    /// 経験則で自動計算した値）。`Dk`以外は`None`。
    pub fn dk_bandwidth_used(&self) -> Option<f64> {
        self.dk_bandwidth_used
    }

    /// `cov_type=Cluster`のとき、クラスター数`G`（`df_inference()`は`G-1`）。`Cluster`以外は`None`。
    pub fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    /// `cov_type=Dk`のとき使われたカーネル。`Dk`以外は`None`。
    pub fn dk_kernel_used(&self) -> Option<HacKernel> {
        self.cov_type.dk_kernel()
    }

    /// t検定・信頼区間に使う自由度（`cov_type=Cluster`のとき`G-1`、`Dk`のとき
    /// `t_periods-1`、それ以外は`df_resid`と同じ）。
    pub fn df_inference(&self) -> usize {
        self.df_inference
    }

    /// 自由度を消費した総パラメータ数（`= k`、フィールドdoc参照）。
    pub fn df_model(&self) -> usize {
        self.df_model
    }

    /// 傾き係数（定数項を除く）が同時にゼロという帰無仮説のF検定（`panel-common.md`2.1節）。
    /// 傾き係数が0個（定数項のみのモデル）なら`None`（フィールドdoc参照）。
    pub fn f_statistic(&self) -> Option<f64> {
        self.f_test.map(|(statistic, _)| statistic)
    }

    /// `f_statistic()`のp値。`f_statistic()`が`None`のとき`None`。
    pub fn f_p_value(&self) -> Option<f64> {
        self.f_test.map(|(_, p_value)| p_value)
    }

    /// `f_statistic()`の自由度`(分子, 分母)` = `(df_model - 1, df_inference)`。傾き係数が無く
    /// `None`のときは`None`。
    pub fn f_df(&self) -> Option<(usize, usize)> {
        self.f_test.map(|_| (self.df_model - 1, self.df_inference))
    }

    /// パネル固有R²（`panel-common.md`2.3節）。θ=1固定の通常のwithin変換での適合度
    /// （モジュールdoc「パネル固有R²」参照）。
    pub fn r_squared_within(&self) -> f64 {
        self.r_squared_within
    }

    /// パネル固有R²（`panel-common.md`2.3節）。エンティティ平均への適合度。
    pub fn r_squared_between(&self) -> f64 {
        self.r_squared_between
    }

    /// パネル固有R²（`panel-common.md`2.3節）。変換前の元データへの適合度。
    pub fn r_squared_overall(&self) -> f64 {
        self.r_squared_overall
    }

    /// ハウスマン検定統計量（`re-spec.md`3.7節）。`None`フォールバックの条件は
    /// フィールドdoc・モジュールdoc「ハウスマン検定」参照。
    pub fn hausman_statistic(&self) -> Option<f64> {
        self.hausman_statistic
    }

    /// `hausman_statistic()`のp値。
    pub fn hausman_p_value(&self) -> Option<f64> {
        self.hausman_p_value
    }

    /// ハウスマン検定の自由度。
    pub fn hausman_df(&self) -> Option<usize> {
        self.hausman_df
    }
}
