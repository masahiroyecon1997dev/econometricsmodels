//! FEの推定量（`FeEstimator`）。入力データ型（`FeInput`）・within変換・`fit`の本体は子モジュール`fe/`に置く。
//!
//! `engine`はpolars/PyO3を知らないので、列の抽出は`engine_pybind`が行って`FeInput`に渡す。`FeInput`は
//! within変換前の生データを持つだけで、`OlsInput`・`IvInput`と違い`faer::Mat`を組み立てない
//! （within変換（`panel::common::quasi_demean_column`）が`&[f64]`の列単位で動くため）。
//!
//! 定義式は`docs/methods/fe.md`、導出と実装上の判断は`docs/spec/fe-spec.md`が正本。ここには各部品の契約と、
//! コードを読むだけでは分からない理由だけを置く。
//!
//! ## `FeEstimator::fit`のパイプライン
//!
//! 設定値の検査（`confidence_level` → `max_iter` → `tol`） → singleton検出 → 生の値が一定の説明変数・
//! 被説明変数の検出 → within変換 → 自由度の検証 → within変換後に分散のない説明変数・被説明変数の検出 →
//! `cov_type`の要件（`check_cov_requirements`） → `OrthonormalDesign::new_checked`（QR） → 完全フィットの検出 →
//! `cov_type`別の共分散行列・全体F検定（ここまでが`FeCore`） → 自由度を調整した統計量（推論表・パネル固有R²・
//! AIC/BIC。`FeCore::into_estimator`）。singletonや分散のない列は自動で除外せず
//! エラーにする（`fe-spec.md`1章）。
//!
//! - 固定効果の次元は`FeEffects`（1-way・2-way・3次元以上の`MultiWay`）で切り替える。1-wayと、全組合せが
//!   ちょうど1回ずつ現れる2-wayは閉形式のquasi-demean（2-wayはentity→timeの順の2段階）、それ以外は
//!   交互射影（打ち切りは`FeAbsorption`。`fe-spec.md`3.1節）。
//! - `OlsEstimator`は経由しない。FEが使うのは`β̂`・残差・適合度だけで、標準誤差とF検定は`cov_type`ごとに
//!   自分で計算する。`x=[]`（固定効果だけのモデル）も0列として受理する。
//! - within変換で全体平均も差し引かれるので、`OlsInput::from_columns`は`include_intercept=false`で作り、
//!   within R²・対数尤度は非中心化TSS（`has_intercept=false`）。
//! - 範囲外の`confidence_level`・特異な設計行列・完全フィットは`PanelError::WithinRegressionFailed`。
//!
//! ## 自由度とF統計量
//!
//! - `df_model = k + neffects`（`neffects`は各次元の水準数の合計から、2つ目以降の次元ごとに1を引いた数）、
//!   `df_resid = n - df_model`。素の最小二乗のt検定・調整済みR²・AIC/BICは`n - k`が前提なので使えない。
//! - t値・p値・信頼区間・F検定の自由度は、`cov_type=Cluster`なら`G-1`、`Dk`なら`t_periods-1`、それ以外は
//!   `df_resid`（fixestの`t.df="min"`）。σ̂²・調整済みR²・AIC/BICは`cov_type`によらない。AIC/BICは
//!   対数尤度をそのまま使い、罰則項の乗数だけを`k`から`df_model`にする。
//! - F統計量は傾き係数`k`個のWald F検定（固定効果ダミーは含めない。`linearmodels.PanelOLS`と同じ定義で、
//!   `fixest`の`fitstat(m, "f")`とは違う）。`k=0`は`None`、失敗は`PanelError::FTestFailed`。
//! - 入力から構造的に特異と分かる場合（クラスター数・時点数が`k`以下、2グループの退化）は、数値的な
//!   特異性判定に任せず共分散の計算より前に弾く（`fe-spec.md`3.3節）。
//!
//! ## パネル固有R²
//!
//! - `r_squared_within`: 実際に使ったFE構造でdemeanした残差のR²。`linearmodels`の`rsquared_within`は
//!   2-wayでもentityだけを除くので、2-wayでは一致しない（`fixest`の`wr2`と比較する）。
//! - `r_squared_between`・`r_squared_overall`: `linearmodels`と一致させる（非中心化TSS、`TSS <= 0`なら`0.0`）。
//!   **betweenに`T_i`の重みを付けない**（`fe-spec.md`3.4節）。
//!
//! ## `cov_type`対応（`FeCovType`）
//!
//! 計算は`panel/common/panel_cov.rs`の`panel_cov_params`（`PanelStructure::FixedEffects`）。OLSの式との
//! 違いは次の3つ（理由は`fe-spec.md`3.3節）。
//!
//! 1. HC0は提供しない。
//! 2. HC1の補正は`n/df_resid`。HC2・HC3のレバレッジは固定効果ダミーを含む設計行列のもの（`leverage_full`）。
//! 3. Clusterの小標本補正の`K`はfixestの`ssc()`の既定に合わせる（`fe_cluster_k_correction`）。
//!
//! `cov_type`の既定は`engine_pybind`の責務で、`FeEstimator::fit`は渡された`FeCovType`を使う。
//! `Cluster { groups: None }`は`ClusterColumnRequired`（固定効果の列で補わない）。
//!
//! ## Driscoll-Kraay型パネルHAC（`FeCovType::Dk`）
//!
//! OLSの`CovType::Hac`は違うエンティティの観測を1本の時系列カーネルに混ぜるので使わず、時点ごとの
//! スコア和にカーネルを適用する（式は`docs/methods/fe.md`、判断は`fe-spec.md`3.3節）。
//!
//! - **バンド幅**: `Some(bw)`は、カーネルが非整数を受けるか（`DkBandwidthNotInteger`）→
//!   `0 <= bw <= t - 1`（`InvalidDkBandwidth`）の順に検証する。`None`は観測数ではなく時点数`t`から決める。
//! - **時点の列**: `FeCovType::Dk.time`で必ず受け取り、`FeInput`の2つ目の次元で補わない（意図と違う列が
//!   選ばれても気づけないため）。
//! - **時間順**: `TimeKeys`の順序は列の値の順序で、呼び出し側が指定する。文字列の辞書順は時間順とずれると
//!   標準誤差が黙って変わる（`TimeKeys::lexicographic`・`FeInput::from_columns`は、辞書順が時間順と
//!   一致する列向けの簡便版）。
//!
//! ## 固定効果自体（α_i）の復元（`fixed_effects()`）
//!
//! `fit()`の戻り値には含めず、保持する変換前の入力と`params()`から呼び出し時に求める。1-wayは一意。
//! 2-way以上は正規化の自由度があり、2つ目の次元は**時間順で最初の水準を0**にして個体の効果に水準を
//! 吸収させる（`fixest::fixef()`は基準の取り方が違い、値が一致するとは限らない。`fe-spec.md`3.5節）。
//!
//! # ファイル構成
//!
//! このファイルは外から見える面（`FeEstimator`の構造体・getter・`fit`と`fixed_effects`の契約と
//! 1行委譲・再エクスポート）だけを持つ。ロジックは子モジュールに置き、テストは各ロジックと
//! 同じファイルの`mod tests`に置く（`fit`を通すテストと、テストが大きいファイルは
//! `<ファイル名>/tests/`にテーマ別で置く）。
//!
//! - `input.rs`: `FeInput`・`FeEffects`・`FeCovType`
//! - `within.rs`: within変換と事前検証（singleton・分散ゼロの説明変数）
//! - `fit.rs`: `fit`の本体（検証順序・最小二乗・`cov_type`別の共分散・統計量のオーケストレーション）
//! - `r_squared.rs`: between・overall R²
//! - `fixed_effects.rs`: `FixedEffects`と、固定効果自体の復元
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

use faer::Mat;

use crate::linear::ols::OlsInput;
use crate::panel::common::PanelError;
use crate::shared::cov_rank::CovRankBound;
use crate::shared::inference;
use crate::shared::kernel::HacKernel;

mod fit;
mod fixed_effects;
mod input;
mod r_squared;
#[cfg(test)]
mod test_support;
mod within;

pub(in crate::panel) use fit::{FeCore, validate_fit_data, validate_fit_settings};
pub use fixed_effects::FixedEffects;
pub(in crate::panel) use fixed_effects::fixed_effects_of;
pub use input::{FeAbsorption, FeCovType, FeEffects, FeInput};
pub(in crate::panel) use r_squared::{fe_r_squared_between, fe_r_squared_overall};
// FEIVが、全列を1回だけ変換して第一段階と構造式で使い回すために使う。
pub(in crate::panel) use within::{
    AbsorbedEffects, WithinColumns, WithinOutput, within_transform_columns,
};
// `re/`のテストだけが使う。
#[cfg(test)]
pub(crate) use within::{within_transform_one_way, within_transform_two_way};

/// FEの推定結果。`within`変換したデータに最小二乗をあてはめ、`cov_type`
/// ・自由度調整を反映した標準誤差等を計算し直す
/// （モジュールdoc「`FeEstimator::fit`のパイプライン」「自由度とF統計量」「`cov_type`対応」参照）。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」）。
#[derive(Debug)]
pub struct FeEstimator {
    input: FeInput,
    effects: FeEffects,
    cov_type: FeCovType,
    /// within変換済みの`y`・設計行列・係数名（切片なし）。
    within_input: OlsInput,
    /// FE推定量`β̂`（within変換後の最小二乗解、Frisch-Waugh-Lovell定理）。
    params: Mat<f64>,
    /// within変換後の回帰の残差（固定効果込み）。
    residuals: Mat<f64>,
    /// 正規誤差を仮定した対数尤度。`SSR/n`のみに依存しdf非依存の式（AIC/BICの罰則項の
    /// 乗数だけ`k`から`df_model`に差し替える、モジュールdoc参照）。
    log_likelihood: f64,
    /// パネル自由度調整後のモデル自由度（`k + neffects`、`fe-spec.md`3.2節）。
    df_model: usize,
    /// パネル自由度調整後の残差自由度（`n - df_model`、`fe-spec.md`3.2節）。
    /// `σ̂²`・調整済みR²・AIC/BICはこの値を使う。
    df_resid: usize,
    /// t検定・信頼区間・F検定に使う自由度。`cov_type=Cluster`のとき`G-1`、`Dk`のとき
    /// `t_periods-1`（fixestの`ssc()`既定`t.df="min"`）。それ以外
    /// （Classical/HC1-3）は`df_resid`と同じ値。
    df_inference: usize,
    /// `cov_type=Dk`のとき、実際に使われたバンド幅（`bandwidth`の明示指定値、または未指定時に
    /// `floor(4*(t/100)^(2/9))`で自動計算した値）。`FeCovType::Dk`の`bandwidth`はユーザー指定値の
    /// まま変更しないため別フィールドで保持する。`Dk`以外では`None`。
    dk_bandwidth_used: Option<f64>,
    /// `cov_type=Cluster`のとき、クラスター数`G`（`df_inference`は`G-1`）。`Cluster`以外では`None`。
    n_clusters: Option<usize>,
    /// 吸収した効果の次元ごとの水準数（`effects`の順。1-wayは個体数だけ、2-wayは個体数と時点数）。
    n_groups: Vec<usize>,
    /// 交互射影が`y`と各`x`の列から引いた各次元の効果（不均衡な2-wayと3次元以上）。`fixed_effects()`が
    /// 傾きを引いた残差の効果を組み立てるのに使う（射影が線形なので列ごとの効果の線形結合になる）。
    /// バランスパネルと1-wayは`None`。
    absorbed: Option<within::AbsorbedEffects>,
    std_errors: Mat<f64>,
    /// `cov_type`別の係数の分散共分散行列 `(k, k)`。`std_errors`はこの対角成分の平方根。
    cov_params: Mat<f64>,
    test_stats: Mat<f64>,
    p_values: Mat<f64>,
    conf_lower: Mat<f64>,
    conf_upper: Mat<f64>,
    /// 実際に使ったFE構造でdemeanしたR²（1-wayはentityのみ、2-wayはentity+time）。
    /// モジュールdoc「パネル固有R²」参照。
    r_squared_within: f64,
    /// エンティティ平均ベースのR²（linearmodelsの`rsquared_between`と完全一致、
    /// モジュールdoc参照）。
    r_squared_between: f64,
    /// 固定効果の切片項を含めないR²（linearmodelsの`rsquared_overall`と完全一致、
    /// モジュールdoc参照）。
    r_squared_overall: f64,
    aic: f64,
    bic: f64,
    /// 傾き係数`k`個の同時Wald F検定の`(F統計量, p値)`（素の最小二乗の`f_statistic`とは
    /// 異なりFE用にpanel自由度調整済み・`cov_type`反映済み、モジュールdoc「自由度とF統計量」の
    /// F統計量節参照）。`k=0`なら`None`。
    f_test: Option<(f64, f64)>,
}

impl FeEstimator {
    /// `input`を`effects`が指定する方向でwithin変換した上で最小二乗をあてはめ
    /// （`OrthonormalDesign::new_checked`のQR）、FEを推定する。パネル自由度調整（`fe-spec.md`3.2節）・`cov_type`対応
    /// （`panel-common.md`3.1節・3.2節）を反映した標準誤差・t値・p値・信頼区間・AIC/BIC、
    /// パネル固有R²（`panel-common.md`2.3節）を計算し直す（モジュールdoc「自由度とF統計量」
    /// 「`cov_type`対応」「パネル固有R²」参照）。
    ///
    /// パイプライン: 吸収する次元の解決（`absorbed_levels`。2-wayで`time`が無ければ
    /// `PanelError::TwoWayRequiresTime`。以降の検証より先に評価する）→ 設定値の検査
    /// （`confidence_level` → `max_iter` → `tol`。データを見る検査より先）→ singleton検出
    /// （`validate_no_singleton_groups_one_way`/`_two_way`/`_multi_way`）
    /// → within変換（`within_transform_one_way`/`within_transform_two_way_with`/
    /// `within_transform_multi_way`。2-wayは全組合せがそろえば閉形式、そうでなければ、3次元以上は常に
    /// 交互射影）→ 自由度検証 → 分散ゼロ検出
    /// （`validate_no_zero_variance_regressors`）→ `cov_type`の要件（`check_cov_requirements`。特異行列・
    /// 完全適合より先に報告する）→ 最小二乗
    /// （切片なし。理由はモジュールdoc参照）→ `cov_type`別の共分散行列の計算 → 自由度調整後の統計量の再計算。
    ///
    /// # Errors
    /// - `effects=TwoWay`で`input.time_codes()`が`None`の場合は`PanelError::TwoWayRequiresTime`、
    ///   `effects=MultiWay`で入力の次元が3つ未満の場合は`CommonError::Internal`
    /// - singletonグループが見つかった場合は`PanelError::SingletonGroup`
    /// - `confidence_level`が`(0, 1)`の範囲外なら`PanelError::WithinRegressionFailed`（吸収する次元の解決の次。他のどの検査より先）
    /// - 打ち切り設定が範囲外なら`PanelError::InvalidMaxIter`・`PanelError::InvalidTol`（この順）、不均衡な2-wayで
    ///   交互射影が収束しなければ`PanelError::AbsorptionNotConverged`
    /// - HC2/HC3で密な行列を解く場合（組合せが欠ける2-way、3次元以上）に、最大の次元を除いた水準数の合計が
    ///   上限を超えれば
    ///   `PanelError::LeverageDimensionTooLarge`
    /// - パネル自由度調整後の残差自由度（`df_resid`）が正にならない場合は
    ///   `PanelError::InsufficientDegreesOfFreedom`
    /// - within変換後に分散ゼロの説明変数がある場合は`PanelError::ZeroVarianceAfterDemeaning`
    /// - `cov_type=Cluster`で`groups`が`None`なら`PanelError::ClusterColumnRequired`
    /// - `cov_type=Cluster`でクラスター数が2未満・傾き係数の数以下の場合は
    ///   `PanelError::Common`（`CommonError::InsufficientClusters`/
    ///   `InsufficientClustersForInference`）
    /// - `cov_type=Dk`の`time`（DKの時点列）の長さが観測数と異なる場合は
    ///   `PanelError::IdentifierDimensionMismatch`
    /// - `cov_type=Dk`で時点数が2未満なら
    ///   `PanelError::InsufficientDkPeriods`、非整数の`bandwidth`をBartlett・Parzenに指定したら
    ///   `PanelError::DkBandwidthNotInteger`、`bandwidth`が範囲外なら
    ///   `PanelError::InvalidDkBandwidth`、時点数が傾き係数の数以下なら
    ///   `PanelError::InsufficientDkPeriodsForInference`、時点数が2で全エンティティ（2-wayでは
    ///   全時点でも）が2時点に1観測ずつなら`PanelError::DegenerateDkTwoPeriods`
    /// - `cov_type=Cluster`でクラスター数が2で全エンティティ（2-wayでは全時点でも）が
    ///   2クラスターに1観測ずつなら`PanelError::DegenerateClusterTwoGroups`
    /// - `confidence_level`が`(0, 1)`の範囲外、または設計行列が特異な場合は
    ///   `PanelError::WithinRegressionFailed`
    /// - F検定の共分散部分行列が数値的にほぼ特異な場合は`PanelError::FTestFailed`
    pub fn fit(
        input: FeInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
    ) -> Result<Self, PanelError> {
        Self::fit_with_absorption(
            input,
            effects,
            cov_type,
            confidence_level,
            &FeAbsorption::default(),
        )
    }

    /// [`Self::fit`]に、不均衡な2-wayの交互射影の打ち切り設定を渡す。バランスパネルと1-wayでは
    /// 閉形式で計算するので`absorption`は使わない（値の範囲は検査する）。
    ///
    /// # Errors
    /// [`Self::fit`]のエラーに加えて、`absorption`の値が範囲外なら`PanelError::InvalidTol`・
    /// `PanelError::InvalidMaxIter`、交互射影が上限回数までに収束しなければ
    /// `PanelError::AbsorptionNotConverged`。
    pub fn fit_with_absorption(
        input: FeInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
    ) -> Result<Self, PanelError> {
        fit::fit_fe(
            input,
            effects,
            cov_type,
            confidence_level,
            absorption,
            false,
        )
    }

    /// [`Self::fit_with_absorption`]と同じ推定・同じエラーで、within変換後の設計行列を複製せずその場で
    /// QR分解し、推定量に持たせない（OLSの`fit_releasing_design`と同じ考え方）。Pythonの結果が`fit()`後に
    /// 読むのは係数名・被説明変数名・観測数だけなので、`n×k`の設計行列を結果の寿命のあいだ持つ必要がない。
    ///
    /// 手放した後は`within_input().x()`が使えない（`x()`はpanicする）。RE・FEIVのように、推定後に
    /// `within_input().x()`を読む呼び出しは[`Self::fit_with_absorption`]を使う。
    ///
    /// # Errors
    /// [`Self::fit_with_absorption`]と同じ。
    pub fn fit_releasing_design_with_absorption(
        input: FeInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
    ) -> Result<Self, PanelError> {
        fit::fit_fe(input, effects, cov_type, confidence_level, absorption, true)
    }

    /// within変換済みの列から推定する（`fit`の後半。FEIVの第一段階が、全列を1回だけ変換した結果を
    /// 使い回すための内部経路）。契約は`fit::fit_fe_from_within`のdoc参照。
    ///
    /// # Errors
    /// `fit`の、変換の後のエラーと同じ。
    pub(in crate::panel) fn fit_from_within(
        input: FeInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        within: WithinOutput,
        tests_overall_f: bool,
    ) -> Result<Self, PanelError> {
        fit::fit_fe_from_within(
            input,
            effects,
            cov_type,
            confidence_level,
            within,
            tests_overall_f,
            false,
        )
    }

    /// [`Self::fit_from_within`]の前半だけを行う（推論表・パネル固有R²・AIC/BICを求めない）。係数・残差・
    /// 直交座標の`b̃`・`M̃`だけが要る呼び出し（FEIVのWu-Hausmanの補助回帰）用。契約は
    /// `fit::fit_fe_core_from_within`のdoc参照。
    ///
    /// # Errors
    /// `fit`の、変換の後のエラーと同じ。
    pub(in crate::panel) fn fit_core_from_within(
        input: FeInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        within: WithinOutput,
        tests_overall_f: bool,
    ) -> Result<FeCore, PanelError> {
        fit::fit_fe_core_from_within(
            input,
            effects,
            cov_type,
            confidence_level,
            within,
            tests_overall_f,
            false,
        )
    }

    /// within変換前の入力データ。
    pub fn input(&self) -> &FeInput {
        &self.input
    }

    /// 推定に使った固定効果の方向。
    pub fn effects(&self) -> FeEffects {
        self.effects
    }

    /// 標準誤差の計算に使った`cov_type`。
    pub fn cov_type(&self) -> &FeCovType {
        &self.cov_type
    }

    /// within変換済みの`y`・設計行列・係数名（切片なし）。`param_names()`・`dep_var_name()`・
    /// `nobs()`・`k()`もここから読む。
    pub fn within_input(&self) -> &OlsInput {
        &self.within_input
    }

    /// FE推定量`β̂`（k, 1）。within変換後の回帰の最小二乗解で、`within_input().param_names()`と
    /// 対応する。
    pub fn params(&self) -> &Mat<f64> {
        &self.params
    }

    /// within変換後の回帰の残差（n, 1）。
    pub fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    /// 対数尤度（正規誤差を仮定した最尤推定量`σ̂² = SSR/n`ベース、`df`非依存）。
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// パネル自由度調整後のモデル自由度（`k + neffects`、`fe-spec.md`3.2節）。
    pub fn df_model(&self) -> usize {
        self.df_model
    }

    /// パネル自由度調整後の残差自由度（`n - df_model`、`fe-spec.md`3.2節）。
    pub fn df_resid(&self) -> usize {
        self.df_resid
    }

    /// t検定・信頼区間・F検定に使う自由度（`cov_type=Cluster`のとき`G-1`、`Dk`のとき
    /// `t_periods-1`、それ以外は`df_resid`と同じ）。
    pub fn df_inference(&self) -> usize {
        self.df_inference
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

    /// `time`のユニーク数（2-wayのみ`Some`。1-wayと3次元以上は`None`。3次元以上の2つ目以降の次元の
    /// 水準数は[`n_groups`](Self::n_groups)）。
    pub fn n_periods(&self) -> Option<usize> {
        self.n_groups
            .get(1)
            .copied()
            .filter(|_| self.effects == FeEffects::TwoWay)
    }

    /// 吸収した効果の次元ごとの水準数（`effects`の順。1-wayは個体数だけ、2-wayは個体数と時点数、
    /// 3次元以上は全ての列）。
    pub fn n_groups(&self) -> &[usize] {
        &self.n_groups
    }

    /// `cov_type`別に計算し直した標準誤差（`(k, 1)`、`params()`と対応）。
    pub fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    /// クラスターロバスト・Driscoll-Kraayの`cov_params`のランクの上限がパラメータ数を下回る
    /// ときの上限。
    pub fn cov_rank_bound(&self) -> Option<CovRankBound> {
        CovRankBound::below_params(self.cov_type.score_groups()?, self.cov_params.nrows(), true)
    }

    /// `cov_type`別に計算し直した係数の分散共分散行列（`(k, k)`、`params()`と対応）。
    /// 固定効果（entity・timeダミー）の係数は含まない。
    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// `cov_type`別に計算し直したt統計量（`(k, 1)`）。
    pub fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    /// `test_stats`の従う分布（t分布、自由度は`df_inference`）。
    pub fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::T {
            df: self.df_inference,
        }
    }

    /// `cov_type`別に計算し直した両側p値（`(k, 1)`）。
    pub fn p_values(&self) -> &Mat<f64> {
        &self.p_values
    }

    /// `cov_type`別に計算し直した信頼区間の下限（`(k, 1)`）。
    pub fn conf_lower(&self) -> &Mat<f64> {
        &self.conf_lower
    }

    /// `cov_type`別に計算し直した信頼区間の上限（`(k, 1)`）。
    pub fn conf_upper(&self) -> &Mat<f64> {
        &self.conf_upper
    }

    /// 実際に使ったFE構造でdemeanしたR²（モジュールdoc「パネル固有R²」参照）。
    pub fn r_squared_within(&self) -> f64 {
        self.r_squared_within
    }

    /// エンティティ平均ベースのR²（linearmodelsの`rsquared_between`と完全一致、
    /// モジュールdoc参照）。
    pub fn r_squared_between(&self) -> f64 {
        self.r_squared_between
    }

    /// 固定効果の切片項を含めないR²（linearmodelsの`rsquared_overall`と完全一致、
    /// モジュールdoc参照）。
    pub fn r_squared_overall(&self) -> f64 {
        self.r_squared_overall
    }

    /// パネル自由度調整済みAIC（`df_model`をペナルティ項に使う、モジュールdoc参照）。
    pub fn aic(&self) -> f64 {
        self.aic
    }

    /// パネル自由度調整済みBIC。
    pub fn bic(&self) -> f64 {
        self.bic
    }

    /// 傾き係数`k`個が同時にゼロという帰無仮説のWald F検定統計量
    /// （モジュールdoc「自由度とF統計量」参照）。`k=0`なら`None`。
    pub fn f_statistic(&self) -> Option<f64> {
        self.f_test.map(|(statistic, _)| statistic)
    }

    /// `f_statistic()`のp値。`f_statistic()`が`None`のとき`None`。
    pub fn f_p_value(&self) -> Option<f64> {
        self.f_test.map(|(_, p_value)| p_value)
    }

    /// `f_statistic()`の自由度`(分子, 分母)` = `(k, df_inference)`。`k=0`で`None`のときは`None`。
    pub fn f_df(&self) -> Option<(usize, usize)> {
        self.f_test
            .map(|_| (self.within_input.k(), self.df_inference))
    }

    /// 固定効果自体（α_i、2-wayはγ_tも）を事後的に復元する（`fe-spec.md`3.5節）。
    ///
    /// `fit()`の戻り値本体には含めない別メソッド（IVの`first_stage()`と同じ方針、
    /// モジュールdoc「固定効果自体（α_i）の復元」参照）。2-wayは正規化に任意性があるため
    /// `time`の時間順で最初の時点を基準に`γ_{t_ref}=0`とする規約を採用している（同モジュール
    /// doc参照。`fixest::fixef()`とは基準時点の選び方の前提が異なるため、数値一致は
    /// 観測順の最初の時点と時間順で最初の時点が一致する入力に限られる）。2-wayの`time`は
    /// 時間順の`Vec`で返す。
    pub fn fixed_effects(&self) -> FixedEffects {
        fixed_effects::fixed_effects(self)
    }
}
