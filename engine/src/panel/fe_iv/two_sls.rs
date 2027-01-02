//! FE-2SLS（固定効果IVの2SLS）の推定量`FeTwoSlsEstimator`。
//!
//! 固定効果を除いた（within変換した）データへの2SLSで、構造式
//! `y = X_exog β_exog + X_endog β_endog + 固定効果 + ε`を推定する。定数項は持たない（固定効果が吸収する）。
//! 入力は`FeIvInput`（役割ごとの列と効果の各次元の索引）、固定効果の方向は`FeEffects`
//! （1-way・2-way・3次元以上）、`cov_type`は`FeCovType`（Classical・HC1〜HC3・Cluster・DK）で、FEと同じ型。
//!
//! # `FeTwoSlsEstimator::fit`のパイプライン
//!
//! 1. 設定値の検査（`confidence_level` → `max_iter` → `tol`）、操作変数の数の検査（`len(instruments) >= len(x_endog)`）、
//!    singleton・生の値が一定の列の検出。
//! 2. `y`・`x_exog`・`x_endog`・`instruments`の全列を**1回だけ**within変換する（`FeEstimator`と同じ
//!    変換。バランスな1-way・2-wayは閉形式、不均衡な2-wayと3次元以上は交互射影）。変換が残す誤差
//!    （`noise`）は全列で共有し、分散ゼロ・完全適合の判定に足す。
//! 3. 自由度の検証（構造式`n > k + neffects`を先に、次に第一段階`n > l + neffects`。`l = k_exog + k_instruments`）、
//!    変換後の分散ゼロの列（役割ごとに報告）。続けて、構造式の`cov_type`の要件
//!    （`check_cov_requirements`。第一段階より前なので、違反は`stage`なしで返る）。
//! 4. 第一段階: 内生変数ごとに、変換済みの列を`FeEstimator`の後半（`fit_from_within`）で推定する
//!    （`x̃_endog[j] ~ x̃_exog + 操作変数`）。`cov_type`は構造式と同じで、傾きのF検定はしない
//!    （クラスター数・時点数が`l`以下でも標準誤差は計算する。IV本体の`first_stage`と同じ）。
//!    当てはめ値から`X̂ = [x̃_exog, x̂̃_endog]`を作る。
//! 5. 点推定`β̂ = (X̂'X̂)⁻¹X̂'ỹ`、構造残差`e = ỹ − X̃β̂`（`X̃`は実際の内生変数。第二段階の残差ではない）。
//! 6. 弱操作変数の部分F統計量（内生変数ごと。第一段階の残差平方和から。分母の自由度は`n − l − neffects`）。
//! 7. `panel_cov_params`に`X̂`・`(X̂'X̂)⁻¹`・構造残差を渡して`cov_type`別の共分散を求め、t分布の推論表と
//!    傾き係数のWald F検定を計算する。
//! 8. Wu-Hausman内生性検定（`ỹ ~ [x̃_exog, x̃_endog, v̂]`の補助FE回帰を`cov_type`の共分散で回し、`v̂`のWald。
//!    構造式の共分散・F検定が計算できた後に回す）。
//! 9. 過剰識別検定（`len(instruments) > len(x_endog)`のとき。`cov_type`に追従し、`Classical`はSargan、
//!    `Hc1`〜`Hc3`・`Cluster`はHansen J、`Dk`は検定しない。`overid.rs`）。第一段階のwithin変換済みの
//!    行列を借りるので、変換した列を手放した後に回す。
//!
//! # 自由度
//!
//! `df_model = k + neffects`、`df_resid = n − df_model`（`k = k_exog + k_endog`）。`neffects`は
//! `FeEstimator`と同じ`absorbed_parameters`（水準数の合計 − (効果の数 − 1)。fixestと同じ数え方で、連結成分の数や
//! ネストによるランク落ちは引かない）。クラスターの小標本補正の`K`は`fe_cluster_k_correction`
//! （fixestの`K.fixef="nonnested"`）、推論の自由度は`Cluster`が`G − 1`、`Dk`が`T − 1`、それ以外は`df_resid`。
//!
//! 弱操作変数診断が吸収したパラメータ数`n_absorbed`は、診断・`cov_type`ごとに違う（`weak_instruments.rs`）:
//! 部分F・Cragg-Donald・`Classical`・`Hc1`〜`Hc3`・`Dk`は`neffects`、`Cluster`は上の`K`から一次段階の傾きの数
//! `l = k_exog + k_instruments`を引いた数。部分Fの分母の自由度は`n − l − neffects`。
//!
//! # 適合度
//!
//! R²は構造残差ベース: within = `1 − e'e / ỹ'ỹ`、between・overallは`β̂`と実際の`X`で`FeEstimator`と同じ式。
//! 負や1を超える値もありうる（IVのR²は意味が限定的）。対数尤度・AIC・BICは出さない。
//!
//! # 固定効果自体
//!
//! `fixed_effects()`は`FeEstimator`と同じ復元（`fixed_effects_of`）に、構造式の`y`・実際の`X`・`β̂`を渡す
//! （`α_i = ȳ_i − x̄_i'β̂`、`X`は実際の内生変数）。
//!
//! # ファイル構成
//!
//! - `fit.rs`: `fit_fe_two_sls`（上のパイプライン）
//! - `overid.rs`: 過剰識別検定（`cov_type`ごとの分岐とHansen J）。`sargan.rs`: そのうちのSargan
//!
//! 入力型`FeIvInput`・推定の前段（`prepare_within`）・第一段階（`run_first_stages`）・弱操作変数診断・
//! Wu-Hausman内生性検定（補助FE回帰）は`common/`にあり、固定効果つきGMM（`gmm.rs`）と共有する。

use faer::Mat;

use super::common::{
    FeIvInput, FeWuHausmanTest, FirstStageWithin, WeakInstrumentView, structural_fe_input,
};
use crate::panel::common::{DummyLeverageCache, PanelError};
use crate::panel::fe::{FeAbsorption, FeCovType, FeEffects, FeEstimator, FixedEffects};
use crate::shared::cov_rank::CovRankBound;
use crate::shared::effective_f::EffectiveF;
use crate::shared::kernel::HacKernel;
use crate::shared::kleibergen_paap::KleibergenPaap;
use crate::shared::overid_kind::{OverIdKind, OverIdTest};
use crate::shared::weak_instruments::CraggDonald;

mod fit;
mod overid;
mod sargan;

/// FEIVの推定量。フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」）。
#[derive(Debug)]
pub struct FeTwoSlsEstimator {
    input: FeIvInput,
    effects: FeEffects,
    cov_type: FeCovType,
    /// 係数名（`x_exog`、`x_endog`の順）。
    param_names: Vec<String>,
    /// 構造式の係数`β̂`（k, 1）。
    params: Mat<f64>,
    /// 構造残差`ỹ − X̃β̂`（n, 1。`X̃`は実際の内生変数）。
    residuals: Mat<f64>,
    df_model: usize,
    df_resid: usize,
    /// t検定・信頼区間・F検定の自由度（`Cluster`は`G − 1`、`Dk`は`T − 1`、それ以外は`df_resid`）。
    df_inference: usize,
    dk_bandwidth_used: Option<f64>,
    /// `cov_type=Cluster`のとき、クラスター数`G`（`df_inference`は`G-1`）。`Cluster`以外では`None`。
    n_clusters: Option<usize>,
    /// 吸収した効果の次元ごとの水準数（`effects`の順）。
    n_groups: Vec<usize>,
    std_errors: Mat<f64>,
    cov_params: Mat<f64>,
    test_stats: Mat<f64>,
    p_values: Mat<f64>,
    conf_lower: Mat<f64>,
    conf_upper: Mat<f64>,
    r_squared_within: f64,
    r_squared_between: f64,
    r_squared_overall: f64,
    /// 傾き係数の同時Wald F検定の`(F統計量, p値)`。
    f_test: Option<(f64, f64)>,
    /// 弱操作変数診断が使う、第一段階のwithin変換済みの行列。内生変数が無ければ`None`。第一段階の
    /// 推定量そのものは持たない（`fit_with_first_stages`が呼び出し側へ渡して手放す）。
    first_stage_within: Option<FirstStageWithin>,
    /// 内生変数ごとの弱操作変数の部分F統計量（`x_endog`の順。名前つき）。内生変数が無ければ空。
    weak_instrument_f: Vec<(String, f64)>,
    /// 過剰識別検定（`cov_type`に追従する）。`None`になる条件は`overid_statistic`のdoc。
    overid: Option<OverIdTest>,
    /// Wu-Hausman内生性検定。内生変数が無い、または補助回帰が診断だけの理由で失敗したときは`None`。
    wu_hausman: Option<FeWuHausmanTest>,
    /// 交互射影が`y`・`x_exog`・`x_endog`の列から引いた各次元の効果（構造式の列と同じ順）。
    absorbed: Option<crate::panel::fe::AbsorbedEffects>,
    /// `fit`で求めたHC2/HC3のダミーのレバレッジ（事後診断が使い回す。閉形式の場合とHC2/HC3以外は空）。
    dummy_leverage: DummyLeverageCache,
}

impl FeTwoSlsEstimator {
    /// FEIVを推定する。契約はモジュールdocのパイプラインのとおり。
    ///
    /// # Errors
    /// - 操作変数が内生変数より少なければ`PanelError::InsufficientInstruments`
    /// - 2-wayで`effects`が1つなら`PanelError::TwoWayRequiresTime`
    /// - `cov_type`の要件（クラスター数・時点数・バンド幅・2グループの退化）の違反は、第一段階・
    ///   第二段階の特異行列・完全適合より先に、`stage`なしで返す
    /// - singleton（`PanelError::SingletonGroup`）、生の値が全ての行で同じ列
    ///   （`PanelError::RegressorConstant`は役割つき、被説明変数は`CommonError::OutcomeConstant`）、
    ///   within変換後に分散がなくなる列（`PanelError::ZeroVarianceAfterDemeaning`は役割つき、被説明変数は
    ///   `PanelError::OutcomeConstantWithinEntity`）
    /// - 自由度が足りなければ`PanelError::InsufficientDegreesOfFreedom`（構造式を先に、次に第一段階。
    ///   第一段階は`stage=FIRST_STAGE`つき）
    /// - 第一段階の推定の失敗は、原因の`code`に`stage=FIRST_STAGE`を付けて返す（クラスター数・時点数が
    ///   `l`以下でも、標準誤差が計算できれば失敗にしない）
    /// - 構造方程式の最小二乗・完全適合は`PanelError::SecondStageFailed`
    /// - 過剰識別検定・Wu-Hausmanは診断だけの理由（過剰識別検定の重みがほぼ特異、Wu-Hausmanの補助回帰の
    ///   自由度不足・完全適合・特異など）で計算できなければ`None`にして、`fit`は失敗させない。Wu-Hausmanの
    ///   補助回帰のそれ以外の失敗は`stage=WU_HAUSMAN_REGRESSION`つきで返す
    /// - `cov_type=Cluster`で`groups`が`None`なら`PanelError::ClusterColumnRequired`
    /// - `cov_type`別の共分散の検証は`FeEstimator::fit`と同じ（クラスター数・時点数が傾きの数`k`以下、
    ///   2グループ退化、DKのバンド幅など）
    /// - `confidence_level`が`(0, 1)`の範囲外なら`PanelError::WithinRegressionFailed`
    /// - 不均衡な2-wayと3次元以上で、交互射影が収束しなければ`PanelError::AbsorptionNotConverged`
    pub fn fit(
        input: FeIvInput,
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

    /// [`Self::fit`]に、交互射影の打ち切り設定を渡す。
    ///
    /// # Errors
    /// [`Self::fit`]のエラーに加えて、`absorption`の値が範囲外なら`PanelError::InvalidTol`・
    /// `PanelError::InvalidMaxIter`。
    pub fn fit_with_absorption(
        input: FeIvInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
    ) -> Result<Self, PanelError> {
        fit::fit_fe_two_sls(
            input,
            effects,
            cov_type,
            confidence_level,
            absorption,
            |_, _| (),
        )
        .map(|(estimator, _)| estimator)
    }

    /// [`Self::fit_with_absorption`]と同じ推定を、内生変数ごとの第一段階の`FeEstimator`
    /// （`x̃_endog[j] ~ x̃_exog + 操作変数`のwithin回帰。`cov_type`は構造式と同じ。傾きのF検定は
    /// しないので`f_statistic()`は`None`）を`consume`に渡して、その戻り値を（`x_endog`の順に）一緒に
    /// 返す形で行う。
    ///
    /// 第一段階の`FeEstimator`は、生の列・within行列・残差を持つので、内生変数の数だけ`fit`の終わりまで
    /// 持つとピークメモリがその数に比例して増える。`consume`はそれを受け取って必要な量だけ残す
    /// （`engine_pybind`は`FEResult`に変える）。`FeTwoSlsEstimator`自身は第一段階の推定量を保持せず、
    /// 弱操作変数診断が使うwithin変換済みの行列だけを持つ。
    ///
    /// # Errors
    /// [`Self::fit_with_absorption`]と同じ。
    pub fn fit_with_first_stages<T>(
        input: FeIvInput,
        effects: FeEffects,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
        consume: impl FnMut(&str, FeEstimator) -> T,
    ) -> Result<(Self, Vec<T>), PanelError> {
        fit::fit_fe_two_sls(
            input,
            effects,
            cov_type,
            confidence_level,
            absorption,
            consume,
        )
    }

    /// 弱操作変数診断が読む量の借用（診断の計算は`common/weak_instruments.rs`で、固定効果つきGMMと共有する）。
    fn weak_view(&self) -> WeakInstrumentView<'_> {
        WeakInstrumentView {
            input: &self.input,
            effects: self.effects,
            cov_type: &self.cov_type,
            n_groups: &self.n_groups,
            dk_bandwidth_used: self.dk_bandwidth_used,
            params: &self.params,
            residuals: &self.residuals,
            first_stage_within: self.first_stage_within.as_ref(),
            weak_instrument_f: &self.weak_instrument_f,
            dummy_leverage: &self.dummy_leverage,
        }
    }

    /// 入力データ（within変換前）。
    pub fn input(&self) -> &FeIvInput {
        &self.input
    }

    /// 推定に使った固定効果の方向。
    pub fn effects(&self) -> FeEffects {
        self.effects
    }

    /// 推定に使った`cov_type`。
    pub fn cov_type(&self) -> &FeCovType {
        &self.cov_type
    }

    /// 係数名（`x_exog`、`x_endog`の順）。
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// 構造式の係数`β̂` (k, 1)。
    pub fn params(&self) -> &Mat<f64> {
        &self.params
    }

    /// 構造残差`ỹ − X̃β̂` (n, 1)。`X̃`は実際の内生変数で、第二段階の残差ではない。
    pub fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    /// モデル自由度`k + neffects`。
    pub fn df_model(&self) -> usize {
        self.df_model
    }

    /// 残差自由度`n − df_model`。
    pub fn df_resid(&self) -> usize {
        self.df_resid
    }

    /// t検定・信頼区間・F検定の自由度。
    pub fn df_inference(&self) -> usize {
        self.df_inference
    }

    /// `cov_type=Dk`のとき実際に使われたバンド幅。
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

    /// 吸収した効果の次元ごとの水準数（`effects`の順）。
    pub fn n_groups(&self) -> &[usize] {
        &self.n_groups
    }

    /// 標準誤差 (k, 1)。
    pub fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    /// クラスターロバスト・Driscoll-Kraayの`cov_params`のランクの上限がパラメータ数を下回る
    /// ときの上限。
    pub fn cov_rank_bound(&self) -> Option<CovRankBound> {
        CovRankBound::below_params(self.cov_type.score_groups()?, self.cov_params.nrows(), true)
    }

    /// `cov_type`別の係数の分散共分散行列 (k, k)。
    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// t値 (k, 1)。
    pub fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    /// 両側p値 (k, 1)（t分布、自由度は`df_inference`）。
    pub fn p_values(&self) -> &Mat<f64> {
        &self.p_values
    }

    /// 信頼区間の下限 (k, 1)。
    pub fn conf_lower(&self) -> &Mat<f64> {
        &self.conf_lower
    }

    /// 信頼区間の上限 (k, 1)。
    pub fn conf_upper(&self) -> &Mat<f64> {
        &self.conf_upper
    }

    /// within R²（構造残差ベース: `1 − e'e / ỹ'ỹ`）。負や1を超える値もありうる。
    pub fn r_squared_within(&self) -> f64 {
        self.r_squared_within
    }

    /// between R²（個体平均に`β̂`を当てはめた構造残差ベース）。
    pub fn r_squared_between(&self) -> f64 {
        self.r_squared_between
    }

    /// overall R²（元の`y`・`X`に`β̂`だけを当てはめた残差ベース）。
    pub fn r_squared_overall(&self) -> f64 {
        self.r_squared_overall
    }

    /// 傾き係数`k`個が同時にゼロという帰無仮説のWald F検定統計量（`cov_type`反映済み）。
    pub fn f_statistic(&self) -> Option<f64> {
        self.f_test.map(|(statistic, _)| statistic)
    }

    /// `f_statistic()`のp値。
    pub fn f_p_value(&self) -> Option<f64> {
        self.f_test.map(|(_, p_value)| p_value)
    }

    /// `f_statistic()`の自由度`(分子, 分母)` = `(k, df_inference)`。
    pub fn f_df(&self) -> Option<(usize, usize)> {
        self.f_test
            .map(|_| (self.params.nrows(), self.df_inference))
    }

    /// 内生変数ごとの弱操作変数の部分F統計量（`x_endog`の順）。除外操作変数`q`個の係数がゼロという制限の、
    /// 等分散前提のネストF検定（`cov_type`に依らない）で、分母の自由度は`n − l − neffects`
    /// （[`Self::weak_instrument_f_df`]）。内生変数が1個ならCragg-Donaldと一致する。
    pub fn weak_instrument_f_statistics(&self) -> &[(String, f64)] {
        &self.weak_instrument_f
    }

    /// 部分F統計量のF分布の自由度`(除外操作変数の数, n − l − neffects)`（`l = k_exog + k_instruments`）。
    /// 内生変数が無ければ`None`。
    pub fn weak_instrument_f_df(&self) -> Option<(usize, usize)> {
        self.weak_view().weak_instrument_f_df()
    }

    /// Cragg-Donald Wald F統計量とStock-Yogoの臨界値（吸収した効果の分を自由度から引く。等分散前提で
    /// `cov_type`に依らない）。
    ///
    /// # Errors
    /// 統計量が定義できないとき（内生変数が無い、内生変数が共線、第一段階が完全フィット、外生変数と
    /// 除外操作変数の共線など）`PanelError::WeakInstrumentStatisticUndefined`。
    pub fn cragg_donald(&self) -> Result<CraggDonald, PanelError> {
        self.weak_view().cragg_donald()
    }

    /// `fit`に渡した`cov_type`に頑健なKleibergen-Paap統計量（rk LMとrk Wald F）。LMとWald Fは独立に
    /// 定義の可否が決まり、片方だけ`Some`のことがある。`Hc2`・`Hc3`は吸収した効果のレバレッジを含み、
    /// `Dk`は`fit`が解決した時点とバンド幅を使う。
    ///
    /// # Errors
    /// 両方とも定義できないとき（`Dk`で時点数が除外操作変数の数`− 内生変数の数 + 1`以下の場合を含む）
    /// `PanelError::WeakInstrumentStatisticUndefined`。
    pub fn kleibergen_paap(&self) -> Result<KleibergenPaap, PanelError> {
        self.weak_view().kleibergen_paap()
    }

    /// `fit`に渡した`cov_type`に頑健なMontiel Olea-Pflueger有効F統計量と、単純版・一般化版TSLSの
    /// Patnaik臨界値。内生変数が1個のときだけ定義される。`alpha`は臨界値の水準（0〜1）。
    ///
    /// # Errors
    /// - 内生変数が1個でないとき`PanelError::EffectiveFEndogenousCount`、`alpha`が(0, 1)の外のとき
    ///   `PanelError::AlphaOutOfRange`
    /// - 統計量が定義できないとき`PanelError::WeakInstrumentStatisticUndefined`
    pub fn effective_f(&self, alpha: f64) -> Result<EffectiveF, PanelError> {
        self.weak_view().effective_f(alpha)
    }

    /// `overid_statistic()`がどの検定の値か（`Classical`は`Sargan`、`Hc1`〜`Hc3`・`Cluster`は`HansenJ`）。
    /// `overid_statistic()`が`None`のときだけ`None`。
    pub fn overid_kind(&self) -> Option<OverIdKind> {
        self.overid.map(|test| test.kind)
    }

    /// 過剰識別検定の統計量（within変換後のデータ）。`cov_type=Classical`はSargan
    /// `e'Z̃(Z̃'Z̃)⁻¹Z̃'e / σ̂²`（`σ̂² = e'e/(n − neffects)`）。`Hc1`〜`Hc3`（3つとも同じ値）・`Cluster`は、
    /// 対応する重みの2段階の固定効果つきGMMと同じHansen J。次の場合は`None`: 丁度識別
    /// （`len(instruments) == len(x_endog)`）、内生変数が無い（IV本体は内生変数が無いと
    /// `df = len(instruments)`で検定するが、FEIVは第一段階が無い構成を対象にしない）、`cov_type=Dk`、
    /// `Cluster`でクラスター数が`k_exog + k_instruments`より少ない、`Classical`以外で重み・再推定が
    /// 数値的にほぼ特異。
    pub fn overid_statistic(&self) -> Option<f64> {
        self.overid.map(|test| test.statistic)
    }

    /// 過剰識別検定のp値。`overid_statistic()`と同じ条件で`None`。
    pub fn overid_p_value(&self) -> Option<f64> {
        self.overid.map(|test| test.p_value)
    }

    /// 過剰識別検定のχ²分布の自由度`len(instruments) − len(x_endog)`。`overid_statistic()`と同じ条件で
    /// `None`。
    pub fn overid_df(&self) -> Option<usize> {
        self.overid.map(|test| test.df)
    }

    /// Wu-Hausman内生性検定の統計量（F）。内生変数が無いとき、または補助回帰が自由度不足・`v̂`の分散ゼロ・
    /// 完全適合・特異などで検定できないときは`None`
    /// （構造式の推定結果とは無関係なので、`fit`は失敗しない）。
    ///
    /// 構造式の`ỹ`を`[x̃_exog, x̃_endog, v̂]`（`v̂`は第一段階の残差）に回帰し、`v̂`の係数がすべてゼロという
    /// 仮説を、`fit`に渡した`cov_type`の共分散でのWald検定で調べる。
    pub fn wu_hausman_statistic(&self) -> Option<f64> {
        self.wu_hausman.map(|test| test.statistic)
    }

    /// Wu-Hausman内生性検定のp値。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_p_value(&self) -> Option<f64> {
        self.wu_hausman.map(|test| test.p_value)
    }

    /// Wu-Hausman内生性検定のF分布の自由度`(分子, 分母)`。分子は内生変数の数、分母は補助回帰の推論の自由度
    /// （`Cluster`は`G − 1`、`Dk`は`T − 1`、それ以外は`n − k − k_endog − neffects`）。
    /// `wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_df(&self) -> Option<(usize, usize)> {
        self.wu_hausman.map(|test| test.df)
    }

    /// 固定効果自体（α_i、2-wayはγ_tも）を事後的に復元する。構造式の`y`・実際の`X`・`β̂`から
    /// `FeEstimator::fixed_effects`と同じ規約で計算する（モジュールdoc「固定効果自体」参照）。
    /// 構造式の`y`・`X`は、推定量が複製を持たないので、呼び出し時に`input`から組み立てる。
    ///
    /// # Errors
    /// `input`が構築時に検証済みなので、通常は到達しない（`FeInput`の構築の失敗）。
    pub fn fixed_effects(&self) -> Result<FixedEffects, PanelError> {
        let structural = structural_fe_input(&self.input, &self.param_names)?;
        Ok(crate::panel::fe::fixed_effects_of(
            &structural,
            self.effects,
            &self.params,
            self.absorbed.as_ref(),
        ))
    }
}
