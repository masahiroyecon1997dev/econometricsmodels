//! 固定効果つきGMM（FE-GMM）の推定量`FeGmmEstimator`。
//!
//! 構造式`y = X_exog β_exog + X_endog β_endog + 固定効果 + ε`を、固定効果を除いた（within変換した）データへの
//! GMMで推定する（モーメント条件`E[z̃_it ε̃_it] = 0`、`Z̃ = [x̃_exog, z̃]`。定数項は持たない）。入力
//! （`FeIvInput`）・固定効果の方向・前段・第一段階・弱操作変数診断・Wu-Hausmanは`FeTwoSlsEstimator`と共有する
//! （`common/`）。診断は第一段階だけに依存するので、同じデータ・`cov_type`なら2SLSと同じ値になる。
//! C統計量は事後診断の関数`fe_gmm_c_statistic`で、`fit()`では計算しない。
//! 定義式は`docs/methods/fe_iv.md`、判断とその理由は`docs/spec/fe-iv-spec.md`3.5節。
//!
//! # `fit`のパイプライン
//!
//! 1. 設定値の検査: `confidence_level` → `max_iter` → `tol`（交互射影） → `gmm_type`を共有の`GmmType`に直して
//!    `gmm_max_iter` → `gmm_tol`（`GmmType::validate`）。
//! 2. 前段（`prepare_within`）: 操作変数の数・singleton・定数列の検査、全列のwithin変換（1回だけ）、自由度の
//!    検証、変換後に分散が残らない列の検査。
//! 3. 重み行列の検証（`iv::gmm`と同じ`validate_weight_type`。`FeWeightType`に`Hac`は無い）、続けて`cov_type`の
//!    要件（`check_cov_requirements`。点推定の特異行列・完全適合・非収束より先に返す）。
//! 4. 初期推定`W₀ = (Z̃'Z̃)⁻¹`（2SLSと同じ点推定）。構造残差が丸め誤差の範囲で0なら完全適合。
//! 5. 方式に応じた再推定（`shared::gmm_iteration::gmm_iterate`。`iv::gmm`と同じコア）。`Cue`は2段階まで回した
//!    解を開始点に、`shared::gmm_cue`がwithin変換後の行列で`J(β)`を最小化する（`s_scale`は最適化に入れない）。
//! 6. 共分散: `cov_type`のモーメント分散`Ω̂`（`panel_moment_covariance`）で一般形のサンドイッチを作り
//!    （重みと`cov_type`は独立）、正規分布の推論表と傾き係数の同時Wald χ²検定を計算する。
//! 7. R²（構造残差ベース）。
//! 8. Hansen J過剰識別検定（過剰識別のとき。`gmm/hansen_j.rs`）。
//! 9. 第一段階・部分F。**点推定の前**に回す（第一段階は点推定に依存しない）。共線な外生変数・操作変数を、
//!    GMMの重みの`GMM_WEIGHT`より先に`stage=FIRST_STAGE`と`columns`つきで報告するため（FE-2SLS・`IV`と同じ）。
//!    第一段階の失敗は`stage=FIRST_STAGE`つきで`fit`全体を失敗させる。内生変数どうしの完全な共線は、構造式の`X̃`の
//!    ランク検査（完全な共線だけ。条件数が`5e7`を超えるだけでは弾かない）で`stage=SECOND_STAGE`つきで報告する（`GMM_BREAD`にしない）。Wu-Hausmanの補助回帰だけは構造式の
//!    エラーが隠れないよう、共分散・Waldの後に回す。
//!
//! # `cov_type`と自由度
//!
//! `cov_type`は`FeTwoSlsEstimator`と同じ`FeCovType`で、`Ω̂`の小標本補正も同じ（変換後の操作変数`Z̃`の
//! スコアに掛ける）。HC2・HC3のレバレッジは`Z̃`のレバレッジに吸収した効果の分を足す。推論は正規分布・χ²
//! （FE-2SLSのt・Fと違う）。
//!
//! # `Robust`重みの限界
//!
//! within変換した誤差は個体内で相関するので、`S = Σ ẽ²z̃z̃'`は小`T`で偏る（係数の一致性は保たれる）。小`T`では
//! 勧めず、個体でのクラスター重みを使う（理由は`fe-iv-spec.md`3.5節）。
//!
//! # `s_used`の尺度とHansen J
//!
//! `s_used()`は点推定に使った`S`（`n`で割らない和。`Classical`・`OneStep`は`σ̂²Z̃'Z̃`、`σ̂² = e'e/n`）をそのまま
//! 返す。Hansen Jは`Cluster`以外では`S`を`n/(n − neffects)`倍してから使う（`FeWeightType::s_scale`。点推定と
//! 標準誤差は`S`の定数倍に依らない）。within残差は`σ²(n − neffects)`程度しか持たず、そのままでは小`T`で
//! 過剰に棄却するため。`Classical`重みの`J`はFE-2SLSのSarganに一致する（`fe-iv-spec.md`3.5節）。
//!
//! # ファイル構成
//!
//! - `gmm/fit.rs`: `fit_fe_gmm`（上のパイプライン）
//! - `gmm/hansen_j.rs`: `fe_hansen_j`（Hansen J検定）
//! - `gmm/windmeijer.rs`: 2段階GMMの係数の分散共分散行列のWindmeijer補正
//! - `gmm/c_statistic.rs`: `fe_gmm_c_statistic`（C統計量。事後診断。within変換し直して`shared::gmm_c_statistic`を呼ぶ。
//!   2SLSの`c_stat()`も、`engine_pybind`が`cov_type`の系統から決めた`FeWeightType`で同じ関数を呼ぶ）
//! - `gmm/gmm_type.rs`: `FeGmmType`・`FeWeightType`（推定方式と重みの種類。`Hac`を持たない）
//!
//! 入力型・前段（`prepare_within`）・第一段階・弱操作変数診断・Wu-Hausmanは`common/`にあり、FE-2SLS（`two_sls.rs`）と共有する。

use faer::Mat;

use super::common::{
    FeIvInput, FeWuHausmanTest, FirstStageWithin, WeakInstrumentView, structural_fe_input,
};
use crate::panel::common::{DummyLeverageCache, PanelError};
use crate::panel::fe::{
    AbsorbedEffects, FeAbsorption, FeCovType, FeEffects, FeEstimator, FixedEffects,
};
use crate::shared::cov_rank::CovRankBound;
use crate::shared::effective_f::EffectiveF;
use crate::shared::kernel::HacKernel;
use crate::shared::kleibergen_paap::KleibergenPaap;
use crate::shared::overid_kind::OverIdKind;
use crate::shared::weak_instruments::CraggDonald;

mod c_statistic;
mod fit;
mod gmm_type;
mod hansen_j;
mod windmeijer;

pub use crate::shared::gmm_c_statistic::{CStatistic, CStatisticTarget, CueSettings};
pub use c_statistic::fe_gmm_c_statistic;
pub use gmm_type::{FeGmmType, FeWeightType};

/// 固定効果つきGMMの推定量。フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」）。
#[derive(Debug)]
pub struct FeGmmEstimator {
    input: FeIvInput,
    effects: FeEffects,
    gmm_type: FeGmmType,
    cov_type: FeCovType,
    /// `cov_params`にWindmeijer補正を使ったか。
    windmeijer: bool,
    /// 係数名（`x_exog`、`x_endog`の順）。
    param_names: Vec<String>,
    /// 構造式の係数`β̂`（k, 1）。
    params: Mat<f64>,
    /// 構造残差`ỹ − X̃β̂`（n, 1。within変換した空間）。
    residuals: Mat<f64>,
    /// 最終の係数に実際に使った重み行列`S`（l×l、`n`で割らない和）。
    s_used: Mat<f64>,
    n_iter: i64,
    converged: bool,
    df_model: usize,
    df_resid: usize,
    /// 吸収した効果の次元ごとの水準数（`effects`の順）。
    n_groups: Vec<usize>,
    dk_bandwidth_used: Option<f64>,
    /// `cov_type=Cluster`のとき、クラスター数`G`（`df_inference`は`G-1`）。`Cluster`以外では`None`。
    n_clusters: Option<usize>,
    std_errors: Mat<f64>,
    cov_params: Mat<f64>,
    test_stats: Mat<f64>,
    p_values: Mat<f64>,
    conf_lower: Mat<f64>,
    conf_upper: Mat<f64>,
    /// 傾き係数の同時Wald χ²検定の`(統計量, p値)`（自由度`k`）。`k = 0`なら`None`。
    wald: Option<(f64, f64)>,
    r_squared_within: f64,
    r_squared_between: f64,
    r_squared_overall: f64,
    /// Hansen J過剰識別検定。丁度識別、または内生変数が無いときは`None`。
    hansen_j: Option<hansen_j::FeHansenJ>,
    /// 弱操作変数診断が使う、第一段階のwithin変換済みの行列。内生変数が無ければ`None`。第一段階の
    /// 推定量そのものは持たない（`fit_with_first_stages`が呼び出し側へ渡して手放す）。
    first_stage_within: Option<FirstStageWithin>,
    /// 内生変数ごとの弱操作変数の部分F統計量（`x_endog`の順。名前つき）。内生変数が無ければ空。
    weak_instrument_f: Vec<(String, f64)>,
    /// Wu-Hausman内生性検定。内生変数が無い、または補助回帰が診断だけの理由で失敗したときは`None`。
    wu_hausman: Option<FeWuHausmanTest>,
    /// 交互射影が`y`・`x_exog`・`x_endog`の列から引いた各次元の効果（構造式の列の順）。閉形式の
    /// 1-wayとバランスな2-wayは`None`。`fixed_effects()`が使う。
    absorbed: Option<AbsorbedEffects>,
    /// `fit`で求めたHC2/HC3のダミーのレバレッジ（事後診断が使い回す。閉形式の場合とHC2/HC3以外は空）。
    dummy_leverage: DummyLeverageCache,
}

impl FeGmmEstimator {
    /// 固定効果つきGMMの点推定。契約はモジュールdocのパイプラインのとおり。
    ///
    /// `raise_on_non_convergence`が`true`で`gmm_type`が`Iterated`・`Cue`のとき、`max_iter`回以内に係数が収束
    /// しなければエラーにする（`false`なら`converged() == false`のまま返す）。`cov_type`は標準誤差の
    /// 種類（重みとは独立）、`confidence_level`は信頼区間の水準。
    ///
    /// # Errors
    /// - `confidence_level`が`(0, 1)`の範囲外なら`PanelError::WithinRegressionFailed`（吸収する次元の解決の次。他のどの検査より先。
    ///   続けて交互射影の`max_iter`・`tol`）
    /// - `Iterated`・`Cue`の`max_iter`・`tol`が範囲外なら`CommonError::InvalidGmmMaxIter`・`InvalidGmmTol`
    ///   （`PanelError::Common`。交互射影の設定の次）
    /// - 操作変数が内生変数より少なければ`PanelError::InsufficientInstruments`
    /// - 2-wayで`effects`が1つなら`PanelError::TwoWayRequiresTime`
    /// - singleton（`PanelError::SingletonGroup`）、生の値が全ての行で同じ列
    ///   （`PanelError::RegressorConstant`は役割つき、被説明変数は`CommonError::OutcomeConstant`）、
    ///   within変換後に分散がなくなる列（`PanelError::ZeroVarianceAfterDemeaning`は役割つき、被説明変数は
    ///   `PanelError::OutcomeConstantWithinEntity`）
    /// - 自由度が足りなければ`PanelError::InsufficientDegreesOfFreedom`（構造式を先に、次に操作変数）
    /// - `Cluster`の重みで、クラスター列の長さが観測数と違う・クラスター数が足りないとき
    ///   `CommonError::ClusterDimensionMismatch`・`InsufficientClusters`・
    ///   `InsufficientClustersForWeightMatrix`（過剰識別は`G < l`（`Iterated`・`Cue`は`G <= l`）、
    ///   丁度識別は`G <= l`）
    /// - 重み行列・`X̃'Z̃W Z̃'X̃`が数値的に特異なら`CommonError::NearSingularMatrix`
    /// - `confidence_level`が`(0, 1)`の範囲外なら`PanelError::WithinRegressionFailed`（`FeTwoSlsEstimator`と同じ）
    /// - `cov_type=Cluster`で`groups`が`None`なら`PanelError::ClusterColumnRequired`
    /// - `cov_type`の検証は`FeTwoSlsEstimator::fit`と同じ（クラスター数・時点数が`k`以下、2グループ退化、
    ///   DKのバンド幅など）。Wald χ²検定が数値的に定義できなければ`PanelError::WaldTestFailed`（`stage=OVERALL_WALD_TEST`。DKの`T <= k`も同じ段階）
    /// - Hansen Jの`S`が数値的に特異なら`CommonError::NearSingularMatrix`（点推定で反転成功済みなので到達しない）
    /// - 第一段階の推定・部分F統計量の失敗（内生変数を操作変数が完全に説明して`PerfectFit`、設計行列の特異など）は、
    ///   原因の`code`に`stage=FIRST_STAGE`を付けて返す。Wu-Hausmanの補助回帰が診断だけの理由（自由度不足・完全適合・
    ///   特異など）で定義できないときは`None`にして`fit`は失敗させず、それ以外の失敗は`stage=WU_HAUSMAN_REGRESSION`つき
    ///   （FE-2SLSと同じ）。第一段階は点推定の前に回すので、共線な外生変数・操作変数と第一段階の完全適合はGMMのエラーより先に返る。
    ///   内生変数どうしの共線は`stage=SECOND_STAGE`つきの`DESIGN_MATRIX_SINGULAR`。Wu-Hausmanは共分散・Waldの後に回す
    /// - 構造残差が丸め誤差の範囲で0なら`CommonError::PerfectFit`（完全適合。GMMに第二段階は無いので`stage`は付けない。`iv::gmm`と同じ）
    /// - `Iterated`・`Cue`が収束せず`raise_on_non_convergence`なら`CommonError::GmmNonConvergence`
    /// - 不均衡な2-wayと3次元以上で、交互射影が収束しなければ`PanelError::AbsorptionNotConverged`
    pub fn fit(
        input: FeIvInput,
        effects: FeEffects,
        gmm_type: FeGmmType,
        raise_on_non_convergence: bool,
        cov_type: FeCovType,
        confidence_level: f64,
    ) -> Result<Self, PanelError> {
        Self::fit_with_absorption(
            input,
            effects,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            &FeAbsorption::default(),
        )
    }

    /// [`Self::fit`]に、交互射影の打ち切り設定を渡す。
    ///
    /// # Errors
    /// [`Self::fit`]のエラーに加えて、`absorption`の値が範囲外なら`PanelError::InvalidTol`・
    /// `PanelError::InvalidMaxIter`。第一段階の失敗は`fit`のエラーに含まれる。
    pub fn fit_with_absorption(
        input: FeIvInput,
        effects: FeEffects,
        gmm_type: FeGmmType,
        raise_on_non_convergence: bool,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
    ) -> Result<Self, PanelError> {
        fit::fit_fe_gmm(
            input,
            effects,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            absorption,
            false,
            |_, _| (),
        )
        .map(|(estimator, _)| estimator)
    }

    /// [`Self::fit`]と同じ推定を、係数の分散共分散行列にWindmeijer（2005）補正を使って行う
    /// （`FeGmmType::TwoStep`のみ。`docs/methods/fe_iv.md`）。点推定・Hansen J・C統計量・Wu-Hausman・
    /// 弱操作変数診断は[`Self::fit`]と同じで、`cov_params`・標準誤差・検定統計量・信頼区間・全体Waldが
    /// 補正済みの分散から計算される。小標本補正は補正なしと同じで、丸識別では一致する。
    ///
    /// 補正が定義される組み合わせは、`weight`が`Robust`・`Cluster`、`cov_type`が重みと対応するもの
    /// （`Hc1`↔`Robust`、同じグループの`Cluster`↔`Cluster`）。利用者向けの検証は`engine_pybind`が行い、
    /// ここへ届く不適合な組み合わせはRust APIの誤用で`INTERNAL_ERROR`。
    ///
    /// # Errors
    /// [`Self::fit`]と同じ。
    pub fn fit_with_windmeijer(
        input: FeIvInput,
        effects: FeEffects,
        gmm_type: FeGmmType,
        raise_on_non_convergence: bool,
        cov_type: FeCovType,
        confidence_level: f64,
    ) -> Result<Self, PanelError> {
        fit::fit_fe_gmm(
            input,
            effects,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            &FeAbsorption::default(),
            true,
            |_, _| (),
        )
        .map(|(estimator, _)| estimator)
    }

    /// [`Self::fit_with_absorption`]と同じ推定を、内生変数ごとの第一段階の`FeEstimator`
    /// （`x̃_endog[j] ~ x̃_exog + 操作変数`のwithin回帰。`cov_type`は構造式と同じ。傾きのF検定は
    /// しないので`f_statistic()`は`None`）を`consume`に渡して、その戻り値を（`x_endog`の順に）一緒に
    /// 返す形で行う。`FeTwoSlsEstimator::fit_with_first_stages`と同じ契約。
    ///
    /// 第一段階の`FeEstimator`は、生の列・within行列・残差を持つので、内生変数の数だけ`fit`の終わりまで
    /// 持つとピークメモリがその数に比例して増える。`consume`はそれを受け取って必要な量だけ残す
    /// （`engine_pybind`は`FEResult`に変える）。
    ///
    /// `windmeijer`は[`Self::fit_with_windmeijer`]と同じ意味（`true`なら補正済みの分散）。
    ///
    /// # Errors
    /// [`Self::fit_with_absorption`]と、`windmeijer`が`true`のとき[`Self::fit_with_windmeijer`]と同じ。
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_first_stages<T>(
        input: FeIvInput,
        effects: FeEffects,
        gmm_type: FeGmmType,
        raise_on_non_convergence: bool,
        cov_type: FeCovType,
        confidence_level: f64,
        absorption: &FeAbsorption,
        windmeijer: bool,
        consume: impl FnMut(&str, FeEstimator) -> T,
    ) -> Result<(Self, Vec<T>), PanelError> {
        fit::fit_fe_gmm(
            input,
            effects,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            absorption,
            windmeijer,
            consume,
        )
    }

    /// 弱操作変数診断が読む量の借用（診断の計算は`common/weak_instruments.rs`で、FE-2SLSと共有する）。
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

    /// 推定方式。
    pub fn gmm_type(&self) -> &FeGmmType {
        &self.gmm_type
    }

    /// 係数名（`x_exog`、`x_endog`の順）。
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// 構造式の係数`β̂` (k, 1)。
    pub fn params(&self) -> &Mat<f64> {
        &self.params
    }

    /// 構造残差`ỹ − X̃β̂` (n, 1)。within変換した空間の値（`FeTwoSlsEstimator::residuals`と同じ）。
    pub fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    /// 最終の係数に使った重み行列`S` (l×l)。`n`で割らない和で、尺度はモジュールdoc「`s_used`の尺度」のとおり。
    pub fn s_used(&self) -> &Mat<f64> {
        &self.s_used
    }

    /// 推定回数（`OneStep`は1、`TwoStep`は2、`Iterated`は実際の回数、`Cue`はオプティマイザの反復数で、丁度識別は最適化せず2）。
    pub fn n_iter(&self) -> i64 {
        self.n_iter
    }

    /// 収束したか（`OneStep`・`TwoStep`は常に`true`。丁度識別の`Cue`も最適化せず`true`）。
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// モデル自由度`k + neffects`。
    pub fn df_model(&self) -> usize {
        self.df_model
    }

    /// 残差自由度`n − df_model`。
    pub fn df_resid(&self) -> usize {
        self.df_resid
    }

    /// 吸収した効果の次元ごとの水準数（`effects`の順）。
    pub fn n_groups(&self) -> &[usize] {
        &self.n_groups
    }

    /// 観測数。
    pub fn nobs(&self) -> usize {
        self.input.nobs()
    }

    /// 推定に使った`cov_type`。
    pub fn cov_type(&self) -> &FeCovType {
        &self.cov_type
    }

    /// `cov_params`にWindmeijer（2005）補正を使ったか。
    pub fn windmeijer(&self) -> bool {
        self.windmeijer
    }

    /// `Dk`のとき実際に使われたバンド幅。`Dk`以外では`None`。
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

    /// 標準誤差 (k, 1)。
    pub fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    /// クラスターロバスト・Driscoll-Kraayの`cov_params`のランクの上限がパラメータ数を下回る
    /// ときの上限。過剰識別のCUEは、目的関数の一次条件が重みの微分を含むので、スコアの総和が
    /// 0にならない（構造式は`G > q = p`・`T > q`が必須なので、この区別は結果に出ない）。
    pub fn cov_rank_bound(&self) -> Option<CovRankBound> {
        let overidentified = self.input.k_instruments() > self.input.k_endog();
        let scores_sum_to_zero =
            !(overidentified && matches!(self.gmm_type, FeGmmType::Cue { .. }));
        CovRankBound::below_params(
            self.cov_type.score_groups()?,
            self.cov_params.nrows(),
            scores_sum_to_zero,
        )
    }

    /// 係数の分散共分散行列 (k, k)。
    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// z統計量 (k, 1)。正規分布で検定する。
    pub fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    /// 両側p値 (k, 1)（正規分布）。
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

    /// 傾き係数の同時Wald χ²検定の統計量（自由度`k`）。係数が無ければ`None`。
    pub fn wald_statistic(&self) -> Option<f64> {
        self.wald.map(|(statistic, _)| statistic)
    }

    /// 傾き係数の同時Wald χ²検定のp値。係数が無ければ`None`。
    pub fn wald_p_value(&self) -> Option<f64> {
        self.wald.map(|(_, p_value)| p_value)
    }

    /// within R²（構造残差ベース。`1 − e'e/ỹ'ỹ`。負や1を超える値もありうる）。
    pub fn r_squared_within(&self) -> f64 {
        self.r_squared_within
    }

    /// between R²（`β̂`と実際の`X`で`FeEstimator`と同じ式）。
    pub fn r_squared_between(&self) -> f64 {
        self.r_squared_between
    }

    /// overall R²（`β̂`と実際の`X`で`FeEstimator`と同じ式）。
    pub fn r_squared_overall(&self) -> f64 {
        self.r_squared_overall
    }

    /// Hansen J過剰識別検定の統計量（`J = (Z̃'ẽ)'S⁻¹(Z̃'ẽ)`）。丁度識別・内生変数なしは`None`。
    pub fn hansen_j_statistic(&self) -> Option<f64> {
        self.hansen_j.map(|test| test.statistic)
    }

    /// 過剰識別検定の種類。GMMは常に`HansenJ`（古典重み・1段階でSargan統計量と値が一致しても式はHansen J）。
    /// `hansen_j_statistic()`が`None`のときだけ`None`。
    pub fn hansen_j_kind(&self) -> Option<OverIdKind> {
        self.hansen_j.map(|_| OverIdKind::HansenJ)
    }

    /// Hansen J検定のp値（`χ²(df)`の上側確率）。丁度識別・内生変数なしは`None`。
    pub fn hansen_j_p_value(&self) -> Option<f64> {
        self.hansen_j.map(|test| test.p_value)
    }

    /// Hansen J検定の自由度（`len(instruments) − len(x_endog)`）。丁度識別・内生変数なしは`None`。
    pub fn hansen_j_df(&self) -> Option<usize> {
        self.hansen_j.map(|test| test.df)
    }

    /// 内生変数ごとの弱操作変数の部分F統計量（`x_endog`の順）。除外操作変数`q`個の係数がゼロという制限の、
    /// 等分散前提のネストF検定で、第一段階だけに依存する（GMMの重み・`cov_type`に依らない）。分母の自由度は
    /// `n − l − neffects`（[`Self::weak_instrument_f_df`]）。内生変数が1個ならCragg-Donaldと一致する。
    pub fn weak_instrument_f_statistics(&self) -> &[(String, f64)] {
        &self.weak_instrument_f
    }

    /// 部分F統計量のF分布の自由度`(除外操作変数の数, n − l − neffects)`（`l = k_exog + k_instruments`）。
    /// 内生変数が無ければ`None`。
    pub fn weak_instrument_f_df(&self) -> Option<(usize, usize)> {
        self.weak_view().weak_instrument_f_df()
    }

    /// Cragg-Donald Wald F統計量とStock-Yogoの臨界値（吸収した効果の分を自由度から引く。等分散前提で
    /// `cov_type`に依らない）。第一段階だけに依存するので、`FeTwoSlsEstimator::cragg_donald`と同じ値になる。
    ///
    /// # Errors
    /// 統計量が定義できないとき（内生変数が無い、内生変数が共線、第一段階が完全フィット、外生変数と
    /// 除外操作変数の共線など）`PanelError::WeakInstrumentStatisticUndefined`。
    pub fn cragg_donald(&self) -> Result<CraggDonald, PanelError> {
        self.weak_view().cragg_donald()
    }

    /// `fit`に渡した`cov_type`に頑健なKleibergen-Paap統計量（rk LMとrk Wald F）。GMMの重みには依らない
    /// （`cov_type`と重みは独立の選択）。
    ///
    /// # Errors
    /// 両方とも定義できないとき（`Dk`で時点数が除外操作変数の数`− 内生変数の数 + 1`以下の場合を含む）
    /// `PanelError::WeakInstrumentStatisticUndefined`。
    pub fn kleibergen_paap(&self) -> Result<KleibergenPaap, PanelError> {
        self.weak_view().kleibergen_paap()
    }

    /// `fit`に渡した`cov_type`に頑健なMontiel Olea-Pflueger有効F統計量と、Patnaik臨界値。内生変数が1個の
    /// ときだけ定義される。`alpha`は臨界値の水準（0〜1）。
    ///
    /// # Errors
    /// - 内生変数が1個でないとき`PanelError::EffectiveFEndogenousCount`、`alpha`が(0, 1)の外のとき
    ///   `PanelError::AlphaOutOfRange`
    /// - 統計量が定義できないとき`PanelError::WeakInstrumentStatisticUndefined`
    pub fn effective_f(&self, alpha: f64) -> Result<EffectiveF, PanelError> {
        self.weak_view().effective_f(alpha)
    }

    /// Wu-Hausman内生性検定の統計量（F）。内生変数が無いとき、または補助回帰が自由度不足・`v̂`の分散ゼロ・
    /// 完全適合・特異などで検定できないときは`None`（構造式の推定結果とは無関係なので、`fit`は失敗しない）。
    ///
    /// 補助回帰は最小二乗なので、GMMの点推定・重みに依らず、`fit`に渡した`cov_type`の共分散でのWald検定。
    /// 同じデータ・`cov_type`なら`FeTwoSlsEstimator::wu_hausman_statistic`と同じ値になる。
    pub fn wu_hausman_statistic(&self) -> Option<f64> {
        self.wu_hausman.map(|test| test.statistic)
    }

    /// Wu-Hausman内生性検定のp値。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_p_value(&self) -> Option<f64> {
        self.wu_hausman.map(|test| test.p_value)
    }

    /// Wu-Hausman内生性検定のF分布の自由度`(分子, 分母)`。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_df(&self) -> Option<(usize, usize)> {
        self.wu_hausman.map(|test| test.df)
    }

    /// 固定効果自体（α_i、2-wayはγ_tも）を事後的に復元する。構造式の`y`・実際の`X`・GMMの係数`β̂`から
    /// `FeEstimator::fixed_effects`と同じ規約で計算する（`α_i = ȳ_i − x̄_i'β̂`、`X`は実際の内生変数。
    /// `FeTwoSlsEstimator::fixed_effects`と同じ復元で、係数だけが違う）。構造式の`y`・`X`は、推定量が
    /// 複製を持たないので、呼び出し時に`input`から組み立てる。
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
