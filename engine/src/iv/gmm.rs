//! GMM（一般化モーメント法）による2SLS/IVの共通推定コア。定義式は`docs/methods/iv.md`、判断とその理由は
//! `docs/spec/iv-spec.md`、直交座標での計算は`docs/spec/orthogonal-coordinates.md`4.2節。
//!
//! 記号: 全操作変数`Z = [x_exog, instruments]`（n×l）、構造設計行列`X = [x_exog, x_endog]`（n×k。実際の
//! 内生変数を使い、2SLSの第二段階のような`X̂`への置き換えはしない）。重み`W`の点推定は
//! `β̂(W) = (X'ZWZ'X)⁻¹X'ZWZ'y`。
//!
//! ## `GmmType`と点推定への影響
//!
//! `W`の選び方（`weight_type`）が点推定自体を変える（`cov_type`が点推定に影響しないOLS・2SLSと違う）。
//! 方式ごとに使う設定だけを持つenumにして、矛盾した組み合わせを型で表現できないようにしている。
//!
//! - `OneStep`: `W₀ = (Z'Z)⁻¹`の初期推定がそのまま最終推定（2SLSの点推定と一致）。`weight_type`は
//!   点推定にもHansen Jにも使わないので持たず、検証もしない。
//! - `TwoStep { weight }`: 初期推定の残差から`S`を作り、`W = S⁻¹`で1回だけ再推定する。`weight`の妥当性は
//!   `validate_weight_type`で検証する。
//! - `Iterated { weight, max_iter, tol }`: 再推定を、収束するか`max_iter`回（初回推定を含む）まで繰り返す。
//!   `max_iter`は3以上（2回以下は`TwoStep`と紛らわしいため`CommonError::InvalidGmmMaxIter`）。
//! - `Cue { weight, max_iter, tol }`: `TwoStep`の解を開始点に`J(β)`を最小化する（`shared/gmm_cue.rs`）。
//!
//! `Cluster`の重みは、`Iterated`・`Cue`が`TwoStep`より1つ多いクラスターを要る（`validate_weight_type`）。
//!
//! ## 収束条件
//!
//! `Iterated`は係数を要素ごとに比べ（`gmm_coefficients_converged`。相対`tol`と、係数がゼロに近いときの
//! ための絶対誤差の床`min(tol, GMM_CONVERGENCE_ATOL)`。既定の`tol`では`1e-8`）、収束した時点で打ち切る。収束しなければ
//! `raise_on_non_convergence=true`（既定）は`CommonError::GmmNonConvergence`、`false`は`converged=false`で
//! 返す。`OneStep`・`TwoStep`は判定しないので`converged`は常に`true`、`n_iter`は1・2。`Cue`は係数の
//! 変化ではなく勾配で判定する（`shared/gmm_cue.rs`のモジュールdoc）。
//!
//! ## `weight_type`ごとの`S`
//!
//! `Classical`は`Z'Z`、`Robust`は`Σ êᵢ²zᵢzᵢ'`、`Cluster`はクラスターごとのスコア和の外積、`Hac`は
//! カーネルHAC（Bartlett・Parzen・QS。時系列の相関を仮定し、パネルのDriscoll-Kraayではない）。`shared::covariance`の
//! 外積の和・カーネル和・クラスターの蓄積を`Z`で呼ぶ（`shared/gmm_weight.rs`）。
//!
//! `S`は逆行列を重みにする以外に使わず、**正のスカラー倍で点推定が変わらない**ので、係数の共分散と違って
//! 小標本補正を持たない。`Classical`の点推定に`σ̂²`が要らないのも同じ理由で、このとき`TwoStep`は2SLSと
//! 一致する。Hansen Jは`S`の尺度に依存するので別扱い（次節）。
//!
//! ## Hansen J過剰識別検定
//!
//! `J = (Z'ê)'S⁻¹(Z'ê)`（`ê`は最終推定の残差、`S`は最終推定に使った重み）。自由度は
//! `len(instruments) - len(x_endog)`で、丁度識別は`None`。
//!
//! - **`n`で割らない**: `S`は`n`で正規化していない和なので、標準形の`n`は相殺する。
//! - **`Classical`はHansen Jのためだけに`σ̂²₀Z'Z`が要る**（`σ̂²₀ = ê₀'ê₀/n`は初期推定の残差。`OneStep`では
//!   最終残差と同じ）。他の`weight_type`の`S`と尺度が揃い、`TwoStep`のとき2SLSのSargan統計量と一致する。
//!
//! ## Wu-Hausman内生性検定
//!
//! 2SLSと同じ補助回帰（`common/wu_hausman.rs`）で、GMMの点推定・重みを使わない。点推定・共分散・Waldの後に
//! 回して構造式のエラーを先に返し、補助回帰だけの問題は`None`にする（`docs/spec/iv-spec.md`3.6節）。
//!
//! ## 標準誤差・検定統計量（`cov_type`対応）
//!
//! `weight_type`（点推定の重み）と`cov_type`（共分散の計算）は独立なので、**常に一般形のサンドイッチ**
//! `B⁻¹(X'ZWΩ̂WZ'X)B⁻¹`（`B = X'ZWZ'X`、`W = S_used⁻¹`）を使う（`shared/gmm.rs`は`B`を作らず直交座標で
//! 求める）。`S_used`の正のスカラー倍は`cov_params`も変えない。`Ω̂`は`gmm/sandwich.rs`が`Z`で組み立てる:
//!
//! - `classical`: `σ̂²Z'Z`。`σ̂²`は**中心化した**残差の二乗和を`df_resid`で割る（GMMの一次条件は
//!   `ē=0`を保証しない）。
//! - `hc0`〜`hc3`・`cluster`: **小標本補正の`k`は操作変数の数`l`ではなく構造方程式の係数の数**
//!   （残差は`k`個のパラメータで推定されている）。点推定用の`S`は補正を持たないので使い回さない。
//!   HC2・HC3のレバレッジは`Z`から計算し、外部の参照実装が無い（`docs/spec/iv-spec.md`4章）。
//! - `hac`: 補正が無いので点推定用の`hac_moment_covariance`をそのまま使う。
//!
//! 検定分布はz、全体検定は常にロバストWald（χ²。`df_model`で割らない。`docs/spec/iv-spec.md`2章・3.2節）。
//! `R²`・調整済み`R²`は2SLSと同じ式。
//!
//! ## 2SLSとの共通化の判断
//!
//! `Classical`のGMMと2SLSは点推定が一致するが、`TwoSlsEstimator::fit`を`GmmEstimator`に委譲しない
//! （持つ推論統計量と第一段階の使い方が違う。理由は`docs/spec/iv-spec.md`1.2節）。共分散・検定の中立な
//! 計算は`shared`の関数を共有し、レバレッジ・補正係数・`Ω̂`の組み立てだけを推定量ごとに決める。

use crate::iv::common::{IvError, IvEstimate, IvInput};
use crate::linear::ols::CovType;
use crate::shared::inference;
use crate::shared::kernel::HacKernel;
use crate::shared::overid_kind::OverIdKind;
use faer::Mat;

mod c_statistic;
mod fit;
mod hansen_j;
mod sandwich;
#[cfg(test)]
mod test_support;
mod windmeijer;

pub use crate::shared::gmm_iteration::GmmType;
pub use crate::shared::gmm_weight::WeightType;
pub use c_statistic::{
    CStatistic, CStatisticTarget, CueSettings, compute_c_statistic, compute_c_statistic_with,
    weight_type_for_cov_type,
};

/// GMMの点推定結果・標準誤差・検定統計量（モジュール冒頭のdocコメント
/// 「標準誤差・検定統計量（`cov_type`対応）」参照）。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
#[derive(Debug)]
pub struct GmmEstimator {
    params: Mat<f64>,
    param_names: Vec<String>,
    dep_var_name: String,
    /// 最終推定値に基づく残差 `e = y - Xβ̂`（n, 1）。
    residuals: Mat<f64>,
    /// 指定された推定方式（重み行列の種別・反復設定を含む）。
    gmm_type: GmmType,
    /// 実際に実行した推定回数（初回推定を含む。1段階は1、2段階は2、
    /// 反復は`max_iter`以下）。
    n_iter: i64,
    /// 収束したかどうか。`Iterated`・`Cue`以外は収束判定自体を行わないため常に`true`
    /// （モジュール冒頭のdocコメント「収束条件」参照）。
    converged: bool,
    nobs: usize,
    k: usize,
    /// 呼び出し元が指定した`cov_type`（`weight_type`とは独立、モジュール冒頭のdocコメント
    /// 「標準誤差・検定統計量（`cov_type`対応）」参照）。
    cov_type: CovType,
    /// 係数の分散共分散行列にWindmeijer（2005）補正を使ったか（`TwoStep`のみ。`cov_params`以下の
    /// 標準誤差・検定統計量・全体Waldに効き、点推定・Hansen Jは変わらない）。
    windmeijer: bool,
    /// 実際に使われたHACのカーネルとバンド幅（バンド幅は明示指定値、または未指定時に経験則で
    /// 自動計算した値）。`cov_type=Hac`、または点推定の重み行列`weight_type=Hac`
    /// （2段階・反復のみ）のいずれかが該当するときに`Some`、どちらも該当しなければ`None`。
    /// 両方がHacでカーネルかバンド幅が異なる場合は`cov_type`側を優先する（`engine_pybind`は両者に
    /// 同じ`hac_kernel`・`hac_bandwidth`を渡すため通常は一致する）。`CovType::Hac`/`WeightType::Hac`の
    /// `bandwidth`はユーザー指定値のまま変更しないため別フィールドで保持する。
    hac_used: Option<(HacKernel, f64)>,
    /// 実際に使われたクラスター数`G`。`cov_type=Cluster`、または点推定の重み`weight_type=Cluster`
    /// （2段階・反復のみ）が該当するときに`Some`（両方該当する場合は`cov_type`側のグループ）。
    n_clusters: Option<usize>,
    /// 標準誤差 (k, 1)。`cov_type`に応じたサンドイッチ型分散の対角成分の平方根。
    std_errors: Mat<f64>,
    /// 係数の分散共分散行列 (k, k)。`std_errors`はこの対角成分の平方根。
    cov_params: Mat<f64>,
    /// z統計量 (k, 1) = params / std_errors（`docs/spec/iv-spec.md`3.2節、GMMはz分布）。
    test_stats: Mat<f64>,
    /// 両側p値 (k, 1)。標準正規分布に基づく。
    p_values: Mat<f64>,
    conf_lower: Mat<f64>,
    conf_upper: Mat<f64>,
    df_resid: usize,
    df_model: usize,
    r_squared: f64,
    adj_r_squared: f64,
    /// F統計量。常にロバストWald検定（χ²、`df_model`で割らない生の二次形式、
    /// モジュール冒頭のdocコメント参照）。
    wald_statistic: Option<f64>,
    wald_p_value: Option<f64>,
    /// Hansen J過剰識別検定（`docs/spec/iv-spec.md`3.5節）の統計量。丁度識別
    /// （自由度`len(instruments) - len(x_endog)`が0）なら`None`（モジュール冒頭の
    /// docコメント「Hansen J過剰識別検定」参照）。
    hansen_j_statistic: Option<f64>,
    hansen_j_p_value: Option<f64>,
    /// Hansen J検定のχ²分布の自由度`len(instruments) - len(x_endog)`。丁度識別なら`None`。
    hansen_j_df: Option<usize>,
    /// Wu-Hausman内生性検定（回帰ベース、`docs/spec/iv-spec.md`3.6節）の統計量。`cov_type`に従い、
    /// GMMの重みには依らない（同じデータ・`cov_type`なら2SLSと同じ値）。`x_endog=[]`、または補助回帰が
    /// 想定内の理由で推定不能（設計行列が特異・観測数不足等、`common/wu_hausman.rs`）なら`None`。
    wu_hausman_statistic: Option<f64>,
    wu_hausman_p_value: Option<f64>,
    /// Wu-Hausman検定のF分布の自由度`(分子, 分母)`。`wu_hausman_statistic`と同じ条件で`None`。
    wu_hausman_df: Option<(usize, usize)>,
}

impl GmmEstimator {
    /// `IvInput`からGMMの点推定を求める（推定方式は`GmmType`、
    /// モジュール冒頭のdocコメント「`GmmType`と点推定への影響」・
    /// 「収束条件」参照）。
    ///
    /// # Errors
    /// 検査は、`validate_iv_fit_inputs`が次の順に行う（設定値の検査をデータの大きさに依る検査より先に行う）。
    ///
    /// - `confidence_level`が`(0, 1)`の範囲外:
    ///   `IvError::Common(CommonError::InvalidConfidenceLevel)`
    /// - `Iterated`の`max_iter`が3以上`MAX_ITER_LIMIT`以下でない（負値を含む）: `CommonError::InvalidGmmMaxIter`
    /// - `Iterated`の`tol`が正の有限値でない（0以下・NaN・inf）: `CommonError::InvalidGmmTol`
    /// - 識別の順序条件`len(instruments) >= len(x_endog)`を満たさない:
    ///   `IvError::InsufficientInstruments`
    /// - 観測数`n`が`k`（構造方程式の係数の数）以下:
    ///   `IvError::Common(CommonError::InsufficientObservations)`
    /// - 観測数`n`が全操作変数の数`l`（`x_exog ++ instruments`、定数項込み）以下（`n > k`でも）:
    ///   `IvError::InsufficientObservationsForFirstStage`
    ///
    /// 以降のエラー:
    ///
    /// - `raise_on_non_convergence=true`かつ`Iterated`が`max_iter`回
    ///   以内に収束しなかった: `CommonError::GmmNonConvergence`
    /// - `TwoStep`/`Iterated`の`weight`が`Hac`で`bandwidth`が不正: `CommonError::InvalidHacBandwidth`・`HacBandwidthNotInteger`
    /// - `TwoStep`/`Iterated`の`weight`が`Cluster`でグループキー未指定・クラスター数不足:
    ///   `IvError::Common(CommonError::MissingClusterColumn` /
    ///   `CommonError::InsufficientClusters)`
    /// - `TwoStep`/`Iterated`の`weight`が`Cluster`でクラスター数`g`が全操作変数の数`l`に対して不足
    ///   （過剰識別は`g < l`（`Iterated`・`Cue`は`g <= l`）、丁度識別（`l == k`）は`g <= l`）:
    ///   `CommonError::InsufficientClustersForWeightMatrix`（重み行列`S`（l×l）が構造的に
    ///   特異。`validate_weight_type`で検証する）
    /// - `Z'Z`または`X'WX`型のブレッド行列が（数値的に）特異（上記の`g`と`l`の関係で
    ///   事前に弾けない悪条件のbackstop）:
    ///   `IvError::Common(CommonError::NearSingularMatrix)`
    /// - `cov_type=Cluster`でグループキー未指定・クラスター数不足:
    ///   `IvError::Common(CommonError::MissingClusterColumn` /
    ///   `CommonError::InsufficientClusters)`
    /// - `cov_type=Cluster`でクラスター数`g`が傾き係数の数`q`（`k - k_constant`）以下:
    ///   `IvError::Common(CommonError::InsufficientClustersForInference)`（`rank(Ŝ) ≤ g-1`
    ///   のためロバストWald（χ²）検定の`q×q`部分行列が構造的に特異になる。過剰識別のCUEは
    ///   スコアの総和が0にならず`g == q`では特異とは限らないが、同じ条件で拒否する）
    /// - `cov_type=Hac`の`bandwidth`が不正: `CommonError::InvalidHacBandwidth`・`HacBandwidthNotInteger`
    pub fn fit(
        input: IvInput,
        gmm_type: GmmType,
        raise_on_non_convergence: bool,
        cov_type: CovType,
        confidence_level: f64,
    ) -> Result<Self, IvError> {
        fit::fit_gmm(
            input,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            None,
            false,
        )
    }

    /// [`Self::fit`]と同じ推定を、係数の分散共分散行列にWindmeijer（2005）補正を使って行う
    /// （`GmmType::TwoStep`のみ。`docs/methods/iv.md`）。点推定・Hansen J・C統計量・Wu-Hausmanは
    /// [`Self::fit`]と同じで、`cov_params`・標準誤差・検定統計量・信頼区間・全体Waldが補正済みの
    /// 分散から計算される。補正済みの分散は、効率的GMMの分散`(G'S⁻¹G)⁻¹`（`S`は1段階目の残差で作った
    /// 重み）に`β̂₁`の推定誤差の補正項を足したもので、補正なしの一般形のサンドイッチ（`Ω̂`が2段階目の
    /// 残差で作られる）とは過剰識別のとき値が違う（丁度識別では一致する）。
    ///
    /// 補正が定義される組み合わせは、`gmm_type`が`TwoStep`で`weight`が`Robust`・`Cluster`・`Hac`、
    /// `cov_type`が重みと対応するもの（`Hc0`・`Hc1`↔`Robust`、`Cluster`↔`Cluster`、`Hac`↔`Hac`）。
    /// 利用者向けの検証（`OPTION_UNUSED`・`WINDMEIJER_COV_TYPE_MISMATCH`）は`engine_pybind`が行い、
    /// ここへ届く不適合な組み合わせはRust APIの誤用で`INTERNAL_ERROR`。
    ///
    /// # Errors
    /// [`Self::fit`]と同じ。
    pub fn fit_with_windmeijer(
        input: IvInput,
        gmm_type: GmmType,
        raise_on_non_convergence: bool,
        cov_type: CovType,
        confidence_level: f64,
    ) -> Result<Self, IvError> {
        fit::fit_gmm(
            input,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            None,
            true,
        )
    }

    /// [`Self::fit`]と同じ推定を、呼び出し側が回した第一段階の残差でWu-Hausman検定を行う形で実行する
    /// （`engine_pybind`は第一段階を診断のために先に回しているので、残差を渡して二重に回さない）。
    ///
    /// `first_stage_residuals`は内生変数ごとの第一段階のOLS残差`v̂`（`x_endog`の順、各`n`個）で、
    /// 各列は`x_endog[j] ~ x_exog + instruments`（`input`が定数項を持つなら定数項つき）を最小二乗で当てはめた
    /// 残差でなければならない（[`compute_first_stage_with`](crate::iv::common::compute_first_stage_with)の
    /// 結果の`residuals()`。OLSの残差は`cov_type`に依らない）。検査するのは列の数と長さだけで、
    /// 別の残差を渡すとWu-Hausmanの値が黙って誤る。点推定・重み・共分散には影響しない。
    /// 内生変数の数・長さが合わない残差は`INTERNAL_ERROR`で拒否する。借用で受け取り、複製しない。
    /// `windmeijer`は[`Self::fit_with_windmeijer`]と同じ意味（`true`なら補正済みの分散）。
    ///
    /// # Errors
    /// [`Self::fit`]と、`windmeijer`が`true`のとき[`Self::fit_with_windmeijer`]と同じ。
    pub fn fit_with_first_stage_residuals(
        input: IvInput,
        gmm_type: GmmType,
        raise_on_non_convergence: bool,
        cov_type: CovType,
        confidence_level: f64,
        first_stage_residuals: &[&[f64]],
        windmeijer: bool,
    ) -> Result<Self, IvError> {
        fit::fit_gmm(
            input,
            gmm_type,
            raise_on_non_convergence,
            cov_type,
            confidence_level,
            Some(first_stage_residuals),
            windmeijer,
        )
    }

    /// 係数の分散共分散行列にWindmeijer補正を使ったか（[`Self::fit_with_windmeijer`]）。
    pub fn windmeijer(&self) -> bool {
        self.windmeijer
    }

    /// 指定された推定方式（重み行列の種別・反復設定を含む）。
    pub fn gmm_type(&self) -> &GmmType {
        &self.gmm_type
    }

    /// 点推定に使った重み行列の種別。1段階GMM（`weight_type`を使わない）は`None`。
    pub fn weight_type(&self) -> Option<&WeightType> {
        match &self.gmm_type {
            GmmType::OneStep => None,
            GmmType::TwoStep { weight }
            | GmmType::Iterated { weight, .. }
            | GmmType::Cue { weight, .. } => Some(weight),
        }
    }

    /// 実際に実行した推定回数（初回推定を含む）。`Cue`はオプティマイザの反復回数。
    pub fn n_iter(&self) -> i64 {
        self.n_iter
    }

    /// 収束したかどうか。`Iterated`・`Cue`以外は常に`true`
    /// （`fit()`のdocコメント「収束条件」参照）。
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Hansen J過剰識別検定の統計量。丁度識別（自由度0）の場合は`None`
    /// （`docs/spec/iv-spec.md`3.5節、`fit()`のdocコメント参照）。
    pub fn hansen_j_statistic(&self) -> Option<f64> {
        self.hansen_j_statistic
    }

    /// 過剰識別検定の種類。GMMは常に`HansenJ`（古典重み・1段階でSargan統計量と値が一致しても式はHansen J）。
    /// `hansen_j_statistic()`が`None`のときだけ`None`。
    pub fn hansen_j_kind(&self) -> Option<OverIdKind> {
        self.hansen_j_statistic.map(|_| OverIdKind::HansenJ)
    }

    /// Hansen J検定の自由度（χ²）。`hansen_j_statistic()`と同じ条件で`None`。
    pub fn hansen_j_df(&self) -> Option<usize> {
        self.hansen_j_df
    }

    /// Hansen J検定のp値。`hansen_j_statistic()`と同じ条件で`None`。
    pub fn hansen_j_p_value(&self) -> Option<f64> {
        self.hansen_j_p_value
    }

    /// Wu-Hausman内生性検定（回帰ベース）の統計量。`cov_type`に従い、GMMの重みには依らない
    /// （同じデータ・`cov_type`なら`TwoSlsEstimator::wu_hausman_statistic`と同じ値）。
    /// `x_endog=[]`、または補助回帰が想定内の理由で推定不能なら`None`（`fit()`は失敗しない）。
    pub fn wu_hausman_statistic(&self) -> Option<f64> {
        self.wu_hausman_statistic
    }

    /// Wu-Hausman内生性検定のp値。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_p_value(&self) -> Option<f64> {
        self.wu_hausman_p_value
    }

    /// Wu-Hausman内生性検定のF分布の自由度`(分子, 分母)`。`wu_hausman_statistic()`と同じ条件で`None`。
    pub fn wu_hausman_df(&self) -> Option<(usize, usize)> {
        self.wu_hausman_df
    }

    /// `wald_statistic()`の自由度（χ²）。傾き係数が無く検定対象が存在しないときは`None`（`wald_statistic()`と同じ条件）。分母の自由度は無い。
    pub fn wald_df(&self) -> Option<usize> {
        (self.df_model > 0).then_some(self.df_model)
    }
}

impl IvEstimate for GmmEstimator {
    /// GMMの点推定値（`param_names()`と対応する順序、`const`を含む）。
    fn params(&self) -> &Mat<f64> {
        &self.params
    }

    /// 係数名（`x_exog_names ++ x_endog_names`、`x_exog`に定数項を含む場合は先頭が`"const"`）。
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// 被説明変数名。
    fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    /// 観測数 n。
    fn nobs(&self) -> usize {
        self.nobs
    }

    /// 係数の数 k（定数項を含む、`x_exog`と`x_endog`の合計）。
    fn k(&self) -> usize {
        self.k
    }

    /// 過剰識別のCUEは、目的関数の一次条件が重みの微分を含むので、総和が0にならない。
    /// Windmeijer補正はサンドイッチ型でないが、クラスターでは重みと同じグループが要り、重みの
    /// 正則性からパラメータ数より多いクラスターが必要になるので、上限が下回ることは無い。
    fn cluster_scores_sum_to_zero(&self) -> bool {
        let overidentified = self.hansen_j_df.is_some();
        !(overidentified && matches!(self.gmm_type, GmmType::Cue { .. }))
    }

    /// 使用した標準誤差の種別（呼び出し元が指定した`cov_type`、`weight_type`とは独立）。
    fn cov_type(&self) -> &CovType {
        &self.cov_type
    }

    fn hac_kernel_used(&self) -> Option<HacKernel> {
        self.hac_used.map(|(kernel, _)| kernel)
    }

    fn hac_bandwidth_used(&self) -> Option<f64> {
        self.hac_used.map(|(_, bandwidth)| bandwidth)
    }

    fn n_clusters(&self) -> Option<usize> {
        self.n_clusters
    }

    /// 最終推定値に基づく残差 `e = y - Xβ̂`（n, 1）。
    fn residuals(&self) -> &Mat<f64> {
        &self.residuals
    }

    /// 標準誤差 (k, 1)。
    fn std_errors(&self) -> &Mat<f64> {
        &self.std_errors
    }

    /// `cov_type`に応じた係数の分散共分散行列 (k, k)。
    fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    /// z統計量 (k, 1)。
    fn test_stats(&self) -> &Mat<f64> {
        &self.test_stats
    }

    /// `test_stats`の従う分布（標準正規分布、自由度なし）。
    fn stat_dist(&self) -> inference::StatDist {
        inference::StatDist::Normal
    }

    /// 両側p値 (k, 1)。
    fn p_values(&self) -> &Mat<f64> {
        &self.p_values
    }

    /// 信頼区間の下限 (k, 1)。
    fn conf_lower(&self) -> &Mat<f64> {
        &self.conf_lower
    }

    /// 信頼区間の上限 (k, 1)。
    fn conf_upper(&self) -> &Mat<f64> {
        &self.conf_upper
    }

    /// 残差の自由度 n - k。
    fn df_resid(&self) -> usize {
        self.df_resid
    }

    /// モデルの自由度（定数項を除く傾き係数の数）。
    fn df_model(&self) -> usize {
        self.df_model
    }

    /// 決定係数。
    fn r_squared(&self) -> f64 {
        self.r_squared
    }

    /// 自由度調整済み決定係数。
    fn adj_r_squared(&self) -> f64 {
        self.adj_r_squared
    }

    /// F統計量。常にロバストWald検定（χ²、`df_model`で割らない生の二次形式、
    /// モジュール冒頭のdocコメント参照）。
    fn wald_statistic(&self) -> Option<f64> {
        self.wald_statistic
    }

    /// F統計量のp値。
    fn wald_p_value(&self) -> Option<f64> {
        self.wald_p_value
    }
}
