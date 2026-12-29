//! 2SLSの残差から作った重みで再推定した解のHansen J。IVの2SLSとFE-2SLSの、`cov_type`がClassical
//! 以外のときの過剰識別検定が共有する。
//!
//! 2段階GMMの2回目の推定と同じ処理で、`gmm_iterate`のループ本体（`gmm_reweighted_step`）と同じ部品を、
//! `Z`を`X`の組み立て前に手放せるよう2つに分けて呼ぶ。不均一分散・クラスター・自己相関に頑健な
//! score検定（Wooldridge, 1995）と代数的に同じ量で、2SLS推定値そのもので評価した`(Z'e)'S⁻¹(Z'e)`とは
//! 別物（後者は`S⁻¹`が`Z'e`の漸近分散の一般化逆行列にならず、χ²に従わない）。定義と理由は
//! `docs/spec/iv-spec.md`3.5節。
//!
//! 重みの`S`は小標本補正もレバレッジ補正も含まない素の和（`gmm_weight.rs`）。尺度の補正が要る手法
//! （固定効果の吸収）は`s_scale`で渡す。推定量を通すテストは`iv/two_sls/overid.rs`と
//! `panel/fe_iv/two_sls/overid.rs`にある。

use std::borrow::Borrow;

use faer::Mat;

use crate::shared::covariance::ResolvedHac;
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::gmm::{HansenJ, gmm_solve};
use crate::shared::gmm_iteration::gmm_whiten_for_weight;
use crate::shared::gmm_weight::WeightType;
use crate::shared::group_codes::GroupCodes;

/// [`reweighted_hansen_j`]の入力のうち、`Z`・`X`以外。
pub(crate) struct ReweightedHansenJ<'a> {
    /// 重みの種類（`Robust`・`Cluster`・`Hac`）。どの種類かだけを見る（`Cluster`のグループは`cluster`、
    /// `Hac`のカーネル・バンド幅・時系列順は`hac`から取る）。`Classical`は呼び出し側がSarganにする。
    pub(crate) weight_type: &'a WeightType,
    pub(crate) cluster: Option<&'a GroupCodes>,
    pub(crate) hac: Option<&'a ResolvedHac>,
    /// 被説明変数（n×1）。2SLSの構造残差を渡してもよい（再推定の係数が2SLSの係数との差になるだけで、
    /// 再推定の残差と`J`は同じ）。
    pub(crate) y: &'a Mat<f64>,
    /// 2SLSの構造残差（n×1）。重みの`S`をここから作る。
    pub(crate) residuals: &'a Mat<f64>,
    /// `J`の`S`に掛ける倍率（`J`は`1/s_scale`倍になる）。補正が無ければ1。
    pub(crate) s_scale: f64,
    /// χ²分布の自由度`len(instruments) − len(x_endog)`（1以上）。
    pub(crate) df: usize,
}

/// 全操作変数`z`（n×l）と、実際の内生変数を含む設計行列`x`（n×k）から、再推定した解のHansen Jを返す。
/// `z`は白色化で使い終わったら手放し（所有する行列を渡した場合。呼び出し側が後も使う行列は参照で渡す）、
/// `x`はその後に組み立てる（ピークのヒープを`Z`・`Z̃`・`X`の3つにしない）。
///
/// 次の場合は`None`（検定が定義できないだけで、2SLSの係数・標準誤差には関係しないので、`fit()`は
/// 失敗させない）:
/// - `Cluster`でクラスター数`G`が全操作変数の数`l`より少ない。クラスターの`S`は`rank(S) ≤ G`なので
///   `G < l`で必ず特異になる。
/// - HACのQSのバンド幅が大きく、`S`の実効的なランクが`l`以下
///   （`HacKernel::rank_deficient_bandwidth_limit`）。
/// - 重み`S`の白色化、または再推定の`Ĝ = Z̃'X`の分解が数値的にほぼ特異で失敗する
///   （`NearSingularMatrix`の`GmmWeight`・`GmmBread`）。近共線な外生変数とクラスターの重みなどで、
///   `gmm_weight_type`が同じGMMも同じ入力で失敗する。2SLSの推定は直交座標で近共線の設計行列まで
///   扱えるが、`S`の階数と条件数はクラスターのスコアの数で決まる。
///
/// # Errors
/// 上の`None`にする条件以外の失敗は伝播する（数値上の問題を`None`で隠しすぎないため）。
pub(crate) fn reweighted_hansen_j(
    z: impl Borrow<Mat<f64>>,
    x: impl FnOnce() -> Mat<f64>,
    args: &ReweightedHansenJ<'_>,
) -> Result<Option<HansenJ>, CommonError> {
    let ReweightedHansenJ {
        weight_type,
        cluster,
        hac,
        y,
        residuals,
        s_scale,
        df,
    } = *args;
    debug_assert!(!matches!(weight_type, WeightType::Classical));
    if cluster.is_some_and(|groups| groups.n_groups() < z.borrow().ncols()) {
        return Ok(None);
    }
    if hac.is_some_and(|hac| {
        let (n, l) = (z.borrow().nrows(), z.borrow().ncols());
        hac.kernel
            .rank_deficient_bandwidth_limit(hac.bandwidth, n, l)
            .is_some()
    }) {
        return Ok(None);
    }

    let near_singular = |err: CommonError| match err {
        CommonError::NearSingularMatrix {
            matrix: MatrixKind::GmmWeight | MatrixKind::GmmBread,
        } => Ok(None),
        other => Err(other),
    };
    // 古典的な重みではないので`Z'Z`は使わない。
    let ztz = Mat::<f64>::zeros(0, 0);
    let (whitening, _s) =
        match gmm_whiten_for_weight(weight_type, cluster, hac, z.borrow(), &ztz, residuals) {
            Ok(whitened) => whitened,
            Err(err) => return near_singular(err),
        };
    drop(z);
    let x = x();
    let solution = match gmm_solve(&x, y, whitening) {
        Ok(solution) => solution,
        Err(err) => return near_singular(err),
    };
    let gmm_residuals = y - &x * solution.beta();
    solution
        .hansen_j_test(&gmm_residuals, s_scale, df)
        .map(Some)
}
