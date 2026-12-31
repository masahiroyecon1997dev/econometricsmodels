//! GMMの推定方式（`GmmType`）と、点推定・反復（`gmm_iterate`）・収束判定。
//!
//! 定義は`iv/gmm.rs`のモジュールdoc「`GmmType`と点推定への影響」「収束条件」参照。IVのGMMと固定効果つきの
//! GMM（within変換後の行列を渡す）が共有する。行列だけを受け取り、`IvInput`・系統のエラー型には依存しない。
//!
//! 推定量を通すテストは`iv/gmm/fit/tests/`にある（`IvInput`・`GmmEstimator`が要るため）。

use faer::Mat;

use super::gmm::{GmmSolution, WhitenedInstruments, gmm_solve};
use super::gmm_cue::{CueModel, gmm_cue_refine};
use super::gmm_weight::{WeightType, moment_covariance, moment_factor_rows};
use crate::shared::covariance::ResolvedHac;
use crate::shared::error::{CommonError, MatrixKind};
use crate::shared::group_codes::GroupCodes;
use crate::shared::kernel::HacKernel;
use crate::shared::validation::{GMM_MAX_ITER_MIN, MAX_ITER_LIMIT};

/// GMMの推定方式（`docs/spec/iv-spec.md`3.3節）。
///
/// 方式ごとに使う設定だけを持つenumにすることで、矛盾した組み合わせ（1段階GMMに反復設定、
/// 1段階GMMに`weight_type`等）を型で表現できないようにする。1段階GMMの点推定・Hansen Jは
/// 初期の重み`(Z'Z)⁻¹`だけで計算するため`WeightType`を持たない。
#[derive(Debug, Clone, PartialEq)]
pub enum GmmType {
    /// 1段階GMM。`W₀ = (Z'Z)⁻¹`のみで打ち切る（`weight_type`によらず2SLSと同じ点推定）。
    OneStep,
    /// 2段階の効率的GMM。1段階目の残差から`weight`に応じた重み行列を構築して再推定する。
    TwoStep { weight: WeightType },
    /// 反復GMM。`weight`に応じた重み行列の再構築を、係数が`tol`で収束するか、初回推定を
    /// 含めて`max_iter`回に達するまで繰り返す（`max_iter`は3以上）。
    Iterated {
        weight: WeightType,
        max_iter: i64,
        tol: f64,
    },
    /// 連続更新GMM（CUE）。2段階GMMの解を開始点に、`J(β) = m(β)'S(β)⁻¹m(β)`を`β`について最小化する
    /// （`shared/gmm_cue.rs`）。`max_iter`はオプティマイザの反復の上限（`Iterated`と同じ範囲）、`tol`は
    /// 収束判定の閾値。
    Cue {
        weight: WeightType,
        max_iter: i64,
        tol: f64,
    },
}

impl GmmType {
    /// `Iterated`・`Cue`の`max_iter`・`tol`が範囲内かを検証する（他の方式は検証するものが無い）。
    ///
    /// # Errors
    /// [`validate_gmm_iteration_settings`]と同じ。
    pub(crate) fn validate(&self) -> Result<(), CommonError> {
        if let Self::Iterated { max_iter, tol, .. } | Self::Cue { max_iter, tol, .. } = self {
            validate_gmm_iteration_settings(*max_iter, *tol)?;
        }
        Ok(())
    }

    /// 点推定に使う重みの種類。`OneStep`は`W₀ = (Z'Z)⁻¹`のみで打ち切るので`None`。
    pub(crate) fn weight_type(&self) -> Option<&WeightType> {
        match self {
            Self::OneStep => None,
            Self::TwoStep { weight } | Self::Iterated { weight, .. } | Self::Cue { weight, .. } => {
                Some(weight)
            }
        }
    }
}

/// 反復の上限`max_iter`と収束判定の閾値`tol`が範囲内かを検証する。[`GmmType::validate`]と
/// `CueSettings::validate`が共有する。
///
/// # Errors
/// - `max_iter`が`GMM_MAX_ITER_MIN`未満または`MAX_ITER_LIMIT`超: `CommonError::InvalidGmmMaxIter`
/// - `tol`が正の有限値でない: `CommonError::InvalidGmmTol`
pub(crate) fn validate_gmm_iteration_settings(max_iter: i64, tol: f64) -> Result<(), CommonError> {
    if !(GMM_MAX_ITER_MIN..=MAX_ITER_LIMIT).contains(&max_iter) {
        return Err(CommonError::InvalidGmmMaxIter { max_iter });
    }
    if !(tol.is_finite() && tol > 0.0) {
        return Err(CommonError::InvalidGmmTol { gmm_tol: tol });
    }
    Ok(())
}

/// GMMの収束判定に使う絶対誤差の床の上限。実際の床は`min(tol, この値)`で、`gmm_tol`を`1e-8`より
/// 小さくしたときは床もそれに合わせて小さくなる（係数がゼロ付近でも`gmm_tol`が効く）。既定の
/// `gmm_tol = 1e-6`では`1e-8`のままで、判定は変わらない。`tests/`の数値クロスチェックが使う
/// `ATOL`の既定値と同じ`1e-8`を踏襲する（`.claude/rules/testing-policy.md`「許容誤差は相対誤差1e-8を基本」）。
const GMM_CONVERGENCE_ATOL: f64 = 1e-8;

/// 重み`S`（対角を1に揃えた`D S D`）の条件数がこれ以下なら、`S`のCholesky分解で白色化する。
/// 丸め誤差は条件数に比例して広がり、`1e6`で約`1e-10`（倍精度）と、係数・共分散・Wald統計量の
/// 目標精度（相対`1e-8`）に十分収まる。これを超えると、`S`を作らず`A`のQR分解から白色化する。
const WEIGHT_CHOLESKY_MAX_CONDITION: f64 = 1.0e6;

/// [`gmm_iterate`]の戻り値。
pub(crate) struct GmmIteration {
    pub(crate) beta: Mat<f64>,
    /// 最終推定の直交座標つきの解（共分散・全体Wald検定が使う）。
    pub(crate) solution: GmmSolution,
    /// 最終推定の残差 `ê = y - Xβ̂`。
    pub(crate) residuals: Mat<f64>,
    /// 最終推定`beta`に実際に使った重み行列`S`（l×l）。ループが1度も回らない場合は
    /// `classical_s`（σ̂²₀・Z'Z）。
    pub(crate) s_used: Mat<f64>,
    pub(crate) n_iter: i64,
    pub(crate) converged: bool,
    /// `weight_type=Hac`のとき実際に使われたカーネルとバンド幅。それ以外では`None`。
    pub(crate) hac_used: Option<(HacKernel, f64)>,
}

/// [`gmm_initial_step`]の戻り値。
pub(crate) struct GmmInitialStep {
    /// `Z'Z`（l×l）。
    pub(crate) ztz: Mat<f64>,
    /// 初期推定の直交座標つきの解（`Z = Q_ZR_Z`で白色化した`Ĝ = Q_Z'X`のQR）。
    pub(crate) solution: GmmSolution,
    /// 初期推定 `β̂₀ = β̂(W₀)`（`W₀ = (Z'Z)⁻¹`。2SLSと同じ点推定）。
    pub(crate) beta: Mat<f64>,
    /// 初期推定の残差 `ê₀ = y - Xβ̂₀`。
    pub(crate) residuals: Mat<f64>,
    /// 等分散の重み行列 `σ̂²₀・Z'Z`（`σ̂²₀ = ê₀'ê₀/n`、中心化しない）。点推定には不要だが、
    /// 反復が回らない場合のHansen Jの`S`に必要（`docs/spec/iv-spec.md`3.5節参照）。
    pub(crate) classical_s: Mat<f64>,
}

/// 初期推定（`W₀ = (Z'Z)⁻¹`、`weight_type`によらず共通）と、その残差・`Z'Z`・等分散の`S`を求める。
///
/// # Errors
/// `Z`の列のランク落ち・悪条件のとき`NearSingularMatrix`（`GMM_WEIGHT`）、`Ĝ = Q_Z'X`のランク落ち・
/// 条件数超過のとき`NearSingularMatrix`（`GMM_BREAD`）。
pub(crate) fn gmm_initial_step(
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
) -> Result<GmmInitialStep, CommonError> {
    let (n, l) = (z.nrows(), z.ncols());
    let ztz = z.transpose() * z;
    let solution = gmm_solve(x, y, WhitenedInstruments::from_instruments(z)?)?;
    let beta = solution.beta().clone();
    let residuals = y - x * &beta;
    let sigma2_0: f64 = (0..n).map(|i| (*residuals.get(i, 0)).powi(2)).sum::<f64>() / (n as f64);
    // 初期推定は`Z'Z`のQR分解で白色化した（重みは`Z'Z`）。Hansen Jの`S`は`σ̂²₀Z'Z`。
    let solution = solution.with_weight_scale(sigma2_0);
    let classical_s = Mat::from_fn(l, l, |i, j| sigma2_0 * (*ztz.get(i, j)));
    Ok(GmmInitialStep {
        ztz,
        solution,
        beta,
        residuals,
        classical_s,
    })
}

/// 初期推定（`W₀ = (Z'Z)⁻¹`）から、方式（`gmm_type`）に応じた回数だけ「直前の残差から`S`を
/// 再構築→再推定」を繰り返す。1段階は1度も回らず打ち切り（`weight_type`を持たない）、2段階は
/// 2回目の推定まで、反復は収束するか`max_iter`回に達するまで回す（`gmm.rs`のモジュールdoc
/// 「`GmmType`と点推定への影響」「収束条件」参照）。`s_used`はHansen J検定に使う重み行列で、
/// ループが1度も回らない場合は常に`classical_s`（σ̂²₀・Z'Z）を使う。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gmm_iterate(
    gmm_type: &GmmType,
    weight_type: Option<&WeightType>,
    weight_cluster_codes: Option<&GroupCodes>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    ztz: &Mat<f64>,
    solution0: GmmSolution,
    beta0: Mat<f64>,
    residuals0: Mat<f64>,
    classical_s: Mat<f64>,
) -> Result<GmmIteration, CommonError> {
    let n = z.nrows();
    let mut solution = solution0;
    let mut beta = beta0;
    let mut residuals = residuals0;
    let mut s_used = classical_s;
    let mut n_iter: i64 = 1;
    // `Iterated`以外は収束判定自体を行わないため常にtrue。`Iterated`は
    // ループ内で実際に収束条件を満たした場合のみtrueに更新する（`max_iter>=3`のため
    // 比較対象となる前回推定値は必ず存在する）。
    let mut converged = !matches!(gmm_type, GmmType::Iterated { .. } | GmmType::Cue { .. });
    let mut hac_used: Option<(HacKernel, f64)> = None;
    let (max_steps, tol): (i64, Option<f64>) = match gmm_type {
        GmmType::OneStep => (1, None),
        // `Cue`は2段階GMMの解を開始点にする（最適化は下で行う）。
        GmmType::TwoStep { .. } | GmmType::Cue { .. } => (2, None),
        GmmType::Iterated { max_iter, tol, .. } => (*max_iter, Some(*tol)),
    };

    if let Some(weight_type) = weight_type {
        // Hacのバンド幅の解決・時系列順序（`O(n log n)`のソートを含む）はweight_typeに対して
        // 不変な前処理のため、ループの外で一度だけ計算し使い回す（ループ内で反復のたびに
        // 再計算すると、max_iterが大きいiterated GMMで無駄なコストが反復回数倍に
        // 膨らむ）。Clusterのgroups検証は`validate_weight_type`（`fit()`冒頭）で既に
        // 1回行っているため、ループ内では再検証しない。
        let hac_precomputed = match weight_type {
            WeightType::Hac {
                kernel,
                bandwidth,
                time_order,
            } => {
                let hac = ResolvedHac::new(*kernel, *bandwidth, time_order, n)?;
                hac_used = Some((hac.kernel, hac.bandwidth));
                Some(hac)
            }
            _ => None,
        };

        while n_iter < max_steps {
            let (solution_next, s_next) = gmm_reweighted_step(
                weight_type,
                weight_cluster_codes,
                hac_precomputed.as_ref(),
                z,
                x,
                y,
                ztz,
                &residuals,
            )?;
            let beta_next = solution_next.beta().clone();
            n_iter += 1;

            let just_converged = match tol {
                Some(tol) => gmm_coefficients_converged(&beta, &beta_next, tol),
                None => false,
            };

            beta = beta_next;
            solution = solution_next;
            residuals = y - x * &beta;
            s_used = s_next;

            if just_converged {
                converged = true;
                break;
            }
        }

        if let GmmType::Cue { max_iter, tol, .. } = gmm_type {
            let model = CueModel {
                classical_z_tilde: std::cell::OnceCell::new(),
                weight_type,
                cluster: weight_cluster_codes,
                hac: hac_precomputed.as_ref(),
                z,
                x,
                y,
                ztz,
            };
            let two_step = GmmIteration {
                beta,
                solution,
                residuals,
                s_used,
                n_iter,
                converged,
                hac_used,
            };
            return gmm_cue_refine(&model, two_step, *max_iter, *tol);
        }
    }

    Ok(GmmIteration {
        beta,
        solution,
        residuals,
        s_used,
        n_iter,
        converged,
        hac_used,
    })
}

/// 直前の残差`residuals`から重み行列`S`を作り、`Z`を白色化する（`gmm_reweighted_step`の前半）。
/// 白色化した操作変数と、使った`S`を返す。2SLSの過剰識別検定（`shared/gmm_overid.rs`）は
/// `gmm_reweighted_step`ではなくこの関数と`gmm_solve`を直接呼ぶ。
///
/// 白色化は、古典的な重み`σ̂²Z'Z`は`Z`のQR分解、ロバスト・クラスター・HACは`S`（対角を揃えた
/// `D S D`）の条件数が小さければ`S`のCholesky分解、大きければ`S = A'A`の`A`のQR分解（`S`を作らない。
/// `A`の条件数の2乗で精度を失わない。BartlettのHACは窓のスコア和の行）。`A`の形に書けないParzen・QSの
/// HACは[`whiten_through_orthonormal_basis`]。再推定の前に`Z`を手放したい呼び出し側
/// （`X`を組み立てる前に`Z`を捨ててピークのヒープを減らす2SLSの過剰識別検定）が、`gmm_solve`と分けて呼ぶ。
///
/// `weight_type`はどの種類かだけを見る（`Cluster`のグループは`cluster`、`Hac`のカーネル・バンド幅・
/// 時系列順は`hac`から取る）。`Classical`のときだけ`ztz`（`Z'Z`）を使う。
///
/// # Errors
/// `S`の白色化の失敗は`NearSingularMatrix`（`GMM_WEIGHT`）。`Cluster`で`cluster`が`None`のとき
/// `MissingClusterColumn`、`Hac`で`hac`が`None`のとき`Internal`。
pub(crate) fn gmm_whiten_for_weight(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    ztz: &Mat<f64>,
    residuals: &Mat<f64>,
) -> Result<(WhitenedInstruments, Mat<f64>), CommonError> {
    let s_next = moment_covariance(weight_type, cluster, hac, z, residuals, ztz)?;
    let whitening = match weight_type {
        WeightType::Classical => WhitenedInstruments::from_instruments(z)?,
        WeightType::Robust | WeightType::Cluster { .. } | WeightType::Hac { .. } => {
            match WhitenedInstruments::from_weight_if_well_conditioned(
                z,
                &s_next,
                WEIGHT_CHOLESKY_MAX_CONDITION,
            )? {
                Some(whitening) => whitening,
                None => {
                    if hac.is_some_and(|hac| hac.kernel != HacKernel::Bartlett) {
                        whiten_through_orthonormal_basis(
                            weight_type,
                            cluster,
                            hac,
                            z,
                            ztz,
                            residuals,
                        )?
                    } else {
                        let rows = moment_factor_rows(weight_type, cluster, hac, z, residuals)
                            .ok_or_else(|| {
                                CommonError::internal("the moment rows of the weight are missing")
                            })?;
                        WhitenedInstruments::from_factor_rows(z, &rows)?
                    }
                }
            }
        }
    };
    Ok((whitening, s_next))
}

/// `S = A'A`の形の`A`を持たない重み（Parzen・QSのHAC）を、条件の悪い`Z`でも精度を落とさずに白色化する。
///
/// `Z = QR`の直交基底`Q`のスコアから`S_q = R⁻ᵀ S R⁻¹`を作り、`Z̃ = Q L_q⁻ᵀ`（`S_q = L_q L_q'`）にする。
/// `Z L⁻ᵀ`（`S = L L'`）とは直交回転の差なので推定値は同じで、`S_q`の条件数は`Z`の条件数を含まない。
///
/// # Errors
/// `Z`か`S_q`が数値的に特異のとき`NearSingularMatrix`（`GMM_WEIGHT`）。`S_q`の上限は
/// `ensure_well_conditioned_symmetric_matrix`と同じ相対閾値（`l · ε`）の逆数。
fn whiten_through_orthonormal_basis(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    ztz: &Mat<f64>,
    residuals: &Mat<f64>,
) -> Result<WhitenedInstruments, CommonError> {
    let basis = WhitenedInstruments::from_instruments(z)?;
    let q = basis.z_tilde();
    let s_q = moment_covariance(weight_type, cluster, hac, q, residuals, ztz)?;
    let max_condition = 1.0 / (z.ncols() as f64 * f64::EPSILON);
    WhitenedInstruments::from_weight_if_well_conditioned(q, &s_q, max_condition)?.ok_or(
        CommonError::NearSingularMatrix {
            matrix: MatrixKind::GmmWeight,
        },
    )
}

/// 直前の残差`residuals`から重み行列`S`を作り、白色化して再推定する1ステップ
/// （`gmm_iterate`のループ本体。呼び出し元はそれだけ）。再推定の解と、使った`S`を返す。
///
/// 点推定は正のスカラー倍不変のため`classical_s`相当（`σ̂²・Z'Z`）を使っても`Z'Z`単体を使った場合と
/// `β̂`は変わらない。Hansen Jにそのまま使い回せるよう、あらかじめ正しくスケーリングされた`S`を使う
/// （`docs/spec/iv-spec.md`3.5節参照）。白色化は[`gmm_whiten_for_weight`]。
///
/// # Errors
/// [`gmm_whiten_for_weight`]のエラーと、`Ĝ = Z̃'X`のランク落ち・条件数超過の`NearSingularMatrix`
/// （`GMM_BREAD`）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn gmm_reweighted_step(
    weight_type: &WeightType,
    cluster: Option<&GroupCodes>,
    hac: Option<&ResolvedHac>,
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    ztz: &Mat<f64>,
    residuals: &Mat<f64>,
) -> Result<(GmmSolution, Mat<f64>), CommonError> {
    let n = z.nrows();
    let (whitening, s_next) = gmm_whiten_for_weight(weight_type, cluster, hac, z, ztz, residuals)?;
    let mut solution_next = gmm_solve(x, y, whitening)?;
    if matches!(weight_type, WeightType::Classical) {
        // 古典的な重み`σ̂²Z'Z`（`σ̂²`は直前の残差）。白色化は`Z'Z`のQR分解。
        let sigma2: f64 = (0..n).map(|i| residuals.get(i, 0).powi(2)).sum::<f64>() / (n as f64);
        solution_next = solution_next.with_weight_scale(sigma2);
    }
    Ok((solution_next, s_next))
}

/// 係数ベクトルが収束したかをelementwiseで判定する: 各係数`i`について
/// `|next_i - prev_i| <= max(rtol * |prev_i|, min(rtol, GMM_CONVERGENCE_ATOL))`を満たせば収束
/// （`tests/`の数値クロスチェックと同じ`tol = max(rtol * |ref|, atol)`の考え方、
/// `gmm.rs`のモジュールdoc「収束条件」参照）。絶対誤差の床を`rtol`にも縛るのは、`rtol`を
/// 小さくしても係数がゼロ付近だと床だけで収束と判定されるのを防ぐため。全係数がこの条件を満たして初めて
/// 収束とする（ベクトルノルムの比ではなくelementwise maxを取る設計、いずれか1つの係数が
/// 収束していない状態を見逃さないため）。
pub(crate) fn gmm_coefficients_converged(prev: &Mat<f64>, next: &Mat<f64>, rtol: f64) -> bool {
    let k = prev.nrows();
    let atol = rtol.min(GMM_CONVERGENCE_ATOL);
    (0..k).all(|i| {
        let diff = (*next.get(i, 0) - *prev.get(i, 0)).abs();
        let tol = (rtol * prev.get(i, 0).abs()).max(atol);
        diff <= tol
    })
}

/// 重み行列`W=S⁻¹`によるGMMの点推定 `β̂(W) = (X'ZWZ'X)⁻¹X'ZWZ'y` を求める。
///
/// `S = L L'`で白色化した操作変数の最小二乗として解く（[`gmm_solve`]。`X'ZWZ'X`は作らない）。
/// 係数だけが要る呼び出し側（C統計量）の入口で、共分散・Wald検定の直交座標は返さない。
pub(crate) fn gmm_point_estimate(
    z: &Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    s: &Mat<f64>,
) -> Result<Mat<f64>, CommonError> {
    let solution = gmm_solve(x, y, WhitenedInstruments::from_weight(z, s)?)?;
    Ok(solution.beta().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

    fn column(values: &[f64]) -> Mat<f64> {
        Mat::from_fn(values.len(), 1, |i, _| values[i])
    }

    /// 既定の`tol = 1e-6`では絶対誤差の床は`1e-8`のまま: ゼロ付近の係数の差が`1e-8`以下なら収束、
    /// それを超えれば未収束（床を`tol`に連動させる前と同じ判定）。
    #[test]
    fn convergence_floor_stays_1e_minus_8_at_the_default_tolerance() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "convergence_floor_stays_1e_minus_8_at_the_default_tolerance",
            || {
                let prev = column(&[0.0, 5.0]);
                assert!(gmm_coefficients_converged(
                    &prev,
                    &column(&[5e-9, 5.0]),
                    1e-6
                ));
                assert!(!gmm_coefficients_converged(
                    &prev,
                    &column(&[5e-8, 5.0]),
                    1e-6
                ));
            },
        );
    }

    /// `tol`を`1e-8`より小さくすると床も`tol`まで下がり、ゼロ付近の係数でも`tol`が効く
    /// （固定の`1e-8`のままなら、`5e-9`の差は収束と判定されていた）。
    #[test]
    fn convergence_floor_follows_a_tolerance_below_1e_minus_8() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "convergence_floor_follows_a_tolerance_below_1e_minus_8",
            || {
                let prev = column(&[0.0, 5.0]);
                assert!(!gmm_coefficients_converged(
                    &prev,
                    &column(&[5e-9, 5.0]),
                    1e-12
                ));
                assert!(gmm_coefficients_converged(
                    &prev,
                    &column(&[5e-13, 5.0]),
                    1e-12
                ));
                // 相対誤差の側は`tol`のまま: `5.0`の係数は`5e-12`の差まで許す。
                assert!(gmm_coefficients_converged(
                    &prev,
                    &column(&[0.0, 5.0 + 4e-12]),
                    1e-12
                ));
                assert!(!gmm_coefficients_converged(
                    &prev,
                    &column(&[0.0, 5.0 + 6e-12]),
                    1e-12
                ));
            },
        );
    }

    fn iterated(max_iter: i64, tol: f64) -> GmmType {
        GmmType::Iterated {
            weight: WeightType::Robust,
            max_iter,
            tol,
        }
    }

    /// `max_iter`は3以上`MAX_ITER_LIMIT`以下、`tol`は正の有限値。境界の内側は受理する。
    #[test]
    fn validate_accepts_the_boundaries_and_rejects_outside() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "validate_accepts_the_boundaries_and_rejects_outside",
            || {
                assert_eq!(GmmType::OneStep.validate(), Ok(()));
                assert_eq!(
                    GmmType::TwoStep {
                        weight: WeightType::Classical
                    }
                    .validate(),
                    Ok(())
                );
                assert_eq!(iterated(3, 1e-12).validate(), Ok(()));
                assert_eq!(
                    iterated(MAX_ITER_LIMIT, f64::MIN_POSITIVE).validate(),
                    Ok(())
                );
                for invalid in [0, 1, 2, MAX_ITER_LIMIT + 1, i64::MAX, -1, i64::MIN] {
                    assert_eq!(
                        iterated(invalid, 1e-6).validate(),
                        Err(CommonError::InvalidGmmMaxIter { max_iter: invalid })
                    );
                }
                for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let err = iterated(10, invalid).validate().unwrap_err();
                    assert!(
                        matches!(err, CommonError::InvalidGmmTol { .. }),
                        "tol={invalid}: {err:?}"
                    );
                }
            },
        );
    }

    /// `max_iter`が先に検証される（両方が不正なら`max_iter`のエラー）。
    #[test]
    fn validate_reports_max_iter_before_tol() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "validate_reports_max_iter_before_tol",
            || {
                assert!(matches!(
                    iterated(1, -1.0).validate(),
                    Err(CommonError::InvalidGmmMaxIter { max_iter: 1 })
                ));
            },
        );
    }

    #[test]
    fn weight_type_is_none_only_for_one_step() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "weight_type_is_none_only_for_one_step",
            || {
                assert_eq!(GmmType::OneStep.weight_type(), None);
                assert_eq!(
                    GmmType::TwoStep {
                        weight: WeightType::Robust
                    }
                    .weight_type(),
                    Some(&WeightType::Robust)
                );
                assert_eq!(iterated(5, 1e-6).weight_type(), Some(&WeightType::Robust));
            },
        );
    }

    /// 初期推定は`(X'Z(Z'Z)⁻¹Z'X)⁻¹X'Z(Z'Z)⁻¹Z'y`（2SLS）で、丁度識別では`Z'X`が正方なので`(Z'X)⁻¹Z'y`
    /// （IV推定）に一致する。`σ̂²₀・Z'Z`は残差の平方平均（中心化しない）を掛けたもの。
    #[test]
    fn initial_step_is_two_stage_least_squares_and_scales_ztz_by_the_residual_variance() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "initial_step_is_two_stage_least_squares_and_scales_ztz_by_the_residual_variance",
            || {
                // y = 2 + 3x + 疑似ノイズ。操作変数は切片と`z`（丁度識別）。
                let n = 8;
                let z_col = [0.5, -1.0, 2.0, 0.0, 1.5, -0.5, 1.0, -2.0];
                let x_col = [0.6, -0.8, 2.2, 0.1, 1.4, -0.4, 1.1, -1.7];
                let noise = [0.1, -0.2, 0.05, 0.15, -0.1, 0.2, -0.05, 0.0];
                let y = Mat::from_fn(n, 1, |i, _| 2.0 + 3.0 * x_col[i] + noise[i]);
                let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x_col[i] });
                let z = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z_col[i] });

                let step = gmm_initial_step(&z, &x, &y).unwrap();

                // 丁度識別のIV推定を手で解く: Z'X b = Z'y（2×2）。
                let zx = z.transpose() * &x;
                let zy = z.transpose() * &y;
                let det = zx.get(0, 0) * zx.get(1, 1) - zx.get(0, 1) * zx.get(1, 0);
                let b0 = (zy.get(0, 0) * zx.get(1, 1) - zx.get(0, 1) * zy.get(1, 0)) / det;
                let b1 = (zx.get(0, 0) * zy.get(1, 0) - zy.get(0, 0) * zx.get(1, 0)) / det;
                assert!((step.beta.get(0, 0) - b0).abs() < 1e-10);
                assert!((step.beta.get(1, 0) - b1).abs() < 1e-10);

                let sigma2: f64 = (0..n)
                    .map(|i| step.residuals.get(i, 0).powi(2))
                    .sum::<f64>()
                    / n as f64;
                for a in 0..2 {
                    for b in 0..2 {
                        let want = sigma2 * step.ztz.get(a, b);
                        assert!(
                            (step.classical_s.get(a, b) - want).abs() < 1e-12 * want.abs().max(1.0)
                        );
                    }
                }
            },
        );
    }

    /// 除外操作変数2個（定数列つき）の決定的な疑似データ。`delta`が小さいほど`z`の2列がほぼ共線で、
    /// 張る空間は`delta`によらない（`z₂' = z₁ + delta·z₂`）。
    fn iv_data(delta: f64) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let n = 80;
        let wave = |i: usize, p: usize| ((i * p % 97) as f64 - 48.0) / 29.0;
        let z = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => wave(i, 37),
            _ => wave(i, 37) + delta * wave(i, 53),
        });
        let x = Mat::from_fn(n, 2, |i, j| match j {
            0 => 1.0,
            _ => wave(i, 37) + 0.7 * wave(i, 53) + 0.3 * wave(i, 61),
        });
        let y = Mat::from_fn(n, 1, |i, _| {
            1.0 + 2.0 * x.get(i, 1) + (0.5 + wave(i, 37).abs()) * wave(i, 71)
        });
        (z, x, y)
    }

    fn hac_cases(n: usize) -> Vec<(WeightType, ResolvedHac)> {
        [
            (HacKernel::Bartlett, 3.0),
            (HacKernel::Parzen, 3.0),
            (HacKernel::QuadraticSpectral, 2.5),
        ]
        .into_iter()
        .map(|(kernel, bandwidth)| {
            let time_order: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let hac = ResolvedHac::new(kernel, Some(bandwidth), &time_order, n).unwrap();
            let weight = WeightType::Hac {
                kernel,
                bandwidth: Some(bandwidth),
                time_order,
            };
            (weight, hac)
        })
        .collect()
    }

    /// 操作変数がほぼ共線で`S`のCholesky分解に回せない場合も、推定値は条件の良い操作変数
    /// （同じ空間を張る）と一致する。Bartlettはスコア和の行のQR、Parzen・QSは`Z`の直交基底の経路。
    #[test]
    fn nearly_collinear_instruments_keep_the_hac_estimate() {
        let (z, x, y) = iv_data(1.0);
        let (z_near, _, _) = iv_data(1e-5);
        let n = z.nrows();
        for (weight, hac) in hac_cases(n) {
            let estimate = |z: &Mat<f64>| {
                let initial = gmm_initial_step(z, &x, &y).unwrap();
                let (solution, s) = gmm_reweighted_step(
                    &weight,
                    None,
                    Some(&hac),
                    z,
                    &x,
                    &y,
                    &initial.ztz,
                    &initial.residuals,
                )
                .unwrap();
                (solution.beta().clone(), s)
            };
            let (beta, s) = estimate(&z);
            let (beta_near, s_near) = estimate(&z_near);
            let cholesky = |z: &Mat<f64>, s: &Mat<f64>| {
                WhitenedInstruments::from_weight_if_well_conditioned(
                    z,
                    s,
                    WEIGHT_CHOLESKY_MAX_CONDITION,
                )
                .unwrap()
                .is_some()
            };
            // 前提: 条件の良い方はCholeskyの経路、ほぼ共線な方は別の経路を通る。
            assert!(cholesky(&z, &s), "{weight:?}");
            assert!(!cholesky(&z_near, &s_near), "{weight:?}");
            for j in 0..2 {
                let (got, want) = (*beta_near.get(j, 0), *beta.get(j, 0));
                assert!(
                    (got - want).abs() <= 1e-8 * want.abs(),
                    "{:?} {j}: {got} vs {want}",
                    hac.kernel
                );
            }
        }
    }
}
