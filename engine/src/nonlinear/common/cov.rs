//! `cov_type`別の共分散行列（観測情報行列・OPG・サンドイッチ・クラスターロバスト）。

use faer::prelude::Solve;
use faer::{Mat, Side};

use super::error::MleError;
use super::options::CovType;
use crate::shared::covariance::{cluster_correction, cluster_meat, sandwich};
use crate::shared::error::{ClusterSetting, CommonError, MatrixKind};
use crate::shared::group_codes::GroupCodes;
use crate::shared::linear_algebra::ensure_well_conditioned_symmetric_matrix;

// `cov_type`ごとの係数分散共分散行列の共通計算。モデル固有の尤度計算には依存せず、
// 収束点で評価した`H`（対数尤度のHessian、k×k）と`scores`（観測ごとのスコア行列、n×k、
// 各行が観測`i`のスコアベクトル`sᵢ`）だけを受け取る（`docs/spec/nonlinear-common.md`
// 3章参照）。
//
// `"classical"`は観測情報行列による計算のため、
// engine側では区別せず`observed_information_cov_params`ひとつに統一する
// （文字列パースの分岐はOLSの`"classical"`と同じくengine_pybind側の責務）。

/// 観測ごとのスコアの供給元（`n×k`の行列を丸ごと持たず、行ブロックごとに作れる）。
///
/// OPG・サンドイッチ・クラスターのmeatは、スコアを行の順に1回走査して足し込めば求まる。モデル側が
/// このトレイトで行ブロックを作れば、`n×k`のスコア行列を同時に持たずに済み、ピークRSSが`k`列分下がる。
/// 行列で持つ呼び出し（順序モデル・テスト）は`Mat<f64>`が実装しており、従来と同じ演算（行列積）になる。
pub trait ScoreRows {
    /// 観測数`n`。
    fn nrows(&self) -> usize;
    /// スコアの列数（パラメータ数）。
    fn ncols(&self) -> usize;
    /// 行`start..start + out.nrows()`のスコアを`out`（行数×`ncols()`）に書く。
    fn fill_rows(&self, start: usize, out: &mut Mat<f64>);
    /// スコアが`n×k`の行列として既にあるときはその参照（あれば、行列積で直接足し込む）。
    fn as_matrix(&self) -> Option<&Mat<f64>> {
        None
    }
}

impl ScoreRows for Mat<f64> {
    fn nrows(&self) -> usize {
        Mat::nrows(self)
    }

    fn ncols(&self) -> usize {
        Mat::ncols(self)
    }

    fn fill_rows(&self, start: usize, out: &mut Mat<f64>) {
        for r in 0..out.nrows() {
            for a in 0..out.ncols() {
                *out.get_mut(r, a) = *self.get(start + r, a);
            }
        }
    }

    fn as_matrix(&self) -> Option<&Mat<f64>> {
        Some(self)
    }
}

/// [`ScoreRows::fill_rows`]で作る行ブロックの要素数（約1MB。L2キャッシュに収まる大きさ）。
const SCORE_BLOCK_ELEMENTS: usize = 1 << 17;

/// 列数`k`のスコアの行ブロックの行数。小さすぎると行ブロックごとの行列積の固定費が目立ち、大きすぎると
/// 作業領域が`n×k`に近づく。
fn score_block_rows(k: usize) -> usize {
    (SCORE_BLOCK_ELEMENTS / k.max(1)).clamp(1024, 65536)
}

/// `Σᵢ sᵢsᵢ' = S'S`（k×k）。行列で持つなら行列積、そうでなければ行ブロックごとの`S_b'S_b`の和
/// （和の順序が変わるので、行列積と丸め誤差の範囲で一致する）。
fn score_gram(scores: &dyn ScoreRows) -> Mat<f64> {
    if let Some(matrix) = scores.as_matrix() {
        return matrix.transpose() * matrix;
    }
    let (n, k) = (scores.nrows(), scores.ncols());
    let mut gram = Mat::<f64>::zeros(k, k);
    let block_rows = score_block_rows(k);
    let mut block = Mat::<f64>::zeros(block_rows.min(n), k);
    let mut start = 0;
    while start < n {
        let rows = block_rows.min(n - start);
        if block.nrows() != rows {
            block = Mat::<f64>::zeros(rows, k);
        }
        scores.fill_rows(start, &mut block);
        let part = block.transpose() * &block;
        for a in 0..k {
            for b in 0..k {
                *gram.get_mut(a, b) += *part.get(a, b);
            }
        }
        start += rows;
    }
    gram
}

/// `-H`（Hessianの符号反転）のコレスキー分解による逆行列。
///
/// 真のMLE最大点では`-H`が正定値になるはず、という前提でコレスキー分解を使う
/// （OLSの`xtx_inverse`と同じ発想）。分解に失敗した場合は`MleError::SingularHessian`を返す。
/// この失敗は理論上到達不能な防御的分岐ではなく、悪条件な収束点（ほぼ特異なHessian等）
/// で実際に起こりうる（`MleError::SingularHessian`のdocコメント参照）。
///
/// 数学的に`-H⁻¹ = (-H)⁻¹`が成り立つため、観測情報行列によるΣ（`= -H⁻¹`）はこの関数の
/// 戻り値そのもの。さらに`H⁻¹ Ψ H⁻¹ = (-H)⁻¹ Ψ (-H)⁻¹`（符号が2回打ち消しあう）ため、
/// サンドイッチ型・クラスターロバストの計算でも同じ戻り値をそのまま両側から掛ければよく、
/// 追加の符号反転は不要（`sandwich_cov_params`・`cluster_cov_params`参照）。
///
/// **Cholesky分解の前に固有値ベースの悪条件検出を行う**（`crate::shared::linear_algebra::
/// ensure_well_conditioned_symmetric_matrix`、OLSの`wald_f_test`と共有する
/// ユーティリティ）。非ピボットCholesky（`Llt`）のL因子対角成分は、構造的な
/// 特異性（完全な多重共線性等）を確実には検出できない（OLSで実測確認済み）。
/// Newton法は`newton_step`内の別の検出経路（ピボット付きQR）が
/// 最適化中に必ず通るためこの問題が表面化しなかったが、BFGS/L-BFGSは
/// `newton_step`を経由しないため、収束後のこの関数が唯一の検出経路になる
/// （発覚済み: `SolverType::Bfgs`で完全な多重共線性のあるデータセットを
/// 最適化すると、修正前はエラーにならず桁違いに巨大な値を返していた）。
fn neg_hessian_inverse(hessian: &Mat<f64>, k: usize) -> Result<Mat<f64>, MleError> {
    let neg_h = Mat::from_fn(k, k, |i, j| -(*hessian.get(i, j)));
    // `MatrixKind::Hessian`は`map_err`で`MleError::SingularHessian`に潰すため、
    // 返る`CommonError`自体は使われない（このバリアントも`MATRIX_NEAR_SINGULAR`の`HESSIAN`を返す）。
    ensure_well_conditioned_symmetric_matrix(&neg_h, k, MatrixKind::Hessian)
        .map_err(|_| MleError::SingularHessian)?;
    let llt = neg_h
        .llt(Side::Lower)
        .map_err(|_| MleError::SingularHessian)?;
    Ok(llt.solve(Mat::<f64>::identity(k, k)))
}

/// 観測情報行列による係数分散共分散行列（`cov_type="classical"`、既定）:
/// `Σ = -H⁻¹`。
pub fn observed_information_cov_params(hessian: &Mat<f64>, k: usize) -> Result<Mat<f64>, MleError> {
    neg_hessian_inverse(hessian, k)
}

/// 観測ごとのスコア行列からOPG（outer product of gradients）行列
/// `Ψ = Σᵢ sᵢsᵢ' = scores' * scores`を計算する。OPG（BHHH）SE自体にも、
/// サンドイッチ型SE（hc0/hc1）にも使う共通の中間値。
fn opg_matrix(scores: &dyn ScoreRows) -> Mat<f64> {
    score_gram(scores)
}

/// OPG（BHHH）による係数分散共分散行列（`cov_type="opg"`）: `Σ = (Σᵢ sᵢsᵢ')⁻¹`。
///
/// `Ψ = Σᵢ sᵢsᵢ'`は外積の和のため半正定値であり、コレスキー分解で逆行列を求める
/// （`neg_hessian_inverse`と同じ理由でコレスキーを使うが、対象行列がHessianではなく
/// スコアの外積和のため、特異時のエラーは`MleError::SingularOpgMatrix`で区別する）。
/// `neg_hessian_inverse`と同じ理由で、Cholesky分解の前に`ensure_well_conditioned_
/// symmetric_matrix`による固有値ベースの悪条件検出を行う。
pub fn opg_cov_params(scores: &dyn ScoreRows, k: usize) -> Result<Mat<f64>, MleError> {
    let psi = opg_matrix(scores);
    ensure_well_conditioned_symmetric_matrix(&psi, k, MatrixKind::Opg)
        .map_err(|_| MleError::SingularOpgMatrix)?;
    let llt = psi
        .llt(Side::Lower)
        .map_err(|_| MleError::SingularOpgMatrix)?;
    Ok(llt.solve(Mat::<f64>::identity(k, k)))
}

/// `sandwich_cov_params`の内部でのみ使う、サンドイッチ型SEの種類。`opg_matrix`はOPGの
/// バリアントも含むより広い概念であるため、この列挙はHC0/HC1限定であることを型で明確にする
/// （OLSの`HcVariant`と同じ考え方）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandwichVariant {
    /// misspecification-robust（quasi-MLEサンドイッチ）: `Σ = H⁻¹ΨH⁻¹`
    Hc0,
    /// `hc0`のΣに小標本補正`n/(n-k)`を乗じる
    Hc1,
}

/// サンドイッチ型（misspecification-robust）による係数分散共分散行列
/// （`cov_type="hc0"`/`"hc1"`）: `Σ = H⁻¹ (Σᵢ sᵢsᵢ') H⁻¹`（`hc1`は`n/(n-k)`を追加で乗じる）。
pub fn sandwich_cov_params(
    hessian: &Mat<f64>,
    scores: &dyn ScoreRows,
    n: usize,
    k: usize,
    variant: SandwichVariant,
) -> Result<Mat<f64>, MleError> {
    let neg_h_inv = neg_hessian_inverse(hessian, k)?;
    let psi = opg_matrix(scores);
    let sandwich = &neg_h_inv * &psi * &neg_h_inv;
    Ok(match variant {
        SandwichVariant::Hc0 => sandwich,
        SandwichVariant::Hc1 => {
            let correction = (n as f64) / ((n - k) as f64);
            Mat::from_fn(k, k, |i, j| correction * (*sandwich.get(i, j)))
        }
    })
}

/// クラスターロバストな係数分散共分散行列（`cov_type="cluster"`）:
/// `Σ = correction * H⁻¹ (Σ_g S_gS_g') H⁻¹`、`S_g = Σ_{i∈g} sᵢ`、
/// `correction = G/(G-1) * (n-1)/(n-k)`（OLSと同じ小標本補正、常に適用する。無効化
/// オプションはない）。
///
/// `groups`が2種類以上の値を持つこと（クラスター数`G>=2`）の検証（`CommonError::
/// InsufficientClusters`）、および未指定時の`CommonError::MissingClusterColumn`は
/// モデルごとの`fit()`実装側の責務（OLSの`validate_cluster_groups`と同じ役割分担）。
/// `groups.nobs() != n`もモデル側の`validate_cluster_groups`で検証済みであることが前提
/// （この関数の`debug_assert_eq!`は、検証を通さずに呼ぶ誤用を開発時に検出するためのもの）。
pub(crate) fn cluster_cov_params(
    hessian: &Mat<f64>,
    scores: &dyn ScoreRows,
    n: usize,
    k: usize,
    groups: &GroupCodes,
) -> Result<Mat<f64>, MleError> {
    debug_assert_eq!(
        groups.nobs(),
        n,
        "groups length must match nobs (caller contract)"
    );

    let neg_h_inv = neg_hessian_inverse(hessian, k)?;

    // 行の順に1回走査して足し込む`cluster_meat`へ、行ブロックのキャッシュ越しにスコアを渡す
    // （行列で持つなら直接読む。どちらも`cluster_meat`の足し込みの順序は同じなのでビット単位で一致する）。
    let (s_hat, n_groups) = match scores.as_matrix() {
        Some(matrix) => cluster_meat(groups, k, |i, a| *matrix.get(i, a)),
        None => {
            let cache = std::cell::RefCell::new((usize::MAX, Mat::<f64>::zeros(0, k)));
            cluster_meat(groups, k, |i, a| {
                let mut cache = cache.borrow_mut();
                let (start, block) = &mut *cache;
                if i < *start || i >= *start + block.nrows() {
                    let rows = score_block_rows(k).min(n - i);
                    *block = Mat::<f64>::zeros(rows, k);
                    scores.fill_rows(i, block);
                    *start = i;
                }
                *block.get(i - *start, a)
            })
        }
    };

    let correction = cluster_correction(n_groups, n, k);
    let sandwich = sandwich(&neg_h_inv, &s_hat);
    Ok(Mat::from_fn(k, k, |i, j| {
        correction * (*sandwich.get(i, j))
    }))
}

/// `cov_type`が収束点の観測ごとのスコア行列を必要とするか（`Classical`以外はすべて必要）。
/// 各モデルの`fit()`はこれが`true`のときだけ、`run_solver`に`problem`を渡す前に複製して
/// おき、収束後にスコアを1回だけ計算して[`cov_params_for_type`]へ渡す
/// （`Classical`は設計行列を含む複製を避ける）。
pub(crate) fn scores_needed(cov_type: &CovType) -> bool {
    !matches!(cov_type, CovType::Classical)
}

/// `cov_type`に応じた標準化空間の係数分散共分散行列（`k×k`、`k`は呼び出し側が持つ全パラメータ数）。
/// Logit/Probitの`fit()`で同一の振り分けになるため集約している（Tobitは検定のために直交座標で
/// 作らない（`tobit/coordinates.rs`）。
///
/// `scores`は[`scores_needed`]が`true`のときの観測ごとのスコア行列（`n×k`）。`None`のまま
/// `Classical`以外が渡されるのは呼び出し側の実装の誤りで、`CommonError::Internal`を返す。
/// `Cluster`の`groups`が`None`の場合は`CommonError::MissingClusterColumn`を返す
/// （`fit()`冒頭の検証が先に同じエラーを返すため、通常は到達しない）。
pub(crate) fn cov_params_for_type(
    cov_type: &CovType,
    hessian: &Mat<f64>,
    scores: Option<&dyn ScoreRows>,
    n: usize,
    k: usize,
) -> Result<Mat<f64>, MleError> {
    match (cov_type, scores) {
        (CovType::Classical, _) => observed_information_cov_params(hessian, k),
        (CovType::Opg, Some(scores)) => opg_cov_params(scores, k),
        (CovType::Hc0, Some(scores)) => {
            sandwich_cov_params(hessian, scores, n, k, SandwichVariant::Hc0)
        }
        (CovType::Hc1, Some(scores)) => {
            sandwich_cov_params(hessian, scores, n, k, SandwichVariant::Hc1)
        }
        (CovType::Cluster { groups }, Some(scores)) => {
            let groups = groups.as_ref().ok_or(CommonError::MissingClusterColumn {
                setting: ClusterSetting::CovType,
            })?;
            cluster_cov_params(hessian, scores, n, k, groups)
        }
        (_, None) => Err(CommonError::internal(
            "scores must be provided for a cov_type other than Classical",
        )
        .into()),
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    /// `cov_type`共通行列演算のテスト用データ: 対角Hessian`H = diag(-2, -5)`
    /// （`-H`が正定値、MLE最大点を模す）と、4観測分のスコア行列。スコアは列間で
    /// 「観測ごとに片方が常にゼロ」になるよう選んでおり（`(±2, 0)`・`(0, ±5)`）、
    /// `Σsᵢsᵢ'`が対角行列になるため手計算で期待値を検証できる。
    fn cov_test_hessian() -> Mat<f64> {
        Mat::from_fn(2, 2, |i, j| if i == j { [-2.0, -5.0][i] } else { 0.0 })
    }

    fn cov_test_scores() -> Mat<f64> {
        // 行: (2,0), (-2,0), (0,5), (0,-5)
        Mat::from_fn(4, 2, |i, j| match (i, j) {
            (0, 0) => 2.0,
            (1, 0) => -2.0,
            (2, 1) => 5.0,
            (3, 1) => -5.0,
            _ => 0.0,
        })
    }

    fn assert_diag_close(m: &Mat<f64>, expected: [f64; 2], tol: f64) {
        assert!((*m.get(0, 0) - expected[0]).abs() < tol, "{:?}", m);
        assert!((*m.get(1, 1) - expected[1]).abs() < tol, "{:?}", m);
        assert!((*m.get(0, 1)).abs() < tol, "{:?}", m);
        assert!((*m.get(1, 0)).abs() < tol, "{:?}", m);
    }

    #[test]
    fn observed_information_cov_params_computes_negative_hessian_inverse() {
        // Σ = -H⁻¹ = -diag(-2,-5)⁻¹ = diag(0.5, 0.2)
        let cov = observed_information_cov_params(&cov_test_hessian(), 2).unwrap();
        assert_diag_close(&cov, [0.5, 0.2], 1e-9);
    }

    #[test]
    fn observed_information_cov_params_returns_singular_hessian_error_for_zero_hessian() {
        let zero_hessian = Mat::<f64>::zeros(2, 2);
        let result = observed_information_cov_params(&zero_hessian, 2);
        assert!(
            matches!(result, Err(MleError::SingularHessian)),
            "{:?}",
            result
        );
    }

    #[test]
    fn opg_cov_params_computes_inverse_outer_product_of_gradients() {
        // Ψ = Σsᵢsᵢ' = diag(2²+(-2)², 5²+(-5)²) = diag(8, 50)
        // Σ = Ψ⁻¹ = diag(0.125, 0.02)
        let cov = opg_cov_params(&cov_test_scores(), 2).unwrap();
        assert_diag_close(&cov, [0.125, 0.02], 1e-9);
    }

    #[test]
    fn opg_cov_params_returns_singular_opg_matrix_error_for_zero_scores() {
        let zero_scores = Mat::<f64>::zeros(4, 2);
        let result = opg_cov_params(&zero_scores, 2);
        assert!(
            matches!(result, Err(MleError::SingularOpgMatrix)),
            "{:?}",
            result
        );
    }

    /// `opg_cov_params`が非ピボットCholeskyでは検出できない「ほぼ特異」（構造的な
    /// ゼロ行列ではなく、極端なスケール差による悪条件）も検出できることを確認する
    /// （「opg_cov_paramsが同じ問題を抱えているか実測で
    /// 確認する」に対応。`ensure_well_conditioned_symmetric_matrix`単体テストと同じ
    /// スケール差（1e6/1e-3）を`scores`側で再現し、`Ψ=scores'*scores`が
    /// `diag(1e12, 1e-6)`相当になるよう構成した）。
    #[test]
    fn opg_cov_params_returns_singular_opg_matrix_error_for_extreme_scale_difference() {
        let scores = Mat::from_fn(2, 2, |i, j| if i == j { [1e6, 1e-3][i] } else { 0.0 });
        let result = opg_cov_params(&scores, 2);
        assert!(
            matches!(result, Err(MleError::SingularOpgMatrix)),
            "{:?}",
            result
        );
    }

    #[test]
    fn sandwich_cov_params_hc0_computes_sandwich_formula() {
        // H⁻¹ΨH⁻¹ = diag(0.5,0.2) * diag(8,50) * diag(0.5,0.2) = diag(2.0, 2.0)
        let cov = sandwich_cov_params(
            &cov_test_hessian(),
            &cov_test_scores(),
            4,
            2,
            SandwichVariant::Hc0,
        )
        .unwrap();
        assert_diag_close(&cov, [2.0, 2.0], 1e-9);
    }

    #[test]
    fn sandwich_cov_params_hc1_applies_small_sample_correction() {
        // hc0(diag(2.0,2.0)) * n/(n-k) = * 4/2 = diag(4.0, 4.0)
        let cov = sandwich_cov_params(
            &cov_test_hessian(),
            &cov_test_scores(),
            4,
            2,
            SandwichVariant::Hc1,
        )
        .unwrap();
        assert_diag_close(&cov, [4.0, 4.0], 1e-9);
    }

    #[test]
    fn cluster_cov_params_computes_clustered_sandwich_with_small_sample_correction() {
        // グループ a = {観測0, 観測2}, b = {観測1, 観測3}（同符号の組にならないよう
        // 意図的にクロスさせている。同グループ内の合計が単純に打ち消し合わないようにするため）。
        // S_a = s0+s2 = (2,5), S_b = s1+s3 = (-2,-5)
        // S_hat = S_aS_a' + S_bS_b' = [[8,20],[20,50]]
        // correction = G/(G-1) * (n-1)/(n-k) = 2/1 * 3/2 = 3
        // H⁻¹S_hatH⁻¹ = [[2,2],[2,2]] (observed_information_cov_paramsの対角0.5,0.2で挟む)
        // Σ = 3 * [[2,2],[2,2]] = [[6,6],[6,6]]
        let groups = cov_test_groups();
        let cov =
            cluster_cov_params(&cov_test_hessian(), &cov_test_scores(), 4, 2, &groups).unwrap();
        assert!((*cov.get(0, 0) - 6.0).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 1) - 6.0).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(0, 1) - 6.0).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 0) - 6.0).abs() < 1e-9, "{:?}", cov);
    }

    /// `cov_test_scores`と同じ4行に対応する、a/bが交互のクラスターのコード。
    fn cov_test_groups() -> GroupCodes {
        let ids: Vec<String> = ["a", "b", "a", "b"].iter().map(|s| s.to_string()).collect();
        GroupCodes::from_labels(&ids)
    }

    #[test]
    fn cluster_cov_params_returns_singular_hessian_error_for_zero_hessian() {
        let zero_hessian = Mat::<f64>::zeros(2, 2);
        let groups = cov_test_groups();
        let result = cluster_cov_params(&zero_hessian, &cov_test_scores(), 4, 2, &groups);
        assert!(
            matches!(result, Err(MleError::SingularHessian)),
            "{:?}",
            result
        );
    }

    /// `cov_test_scores`は列間で観測ごとに片方が常にゼロになるよう選んであり、`Ψ`が
    /// 対角行列になるため非対角成分の検証ができない。このフィクスチャは列間に相関を
    /// 持たせ（`Ψ`が非対角成分を持つ）、`opg_cov_params`/`sandwich_cov_params`が
    /// 転置・スケーリングの順序を誤っていないかを対角のみのテストより厳密に検証する。
    fn cov_test_scores_correlated() -> Mat<f64> {
        // 行: (1,2), (3,4), (-1,1), (2,-3)
        Mat::from_fn(4, 2, |i, j| {
            [[1.0, 2.0], [3.0, 4.0], [-1.0, 1.0], [2.0, -3.0]][i][j]
        })
    }

    #[test]
    fn opg_cov_params_computes_inverse_for_correlated_scores() {
        // Ψ = scores'*scores = [[15,7],[7,30]]（手計算: 1²+3²+(-1)²+2²=15,
        // 2²+4²+1²+(-3)²=30, 1*2+3*4+(-1)*1+2*(-3)=7）。
        // 2×2逆行列の公式（本体実装が使うコレスキーとは独立な検算経路）で期待値を求める。
        let det = 15.0 * 30.0 - 7.0 * 7.0;
        let expected = [[30.0 / det, -7.0 / det], [-7.0 / det, 15.0 / det]];

        let cov = opg_cov_params(&cov_test_scores_correlated(), 2).unwrap();
        assert!((*cov.get(0, 0) - expected[0][0]).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 1) - expected[1][1]).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(0, 1) - expected[0][1]).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 0) - expected[1][0]).abs() < 1e-9, "{:?}", cov);
    }

    #[test]
    fn sandwich_cov_params_hc0_computes_off_diagonal_correctly() {
        // H⁻¹ΨH⁻¹ = diag(0.5,0.2) * [[15,7],[7,30]] * diag(0.5,0.2)
        //          = [[0.5*15*0.5, 0.5*7*0.2], [0.2*7*0.5, 0.2*30*0.2]]
        //          = [[3.75, 0.7], [0.7, 1.2]]
        let cov = sandwich_cov_params(
            &cov_test_hessian(),
            &cov_test_scores_correlated(),
            4,
            2,
            SandwichVariant::Hc0,
        )
        .unwrap();
        assert!((*cov.get(0, 0) - 3.75).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 1) - 1.2).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(0, 1) - 0.7).abs() < 1e-9, "{:?}", cov);
        assert!((*cov.get(1, 0) - 0.7).abs() < 1e-9, "{:?}", cov);
    }

    #[test]
    fn sandwich_cov_params_returns_singular_hessian_error_for_zero_hessian() {
        let zero_hessian = Mat::<f64>::zeros(2, 2);
        let result = sandwich_cov_params(
            &zero_hessian,
            &cov_test_scores(),
            4,
            2,
            SandwichVariant::Hc0,
        );
        assert!(
            matches!(result, Err(MleError::SingularHessian)),
            "{:?}",
            result
        );
    }

    #[test]
    fn scores_needed_is_false_only_for_classical() {
        assert!(!scores_needed(&CovType::Classical));
        assert!(scores_needed(&CovType::Opg));
        assert!(scores_needed(&CovType::Hc0));
        assert!(scores_needed(&CovType::Hc1));
        assert!(scores_needed(&CovType::Cluster { groups: None }));
    }

    /// 行列を持つが`as_matrix`を返さない供給元（行ブロックごとの足し込みの経路を、行列と比べるため）。
    struct BlockwiseOnly(Mat<f64>);

    impl ScoreRows for BlockwiseOnly {
        fn nrows(&self) -> usize {
            self.0.nrows()
        }

        fn ncols(&self) -> usize {
            self.0.ncols()
        }

        fn fill_rows(&self, start: usize, out: &mut Mat<f64>) {
            self.0.fill_rows(start, out);
        }
    }

    /// 行ブロックの境界（`score_block_rows`）をまたぐ行数・またがない行数で、行ブロックの供給元は
    /// 行列と同じ共分散を返す。クラスターは足し込みの順序が同じなのでビット単位で、OPG・サンドイッチは
    /// 和の順序が変わるので丸め誤差の範囲（相対`1e-12`）で一致する。
    #[test]
    fn blockwise_scores_give_the_same_covariances_as_the_score_matrix() {
        for n in [
            7,
            score_block_rows(3) - 1,
            score_block_rows(3),
            score_block_rows(3) + 1,
            2 * score_block_rows(3) + 5,
        ] {
            let k = 3;
            let scores = Mat::from_fn(n, k, |i, j| {
                (((i * (j + 3) + 7 * j) % 23) as f64 - 11.0) * 0.1 + 0.01 * (i % 5) as f64
            });
            let hessian = Mat::from_fn(k, k, |i, j| {
                if i == j {
                    -(n as f64) * (1.0 + i as f64)
                } else {
                    -0.1 * n as f64
                }
            });
            let labels: Vec<String> = (0..n).map(|i| format!("g{}", (i * 7) % 11)).collect();
            let groups = GroupCodes::from_labels(&labels);
            let blockwise = BlockwiseOnly(scores.clone());

            let close = |a: &Mat<f64>, b: &Mat<f64>, what: &str| {
                for i in 0..k {
                    for j in 0..k {
                        let (x, y) = (*a.get(i, j), *b.get(i, j));
                        assert!(
                            (x - y).abs() <= 1e-12 * y.abs().max(1e-30),
                            "n={n} {what} ({i}, {j}): {x} vs {y}"
                        );
                    }
                }
            };
            close(
                &opg_cov_params(&blockwise, k).unwrap(),
                &opg_cov_params(&scores, k).unwrap(),
                "opg",
            );
            for variant in [SandwichVariant::Hc0, SandwichVariant::Hc1] {
                close(
                    &sandwich_cov_params(&hessian, &blockwise, n, k, variant).unwrap(),
                    &sandwich_cov_params(&hessian, &scores, n, k, variant).unwrap(),
                    "sandwich",
                );
            }
            let streamed = cluster_cov_params(&hessian, &blockwise, n, k, &groups).unwrap();
            let direct = cluster_cov_params(&hessian, &scores, n, k, &groups).unwrap();
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(
                        streamed.get(i, j).to_bits(),
                        direct.get(i, j).to_bits(),
                        "n={n} cluster ({i}, {j})"
                    );
                }
            }
        }
    }

    /// `cov_params_for_type`は`cov_type`ごとに対応する個別関数を呼ぶだけの振り分けなので、
    /// 各個別関数の結果とビット単位で一致する。
    #[test]
    fn cov_params_for_type_dispatches_to_the_matching_function() {
        let h = cov_test_hessian();
        let s = cov_test_scores_correlated();
        let groups = GroupCodes::from_labels(&["a", "b", "a", "b"].map(String::from));
        let cluster = CovType::Cluster {
            groups: Some(groups.clone()),
        };
        let cases = [
            (
                CovType::Classical,
                observed_information_cov_params(&h, 2).unwrap(),
            ),
            (CovType::Opg, opg_cov_params(&s, 2).unwrap()),
            (
                CovType::Hc0,
                sandwich_cov_params(&h, &s, 4, 2, SandwichVariant::Hc0).unwrap(),
            ),
            (
                CovType::Hc1,
                sandwich_cov_params(&h, &s, 4, 2, SandwichVariant::Hc1).unwrap(),
            ),
            (
                cluster.clone(),
                cluster_cov_params(&h, &s, 4, 2, &groups).unwrap(),
            ),
        ];
        for (cov_type, expected) in cases {
            let actual = cov_params_for_type(&cov_type, &h, Some(&s), 4, 2).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    assert_eq!(
                        actual.get(i, j).to_bits(),
                        expected.get(i, j).to_bits(),
                        "{cov_type:?} ({i}, {j})"
                    );
                }
            }
        }
    }

    /// `Classical`はスコアを使わないため、`scores=None`でも計算できる。
    #[test]
    fn cov_params_for_type_classical_does_not_need_scores() {
        let cov =
            cov_params_for_type(&CovType::Classical, &cov_test_hessian(), None, 4, 2).unwrap();
        assert_diag_close(&cov, [0.5, 0.2], 1e-9);
    }

    /// `Classical`以外で`scores=None`は呼び出し側の実装の誤りで、パニックせず内部エラーを返す。
    #[test]
    fn cov_params_for_type_returns_internal_error_when_scores_are_missing() {
        for cov_type in [CovType::Opg, CovType::Hc0, CovType::Hc1] {
            let result = cov_params_for_type(&cov_type, &cov_test_hessian(), None, 4, 2);
            assert!(
                matches!(result, Err(MleError::Common(CommonError::Internal { .. }))),
                "{cov_type:?}: {result:?}"
            );
        }
    }

    #[test]
    fn cov_params_for_type_returns_internal_error_for_cluster_when_scores_are_missing() {
        let groups = GroupCodes::from_labels(&["a", "b", "a", "b"].map(String::from));
        for groups in [Some(groups), None] {
            let result = cov_params_for_type(
                &CovType::Cluster { groups },
                &cov_test_hessian(),
                None,
                4,
                2,
            );
            assert!(
                matches!(result, Err(MleError::Common(CommonError::Internal { .. }))),
                "{result:?}"
            );
        }
    }

    #[test]
    fn cov_params_for_type_returns_missing_cluster_column_when_groups_are_none() {
        let result = cov_params_for_type(
            &CovType::Cluster { groups: None },
            &cov_test_hessian(),
            Some(&cov_test_scores()),
            4,
            2,
        );
        assert!(
            matches!(
                result,
                Err(MleError::Common(CommonError::MissingClusterColumn {
                    setting: ClusterSetting::CovType
                }))
            ),
            "{result:?}"
        );
    }
}
