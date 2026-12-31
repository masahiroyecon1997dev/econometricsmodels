//! 系統（`linear`/`nonlinear`等）をまたいで共有する、統計手法に依存しない純粋な
//! 線形代数ユーティリティ（`.claude/rules/rust-style.md`「全手法で共有するロジック」参照）。

use super::error::{CommonError, MatrixKind};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::householder::{
    apply_block_householder_sequence_transpose_on_the_left_in_place_scratch,
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj,
};
use faer::linalg::qr::col_pivoting::factor::{qr_in_place, qr_in_place_scratch};
use faer::linalg::qr::no_pivoting::factor::recommended_block_size;
use faer::linalg::solvers::ColPivQr;
use faer::{Conj, Mat, Side};

/// [`checked_col_piv_qr`]がランク落ちを検出したことを表す、系統に依存しないエラー。
/// 呼び出し側が`map_err`で自系統のエラー（`LeastSquaresError::SingularMatrix`・
/// `MleError::SingularHessian`・`MleError::SingularDesignMatrix`等）に変換する。
///
/// 設計行列の列の完全な多重共線性と、Gram行列`X'X`の分解の失敗（QRのランク判定は通るが、
/// 列のスケール差が極端）は原因が異なるため、利用者に伝える内容を分けられるよう区別する。
///
/// 判定結果だけを持つ。どの列が共線かは、列名が要る呼び出し側が[`collinear_columns`]で
/// 求める（エラーを捨てる経路で余計な計算をしないため）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankDeficient {
    /// 列ピボットQRが、行列がフルカラムランクでないと判定した。または`OrthonormalDesign::new_checked`が、
    /// 列を単位ノルムに揃えた設計行列の条件数が、完全な共線とみなす上限を超えると判定した。
    Columns,
    /// Gram行列`X'X`のCholesky分解が失敗した。または、`OrthonormalDesign::new_checked`が、列を
    /// 単位ノルムに揃えた設計行列の条件数が上限を超えると判定した（同じ受け入れ範囲を保つため）。
    GramMatrix,
}

/// `a`（m×n）を列ピボットQR分解し、フルカラムランクならそのQR分解を返す。ランク落ちなら
/// [`RankDeficient`]を返す。OLS/WLSの設計行列、Newton法のHessian、Logit/Probit/Tobitの
/// 設計行列の特異性判定が共有する。
///
/// 判定は`R`の対角成分に対する相対閾値（`n * f64::EPSILON * max|R_ii|`、
/// `.claude/rules/rust-style.md`「線形代数」。列ごとの一様スケーリングに対して不変）。
/// `col_piv_qr`は列ピボットにより対角成分が絶対値の降順になるため、最大値を基準にする。
///
/// **NaNを明示的に弾く**: 全ゼロの行列では`col_piv_qr`が列選択時の0除算で`R`の対角成分に
/// NaNを生成しうる（faer 0.24.4で実機確認済み）。NaNとの比較は常に`false`になるため
/// `diag <= threshold`だけだとすり抜ける。
///
/// `m < n`（行数が列数に満たない）は必ずランク落ちとして扱う。`n == 0`（列が無い行列）は
/// 検査する対角成分が無いため成功を返す。
pub fn checked_col_piv_qr(a: &Mat<f64>) -> Result<ColPivQr<f64>, RankDeficient> {
    let n = a.ncols();
    if a.nrows() < n {
        return Err(RankDeficient::Columns);
    }
    let qr = a.col_piv_qr();
    let r = qr.thin_R();
    validate_pivoted_diagonal(n, |i| *r.get(i, i))?;
    Ok(qr)
}

/// 列ピボットQRの`R`の対角成分（`diagonal(i)`、`i < n`）がフルカラムランクを示すかを判定する
/// （[`checked_col_piv_qr`]と[`col_piv_qr_in_place_lstsq`]が同じ判定を共有する）。
fn validate_pivoted_diagonal(
    n: usize,
    diagonal: impl Fn(usize) -> f64,
) -> Result<(), RankDeficient> {
    let max_abs_diag = (0..n).map(|i| diagonal(i).abs()).fold(0.0_f64, f64::max);
    let threshold = (n as f64) * f64::EPSILON * max_abs_diag;
    for i in 0..n {
        let diag = diagonal(i).abs();
        if diag.is_nan() || diag <= threshold {
            return Err(RankDeficient::Columns);
        }
    }
    Ok(())
}

/// [`checked_col_piv_qr`]して`solve_lstsq(y)`した結果（最小二乗解、k×1）と同じ判定・同じ解を、
/// `a`（n×k）を**複製せずその場で**列ピボットQR分解して返す。`a`は壊れる（呼び出し側は
/// その後に使えない）。
///
/// `checked_col_piv_qr(a)`は`a`の複製を作るため、`a`と複製が同時に生きる。標準化した設計行列を
/// 最適化に使い続けるLogit/Probitは、初期値のためだけに`n·k`の複製を持つことになるので、
/// ランクチェックと最小二乗解をこの関数で済ませ、呼び出し側が`a`を作り直す。
///
/// 解は`Q'y`にHouseholder列を適用し、`R γ = (Q'y)[..k]`を後退代入して`β[perm[j]] = γ[j]`と
/// する（`ColPivQr::solve_lstsq`と同じ）。`y`はn×1。
///
/// # Errors
/// [`checked_col_piv_qr`]と同じ判定（`n < k`・`R`の対角が相対閾値以下・NaN）で
/// [`RankDeficient::Columns`]。
pub fn col_piv_qr_in_place_lstsq(a: Mat<f64>, y: &Mat<f64>) -> Result<Mat<f64>, RankDeficient> {
    let (n, k) = (a.nrows(), a.ncols());
    if n < k {
        return Err(RankDeficient::Columns);
    }
    if k == 0 {
        return Ok(Mat::zeros(0, 1));
    }
    let par = faer::get_global_parallelism();
    let block_size = recommended_block_size::<f64>(n, k);
    let mut packed = a;
    let mut coefficients = Mat::<f64>::zeros(block_size, k);
    let mut perm = vec![0usize; k];
    let mut perm_inv = vec![0usize; k];
    qr_in_place::<usize, f64>(
        packed.as_mut(),
        coefficients.as_mut(),
        &mut perm,
        &mut perm_inv,
        par,
        MemStack::new(&mut MemBuffer::new(qr_in_place_scratch::<usize, f64>(
            n,
            k,
            block_size,
            par,
            Default::default(),
        ))),
        Default::default(),
    );
    validate_pivoted_diagonal(k, |i| *packed.get(i, i))?;

    let mut rotated = y.clone();
    apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
        packed.as_ref(),
        coefficients.as_ref(),
        Conj::No,
        rotated.as_mut(),
        par,
        MemStack::new(&mut MemBuffer::new(
            apply_block_householder_sequence_transpose_on_the_left_in_place_scratch::<f64>(
                n, block_size, 1,
            ),
        )),
    );
    // `R γ = (Q'y)[..k]`の後退代入（`R`は`packed`の上三角）。
    let mut gamma = vec![0.0; k];
    for j in (0..k).rev() {
        let mut value = *rotated.get(j, 0);
        for (i, solved) in gamma.iter().enumerate().skip(j + 1) {
            value -= *packed.get(j, i) * solved;
        }
        gamma[j] = value / *packed.get(j, j);
    }
    let mut beta = Mat::<f64>::zeros(k, 1);
    for (&column, &value) in perm.iter().zip(&gamma) {
        *beta.get_mut(column, 0) = value;
    }
    Ok(beta)
}

/// 列の添字を設計の列名に直す。名前が足りない（呼び出し側の契約違反）場合は添字で示す。
#[must_use]
pub(crate) fn column_names(indices: &[usize], names: &[String]) -> Vec<String> {
    indices
        .iter()
        .map(|&i| {
            names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("column {i}"))
        })
        .collect()
}

/// フルカラムランクでないと判定された設計行列`a`について、**1つの線形従属に関わる列の添字**
/// （昇順）を返す。利用者に「どの列とどの列が共線か」を伝えるための説明用で、判定そのもの
/// （[`checked_col_piv_qr`]）には影響しない。列名が要る呼び出し側が、ランク落ちの報告を作る
/// ときにだけ呼ぶ（成功経路や、エラーを捨てる経路では呼ばない）。
///
/// 列を設計の並び順に見て、それより前の独立な列の線形結合で表せる**最初の列**`x_j`を見つけ、
/// `x_j`をそれらの列で表したときに係数が無視できない列を合わせて返す（前の独立な列で表す
/// 表現は一意なので、結果は`x_j`について一意に決まる）。どれを落とすかは決めない。従属が
/// 複数あっても最初の1組だけを返す（直して再実行すると次の組が出る）。ゼロ列や非有限値を
/// 含む列は、それ単独で1列の従属になる。
///
/// **失敗しない**: 診断が本来のエラーを隠してはならないため`Result`を返さず、必ず空でない
/// 添字を返す。順序つきの探索で従属が見つからない場合（許容誤差の違い）は、列ピボットQRが
/// 小さいと判定した列に、それも無ければ全列にフォールバックする。
///
/// 計算量は`O(n·j²)`（`j`は最初の従属の位置。そこで打ち切る）で、元のQRと同じ次数。
pub fn collinear_columns(a: &Mat<f64>) -> Vec<usize> {
    let n_rows = a.nrows();
    let columns: Vec<Vec<f64>> = (0..a.ncols())
        .map(|j| (0..n_rows).map(|i| *a.get(i, j)).collect())
        .collect();
    first_dependency(&columns, COLLINEARITY_TOLERANCE)
        .or_else(|| qr_flagged_columns(a))
        .unwrap_or_else(|| (0..a.ncols()).collect())
}

/// 列を与えられた順に直交化し、最初に従属になる列とその線形従属に関わる列の添字（昇順）を返す。
/// 従属が無ければ`None`。
fn first_dependency(columns: &[Vec<f64>], tolerance: f64) -> Option<Vec<usize>> {
    const REORTHOGONALIZE_BELOW: f64 = 0.7;
    // 直交化した基底と、採用した列の元の添字・ノルム・基底に対する係数（R因子の列）。
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    let mut kept: Vec<usize> = Vec::with_capacity(columns.len());
    let mut kept_norms: Vec<f64> = Vec::with_capacity(columns.len());
    let mut r_columns: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    for (j, col) in columns.iter().enumerate() {
        let norm = dot(col, col).sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Some(vec![j]);
        }
        let mut residual = col.clone();
        let mut coefficients = vec![0.0_f64; basis.len()];
        let mut before = norm;
        for _ in 0..2 {
            for (c, q) in coefficients.iter_mut().zip(&basis) {
                let projection = dot(&residual, q);
                *c += projection;
                for (r, b) in residual.iter_mut().zip(q) {
                    *r -= projection * b;
                }
            }
            let after = dot(&residual, &residual).sqrt();
            let settled = after >= REORTHOGONALIZE_BELOW * before || after <= tolerance * norm;
            before = after;
            if settled {
                break;
            }
        }
        if before <= tolerance * norm {
            // `col = Σ_m c_m · x_kept[m]`のうち、寄与が無視できない列を従属に関わる列とする。
            let weights = express_in_kept_columns(&r_columns, &coefficients);
            let mut involved: Vec<usize> = kept
                .iter()
                .zip(&weights)
                .zip(&kept_norms)
                .filter(|((_, w), kept_norm)| w.abs() * **kept_norm > tolerance * norm)
                .map(|((idx, _), _)| *idx)
                .collect();
            involved.push(j);
            return Some(involved);
        }
        let scale = 1.0 / before;
        for r in &mut residual {
            *r *= scale;
        }
        basis.push(residual);
        coefficients.push(before);
        r_columns.push(coefficients);
        kept.push(j);
        kept_norms.push(norm);
    }
    None
}

/// 採用した列のR因子（`r_columns[m][i]`が`R[i][m]`、上三角）で`R·w = coefficients`を解き、
/// 列を採用した元の列の線形結合で表す係数`w`を返す（後退代入）。
fn express_in_kept_columns(r_columns: &[Vec<f64>], coefficients: &[f64]) -> Vec<f64> {
    let k = r_columns.len();
    let mut weights = vec![0.0_f64; k];
    for m in (0..k).rev() {
        let tail: f64 = (m + 1..k).map(|l| r_columns[l][m] * weights[l]).sum();
        let diagonal = r_columns[m][m];
        // 採用した列の対角成分は残差のノルム（許容誤差より大きい）なので0にならない。
        weights[m] = (coefficients[m] - tail) / diagonal;
    }
    weights
}

/// 列ピボットQRが小さい（またはNaN）と判定した対角成分に対応する、元の列の添字（昇順）。
/// 行数が列数に満たない行列、または該当が無いときは`None`。
fn qr_flagged_columns(a: &Mat<f64>) -> Option<Vec<usize>> {
    let n = a.ncols();
    if a.nrows() < n {
        return None;
    }
    let qr = a.col_piv_qr();
    let r = qr.thin_R();
    let max_abs_diag = (0..n).map(|i| (*r.get(i, i)).abs()).fold(0.0_f64, f64::max);
    let threshold = (n as f64) * f64::EPSILON * max_abs_diag;
    let permutation = qr.P().arrays().0;
    let mut flagged: Vec<usize> = (0..n)
        .filter(|&i| {
            let diag = (*r.get(i, i)).abs();
            diag.is_nan() || diag <= threshold
        })
        .map(|i| permutation[i])
        .collect();
    flagged.sort_unstable();
    (!flagged.is_empty()).then_some(flagged)
}

/// 対称正定値のはずの行列`v`（k×k）が数値的にほぼ特異でないことを、固有値分解
/// （`SelfAdjointEigen`）による相対閾値判定で確認する。
///
/// 非ピボットCholesky分解（`Llt`）のL因子対角成分は、行列の成分間のスケール差に
/// 起因する数値的なほぼ特異性を検出できない（列のスケール差が極端な行列で実測確認済み。
/// `ensure_well_conditioned_symmetric_matrix_rejects_extreme_scale_difference`参照。
/// `col_piv_qr`のR対角成分を使う`checked_col_piv_qr`とは異なり、
/// Choleskyはピボットしないため）。分散共分散行列（傾き係数の同時共分散部分行列、
/// 観測情報行列の逆行列、OPG行列の逆行列等）にCholesky分解を適用する前は、
/// この関数で固有値ベースの判定を先に行う必要がある。係数の共分散のWald検定は、列の単位に
/// 依らないよう、相関スケール化した行列に対してこの関数を呼ぶ（`shared::wald`）。
///
/// `matrix`はどの行列を検査しているか（エラーの`matrix`パラメータになる）。
///
/// # Errors
/// 固有値の絶対値が最大固有値に対して相対的に小さすぎる場合（`k * f64::EPSILON *
/// max_abs_eigenvalue`以下、`checked_col_piv_qr`と同じ相対閾値の考え方）、
/// `CommonError::NearSingularMatrix`を返す。
pub fn ensure_well_conditioned_symmetric_matrix(
    v: &Mat<f64>,
    k: usize,
    matrix: MatrixKind,
) -> Result<(), CommonError> {
    debug_assert_eq!(v.nrows(), k, "v must be a k x k matrix (caller contract)");
    debug_assert_eq!(v.ncols(), k, "v must be a k x k matrix (caller contract)");

    // `v`は対称正定値のはずのため、理論上`SelfAdjointEigen::new`は失敗しない
    // （呼び出し元の`Llt`失敗と同様、浮動小数点演算の丸めによる境界的な失敗に
    // 備えた防御的な`Result`化）。
    let eigen = faer::linalg::solvers::SelfAdjointEigen::new(v.as_ref(), Side::Lower)
        .map_err(|_| CommonError::NearSingularMatrix { matrix })?;
    let eigenvalues = eigen.S().column_vector();
    let max_abs_eigenvalue = (0..k)
        .map(|i| (*eigenvalues.get(i)).abs())
        .fold(0.0_f64, f64::max);
    let threshold = (k as f64) * f64::EPSILON * max_abs_eigenvalue;

    for i in 0..k {
        if (*eigenvalues.get(i)).abs() <= threshold {
            return Err(CommonError::NearSingularMatrix { matrix });
        }
    }
    Ok(())
}

/// [`independent_columns_in_order`]の既定の許容誤差（Rの`lm`の`tol = 1e-7`と同じ）。
pub const COLLINEARITY_TOLERANCE: f64 = 1e-7;

/// 列を与えられた順に見て、それより前の（独立と判定した）列の線形結合で表せる列を見つける。
/// 返す配列は列ごとに「前の列から独立か」（`true`なら残す、`false`なら従属で落とす）。
///
/// Rの`lm`（LINPACK `dqrdc2`）と同じ規則: 前の独立な列に射影した残差のノルムが、元の列のノルムの
/// `tolerance`倍以下なら従属とみなす（列ごとの一様スケーリングに対して不変）。ピボットの
/// 並べ替えをしないため、対称な別名（`x`と`x̄`が同じ）では後ろの列が落ちる。`checked_col_piv_qr`
/// （全列がフルランクかの判定）と違い、どの列を落とすかを呼び出し側の列順で決めたいときに使う。
/// 全ゼロの列と、非有限値を含む列は従属として扱う（呼び出し側は有限値だけを渡す前提）。
/// 直交化はGram-Schmidtで、1回の射影で残差のノルムが元の0.7倍を下回ったとき（近共線）だけ
/// 再直交化する（"twice is enough"）。通常の入力は1回で済み、近共線な列でも射影後の残差の
/// 丸め誤差を抑える。
///
/// 全ての列は同じ長さでなければならない（呼び出し側の契約）。
pub fn independent_columns_in_order(columns: &[&[f64]], tolerance: f64) -> Vec<bool> {
    // 再直交化を行うかの閾値（1回の射影でノルムがこの割合未満に縮んだら、丸め誤差が効いている）。
    const REORTHOGONALIZE_BELOW: f64 = 0.7;
    let n_rows = columns.first().map_or(0, |c| c.len());
    debug_assert!(
        columns.iter().all(|c| c.len() == n_rows),
        "all columns must have the same length (caller contract)"
    );
    // 全列が明らかに独立なら（通常の入力）、Gram行列だけで判定を終える。
    if gram_screen_all_independent(columns, tolerance) {
        return vec![true; columns.len()];
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    columns
        .iter()
        .map(|col| {
            let norm = dot(col, col).sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return false;
            }
            let mut residual = col.to_vec();
            let mut before = norm;
            for _ in 0..2 {
                for q in &basis {
                    let coefficient = dot(&residual, q);
                    for (r, b) in residual.iter_mut().zip(q) {
                        *r -= coefficient * b;
                    }
                }
                let after = dot(&residual, &residual).sqrt();
                if after >= REORTHOGONALIZE_BELOW * before || after <= tolerance * norm {
                    before = after;
                    break;
                }
                before = after;
            }
            if before <= tolerance * norm {
                return false;
            }
            let scale = 1.0 / before;
            for r in &mut residual {
                *r *= scale;
            }
            basis.push(residual);
            true
        })
        .collect()
}

/// Gram行列のCholesky分解で、全列が前の列に対して十分に独立（射影残差のノルムが元の列のノルムの
/// `SCREEN`倍より大きい）なら`true`。判定が曖昧（近共線・従属・非有限値）なら`false`を返し、
/// 呼び出し側が厳密なGram-Schmidtで決める。Gram行列は条件数を2乗するため、閾値から十分離れた
/// （`SCREEN = 1e-3`、残差の2乗比で`1e-6`）列だけを独立と確定させる。行を小さなブロックに分けて
/// 全列の内積をまとめて計算するので、列を何度も走査するGram-Schmidtよりメモリ転送が少ない。
fn gram_screen_all_independent(columns: &[&[f64]], tolerance: f64) -> bool {
    const SCREEN: f64 = 1.0e-3;
    const BLOCK_ROWS: usize = 2048;
    let p = columns.len();
    if p == 0 {
        return true;
    }
    if tolerance >= SCREEN / 10.0 {
        return false;
    }
    let n_rows = columns[0].len();
    let mut gram = vec![0.0_f64; p * p];
    for start in (0..n_rows).step_by(BLOCK_ROWS) {
        let end = (start + BLOCK_ROWS).min(n_rows);
        for a in 0..p {
            let col_a = &columns[a][start..end];
            for b in 0..=a {
                gram[a * p + b] += dot(col_a, &columns[b][start..end]);
            }
        }
    }
    // 下三角のCholesky因子（`factor[j][..j]`が前の列への係数、対角が残差のノルム）。
    let mut factor = vec![0.0_f64; p * p];
    for j in 0..p {
        let diag = gram[j * p + j];
        if !diag.is_finite() || diag <= 0.0 {
            return false;
        }
        let mut squared_projection = 0.0;
        for i in 0..j {
            let mut value = gram[j * p + i];
            for l in 0..i {
                value -= factor[j * p + l] * factor[i * p + l];
            }
            let coefficient = value / factor[i * p + i];
            factor[j * p + i] = coefficient;
            squared_projection += coefficient * coefficient;
        }
        let residual_squared = diag - squared_projection;
        if !residual_squared.is_finite() || residual_squared <= SCREEN * SCREEN * diag {
            return false;
        }
        factor[j * p + j] = residual_squared.sqrt();
    }
    true
}

/// 内積（4本の部分和で足し、自動ベクトル化しやすくする）。
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0_f64; 4];
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for l in 0..4 {
            lanes[l] += x[l] * y[l];
        }
    }
    let tail: f64 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f64>() + tail
}

/// 列`j`のユークリッドノルム。
pub(crate) fn column_norm(m: &Mat<f64>, j: usize) -> f64 {
    (0..m.nrows())
        .map(|i| m.get(i, j).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// 各列をノルム1にそろえる(ノルムが0または非有限の列はそのまま。後段のランク判定が弾く)。
pub(crate) fn unit_columns(m: &Mat<f64>) -> Mat<f64> {
    let norms: Vec<f64> = (0..m.ncols()).map(|j| column_norm(m, j)).collect();
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| {
        if norms[j] > 0.0 && norms[j].is_finite() {
            *m.get(i, j) / norms[j]
        } else {
            *m.get(i, j)
        }
    })
}

/// 下三角行列`l`(k×k)について`L⁻¹ b`を前進代入で求める(`b`はk×m)。
pub(crate) fn forward_substitute(l: faer::mat::MatRef<'_, f64>, b: &Mat<f64>) -> Mat<f64> {
    let (k, m) = (b.nrows(), b.ncols());
    let mut x = Mat::<f64>::zeros(k, m);
    for col in 0..m {
        for i in 0..k {
            let mut value = *b.get(i, col);
            for j in 0..i {
                value -= *l.get(i, j) * *x.get(j, col);
            }
            *x.get_mut(i, col) = value / *l.get(i, i);
        }
    }
    x
}

/// 対称正定値行列`q`のCholesky分解`q = CC'`の下三角因子`C`の逆行列`C⁻¹`。`C⁻¹ q C⁻ᵀ = I`なので、
/// `q`がGram行列(二乗平均)の列を直交正規化する白色化の係数になる。
///
/// 非ピボットのCholeskyは共線を検出できないので、固有値でも条件を確かめる。`q`が特異に近い・
/// 正定値でないとき`None`。
pub(crate) fn inverse_cholesky_factor(q: &Mat<f64>) -> Option<Mat<f64>> {
    let k = q.nrows();
    ensure_well_conditioned_symmetric_matrix(q, k, MatrixKind::DesignGram).ok()?;
    let llt = q.llt(Side::Lower).ok()?;
    Some(forward_substitute(llt.L(), &Mat::<f64>::identity(k, k)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_columns_in_order_drops_the_later_of_two_identical_columns() {
        let a = [1.0, 2.0, 3.0, 5.0];
        let b = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(
            independent_columns_in_order(&[&b, &a, &a], COLLINEARITY_TOLERANCE),
            vec![true, true, false]
        );
    }

    #[test]
    fn independent_columns_in_order_drops_a_linear_combination_of_earlier_columns() {
        let ones = [1.0; 5];
        let x = [1.0, 4.0, 2.0, 8.0, 5.0];
        let z = [3.0, -1.0, 0.5, 2.0, 7.0];
        let combo: Vec<f64> = (0..5).map(|i| 2.0 * x[i] - 3.0 * z[i] + 1.0e6).collect();
        // 落ちるのは列順で後ろの列: 結合の列が後ろなら結合の列、前なら`z`。
        assert_eq!(
            independent_columns_in_order(&[&ones, &x, &z, &combo], COLLINEARITY_TOLERANCE),
            vec![true, true, true, false]
        );
        assert_eq!(
            independent_columns_in_order(&[&ones, &x, &combo, &z], COLLINEARITY_TOLERANCE),
            vec![true, true, true, false]
        );
        // `z`と結合の列を入れ替えても、前の2列の独立性は変わらない。
        assert_eq!(
            independent_columns_in_order(&[&z, &combo, &ones, &x], COLLINEARITY_TOLERANCE),
            vec![true, true, true, false]
        );
    }

    #[test]
    fn independent_columns_in_order_is_invariant_to_column_scaling() {
        let ones = [1.0; 4];
        let x = [1.0, 2.0, 4.0, 3.0];
        let scaled: Vec<f64> = x.iter().map(|v| v * 1.0e9).collect();
        let tiny: Vec<f64> = x.iter().map(|v| v * 1.0e-9).collect();
        assert_eq!(
            independent_columns_in_order(&[&ones, &x, &scaled, &tiny], COLLINEARITY_TOLERANCE),
            vec![true, true, false, false]
        );
    }

    #[test]
    fn independent_columns_in_order_keeps_nearly_but_not_collinear_columns() {
        // 相関が1に近くても、相対残差が許容誤差（1e-7）より大きければ残す。
        let ones = [1.0; 6];
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let near: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v + 1.0e-3 * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let nearer: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v + 1.0e-9 * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        assert_eq!(
            independent_columns_in_order(&[&ones, &x, &near], COLLINEARITY_TOLERANCE),
            vec![true, true, true]
        );
        assert_eq!(
            independent_columns_in_order(&[&ones, &x, &nearer], COLLINEARITY_TOLERANCE),
            vec![true, true, false]
        );
    }

    #[test]
    fn independent_columns_in_order_switches_at_the_relative_tolerance() {
        // 中心化した`x`と、それに直交する`w`（ノルム2）を`eps`だけ足した列。切片・`x`に射影した
        // 残差の相対ノルムは`2·eps / ||x + eps·w||`（約`0.378·eps`）で、許容誤差1e-7をまたぐ。
        let ones = [1.0; 6];
        let x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let w = [1.0, -1.0, 0.0, 0.0, -1.0, 1.0];
        let near = |eps: f64| -> Vec<f64> { x.iter().zip(&w).map(|(a, b)| a + eps * b).collect() };
        for (eps, kept) in [
            (1.0e-3, true),
            (1.0e-6, true),
            (1.0e-7, false),
            (1.0e-9, false),
        ] {
            let column = near(eps);
            assert_eq!(
                independent_columns_in_order(&[&ones, &x, &column], COLLINEARITY_TOLERANCE),
                vec![true, true, kept],
                "eps={eps}"
            );
        }
    }

    #[test]
    fn independent_columns_in_order_handles_columns_with_a_large_mean() {
        // 絶対年のように平均が大きく変動が小さい列は、切片に対する射影後の相対残差が小さくなる
        // （約`sd/|mean|`）が、1e-7よりは大きいので残る。丸め誤差だけ違う複製は落ちる。
        let ones = [1.0; 10];
        let year: Vec<f64> = (0..10).map(|i| 2000.0 + f64::from(i)).collect();
        let jittered: Vec<f64> = year.iter().map(|v| v * (1.0 + 1.0e-15)).collect();
        assert_eq!(
            independent_columns_in_order(&[&ones, &year, &jittered], COLLINEARITY_TOLERANCE),
            vec![true, true, false]
        );
        // 変動が平均の1e-8倍しかない列は、非中心化ノルムに対する相対値で従属とみなされる。
        let almost_constant: Vec<f64> = (0..10).map(|i| 1.0e9 + f64::from(i)).collect();
        assert_eq!(
            independent_columns_in_order(&[&ones, &almost_constant], COLLINEARITY_TOLERANCE),
            vec![true, false]
        );
    }

    #[test]
    fn independent_columns_in_order_treats_zero_and_non_finite_columns_as_dependent() {
        let ones = [1.0; 3];
        let zeros = [0.0; 3];
        let nan = [1.0, f64::NAN, 2.0];
        assert_eq!(
            independent_columns_in_order(&[&ones, &zeros, &nan], COLLINEARITY_TOLERANCE),
            vec![true, false, false]
        );
        assert!(independent_columns_in_order(&[], COLLINEARITY_TOLERANCE).is_empty());
    }

    /// 乱数（決定的）の設計行列と`y`。
    fn pseudo_random_design(n: usize, k: usize, seed: u64) -> (Mat<f64>, Mat<f64>) {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let x = Mat::from_fn(n, k, |_, _| next());
        let y = Mat::from_fn(n, 1, |_, _| next());
        (x, y)
    }

    #[test]
    fn col_piv_qr_in_place_lstsq_matches_solve_lstsq_of_the_checked_decomposition() {
        use faer::prelude::SolveLstsq;
        for &(n, k, seed) in &[
            (40, 1, 1),
            (40, 5, 2),
            (300, 6, 3),
            (1000, 12, 4),
            (7, 7, 5),
        ] {
            let (x, y) = pseudo_random_design(n, k, seed);
            let expected = checked_col_piv_qr(&x).unwrap().solve_lstsq(&y);
            let actual = col_piv_qr_in_place_lstsq(x.clone(), &y).unwrap();
            assert_eq!((actual.nrows(), actual.ncols()), (k, 1));
            for j in 0..k {
                assert!(
                    (actual.get(j, 0) - expected.get(j, 0)).abs()
                        <= 1e-12 * (1.0 + expected.get(j, 0).abs()),
                    "n={n} k={k} j={j}: {} vs {}",
                    actual.get(j, 0),
                    expected.get(j, 0)
                );
            }
        }
    }

    #[test]
    fn col_piv_qr_in_place_lstsq_rejects_like_checked_col_piv_qr() {
        let y = Mat::from_fn(8, 1, |i, _| i as f64);
        let cases: Vec<(&str, Mat<f64>)> = vec![
            (
                "duplicate column",
                Mat::from_fn(8, 3, |i, j| {
                    if j == 2 {
                        (i % 3) as f64
                    } else {
                        [1.0, (i % 3) as f64][j]
                    }
                }),
            ),
            ("all zeros", Mat::<f64>::zeros(8, 2)),
            (
                "fewer rows than columns",
                Mat::from_fn(2, 3, |i, j| (i + j) as f64),
            ),
        ];
        for (name, x) in cases {
            assert_eq!(
                checked_col_piv_qr(&x).err(),
                Some(RankDeficient::Columns),
                "{name}: precondition"
            );
            let y = if x.nrows() == y.nrows() {
                y.clone()
            } else {
                Mat::from_fn(x.nrows(), 1, |i, _| i as f64)
            };
            assert_eq!(
                col_piv_qr_in_place_lstsq(x, &y).unwrap_err(),
                RankDeficient::Columns,
                "{name}"
            );
        }
    }

    #[test]
    fn col_piv_qr_in_place_lstsq_accepts_matrix_without_columns() {
        let beta =
            col_piv_qr_in_place_lstsq(Mat::<f64>::zeros(5, 0), &Mat::<f64>::zeros(5, 1)).unwrap();
        assert_eq!((beta.nrows(), beta.ncols()), (0, 1));
    }

    #[test]
    fn checked_col_piv_qr_returns_qr_for_full_rank_matrix() {
        let a = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
        assert!(checked_col_piv_qr(&a).is_ok());
    }

    #[test]
    fn checked_col_piv_qr_rejects_perfectly_collinear_columns() {
        let a = Mat::from_fn(4, 2, |i, j| (i as f64 + 1.0) * (j as f64 + 1.0));
        assert_eq!(checked_col_piv_qr(&a).unwrap_err(), RankDeficient::Columns);
    }

    #[test]
    fn checked_col_piv_qr_detects_nan_diagonal_from_all_zero_matrix() {
        // 全ゼロ行列のcol_piv_qrは列選択時の0除算によりRの対角成分がNaNになりうる
        // （faer 0.24.4で実機確認済み）。`diag <= threshold`のみだとNaNとの比較は
        // 常にfalseになりすり抜けてしまうため、`diag.is_nan()`の明示チェックが必要。
        let zeros = Mat::<f64>::zeros(4, 2);
        let diag = (*zeros.col_piv_qr().thin_R().get(0, 0)).abs();
        assert!(diag.is_nan(), "precondition: expected R diagonal to be NaN");

        assert_eq!(
            checked_col_piv_qr(&zeros).unwrap_err(),
            RankDeficient::Columns
        );
    }

    #[test]
    fn checked_col_piv_qr_accepts_matrix_without_columns() {
        // 固定効果のみのモデル（`x=[]`）のwithin変換後の設計行列は0列になる。
        let a = Mat::<f64>::zeros(4, 0);
        assert!(checked_col_piv_qr(&a).is_ok());
    }

    #[test]
    fn checked_col_piv_qr_rejects_matrix_with_fewer_rows_than_columns() {
        let a = Mat::from_fn(2, 3, |i, j| (i * 3 + j) as f64 + 1.0);
        assert_eq!(checked_col_piv_qr(&a).unwrap_err(), RankDeficient::Columns);
        // 3列目は前の2列の線形結合（`2·c1 - c0`）なので、3列すべてが従属に関わる。
        assert_eq!(collinear_columns(&a), vec![0, 1, 2]);
    }

    fn matrix_from_columns(columns: &[Vec<f64>]) -> Mat<f64> {
        Mat::from_fn(columns[0].len(), columns.len(), |i, j| columns[j][i])
    }

    #[test]
    fn collinear_columns_reports_the_later_duplicate_with_the_column_it_copies() {
        let ones = vec![1.0; 5];
        let x = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let a = matrix_from_columns(&[ones, x.clone(), x]);
        assert_eq!(collinear_columns(&a), vec![1, 2]);
    }

    #[test]
    fn collinear_columns_reports_a_combination_with_only_the_columns_it_involves() {
        let ones = vec![1.0; 6];
        let x = vec![1.0, 4.0, 2.0, 8.0, 5.0, 3.0];
        let z = vec![3.0, -1.0, 0.5, 2.0, 7.0, 4.0];
        let unrelated = vec![2.0, 9.0, 1.0, 6.0, 3.0, 5.5];
        let combo: Vec<f64> = (0..6).map(|i| 2.0 * x[i] - 3.0 * z[i]).collect();
        // 従属に関わらない列（`unrelated`）は、従属の列より前にあっても報告に含まれない。
        let a = matrix_from_columns(&[ones, unrelated, x, z, combo]);
        assert_eq!(collinear_columns(&a), vec![2, 3, 4]);
    }

    #[test]
    fn collinear_columns_includes_the_intercept_for_the_dummy_variable_trap() {
        let ones = vec![1.0; 6];
        let d1 = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let d2: Vec<f64> = d1.iter().map(|v| 1.0 - v).collect();
        let a = matrix_from_columns(&[ones, d1, d2]);
        assert_eq!(collinear_columns(&a), vec![0, 1, 2]);
    }

    #[test]
    fn collinear_columns_reports_only_the_first_of_several_dependencies() {
        let x1 = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let x3 = vec![3.0, -1.0, 0.5, 2.0, 7.0];
        let a = matrix_from_columns(&[x1.clone(), x1, x3.clone(), x3]);
        assert_eq!(collinear_columns(&a), vec![0, 1]);
    }

    #[test]
    fn collinear_columns_reports_a_zero_or_constant_pair_on_their_own() {
        let x = vec![1.0, 4.0, 2.0, 8.0];
        let zero = vec![0.0; 4];
        let a = matrix_from_columns(&[x.clone(), zero]);
        assert_eq!(collinear_columns(&a), vec![1]);
        // 定数列が2つ（切片と定数列）は、その2列。
        let b = matrix_from_columns(&[vec![1.0; 4], x, vec![3.0; 4]]);
        assert_eq!(collinear_columns(&b), vec![0, 2]);
    }

    #[test]
    fn collinear_columns_follows_the_design_order_not_the_order_of_the_pairs() {
        let x1 = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let x2 = vec![3.0, -1.0, 0.5, 2.0, 7.0];
        let x3 = vec![2.0, 9.0, 1.0, 6.0, 3.0];
        // 先に完結するのは2列目と3列目の組（1列目の複製は最後）。
        let a = matrix_from_columns(&[x1.clone(), x2.clone(), x2.clone(), x1.clone()]);
        assert_eq!(collinear_columns(&a), vec![1, 2]);
        // 複製元が後ろにあっても、報告は設計の並び順。
        let b = matrix_from_columns(&[x1.clone(), x1.clone()]);
        assert_eq!(collinear_columns(&b), vec![0, 1]);
        // 従属の列の間に無関係な列が挟まっても含まれない。
        let c = matrix_from_columns(&[x1.clone(), x3, x1]);
        assert_eq!(collinear_columns(&c), vec![0, 2]);
    }

    #[test]
    fn collinear_columns_reports_the_dependent_column_with_the_earlier_columns_it_is_made_of() {
        let x1 = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let x2 = vec![3.0, -1.0, 0.5, 2.0, 7.0];
        let combo: Vec<f64> = (0..5).map(|i| 2.0 * x1[i] - 3.0 * x2[i]).collect();
        // 従属の列が先頭側にあっても、「前の列で表せる最初の列」は`x2`。
        let a = matrix_from_columns(&[combo, x1, x2]);
        assert_eq!(collinear_columns(&a), vec![0, 1, 2]);
    }

    #[test]
    fn collinear_columns_leaves_out_columns_whose_contribution_is_negligible() {
        let x1 = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let x2 = vec![3.0, -1.0, 0.5, 2.0, 7.0];
        // `mix`は相対1e-7より小さい寄与しか`x2`を含まない（実質`x1`の複製）。
        let mix: Vec<f64> = (0..5).map(|i| x1[i] + 1e-12 * x2[i]).collect();
        let a = matrix_from_columns(&[x1, x2, mix]);
        assert_eq!(collinear_columns(&a), vec![0, 2]);
    }

    #[test]
    fn collinear_columns_reports_a_non_finite_column_on_its_own() {
        let x = vec![1.0, 4.0, 2.0, 8.0];
        let nan = vec![1.0, f64::NAN, 2.0, 3.0];
        let inf = vec![1.0, f64::INFINITY, 2.0, 3.0];
        let a = matrix_from_columns(&[x.clone(), nan]);
        assert_eq!(collinear_columns(&a), vec![1]);
        let b = matrix_from_columns(&[inf, x]);
        assert_eq!(collinear_columns(&b), vec![0]);
    }

    #[test]
    fn collinear_columns_falls_back_to_the_columns_flagged_by_the_pivoted_qr() {
        // 列ごとのスケールに対して不変な順序つき探索は全列を独立と見るが、列ピボットQRは極端に
        // 小さい列（他の列の`ε`倍より小さい）を落とす。その列（中ほどにある）だけを報告する。
        let x = vec![1.0, 4.0, 2.0, 8.0, 5.0];
        let tiny = vec![1e-20, -3e-20, 2e-20, 5e-20, -1e-20];
        let z = vec![3.0, -1.0, 0.5, 2.0, 7.0];
        let a = matrix_from_columns(&[x, tiny, z]);
        assert_eq!(collinear_columns(&a), vec![1]);
    }

    #[test]
    fn collinear_columns_is_never_empty_even_for_full_rank_input() {
        // 呼び出し側の契約では特異な行列だけを渡すが、診断が空を返して本来のエラーの説明を
        // 失わないよう、全列にフォールバックする。
        let a = matrix_from_columns(&[vec![1.0, 2.0, 3.0], vec![0.5, -1.0, 4.0]]);
        assert_eq!(collinear_columns(&a), vec![0, 1]);
    }

    #[test]
    fn ensure_well_conditioned_symmetric_matrix_accepts_well_conditioned_matrix() {
        let v = Mat::from_fn(2, 2, |i, j| if i == j { [2.0, 5.0][i] } else { 0.0 });
        assert!(ensure_well_conditioned_symmetric_matrix(&v, 2, MatrixKind::Hessian).is_ok());
    }

    #[test]
    fn ensure_well_conditioned_symmetric_matrix_rejects_exactly_singular_matrix() {
        let v = Mat::<f64>::zeros(2, 2);
        let result = ensure_well_conditioned_symmetric_matrix(&v, 2, MatrixKind::Hessian);
        assert!(matches!(
            result,
            Err(CommonError::NearSingularMatrix { .. })
        ));
    }

    #[test]
    fn ensure_well_conditioned_symmetric_matrix_rejects_extreme_scale_difference() {
        // スケール比1e6/1e-3相当の対角行列。非ピボットCholeskyのL因子対角成分では
        // 検出できないケース（OLSのwald_f_testで実測確認済み）だが、
        // 固有値ベースの判定なら検出できるはず。
        let v = Mat::from_fn(2, 2, |i, j| if i == j { [1e12, 1e-6][i] } else { 0.0 });
        let result = ensure_well_conditioned_symmetric_matrix(&v, 2, MatrixKind::Hessian);
        assert!(matches!(
            result,
            Err(CommonError::NearSingularMatrix { .. })
        ));
    }

    /// 返す判定が、ランク（`checked_col_piv_qr`）・張る空間と一致する。
    mod proptests {
        use super::*;
        use crate::shared::least_squares::least_squares;
        use crate::shared::test_timeout::proptest_config;
        use proptest::collection;
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(proptest_config(64))]

            /// 独立な列の後ろに、それらの線形結合の列を置いた入力で、結合の列だけが落ち、残した列は
            /// フルランクで、落とした列は残した列の張る空間にある。
            #[test]
            fn flags_match_the_rank_and_the_span(
                n_rows in 8..=14usize,
                base in collection::vec(collection::vec(-5.0f64..5.0, 14), 2..=4),
                coefficients in collection::vec(-3.0f64..3.0, 4),
            ) {
                let k = base.len();
                let base: Vec<Vec<f64>> = base.iter().map(|c| c[..n_rows].to_vec()).collect();
                let combo: Vec<f64> = (0..n_rows)
                    .map(|i| (0..k).map(|j| coefficients[j] * base[j][i]).sum())
                    .collect();
                prop_assume!(combo.iter().any(|v| v.abs() > 1.0e-3));
                let mut columns: Vec<Vec<f64>> = base.clone();
                columns.push(combo);
                let slices: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
                let flags = independent_columns_in_order(&slices, COLLINEARITY_TOLERANCE);
                prop_assert_eq!(flags.len(), k + 1);
                prop_assert!(flags[..k].iter().all(|&f| f), "base columns kept: {:?}", flags);
                prop_assert!(!flags[k], "combination dropped: {:?}", flags);

                let kept = Mat::from_fn(n_rows, k, |i, j| base[j][i]);
                prop_assert!(checked_col_piv_qr(&kept).is_ok());
                let target = Mat::from_fn(n_rows, 1, |i, _| columns[k][i]);
                let fit = least_squares(&kept, &target).unwrap();
                let residual_norm = (0..n_rows)
                    .map(|i| fit.residuals.get(i, 0).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let norm = columns[k].iter().map(|v| v * v).sum::<f64>().sqrt();
                prop_assert!(residual_norm <= 1.0e-8 * norm);
            }
        }
    }
}
