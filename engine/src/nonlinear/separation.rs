//! 離散選択モデル（Logit/Probit・順序モデル・多項ロジット）の完全分離・準完全分離（(quasi-)complete separation）の検出。
//!
//! ある`θ`について全観測で`zᵢ'θ ≥ 0`（`zᵢ = (2yᵢ-1)xᵢ`）かつどれかが厳密に正になるなら、
//! `θ`の方向へ係数を大きくするほど対数尤度が増え続けるため、有限の最尤推定量は存在しない
//! （Albert & Anderson 1984）。この判定は閾値を持たない厳密な条件で、次の線形計画（LP）に
//! 帰着する。
//!
//! ```text
//! maximize  Σᵢ uᵢ'θ     s.t.  uᵢ'θ ≥ 0 (全i),  |θⱼ| ≤ 1        （uᵢ = zᵢ/‖zᵢ‖）
//! ```
//!
//! 行を単位長にそろえるのは数値の尺度を一定にするため（正の定数倍は錐を変えない）。分離が
//! 無ければ許容解は原点だけで、解`θ`の最大マージン`maxᵢ uᵢ'θ`は0。分離があれば最適解は
//! 分離した観測のどれかに`O(1)`のマージンを持つ。判定は和ではなく最大マージンで行う
//! （和は`n`に比例して雑音が積もる）。
//!
//! 全観測を一度に制約に入れずに済むよう、**制約生成**で解く。等間隔に取った観測の行を最初の
//! 作業集合にしてLPを解き、解が違反した制約（最大`ROWS_ADDED_PER_ROUND`本/ラウンド（`lp.rs`））
//! だけを足して繰り返す。分離の無いデータは1ラウンドで終わることが多い。LPの解き方は
//! [`LinearProgramSolver`]で差し替えられる。
//!
//! **事前スクリーニング（収束点の係数方向や情報行列の固有ベクトル方向でほぼ全観測が正側か、
//! を先に調べてLPを省く案）は採らない**。分離方向が複数ある（錐の次元が2以上）と、情報行列の
//! 近零固有空間が多次元になり、最小固有ベクトルが錐の外を向くことがあり、構造的に取りこぼす
//! （3つのダミーが同時に準完全分離するデータで実測）。取りこぼしは「分離を無警告の成功として返す」
//! 検出漏れになるため、常にLPで確かめる。
//!
//! # ファイル構成
//!
//! このファイルは分離チェックの入口（`SeparationVerdict`・`SeparationCheck`・`verify_no_separation`と
//! そのソルバー注入版・`verify_no_ordered_separation`・`verify_no_multinomial_separation`・Tobit・
//! Heckmanの最適化前の判定・これらが共有する`raise_on_non_convergence`の扱い）だけを持つ。
//! LPの判定と行の生成は子モジュールに置き、テストは各ロジックと同じファイルの`mod tests`に置く。
//!
//! - `lp.rs`: 制約生成によるLPの判定（`detect_separation`・行から判定する`detect_separation_in_rows`・閾値）
//! - `rows.rs`: LPが行に求める操作（`SeparationRows`）と、2値モデルの符号付きの行（`SignedRows`）
//! - `censored.rs`: Tobitの行（`CensoredRows`）。条件の導出はそのモジュールdoc
//! - `ordered.rs`: 順序モデルの行（`OrderedRows`）。条件の導出はそのモジュールdoc
//! - `multinomial.rs`: 多項ロジットの行（`MultinomialRows`）。条件の導出はそのモジュールdoc
//! - `dual_simplex.rs`: 多項ロジットのLPを解く双対の単体法（`DualSimplex`。失敗したら`DenseSimplex`で
//!   解き直す）
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

use faer::Mat;

use crate::nonlinear::common::{ColumnScale, MleError};
use crate::shared::linear_program::{DenseSimplex, LinearProgramSolver};

mod censored;
mod dual_simplex;
mod exact_fit;
mod lp;
mod multinomial;
mod ordered;
mod rows;
#[cfg(test)]
pub(crate) mod test_support;

use censored::CensoredRows;
use exact_fit::ExactFitRows;
use lp::{
    detect_exact_fit, detect_multinomial_separation, detect_separation, detect_separation_in_rows,
};
use multinomial::MultinomialRows;
use ordered::OrderedRows;

/// 分離の有無。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeparationVerdict {
    NotSeparated,
    Separated,
}

/// [`apply_raise_policy`]後の分離（Tobitは`σ→0`の退化も）の確認の結果。`Absent`以外は
/// `raise_on_non_convergence=false`のときだけ返り、`fit()`は`converged=false`にする。
///
/// 続行した後の計算が失敗したとき、原因として分離を報告してよいのは`Detected`だけで、
/// `Incomplete`は確認できなかったことをそのまま報告する。
#[derive(Debug, PartialEq)]
pub(crate) enum SeparationCheck {
    /// 分離が無いと確認できた。
    Absent,
    /// 分離を検出した。
    Detected,
    /// 判定が数値的に完了しなかった。中身はそのエラー（`SeparationCheckFailed`）。
    Incomplete(MleError),
}

/// 収束後の分離チェックを行い、チェック後の`converged`を返す。`fit()`はこれを1回呼ぶだけでよい。
///
/// - `converged=false`（ソルバーが収束しなかった）ならチェックせずそのまま`false`を返す。
/// - 分離を検出したとき、`raise_on_non_convergence=true`なら[`MleError::SeparationDetected`]、
///   `false`なら`converged=false`を返す（結果は呼び出し側がそのまま組み立てる）。
/// - 判定そのものが数値的に完了しなかったとき（LPの失敗など、実測のデータでは起きていない）は、
///   分離が無いと確認できなかったので、`raise_on_non_convergence=true`ならそのエラー
///   （`SeparationCheckFailed`）を返し、`false`なら`converged=false`を返す。推定結果そのものは
///   得られているので、フラグの契約（「結果を`converged=false`で返す」）を保つ。
///
/// `x`は標準化前の設計行列で、`scale`・`y`は`fit()`が最適化に使ったもの。行は`fit()`と同じ標準化
/// （切片ありでは平均も引く。理由は`rows.rs`の`SignedRows`）をした`x`のもので、標準化後の行列を
/// 複製せず`x`と`scale`から都度計算する。
pub(crate) fn verify_no_separation(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    converged: bool,
    raise_on_non_convergence: bool,
) -> Result<bool, MleError> {
    verify_with_solver(
        x,
        scale,
        y,
        converged,
        raise_on_non_convergence,
        &DenseSimplex,
    )
}

/// [`verify_no_separation`]のLPソルバーを注入できる版（LP失敗時の方針をテストするため）。
fn verify_with_solver<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    converged: bool,
    raise_on_non_convergence: bool,
    solver: &S,
) -> Result<bool, MleError> {
    if !converged {
        return Ok(false);
    }
    let check = check_separation(x, scale, y, raise_on_non_convergence, solver)?;
    Ok(check == SeparationCheck::Absent)
}

/// [`verify_no_separation`]と同じ判定を、収束を待たずに行い、確認の結果を返す（Heckmanの最尤推定は
/// 最適化の前に呼び、分離を検出した場合と確認できなかった場合で後続のエラーを変える）。
pub(crate) fn check_separation<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    raise_on_non_convergence: bool,
    solver: &S,
) -> Result<SeparationCheck, MleError> {
    apply_raise_policy(
        detect_separation(x, scale, y, solver),
        MleError::SeparationDetected,
        raise_on_non_convergence,
    )
}

/// 順序モデルの収束後の分離チェック（[`verify_no_separation`]と同じ契約）。`x`は標準化前の
/// 説明変数（切片の列は無い）、`means`・`stds`は`x`の列の平均・標準偏差（正）、`categories`は`y`の
/// カテゴリのコード（連続、昇順）。行は中心化・標準化した`x`から都度計算する。**`fit()`が最適化で
/// 平均を引くかどうかによらず、`means`には列の平均を渡す**（LPの閾値の較正と、平均の大きい列での
/// 条件の良さのため。`ordered.rs`のモジュールdoc。前提もそこに書いてある）。
pub(crate) fn verify_no_ordered_separation(
    x: &Mat<f64>,
    means: &[f64],
    stds: &[f64],
    y: &Mat<f64>,
    categories: &[i64],
    converged: bool,
    raise_on_non_convergence: bool,
) -> Result<bool, MleError> {
    if !converged {
        return Ok(false);
    }
    let rows = OrderedRows::new(x, means, stds, y, categories);
    let check = apply_raise_policy(
        detect_separation_in_rows(&rows, &DenseSimplex),
        MleError::SeparationDetected,
        raise_on_non_convergence,
    )?;
    Ok(check == SeparationCheck::Absent)
}

/// 多項ロジットの収束後の分離チェック（[`verify_no_separation`]と同じ契約）。`x`は標準化前の
/// 設計行列、`scale`は`fit()`が最適化に使ったもの（切片ありは平均も引く）、`outcome`は観測ごとの
/// カテゴリ（方程式の番号。基準は`n_equations`）。前提は`multinomial.rs`のモジュールdoc。
pub(crate) fn verify_no_multinomial_separation(
    x: &Mat<f64>,
    scale: &ColumnScale,
    outcome: &[usize],
    n_equations: usize,
    converged: bool,
    raise_on_non_convergence: bool,
) -> Result<bool, MleError> {
    if !converged {
        return Ok(false);
    }
    let rows = MultinomialRows::new(x, scale.means(), scale.stds(), outcome, n_equations);
    let check = apply_raise_policy(
        detect_multinomial_separation(&rows),
        MleError::SeparationDetected,
        raise_on_non_convergence,
    )?;
    Ok(check == SeparationCheck::Absent)
}

/// Tobitの分離チェック。他と違い、**最適化の前**に呼ぶ（判定は推定値に依らない）。分離していれば
/// 最適化が収束しない（`bfgs`・`lbfgs`は原因の分からない`NonConvergence`）か、`newton`が有限でない
/// 推定値で収束と誤報告するため、先に原因を知らせる。戻り値が`Absent`でなければ`fit()`は最適化の
/// 結果によらず`converged=false`にする。分離を検出したとき`raise_on_non_convergence=true`なら
/// [`MleError::CensoringSeparationDetected`]、判定が数値的に完了しなかったときは
/// `SeparationCheckFailed`（[`verify_no_separation`]と同じ方針）。
///
/// `x`と`scale`は判定の行を作る列で、判定は列の線形変換で変わらない。`fit()`は、切片ありでは標準化前の
/// 設計行列と`x`の列のスケールを、切片なしでは直交座標の行と恒等変換を渡す（平均の大きい列があっても
/// 見逃さないため）。`lower`・`upper`は元のスケールの打ち切り境界で、`y`と同じスケール。前提は
/// `censored.rs`のモジュールdoc。
pub(crate) fn check_censoring_separation<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    raise_on_non_convergence: bool,
    solver: &S,
) -> Result<SeparationCheck, MleError> {
    let rows = CensoredRows::new(x, scale, y, lower, upper);
    apply_raise_policy(
        detect_separation_in_rows(&rows, solver),
        MleError::CensoringSeparationDetected,
        raise_on_non_convergence,
    )
}

/// Tobitの`σ→0`の退化（非打ち切りの観測を厳密に当てはめる係数があり、打ち切られた観測がそれと
/// 矛盾しない）の判定。[`check_censoring_separation`]と同じく最適化の前に呼ぶ。退化していれば
/// `raise_on_non_convergence=true`なら[`MleError::LikelihoodUnbounded`]、`false`なら`Detected`
/// （`fit()`が`converged=false`にする）。判定が数値的に完了しなかったときは分離と同じ方針。
///
/// `x`と`scale`は[`check_censoring_separation`]と同じ、判定の行を作る列。`y`・`lower`・`upper`は
/// 元のスケール（観測の分類用）、`y_std`・`lower_std`・`upper_std`は`fit()`のスケーリング後の値。
/// 前提は`exact_fit.rs`のモジュールdoc。
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_exact_fit_degeneracy<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    y_std: &Mat<f64>,
    lower_std: Option<f64>,
    upper_std: Option<f64>,
    raise_on_non_convergence: bool,
    solver: &S,
) -> Result<SeparationCheck, MleError> {
    let rows = ExactFitRows::new(x, scale, y, lower, upper, y_std, lower_std, upper_std);
    let verdict = detect_exact_fit(&rows, solver).map(|degenerate| {
        if degenerate {
            SeparationVerdict::Separated
        } else {
            SeparationVerdict::NotSeparated
        }
    });
    apply_raise_policy(
        verdict,
        MleError::LikelihoodUnbounded,
        raise_on_non_convergence,
    )
}

/// 分離の判定結果を、`raise_on_non_convergence`に従って確認の結果かエラーにする。
fn apply_raise_policy(
    verdict: Result<SeparationVerdict, MleError>,
    on_separated: MleError,
    raise_on_non_convergence: bool,
) -> Result<SeparationCheck, MleError> {
    match verdict {
        Ok(SeparationVerdict::NotSeparated) => Ok(SeparationCheck::Absent),
        Ok(SeparationVerdict::Separated) if raise_on_non_convergence => Err(on_separated),
        Ok(SeparationVerdict::Separated) => Ok(SeparationCheck::Detected),
        Err(e) if raise_on_non_convergence => Err(e),
        Err(e) => Ok(SeparationCheck::Incomplete(e)),
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;

    use super::*;

    use crate::nonlinear::common::standardize_columns;

    #[test]
    fn verify_no_separation_follows_raise_policy_when_the_check_cannot_be_completed() {
        let (x, y) = quasi_complete_dummy_data(60);
        let (_, scale) = standardize_columns(&x, true);
        // raise=true: 分離が無いと確認できなかったことを`SeparationCheckFailed`で知らせる。
        let err = verify_with_solver(&x, &scale, &y, true, true, &FailingSolver).unwrap_err();
        assert!(matches!(err, MleError::SeparationCheckFailed { .. }));
        // raise=false: 推定結果は返し、`converged=false`にする。
        assert!(!verify_with_solver(&x, &scale, &y, true, false, &FailingSolver).unwrap());
    }

    #[test]
    fn check_separation_tells_an_incomplete_check_from_separation() {
        let (x, y) = quasi_complete_dummy_data(60);
        let (_, scale) = standardize_columns(&x, true);
        let check = check_separation(&x, &scale, &y, false, &FailingSolver).unwrap();
        assert!(matches!(
            check,
            SeparationCheck::Incomplete(MleError::SeparationCheckFailed { .. })
        ));
        let check = check_separation(&x, &scale, &y, false, &DenseSimplex).unwrap();
        assert_eq!(check, SeparationCheck::Detected);
    }

    #[test]
    fn verify_no_separation_returns_false_without_checking_when_not_converged() {
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0]]);
        let y = response(&[0.0, 0.0, 1.0, 1.0]);
        let (_, scale) = standardize_columns(&x, true);
        assert!(!verify_no_separation(&x, &scale, &y, false, true).unwrap());
    }

    #[test]
    fn verify_no_separation_raises_or_clears_converged_on_separated_data() {
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0]]);
        let y = response(&[0.0, 0.0, 1.0, 1.0]);
        let (_, scale) = standardize_columns(&x, true);
        let err = verify_no_separation(&x, &scale, &y, true, true).unwrap_err();
        assert_eq!(err, MleError::SeparationDetected);
        assert!(!verify_no_separation(&x, &scale, &y, true, false).unwrap());
    }

    /// 切片と`x`と、`d`（指定した行で1）の設計行列と、下限0・上限1で打ち切った`y`。`y`の`kind`は
    /// 行ごとに`'l'`（下限）・`'u'`（上限）・`'m'`（内部）。
    fn censored_data(
        n: usize,
        dummy_rows: &dyn Fn(usize) -> bool,
        kind: &dyn Fn(usize) -> char,
    ) -> (Mat<f64>, Mat<f64>) {
        let x: Vec<f64> = (0..n)
            .map(|i| ((i * 37 % 101) as f64) / 50.0 - 1.0)
            .collect();
        let d: Vec<f64> = (0..n).map(|i| f64::from(dummy_rows(i))).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| match kind(i) {
                'l' => 0.0,
                'u' => 1.0,
                _ => 0.2 + 0.6 * ((i * 53 % 97) as f64) / 97.0,
            })
            .collect();
        (design(&[&x, &d]), response(&y))
    }

    fn check_censoring(x: &Mat<f64>, y: &Mat<f64>, raise: bool) -> Result<bool, MleError> {
        let (_, scale) = standardize_columns(x, true);
        check_censoring_separation(x, &scale, y, Some(0.0), Some(1.0), raise, &DenseSimplex)
            .map(|check| check == SeparationCheck::Absent)
    }

    #[test]
    fn check_censoring_separation_flags_a_dummy_that_is_on_only_among_left_censored_rows() {
        // d=1は下限に打ち切られた行の一部だけ。`θ_d<0`の方向で下限の項が増え続ける。
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        assert_eq!(
            check_censoring(&x, &y, true),
            Err(MleError::CensoringSeparationDetected)
        );
        assert_eq!(check_censoring(&x, &y, false), Ok(false));
    }

    /// 切片があれば列に定数を足しても同じモデルなので、平均の大きい列でも判定は変わらない。
    #[test]
    fn check_censoring_separation_is_unchanged_by_a_large_column_mean() {
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (separated_x, separated_y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6) || i % 6 == 1, &kind);
        // 列1は`x`（分離と無関係）、列2はダミー`d`（分離させる列）。
        let shifted = |x: &Mat<f64>, column: usize, offset: f64| {
            Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
                *x.get(i, j) + if j == column { offset } else { 0.0 }
            })
        };
        for offset in [1e4, 1e9] {
            for column in [1, 2] {
                assert_eq!(
                    check_censoring(&shifted(&separated_x, column, offset), &separated_y, true),
                    Err(MleError::CensoringSeparationDetected),
                    "column={column}, offset={offset}"
                );
                assert_eq!(
                    check_censoring(&shifted(&x, column, offset), &y, true),
                    Ok(true),
                    "column={column}, offset={offset}"
                );
            }
        }
    }

    #[test]
    fn check_censoring_separation_flags_a_dummy_that_is_on_only_among_right_censored_rows() {
        let kind = |i: usize| if i.is_multiple_of(3) { 'u' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        assert_eq!(
            check_censoring(&x, &y, true),
            Err(MleError::CensoringSeparationDetected)
        );
    }

    #[test]
    fn check_censoring_separation_respects_the_sign_of_each_censoring_side() {
        // d=1が下限と上限の両方に打ち切られた行にある。`θ_d`は下限側で負・上限側で正が要るので、
        // 同時には満たせず分離しない。
        let kind = |i: usize| match i % 4 {
            0 => 'l',
            1 => 'u',
            _ => 'm',
        };
        let (x, y) = censored_data(120, &|i| i % 4 < 2 && i % 8 < 2, &kind);
        assert_eq!(check_censoring(&x, &y, true), Ok(true));
    }

    #[test]
    fn check_censoring_separation_does_not_flag_a_dummy_that_is_on_among_uncensored_rows() {
        // dが内部の観測にもあると、非打ち切りの等式が`θ_d=0`を強いる。
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6) || i % 6 == 1, &kind);
        assert_eq!(check_censoring(&x, &y, true), Ok(true));
    }

    #[test]
    fn check_censoring_separation_flags_a_dummy_on_uncensored_rows_only_when_it_is_exactly_absent()
    {
        // dが左打ち切りの行の一部と、内部の行のうち`overlap_rows`行にもある。内部の行にあれば
        // `θ_d=0`が強いられ分離しない。内部の1行だけにある（近共線に近い）場合も分離しない。
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        for overlap_rows in [1_usize, 2, 5] {
            let mut seen = 0;
            let dummy = |i: usize| {
                if i.is_multiple_of(6) {
                    true
                } else if !i.is_multiple_of(3) && i % 6 == 1 && seen < overlap_rows {
                    seen += 1;
                    true
                } else {
                    false
                }
            };
            let flags: Vec<bool> = { (0..300).map(dummy).collect() };
            let (x, y) = censored_data(300, &|i| flags[i], &kind);
            assert_eq!(check_censoring(&x, &y, true), Ok(true), "{overlap_rows}");
        }
    }

    #[test]
    fn check_censoring_separation_follows_the_raise_policy_when_the_check_cannot_be_completed() {
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        let (_, scale) = standardize_columns(&x, true);
        let check = |raise: bool| {
            check_censoring_separation(&x, &scale, &y, Some(0.0), Some(1.0), raise, &FailingSolver)
        };
        assert!(matches!(
            check(true),
            Err(MleError::SeparationCheckFailed { .. })
        ));
        assert!(matches!(check(false), Ok(SeparationCheck::Incomplete(_))));
    }

    /// `k`個の連続の説明変数（列ごとに尺度が違い、`outliers`なら一部の行が`1e6`倍の外れ値）と、
    /// 下限の行の一部だけで1になるダミー（`with_dummy`のとき）を持つ、`n`行の下限0の打ち切りデータ。
    fn wide_censored_data(
        n: usize,
        k: usize,
        outliers: bool,
        with_dummy: bool,
    ) -> (Mat<f64>, Mat<f64>) {
        let mut rng = Lcg(17);
        let mut columns: Vec<Vec<f64>> = (0..k)
            .map(|j| {
                let scale = 10f64.powi((j % 5) as i32 - 2);
                (0..n)
                    .map(|i| {
                        let v = scale * rng.next_unit();
                        if outliers && i % 97 == 0 { v * 1e6 } else { v }
                    })
                    .collect()
            })
            .collect();
        let latent: Vec<f64> = (0..n)
            .map(|i| {
                0.2 + columns.iter().map(|c| c[i]).sum::<f64>().signum() * 0.1 + rng.next_unit()
            })
            .collect();
        let y: Vec<f64> = latent.iter().map(|v| v.max(0.0)).collect();
        if with_dummy {
            // 下限の行の一部だけ（内部の行には無い）。
            let mut count = 0;
            columns.push(
                y.iter()
                    .map(|&v| {
                        count += 1;
                        f64::from(v == 0.0 && count % 2 == 0)
                    })
                    .collect(),
            );
        }
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        (design(&refs), response(&y))
    }

    fn check_lower_only(x: &Mat<f64>, y: &Mat<f64>) -> Result<bool, MleError> {
        let (_, scale) = standardize_columns(x, true);
        check_censoring_separation(x, &scale, y, Some(0.0), None, true, &DenseSimplex)
            .map(|check| check == SeparationCheck::Absent)
    }

    #[test]
    fn check_censoring_separation_handles_many_regressors_and_outliers() {
        for (n, k, outliers) in [(2000, 30, false), (2000, 30, true), (400, 12, true)] {
            let (x, y) = wide_censored_data(n, k, outliers, false);
            assert!(y.col(0).iter().any(|&v| v == 0.0), "needs censored rows");
            assert_eq!(
                check_lower_only(&x, &y),
                Ok(true),
                "n={n} k={k} outliers={outliers}"
            );
            let (x, y) = wide_censored_data(n, k, outliers, true);
            assert_eq!(
                check_lower_only(&x, &y),
                Err(MleError::CensoringSeparationDetected),
                "dummy: n={n} k={k} outliers={outliers}"
            );
        }
    }

    #[test]
    fn verify_no_ordered_separation_follows_the_same_contract() {
        // カテゴリが`x`の順に並ぶ（分離）・カテゴリが重なる（分離なし）。
        let x = Mat::from_fn(6, 1, |i, _| [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0][i]);
        let (means, stds) = ([0.0], [1.0]);
        let separated = response(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        let overlapping = response(&[1.0, 2.0, 3.0, 1.0, 3.0, 2.0]);
        let check = |y: &Mat<f64>, converged: bool, raise: bool| {
            verify_no_ordered_separation(&x, &means, &stds, y, &[1, 2, 3], converged, raise)
        };
        assert_eq!(
            check(&separated, true, true),
            Err(MleError::SeparationDetected)
        );
        assert_eq!(check(&separated, true, false), Ok(false));
        assert_eq!(check(&separated, false, true), Ok(false));
        assert_eq!(check(&overlapping, true, true), Ok(true));
    }

    #[test]
    fn verify_no_separation_keeps_converged_for_normal_data() {
        let x = design(&[&[-2.0, -1.0, 1.0, 2.0, 0.5, -0.5]]);
        let y = response(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        let (_, scale) = standardize_columns(&x, true);
        assert!(verify_no_separation(&x, &scale, &y, true, true).unwrap());
    }
    /// 一方の説明変数`x`と`y`で、`check_exact_fit_degeneracy`を下限0（スケーリングなし）で呼ぶ。
    fn check_exact_fit(x: &Mat<f64>, y: &Mat<f64>, raise: bool) -> Result<bool, MleError> {
        let (_, scale) = standardize_columns(x, true);
        check_exact_fit_degeneracy(
            x,
            &scale,
            y,
            Some(0.0),
            None,
            y,
            Some(0.0),
            None,
            raise,
            &DenseSimplex,
        )
        .map(|check| check == SeparationCheck::Absent)
    }

    #[test]
    fn exact_fit_is_flagged_when_uncensored_rows_are_fitted_exactly_and_censored_rows_agree() {
        // 非打ち切り2件（切片+傾きで厳密に当てはまる: y=7-3x）、打ち切り2件はx'β=-2,-5<=0で矛盾しない。
        let x = design(&[&[1.0, 2.0, 3.0, 4.0]]);
        let y = response(&[4.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit(&x, &y, true),
            Err(MleError::LikelihoodUnbounded)
        );
        assert_eq!(check_exact_fit(&x, &y, false), Ok(false));
    }

    #[test]
    fn exact_fit_is_not_flagged_when_a_censored_row_contradicts_the_exact_fit() {
        // 厳密な当てはまりy=4-xはx=3で1>0となり、打ち切り（x'β<=0）と矛盾する。
        let x = design(&[&[1.0, 2.0, 3.0, 4.0]]);
        let y = response(&[3.0, 2.0, 0.0, 0.0]);
        assert_eq!(check_exact_fit(&x, &y, true), Ok(true));
    }

    #[test]
    fn exact_fit_is_not_flagged_when_uncensored_rows_exceed_the_rank_with_noise() {
        let x = design(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]);
        let y = response(&[3.0, 1.0, 2.5, 0.5, 0.0, 0.0]);
        assert_eq!(check_exact_fit(&x, &y, true), Ok(true));
    }

    #[test]
    fn exact_fit_is_flagged_for_noise_free_uncensored_rows_beyond_the_rank() {
        // 非打ち切り4件が厳密にy=9-2xの上にあり、打ち切り2件はx'β<=0。
        let x = design(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]);
        let y = response(&[7.0, 5.0, 3.0, 1.0, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit(&x, &y, true),
            Err(MleError::LikelihoodUnbounded)
        );
    }

    #[test]
    fn exact_fit_follows_the_raise_policy_when_the_check_cannot_be_completed() {
        let x = design(&[&[1.0, 2.0, 3.0, 4.0]]);
        let y = response(&[4.0, 1.0, 0.0, 0.0]);
        let (_, scale) = standardize_columns(&x, true);
        let check = |raise: bool| {
            check_exact_fit_degeneracy(
                &x,
                &scale,
                &y,
                Some(0.0),
                None,
                &y,
                Some(0.0),
                None,
                raise,
                &FailingSolver,
            )
        };
        assert!(matches!(
            check(true),
            Err(MleError::SeparationCheckFailed { .. })
        ));
        assert!(matches!(check(false), Ok(SeparationCheck::Incomplete(_))));
    }
    /// `check_exact_fit`の一般形（境界・切片の有無を指定。`y`はスケーリング済みとして`y_std`にも渡す）。
    fn check_exact_fit_with(
        x: &Mat<f64>,
        y: &Mat<f64>,
        lower: Option<f64>,
        upper: Option<f64>,
        has_intercept: bool,
    ) -> Result<bool, MleError> {
        let (_, scale) = standardize_columns(x, has_intercept);
        check_exact_fit_degeneracy(
            x,
            &scale,
            y,
            lower,
            upper,
            y,
            lower,
            upper,
            true,
            &DenseSimplex,
        )
        .map(|check| check == SeparationCheck::Absent)
    }

    const UNBOUNDED: Result<bool, MleError> = Err(MleError::LikelihoodUnbounded);

    #[test]
    fn exact_fit_with_an_upper_bound_only() {
        // y=-(7-3x)を上限0で右打ち切り: 非打ち切りy=(-4,-1)は-y=7-3xの上、x=3,4は`x'β>=0`で矛盾しない。
        let x = design(&[&[1.0, 2.0, 3.0, 4.0]]);
        let y = response(&[-4.0, -1.0, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit_with(&x, &y, None, Some(0.0), true),
            UNBOUNDED
        );
        // 厳密な当てはめy=-(4-x)はx=3で-1<0となり、上限0に打ち切られた観測と矛盾する。
        let y = response(&[-3.0, -2.0, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit_with(&x, &y, None, Some(0.0), true),
            Ok(true)
        );
    }

    #[test]
    fn exact_fit_with_both_bounds() {
        // 非打ち切り(x=2,3)はy=2.5-0.5xの上。下限0に打ち切られたx=6（当てはめ値-0.5）と、上限2に
        // 打ち切られたx=0（当てはめ値2.5）は矛盾しない。
        let x = design(&[&[0.0, 2.0, 3.0, 6.0]]);
        let y = response(&[2.0, 1.5, 1.0, 0.0]);
        assert_eq!(
            check_exact_fit_with(&x, &y, Some(0.0), Some(2.0), true),
            UNBOUNDED
        );
        // 上限に打ち切られた観測をx=3.5（当てはめ値0.75<2）に動かすと矛盾する。
        let x = design(&[&[3.5, 2.0, 3.0, 6.0]]);
        assert_eq!(
            check_exact_fit_with(&x, &y, Some(0.0), Some(2.0), true),
            Ok(true)
        );
    }

    #[test]
    fn exact_fit_is_invariant_to_a_large_offset_of_y_and_a_nonzero_lower_bound() {
        // 下限`off`、非打ち切りy=off+3, off+1（y=off+5-2x）、打ち切り行（x=3,4）は当てはめ値<=off。
        for off in [0.0, 1.0e3, 1.0e5, 1.0e9] {
            let x = design(&[&[1.0, 2.0, 3.0, 4.0]]);
            let y = response(&[off + 3.0, off + 1.0, off, off]);
            assert_eq!(
                check_exact_fit_with(&x, &y, Some(off), None, true),
                UNBOUNDED,
                "offset {off}"
            );
            // 当てはめ(y=off+4-x)はx=3でoff+1>offとなり、打ち切りと矛盾する。
            let y = response(&[off + 3.0, off + 2.0, off, off]);
            assert_eq!(
                check_exact_fit_with(&x, &y, Some(off), None, true),
                Ok(true),
                "offset {off}"
            );
        }
    }

    #[test]
    fn exact_fit_without_an_intercept() {
        let x = Mat::from_fn(4, 1, |i, _| [-1.0, -2.0, 3.0, 4.0][i]);
        // y=-x（β=-1）は非打ち切り2件を厳密に当てはめ、x=3,4で-3,-4<=0で矛盾しない。
        let y = response(&[1.0, 2.0, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit_with(&x, &y, Some(0.0), None, false),
            UNBOUNDED
        );
        // 2件が同じ直線の上にない（切片なしの1係数では当てはまらない）。
        let y = response(&[1.0, 2.5, 0.0, 0.0]);
        assert_eq!(
            check_exact_fit_with(&x, &y, Some(0.0), None, false),
            Ok(true)
        );
    }

    #[test]
    fn exact_fit_threshold_separates_noise_free_from_noisy_data() {
        // 非打ち切り4件がy=9-2x（x=1..4）の上にあり、1件だけeps動かす。x=5,6は`x'β<=0`で矛盾しない。
        let x = design(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]);
        let flagged = |eps: f64| {
            let y = response(&[7.0, 5.0, 3.0, 1.0 + eps, 0.0, 0.0]);
            check_exact_fit_with(&x, &y, Some(0.0), None, true) == UNBOUNDED
        };
        assert!(flagged(0.0));
        for eps in [1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5] {
            assert!(!flagged(eps), "eps={eps}");
        }
    }
}
