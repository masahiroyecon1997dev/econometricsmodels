//! Logit/Probitと順序モデル（OrderedLogit/OrderedProbit）の完全分離・準完全分離（(quasi-)complete separation）の検出。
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
//! このファイルは分離チェックの入口（`SeparationVerdict`・`verify_no_separation`とそのソルバー注入版・
//! `verify_no_ordered_separation`・両者が共有する`raise_on_non_convergence`の扱い）だけを持つ。
//! LPの判定と行の生成は子モジュールに置き、テストは各ロジックと同じファイルの`mod tests`に置く。
//!
//! - `lp.rs`: 制約生成によるLPの判定（`detect_separation`・行から判定する`detect_separation_in_rows`・閾値）
//! - `rows.rs`: LPが行に求める操作（`SeparationRows`）と、2値モデルの符号付きの行（`SignedRows`）
//! - `censored.rs`: Tobitの行（`CensoredRows`）。条件の導出はそのモジュールdoc
//! - `ordered.rs`: 順序モデルの行（`OrderedRows`）。条件の導出はそのモジュールdoc
//! - `test_support.rs`: 複数ファイルのテストが共有するフィクスチャ（`#[cfg(test)]`）

use faer::Mat;

use crate::nonlinear::common::{ColumnScale, MleError};
use crate::shared::linear_program::{DenseSimplex, LinearProgramSolver};

mod censored;
mod lp;
mod ordered;
mod rows;
#[cfg(test)]
mod test_support;

use censored::CensoredRows;
use lp::{detect_separation, detect_separation_in_rows};
use ordered::OrderedRows;

/// 分離の有無。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeparationVerdict {
    NotSeparated,
    Separated,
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
/// `x`は標準化前の設計行列で、`scale`・`y`は`fit()`が最適化に使ったもの。ここでは列を標準偏差で
/// 割るだけの行を使い（`fit()`の標準化が切片ありで平均も引くのとは別。切片込みの再パラメータ化は
/// 分離の有無を変えず、LPの閾値の較正もこの行に対するもの）、標準化後の行列を複製せず`x`と
/// `scale`から行を都度計算する。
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
    apply_raise_policy(
        detect_separation_in_rows(&rows, &DenseSimplex),
        MleError::SeparationDetected,
        raise_on_non_convergence,
    )
}

/// Tobitの分離チェック。他と違い、**最適化の前**に呼ぶ（判定は推定値に依らない）。分離していれば
/// 最適化が収束しない（`bfgs`・`lbfgs`は原因の分からない`NonConvergence`）か、`newton`が有限でない
/// 推定値で収束と誤報告するため、先に原因を知らせる。戻り値は「分離が無いと確認できた」で、
/// `false`なら`fit()`は最適化の結果によらず`converged=false`にする。分離を検出したとき
/// `raise_on_non_convergence=true`なら[`MleError::CensoringSeparationDetected`]、判定が数値的に
/// 完了しなかったときは`SeparationCheckFailed`（[`verify_no_separation`]と同じ方針）。
///
/// `x`は標準化前の設計行列、`scale`は`fit()`の`x`の列のスケール。`lower`・`upper`は元のスケールの
/// 打ち切り境界で、`y`と同じスケール。前提は`censored.rs`のモジュールdoc。
pub(crate) fn verify_no_censoring_separation(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    raise_on_non_convergence: bool,
) -> Result<bool, MleError> {
    verify_censoring_with_solver(
        x,
        scale,
        y,
        lower,
        upper,
        raise_on_non_convergence,
        &DenseSimplex,
    )
}

/// [`verify_no_censoring_separation`]のLPソルバーを注入できる版（LP失敗時の方針をテストするため）。
fn verify_censoring_with_solver<S: LinearProgramSolver>(
    x: &Mat<f64>,
    scale: &ColumnScale,
    y: &Mat<f64>,
    lower: Option<f64>,
    upper: Option<f64>,
    raise_on_non_convergence: bool,
    solver: &S,
) -> Result<bool, MleError> {
    let rows = CensoredRows::new(x, scale, y, lower, upper);
    apply_raise_policy(
        detect_separation_in_rows(&rows, solver),
        MleError::CensoringSeparationDetected,
        raise_on_non_convergence,
    )
}

/// 分離の判定結果を、`raise_on_non_convergence`に従ってチェック後の`converged`かエラーにする。
fn apply_raise_policy(
    verdict: Result<SeparationVerdict, MleError>,
    on_separated: MleError,
    raise_on_non_convergence: bool,
) -> Result<bool, MleError> {
    match verdict {
        Ok(SeparationVerdict::NotSeparated) => Ok(true),
        Ok(SeparationVerdict::Separated) if raise_on_non_convergence => Err(on_separated),
        Ok(SeparationVerdict::Separated) => Ok(false),
        Err(e) if raise_on_non_convergence => Err(e),
        Err(_) => Ok(false),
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
        verify_no_censoring_separation(x, &scale, y, Some(0.0), Some(1.0), raise)
    }

    #[test]
    fn verify_no_censoring_separation_flags_a_dummy_that_is_on_only_among_left_censored_rows() {
        // d=1は下限に打ち切られた行の一部だけ。`θ_d<0`の方向で下限の項が増え続ける。
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        assert_eq!(
            check_censoring(&x, &y, true),
            Err(MleError::CensoringSeparationDetected)
        );
        assert_eq!(check_censoring(&x, &y, false), Ok(false));
    }

    #[test]
    fn verify_no_censoring_separation_flags_a_dummy_that_is_on_only_among_right_censored_rows() {
        let kind = |i: usize| if i.is_multiple_of(3) { 'u' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        assert_eq!(
            check_censoring(&x, &y, true),
            Err(MleError::CensoringSeparationDetected)
        );
    }

    #[test]
    fn verify_no_censoring_separation_respects_the_sign_of_each_censoring_side() {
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
    fn verify_no_censoring_separation_does_not_flag_a_dummy_that_is_on_among_uncensored_rows() {
        // dが内部の観測にもあると、非打ち切りの等式が`θ_d=0`を強いる。
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6) || i % 6 == 1, &kind);
        assert_eq!(check_censoring(&x, &y, true), Ok(true));
    }

    #[test]
    fn verify_no_censoring_separation_flags_a_dummy_on_uncensored_rows_only_when_it_is_exactly_absent()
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
    fn verify_no_censoring_separation_follows_the_raise_policy_when_the_check_cannot_be_completed()
    {
        let kind = |i: usize| if i.is_multiple_of(3) { 'l' } else { 'm' };
        let (x, y) = censored_data(90, &|i| i.is_multiple_of(6), &kind);
        let (_, scale) = standardize_columns(&x, true);
        let check = |raise: bool| {
            verify_censoring_with_solver(
                &x,
                &scale,
                &y,
                Some(0.0),
                Some(1.0),
                raise,
                &FailingSolver,
            )
        };
        assert!(matches!(
            check(true),
            Err(MleError::SeparationCheckFailed { .. })
        ));
        assert_eq!(check(false), Ok(false));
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
        verify_no_censoring_separation(x, &scale, y, Some(0.0), None, true)
    }

    #[test]
    fn verify_no_censoring_separation_handles_many_regressors_and_outliers() {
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
}
