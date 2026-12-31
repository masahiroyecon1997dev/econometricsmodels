//! 設計行列のランクチェック（列ピボットQR）と、OLSによる初期値。

use faer::Mat;

use super::error::MleError;
use super::standardize::CenteredScale;
use crate::shared::linear_algebra::{
    RankDeficient, col_piv_qr_in_place_lstsq, collinear_columns, column_names,
};

/// 標準化空間での線形確率モデル（LPM）最小二乗解を、リンク関数のIRLS 1ステップ相当の
/// スケール補正を施してNewton/準Newton法の初期値（warm start）に変換する。Logit/Probitが
/// `fit()`冒頭で共有する（Tobitは`β`がOLSと同一スケールでスケール補正が不要で、直交座標の初期値を使う）。
///
/// ## 数式（nullモデル `p≡p̄` を起点にしたIRLSの1反復目）
///
/// `p̄ = ȳ`（標本平均）、`w`＝リンクのIRLS重み（logit: `p̄(1-p̄)`、probit: `φ(Φ⁻¹(p̄))`）、
/// `η₀`＝`p̄`でのリンク値（logit: `ln(p̄/(1-p̄))`、probit: `Φ⁻¹(p̄)`）とすると、nullモデルを
/// 起点にしたIRLSの1反復目の解は
/// `β⁽¹⁾ = b_lpm / w + (η₀ - p̄/w)·e₀`（`b_lpm`はLPM最小二乗解、`e₀`は切片成分の
/// 単位ベクトル）に整理できる（設計行列`X`が切片列を含むとき`(X'X)⁻¹X'𝟙 = e₀`・
/// `(X'X)⁻¹X'(y - p̄𝟙) = b_lpm - p̄e₀`を使う）。実装は全成分を`1/w`倍し、切片成分にのみ
/// `η₀ - p̄/w`を加える。切片なしモデルでは切片補正項を落とし`b_lpm/w`のみとする
/// （吸収先の切片列が無く上の整理が成り立たないため、素の`1/w`スケーリングに留める）。
///
/// `p̄`が0または1の近傍（全観測で`y`が同一＝完全分離）では`w→0`で補正が発散するため、
/// 補正を行わず素のLPM解を返す（分離の検出は`run_solver`の事後チェック・`NonConvergence`に
/// 委ねる。`tobit::coordinates`の初期値が完全当てはまりで`σ=1`にフォールバックするのと
/// 同じ発想）。
///
/// `link_terms`は`p̄`を受け取り`(w, η₀)`を返すクロージャ（Logit/Probitでリンクが
/// 異なるためクロージャで受ける、`predict_from_link`と同じ方針）。
///
/// # ランクチェックとメモリ
/// 標準化済みの設計行列`x_std`を**受け取って、複製せずその場で**列ピボットQR分解し、ランク落ちが
/// 無いことの確認と最小二乗解（`linear_algebra::col_piv_qr_in_place_lstsq`）を一度に行う。
/// 特異性判定は`linear_algebra::checked_col_piv_qr`と同じ（`R`の対角の相対閾値・NaN）。複製を
/// 作ると、最適化に使い続ける`x_std`と同じ大きさの行列が、初期値のためだけに同時に生きる。
/// 呼び出し側は`x_std`を壊されるので、必要なら標準化し直す（`standardize_columns`は元の`x`から
/// 作るだけで、安価）。
///
/// **共線な列は標準化前の`x`で特定する**: 切片ありの標準化は非切片列の平均を引くので、標準化後の
/// 行列では切片との共線性（定数列・ダミー変数の罠）が切片を含まない形に見えてしまう。利用者に
/// 報告するのは元の設計の列なので、判定は`x_std`、列の特定は`x`で行う（`x`と`x_std`は同じ列名
/// `names`を共有する）。Newton法が一度も反復していない段階での検出のため、エラーは`SingularHessian`
/// （最適化中・収束後のHessian逆行列計算）ではなく`SingularDesignMatrix`で、`solver`
/// （newton/bfgs/lbfgs）によらず同じこの単一経路で多重共線性を検出する（Tobitは直交座標`Q`の
/// `OrthonormalDesign::new_checked`でランク判定する）。
///
/// # Errors
/// `x_std`がランク落ち（完全な多重共線性等）: `MleError::SingularDesignMatrix`
/// （`names`は設計の列名で、共線な列を`x`から求めて名前に直す。`x`は標準化前の設計行列）
pub fn ols_based_initial_params(
    x_std: Mat<f64>,
    x: &Mat<f64>,
    y: &Mat<f64>,
    has_intercept: bool,
    names: &[String],
    link_terms: impl Fn(f64) -> (f64, f64),
) -> Result<Vec<f64>, MleError> {
    let k = x_std.ncols();
    let n = y.nrows();
    let beta_lpm = col_piv_qr_in_place_lstsq(x_std, y).map_err(|err| {
        debug_assert_eq!(
            err,
            RankDeficient::Columns,
            "col_piv_qr_in_place_lstsq only reports rank deficiency of the columns"
        );
        MleError::SingularDesignMatrix {
            columns: column_names(&collinear_columns(x), names),
        }
    })?;
    let mut params: Vec<f64> = (0..k).map(|i| *beta_lpm.get(i, 0)).collect();

    let p_bar = (0..n).map(|i| *y.get(i, 0)).sum::<f64>() / n as f64;
    // 全観測でyが同一（p̄が0/1近傍）だとIRLS重みwが0へ潰れて補正が発散する。その場合は
    // 素のLPM解を初期値にし、分離の検出はrun_solverに委ねる（docコメント参照）。
    const P_BAR_DEGENERACY_FLOOR: f64 = 1e-6;
    if p_bar > P_BAR_DEGENERACY_FLOOR && p_bar < 1.0 - P_BAR_DEGENERACY_FLOOR {
        let (w, eta0) = link_terms(p_bar);
        for param in params.iter_mut() {
            *param /= w;
        }
        if has_intercept {
            params[0] += eta0 - p_bar / w;
        }
    }
    Ok(params)
}

/// 標準化した設計行列`x_std`が列フルランクであることを確かめる（初期値を最小二乗で作らない
/// 手法用。判定と共線な列の報告は[`ols_based_initial_params`]と同じ）。`x_std`はその場で分解して
/// 壊すので、呼び出し側は元の`x`から標準化し直す。
///
/// # Errors
/// `x_std`がランク落ち: `MleError::SingularDesignMatrix`（共線な列は標準化前の`x`で求める）
pub(crate) fn validate_full_rank(
    x_std: Mat<f64>,
    x: &Mat<f64>,
    names: &[String],
) -> Result<(), MleError> {
    let rhs = Mat::zeros(x.nrows(), 1);
    if col_piv_qr_in_place_lstsq(x_std, &rhs).is_ok() {
        return Ok(());
    }
    Err(MleError::SingularDesignMatrix {
        columns: column_names(&collinear_columns(x), names),
    })
}

/// 切片の無い順序モデル（閾値が切片の役割をする）の設計行列のランクチェック。標準化した`x`に
/// 暗黙の切片の列を加えた`[1 | x̃]`を列ピボットQRで分解し、ランク落ちなら`SingularDesignMatrix`を返す。
///
/// 判定は切片ありのLogit/Probitの[`ols_based_initial_params`]と同じ行列（切片ありの標準化は
/// `[1 | x̃]`そのもの）・同じ閾値で行う。閾値は切片と同じく定数方向を吸収するので、`x`の列の
/// 線形結合が定数になる（ダミー変数の罠`d1+d2=1`等）と識別できない。
///
/// **共線な列の報告**: 標準化前の`[1 | x]`で共線な列を求め、暗黙の切片を除いた`x`の列名を返す
/// （ダミー変数の罠は`[d1, d2]`。定数列は呼び出し側が先に`RegressorConstantWithCutpoints`で弾く）。
///
/// **メモリ**: `[1 | x̃]`は`x`と`scale`からその場で作って分解し、すぐ手放す（最適化に使う標準化した
/// 行列と同時に持たない）。報告用の`[1 | x]`はランク落ちのときだけ作る。
///
/// # Errors
/// `[1 | x̃]`がランク落ち: `MleError::SingularDesignMatrix`（`names`は`x`の列名）
pub(crate) fn validate_full_rank_with_cutpoints(
    x: &Mat<f64>,
    scale: &CenteredScale,
    names: &[String],
) -> Result<(), MleError> {
    let (n, k) = (x.nrows(), x.ncols());
    let (means, stds) = (scale.means(), scale.stds());
    let with_intercept = Mat::from_fn(n, k + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            (*x.get(i, j - 1) - means[j - 1]) / stds[j - 1]
        }
    });
    if col_piv_qr_in_place_lstsq(with_intercept, &Mat::zeros(n, 1)).is_ok() {
        return Ok(());
    }
    let raw_with_intercept =
        Mat::from_fn(n, k + 1, |i, j| if j == 0 { 1.0 } else { *x.get(i, j - 1) });
    let columns: Vec<usize> = collinear_columns(&raw_with_intercept)
        .into_iter()
        .filter_map(|j| j.checked_sub(1))
        .collect();
    Err(MleError::SingularDesignMatrix {
        columns: column_names(&columns, names),
    })
}

#[cfg(test)]
mod tests {

    use super::super::standardize::standardize_columns;

    use super::*;

    #[test]
    fn ols_based_initial_params_returns_the_least_squares_solution_for_a_full_rank_design() {
        // フルランクな設計行列（切片 + 独立な2列）。補正なし（`w = 1`・切片なし扱い）の呼び出しで、
        // LPMの最小二乗解がそのまま返り、正規方程式 X'Xβ = X'y を満たす（残差が設計行列と直交）。
        let x = Mat::from_fn(5, 3, |i, j| match j {
            0 => 1.0,
            1 => [1.0, 2.0, 3.0, 4.0, 5.0][i],
            _ => [2.0, 1.0, 4.0, 3.0, 6.0][i],
        });
        let y = Mat::from_fn(5, 1, |i, _| [1.0, 2.0, 2.0, 4.0, 5.0][i]);

        let params = ols_based_initial_params(x.clone(), &x, &y, false, &[], |_| (1.0, 0.0))
            .expect("full-rank design matrix must be accepted");
        let beta = Mat::from_fn(3, 1, |i, _| params[i]);
        let resid = &y - &x * &beta;
        for j in 0..3 {
            let dot: f64 = (0..5).map(|i| *x.get(i, j) * *resid.get(i, 0)).sum();
            assert!(
                dot.abs() < 1e-9,
                "column {j} not orthogonal to residual: {dot}"
            );
        }
    }

    #[test]
    fn ols_based_initial_params_rejects_rank_deficient_design_matrix() {
        // 3列目 = 2 × 2列目（完全な多重共線性）。
        let x = Mat::from_fn(5, 3, |i, j| match j {
            0 => 1.0,
            1 => [1.0, 2.0, 3.0, 4.0, 5.0][i],
            _ => 2.0 * [1.0, 2.0, 3.0, 4.0, 5.0][i],
        });
        let y = Mat::from_fn(5, 1, |i, _| [1.0, 2.0, 2.0, 4.0, 5.0][i]);
        let names = ["const".to_string(), "t".to_string(), "t2".to_string()];
        // 従属になるのは3列目と、それを表す2列目（切片は関わらない）。
        assert_eq!(
            ols_based_initial_params(x.clone(), &x, &y, true, &names, |_| (1.0, 0.0)).unwrap_err(),
            MleError::SingularDesignMatrix {
                columns: vec!["t".to_string(), "t2".to_string()]
            }
        );
    }

    #[test]
    fn ols_based_initial_params_rejects_all_zero_design_matrix_via_nan_guard() {
        // 全ゼロ列の`col_piv_qr`は`R`の対角にNaNを生じうる（`newton_step`と同じ罠）。
        let x = Mat::from_fn(4, 2, |_, _| 0.0);
        let y = Mat::from_fn(4, 1, |i, _| i as f64);
        // 全ゼロの先頭列はそれ単独で従属。
        assert_eq!(
            ols_based_initial_params(
                x.clone(),
                &x,
                &y,
                false,
                &["a".to_string(), "b".to_string()],
                |_| (1.0, 0.0)
            )
            .unwrap_err(),
            MleError::SingularDesignMatrix {
                columns: vec!["a".to_string()]
            }
        );
    }

    #[test]
    fn ols_based_initial_params_recovers_exact_logit_mle_for_intercept_only_model() {
        // 切片のみ（`x`が定数列だけ）: LPMの最小二乗解は`b_lpm = [p̄]`、logitの補正で
        // `β⁽¹⁾[0] = p̄/w + (η₀ - p̄/w) = η₀ = ln(p̄/(1-p̄))`（切片のみモデルの厳密なMLE）。
        let y = Mat::from_fn(7, 1, |i, _| if i < 4 { 1.0 } else { 0.0 });
        let x = Mat::from_fn(7, 1, |_, _| 1.0);
        let params = ols_based_initial_params(x.clone(), &x, &y, true, &[], |p_bar| {
            (p_bar * (1.0 - p_bar), (p_bar / (1.0 - p_bar)).ln())
        })
        .unwrap();

        let p_bar: f64 = 4.0 / 7.0;
        let expected = (p_bar / (1.0 - p_bar)).ln();
        assert!((params[0] - expected).abs() < 1e-12, "{params:?}");
    }

    #[test]
    fn ols_based_initial_params_scales_slopes_by_link_derivative_reciprocal() {
        // 切片なしモデル: 補正は全成分を`1/w`倍するだけ（切片補正項なし）。`w`を既知の
        // 定数に固定して、返り値が`b_lpm / w`（LPM解のスケール変換）であることを確認する。
        let x = Mat::from_fn(4, 1, |i, _| [1.0, 2.0, 3.0, 4.0][i]);
        let y = Mat::from_fn(4, 1, |i, _| [0.0, 0.0, 1.0, 1.0][i]);

        let raw = ols_based_initial_params(x.clone(), &x, &y, false, &[], |_| (1.0, 0.0)).unwrap();
        let scaled =
            ols_based_initial_params(x.clone(), &x, &y, false, &[], |_| (0.25, 0.0)).unwrap();
        assert!(
            (scaled[0] - raw[0] / 0.25).abs() < 1e-12,
            "{scaled:?} {raw:?}"
        );
    }

    #[test]
    fn ols_based_initial_params_falls_back_to_raw_lpm_when_all_y_are_identical() {
        // 全観測でy=1（p̄=1、完全分離）: IRLS重み`w`が0へ潰れるため補正を行わず、
        // 素のLPM解（切片=1.0、傾き=0.0）を返す（`link_terms`は呼ばれないので発散しない）。
        let x = Mat::from_fn(
            4,
            2,
            |i, j| if j == 0 { 1.0 } else { [1.0, 2.0, 3.0, 4.0][i] },
        );
        let y = Mat::from_fn(4, 1, |_, _| 1.0);
        let params = ols_based_initial_params(x.clone(), &x, &y, true, &[], |_| {
            panic!("link_terms must not be called for a degenerate p_bar")
        })
        .unwrap();
        assert!(
            (params[0] - 1.0).abs() < 1e-9 && params[1].abs() < 1e-9,
            "{params:?}"
        );
    }

    #[test]
    fn ols_based_initial_params_propagates_singular_design_matrix_error() {
        let x = Mat::from_fn(5, 3, |i, j| match j {
            0 => 1.0,
            1 => [1.0, 2.0, 3.0, 4.0, 5.0][i],
            _ => 2.0 * [1.0, 2.0, 3.0, 4.0, 5.0][i],
        });
        let y = Mat::from_fn(5, 1, |i, _| [0.0, 1.0, 0.0, 1.0, 1.0][i]);
        assert_eq!(
            ols_based_initial_params(x.clone(), &x, &y, true, &[], |p| (p * (1.0 - p), 0.0))
                .unwrap_err(),
            MleError::SingularDesignMatrix {
                columns: vec!["column 1".to_string(), "column 2".to_string()]
            }
        );
    }

    #[test]
    fn ols_based_initial_params_reports_the_intercept_for_collinearity_hidden_by_centering() {
        // 標準化（切片ありでは非切片列の平均を引く）後の行列では、切片との共線性が切片を含まない形に
        // 見える。共線な列は標準化前の設計行列から特定するので、切片も報告に含まれる。
        let names = ["const".to_string(), "d1".to_string(), "d2".to_string()];
        // ダミー変数の罠: `d1 + d2 = const`。
        let trap = Mat::from_fn(6, 3, |i, j| match j {
            0 => 1.0,
            1 => [1.0, 0.0, 1.0, 0.0, 1.0, 0.0][i],
            _ => [0.0, 1.0, 0.0, 1.0, 0.0, 1.0][i],
        });
        let (trap_std, _) = standardize_columns(&trap, true);
        assert_eq!(
            ols_based_initial_params(
                trap_std,
                &trap,
                &Mat::from_fn(6, 1, |i, _| i as f64),
                true,
                &names,
                |_| (1.0, 0.0)
            )
            .unwrap_err(),
            MleError::SingularDesignMatrix {
                columns: names.to_vec()
            }
        );

        // 定数列は切片と共線（標準化後は全ゼロ列になる）。
        let constant = Mat::from_fn(6, 3, |i, j| match j {
            0 => 1.0,
            1 => [1.0, 2.0, 4.0, 3.0, 6.0, 5.0][i],
            _ => 3.0,
        });
        let (constant_std, _) = standardize_columns(&constant, true);
        let names = ["const".to_string(), "x".to_string(), "c".to_string()];
        assert_eq!(
            ols_based_initial_params(
                constant_std,
                &constant,
                &Mat::from_fn(6, 1, |i, _| i as f64),
                true,
                &names,
                |_| (1.0, 0.0)
            )
            .unwrap_err(),
            MleError::SingularDesignMatrix {
                columns: vec!["const".to_string(), "c".to_string()]
            }
        );
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    /// 閾値の代わりの暗黙の切片と共線な`x`（ダミー変数の罠`d1+d2=1`）は、切片を除いた
    /// `[d1, d2]`として報告する。フルランクなら通す。
    #[test]
    fn validate_full_rank_with_cutpoints_reports_the_dummy_trap_without_the_intercept() {
        let x = Mat::from_fn(6, 3, |i, j| match j {
            0 => [0.3, 1.2, -0.7, 2.0, 0.1, 0.9][i],
            1 => [1.0, 0.0, 1.0, 0.0, 1.0, 0.0][i],
            _ => [0.0, 1.0, 0.0, 1.0, 0.0, 1.0][i],
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "d1", "d2"])),
            Err(MleError::SingularDesignMatrix {
                columns: names(&["d1", "d2"])
            })
        );

        let x = Mat::from_fn(6, 2, |i, j| match j {
            0 => [0.3, 1.2, -0.7, 2.0, 0.1, 0.9][i],
            _ => [1.0, 0.0, 1.0, 0.0, 0.0, 0.0][i],
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "d1"])),
            Ok(())
        );
    }

    /// 切片の無い列どうしの共線（`x2 = 2·x1`）もそのまま報告する。
    #[test]
    fn validate_full_rank_with_cutpoints_reports_collinear_regressors() {
        let x = Mat::from_fn(5, 2, |i, j| {
            let v = [1.0, 2.0, 4.0, 3.0, 7.0][i];
            if j == 0 { v } else { 2.0 * v }
        });
        let scale = CenteredScale::fit(&x);
        assert_eq!(
            validate_full_rank_with_cutpoints(&x, &scale, &names(&["x1", "x2"])),
            Err(MleError::SingularDesignMatrix {
                columns: names(&["x1", "x2"])
            })
        );
    }
}
