//! RESET検定（Ramseyの関数形の誤特定の検定、当てはめ値の冪を足す版）。`OlsEstimator::fit`を
//! 使わず、列ノルムでスケールした列ピボットQRで、冪を足した回帰の残差二乗和だけを求める。

use faer::Mat;
use faer::prelude::SolveLstsq;
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor};

use super::aux_regression::{
    InterceptColumn, aux_fit_error, check_intercept_length, max_abs, scale_columns_by_norm,
};
use crate::linear::common::{DiagnosticTest, LeastSquaresError};
use crate::shared::error::CommonError;
use crate::shared::linear_algebra::{
    COLLINEARITY_TOLERANCE, checked_col_piv_qr, independent_columns_in_order,
};

/// RESET検定の結果。
///
/// LM版（`LM = n·(SSR_r - SSR_u)/SSR_r`、帰無分布`χ²(df)`）とF版（`F(df, f_df_denom)`）の
/// 両方を持つ。選択は呼び出し側（`engine_pybind`の`statistic`引数）の責務。`df`は足した列の
/// うち実際にランクを増やした数（`powers`の個数以下）で、`dropped_powers`は元の説明変数または
/// 先に足した列に従属するため除いた冪。
#[derive(Debug, Clone, PartialEq)]
pub struct ResetTest {
    pub lm_statistic: f64,
    pub lm_p_value: f64,
    pub f_statistic: f64,
    pub f_p_value: f64,
    /// LM検定の自由度、およびF検定の分子自由度（足した列のランク`q`）。
    pub df: usize,
    /// F検定の分母自由度`n - k - q`（`k`は元のモデルの列数。定数を含む）。
    pub f_df_denom: usize,
    pub dropped_powers: Vec<i64>,
}

/// RESET検定（当てはめ値の冪`ŷ^p`、`p`は`powers`）。元のモデルの説明変数`X`に`ŷ^p`の列を
/// 足した回帰（制約なしモデル）の残差二乗和`SSR_u`と、元のモデルの残差二乗和
/// `SSR_r = Σû²`から、`LM = n·(SSR_r - SSR_u)/SSR_r`、
/// `F = ((SSR_r - SSR_u)/q)/(SSR_u/(n - k - q))`を求める（`q`は足した列が増やしたランク）。
///
/// - 自由度は足した列の**本数ではなくランク**で数える。`ŷ`が少数の値しか取らない
///   （ダミー変数だけで飽和したモデル等）と、`ŷ^p`が`X`の列空間に入る。そのとき従属する列を
///   Rの`lm`と同じ規則（列順に見て、先の列に従属する列を除く。許容誤差`1e-7`）で除く。
///   `lm`に当てはめ値の冪を足して`anova`をかけたRの値と同じ。R `lmtest::resettest`・statsmodelsの
///   `linear_reset`は列の本数を数えるため、従属する列があるとこの2つとは自由度が合わない。
/// - `X`は元のモデルのまま使い（`intercept`が`Ones`・`Values`なら先頭にその列を足す）、中心化しない。
/// - 前提: `residuals`は`x_columns`（と`intercept`の列）を説明変数とするOLSの残差で
///   `fitted_values`はその当てはめ値。`SSR_r - SSR_u`が`û`の列空間への射影の大きさになるのは、
///   `û`が`X`と直交するため。
/// - `ŷ`は最大絶対値で割ってから冪をとる（`ŷ^p`のオーバーフロー・アンダーフローを避ける。
///   列のスケールは結果に影響しない）。`p`が`2^53`を超えると`f64`の指数が偶数に丸まり、`ŷ`が負の
///   観測の奇数冪の符号が正になるが、そのような`p`では列が最大値の観測だけが非0のダミー列に
///   退化するため、結果への実害は無い。
/// - 元のモデルの列（`X`）は`fit`が受理した列なので全て残し、従属判定の対象は`ŷ`の冪だけ
///   （`X`の近共線性が`fit`の条件数の上限の内側でも、自由度が`n - k - q`からずれないように）。
///
/// # Errors
/// - `powers`が空、重複を含む、または2未満を含む: `LeastSquaresError::InvalidResetPowers`
/// - いずれかの列・`fitted_values`の長さが`residuals`と一致しない: `CommonError::DimensionMismatch`
/// - 観測数`n`が`k + powers.len()`以下: `LeastSquaresError::InsufficientObservationsForAuxRegression`
/// - 残差・当てはめ値が非有限、残差が全て0、足した列がランクを増やさない（`ŷ`が少数の値しか
///   取らず全ての冪が`X`に従属する、`ŷ`が全て0）、または制約なしモデルが残差を完全に説明する:
///   `LeastSquaresError::DiagnosticStatisticUndefined`
/// - 制約なしモデルの設計行列が（従属する列を除いた後でも）特異、または列が桁あふれする:
///   `LeastSquaresError`の診断系バリアント
pub fn reset_test(
    x_columns: &[Vec<f64>],
    intercept: InterceptColumn<'_>,
    residuals: &[f64],
    fitted_values: &[f64],
    powers: &[i64],
) -> Result<ResetTest, LeastSquaresError> {
    let undefined = || LeastSquaresError::DiagnosticStatisticUndefined {
        test: DiagnosticTest::Reset,
    };
    if powers.is_empty()
        || powers.iter().any(|&p| p < 2)
        || (1..powers.len()).any(|i| powers[..i].contains(&powers[i]))
    {
        return Err(LeastSquaresError::InvalidResetPowers {
            powers: powers.to_vec(),
        });
    }
    let n = residuals.len();
    for column in x_columns.iter().map(Vec::len).chain([fitted_values.len()]) {
        if column != n {
            return Err(CommonError::DimensionMismatch {
                y_rows: n,
                x_rows: column,
            }
            .into());
        }
    }
    check_intercept_length(intercept, n)?;

    let k = x_columns.len() + usize::from(intercept.is_present());
    let k_with_powers = k.saturating_add(powers.len());
    if n <= k_with_powers {
        return Err(
            LeastSquaresError::InsufficientObservationsForAuxRegression {
                test: DiagnosticTest::Reset,
                n,
                k: k_with_powers,
            },
        );
    }
    if residuals
        .iter()
        .chain(fitted_values)
        .any(|v| !v.is_finite())
    {
        return Err(undefined());
    }
    let ssr_restricted: f64 = residuals.iter().map(|u| u * u).sum();
    if !ssr_restricted.is_finite() || ssr_restricted <= 0.0 {
        return Err(undefined());
    }
    let fitted_scale = max_abs(fitted_values);
    if !(fitted_scale.is_finite() && fitted_scale > 0.0) {
        return Err(undefined());
    }

    // 列: [定数]・`X`・`ŷ^p`（`powers`の順）。先に列ノルムでスケールし、独立判定とQRを同じ
    // スケールの列で行う（`X`の列が1e154を超えても二乗和が桁あふれしない）。
    let x_offset = usize::from(intercept.is_present());
    let mut all = Mat::from_fn(n, k_with_powers, |t, j| {
        if j < x_offset {
            intercept.value(t)
        } else if j < k {
            x_columns[j - x_offset][t]
        } else {
            power(fitted_values[t] / fitted_scale, powers[j - k])
        }
    });
    if (0..k_with_powers).any(|j| (0..n).any(|t| !all.get(t, j).is_finite())) {
        return Err(LeastSquaresError::DiagnosticVariableDegenerate {
            test: DiagnosticTest::Reset,
        });
    }
    scale_columns_by_norm(&mut all, DiagnosticTest::Reset)?;

    // 元のモデルの列は`fit`が受理済みなので全て残し、冪の列だけを、`X`と先に足した冪への従属で
    // 除く（`fit`の条件数の上限の内側でも、列順の射影残差が許容誤差を下回りうるため）。
    let columns: Vec<Vec<f64>> = (0..k_with_powers)
        .map(|j| (0..n).map(|t| *all.get(t, j)).collect())
        .collect();
    let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
    let mut independent = independent_columns_in_order(&refs, COLLINEARITY_TOLERANCE);
    independent[..k].fill(true);
    let q = independent[k..].iter().filter(|&&keep| keep).count();
    if q == 0 {
        return Err(undefined());
    }
    let dropped_powers: Vec<i64> = powers
        .iter()
        .zip(&independent[k..])
        .filter(|&(_, &keep)| !keep)
        .map(|(&p, _)| p)
        .collect();
    let kept: Vec<usize> = (0..k_with_powers).filter(|&j| independent[j]).collect();

    let design = Mat::from_fn(n, kept.len(), |t, c| *all.get(t, kept[c]));

    crate::shared::parallelism::ensure_serial();
    let qr = checked_col_piv_qr(&design).map_err(|err| {
        // 列名はエラーのときだけ作る。
        let kept_names: Vec<String> = kept
            .iter()
            .map(|&j| match j {
                _ if intercept.is_present() && j == 0 => "const".to_string(),
                j if j < k => format!("x[{}]", j - x_offset),
                j => format!("fitted^{}", powers[j - k]),
            })
            .collect();
        aux_fit_error(
            DiagnosticTest::Reset,
            LeastSquaresError::from_rank_deficient(err, &design, &kept_names),
        )
    })?;
    let params = qr.solve_lstsq(Mat::from_fn(n, 1, |t, _| residuals[t]));
    let fitted = &design * &params;
    let ssr_unrestricted: f64 = (0..n)
        .map(|t| (residuals[t] - *fitted.get(t, 0)).powi(2))
        .sum();
    // 制約なしモデルが残差を完全に説明するとFの分母が0になる。丸めで厳密な0にはならないため、
    // 列数に応じた相対許容誤差で判定する。
    if !ssr_unrestricted.is_finite()
        || ssr_unrestricted <= (kept.len() as f64) * f64::EPSILON * ssr_restricted
    {
        return Err(undefined());
    }

    let n_f = n as f64;
    let q_f = q as f64;
    let f_df_denom = n - k - q;
    // 丸め誤差で`SSR_u`が`SSR_r`をわずかに超えうるため、説明される分だけ0に丸める。
    let explained = (ssr_restricted - ssr_unrestricted).max(0.0);
    let lm_statistic = n_f * explained / ssr_restricted;
    let f_statistic = (explained / q_f) / (ssr_unrestricted / f_df_denom as f64);

    // `ChiSquared::new`・`FisherSnedecor::new`が失敗するのは自由度が0以下（または非有限）の
    // ときだけ。`q >= 1`と`n > k + powers.len() >= k + q`（`f_df_denom >= 1`）は上で検証済みの
    // ため到達不能。
    let lm_p_value = ChiSquared::new(q_f)
        .map_err(|e| CommonError::internal(e.to_string()))?
        .sf(lm_statistic);
    let f_p_value = FisherSnedecor::new(q_f, f_df_denom as f64)
        .map_err(|e| CommonError::internal(e.to_string()))?
        .sf(f_statistic);

    Ok(ResetTest {
        lm_statistic,
        lm_p_value,
        f_statistic,
        f_p_value,
        df: q,
        f_df_denom,
        dropped_powers,
    })
}

/// `base^p`（`p`は2以上の整数）。`i32`に収まらない巨大な冪は`powf`にする。
fn power(base: f64, p: i64) -> f64 {
    i32::try_from(p).map_or_else(|_| base.powf(p as f64), |exp| base.powi(exp))
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    // 15観測の`X1`・`X2`に対する`y`（`1 + 0.8*x1 - 0.5*x2 + 0.4*x1² + e`、`e`は`RESID_A`の値、
    // `C`は定数を2足して切片なしのモデルで当てはめ、`L`は3水準の`x3 = 0,1,2,0,...`の線形モデル、
    // `BIN`は0/1のダミー`D`のモデル）のOLSの残差・当てはめ値。期待値のFはstatsmodels
    // `linear_reset(power=..., test_type="fitted", use_f=True)`とR `resettest`（`2:3`）・
    // 当てはめ値の冪を足した`lm`に`anova`をかけた値（ランクで自由度を数える）、LMはnumpyで
    // `n·(SSR_r - SSR_u)/SSR_r`を独立に計算した値。
    const RESID_A23: [f64; 15] = [
        -0.8868416118173622,
        -0.7989375077102454,
        -0.20501159696103627,
        2.575512322570331,
        0.5708029893184894,
        1.0422442003911532,
        -1.9474324658680602,
        0.7658430288099893,
        -1.3653973399653991,
        1.8166506738942374,
        -1.9930251727282986,
        0.3422169170302377,
        0.3021082650067697,
        1.3874115130886109,
        -1.6061442150594267,
    ];

    const FITTED_A23: [f64; 15] = [
        1.6077718670076728,
        2.982526240409207,
        0.6817608184143226,
        3.358690434782609,
        2.8459044501278776,
        -0.5156767263427108,
        3.356873350383632,
        1.8755641943734016,
        -0.017152941176470187,
        3.1528492071611254,
        4.4389451662404085,
        -0.716066700767263,
        1.8294179028132993,
        2.3297587723785167,
        0.7048339641943737,
    ];

    const RESID_C23: [f64; 15] = [
        0.8024550262423549,
        1.628178699194382,
        2.6386954890431906,
        1.6429262060909346,
        4.083035319723337,
        5.708062046306651,
        -1.377486647313778,
        4.792503224970301,
        1.3250372998275308,
        3.2630047101820097,
        -1.088816731973707,
        2.8793791106118705,
        5.191317814011715,
        2.7987059209373086,
        0.806288194522484,
    ];

    const FITTED_C23: [f64; 15] = [
        1.9184752289479559,
        2.5554100335045793,
        -0.16194626758990435,
        6.291276551262006,
        1.3336721197230297,
        -3.181494572258209,
        4.78692753182935,
        -0.15109600178691038,
        -0.7075875809694,
        3.706495170873353,
        5.534736725485817,
        -1.2532288943488958,
        -1.0597916461916455,
        2.918464364529819,
        0.2924015546124632,
    ];

    const RESID_L23: [f64; 15] = [
        -0.753669101427336,
        -0.6024112673010373,
        0.5553485780709346,
        1.8656034007352933,
        0.772707439446368,
        0.4871668306660908,
        -2.501158472102076,
        1.0154072231833917,
        -0.8439509245242212,
        1.4449005244377162,
        -2.9780800064878887,
        0.4967495728806228,
        -0.09307318879757775,
        1.8671702854671282,
        -0.7327108942474045,
    ];

    const FITTED_L23: [f64; 15] = [
        1.4745993566176467,
        1.699999999999999,
        1.9254006433823516,
        1.4745993566176467,
        1.699999999999999,
        1.9254006433823516,
        1.4745993566176467,
        1.699999999999999,
        1.9254006433823516,
        1.4745993566176467,
        1.699999999999999,
        1.9254006433823516,
        1.4745993566176467,
        1.699999999999999,
        1.9254006433823516,
    ];

    const RESID_BIN: [f64; 15] = [
        -0.11750349805363292,
        -0.7870584064508155,
        0.2423154682093427,
        2.155555618203163,
        0.5880603002965896,
        0.17413372080449863,
        -2.211206254634206,
        1.176973469939447,
        -1.156984034385813,
        1.7348527419055857,
        -3.1627271456376667,
        0.1837164630190311,
        0.5430924145761253,
        1.6825231463173502,
        -1.0457440041089965,
    ];

    const FITTED_BIN: [f64; 15] = [
        0.8384337532439436,
        1.6846471391497773,
        0.8384337532439436,
        1.6846471391497773,
        1.6846471391497773,
        0.8384337532439436,
        1.6846471391497773,
        0.8384337532439436,
        0.8384337532439436,
        1.6846471391497773,
        1.6846471391497773,
        0.8384337532439436,
        0.8384337532439436,
        1.6846471391497773,
        0.8384337532439436,
    ];

    const X_NEAR: [f64; 15] = [
        3.2500000717300854,
        3.600000249729469,
        2.850000023510264,
        4.049999675441538,
        3.450000257887525,
        2.2999999973428706,
        3.8999998838754903,
        3.100000124434105,
        2.6500000116402007,
        3.7500001113495744,
        4.2000000826211075,
        2.4500000432036217,
        2.999999726836945,
        3.499999949867111,
        2.8999997905300923,
    ];

    const RESID_NEAR: [f64; 15] = [
        -0.5672358497827692,
        -0.5296319277223316,
        -0.068593744953795,
        2.318981288937204,
        0.7588933332427352,
        0.7305824435250176,
        -2.0494845643224333,
        0.821561566009612,
        -1.2393930459381093,
        1.9723421136219468,
        -2.184701912129209,
        0.4793501407519407,
        -0.2528896128774354,
        1.4998617618180092,
        -1.689642018084559,
    ];

    const FITTED_NEAR: [f64; 15] = [
        1.8631661049730799,
        2.5592206604212935,
        0.8763429664070813,
        4.444221468415736,
        2.1568141062036315,
        -0.5300149694765753,
        3.794925448838004,
        1.4058456571737783,
        0.36784276479623984,
        3.122157767433416,
        4.3346219056413196,
        -0.19419992448896606,
        1.6344157806975044,
        2.6673085236491185,
        1.2943317672195063,
    ];

    fn x_with_intercept() -> Vec<Vec<f64>> {
        cols(&[&X1, &X2])
    }

    fn check(result: &ResetTest, expected: [f64; 4], df: usize, denom: usize, label: &str) {
        let [lm, lm_p, f, f_p] = expected;
        assert_close(result.lm_statistic, lm, &format!("{label}/lm"));
        assert_close(result.lm_p_value, lm_p, &format!("{label}/lm_p"));
        assert_close(result.f_statistic, f, &format!("{label}/f"));
        assert_close(result.f_p_value, f_p, &format!("{label}/f_p"));
        assert_eq!((result.df, result.f_df_denom), (df, denom), "{label}/df");
    }

    #[test]
    fn reset_matches_statsmodels_and_r_with_an_intercept() {
        let x = x_with_intercept();
        let cases: [(&[i64], [f64; 4], usize, usize); 4] = [
            (
                &[2, 3],
                [
                    5.169159229433355,
                    0.07542778166648631,
                    2.6290524636050057,
                    0.12091968699812522,
                ],
                2,
                10,
            ),
            (
                &[2],
                [
                    0.5381116406903106,
                    0.46321637906726476,
                    0.4092984194407071,
                    0.5354230420721,
                ],
                1,
                11,
            ),
            (
                &[2, 4],
                [
                    4.7919566237958096,
                    0.09108352722223911,
                    2.3471474636198475,
                    0.14596752312573408,
                ],
                2,
                10,
            ),
            (
                &[3, 4, 5],
                [
                    5.296993585875839,
                    0.15129759175364083,
                    1.637737839119208,
                    0.24869548394470603,
                ],
                3,
                9,
            ),
        ];
        for (powers, expected, df, denom) in cases {
            let fitted: &[f64] = &FITTED_A23;
            let result = reset_test(&x, InterceptColumn::Ones, &RESID_A23, fitted, powers).unwrap();
            check(&result, expected, df, denom, &format!("{powers:?}"));
            assert!(result.dropped_powers.is_empty());
        }
    }

    #[test]
    fn reset_matches_statsmodels_and_r_without_an_intercept() {
        // 切片なしのモデル（残差の平均は0でない）。`X`は元のまま使い、定数を足さない。
        let result = reset_test(
            &x_with_intercept(),
            InterceptColumn::Absent,
            &RESID_C23,
            &FITTED_C23,
            &[2, 3],
        )
        .unwrap();
        check(
            &result,
            [
                5.603104218924177,
                0.0607157519607977,
                3.279495050497922,
                0.07636816078519416,
            ],
            2,
            11,
            "no intercept",
        );
    }

    #[test]
    fn reset_counts_the_rank_of_the_added_columns_for_the_degrees_of_freedom() {
        // `x3`は3水準（0, 1, 2）なので`ŷ`は3つの値しか取らず、`ŷ³`は`{1, ŷ, ŷ²}`の線形結合。
        // 足した2列のランクは1で、後の列（冪3）を除き、`F(1, 12)`になる（Rの`lm`＋`anova`と同じ。
        // 列の本数で数えるstatsmodels・`resettest`は`F(2, 11)`にする）。
        let x3: Vec<f64> = (0..15).map(|i| (i % 3) as f64).collect();
        let result = reset_test(
            &[x3],
            InterceptColumn::Ones,
            &RESID_L23,
            &FITTED_L23,
            &[2, 3],
        )
        .unwrap();
        check(
            &result,
            [
                0.000874422586258393,
                0.9764094831636848,
                0.0006995788508432509,
                0.9793335382351288,
            ],
            1,
            12,
            "rank deficient",
        );
        assert_eq!(result.dropped_powers, vec![3]);
    }

    #[test]
    fn reset_fails_when_no_added_column_adds_rank() {
        // 0/1のダミーだけのモデルは`ŷ`が2つの値しか取らず、全ての冪が`X`の列空間に入る。
        assert_eq!(
            reset_test(
                &cols(&[&D]),
                InterceptColumn::Ones,
                &RESID_BIN,
                &FITTED_BIN,
                &[2, 3]
            )
            .unwrap_err(),
            LeastSquaresError::DiagnosticStatisticUndefined {
                test: DiagnosticTest::Reset
            }
        );
    }

    #[test]
    fn reset_does_not_depend_on_the_order_of_powers_or_the_scale_of_the_model() {
        let x = x_with_intercept();
        let base = reset_test(&x, InterceptColumn::Ones, &RESID_A23, &FITTED_A23, &[2, 3]).unwrap();
        let swapped =
            reset_test(&x, InterceptColumn::Ones, &RESID_A23, &FITTED_A23, &[3, 2]).unwrap();
        assert_close(swapped.f_statistic, base.f_statistic, "order_f");
        assert_close(swapped.lm_statistic, base.lm_statistic, "order_lm");

        // `y`の尺度を変えると残差・当てはめ値が同じ倍率で変わる。`ŷ`を最大値で割るので、
        // 冪が桁あふれ・アンダーフローする大きさでも統計量は変わらない。
        for factor in [1e-60, 1e-3, 1e6, 1e60] {
            let resid: Vec<f64> = RESID_A23.iter().map(|v| v * factor).collect();
            let fitted: Vec<f64> = FITTED_A23.iter().map(|v| v * factor).collect();
            let got = reset_test(&x, InterceptColumn::Ones, &resid, &fitted, &[2, 3]).unwrap();
            assert_close(got.f_statistic, base.f_statistic, "scale_f");
            assert_close(got.lm_statistic, base.lm_statistic, "scale_lm");
            assert_close(got.f_p_value, base.f_p_value, "scale_f_p");
        }
    }

    #[test]
    fn reset_rejects_invalid_powers() {
        let x = x_with_intercept();
        for powers in [
            vec![],
            vec![2, 2],
            vec![2, 3, 2],
            vec![1, 3],
            vec![0],
            vec![-2, 3],
            vec![i64::MIN],
        ] {
            assert_eq!(
                reset_test(&x, InterceptColumn::Ones, &RESID_A23, &FITTED_A23, &powers)
                    .unwrap_err(),
                LeastSquaresError::InvalidResetPowers {
                    powers: powers.clone()
                },
                "{powers:?}"
            );
        }
    }

    #[test]
    fn reset_rejects_mismatched_lengths_and_too_few_observations() {
        let x = x_with_intercept();
        let err = reset_test(
            &x,
            InterceptColumn::Ones,
            &RESID_A23,
            &FITTED_A23[..14],
            &[2, 3],
        )
        .unwrap_err();
        assert_eq!(
            err,
            LeastSquaresError::Common(CommonError::DimensionMismatch {
                y_rows: 15,
                x_rows: 14
            })
        );

        // `n <= k + powers.len()`は拒否し、`n = k + powers.len() + 1`なら通る。
        let short = [cols(&[&X1[..4], &X2[..4]]), cols(&[&X1[..5], &X2[..5]])];
        let err = reset_test(
            &short[0],
            InterceptColumn::Ones,
            &RESID_A23[..4],
            &FITTED_A23[..4],
            &[2, 3],
        )
        .unwrap_err();
        assert_eq!(
            err,
            LeastSquaresError::InsufficientObservationsForAuxRegression {
                test: DiagnosticTest::Reset,
                n: 4,
                k: 5
            }
        );
        let ok = reset_test(
            &short[1],
            InterceptColumn::Ones,
            &RESID_A23[..5],
            &FITTED_A23[..5],
            &[2],
        );
        assert!(!matches!(
            ok,
            Err(LeastSquaresError::InsufficientObservationsForAuxRegression { .. })
        ));
    }

    #[test]
    fn reset_fails_for_zero_or_non_finite_residuals_and_fitted_values() {
        let x = x_with_intercept();
        let undefined = LeastSquaresError::DiagnosticStatisticUndefined {
            test: DiagnosticTest::Reset,
        };
        assert_eq!(
            reset_test(&x, InterceptColumn::Ones, &[0.0; 15], &FITTED_A23, &[2, 3]).unwrap_err(),
            undefined
        );
        assert_eq!(
            reset_test(&x, InterceptColumn::Ones, &RESID_A23, &[0.0; 15], &[2, 3]).unwrap_err(),
            undefined
        );
        for bad in [f64::NAN, f64::INFINITY] {
            let mut resid = RESID_A23;
            resid[3] = bad;
            assert_eq!(
                reset_test(&x, InterceptColumn::Ones, &resid, &FITTED_A23, &[2, 3]).unwrap_err(),
                undefined
            );
            let mut fitted = FITTED_A23;
            fitted[3] = bad;
            assert_eq!(
                reset_test(&x, InterceptColumn::Ones, &RESID_A23, &fitted, &[2, 3]).unwrap_err(),
                undefined
            );
        }
    }

    #[test]
    fn reset_keeps_every_column_of_a_nearly_collinear_model_for_the_degrees_of_freedom() {
        // `x2`は`{1, x1}`への射影残差が自身のノルムの`5e-8`（単位ノルムに揃えた条件数は約4e7で、
        // `fit`が受理する範囲）。列順の独立判定の許容誤差`1e-7`の内側だが、元のモデルの列は
        // 落とさないので、`F`の分母自由度は`n - k - q = 15 - 3 - 2 = 10`のまま。
        let result = reset_test(
            &cols(&[&X1, &X_NEAR]),
            InterceptColumn::Ones,
            &RESID_NEAR,
            &FITTED_NEAR,
            &[2, 3],
        )
        .unwrap();
        check(
            &result,
            [
                1.0243266377473257,
                0.5991979195245661,
                0.36646772259072724,
                0.7021136458512546,
            ],
            2,
            10,
            "near collinear",
        );
        assert!(result.dropped_powers.is_empty());
    }
    #[test]
    fn reset_takes_the_intercept_column_as_given_for_weighted_models() {
        // `Values`で渡した切片列は、同じ列を`X`の先頭に明示して`Absent`で渡した場合と同じ設計行列になる。
        let s = sqrt_weights();
        let scaled = scale_by(&cols(&[&X1, &X2]), &s);
        let mut explicit = vec![s.clone()];
        explicit.extend(scaled.iter().cloned());
        let fitted: Vec<f64> = X1
            .iter()
            .zip(&X2)
            .map(|(a, b)| 1.0 + 0.8 * a - 0.5 * b)
            .collect();
        let with_values = reset_test(
            &scaled,
            InterceptColumn::Values(&s),
            &RESID_A23,
            &fitted,
            &[2, 3],
        )
        .unwrap();
        let as_column = reset_test(
            &explicit,
            InterceptColumn::Absent,
            &RESID_A23,
            &fitted,
            &[2, 3],
        )
        .unwrap();
        assert_eq!(with_values, as_column);
    }

    #[test]
    fn reset_ones_equal_an_intercept_column_of_ones_and_a_wrong_length_is_rejected() {
        let x = cols(&[&X1, &X2]);
        let fitted: Vec<f64> = X1
            .iter()
            .zip(&X2)
            .map(|(a, b)| 1.0 + 0.8 * a - 0.5 * b)
            .collect();
        let ones = vec![1.0; 15];
        let a = reset_test(&x, InterceptColumn::Ones, &RESID_A23, &fitted, &[2, 3]).unwrap();
        let b = reset_test(
            &x,
            InterceptColumn::Values(&ones),
            &RESID_A23,
            &fitted,
            &[2, 3],
        )
        .unwrap();
        assert_eq!(a, b);

        let short = vec![1.0; 10];
        assert_eq!(
            reset_test(
                &x,
                InterceptColumn::Values(&short),
                &RESID_A23,
                &fitted,
                &[2, 3]
            )
            .unwrap_err(),
            LeastSquaresError::InterceptColumnLengthMismatch {
                residual_rows: 15,
                intercept_rows: 10
            }
        );
    }
}
