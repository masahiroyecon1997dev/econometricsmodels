//! 系統横断で共有するt/z検定の後処理ロジック。
//!
//! OLS（t分布）・Logit（z分布）などで、係数から`std_err`/`stat`/`p_value`/
//! `conf_low`/`conf_high`を計算する処理は同型のため、
//! `statrs::distribution::ContinuousCDF`をジェネリックに取る形でここに集約する
//! （`docs/spec/panel-common.md` 4.2節）。
//! FE/RE・IVの2SLS（t分布）・GMM（z分布）は、係数の表全体を作る`inference_table`で共有する。

use faer::Mat;
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

use crate::shared::large_df::StudentT;
use crate::shared::normal::StandardNormal;

/// 検定統計量の従う分布（`test_stats`がt統計量かz統計量か、および自由度）。
///
/// t分布なら自由度を持ち、正規分布なら持たない、という関係を型で保証する。
/// 自由度は`df_resid`と一致するとは限らない（例: OLSの`cov_type=Cluster`は`G-1`）ため、
/// 利用者が`test_stats`からp値・信頼区間を再計算できるよう、実際に使った値を保持する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatDist {
    /// t分布（自由度`df`）。
    T { df: usize },
    /// 標準正規分布。
    Normal,
}

impl StatDist {
    /// 分布名（`"t"`または`"normal"`）。
    pub fn name(&self) -> &'static str {
        match self {
            StatDist::T { .. } => "t",
            StatDist::Normal => "normal",
        }
    }

    /// t分布のときの自由度。正規分布なら`None`。
    pub fn df(&self) -> Option<usize> {
        match self {
            StatDist::T { df } => Some(*df),
            StatDist::Normal => None,
        }
    }
}

/// 単一の係数に対する検定統計量（t統計量またはz統計量）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceStat {
    /// t統計量またはz統計量（`coef / se`）
    pub stat: f64,
    /// 両側p値
    pub p_value: f64,
    /// 信頼区間の下限
    pub conf_low: f64,
    /// 信頼区間の上限
    pub conf_high: f64,
}

/// 信頼区間の臨界値の元になる上側分位点を、分布ごとの精度で返せる分布。
///
/// 既定は`inverse_cdf(1 - tail)`。`statrs`の`StudentsT::inverse_cdf`は自由度が大きいと
/// 精度が落ちる（AS 64のニュートン法が`1e-7`のステップで打ち切られ、`y = df/(df+t²)`の
/// 絶対誤差が約`a = df/2`倍に増幅して残る。`1 - y`が小さいため`t`の相対誤差は
/// `df=2e4`で約`2e-7`、`df=1e5`で`4e-6`、`df=1e6`で`3e-4`）ので、`StudentsT`だけ
/// 上側確率`sf`でニュートン法の仕上げをする。
pub trait UpperQuantile: ContinuousCDF<f64, f64> {
    /// 上側確率`tail`（`P(T > t) = tail`）に対する`t`。
    fn upper_quantile(&self, tail: f64) -> f64 {
        self.inverse_cdf(1.0 - tail)
    }
}

impl UpperQuantile for Normal {}

/// `inverse_cdf`が`statrs`の値で`2e-16`以内なので、仕上げは要らない。
impl UpperQuantile for StandardNormal {}

/// 仕上げ反復の最大回数。`df=1e6`でも2回で値が安定する（1回だと`7e-8`）ので3回に余裕を持たせる。
const T_REFINE_MAX_STEPS: usize = 3;

/// 仕上げを止めるステップ幅の相対値。`sf`の誤差（絶対約`1e-11`）が効く`df ≳ 1e5`では
/// 届かず、最大回数で止まる。
const T_REFINE_REL_TOL: f64 = 1e-12;

impl UpperQuantile for StudentT {
    /// `df < LARGE_DF`: `statrs`の`inverse_cdf`を初期値に、`sf(t) - tail = 0`をニュートン法（`sf' = -pdf`）で解く。
    /// 反復中は`1 - tail`を作らず`tail`を直接使う（初期値だけ`inverse_cdf(1 - tail)`）。精度の
    /// 下限は`statrs`の`sf`自身（`beta_reg`の絶対誤差約`1e-11`）で、通常の`tail`（0.005〜0.1）
    /// では`df ≲ 2e4`で約`5e-12`、`df=1e5`で約`2e-10`、`df=1e6`で約`1e-9`。
    /// `sf`の絶対誤差が相対誤差に効く極端な`tail`（`1e-8`以下や`0.5`付近）と、`df`が1〜2の
    /// ような極端な裾は対象外（3回で収束しないことがある）。`sf`・`pdf`が有限でないなど
    /// 反復が成り立たないときは、そこまでの値をそのまま返す。
    fn upper_quantile(&self, tail: f64) -> f64 {
        if self.is_large() {
            return self.upper_quantile_large(tail);
        }
        let dist = self.statrs();
        let mut t = dist.inverse_cdf(1.0 - tail);
        for _ in 0..T_REFINE_MAX_STEPS {
            let pdf = dist.pdf(t);
            let step = (dist.sf(t) - tail) / pdf;
            if !(pdf > 0.0 && step.is_finite()) {
                break;
            }
            t += step;
            if step.abs() <= T_REFINE_REL_TOL * t.abs() {
                break;
            }
        }
        t
    }
}

/// 信頼区間の両側臨界値を計算する。
///
/// `confidence_level`は`(0, 1)`の範囲（例: `0.95`）であることを呼び出し側で
/// 事前に検証済みであることを前提とする。複数係数で使い回すため、この関数は
/// 一度だけ呼び出し、結果を`compute_inference_stat`に渡す。
pub fn critical_value<D>(dist: &D, confidence_level: f64) -> f64
where
    D: UpperQuantile,
{
    let alpha = 1.0 - confidence_level;
    dist.upper_quantile(alpha / 2.0)
}

/// 係数と標準誤差からt統計量/z統計量・両側p値・信頼区間を計算する。
///
/// `crit`は`critical_value`で事前に計算した臨界値を渡す。
///
/// `coef`・`se`が両方ちょうど0のとき`stat = coef / se = 0.0 / 0.0`はNaNになる
/// （`se`のみ0で`coef`が非0の場合は`stat = ±∞`になり、`ContinuousCDF::cdf`は無限大を
/// 正しく処理できるため問題にならない）。`statrs`の`StudentsT::cdf`はNaN入力で内部の
/// `beta_reg`が`Result::unwrap()`しているbetaの不完全関数の定義域チェックに失敗し
/// panicする（実際に踏む経路: `panel::re::swamy_arora_variance_components`の
/// between回帰で、全エンティティのグループ平均が完全一致し値が0の退化データ）。`stat`が
/// NaNのときは`cdf`を呼ばず`p_value`もNaNとする（統計的に不定であることをそのまま返す。
/// `OlsEstimator::fit`の`df_model==0`分岐——検定対象が無いモデルでNaNを返す——と同じ思想）。
pub fn compute_inference_stat<D>(dist: &D, coef: f64, se: f64, crit: f64) -> InferenceStat
where
    D: ContinuousCDF<f64, f64>,
{
    let stat = coef / se;
    let p_value = if stat.is_nan() {
        f64::NAN
    } else {
        // `1.0 - cdf`は裾でcdfが1.0に丸められp値が0になるため、生存関数`sf`を使う。
        2.0 * dist.sf(stat.abs())
    };
    InferenceStat {
        stat,
        p_value,
        conf_low: coef - crit * se,
        conf_high: coef + crit * se,
    }
}

/// [`inference_table`]の戻り値（いずれも係数と同じ並びの`(k, 1)`）。
pub(crate) struct InferenceTable {
    pub(crate) std_errors: Mat<f64>,
    pub(crate) test_stats: Mat<f64>,
    pub(crate) p_values: Mat<f64>,
    pub(crate) conf_lower: Mat<f64>,
    pub(crate) conf_upper: Mat<f64>,
}

/// 係数と分散共分散行列から、標準誤差・検定統計量・両側p値・信頼区間を求める。検定統計量の
/// 分布`dist`は2SLS・FE・REがt分布（自由度`df_inference`）、GMMが標準正規分布。
/// FE・RE・2SLS・GMMが共有する。
pub(crate) fn inference_table<D>(
    beta: &Mat<f64>,
    cov_params: &Mat<f64>,
    dist: &D,
    confidence_level: f64,
) -> InferenceTable
where
    D: UpperQuantile,
{
    let k = beta.nrows();
    let mut std_errors = Mat::<f64>::zeros(k, 1);
    for j in 0..k {
        *std_errors.get_mut(j, 0) = (*cov_params.get(j, j)).sqrt();
    }

    let crit = critical_value(dist, confidence_level);

    let mut test_stats = Mat::<f64>::zeros(k, 1);
    let mut p_values = Mat::<f64>::zeros(k, 1);
    let mut conf_lower = Mat::<f64>::zeros(k, 1);
    let mut conf_upper = Mat::<f64>::zeros(k, 1);
    for j in 0..k {
        let coef = *beta.get(j, 0);
        let se = *std_errors.get(j, 0);
        let stat = compute_inference_stat(dist, coef, se, crit);

        *test_stats.get_mut(j, 0) = stat.stat;
        *p_values.get_mut(j, 0) = stat.p_value;
        *conf_lower.get_mut(j, 0) = stat.conf_low;
        *conf_upper.get_mut(j, 0) = stat.conf_high;
    }
    InferenceTable {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};
    use statrs::distribution::Normal;

    #[test]
    fn compute_inference_stat_keeps_precision_in_the_far_tail() {
        // `1.0 - cdf`では裾でcdfが1.0に丸められp値が0.0になる（相対誤差が劣化する）ため
        // 生存関数`sf`を使う。R: `2*pt(-40, 20)` = 1.45746965543107e-20、
        // `2*pnorm(-20)` = 5.50724823721247e-89。
        let t_dist = StudentT::new(20.0).unwrap();
        let crit = critical_value(&t_dist, 0.95);
        let t_result = compute_inference_stat(&t_dist, 40.0, 1.0, crit);
        assert!((t_result.p_value / 1.457_469_655_431_07e-20 - 1.0).abs() < 1e-8);
        // 符号が負でも対称（`stat.abs()`を使う）。
        let t_neg = compute_inference_stat(&t_dist, -40.0, 1.0, crit);
        assert!((t_neg.p_value / t_result.p_value - 1.0).abs() < 1e-12);

        let normal = Normal::new(0.0, 1.0).unwrap();
        let z_result = compute_inference_stat(&normal, 20.0, 1.0, critical_value(&normal, 0.95));
        assert!((z_result.p_value / 5.507_248_237_212_47e-89 - 1.0).abs() < 1e-8);
    }

    /// `scipy.stats.t.ppf(0.5 + level / 2, df)`との比較。`statrs`の`inverse_cdf`だけでは
    /// `df=19998`・水準0.9で相対誤差`1.8e-7`、`df=1e6`・水準0.8で`2.9e-4`になる。
    /// 許容誤差は仕上げ後の下限（`statrs`の`sf`の精度）に余裕を持たせた値。
    #[test]
    fn critical_value_matches_scipy_t_quantile_for_large_df() {
        #[rustfmt::skip]
        let cases: [(f64, f64, f64, f64); 24] = [
        (30.0, 0.8, 1.3104150253913955, 1e-11),
        (30.0, 0.9, 1.697260886593957, 1e-11),
        (30.0, 0.95, 2.0422724563012378, 1e-11),
        (30.0, 0.99, 2.7499956535672254, 1e-11),
        (1000.0, 0.8, 1.2823987214609247, 1e-11),
        (1000.0, 0.9, 1.6463788172854643, 1e-11),
        (1000.0, 0.95, 1.9623390808264083, 1e-11),
        (1000.0, 0.99, 2.580754698065951, 1e-11),
        (5000.0, 0.8, 1.2817209053357184, 1e-10),
        (5000.0, 0.9, 1.6451584375969708, 1e-10),
        (5000.0, 0.95, 1.9604385517065073, 1e-10),
        (5000.0, 0.99, 2.5768129665562802, 1e-10),
        (19998.0, 0.8, 1.2815939004438481, 1e-10),
        (19998.0, 0.9, 1.6449298265797991, 1e-10),
        (19998.0, 0.95, 1.9600826170220889, 1e-10),
        (19998.0, 0.99, 2.5760751776068695, 1e-10),
        (100000.0, 0.8, 1.2815600314493614, 1e-9),
        (100000.0, 0.9, 1.6448688647849696, 1e-9),
        (100000.0, 0.95, 1.9599877075346095, 1e-9),
        (100000.0, 0.99, 2.575878469908375, 1e-9),
        (1000000.0, 0.8, 1.281552412129939, 5e-9),
        (1000000.0, 0.9, 1.6448551507220404, 5e-9),
        (1000000.0, 0.95, 1.959966356814107, 5e-9),
        (1000000.0, 0.99, 2.5758342201053344, 5e-9),
        ];
        for (df, level, expected, tol) in cases {
            let t_dist = StudentT::new(df).unwrap();
            let got = critical_value(&t_dist, level);
            assert!(
                ((got - expected) / expected).abs() < tol,
                "df={df} level={level}: {got} vs {expected}"
            );
        }
    }

    /// 自由度が約`1e7`を超えると`statrs`の`inverse_cdf`は誤差が`1e-2`を超え、約`1.5e7`以上で
    /// 反復が終わらない。`LARGE_DF`以上は漸近展開に切り替えるので、終わって`scipy`と一致する。
    #[test]
    fn critical_value_matches_scipy_for_very_large_df() {
        within_timeout(
            NUMERIC_TEST_LIMIT,
            "critical_value_matches_scipy_for_very_large_df",
            || {
                #[rustfmt::skip]
        let cases: [(f64, f64, f64); 8] = [
            (1e6, 0.95, 1.959966356814107), (1e6, 0.90, 1.6448551507220404),
            (1e7, 0.95, 1.959964221767205), (1e7, 0.90, 1.6448537793284017),
            (1.6e7, 0.95, 1.959964132807017), (1.6e7, 0.90, 1.6448537221870498),
            (1e8, 0.95, 1.9599640082627663), (1e8, 0.90, 1.6448536421891635),
        ];
                for (df, level, expected) in cases {
                    let t_dist = StudentT::new(df).unwrap();
                    let got = critical_value(&t_dist, level);
                    assert!(
                        ((got - expected) / expected).abs() < 1e-12,
                        "df={df} level={level}: {got} vs {expected}"
                    );
                }
            },
        );
    }

    /// 補助のテスト: 仕上げと同じ`sf`での往復なので`sf`自体の誤差は検出できない（精度の本体は
    /// 上のscipyとの比較）。反復が`tail`に収束していることだけを確かめる。
    #[test]
    fn critical_value_round_trips_through_sf_for_large_df() {
        for df in [5_000.0, 19_998.0, 100_000.0] {
            let t_dist = StudentT::new(df).unwrap();
            for level in [0.8, 0.9, 0.95, 0.99] {
                let crit = critical_value(&t_dist, level);
                let tail = (1.0 - level) / 2.0;
                assert!(
                    ((t_dist.sf(crit) - tail) / tail).abs() < 1e-9,
                    "df={df} level={level}"
                );
            }
        }
    }

    /// 小さい自由度では仕上げは実質何もしない（`statrs`の値と`1e-13`で一致する）。
    #[test]
    fn critical_value_keeps_small_df_quantiles_accurate() {
        #[rustfmt::skip]
        let cases: [(f64, f64, f64); 12] = [
            (1.0, 0.9, 6.313751514675037),
            (1.0, 0.95, 12.706204736174694),
            (1.0, 0.99, 63.656741162871526),
            (2.0, 0.9, 2.9199855803537242),
            (2.0, 0.95, 4.302652729749462),
            (2.0, 0.99, 9.924843200918287),
            (3.0, 0.9, 2.3533634348018233),
            (3.0, 0.95, 3.1824463052837078),
            (3.0, 0.99, 5.840909309733355),
            (5.0, 0.9, 2.0150483733330233),
            (5.0, 0.95, 2.5705818356363146),
            (5.0, 0.99, 4.032142983555228),
        ];
        for (df, level, expected) in cases {
            let t_dist = StudentT::new(df).unwrap();
            let got = critical_value(&t_dist, level);
            assert!(
                ((got - expected) / expected).abs() < 1e-12,
                "df={df} level={level}: {got} vs {expected}"
            );
        }
    }

    /// 上側確率が0（`level = 1`）でも反復は`pdf = 0`で止まり、パニックせず`inf`を返す。
    #[test]
    fn critical_value_does_not_panic_when_the_tail_is_zero() {
        let t_dist = StudentT::new(20_000.0).unwrap();
        assert_eq!(critical_value(&t_dist, 1.0), f64::INFINITY);
    }

    #[test]
    fn critical_value_matches_known_normal_quantile() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let crit = critical_value(&normal, 0.95);
        assert!((crit - 1.959_963_984_540_054).abs() < 1e-9);
    }

    #[test]
    fn compute_inference_stat_matches_manual_normal_calculation() {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let crit = critical_value(&normal, 0.95);
        let coef = 2.0;
        let se = 0.5;
        let result = compute_inference_stat(&normal, coef, se, crit);

        let expected_stat = coef / se;
        let expected_p = 2.0 * (1.0 - normal.cdf(expected_stat.abs()));

        assert!((result.stat - expected_stat).abs() < 1e-12);
        assert!((result.p_value - expected_p).abs() < 1e-12);
        assert!((result.conf_low - (coef - crit * se)).abs() < 1e-12);
        assert!((result.conf_high - (coef + crit * se)).abs() < 1e-12);
    }

    #[test]
    fn compute_inference_stat_returns_nan_p_value_without_panicking_when_coef_and_se_are_both_zero()
    {
        // coef=0.0, se=0.0だとstat=0.0/0.0=NaNになり、修正前はdist.cdf(NaN)が
        // panicしていた（statrsのbeta_reg内部でResult::unwrap()）。
        let t_dist = StudentT::new(10.0).unwrap();
        let crit = critical_value(&t_dist, 0.95);

        let result = compute_inference_stat(&t_dist, 0.0, 0.0, crit);

        assert!(result.stat.is_nan());
        assert!(result.p_value.is_nan());
        assert_eq!(result.conf_low, 0.0);
        assert_eq!(result.conf_high, 0.0);
    }

    #[test]
    fn compute_inference_stat_still_handles_infinite_stat_when_only_se_is_zero() {
        // se=0.0だがcoef!=0.0のときはstat=±∞になりNaNではないため、修正後もcdfを
        // 呼ぶ経路のまま（statrsは無限大を正しく処理できる）。
        let t_dist = StudentT::new(10.0).unwrap();
        let crit = critical_value(&t_dist, 0.95);

        let result = compute_inference_stat(&t_dist, 2.0, 0.0, crit);

        assert!(result.stat.is_infinite() && result.stat > 0.0);
        assert_eq!(result.p_value, 0.0);
    }

    #[test]
    fn compute_inference_stat_works_with_students_t() {
        let t_dist = StudentT::new(10.0).unwrap();
        let crit = critical_value(&t_dist, 0.95);
        let coef = -1.0;
        let se = 0.25;
        let result = compute_inference_stat(&t_dist, coef, se, crit);

        let expected_stat = coef / se;
        let expected_p = 2.0 * (1.0 - t_dist.cdf(expected_stat.abs()));

        assert!((result.stat - expected_stat).abs() < 1e-12);
        assert!((result.p_value - expected_p).abs() < 1e-12);
        assert!((result.conf_low - (coef - crit * se)).abs() < 1e-12);
        assert!((result.conf_high - (coef + crit * se)).abs() < 1e-12);
    }
}
