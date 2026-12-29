//! 統計量が定義できない入力(`None`になる条件)。

use super::*;
use crate::shared::kernel::HacKernel;

#[test]
fn it_is_undefined_when_the_statistic_cannot_be_formed() {
    let (y, exog, z) = data();
    let classical = ScoreCovariance::Classical;
    let no_endog = Mat::<f64>::zeros(12, 0);
    assert!(kleibergen_paap_lm(&no_endog, &exog, &z, 0, classical).is_none());
    assert!(kleibergen_paap_f(&no_endog, &exog, &z, 0, classical).is_none());
    // 除外操作変数が内生変数より少ない。
    let one_instrument = Mat::from_fn(12, 1, |i, _| *z.get(i, 0));
    assert!(kleibergen_paap_lm(&y, &exog, &one_instrument, 0, classical).is_none());
    // 自由度が残らない(12 − 2 − 3 − 7 = 0)。LMは自由度を要しない。
    assert!(kleibergen_paap_f(&y, &exog, &z, 7, classical).is_none());
    assert!(kleibergen_paap_lm(&y, &exog, &z, 7, classical).is_some());
    assert!(kleibergen_paap_lm(&y, &exog, &z, 7, ScoreCovariance::Hc(HcVariant::Hc1)).is_none());
    // 操作変数が外生変数の線形結合。
    let in_span = Mat::from_fn(12, 3, |i, j| {
        if j == 0 {
            *exog.get(i, 1) * 2.0 + 1.0
        } else {
            *z.get(i, j)
        }
    });
    assert!(kleibergen_paap_lm(&y, &exog, &in_span, 0, classical).is_none());
    // 内生変数が共線。
    let collinear = Mat::from_fn(12, 2, |i, j| *y.get(i, 0) * [1.0, -3.0][j]);
    assert!(kleibergen_paap_lm(&collinear, &exog, &z, 0, classical).is_none());
    // 非有限値。
    let mut nan_y = y.clone();
    *nan_y.get_mut(3, 0) = f64::NAN;
    assert!(kleibergen_paap_lm(&nan_y, &exog, &z, 0, classical).is_none());
}

#[test]
fn a_perfect_first_stage_is_undefined() {
    let (_, exog, z) = data();
    let y = Mat::from_fn(12, 1, |i, _| {
        2.0 * *z.get(i, 0) - *z.get(i, 1) + *exog.get(i, 1)
    });
    for cov in [
        ScoreCovariance::Classical,
        ScoreCovariance::Hc(HcVariant::Hc1),
    ] {
        assert!(kleibergen_paap_lm(&y, &exog, &z, 0, cov).is_none());
        assert!(kleibergen_paap_f(&y, &exog, &z, 0, cov).is_none());
    }
}

/// 1観測だけのダミーはレバレッジが1で、HC2・HC3は定義できない(HC0・HC1・クラスターは定義できる)。
#[test]
fn hc2_and_hc3_are_undefined_when_a_leverage_is_one() {
    let (y, exog, z) = data();
    let exog_with_dummy = Mat::from_fn(12, 3, |i, j| {
        if j < 2 {
            *exog.get(i, j)
        } else if i == 4 {
            1.0
        } else {
            0.0
        }
    });
    for variant in [HcVariant::Hc2, HcVariant::Hc3] {
        let cov = ScoreCovariance::Hc(variant);
        assert!(kleibergen_paap_lm(&y, &exog_with_dummy, &z, 0, cov).is_none());
    }
    assert!(
        kleibergen_paap_lm(
            &y,
            &exog_with_dummy,
            &z,
            0,
            ScoreCovariance::Hc(HcVariant::Hc1)
        )
        .is_some()
    );
}

/// クラスター数がスコアの次元`q − k + 1`以下なら、LM・Wald Fとも未定義とする。Wald Fのスコアは
/// 合計が0でランク落ちし、LMはクラスター数がちょうど次元数だとデータに依らずその数になる。
#[test]
fn it_is_undefined_when_the_score_covariance_is_singular() {
    let (y, exog, z) = data();
    let two_labels: Vec<String> = (0..12).map(|i| ["a", "b"][i / 6].to_string()).collect();
    let two = GroupCodes::from_labels_without_keys(&two_labels);
    let cluster = ScoreCovariance::Cluster(&two);
    // 内生変数2個(自由度2): 2クラスターではLM・Wald Fとも定義できない。
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, cluster).is_none());
    assert!(kleibergen_paap_f(&y, &exog, &z, 0, cluster).is_none());
    // 3クラスター(自由度2より多い)なら両方定義できる。
    let three_labels: Vec<String> = (0..12)
        .map(|i| ["a", "b", "c"][i / 4].to_string())
        .collect();
    let three = GroupCodes::from_labels_without_keys(&three_labels);
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, ScoreCovariance::Cluster(&three)).is_some());
    assert!(kleibergen_paap_f(&y, &exog, &z, 0, ScoreCovariance::Cluster(&three)).is_some());
    // 内生変数1個(自由度3): 2クラスターではLMも定義できない。
    let one_endogenous = first_column(&y);
    assert!(kleibergen_paap_lm(&one_endogenous, &exog, &z, 0, cluster).is_none());
    // 1クラスター。
    let one = GroupCodes::from_labels_without_keys(&vec!["a".to_string(); 12]);
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, ScoreCovariance::Cluster(&one)).is_none());
    // 行数の合わないクラスター・並び。
    let short = GroupCodes::from_labels_without_keys(&vec!["a".to_string(); 5]);
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, ScoreCovariance::Cluster(&short)).is_none());
    let order = [0usize, 1, 2];
    assert!(
        kleibergen_paap_lm(
            &y,
            &exog,
            &z,
            0,
            ScoreCovariance::Hac {
                kernel: HacKernel::Bartlett,
                bandwidth: 1.0,
                order: &order
            }
        )
        .is_none()
    );
}

/// 大きいデータでも、クラスター数がちょうど`d`(= q − k + 1 = 3)ならLM・Wald Fとも`None`になる
/// (丸め誤差で巨大な値や、データに依らない値を返さない)。
#[test]
fn a_covariance_with_exactly_as_many_clusters_as_dimensions_is_undefined_for_large_n() {
    let (y, exog, z) = large_sample();
    let labels: Vec<String> = (0..240).map(|i| format!("g{}", i / 80)).collect();
    let three = GroupCodes::from_labels_without_keys(&labels);
    let cluster = ScoreCovariance::Cluster(&three);
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, cluster).is_none());
    assert!(kleibergen_paap_f(&y, &exog, &z, 0, cluster).is_none());
}

/// DKも時点数が次元以下なら、ラグの数やカーネルによらず未定義とする。
#[test]
fn dk_with_no_more_periods_than_dimensions_is_undefined() {
    let (y, exog, z) = large_sample();
    let labels: Vec<String> = (0..240).map(|i| format!("t{}", i % 3)).collect();
    let time = GroupCodes::from_labels_without_keys(&labels);
    for kernel in [
        HacKernel::Bartlett,
        HacKernel::Parzen,
        HacKernel::QuadraticSpectral,
    ] {
        for bandwidth in [0.0, 1.0, 2.0] {
            let cov = ScoreCovariance::Dk {
                time: &time,
                kernel,
                bandwidth,
            };
            assert!(kleibergen_paap_lm(&y, &exog, &z, 0, cov).is_none());
            assert!(kleibergen_paap_f(&y, &exog, &z, 0, cov).is_none());
        }
    }
}

/// `bandwidth >= n`は`resolve_hac_bandwidth`が拒否する設定で、ここでも未定義とする。
#[test]
fn hac_with_lags_not_below_the_number_of_rows_is_undefined() {
    let (y, exog, z) = data();
    let order: Vec<usize> = (0..12).collect();
    let hac = |bandwidth: usize| ScoreCovariance::Hac {
        kernel: HacKernel::Bartlett,
        bandwidth: bandwidth as f64,
        order: &order,
    };
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, hac(11)).is_some());
    assert!(kleibergen_paap_lm(&y, &exog, &z, 0, hac(12)).is_none());
}
