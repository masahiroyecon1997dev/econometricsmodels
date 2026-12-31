//! 独立な計算・`sampleSelection`の値との照合（共有する参照値の作り方はハブのdoc）。
//!
//! 頑健な共分散の参照値（[`RobustReference`]）は、積み上げたモーメント条件をR 4.5で組み、ヤコビアンを
//! `numDeriv`の数値微分で求めたサンドイッチ分散。`hc0`はR `momentfit` 1.0.1の丁度識別のGMMとも
//! 照合した（相対差は`1e-7`以内。`momentfit`も数値微分を使う）。クラスターは行番号（0始まり）を
//! 15で割った余り。`sampleSelection`のtwo-stepには頑健な共分散が無い。

use super::*;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::shared::group_codes::GroupCodes;

/// 頑健な共分散の参照値。`cov`は行ごとに並べた分散共分散行列（`Reference::cov`と同じ並び）。
struct RobustReference {
    cov: &'static [f64],
    wald: f64,
}

fn assert_relative(actual: f64, expected: f64, rtol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= rtol * expected.abs(),
        "{what}: {actual} vs {expected} (rel {:e})",
        (actual - expected).abs() / expected.abs()
    );
}

fn check(
    reference: &Reference,
    x: &[&'static str],
    x_select: &[&'static str],
    include_intercept: bool,
) {
    let data = generate(
        reference.seed,
        reference.n,
        reference.true_rho,
        include_intercept,
    );
    let est = HeckmanEstimator::fit(input_with(&data, x, x_select, include_intercept), options())
        .unwrap();
    assert_eq!(est.n_selected(), reference.n_selected);

    let p = reference.params.len();
    assert_eq!(est.params().len(), p);
    for (j, &expected) in reference.params.iter().enumerate() {
        assert_relative(est.params()[j], expected, 1e-8, &format!("params[{j}]"));
    }
    // 共分散は、ほぼ0の非対角があるので、対角の大きさに対する相対誤差で比べる。
    for i in 0..p {
        for j in 0..p {
            let scale = (reference.cov[i * p + i] * reference.cov[j * p + j]).sqrt();
            let actual = *est.cov_params().get(i, j);
            let expected = reference.cov[i * p + j];
            assert!(
                (actual - expected).abs() <= 1e-8 * scale,
                "cov[{i},{j}]: {actual} vs {expected}"
            );
        }
    }
    assert_relative(est.sigma(), reference.sigma, 1e-8, "sigma");
    assert_relative(est.rho(), reference.rho, 1e-8, "rho");
    assert_relative(est.wald_statistic(), reference.wald, 1e-8, "wald");
    assert_relative(
        est.selection_bias_statistic(),
        reference.bias_z,
        1e-8,
        "bias_z",
    );
    // 裾のp値は統計量の誤差が`z²`倍に拡大されるので緩める。
    assert_relative(est.wald_p_value(), reference.wald_p, 1e-6, "wald_p");
    assert_relative(
        est.selection_bias_p_value(),
        reference.bias_p,
        1e-6,
        "bias_p",
    );

    if let Some(other) = &reference.sample_selection {
        for (j, &expected) in other.params.iter().enumerate() {
            assert_relative(est.params()[j], expected, 1e-7, &format!("R params[{j}]"));
        }
        for (j, &expected) in other.std_errors.iter().enumerate() {
            assert_relative(est.std_errors()[j], expected, 1e-7, &format!("R se[{j}]"));
        }
        assert_relative(est.sigma(), other.sigma, 1e-7, "R sigma");
        assert_relative(est.rho(), other.rho, 1e-7, "R rho");
    }
}

const X: [&str; 2] = ["x1", "x2"];
const X_SELECT: [&str; 2] = ["x1", "z1"];

#[test]
fn ordinary_case_matches_the_references() {
    check(&ORDINARY, &X, &X_SELECT, true);
}

#[test]
fn truncated_cases_match_the_independent_computation() {
    check(&TRUNCATED_POSITIVE, &X, &X_SELECT, true);
    check(&TRUNCATED_NEGATIVE, &X, &X_SELECT, true);
}

#[test]
fn model_without_intercepts_matches_the_references() {
    check(&NO_INTERCEPT, &X, &X_SELECT, false);
}

/// 2つの式の列数が違う場合（係数の並べ替えの確認）。
#[test]
fn unequal_numbers_of_regressors_match_the_references() {
    check(&NARROW_SELECTION, &X, &["z1"], true);
    check(&WIDE_SELECTION, &["x1"], &["x1", "x2", "z1"], true);
}

/// 頑健な共分散を、参照値の行列・Wald統計量と照合する。係数は`cov_type`に依らない。
fn check_robust(
    reference: &Reference,
    x: &[&'static str],
    x_select: &[&'static str],
    include_intercept: bool,
    cov_type: HeckmanCovType,
    robust: &RobustReference,
) {
    let data = generate(
        reference.seed,
        reference.n,
        reference.true_rho,
        include_intercept,
    );
    let mut fit_options = options();
    fit_options.cov_type = cov_type;
    let est = HeckmanEstimator::fit(
        input_with(&data, x, x_select, include_intercept),
        fit_options,
    )
    .unwrap();

    let p = reference.params.len();
    for (j, &expected) in reference.params.iter().enumerate() {
        assert_relative(est.params()[j], expected, 1e-8, &format!("params[{j}]"));
    }
    for i in 0..p {
        for j in 0..p {
            let scale = (robust.cov[i * p + i] * robust.cov[j * p + j]).sqrt();
            let actual = *est.cov_params().get(i, j);
            let expected = robust.cov[i * p + j];
            assert!(
                (actual - expected).abs() <= 1e-8 * scale,
                "cov[{i},{j}]: {actual} vs {expected}"
            );
        }
        let z = reference.params[i] / robust.cov[i * p + i].sqrt();
        assert_relative(est.test_stats()[i], z, 1e-8, &format!("z[{i}]"));
    }
    assert_relative(est.wald_statistic(), robust.wald, 1e-8, "wald");
}

/// 行番号を15で割った余りのクラスター。
fn clusters(n: usize) -> HeckmanCovType {
    let labels: Vec<String> = (0..n).map(|i| (i % 15).to_string()).collect();
    HeckmanCovType::Cluster {
        groups: Some(GroupCodes::from_labels(&labels)),
    }
}

#[test]
fn hc0_matches_the_stacked_moment_sandwich() {
    let hc0 = || HeckmanCovType::Hc0;
    check_robust(&ORDINARY, &X, &X_SELECT, true, hc0(), &ORDINARY_HC0);
    check_robust(
        &NO_INTERCEPT,
        &X,
        &X_SELECT,
        false,
        hc0(),
        &NO_INTERCEPT_HC0,
    );
    check_robust(
        &WIDE_SELECTION,
        &["x1"],
        &["x1", "x2", "z1"],
        true,
        hc0(),
        &WIDE_HC0,
    );
    // `ρ`の丸めは、サンドイッチ分散に影響しない（丸めない係数の`β_λ`で作る）。
    check_robust(
        &TRUNCATED_NEGATIVE,
        &X,
        &X_SELECT,
        true,
        hc0(),
        &TRUNCATED_NEGATIVE_HC0,
    );
}

#[test]
fn cluster_matches_the_stacked_moment_sandwich() {
    check_robust(
        &ORDINARY,
        &X,
        &X_SELECT,
        true,
        clusters(ORDINARY.n),
        &ORDINARY_CLUSTER,
    );
    check_robust(
        &NO_INTERCEPT,
        &X,
        &X_SELECT,
        false,
        clusters(NO_INTERCEPT.n),
        &NO_INTERCEPT_CLUSTER,
    );
    check_robust(
        &WIDE_SELECTION,
        &["x1"],
        &["x1", "x2", "z1"],
        true,
        clusters(WIDE_SELECTION.n),
        &WIDE_CLUSTER,
    );
}

#[rustfmt::skip]
const ORDINARY_HC0: RobustReference = RobustReference {
    cov: &[
        0.01121133052482566, -0.0015104353377791862, 0.0009129317944664714, 0.00169306363747244, -0.0003135377324248828, 0.0008923532232232309, -0.011949378621200322,
        -0.0015104353377791858, 0.010646323761872013, 0.0009604798822286903, -0.00030197659192584674, 0.003835015599275638, -2.670315275426485e-05, 0.0030583461443630224,
        0.0009129317944664711, 0.0009604798822286903, 0.006473115463422651, 0.00014010713232600277, -0.0002328501386362534, -0.0009472811874093214, 0.00018288488826430794,
        0.0016930636374724401, -0.0003019765919258464, 0.00014010713232600269, 0.012770220911754306, 0.002952099397827051, 0.0025769090034730296, 0.0022719144109446428,
        -0.0003135377324248825, 0.0038350155992756393, -0.00023285013863625338, 0.0029520993978270505, 0.014884880023933865, 0.0019980722541621146, -0.0004570393166578278,
        0.0008923532232232301, -2.6703152754264416e-05, -0.0009472811874093213, 0.00257690900347303, 0.001998072254162114, 0.02118676504326786, 0.0006361001354928952,
        -0.011949378621200327, 0.003058346144363026, 0.00018288488826430742, 0.002271914410944643, -0.0004570393166578287, 0.0006361001354928931, 0.03017621729695273,
    ],
    wald: 51.37399429981474,
};

#[rustfmt::skip]
const ORDINARY_CLUSTER: RobustReference = RobustReference {
    cov: &[
        0.011536426107079976, 0.0029531872151667034, -0.0009544497425867284, 0.003939525495980441, 0.0011547519595754166, 0.0036487221641627976, -0.011474024667221113,
        0.0029531872151667073, 0.007571885424048742, -0.0009239600912926888, 0.0004731156605589772, 0.002368532280694449, -0.005658374896059998, 0.0009095542574120378,
        -0.0009544497425867291, -0.0009239600912926888, 0.0059186282969808275, 0.0010655750138456885, -0.0010842375994015772, -0.0015729297352562127, 0.0037222068171996864,
        0.003939525495980441, 0.0004731156605589771, 0.0010655750138456887, 0.012705831037354176, 0.0012706820483526001, 0.004857945563656162, 0.0015961432060251374,
        0.001154751959575417, 0.002368532280694449, -0.0010842375994015768, 0.0012706820483526005, 0.011789489504634806, -0.006330326478165959, -0.004028436689686816,
        0.003648722164162795, -0.005658374896059996, -0.001572929735256212, 0.0048579455636561615, -0.0063303264781659615, 0.029137344900328474, -0.00894743975756519,
        -0.011474024667221099, 0.0009095542574120378, 0.003722206817199687, 0.0015961432060251366, -0.004028436689686816, -0.008947439757565193, 0.03135327812439988,
    ],
    wald: 54.03916876404423,
};

#[rustfmt::skip]
const NO_INTERCEPT_HC0: RobustReference = RobustReference {
    cov: &[
        0.007801028178685616, 0.0022115129827335643, 0.0034537313852508853, 0.0002554244665174693, 0.0013914766789116938,
        0.0022115129827335643, 0.008720825848269158, 0.0006417378819197889, -4.215645769848768e-06, 0.0019455525122593332,
        0.0034537313852508853, 0.000641737881919789, 0.009274727165499328, 0.0005560774510321878, -0.0014543628071281662,
        0.00025542446651746927, -4.215645769848714e-06, 0.000556077451032188, 0.008431759843815084, -0.002327649311894207,
        0.0013914766789116938, 0.001945552512259333, -0.001454362807128166, -0.002327649311894206, 0.01714023599496624,
    ],
    wald: 94.89059393115697,
};

#[rustfmt::skip]
const NO_INTERCEPT_CLUSTER: RobustReference = RobustReference {
    cov: &[
        0.009110702263954999, 0.0032074392680396103, 0.005594476031202469, -8.045012020961864e-05, 0.0015706721884558715,
        0.0032074392680396103, 0.010333580184525331, 0.006339653051418232, -0.001744970298932536, -0.0007985260129583841,
        0.005594476031202469, 0.0063396530514182306, 0.010722726904691698, -0.002718832703352474, 0.0008011519758419531,
        -8.045012020961879e-05, -0.001744970298932536, -0.0027188327033524735, 0.008012451294302326, -0.0018827984963298925,
        0.0015706721884558715, -0.0007985260129583845, 0.0008011519758419532, -0.0018827984963298925, 0.012494378776685196,
    ],
    wald: 88.20027663181045,
};

#[rustfmt::skip]
const WIDE_HC0: RobustReference = RobustReference {
    cov: &[
        0.013978761650042519, -0.0023393789847554174, 0.001097773044446189, -0.0008782340687237052, -0.00462263342404305, 0.0012469784082407773, -0.015444021472147497,
        -0.0023393789847554153, 0.01154082334221867, -2.1285743888755753e-05, 0.004224687823210338, 0.0013448440542991357, -0.0004693415323246187, 0.003882373337216102,
        0.0010977730444461887, -2.128574388875551e-05, 0.013105678171504, 0.003081680341430467, 0.0022822191055945043, 0.002495301948329542, 0.003421504781517271,
        -0.0008782340687237054, 0.00422468782321034, 0.0030816803414304666, 0.014876129037974393, 0.0010063560502330147, 0.0020188014008779174, 0.0010894424066671426,
        -0.00462263342404305, 0.0013448440542991357, 0.0022822191055945043, 0.0010063560502330147, 0.013253495854583927, 0.00010099861879211969, 0.009169872932822901,
        0.0012469784082407773, -0.0004693415323246185, 0.0024953019483295417, 0.0020188014008779174, 0.0001009986187921199, 0.02107198680599146, 0.000235706898600644,
        -0.01544402147214749, 0.0038823733372161046, 0.0034215047815172707, 0.001089442406667143, 0.009169872932822901, 0.00023570689860064455, 0.034132975385804204,
    ],
    wald: 34.0453633895358,
};

#[rustfmt::skip]
const WIDE_CLUSTER: RobustReference = RobustReference {
    cov: &[
        0.015382019618014128, 0.0016959382252451523, 0.0053502249425355095, 0.0020464412705958964, -0.008095221689950154, 0.005506362409330197, -0.015903305638519466,
        0.001695938225245155, 0.011394162064559179, -0.001849731352476916, 0.0039968968772107205, -0.002953345611251802, -0.008053271136523174, 0.0012080187438425637,
        0.0053502249425355095, -0.0018497313524769154, 0.011986469167888952, 0.00050244538187853, -0.00290048415354108, 0.00449135195537882, -0.0015199754956967161,
        0.0020464412705958955, 0.003996896877210723, 0.0005024453818785302, 0.010860819501372512, -0.0033168283090760473, -0.006420670878497504, -0.004836100250054059,
        -0.008095221689950157, -0.0029533456112518014, -0.00290048415354108, -0.0033168283090760473, 0.007916753577923754, -0.0032039732337660934, 0.00787752500646757,
        0.005506362409330197, -0.008053271136523172, 0.0044913519553788205, -0.006420670878497504, -0.0032039732337660943, 0.028672660821019078, -0.011093362644834839,
        -0.015903305638519452, 0.0012080187438425608, -0.0015199754956967178, -0.00483610025005406, 0.007877525006467564, -0.01109336264483484, 0.031002331391706654,
    ],
    wald: 34.48358223044749,
};

#[rustfmt::skip]
const TRUNCATED_NEGATIVE_HC0: RobustReference = RobustReference {
    cov: &[
        0.0494576510976848, -0.013557642956993354, 0.0012951788738707975, -0.009956841505347785, -0.008506186218242498, -0.027802806144328954, -0.05896121310065833,
        -0.013557642956993354, 0.01130916952376071, 0.0016857333195404558, 0.002285473944152621, -0.003902925388129295, 0.008830445406176939, 0.017304018763378514,
        0.001295178873870798, 0.0016857333195404553, 0.015822341100213425, 0.0006344108409384213, -0.0013781805814919472, -0.0015282910581250885, 0.0009860606747408192,
        -0.009956841505347787, 0.0022854739441526216, 0.0006344108409384213, 0.020945829587298306, 0.0032797026757936387, 0.005683631593709184, -0.0037900320006597106,
        -0.008506186218242498, -0.0039029253881292967, -0.0013781805814919476, 0.0032797026757936387, 0.02504790403813259, 0.01488254009318256, 0.016771373390778693,
        -0.02780280614432895, 0.008830445406176939, -0.0015282910581250883, 0.005683631593709185, 0.014882540093182555, 0.036278522959529845, 0.04418063881853994,
        -0.0589612131006583, 0.017304018763378504, 0.000986060674740818, -0.0037900320006597097, 0.016771373390778686, 0.04418063881853993, 0.10098247978467262,
    ],
    wald: 36.60617774211542,
};
