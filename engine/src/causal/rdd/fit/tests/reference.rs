//! R `rdrobust` 4.1.4の値との照合。
//!
//! 参照値は、`test_support`と同じ式で作ったデータに次を当てて得た
//! （行は`coef`の1行目と3行目、標準誤差・p値・信頼区間も同じ行）。
//!
//! ```r
//! rdrobust(y, x, c = cutoff, h = h, b = b, p = p, q = p + 1, kernel = kernel, vce = vce)
//! ```
//!
//! データ（`tied`は同じ値を作る版）は次のとおり。
//!
//! ```r
//! i <- 0:159
//! x <- 2 * ((i * 0.6180339887498949) %% 1) - 1
//! noise <- (i * 0.7548776662466927) %% 1 - 0.5
//! y <- 0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + (x >= 0.1) + 0.6 * noise * (1 + abs(x))
//! tied <- floor(x * 20) / 20
//! dyadic <- floor(x * 64) / 64       # 閾値0.125からの距離が帯域幅ちょうどの行がある
//! keep <- abs(x - 0.1) >= 0.15       # 閾値の近くの行を除く
//! ```
//!
//! `treated_side = Below`の参照値は、`running`と閾値の符号を反転して得た（左右の数は入れ替える）。

use crate::causal::rdd::test_support::{
    Data, Settings, data, donut_data, dyadic_data, fit, tied_data,
};
use crate::causal::rdd::{CovType, Kernel, PolynomialOrder, TreatedSide};

/// 各要素は順に`conventional`・`robust`の行、または閾値の`left`・`right`。
struct Expected {
    estimate: [f64; 2],
    std_error: [f64; 2],
    p_value: [f64; 2],
    conf_low: [f64; 2],
    conf_high: [f64; 2],
    n_obs: [usize; 2],
    n_effective: [usize; 2],
    n_unique: [usize; 2],
}

const NN: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.11540919413968566, 0.13957004320019867],
    p_value: [2.4729969409415674e-20, 2.1304732420839856e-13],
    conf_low: [0.8401429538147143, 0.7509397166743864],
    conf_high: [1.292538681811864, 1.2980442326605641],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC0: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.09706147448965215, 0.11437015178686424],
    p_value: [4.450756386811928e-28, 3.315613438613163e-19],
    conf_low: [0.8761038235272178, 0.8003305962588421],
    conf_high: [1.2565778120993605, 1.2486533530761084],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC1: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10025898853858325, 0.11816581977882903],
    p_value: [2.0294221878166504e-26, 4.323029367519438e-18],
    conf_low: [0.869836811151252, 0.7928912236973196],
    conf_high: [1.2628448244753263, 1.2560927256376309],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC2: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10342606719846663, 0.12317740073717222],
    p_value: [6.338601522771465e-25, 9.006016716815725e-17],
    conf_low: [0.8636294510416751, 0.7830687055133603],
    conf_high: [1.2690521845849032, 1.2659152438215902],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC3: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.11036073795098261, 0.13303600021992845],
    p_value: [4.358770141274975e-22, 1.351506243569356e-14],
    conf_low: [0.8500377461221006, 0.7637462055891528],
    conf_high: [1.2826438895044778, 1.2852377437457976],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const WIDE_H_NN: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.09596275192089103, 0.23929859306234003],
    p_value: [1.6658531304443153e-31, 0.00011087110793542934],
    conf_low: [0.9324981523250224, 0.45598721025847766],
    conf_high: [1.308665227569619, 1.3940204581650633],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const WIDE_H_HC1: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.08495048839483582, 0.19519116012191404],
    p_value: [9.886814326952846e-40, 2.1481391405853586e-06],
    conf_low: [0.9540817922243546, 0.5424361902722282],
    conf_high: [1.2870815876702866, 1.3075714781513126],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const WIDE_H_HC3: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.09025177378776593, 0.23563024051733214],
    p_value: [2.1353251774221238e-35, 8.649282801474378e-05],
    conf_low: [0.9436914637824434, 0.463177049129289],
    conf_high: [1.297471916112198, 1.3868306192942519],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const EPANECHNIKOV: Expected = Expected {
    estimate: [1.0799209634825204, 1.0362187933312281],
    std_error: [0.1129232841385339, 0.13927294859804995],
    p_value: [1.1404373504972193e-21, 1.00531877941807e-13],
    conf_low: [0.8585953935550109, 0.7632488300583521],
    conf_high: [1.30124653341003, 1.309188756604104],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const UNIFORM: Expected = Expected {
    estimate: [1.0835671370889837, 1.0434652702192864],
    std_error: [0.10768817503015393, 0.13958600648406644],
    p_value: [8.12622028531793e-24, 7.69524419836521e-14],
    conf_low: [0.8725021924690365, 0.7698817247647418],
    conf_high: [1.294632081708931, 1.317048815673831],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const QUADRATIC_NN: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.1379584116847358, 0.15838913460663004],
    p_value: [1.1306491591985943e-13, 1.3511158876057642e-10],
    conf_low: [0.7539016014711117, 0.7066278393400274],
    conf_high: [1.2946886380039755, 1.3275018380829504],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const QUADRATIC_HC2: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.12180604971713255, 0.1411837575204519],
    p_value: [4.127101763866046e-17, 5.854115326831393e-13],
    conf_low: [0.7855596491928687, 0.7403497587693673],
    conf_high: [1.2630305902822185, 1.2937799186536105],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const TIED_NN: Expected = Expected {
    estimate: [1.0558975581302366, 1.0013690972485974],
    std_error: [0.1259178445662515, 0.16237604467030378],
    p_value: [5.046467057261745e-17, 6.960851601352172e-10],
    conf_low: [0.8091031177694712, 0.683117897742735],
    conf_high: [1.302691998491002, 1.3196202967544597],
    n_obs: [88, 72],
    n_effective: [27, 33],
    n_unique: [22, 18],
};

const TIED_HC0: Expected = Expected {
    estimate: [1.0558975581302366, 1.0013690972485974],
    std_error: [0.11357065023326152, 0.14606094947206325],
    p_value: [1.440912817202737e-20, 7.089945368444786e-12],
    conf_low: [0.8333031739722485, 0.7150948967356288],
    conf_high: [1.2784919422882246, 1.287643297761566],
    n_obs: [88, 72],
    n_effective: [27, 33],
    n_unique: [22, 18],
};

const BELOW_NN: Expected = Expected {
    estimate: [-1.0663408178132916, -1.024491974667477],
    std_error: [0.11540919413968549, 0.13957004320019836],
    p_value: [2.472996940940746e-20, 2.1304732420835332e-13],
    conf_low: [-1.2925386818118663, -1.2980442326605652],
    conf_high: [-0.840142953814717, -0.7509397166743887],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const BELOW_TIED_HC1: Expected = Expected {
    estimate: [-0.40278649849692383, -0.265802819007531],
    std_error: [0.19305369981802778, 0.19289997245374121],
    p_value: [0.03694275230270074, 0.1682246454134641],
    conf_low: [-0.7811647972224649, -0.6438798176356322],
    conf_high: [-0.0244081997713827, 0.11227417962057024],
    n_obs: [92, 68],
    n_effective: [31, 29],
    n_unique: [23, 17],
};

const BELOW_TIED_NN: Expected = Expected {
    estimate: [-0.40278649849692383, -0.265802819007531],
    std_error: [0.12716060858405662, 0.15343040627097382],
    p_value: [0.0015373379285043918, 0.08320238749671306],
    conf_low: [-0.6520167115738695, -0.5665208894319881],
    conf_high: [-0.15355628541997807, 0.034915251416926085],
    n_obs: [92, 68],
    n_effective: [31, 29],
    n_unique: [23, 17],
};

const QUADRATIC_HC1: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.11655717821506595, 0.13340009520005713],
    p_value: [1.5235483670452427e-18, 2.4561187407672902e-14],
    conf_low: [0.7958472482963979, 0.7556054565851624],
    conf_high: [1.2527429911786894, 1.2785242208378154],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const EDGE_UNIFORM_NN: Expected = Expected {
    estimate: [0.5071883405996431, 0.4097743769131843],
    std_error: [0.17844165304671897, 0.20307269665290864],
    p_value: [0.00447864651043718, 0.04360476396546161],
    conf_low: [0.15744912728628202, 0.011759205230055858],
    conf_high: [0.8569275539130042, 0.8077895485963127],
    n_obs: [91, 69],
    n_effective: [20, 21],
    n_unique: [71, 54],
};

const EDGE_UNIFORM_HC1: Expected = Expected {
    estimate: [0.5071883405996431, 0.4097743769131843],
    std_error: [0.22967509813505396, 0.24083917176689526],
    p_value: [0.027224331460625938, 0.0888596347403642],
    conf_low: [0.057033420109234956, -0.062261725816386115],
    conf_high: [0.9573432610900513, 0.8818104796427547],
    n_obs: [91, 69],
    n_effective: [20, 21],
    n_unique: [71, 54],
};

const DONUT_NN: Expected = Expected {
    estimate: [1.1123545124046323, 1.3196247631723974],
    std_error: [0.5537889401145346, 0.9080274453371427],
    p_value: [0.04457687915477064, 0.1461439992663537],
    conf_low: [0.026948134743535856, -0.4600763266623147],
    conf_high: [2.197760890065729, 3.0993258530071097],
    n_obs: [77, 59],
    n_effective: [36, 35],
    n_unique: [77, 59],
};

const DONUT_HC0: Expected = Expected {
    estimate: [1.1123545124046323, 1.3196247631723974],
    std_error: [0.46970882907391204, 0.7718313270081604],
    p_value: [0.017875892419848598, 0.087315431765991],
    conf_low: [0.1917421241992847, -0.19313683990335373],
    conf_high: [2.03296690060998, 2.8323863662481488],
    n_obs: [77, 59],
    n_effective: [36, 35],
    n_unique: [77, 59],
};

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-8 * expected.abs(),
        "{label}: {actual:e} vs {expected:e}"
    );
}

fn check(data: &Data, settings: Settings, expected: &Expected) {
    let result = fit(data, settings).expect("the reference case is estimable");
    for (i, row) in [result.conventional(), result.robust()].iter().enumerate() {
        assert_close(row.estimate, expected.estimate[i], "estimate");
        assert_close(row.std_error, expected.std_error[i], "std_error");
        assert_close(row.inference.p_value, expected.p_value[i], "p_value");
        assert_close(row.inference.conf_low, expected.conf_low[i], "conf_low");
        assert_close(row.inference.conf_high, expected.conf_high[i], "conf_high");
    }
    for (actual, expected) in [
        (result.n_obs_by_side(), expected.n_obs),
        (result.n_effective(), expected.n_effective),
        (result.n_unique(), expected.n_unique),
    ] {
        assert_eq!([actual.left, actual.right], expected);
    }
}

fn with_cov(cov_type: CovType) -> Settings {
    Settings {
        cov_type,
        ..Settings::default()
    }
}

/// `h > b`（窓が`h`で決まり、ロバスト行の残差は`b`の外へ外挿した値を含む）。
fn wide_h(cov_type: CovType) -> Settings {
    Settings {
        bandwidth: 0.6,
        bias_bandwidth: 0.4,
        cov_type,
        ..Settings::default()
    }
}

fn quadratic(cov_type: CovType) -> Settings {
    Settings {
        order: PolynomialOrder::Quadratic,
        bandwidth: 0.6,
        bias_bandwidth: 0.8,
        cov_type,
        ..Settings::default()
    }
}

fn below(cov_type: CovType) -> Settings {
    Settings {
        treated_side: TreatedSide::Below,
        cov_type,
        ..Settings::default()
    }
}

#[test]
fn nearest_neighbor_variance_matches_rdrobust() {
    check(&data(), Settings::default(), &NN);
}

#[test]
fn heteroskedasticity_robust_variances_match_rdrobust() {
    for (cov_type, expected) in [
        (CovType::Hc0, &HC0),
        (CovType::Hc1, &HC1),
        (CovType::Hc2, &HC2),
        (CovType::Hc3, &HC3),
    ] {
        check(&data(), with_cov(cov_type), expected);
    }
}

#[test]
fn a_bandwidth_wider_than_the_bias_bandwidth_matches_rdrobust() {
    check(&data(), wide_h(CovType::Nn), &WIDE_H_NN);
    check(&data(), wide_h(CovType::Hc1), &WIDE_H_HC1);
    check(&data(), wide_h(CovType::Hc3), &WIDE_H_HC3);
}

#[test]
fn the_other_kernels_match_rdrobust() {
    for (kernel, expected) in [
        (Kernel::Epanechnikov, &EPANECHNIKOV),
        (Kernel::Uniform, &UNIFORM),
    ] {
        let settings = Settings {
            kernel,
            ..Settings::default()
        };
        check(&data(), settings, expected);
    }
}

#[test]
fn local_quadratic_matches_rdrobust() {
    check(&data(), quadratic(CovType::Nn), &QUADRATIC_NN);
    check(&data(), quadratic(CovType::Hc1), &QUADRATIC_HC1);
    check(&data(), quadratic(CovType::Hc2), &QUADRATIC_HC2);
}

#[test]
fn tied_values_of_the_running_variable_match_rdrobust() {
    check(&tied_data(), Settings::default(), &TIED_NN);
    check(&tied_data(), with_cov(CovType::Hc0), &TIED_HC0);
}

/// 閾値ちょうどの観測（4行）が左の処置側に入る。
#[test]
fn treatment_below_the_cutoff_matches_the_mirrored_design() {
    check(&data(), below(CovType::Nn), &BELOW_NN);
    check(&tied_data(), below(CovType::Hc1), &BELOW_TIED_HC1);
    check(&tied_data(), below(CovType::Nn), &BELOW_TIED_NN);
}

/// `uniform`は帯域幅ちょうどの距離の観測を含む（2進で表せる値なので、丸めで出入りしない）。
#[test]
fn observations_exactly_at_the_bandwidths_match_rdrobust() {
    for (cov_type, expected) in [
        (CovType::Nn, &EDGE_UNIFORM_NN),
        (CovType::Hc1, &EDGE_UNIFORM_HC1),
    ] {
        let settings = Settings {
            cutoff: 0.125,
            bandwidth: 0.25,
            bias_bandwidth: 0.5,
            kernel: Kernel::Uniform,
            cov_type,
            ..Settings::default()
        };
        check(&dyadic_data(), settings, expected);
    }
}

/// 閾値の近くに観測が無いと、切片は外挿になり当てはめの条件が悪くなる。
#[test]
fn a_gap_around_the_cutoff_matches_rdrobust() {
    check(&donut_data(), quadratic(CovType::Nn), &DONUT_NN);
    check(&donut_data(), quadratic(CovType::Hc0), &DONUT_HC0);
}
