//! クラスターロバスト分散（`cov_type`の`Cluster`）。
//!
//! 参照値はR `rdrobust` 4.1.4の`vce = "cr1"`。データは`reference.rs`の冒頭と同じで、クラスターは次のとおり。
//!
//! ```r
//! g29 <- i %% 29                                   # 閾値をまたぐ
//! g13 <- i %% 13                                   # 窓の中のクラスターが少ない
//! blocks <- floor(sqrt(i))                         # 大きさが違う
//! values <- match(tied, sort(unique(tied)))        # `running`の値をクラスターにする
//! rdrobust(y, x, c = cutoff, h = h, b = b, p = p, kernel = kernel, vce = "cr1", cluster = g)
//! ```
//!
//! `AUTO_`で始まる参照値は`h`と`b`を渡さずに得た。

use super::{Expected, assert_close, check};
use crate::causal::common::CausalError;
use crate::causal::rdd::test_support::{Data, Settings, clustered_data, data, fit, tied_data};
use crate::causal::rdd::{BySide, CovType, Kernel, PolynomialOrder, RddEstimator};
use crate::shared::error::{ClusterSetting, CommonError};
use crate::shared::group_codes::GroupCodes;

fn clusters(labels: impl IntoIterator<Item = usize>) -> CovType {
    let labels: Vec<String> = labels.into_iter().map(|g| g.to_string()).collect();
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&labels)),
    }
}

/// `data()`の160行を`m`個のクラスターに順に割り当てる。
fn modulo(m: usize) -> CovType {
    clusters((0..160).map(|i| i % m))
}

fn blocks() -> CovType {
    clusters((0..160_usize).map(usize::isqrt))
}

/// `running`の値ごとのクラスター。
fn by_value(data: &Data) -> CovType {
    clusters(data.running.iter().map(|x| (x * 20.0 + 100.0) as usize))
}

fn given(cov_type: CovType) -> Settings {
    Settings {
        cov_type,
        ..Settings::default()
    }
}

fn automatic(cov_type: CovType) -> Settings {
    Settings {
        automatic: true,
        cov_type,
        ..Settings::default()
    }
}

#[test]
fn cluster_variances_match_rdrobust() {
    for (cov_type, expected) in [
        (modulo(29), &CLUSTER_29),
        (modulo(13), &CLUSTER_13),
        (blocks(), &CLUSTER_UNEQUAL),
    ] {
        check(&data(), given(cov_type), expected);
    }
    let wide_h = Settings {
        bandwidth: 0.6,
        bias_bandwidth: 0.4,
        ..given(modulo(29))
    };
    check(&data(), wide_h, &CLUSTER_WIDE_H);
    let quadratic = Settings {
        order: PolynomialOrder::Quadratic,
        bandwidth: 0.6,
        bias_bandwidth: 0.8,
        ..given(modulo(29))
    };
    check(&data(), quadratic, &CLUSTER_QUADRATIC);
    let tied = tied_data();
    let cov_type = by_value(&tied);
    check(&tied, given(cov_type), &CLUSTER_BY_VALUE);
}

#[test]
fn the_selected_bandwidths_match_rdrobust_with_clusters() {
    for (cov_type, expected) in [
        (modulo(29), &AUTO_CLUSTER_29),
        (modulo(13), &AUTO_CLUSTER_13),
        (blocks(), &AUTO_CLUSTER_UNEQUAL),
    ] {
        check(&data(), automatic(cov_type), expected);
    }
    for (kernel, expected) in [
        (Kernel::Epanechnikov, &AUTO_CLUSTER_EPANECHNIKOV),
        (Kernel::Uniform, &AUTO_CLUSTER_UNIFORM),
    ] {
        let settings = Settings {
            kernel,
            ..automatic(modulo(29))
        };
        check(&data(), settings, expected);
    }
    let quadratic = Settings {
        order: PolynomialOrder::Quadratic,
        ..automatic(modulo(29))
    };
    check(&data(), quadratic, &AUTO_CLUSTER_QUADRATIC);
    let tied = tied_data();
    let cov_type = by_value(&tied);
    check(&tied, automatic(cov_type), &AUTO_CLUSTER_BY_VALUE);
    check(
        &clustered_data(),
        automatic(modulo(29)),
        &AUTO_CLUSTER_MASS_POINTS,
    );
    let edge = Settings {
        cutoff: 0.8,
        ..automatic(modulo(29))
    };
    check(&data(), edge, &AUTO_CLUSTER_EDGE);
}

#[test]
fn the_result_counts_all_clusters_and_those_within_the_bandwidth() {
    let result = fit(&data(), given(modulo(29))).unwrap();
    assert_eq!(result.n_clusters(), Some(29));
    // `h = 0.4`の窓の値（左右別）。`rdrobust`の`n_clust`（片側全体の26と24）ではない。
    assert_eq!(
        result.n_effective_clusters(),
        Some(BySide {
            left: 15,
            right: 16
        })
    );
    assert_eq!(result.cov_type(), &modulo(29));

    let without = fit(&data(), Settings::default()).unwrap();
    assert_eq!(without.n_clusters(), None);
    assert_eq!(without.n_effective_clusters(), None);
}

fn assert_same_std_errors(a: &RddEstimator, b: &RddEstimator) {
    for (a, b) in [
        (a.conventional(), b.conventional()),
        (a.robust(), b.robust()),
    ] {
        assert_close(b.estimate, a.estimate, "estimate");
        assert_close(b.std_error, a.std_error, "std_error");
    }
}

/// 観測ごとに別のクラスターなら、補正`G/(G-1) * (n-1)/(n-k)`は`n/(n-k)`になる。
#[test]
fn one_cluster_per_observation_equals_hc1() {
    for automatic_selection in [false, true] {
        let settings = |cov_type| Settings {
            automatic: automatic_selection,
            cov_type,
            ..Settings::default()
        };
        assert_same_std_errors(
            &fit(&data(), settings(CovType::Hc1)).unwrap(),
            &fit(&data(), settings(clusters(0..160))).unwrap(),
        );
    }
}

/// クラスターが閾値をまたいでも左右は独立に扱うので、左右で番号を分けても結果は同じ。
#[test]
fn clusters_spanning_the_cutoff_are_treated_side_by_side() {
    let data = data();
    let split = clusters(
        data.running
            .iter()
            .enumerate()
            .map(|(i, &x)| i % 29 + if x < 0.1 { 100 } else { 0 }),
    );
    let shared = fit(&data, given(modulo(29))).unwrap();
    let separate = fit(&data, given(split)).unwrap();
    assert_same_std_errors(&shared, &separate);
    assert_eq!(separate.n_clusters(), Some(50));
}

#[test]
fn the_cluster_codes_must_be_given_for_every_row() {
    let missing = fit(&data(), given(CovType::Cluster { groups: None }));
    assert!(matches!(
        missing,
        Err(CausalError::Common(CommonError::MissingClusterColumn {
            setting: ClusterSetting::CovType
        }))
    ));
    let short = fit(&data(), given(clusters(0..159)));
    assert!(matches!(
        short,
        Err(CausalError::Common(CommonError::ClusterDimensionMismatch {
            groups_rows: 159,
            n: 160
        }))
    ));
    for automatic_selection in [false, true] {
        let one = fit(
            &data(),
            Settings {
                automatic: automatic_selection,
                ..given(clusters([7; 160]))
            },
        );
        assert!(matches!(
            one,
            Err(CausalError::Common(CommonError::InsufficientClusters {
                g: 1,
                ..
            }))
        ));
    }
}

/// 閾値0の左右に12行ずつ。左は`left`個のクラスター、右は全て別のクラスター。
fn few_on_the_left(left: usize) -> (Data, CovType) {
    let running: Vec<f64> = (1..=12)
        .map(|i| -f64::from(i))
        .chain((1..=12).map(f64::from))
        .collect();
    let y = (0..)
        .zip(&running)
        .map(|(i, x): (i32, &f64)| 0.1 * x + f64::from(i * 7 % 5) * 0.3)
        .collect();
    let cov_type = clusters((0..12).map(|i| i % left).chain(100..112));
    (Data { y, running }, cov_type)
}

fn wide(cov_type: CovType, order: PolynomialOrder, h: f64, b: f64) -> Settings {
    Settings {
        cutoff: 0.0,
        order,
        bandwidth: h,
        bias_bandwidth: b,
        ..given(cov_type)
    }
}

/// 片側のクラスターは、行の当てはめの係数の数より多く要る。
#[test]
fn a_window_needs_more_clusters_than_coefficients() {
    use PolynomialOrder::{Linear, Quadratic};
    for (order, n_clusters, h, b, option, min_clusters) in [
        // 通常の行は次数+1個の係数。
        (Linear, 2, 20.0, 20.0, "bandwidth", 3),
        (Quadratic, 3, 20.0, 20.0, "bandwidth", 4),
        // ロバスト行は次数+2個の係数で、広いほうの幅を案内する。
        (Linear, 3, 20.0, 20.0, "bias_bandwidth", 4),
        (Linear, 3, 20.0, 15.0, "bandwidth", 4),
        (Quadratic, 4, 20.0, 20.0, "bias_bandwidth", 5),
    ] {
        let (data, cov_type) = few_on_the_left(n_clusters);
        let result = fit(&data, wide(cov_type, order, h, b));
        assert_eq!(
            result.unwrap_err(),
            CausalError::WindowClusterCountTooSmall {
                side: "left",
                option,
                n_clusters,
                min_clusters,
            },
            "{order:?} {n_clusters}"
        );
    }
    for (order, n_clusters) in [(Linear, 4), (Quadratic, 5)] {
        let (data, cov_type) = few_on_the_left(n_clusters);
        let result = fit(&data, wide(cov_type, order, 20.0, 20.0)).unwrap();
        assert!(result.robust().std_error > 0.0);
    }
}

/// 自動選択の途中の当てはめは、クラスターが2つあれば進む。
#[test]
fn the_selection_needs_two_clusters_in_every_preliminary_window() {
    let (data, cov_type) = few_on_the_left(1);
    let result = fit(
        &data,
        Settings {
            cutoff: 0.0,
            ..automatic(cov_type)
        },
    );
    assert_eq!(
        result.unwrap_err(),
        CausalError::BandwidthSelectionClusterCountTooSmall {
            side: "left",
            n_clusters: 1,
            min_clusters: 2,
        }
    );
}

/// 途中の当てはめを通っても、選んだ幅の窓には最後の当てはめの数が要る。利用者は幅を指定して
/// いないので、幅を広げる案内はしない。
#[test]
fn a_selected_bandwidth_with_too_few_clusters_is_a_selection_failure() {
    for (m, min_clusters) in [(2, 3), (3, 4)] {
        let result = fit(&data(), automatic(modulo(m)));
        assert!(
            matches!(
                result,
                Err(CausalError::BandwidthSelectionClusterCountTooSmall {
                    n_clusters,
                    min_clusters: min,
                    ..
                }) if n_clusters == m && min == min_clusters
            ),
            "{m} {result:?}"
        );
    }
}

/// どのクラスターも同じ観測の写しなら、クラスターごとのスコアの和は数学的に0になる。丸め誤差の
/// 標準誤差でp値0を返さない。行が多いと、丸め誤差は`ω`の2乗和から見積もる大きさを超える
/// （和の中の`|ω|`を足してから2乗する尺度の回帰ガード）。
#[test]
fn clusters_that_repeat_the_same_observations_give_no_inference() {
    for (copies, per_side) in [(5_u32, 20_u32), (30, 5_000)] {
        let half: Vec<f64> = (1..=per_side)
            .map(|i| f64::from(i) / f64::from(per_side + 1))
            .collect();
        let running: Vec<f64> = half.iter().map(|x| -x).chain(half.clone()).collect();
        let y: Vec<f64> = running
            .iter()
            .map(|x| 1.0 + x + (x * 37.0).sin() + 3.0 * (x * 91.0).cos())
            .collect();
        let n = running.len();
        let copies = copies as usize;
        let data = Data {
            y: y.repeat(copies),
            running: running.repeat(copies),
        };
        let cov_type = clusters((0..n * copies).map(|i| i / n));
        for automatic_selection in [false, true] {
            let result = fit(
                &data,
                Settings {
                    automatic: automatic_selection,
                    cutoff: 0.0,
                    bandwidth: 0.8,
                    bias_bandwidth: 0.9,
                    ..given(cov_type.clone())
                },
            );
            assert!(
                matches!(result, Err(CausalError::Common(CommonError::PerfectFit))),
                "{copies} {per_side} {automatic_selection} {result:?}"
            );
        }
    }
}

const CLUSTER_29: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10807243812101383, 0.12489019865875917],
    p_value: [5.792250877925711e-23, 2.3418523368075506e-16],
    conf_low: [0.8545227313746685, 0.7797116832742548],
    conf_high: [1.2781589042519097, 1.2692722660606957],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const CLUSTER_13: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.11793658531621505, 0.1575516818704395],
    p_value: [1.5433060770821334e-19, 7.895547698951857e-11],
    conf_low: [0.8351893581338723, 0.7156963524977017],
    conf_high: [1.297492277492706, 1.3332875968372488],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const CLUSTER_UNEQUAL: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10104490550773217, 0.10186819070048304],
    p_value: [4.912841376197406e-26, 8.553553330355556e-24],
    conf_low: [0.8682964421968812, 0.8248339897242705],
    conf_high: [1.264385193429697, 1.22414995961068],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const CLUSTER_WIDE_H: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.09399885281253224, 0.16265117064587228],
    p_value: [9.174694921670883e-33, 1.2925962733482029e-08],
    conf_low: [0.936347323846676, 0.6062133977025824],
    conf_high: [1.3048160560479654, 1.2437942707209584],
    bandwidths: [0.6, 0.4],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const CLUSTER_QUADRATIC: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.12236194769702909, 0.13511058846574192],
    p_value: [5.711841027031178e-17, 5.166276537532116e-14],
    conf_low: [0.7844701091731928, 0.752252951388622],
    conf_high: [1.2641201303018943, 1.2818767260343558],
    bandwidths: [0.6, 0.8],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const CLUSTER_BY_VALUE: Expected = Expected {
    estimate: [1.0558975581302366, 1.0013690972485974],
    std_error: [0.05722608502125575, 0.07167989953576011],
    p_value: [5.087446559372532e-76, 2.3758474310387306e-44],
    conf_low: [0.9437364925123483, 0.8608790757430582],
    conf_high: [1.168058623748125, 1.1418591187541365],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [27, 33],
    n_unique: [22, 18],
};

const AUTO_CLUSTER_29: Expected = Expected {
    estimate: [1.0303734428954892, 0.9926387683574999],
    std_error: [0.11397628031922315, 0.12708797489275228],
    p_value: [1.5632175603957356e-19, 5.689708125737221e-15],
    conf_low: [0.8069840383779705, 0.7435509146995748],
    conf_high: [1.2537628474130078, 1.2417266220154248],
    bandwidths: [0.29333339002144126, 0.4409210335575084],
    n_obs: [88, 72],
    n_effective: [23, 24],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_13: Expected = Expected {
    estimate: [1.0248521942497062, 1.0004732584003984],
    std_error: [0.1447102217922083, 0.16552518439210842],
    p_value: [1.4198661153749047e-12, 1.5011975237873135e-09],
    conf_low: [0.7412253713421747, 0.6760498584575144],
    conf_high: [1.3084790171572376, 1.3248966583432824],
    bandwidths: [0.2631444471512923, 0.5239092855794067],
    n_obs: [88, 72],
    n_effective: [20, 22],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_UNEQUAL: Expected = Expected {
    estimate: [1.0329724798240625, 0.991562413315311],
    std_error: [0.10030835538512366, 0.10598703762012085],
    p_value: [7.196352859832554e-25, 8.320015950761407e-21],
    conf_low: [0.8363717159207757, 0.7838316367517824],
    conf_high: [1.2295732437273492, 1.1992931898788397],
    bandwidths: [0.3053668143552715, 0.427824500710863],
    n_obs: [88, 72],
    n_effective: [24, 25],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_EPANECHNIKOV: Expected = Expected {
    estimate: [1.0417423089262101, 1.0089957524163524],
    std_error: [0.11565363311544555, 0.12921241506022252],
    p_value: [2.1093655820627676e-19, 5.772848890739309e-15],
    conf_low: [0.815065353338728, 0.7557440725428755],
    conf_high: [1.2684192645136922, 1.2622474322898294],
    bandwidths: [0.2775349945847682, 0.4230883309998831],
    n_obs: [88, 72],
    n_effective: [22, 23],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_UNIFORM: Expected = Expected {
    estimate: [1.05863187200784, 1.0000204254605025],
    std_error: [0.12889341634724494, 0.1373032939755783],
    p_value: [2.1530822935352591e-16, 3.2576325167411115e-13],
    conf_low: [0.8060054181229137, 0.7309109143096537],
    conf_high: [1.3112583258927664, 1.2691299366113513],
    bandwidths: [0.20121678005303598, 0.36302143657429525],
    n_obs: [88, 72],
    n_effective: [16, 17],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_QUADRATIC: Expected = Expected {
    estimate: [0.97806074741508, 0.954655147636549],
    std_error: [0.12643314589005458, 0.13341242534819572],
    p_value: [1.0275988959599111e-14, 8.32658759194845e-13],
    conf_low: [0.7302563350184748, 0.6931715988639469],
    conf_high: [1.2258651598116852, 1.2161386964091512],
    bandwidths: [0.3949390648729403, 0.5131199373665978],
    n_obs: [88, 72],
    n_effective: [31, 32],
    n_unique: [88, 72],
};

const AUTO_CLUSTER_BY_VALUE: Expected = Expected {
    estimate: [1.0395307468786843, 1.0061252438046016],
    std_error: [0.05040390926882612, 0.05931663062465392],
    p_value: [1.671150743321195e-94, 1.5706656277423322e-64],
    conf_low: [0.9407409000317605, 0.8898667840960143],
    conf_high: [1.138320593725608, 1.1223837035131887],
    bandwidths: [0.30782559229670187, 0.5205178056165739],
    n_obs: [88, 72],
    n_effective: [24, 29],
    n_unique: [22, 18],
};

const AUTO_CLUSTER_MASS_POINTS: Expected = Expected {
    estimate: [0.9639861324799867, 0.9687680140342236],
    std_error: [0.03834499627341578, 0.04901953185054362],
    p_value: [1.8263974917638446e-139, 6.213287256203714e-87],
    conf_low: [0.8888313207967692, 0.8726914970681441],
    conf_high: [1.0391409441632042, 1.0648445310003032],
    bandwidths: [0.31056331478527327, 0.49862253665329254],
    n_obs: [83, 77],
    n_effective: [70, 68],
    n_unique: [22, 16],
};

const AUTO_CLUSTER_EDGE: Expected = Expected {
    estimate: [0.42523642156995844, 0.653605189575202],
    std_error: [0.21820750300226938, 0.24012456844373334],
    p_value: [0.05132279612715454, 0.0064899497820524],
    conf_low: [-0.002442425470905174, 0.18296968362226157],
    conf_high: [0.8529152686108221, 1.1242406955281423],
    bandwidths: [0.20153417815058747, 0.2772597852103741],
    n_obs: [144, 16],
    n_effective: [15, 16],
    n_unique: [144, 16],
};
