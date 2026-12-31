//! R `did` 2.5.1（`base_period="universal"`・`bstrap=FALSE`、クラスターは`clustervars`）が
//! 同じデータに返す値との照合。値は次の呼び出しで得た（`data`の作り方は各テストのデータと同じ。
//! `id`は個体の番号+1、`g`は処置時点で処置されない個体は0、`cl`は個体の番号を7で割った余り）。
//!
//! ```r
//! att_gt(yname = "y", tname = "time", idname = "id", gname = "g", data = data,
//!        base_period = "universal", bstrap = FALSE, cband = FALSE,
//!        control_group = control_group, anticipation = anticipation,
//!        clustervars = "cl")  # クラスターのときだけ
//! ```

use super::*;
use crate::causal::did::test_support::{
    formula, staggered, staggered_clusters, unbalanced, without_never_treated,
};
use crate::shared::group_codes::GroupCodes;

/// `(群の時点, 時点, ATT, 標準誤差(robust, cluster))`。時点は値（1始まり）。基準期は`None`。
type Reference = (usize, usize, f64, Option<(f64, f64)>);

const NEVER_TREATED: [Reference; 12] = [
    (
        3,
        1,
        -3.8333333333333335,
        Some((4.028256676510554, 4.13189192310224)),
    ),
    (3, 2, 0.0, None),
    (3, 3, 11.5, Some((3.151278400198173, 3.0934518655450978))),
    (
        3,
        4,
        1.1666666666666665,
        Some((3.6546520328865073, 4.000578661847512)),
    ),
    (
        3,
        5,
        2.1666666666666665,
        Some((4.1572114941878295, 2.9904683971859494)),
    ),
    (
        3,
        6,
        3.166666666666667,
        Some((3.677383328964788, 3.1542152865766906)),
    ),
    (5, 1, -6.0, Some((4.511302677924842, 5.627862783168477))),
    (5, 2, -4.0, Some((3.5784850922639815, 3.75462677535627))),
    (
        5,
        3,
        0.8333333333333334,
        Some((2.8907579423883765, 3.6202874860266943)),
    ),
    (5, 4, 0.0, None),
    (
        5,
        5,
        1.1666666666666667,
        Some((4.256259007713316, 3.3177878246480317)),
    ),
    (5, 6, -2.5, Some((3.6974716085855612, 4.857379520118758))),
];

const NEVER_TREATED_ANTICIPATION: [Reference; 12] = [
    (3, 1, 0.0, None),
    (
        3,
        2,
        3.8333333333333335,
        Some((4.028256676510554, 4.13189192310224)),
    ),
    (
        3,
        3,
        15.333333333333334,
        Some((2.6122928767797218, 2.870400238793224)),
    ),
    (3, 4, 5.0, Some((3.442651863295482, 3.4809889328490096))),
    (3, 5, 6.0, Some((2.4267032964268394, 2.7688746209726918))),
    (3, 6, 7.0, Some((3.4747768380248645, 2.7966028774784926))),
    (
        5,
        1,
        -6.833333333333334,
        Some((2.8292454170024963, 3.053281982424409)),
    ),
    (
        5,
        2,
        -4.833333333333333,
        Some((2.7225056541790758, 2.5792979234236935)),
    ),
    (5, 3, 0.0, None),
    (
        5,
        4,
        -0.8333333333333334,
        Some((2.8907579423883765, 3.6202874860266943)),
    ),
    (
        5,
        5,
        0.3333333333333333,
        Some((2.7301471945123588, 1.5138251770487459)),
    ),
    (
        5,
        6,
        -3.3333333333333335,
        Some((3.1812529560489793, 4.224597285212192)),
    ),
];

const NOT_YET_TREATED: [Reference; 12] = [
    (
        3,
        1,
        -2.8333333333333335,
        Some((3.3008837200563934, 2.763086148083044)),
    ),
    (3, 2, 0.0, None),
    (
        3,
        3,
        9.083333333333334,
        Some((2.933187338538567, 2.894942242328809)),
    ),
    (
        3,
        4,
        -0.8333333333333333,
        Some((3.5846250901645265, 3.998118770584949)),
    ),
    (
        3,
        5,
        2.1666666666666665,
        Some((4.1572114941878295, 2.9904683971859494)),
    ),
    (
        3,
        6,
        3.166666666666667,
        Some((3.677383328964788, 3.1542152865766906)),
    ),
    (5, 1, -6.0, Some((4.511302677924842, 5.627862783168477))),
    (5, 2, -4.0, Some((3.5784850922639815, 3.75462677535627))),
    (
        5,
        3,
        0.8333333333333334,
        Some((2.8907579423883765, 3.6202874860266943)),
    ),
    (5, 4, 0.0, None),
    (
        5,
        5,
        1.1666666666666667,
        Some((4.256259007713316, 3.3177878246480317)),
    ),
    (5, 6, -2.5, Some((3.6974716085855612, 4.857379520118758))),
];

const NOT_YET_TREATED_ANTICIPATION: [Reference; 12] = [
    (3, 1, 0.0, None),
    (
        3,
        2,
        2.8333333333333335,
        Some((3.3008837200563934, 2.763086148083044)),
    ),
    (
        3,
        3,
        11.916666666666668,
        Some((2.527052704311956, 2.203020338333514)),
    ),
    (3, 4, 5.0, Some((3.442651863295482, 3.4809889328490096))),
    (3, 5, 6.0, Some((2.4267032964268394, 2.7688746209726918))),
    (3, 6, 7.0, Some((3.4747768380248645, 2.7966028774784926))),
    (
        5,
        1,
        -6.833333333333334,
        Some((2.8292454170024963, 3.053281982424409)),
    ),
    (
        5,
        2,
        -4.833333333333333,
        Some((2.7225056541790758, 2.5792979234236935)),
    ),
    (5, 3, 0.0, None),
    (
        5,
        4,
        -0.8333333333333334,
        Some((2.8907579423883765, 3.6202874860266943)),
    ),
    (
        5,
        5,
        0.3333333333333333,
        Some((2.7301471945123588, 1.5138251770487459)),
    ),
    (
        5,
        6,
        -3.3333333333333335,
        Some((3.1812529560489793, 4.224597285212192)),
    ),
];

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-8 * expected.abs().max(1.0),
        "actual {actual}, expected {expected}"
    );
}

fn check(control_group: ControlGroup, anticipation: usize, expected: &[Reference]) {
    let input = staggered().input().unwrap();
    let cov_types = [
        CovType::Robust,
        CovType::Cluster {
            groups: Some(staggered_clusters()),
            column: "state".to_string(),
        },
    ];
    for (which, cov_type) in cov_types.iter().enumerate() {
        let result = DidEstimator::fit(
            &input,
            control_group,
            anticipation,
            RelativeTime::Periods,
            cov_type,
            0.95,
        )
        .unwrap();
        assert_eq!(result.group_time_effects().len(), expected.len());
        for (cell, &(g, t, att, se)) in result.group_time_effects().iter().zip(expected) {
            assert_eq!((cell.cohort + 1, cell.time + 1), (g, t));
            assert_close(cell.effect.unwrap(), att);
            match se {
                Some((robust, cluster)) => {
                    assert_close(cell.inference.unwrap().std_error, [robust, cluster][which])
                }
                None => assert_eq!(cell.inference, None),
            }
        }
    }
}

#[test]
fn never_treated_controls_match_the_reference() {
    check(ControlGroup::NeverTreated, 0, &NEVER_TREATED);
}

#[test]
fn never_treated_controls_with_anticipation_match_the_reference() {
    check(ControlGroup::NeverTreated, 1, &NEVER_TREATED_ANTICIPATION);
}

#[test]
fn not_yet_treated_controls_match_the_reference() {
    check(ControlGroup::NotYetTreated, 0, &NOT_YET_TREATED);
}

#[test]
fn not_yet_treated_controls_with_anticipation_match_the_reference() {
    check(
        ControlGroup::NotYetTreated,
        1,
        &NOT_YET_TREATED_ANTICIPATION,
    );
}

/// `did`は対照の無い時点と群を出力しないので、ここに無い(g,t)は基準期以外で推定値が無い。
const WITHOUT_NEVER_TREATED: [Reference; 10] = [
    (3, 1, 2.0, Some((2.948781528021362, 3.3024612034057266))),
    (3, 2, 0.0, None),
    (3, 3, 0.0, Some((3.144936406352281, 3.2210246816812815))),
    (3, 4, 1.625, Some((2.972201940481165, 2.837992110410105))),
    (3, 5, 2.5, Some((2.774746610052889, 2.7002784867953897))),
    (4, 1, -7.25, Some((3.2445868381043526, 1.7593222683039058))),
    (4, 2, -5.75, Some((3.1017887984193897, 2.7806354658153234))),
    (4, 3, 0.0, None),
    (4, 4, -5.0, Some((3.112474899497183, 1.5687375497513916))),
    (4, 5, -3.5, Some((2.7698149757700423, 2.468156574247266))),
];

#[test]
fn not_yet_treated_controls_without_never_treated_entities_match_the_reference() {
    let (columns, clusters) = without_never_treated();
    let input = columns.input().unwrap();
    let cov_types = [
        CovType::Robust,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels(&clusters)),
            column: "state".to_string(),
        },
    ];
    for (which, cov_type) in cov_types.iter().enumerate() {
        let result = DidEstimator::fit(
            &input,
            ControlGroup::NotYetTreated,
            0,
            RelativeTime::Periods,
            cov_type,
            0.95,
        )
        .unwrap();
        // 3群×6期。
        assert_eq!(result.group_time_effects().len(), 18);
        let mut matched = 0;
        for cell in result.group_time_effects() {
            let key = (cell.cohort + 1, cell.time + 1);
            match WITHOUT_NEVER_TREATED
                .iter()
                .find(|&&(g, t, ..)| (g, t) == key)
            {
                Some(&(_, _, att, se)) => {
                    matched += 1;
                    assert_close(cell.effect.unwrap(), att);
                    match se {
                        Some((robust, cluster)) => assert_close(
                            cell.inference.unwrap().std_error,
                            [robust, cluster][which],
                        ),
                        None => assert_eq!(cell.inference, None),
                    }
                }
                None => {
                    // 基準期の行は0、それ以外は対照が無い。
                    let reference = cell.time + 1 == cell.cohort;
                    assert_eq!(cell.effect, reference.then_some(0.0), "{key:?}");
                    assert_eq!(cell.inference, None, "{key:?}");
                }
            }
        }
        assert_eq!(matched, WITHOUT_NEVER_TREATED.len());
    }
}

// 不均衡なデータ（`test_support::unbalanced`）。
//
// パネルは、(g,t)ごとに基準期`b`と時点`t`の両方で観測された個体だけを`DRDID`に渡した値
// （`did`の`allow_unbalanced_panel`はセル平均になるので使わない）。`w`は群`g`と対照の個体の
// 2期の行を個体で結合した表。
//
// ```r
// ctl <- if (control_group == "nevertreated") data$g == 0 else
//   data$g != g & (data$g == 0 | data$g > max(t, b) + anticipation)
// r <- drdid_panel(w$y.t, w$y.b, as.numeric(w$g == g), covariates = NULL, inffunc = TRUE)
// psi <- as.numeric(r$att.inf.func)
// c(r$ATT, sqrt(sum(psi^2)) / nrow(w), sqrt(sum(rowsum(psi, w$cl)^2)) / nrow(w))
// ```
//
// 反復クロスセクションは、上の`att_gt`の呼び出しを`panel = FALSE`・`idname`なしにした値。

/// `(群の時点, 時点, 処置群の件数, 対照の件数, ATT, 標準誤差(robust, cluster))`。
type CountedReference = (usize, usize, usize, usize, f64, Option<(f64, f64)>);

const UNBALANCED_NEVER_TREATED: [CountedReference; 10] = [
    (
        3,
        1,
        5,
        5,
        -5.0,
        Some((4.717626521885768, 4.879016294295399)),
    ),
    (
        3,
        3,
        5,
        5,
        13.200000000000001,
        Some((3.54400902933387, 3.362855929117392)),
    ),
    (
        3,
        4,
        6,
        4,
        2.4166666666666665,
        Some((4.013936947040252, 4.408076026937292)),
    ),
    (
        3,
        5,
        5,
        5,
        3.1999999999999997,
        Some((4.698936049788292, 3.3714092009128764)),
    ),
    (
        3,
        6,
        6,
        4,
        -1.2499999999999998,
        Some((2.998552891720345, 2.182235729195583)),
    ),
    (
        5,
        1,
        4,
        5,
        -7.950000000000001,
        Some((4.675347580661784, 5.408685145208583)),
    ),
    (
        5,
        2,
        4,
        4,
        -7.0,
        Some((4.8055956966852715, 4.364272562524023)),
    ),
    (5, 3, 5, 5, 0.8, Some((3.43394816501356, 4.183778196797722))),
    (
        5,
        5,
        5,
        5,
        1.2000000000000002,
        Some((5.0927399305285554, 3.8308223660201213)),
    ),
    (
        5,
        6,
        4,
        4,
        -3.75,
        Some((4.655306112384018, 4.685416203497828)),
    ),
];

const UNBALANCED_NEVER_TREATED_ANTICIPATION: [CountedReference; 10] = [
    (
        3,
        2,
        5,
        5,
        5.0,
        Some((4.717626521885768, 4.879016294295399)),
    ),
    (
        3,
        3,
        4,
        6,
        15.666666666666666,
        Some((2.6878498910908393, 3.15164566066212)),
    ),
    (
        3,
        4,
        5,
        5,
        1.8,
        Some((3.2984845004941286, 3.0394736386420593)),
    ),
    (
        3,
        5,
        4,
        6,
        6.499999999999999,
        Some((2.501388503300606, 3.103537408256012)),
    ),
    (
        3,
        6,
        5,
        5,
        5.8,
        Some((3.90281949364815, 3.8304046783597157)),
    ),
    (
        5,
        1,
        5,
        6,
        -8.366666666666669,
        Some((2.6840337250185655, 2.8377677716694727)),
    ),
    (
        5,
        2,
        5,
        5,
        -6.0,
        Some((3.121538082420267, 3.4068166959788138)),
    ),
    (
        5,
        4,
        5,
        5,
        -0.8,
        Some((3.43394816501356, 4.183778196797722)),
    ),
    (
        5,
        5,
        6,
        6,
        0.3333333333333333,
        Some((2.7301471945123588, 1.513825177048746)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.8000000000000003,
        Some((3.3704599092705436, 4.35394074374009)),
    ),
];

const UNBALANCED_NOT_YET_TREATED: [CountedReference; 10] = [
    (
        3,
        1,
        5,
        9,
        -3.3777777777777773,
        Some((3.9872691783582748, 3.4135632352845597)),
    ),
    (
        3,
        3,
        5,
        10,
        10.200000000000001,
        Some((3.374018375765017, 3.0945112699746304)),
    ),
    (
        3,
        4,
        6,
        8,
        -1.0833333333333333,
        Some((4.076702382418272, 4.865122352958788)),
    ),
    (
        3,
        5,
        5,
        5,
        3.1999999999999997,
        Some((4.698936049788292, 3.3714092009128764)),
    ),
    (
        3,
        6,
        6,
        4,
        -1.2499999999999998,
        Some((2.998552891720345, 2.182235729195583)),
    ),
    (
        5,
        1,
        4,
        5,
        -7.950000000000001,
        Some((4.675347580661784, 5.408685145208583)),
    ),
    (
        5,
        2,
        4,
        4,
        -7.0,
        Some((4.8055956966852715, 4.364272562524023)),
    ),
    (5, 3, 5, 5, 0.8, Some((3.43394816501356, 4.183778196797722))),
    (
        5,
        5,
        5,
        5,
        1.2000000000000002,
        Some((5.0927399305285554, 3.8308223660201213)),
    ),
    (
        5,
        6,
        4,
        4,
        -3.75,
        Some((4.655306112384018, 4.685416203497828)),
    ),
];

const UNBALANCED_NOT_YET_TREATED_ANTICIPATION: [CountedReference; 10] = [
    (
        3,
        2,
        5,
        9,
        3.3777777777777773,
        Some((3.9872691783582748, 3.4135632352845597)),
    ),
    (
        3,
        3,
        4,
        11,
        11.863636363636363,
        Some((2.681214037567999, 2.3017688072656104)),
    ),
    (
        3,
        4,
        5,
        5,
        1.8,
        Some((3.2984845004941286, 3.0394736386420593)),
    ),
    (
        3,
        5,
        4,
        6,
        6.499999999999999,
        Some((2.501388503300606, 3.103537408256012)),
    ),
    (
        3,
        6,
        5,
        5,
        5.8,
        Some((3.90281949364815, 3.8304046783597157)),
    ),
    (
        5,
        1,
        5,
        6,
        -8.366666666666669,
        Some((2.6840337250185655, 2.8377677716694727)),
    ),
    (
        5,
        2,
        5,
        5,
        -6.0,
        Some((3.121538082420267, 3.4068166959788138)),
    ),
    (
        5,
        4,
        5,
        5,
        -0.8,
        Some((3.43394816501356, 4.183778196797722)),
    ),
    (
        5,
        5,
        6,
        6,
        0.3333333333333333,
        Some((2.7301471945123588, 1.513825177048746)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.8000000000000003,
        Some((3.3704599092705436, 4.35394074374009)),
    ),
];

const CROSS_SECTION_NEVER_TREATED: [CountedReference; 12] = [
    (
        3,
        1,
        5,
        6,
        -2.8666666666666667,
        Some((4.1483776391544955, 4.79462662200556)),
    ),
    (3, 2, 6, 5, 0.0, None),
    (
        3,
        3,
        5,
        6,
        11.700000000000003,
        Some((3.1277077158129005, 3.3388121640287975)),
    ),
    (
        3,
        4,
        6,
        5,
        1.466666666666667,
        Some((4.068050766280705, 4.254792504841952)),
    ),
    (
        3,
        5,
        5,
        6,
        3.733333333333334,
        Some((4.1947762929801335, 3.24920503097809)),
    ),
    (
        3,
        6,
        6,
        5,
        2.2,
        Some((4.009267043016992, 2.5018215586070696)),
    ),
    (
        5,
        1,
        5,
        6,
        -6.866666666666667,
        Some((4.1095732859498435, 5.806269918835189)),
    ),
    (
        5,
        2,
        5,
        5,
        -5.2,
        Some((4.011982053798347, 4.397089946771615)),
    ),
    (
        5,
        3,
        6,
        6,
        0.9999999999999993,
        Some((3.0587942431981627, 4.089387348844432)),
    ),
    (5, 4, 5, 5, 0.0, None),
    (
        5,
        5,
        6,
        6,
        1.3333333333333344,
        Some((3.941084641078918, 3.7652327654180655)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.0000000000000004,
        Some((4.025916044827563, 4.088618348537804)),
    ),
];

const CROSS_SECTION_NEVER_TREATED_ANTICIPATION: [CountedReference; 12] = [
    (3, 1, 5, 6, 0.0, None),
    (
        3,
        2,
        6,
        5,
        2.8666666666666667,
        Some((4.1483776391544955, 4.79462662200556)),
    ),
    (
        3,
        3,
        5,
        6,
        14.56666666666667,
        Some((3.0955942408047767, 3.127930329810456)),
    ),
    (
        3,
        4,
        6,
        5,
        4.333333333333334,
        Some((4.043412566778857, 3.3193915848882845)),
    ),
    (
        3,
        5,
        5,
        6,
        6.6000000000000005,
        Some((4.17088675179467, 2.7932139990420435)),
    ),
    (
        3,
        6,
        6,
        5,
        5.066666666666666,
        Some((3.9842653488906032, 3.6447303410896192)),
    ),
    (
        5,
        1,
        5,
        6,
        -7.866666666666667,
        Some((3.078443570185234, 2.925108418376874)),
    ),
    (
        5,
        2,
        5,
        5,
        -6.199999999999999,
        Some((2.9469004432152466, 3.296850348775665)),
    ),
    (5, 3, 6, 6, 0.0, None),
    (
        5,
        4,
        5,
        5,
        -0.9999999999999993,
        Some((3.0587942431981627, 4.089387348844432)),
    ),
    (
        5,
        5,
        6,
        6,
        0.3333333333333333,
        Some((2.8496263562738133, 1.5138251770487459)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.999999999999999,
        Some((2.965842582171586, 4.163286629041478)),
    ),
];

const CROSS_SECTION_NOT_YET_TREATED: [CountedReference; 12] = [
    (
        3,
        1,
        5,
        11,
        -2.163636363636364,
        Some((3.75358697024156, 3.5726282154786975)),
    ),
    (3, 2, 6, 10, 0.0, None),
    (
        3,
        3,
        5,
        12,
        8.6,
        Some((2.8747753535421388, 3.103832756090086)),
    ),
    (
        3,
        4,
        6,
        10,
        -1.1333333333333333,
        Some((3.8074974769574093, 4.303803657920041)),
    ),
    (
        3,
        5,
        5,
        6,
        3.733333333333334,
        Some((4.1947762929801335, 3.24920503097809)),
    ),
    (
        3,
        6,
        6,
        5,
        2.2,
        Some((4.009267043016992, 2.5018215586070696)),
    ),
    (
        5,
        1,
        5,
        6,
        -6.866666666666667,
        Some((4.1095732859498435, 5.806269918835189)),
    ),
    (
        5,
        2,
        5,
        5,
        -5.2,
        Some((4.011982053798347, 4.397089946771615)),
    ),
    (
        5,
        3,
        6,
        6,
        0.9999999999999993,
        Some((3.0587942431981627, 4.089387348844432)),
    ),
    (5, 4, 5, 5, 0.0, None),
    (
        5,
        5,
        6,
        6,
        1.3333333333333344,
        Some((3.941084641078918, 3.7652327654180655)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.0000000000000004,
        Some((4.025916044827563, 4.088618348537804)),
    ),
];

const CROSS_SECTION_NOT_YET_TREATED_ANTICIPATION: [CountedReference; 12] = [
    (3, 1, 5, 11, 0.0, None),
    (
        3,
        2,
        6,
        10,
        2.163636363636364,
        Some((3.75358697024156, 3.5726282154786975)),
    ),
    (
        3,
        3,
        5,
        12,
        10.763636363636364,
        Some((2.9217904763366676, 2.7862341009341)),
    ),
    (
        3,
        4,
        6,
        5,
        4.333333333333334,
        Some((4.043412566778857, 3.3193915848882845)),
    ),
    (
        3,
        5,
        5,
        6,
        6.6000000000000005,
        Some((4.17088675179467, 2.7932139990420435)),
    ),
    (
        3,
        6,
        6,
        5,
        5.066666666666666,
        Some((3.9842653488906032, 3.6447303410896192)),
    ),
    (
        5,
        1,
        5,
        6,
        -7.866666666666667,
        Some((3.078443570185234, 2.925108418376874)),
    ),
    (
        5,
        2,
        5,
        5,
        -6.199999999999999,
        Some((2.9469004432152466, 3.296850348775665)),
    ),
    (5, 3, 6, 6, 0.0, None),
    (
        5,
        4,
        5,
        5,
        -0.9999999999999993,
        Some((3.0587942431981627, 4.089387348844432)),
    ),
    (
        5,
        5,
        6,
        6,
        0.3333333333333333,
        Some((2.8496263562738133, 1.5138251770487459)),
    ),
    (
        5,
        6,
        5,
        5,
        -3.999999999999999,
        Some((2.965842582171586, 4.163286629041478)),
    ),
];

/// 基準期の行のうち`expected`に無いもの（不均衡パネルの参照は基準期を持たない）を除き、
/// すべての(g,t)を照合する。
fn check_counted(
    input: &DidInput,
    clusters: &[String],
    control_group: ControlGroup,
    anticipation: usize,
    expected: &[CountedReference],
) {
    let cov_types = [
        CovType::Robust,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels(clusters)),
            column: "state".to_string(),
        },
    ];
    for (which, cov_type) in cov_types.iter().enumerate() {
        let result = DidEstimator::fit(
            input,
            control_group,
            anticipation,
            RelativeTime::Periods,
            cov_type,
            0.95,
        )
        .unwrap();
        let mut matched = 0;
        for cell in result.group_time_effects() {
            let key = (cell.cohort + 1, cell.time + 1);
            let Some(&(_, _, n_treated, n_control, att, se)) =
                expected.iter().find(|&&(g, t, ..)| (g, t) == key)
            else {
                assert_eq!(cell.time + 1 + anticipation, cell.cohort, "{key:?}");
                assert_eq!((cell.effect, cell.inference), (Some(0.0), None));
                continue;
            };
            matched += 1;
            assert_eq!(
                (cell.n_treated, cell.n_control),
                (n_treated, n_control),
                "{key:?}"
            );
            assert_close(cell.effect.unwrap(), att);
            match se {
                Some((robust, cluster)) => {
                    assert_close(cell.inference.unwrap().std_error, [robust, cluster][which])
                }
                None => assert_eq!(cell.inference, None),
            }
        }
        assert_eq!(matched, expected.len());
    }
}

#[test]
fn an_unbalanced_panel_matches_the_reference() {
    let (columns, clusters) = unbalanced();
    let input = columns.input().unwrap();
    for (control_group, anticipation, expected) in [
        (ControlGroup::NeverTreated, 0, &UNBALANCED_NEVER_TREATED),
        (
            ControlGroup::NeverTreated,
            1,
            &UNBALANCED_NEVER_TREATED_ANTICIPATION,
        ),
        (ControlGroup::NotYetTreated, 0, &UNBALANCED_NOT_YET_TREATED),
        (
            ControlGroup::NotYetTreated,
            1,
            &UNBALANCED_NOT_YET_TREATED_ANTICIPATION,
        ),
    ] {
        check_counted(&input, &clusters, control_group, anticipation, expected);
    }
}

#[test]
fn a_repeated_cross_section_matches_the_reference() {
    let (columns, clusters) = unbalanced();
    let input = columns.cross_section().unwrap();
    for (control_group, anticipation, expected) in [
        (ControlGroup::NeverTreated, 0, &CROSS_SECTION_NEVER_TREATED),
        (
            ControlGroup::NeverTreated,
            1,
            &CROSS_SECTION_NEVER_TREATED_ANTICIPATION,
        ),
        (
            ControlGroup::NotYetTreated,
            0,
            &CROSS_SECTION_NOT_YET_TREATED,
        ),
        (
            ControlGroup::NotYetTreated,
            1,
            &CROSS_SECTION_NOT_YET_TREATED_ANTICIPATION,
        ),
    ] {
        check_counted(&input, &clusters, control_group, anticipation, expected);
    }
}

/// 24個体×7期。処置されない個体、時点4と時点6からの群が8個体ずつ。
const TWO_ANTICIPATION_NEVER_TREATED: [Reference; 14] = [
    (4, 1, 0.0, None),
    (4, 2, 2.75, Some((3.3389275972982704, 3.2754412870634697))),
    (4, 3, 7.625, Some((3.166906515039558, 3.1546252005983213))),
    (4, 4, 3.875, Some((3.2843735133203107, 3.344115050166486))),
    (4, 5, 4.5, Some((3.104306484546911, 2.672651568433491))),
    (4, 6, 5.125, Some((3.0768160287869017, 3.0117770138657343))),
    (4, 7, 3.625, Some((3.1902561613450415, 2.775362448176814))),
    (
        6,
        1,
        -0.37500000000000006,
        Some((3.707835874873644, 4.631593695074083)),
    ),
    (6, 2, 0.875, Some((3.76429566785076, 3.950190363292635))),
    (6, 3, 0.0, None),
    (6, 4, 1.25, Some((2.626487673681337, 3.1755289913650606))),
    (6, 5, 0.375, Some((2.5901707231377626, 2.6815887023833467))),
    (6, 6, 1.5, Some((3.6529097990506143, 4.180497877047661))),
    (6, 7, 2.75, Some((3.968134794837494, 4.617128013576188))),
];

const TWO_ANTICIPATION_NOT_YET_TREATED: [Reference; 14] = [
    (4, 1, 0.0, None),
    (
        4,
        2,
        2.1250000000000004,
        Some((2.9972317957575454, 2.134714696613461)),
    ),
    (4, 3, 7.4375, Some((2.616009529679699, 1.0785070654540818))),
    (4, 4, 3.875, Some((3.2843735133203107, 3.344115050166486))),
    (4, 5, 4.5, Some((3.104306484546911, 2.672651568433491))),
    (4, 6, 5.125, Some((3.0768160287869017, 3.0117770138657343))),
    (4, 7, 3.625, Some((3.1902561613450415, 2.775362448176814))),
    (
        6,
        1,
        -0.37500000000000006,
        Some((3.707835874873644, 4.631593695074083)),
    ),
    (6, 2, 0.875, Some((3.76429566785076, 3.950190363292635))),
    (6, 3, 0.0, None),
    (6, 4, 1.25, Some((2.626487673681337, 3.1755289913650606))),
    (6, 5, 0.375, Some((2.5901707231377626, 2.6815887023833467))),
    (6, 6, 1.5, Some((3.6529097990506143, 4.180497877047661))),
    (6, 7, 2.75, Some((3.968134794837494, 4.617128013576188))),
];

#[test]
fn two_anticipation_periods_match_the_reference() {
    let times: Vec<i64> = (1..=7).collect();
    let treatment: Vec<Option<i64>> = (0..24).map(|i| [None, Some(4), Some(6)][i / 8]).collect();
    let (columns, clusters) = formula(&times, &treatment);
    let input = columns.input().unwrap();
    let cov_types = [
        CovType::Robust,
        CovType::Cluster {
            groups: Some(GroupCodes::from_labels(&clusters)),
            column: "state".to_string(),
        },
    ];
    for (control_group, expected) in [
        (ControlGroup::NeverTreated, &TWO_ANTICIPATION_NEVER_TREATED),
        (
            ControlGroup::NotYetTreated,
            &TWO_ANTICIPATION_NOT_YET_TREATED,
        ),
    ] {
        for (which, cov_type) in cov_types.iter().enumerate() {
            let result = DidEstimator::fit(
                &input,
                control_group,
                2,
                RelativeTime::Periods,
                cov_type,
                0.95,
            )
            .unwrap();
            assert_eq!(result.group_time_effects().len(), expected.len());
            for (cell, &(g, t, att, se)) in result.group_time_effects().iter().zip(expected) {
                assert_eq!((cell.cohort + 1, cell.time + 1), (g, t));
                assert_close(cell.effect.unwrap(), att);
                match se {
                    Some((robust, cluster)) => {
                        assert_close(cell.inference.unwrap().std_error, [robust, cluster][which])
                    }
                    None => assert_eq!(cell.inference, None),
                }
            }
        }
    }
}
