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
use crate::causal::did::test_support::{staggered, staggered_clusters};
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
        let result =
            DidEstimator::fit(&input, control_group, anticipation, cov_type, 0.95).unwrap();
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

/// 24個体×6期で、処置されない個体が無い。個体0-7は時点3、8-15は時点4、16-23は時点6から処置。
fn without_never_treated() -> (Columns, Vec<String>) {
    let times: Vec<i64> = (1..=6).collect();
    let treatment: Vec<Option<i64>> = (0..24).map(|i| Some([3, 4, 6][i / 8])).collect();
    let outcomes: Vec<Vec<f64>> = (0..24_i64)
        .map(|i| {
            times
                .iter()
                .map(|&t| {
                    let effect = match treatment[i as usize] {
                        Some(g) if t >= g => 2.0,
                        _ => 0.0,
                    };
                    ((i * 7 + t * 13 + i * t * 3) % 17) as f64 + effect
                })
                .collect()
        })
        .collect();
    let clusters = (0..24)
        .flat_map(|i| std::iter::repeat_n(format!("{}", i % 7), 6))
        .collect();
    (Columns::balanced(&times, &treatment, &outcomes), clusters)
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
        let result =
            DidEstimator::fit(&input, ControlGroup::NotYetTreated, 0, cov_type, 0.95).unwrap();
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
