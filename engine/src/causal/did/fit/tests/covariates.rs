//! 共変量がある場合（二重頑健推定）の照合と、境界の振る舞い。
//!
//! 固定値はR `did` 2.5.1と`DRDID` 1.4.1の出力。データの作り方は[`data`]と同じで、`id`は
//! 個体の番号+1、`g`は処置時点（処置されない個体は0）、`cl`は個体の番号を13で割った余り。
//!
//! ```r
//! att_gt(yname = "y", tname = "t", idname = "id", gname = "g", data = data, xformla = ~ x1 + x2,
//!        est_method = "dr", control_group = control_group, anticipation = anticipation,
//!        panel = panel, base_period = "universal", bstrap = FALSE, cband = FALSE)
//! ```
//!
//! 標準誤差は影響関数`mp$inffunc`から、`sqrt(sum(psi^2))/n`（クラスターは先にクラスターごとに
//! 合計する）で計算した。反復クロスセクションは`id`を行の番号にして`panel = FALSE`。不均衡
//! パネルは、(g,t)ごとに2期とも観測された個体を`drdid_panel`に渡した（共変量は早い方の期）。

use super::*;
use crate::causal::common::CellModel;
use crate::causal::did::EventStudyEffect;
use crate::causal::did::input::Covariates;
use crate::causal::did::test_support::{
    Columns, staggered, uneven_unbalanced, without_never_treated,
};
use crate::nonlinear::common::MleError;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

/// `(群の時点, 時点, ATT, 標準誤差robust, 標準誤差cluster)`。時点は値（1始まり）。
/// `aggte`（`group`・`dynamic`・`calendar`）の値と、その影響関数から計算したイベント
/// スタディの共分散行列・事前トレンド検定。行は`(群か相対時点か時点の値, 効果, 標準誤差)`。
struct Aggregated {
    overall: (f64, f64),
    cohorts: &'static [(usize, f64, f64)],
    event_study: &'static [(i64, f64, f64)],
    calendar: &'static [(usize, f64, f64)],
    event_study_cov: &'static [&'static [f64]],
    /// 統計量とp値。
    pre_trend: (f64, f64),
}

const PANEL_NEVER: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        1,
        -0.17874441724093,
        0.699151277012469,
        0.734448494701989,
    ),
    (3, 3, 1.64375850270923, 0.70359518216244, 0.554586655239033),
    (3, 4, 1.92217735955966, 0.763444292757138, 0.599302899248487),
    (3, 5, 1.65294159056347, 0.884320024645837, 0.647034923905214),
    (4, 1, 0.271393599479287, 0.815708176696774, 1.03951350883223),
    (
        4,
        2,
        0.290301917490786,
        0.785614682013195,
        0.667087056209031,
    ),
    (4, 4, 2.16614647063705, 0.839437390145441, 0.787181912974402),
    (4, 5, 1.88191619130183, 0.828612442571201, 0.666666895430226),
];
const PANEL_NOT_YET: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        1,
        -0.398568023990899,
        0.629184454015684,
        0.707816162614334,
    ),
    (3, 3, 1.79247450013199, 0.595826896459853, 0.413460666619612),
    (3, 4, 1.92217735955966, 0.763444292757138, 0.599302899248487),
    (3, 5, 1.65294159056347, 0.884320024645837, 0.647034923905214),
    (4, 1, 0.271393599479287, 0.815708176696774, 1.03951350883223),
    (
        4,
        2,
        0.290301917490786,
        0.785614682013195,
        0.667087056209031,
    ),
    (4, 4, 2.16614647063705, 0.839437390145441, 0.787181912974402),
    (4, 5, 1.88191619130183, 0.828612442571201, 0.666666895430226),
];
const PANEL_ANTICIPATION: &[(usize, usize, f64, f64, f64)] = &[
    (3, 2, 0.17874441724093, 0.699151277012469, 0.734448494701989),
    (3, 3, 1.99928804498358, 0.796611022937234, 0.927027164614871),
    (3, 4, 2.28554048394332, 0.904611343240562, 0.882849262046882),
    (3, 5, 2.08914606501216, 0.759617148350018, 0.601274357400372),
    (
        4,
        1,
        0.397132163925724,
        0.778101157380689,
        0.722270078862354,
    ),
    (
        4,
        3,
        -0.290301917490786,
        0.785614682013195,
        0.667087056209031,
    ),
    (4, 4, 1.9617641761442, 0.764485855894718, 0.595865784322671),
    (4, 5, 1.71892035431679, 0.856845906022259, 0.631519907577431),
];
const CROSS_SECTION_NEVER: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        1,
        -0.271063092105733,
        0.69904488413621,
        0.683109922310678,
    ),
    (3, 3, 1.72607133303904, 0.684222746063555, 0.546907701677962),
    (3, 4, 1.95077705971253, 0.736946902705816, 0.58337554577831),
    (3, 5, 1.50796925200645, 0.738077452091853, 0.574194788416742),
    (4, 1, 0.259227709601617, 0.705582987534364, 1.01986305421631),
    (
        4,
        2,
        0.0714840952572537,
        0.689376610530078,
        0.591139453757122,
    ),
    (4, 4, 1.98941590771769, 0.754678927663508, 0.767262333981146),
    (4, 5, 1.68682116846107, 0.659401215359144, 0.58364691499815),
];
const CROSS_SECTION_NOT_YET: &[(usize, usize, f64, f64, f64)] = &[
    (3, 1, -0.32940927937281, 0.61467297039088, 0.662256957050166),
    (3, 3, 1.80965685645682, 0.588769401251926, 0.393156640300606),
    (3, 4, 1.95077705971253, 0.736946902705816, 0.58337554577831),
    (3, 5, 1.50796925200645, 0.738077452091853, 0.574194788416742),
    (4, 1, 0.259227709601617, 0.705582987534364, 1.01986305421631),
    (
        4,
        2,
        0.0714840952572537,
        0.689376610530078,
        0.591139453757122,
    ),
    (4, 4, 1.98941590771769, 0.754678927663508, 0.767262333981146),
    (4, 5, 1.68682116846107, 0.659401215359144, 0.58364691499815),
];
const PANEL_NOT_YET_ANTICIPATION: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        2,
        0.398568023990899,
        0.629184454015684,
        0.707816162614334,
    ),
    (3, 3, 1.99928804498358, 0.796611022937234, 0.927027164614871),
    (3, 4, 2.28554048394332, 0.904611343240562, 0.882849262046882),
    (3, 5, 2.08914606501216, 0.759617148350018, 0.601274357400372),
    (
        4,
        1,
        0.397132163925724,
        0.778101157380689,
        0.722270078862354,
    ),
    (
        4,
        3,
        -0.290301917490786,
        0.785614682013195,
        0.667087056209031,
    ),
    (4, 4, 1.9617641761442, 0.764485855894718, 0.595865784322671),
    (4, 5, 1.71892035431679, 0.856845906022259, 0.631519907577431),
];
const CROSS_SECTION_ANTICIPATION: &[(usize, usize, f64, f64, f64)] = &[
    (3, 2, 0.271063092105733, 0.69904488413621, 0.683109922310678),
    (3, 3, 1.86147784423821, 0.684900278667873, 0.976481773272575),
    (3, 4, 2.16234520506984, 0.705510830513684, 0.719274312729124),
    (3, 5, 1.78401805216345, 0.723032936277856, 0.620867788510719),
    (
        4,
        1,
        0.225602740025534,
        0.695089066202747,
        0.720021188432747,
    ),
    (
        4,
        3,
        -0.0714840952572537,
        0.689376610530078,
        0.591139453757122,
    ),
    (4, 4, 2.01936422315195, 0.732486877466919, 0.615124775448461),
    (4, 5, 1.64763099511016, 0.700864250082462, 0.504815119095829),
];
const UNBALANCED_NEVER: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        1,
        -0.336716606935665,
        0.75714191622835,
        0.583945029625004,
    ),
    (3, 3, 1.21154272183965, 0.830303994401993, 0.730734068722029),
    (3, 4, 2.31091570728628, 0.899275980074532, 0.779529403066327),
    (3, 5, 0.54240594388158, 0.930296082903355, 0.701714562269784),
    (4, 1, 0.6713105634495, 0.910497713378814, 1.00293721300746),
    (
        4,
        2,
        0.474920193225639,
        0.901299088275346,
        0.831737220070025,
    ),
    (4, 4, 2.43269415076166, 1.01165661061464, 1.05987369525453),
    (4, 5, 1.75047252592465, 0.998003062747703, 0.812152967855665),
];
const UNBALANCED_NOT_YET: &[(usize, usize, f64, f64, f64)] = &[
    (
        3,
        1,
        -0.369936092256576,
        0.695208206081387,
        0.606354789031426,
    ),
    (3, 3, 1.64627098996148, 0.670782228567112, 0.639297620080555),
    (3, 4, 2.31091570728628, 0.899275980074532, 0.779529403066327),
    (3, 5, 0.54240594388158, 0.930296082903355, 0.701714562269784),
    (4, 1, 0.6713105634495, 0.910497713378814, 1.00293721300746),
    (
        4,
        2,
        0.474920193225639,
        0.901299088275346,
        0.831737220070025,
    ),
    (4, 4, 2.43269415076166, 1.01165661061464, 1.05987369525453),
    (4, 5, 1.75047252592465, 0.998003062747703, 0.812152967855665),
];
const UNBALANCED_ANTICIPATION: &[(usize, usize, f64, f64, f64)] = &[
    (3, 2, 0.336716606935665, 0.75714191622835, 0.583945029625004),
    (3, 3, 1.42685378789758, 0.861584692203736, 0.849758593861273),
    (3, 4, 3.15879183783675, 1.00259737420128, 0.838797709255198),
    (3, 5, 2.62891413096649, 0.809067819031775, 0.654758146093562),
    (
        4,
        1,
        0.305925686300446,
        0.877518001116478,
        0.607704488427076,
    ),
    (
        4,
        3,
        -0.474920193225639,
        0.901299088275346,
        0.831737220070025,
    ),
    (4, 4, 2.22888617401393, 0.867356464534223, 0.685151229448767),
    (4, 5, 1.11998637061094, 0.900595198740935, 0.705120895248982),
];
const PANEL_AGGREGATES: Aggregated = Aggregated {
    overall: (1.88182857429011, 0.461844403819312),
    cohorts: &[
        (3, 1.73962581761078, 0.622693060935557),
        (4, 2.02403133096944, 0.652219383762167),
    ],
    event_study: &[
        (-3, 0.271393599479287, 0.815708176696774),
        (-2, 0.055778750124928, 0.473758422007707),
        (0, 1.90495248667314, 0.499130700804111),
        (1, 1.90204677543074, 0.542955228659683),
        (2, 1.65294159056347, 0.884320024645837),
    ],
    calendar: &[
        (3, 1.64375850270923, 0.70359518216244),
        (4, 2.04416191509835, 0.639536089498445),
        (5, 1.76742889093265, 0.698963294115803),
    ],
    event_study_cov: &[
        &[
            0.665379829529976,
            0.19332910258706,
            0.0765124319209667,
            0.18064558108462,
            0.0936089953847843,
        ],
        &[
            0.19332910258706,
            0.224447042423233,
            0.0970748025316838,
            0.0901589711999693,
            0.129786361402209,
        ],
        &[
            0.0765124319209667,
            0.0970748025316838,
            0.249131456485203,
            0.100742618455539,
            0.140526668033231,
        ],
        &[
            0.18064558108462,
            0.0901589711999693,
            0.100742618455539,
            0.294800380328889,
            0.274892737187712,
        ],
        &[
            0.0936089953847843,
            0.129786361402209,
            0.140526668033231,
            0.274892737187712,
            0.782021905989613,
        ],
    ],
    pre_trend: (0.11385985128622, 0.944660263507685),
};
const PANEL_CLUSTER_AGGREGATES: Aggregated = Aggregated {
    overall: (1.88182857429011, 0.350784901058439),
    cohorts: &[
        (3, 1.73962581761078, 0.449859485537906),
        (4, 2.02403133096944, 0.624287205608397),
    ],
    event_study: &[
        (-3, 0.271393599479287, 1.03951350883223),
        (-2, 0.055778750124928, 0.462076684086594),
        (0, 1.90495248667314, 0.344379390887624),
        (1, 1.90204677543074, 0.423114784509953),
        (2, 1.65294159056347, 0.647034923905214),
    ],
    calendar: &[
        (3, 1.64375850270923, 0.554586655239033),
        (4, 2.04416191509835, 0.564232947979789),
        (5, 1.76742889093265, 0.47423391510174),
    ],
    event_study_cov: &[
        &[
            1.0805883350447,
            0.307212727701499,
            0.000723455841399804,
            0.267521549688772,
            -0.172782500616619,
        ],
        &[
            0.307212727701499,
            0.213514861976462,
            0.0254291700287083,
            0.0828427190139627,
            0.0333100078696706,
        ],
        &[
            0.000723455841399804,
            0.0254291700287083,
            0.118597164868131,
            0.0845230969252874,
            0.0522489665775606,
        ],
        &[
            0.267521549688772,
            0.0828427190139627,
            0.0845230969252874,
            0.179026120870904,
            0.0737704935783481,
        ],
        &[
            -0.172782500616619,
            0.0333100078696706,
            0.0522489665775606,
            0.0737704935783481,
            0.418654192753026,
        ],
    ],
    pre_trend: (0.0717838797061593, 0.964744538287215),
};
const CROSS_SECTION_AGGREGATES: Aggregated = Aggregated {
    overall: (1.78319554317102, 0.417718025154666),
    cohorts: &[
        (3, 1.72827254825267, 0.579811598386181),
        (4, 1.83811853808938, 0.598265405018283),
    ],
    event_study: &[
        (-3, 0.259227709601617, 0.705582987534364),
        (-2, -0.0997894984242397, 0.421970039866172),
        (0, 1.85774362037837, 0.445025708662625),
        (1, 1.8187991140868, 0.49453307557617),
        (2, 1.50796925200645, 0.738077452091853),
    ],
    calendar: &[
        (3, 1.72607133303904, 0.684222746063555),
        (4, 1.97009648371511, 0.592706946444507),
        (5, 1.59739521023376, 0.548487095532206),
    ],
    event_study_cov: &[
        &[
            0.497847352297918,
            0.161550771502749,
            0.0575917807062114,
            0.103645474113194,
            0.0,
        ],
        &[
            0.161550771502749,
            0.178058714544659,
            0.0509049023996138,
            0.0808957854804979,
            0.0610254228325395,
        ],
        &[
            0.0575917807062114,
            0.0509049023996138,
            0.198047881370671,
            0.119508700876062,
            0.118370348338702,
        ],
        &[
            0.103645474113194,
            0.0808957854804979,
            0.119508700876062,
            0.244562962838826,
            0.183828307341619,
        ],
        &[
            0.0,
            0.0610254228325395,
            0.118370348338702,
            0.183828307341619,
            0.544758325286402,
        ],
    ],
    pre_trend: (0.404188787390946, 0.817017802972549),
};

const N_UNITS: i64 = 60;
const TIMES: [i64; 5] = [1, 2, 3, 4, 5];

/// データと、行ごとの共変量（`x1`は個体ごとに一定、`x2`は時点で変わる）・クラスター。
struct Data {
    columns: Columns,
    covariates: Vec<Vec<f64>>,
    clusters: Vec<String>,
}

fn names() -> Vec<String> {
    vec!["x1".to_string(), "x2".to_string()]
}

/// 60個体×5期。個体の番号を3で割った余りが0は処置されず、1は時点3、2は時点4から処置。
fn data() -> Data {
    let treatment: Vec<Option<i64>> = (0..N_UNITS)
        .map(|i| [None, Some(3), Some(4)][(i % 3) as usize])
        .collect();
    let x1 = |i: i64| ((i * 37) % 23) as f64 / 7.0;
    let x2 = |i: i64, t: i64| ((i * 11 + t * 5) % 13) as f64 / 4.0;
    let outcomes: Vec<Vec<f64>> = (0..N_UNITS)
        .map(|i| {
            TIMES
                .iter()
                .map(|&t| {
                    let effect = match treatment[i as usize] {
                        Some(g) if t >= g => 2.0,
                        _ => 0.0,
                    };
                    ((i * 7 + t * 13 + i * t * 3) % 17) as f64 / 3.0
                        + 0.5 * x1(i)
                        + 0.8 * x2(i, t) * t as f64 / 3.0
                        + effect
                })
                .collect()
        })
        .collect();
    let rows = || (0..N_UNITS).flat_map(|i| TIMES.iter().map(move |&t| (i, t)));
    Data {
        columns: Columns::balanced(&TIMES, &treatment, &outcomes),
        covariates: vec![
            rows().map(|(i, _)| x1(i)).collect(),
            rows().map(|(i, t)| x2(i, t)).collect(),
        ],
        clusters: rows().map(|(i, _)| format!("{}", i % 13)).collect(),
    }
}

impl Data {
    /// `(個体 * 5 + 時点 * 3) % 11 == 0`の行を除く。
    fn unbalanced(mut self) -> Self {
        for row in (0..self.columns.y.len()).rev() {
            let (unit, time) = (row / TIMES.len(), row % TIMES.len() + 1);
            if (unit * 5 + time * 3) % 11 == 0 {
                self.columns.remove(row);
                self.clusters.remove(row);
                for column in &mut self.covariates {
                    column.remove(row);
                }
            }
        }
        self
    }

    fn panel(&self) -> DidInput {
        self.columns
            .input()
            .unwrap()
            .with_covariates(&self.covariates, names())
            .unwrap()
    }

    fn cross_section(&self) -> DidInput {
        self.columns
            .cross_section()
            .unwrap()
            .with_covariates(&self.covariates, names())
            .unwrap()
    }
}

fn estimate(
    input: &DidInput,
    control_group: ControlGroup,
    anticipation: usize,
    cov_type: &CovType,
) -> Result<DidEstimator, CausalError> {
    DidEstimator::fit(
        input,
        control_group,
        anticipation,
        RelativeTime::Periods,
        cov_type,
        0.95,
    )
}

fn cluster(labels: &[String]) -> CovType {
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels(labels)),
        column: "cl".to_string(),
    }
}

fn assert_close(ours: f64, reference: f64, label: &str) {
    let tolerance = (1e-8 * reference.abs()).max(1e-12);
    assert!(
        (ours - reference).abs() <= tolerance,
        "{label}: {ours} vs {reference}"
    );
}

/// 基準期を除くATT(g,t)と、`robust`・`cluster`の標準誤差を照合する。
fn assert_matches(
    input: &DidInput,
    clusters: &[String],
    control_group: ControlGroup,
    anticipation: usize,
    reference: &[(usize, usize, f64, f64, f64)],
) {
    let clustered = cluster(clusters);
    for (cov_type, column) in [(&CovType::Robust, 0), (&clustered, 1)] {
        let fitted = estimate(input, control_group, anticipation, cov_type).unwrap();
        let rows: Vec<&GroupTimeEffect> = fitted
            .group_time_effects()
            .iter()
            .filter(|e| e.time + 1 + anticipation != e.cohort)
            .collect();
        assert_eq!(rows.len(), reference.len());
        for (row, &(g, t, att, se, cluster_se)) in rows.into_iter().zip(reference) {
            let label = format!("({g}, {t})");
            assert_eq!((row.cohort, row.time), (g - 1, t - 1));
            assert_close(row.effect.unwrap(), att, &label);
            let expected = if column == 0 { se } else { cluster_se };
            assert_close(row.inference.unwrap().std_error, expected, &label);
        }
    }
}

// ── 参照値との照合 ────────────────────────────────────────────────

#[test]
fn a_balanced_panel_matches_did() {
    let data = data();
    let input = data.panel();

    for (control_group, anticipation, reference) in [
        (ControlGroup::NeverTreated, 0, PANEL_NEVER),
        (ControlGroup::NotYetTreated, 0, PANEL_NOT_YET),
        (ControlGroup::NeverTreated, 1, PANEL_ANTICIPATION),
        (ControlGroup::NotYetTreated, 1, PANEL_NOT_YET_ANTICIPATION),
    ] {
        assert_matches(
            &input,
            &data.clusters,
            control_group,
            anticipation,
            reference,
        );
    }
}

#[test]
fn a_repeated_cross_section_matches_did() {
    let data = data();
    // `cluster`は行ごと（反復クロスセクションは行が単位）。
    let input = data.cross_section();

    for (control_group, anticipation, reference) in [
        (ControlGroup::NeverTreated, 0, CROSS_SECTION_NEVER),
        (ControlGroup::NotYetTreated, 0, CROSS_SECTION_NOT_YET),
        (ControlGroup::NeverTreated, 1, CROSS_SECTION_ANTICIPATION),
    ] {
        assert_matches(
            &input,
            &data.clusters,
            control_group,
            anticipation,
            reference,
        );
    }
}

#[test]
fn an_unbalanced_panel_matches_drdid_on_each_pair_of_periods() {
    let data = data().unbalanced();
    let input = data.panel();

    for (control_group, anticipation, reference) in [
        (ControlGroup::NeverTreated, 0, UNBALANCED_NEVER),
        (ControlGroup::NotYetTreated, 0, UNBALANCED_NOT_YET),
        (ControlGroup::NeverTreated, 1, UNBALANCED_ANTICIPATION),
    ] {
        assert_matches(
            &input,
            &data.clusters,
            control_group,
            anticipation,
            reference,
        );
    }
}

/// 全体ATT・群ごと・イベントスタディ・暦時間・共分散行列・事前トレンド検定を照合する。
fn assert_aggregates(fitted: &DidEstimator, reference: &Aggregated) {
    let overall = fitted.overall_att();
    assert_close(overall.effect, reference.overall.0, "att");
    assert_close(
        overall.inference.unwrap().std_error,
        reference.overall.1,
        "att se",
    );

    assert_eq!(fitted.cohort_effects().len(), reference.cohorts.len());
    for (row, &(g, effect, se)) in fitted.cohort_effects().iter().zip(reference.cohorts) {
        assert_eq!(row.cohort, g - 1);
        assert_close(row.effect, effect, "cohort");
        assert_close(row.inference.unwrap().std_error, se, "cohort se");
    }
    assert_eq!(fitted.calendar_effects().len(), reference.calendar.len());
    for (row, &(t, effect, se)) in fitted.calendar_effects().iter().zip(reference.calendar) {
        assert_eq!(row.time, t - 1);
        assert_close(row.effect, effect, "calendar");
        assert_close(row.inference.unwrap().std_error, se, "calendar se");
    }
    // 基準期の行は推論が無い。
    let event_study: Vec<&EventStudyEffect> = fitted
        .event_study()
        .iter()
        .filter(|row| row.inference.is_some())
        .collect();
    assert_eq!(event_study.len(), reference.event_study.len());
    for (row, &(e, effect, se)) in event_study.into_iter().zip(reference.event_study) {
        assert_eq!(row.relative_time, e);
        assert_close(row.effect, effect, "event study");
        assert_close(row.inference.unwrap().std_error, se, "event study se");
    }

    let cov = fitted.event_study_cov();
    assert_eq!(cov.nrows(), reference.event_study_cov.len());
    for (a, row) in reference.event_study_cov.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            // 非対角は0に近くなりうるので、対角の大きさに対して比べる。
            let scale = (reference.event_study_cov[a][a] * reference.event_study_cov[b][b]).sqrt();
            assert!(
                (cov.get(a, b) - value).abs() <= 1e-8 * scale,
                "cov ({a}, {b}): {} vs {value}",
                cov.get(a, b)
            );
        }
    }

    let test = fitted.pre_trend_test().unwrap();
    assert_close(test.statistic, reference.pre_trend.0, "pre-trend");
    assert_close(test.p_value, reference.pre_trend.1, "pre-trend p");
}

#[test]
fn the_aggregations_and_the_pre_trend_test_match_did() {
    let data = data();
    let clustered = cluster(&data.clusters);

    for (input, cov_type, reference) in [
        (data.panel(), &CovType::Robust, &PANEL_AGGREGATES),
        (data.panel(), &clustered, &PANEL_CLUSTER_AGGREGATES),
        (
            data.cross_section(),
            &CovType::Robust,
            &CROSS_SECTION_AGGREGATES,
        ),
    ] {
        let fitted = estimate(&input, ControlGroup::NeverTreated, 0, cov_type).unwrap();
        assert_aggregates(&fitted, reference);
    }
}

// ── 打ち切り ──────────────────────────────────────────────────────

/// 処置群80個体と対照40個体の2期。対照の先頭の3個体は処置群より`x`が大きく、そのうち2個体の
/// 傾向スコアが0.995以上になる。
fn trimming() -> Data {
    let treatment: Vec<Option<i64>> = (0..120).map(|i| (i < 80).then_some(2)).collect();
    let x = |i: i64| match i {
        0..80 => (i % 41) as f64 / 10.0,
        80..83 => 3.5 + (i - 80) as f64 / 10.0,
        _ => (i % 41) as f64 / 10.0 - 3.5,
    };
    let outcomes: Vec<Vec<f64>> = (0..120_i64)
        .map(|i| {
            let before = ((i * 7) % 11) as f64 / 3.0 + 0.3 * x(i);
            let effect = if i < 80 { 2.0 } else { 0.0 };
            vec![
                before,
                before + ((i * 13) % 7) as f64 / 3.0 + 0.5 * x(i) + effect,
            ]
        })
        .collect();
    let values: Vec<f64> = (0..120).flat_map(|i| [x(i), x(i)]).collect();
    Data {
        columns: Columns::balanced(&[1, 2], &treatment, &outcomes),
        covariates: vec![values],
        clusters: Vec::new(),
    }
}

#[test]
fn controls_with_extreme_propensity_scores_are_trimmed() {
    let data = trimming();
    let input = data
        .columns
        .input()
        .unwrap()
        .with_covariates(&data.covariates, vec!["x".to_string()])
        .unwrap();

    let fitted = estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap();

    let row = fitted.group_time_effects()[1];
    assert_eq!((row.n_treated, row.n_control, row.n_trimmed), (80, 40, 2));
    assert_close(row.effect.unwrap(), 1.69086598572573, "att");
    assert_close(row.inference.unwrap().std_error, 0.100643779183292, "se");
    // 基準期の行は打ち切りが無い。
    assert_eq!(fitted.group_time_effects()[0].n_trimmed, 0);
}

#[test]
fn a_cross_section_counts_the_trimmed_rows_of_both_periods() {
    let data = trimming();
    let input = data
        .columns
        .cross_section()
        .unwrap()
        .with_covariates(&data.covariates, vec!["x".to_string()])
        .unwrap();

    let fitted = estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap();

    let row = fitted.group_time_effects()[1];
    assert_eq!((row.n_control, row.n_trimmed), (40, 4));
    // `drdid_rc`の値。
    assert_close(row.effect.unwrap(), 1.69086598572573, "att");
    assert_close(row.inference.unwrap().std_error, 0.244531031563355, "se");
}

// ── 不変性 ────────────────────────────────────────────────────────

fn assert_same_effects(ours: &DidEstimator, expected: &DidEstimator) {
    let rows = ours.group_time_effects();
    assert_eq!(rows.len(), expected.group_time_effects().len());
    for (row, other) in rows.iter().zip(expected.group_time_effects()) {
        let label = format!("({}, {})", row.cohort, row.time);
        assert_eq!(row.effect.is_some(), other.effect.is_some(), "{label}");
        if let (Some(a), Some(b)) = (row.effect, other.effect) {
            assert_close(a, b, &label);
        }
        assert_eq!(
            row.inference.is_some(),
            other.inference.is_some(),
            "{label}"
        );
        if let (Some(a), Some(b)) = (row.inference, other.inference) {
            assert_close(a.std_error, b.std_error, &label);
        }
    }
    assert_eq!(ours.event_study().len(), expected.event_study().len());
    for (a, b) in ours.event_study().iter().zip(expected.event_study()) {
        assert_close(a.effect, b.effect, "event study");
        assert_eq!(a.inference.is_some(), b.inference.is_some());
    }
    assert_eq!(ours.cohort_effects().len(), expected.cohort_effects().len());
    for (a, b) in ours.cohort_effects().iter().zip(expected.cohort_effects()) {
        assert_eq!(a.cohort, b.cohort);
        assert_close(a.effect, b.effect, "cohort");
        assert_close(
            a.inference.unwrap().std_error,
            b.inference.unwrap().std_error,
            "cohort se",
        );
    }
    assert_eq!(
        ours.calendar_effects().len(),
        expected.calendar_effects().len()
    );
    for (a, b) in ours
        .calendar_effects()
        .iter()
        .zip(expected.calendar_effects())
    {
        assert_eq!(a.time, b.time);
        assert_close(a.effect, b.effect, "calendar");
        assert_close(
            a.inference.unwrap().std_error,
            b.inference.unwrap().std_error,
            "calendar se",
        );
    }
    let (cov, other) = (ours.event_study_cov(), expected.event_study_cov());
    assert_eq!(cov.nrows(), other.nrows());
    for a in 0..cov.nrows() {
        for b in 0..cov.ncols() {
            let scale = (other.get(a, a) * other.get(b, b)).sqrt();
            assert!((cov.get(a, b) - other.get(a, b)).abs() <= 1e-8 * scale);
        }
    }
    let (a, b) = (ours.overall_att(), expected.overall_att());
    assert_close(a.effect, b.effect, "att");
    assert_close(
        a.inference.unwrap().std_error,
        b.inference.unwrap().std_error,
        "att se",
    );
}

#[test]
fn an_intercept_only_model_is_the_estimator_without_covariates() {
    let (unbalanced, labels) = uneven_unbalanced();
    let clusters = cluster(&labels);
    let inputs = [
        (staggered().input().unwrap(), &CovType::Robust),
        (unbalanced.input().unwrap(), &clusters),
        (unbalanced.cross_section().unwrap(), &CovType::Robust),
        (unbalanced.cross_section().unwrap(), &clusters),
    ];
    for (input, cov_type) in inputs {
        let mut adjusted = input.clone();
        adjusted.covariates = Some(Covariates::intercept_only());

        for control_group in [ControlGroup::NeverTreated, ControlGroup::NotYetTreated] {
            assert_same_effects(
                &estimate(&adjusted, control_group, 0, cov_type).unwrap(),
                &estimate(&input, control_group, 0, cov_type).unwrap(),
            );
        }
    }
}

#[test]
fn shifting_and_rescaling_the_covariates_does_not_change_the_estimates() {
    let data = data();
    let mut moved = data.covariates.clone();
    for value in &mut moved[0] {
        *value = *value * 1e-6 + 2.0;
    }
    for value in &mut moved[1] {
        *value = *value * 1e4 - 3e7;
    }
    let shifted = data
        .columns
        .input()
        .unwrap()
        .with_covariates(&moved, names())
        .unwrap();

    assert_same_effects(
        &estimate(&shifted, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap(),
        &estimate(
            &data.panel(),
            ControlGroup::NeverTreated,
            0,
            &CovType::Robust,
        )
        .unwrap(),
    );
}

#[test]
fn shifting_and_rescaling_the_outcome_scales_the_estimates() {
    let data = data();
    for (panel, shift, factor) in [
        (true, 1e6, 1.0),
        (true, 0.0, 1e-9),
        (true, 0.0, 1e9),
        (false, 1e6, 1.0),
        (false, 0.0, 1e-9),
        (false, 0.0, 1e9),
    ] {
        let input = |columns: &Columns| {
            let input = if panel {
                columns.input()
            } else {
                columns.cross_section()
            };
            input
                .unwrap()
                .with_covariates(&data.covariates, names())
                .unwrap()
        };
        let mut moved = data.columns.clone();
        for y in &mut moved.y {
            *y = *y * factor + shift;
        }
        let fit = |columns: &Columns| {
            estimate(
                &input(columns),
                ControlGroup::NeverTreated,
                0,
                &CovType::Robust,
            )
            .unwrap()
        };

        let (ours, expected) = (fit(&moved), fit(&data.columns));

        for (row, other) in ours
            .group_time_effects()
            .iter()
            .zip(expected.group_time_effects())
        {
            if let (Some(a), Some(b)) = (row.inference, other.inference) {
                assert_close(
                    row.effect.unwrap(),
                    factor * other.effect.unwrap(),
                    "effect",
                );
                assert_close(a.std_error, factor * b.std_error, "se");
            } else {
                assert_eq!(row.inference.is_some(), other.inference.is_some());
            }
        }
    }
}

#[test]
fn the_order_of_the_rows_does_not_matter_with_covariates() {
    let data = data().unbalanced();
    let mut reversed = data.columns.clone();
    reversed.reverse();
    let mut covariates = data.covariates.clone();
    for column in &mut covariates {
        column.reverse();
    }
    let input = reversed
        .input()
        .unwrap()
        .with_covariates(&covariates, names())
        .unwrap();

    assert_same_effects(
        &estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap(),
        &estimate(
            &data.panel(),
            ControlGroup::NeverTreated,
            0,
            &CovType::Robust,
        )
        .unwrap(),
    );
}

#[test]
fn an_empty_list_of_covariates_is_no_covariates() {
    let input = staggered().input().unwrap();

    let empty = input.clone().with_covariates(&[], Vec::new()).unwrap();

    assert!(empty.covariates.is_none());
}

#[test]
fn a_cell_without_controls_has_no_estimate_with_covariates() {
    let (columns, _) = without_never_treated();
    let x: Vec<f64> = (0..columns.y.len())
        .map(|i| ((i * 13) % 29) as f64)
        .collect();
    let input = columns
        .input()
        .unwrap()
        .with_covariates(&[x], vec!["x".to_string()])
        .unwrap();

    let fitted = estimate(&input, ControlGroup::NotYetTreated, 0, &CovType::Robust).unwrap();

    let missing: Vec<&GroupTimeEffect> = fitted
        .group_time_effects()
        .iter()
        .filter(|e| e.n_control == 0 && e.time + 1 != e.cohort)
        .collect();
    assert!(!missing.is_empty());
    for row in missing {
        assert_eq!((row.effect, row.inference, row.n_trimmed), (None, None, 0));
    }
}

/// 推定値はあるが、標準誤差が丸め誤差の範囲で0で推論の値が無いことを確かめる。
fn assert_no_inference(input: &DidInput, effect_after: f64) {
    let fitted = estimate(input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap();

    for row in fitted.group_time_effects() {
        let expected = if row.time >= row.cohort {
            effect_after
        } else {
            0.0
        };
        let effect = row.effect.unwrap();
        assert!((effect - expected).abs() < 1e-8, "{effect} vs {expected}");
        assert_eq!(row.inference, None, "({}, {})", row.cohort, row.time);
    }
    assert_eq!(fitted.overall_att().inference, None);
}

/// 行の処置が始まっているか。
fn is_treated_after(columns: &Columns, row: usize) -> bool {
    columns.treatment_time[row].is_some_and(|g| columns.time[row] >= g)
}

#[test]
fn an_outcome_that_changes_equally_within_each_group_gives_no_inference() {
    let data = data();
    let mut columns = data.columns.clone();
    for row in 0..columns.y.len() {
        let effect = if is_treated_after(&columns, row) {
            2.0
        } else {
            0.0
        };
        columns.y[row] = 1e3 + columns.time[row] as f64 / 3.0 + effect;
    }
    let input = columns
        .input()
        .unwrap()
        .with_covariates(&data.covariates, names())
        .unwrap();

    assert_no_inference(&input, 2.0);
}

#[test]
fn an_outcome_fitted_exactly_by_the_covariates_gives_no_inference() {
    // 期ごとに`y`が`x1`の一次式。回帰の係数が0でないので、残差の丸め誤差を通る。
    let data = data();
    for (level, panel) in [(0.0, true), (1e8, true), (0.0, false), (1e8, false)] {
        let mut columns = data.columns.clone();
        for row in 0..columns.y.len() {
            let t = columns.time[row] as f64;
            let effect = if is_treated_after(&columns, row) {
                2.0
            } else {
                0.0
            };
            columns.y[row] = level + t / 3.0 + (1.0 + t / 7.0) * data.covariates[0][row] + effect;
        }
        let input = if panel {
            columns.input()
        } else {
            columns.cross_section()
        };
        let input = input
            .unwrap()
            .with_covariates(&data.covariates[..1], vec!["x1".to_string()])
            .unwrap();

        let fitted = estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap();

        // 反復クロスセクションは処置群の共変量の分布が期で同じなので、効果はどちらも
        // 群の`x1`の平均に依らない。水準1e8では、値の丸めが`1e8 × 機械イプシロン`程度残る。
        for row in fitted.group_time_effects() {
            let label = format!(
                "level {level}, panel {panel}, ({}, {})",
                row.cohort, row.time
            );
            let expected = if row.time >= row.cohort { 2.0 } else { 0.0 };
            let effect = row.effect.unwrap();
            assert!(
                (effect - expected).abs() < 1e-7,
                "{label}: {effect} vs {expected}"
            );
            assert_eq!(row.inference, None, "{label}");
        }
    }
}

#[test]
fn nearly_collinear_covariates_among_the_controls_keep_the_std_error_accurate() {
    // 対照の中だけで`x2 = x1 + eps * u`。効果と標準誤差は`1 / eps`に比例するので、`eps`を
    // 掛けた値は`eps`に依らない。正規方程式で解くと条件数が2乗になり、`eps = 1e-9`で崩れる。
    let data = data();
    let scaled = |eps: f64| -> Vec<(f64, f64)> {
        let x1 = data.covariates[0].clone();
        let x2: Vec<f64> = (0..x1.len())
            .map(|row| {
                // 個体ごとに-3〜3。群の割り当て（個体の番号を3で割った余り）とは別の周期にする。
                let u = ((row / 5) % 7) as f64 - 3.0;
                let spread = if data.columns.treated[row] == 1.0 {
                    0.5 * u
                } else {
                    eps * u
                };
                x1[row] + spread
            })
            .collect();
        let input = data
            .columns
            .input()
            .unwrap()
            .with_covariates(&[x1, x2], names())
            .unwrap();
        estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust)
            .unwrap()
            .group_time_effects()
            .iter()
            .filter_map(|row| {
                let inference = row.inference?;
                Some((row.effect? * eps, inference.std_error * eps))
            })
            .collect()
    };

    let (moderate, near) = (scaled(1e-4), scaled(1e-9));

    assert_eq!(moderate.len(), 8);
    for ((effect, se), (near_effect, near_se)) in moderate.into_iter().zip(near) {
        assert!((near_effect - effect).abs() < 1e-2 * effect.abs() + 1e-3);
        assert!(
            (near_se - se).abs() < 1e-2 * se,
            "std error {near_se} vs {se}"
        );
    }
}

// ── 推定できないセル ──────────────────────────────────────────────

/// `covariates`を付けて推定した失敗。
fn failure(columns: &Columns, covariates: &[Vec<f64>], names: &[&str]) -> CausalError {
    let input = columns
        .input()
        .unwrap()
        .with_covariates(covariates, names.iter().map(|s| s.to_string()).collect())
        .unwrap();
    estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap_err()
}

#[test]
fn a_covariate_that_separates_the_groups_is_reported_with_the_cell() {
    let data = data();
    let d = data.columns.treated.clone();

    let error = failure(&data.columns, &[d], &["d"]);

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 3,
            time: 1,
            model: CellModel::PropensityScore,
            source: MleError::SeparationDetected,
        }
    );
    assert!(
        error.to_string().starts_with(
            "In the propensity score model for cohort '3' at time '1': The outcome is perfectly predicted"
        ),
        "{error}"
    );
}

#[test]
fn a_constant_covariate_is_collinear_with_the_intercept() {
    let data = data();
    let ones = vec![1.0; data.columns.y.len()];

    let error = failure(&data.columns, &[ones], &["one"]);

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 3,
            time: 1,
            model: CellModel::PropensityScore,
            source: MleError::SingularDesignMatrix {
                columns: vec!["const".to_string(), "one".to_string()],
            },
        }
    );
}

#[test]
fn a_covariate_that_separates_part_of_the_treated_units_is_separation() {
    let data = data();
    // 処置群の一部だけが1で、対照は常に0。
    let dummy: Vec<f64> = data
        .columns
        .treated
        .iter()
        .enumerate()
        .map(|(row, &d)| if d == 1.0 && row % 10 < 5 { 1.0 } else { 0.0 })
        .collect();

    let error = failure(&data.columns, &[dummy], &["dummy"]);

    // 対照では常に0なので、傾向スコアが準完全分離になる。
    assert!(
        matches!(
            error,
            CausalError::CellEstimation {
                model: CellModel::PropensityScore,
                source: MleError::SeparationDetected,
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn covariates_that_are_collinear_among_the_controls_name_the_control_regression() {
    let data = data();
    // 対照では`x2`が`x1`と同じで、処置群では半分ずつ上下にずれる。
    let x1 = data.covariates[0].clone();
    let x2: Vec<f64> = (0..x1.len())
        .map(|row| {
            let shift = if (row / 5) % 2 == 0 { 0.5 } else { -0.5 };
            x1[row] + shift * data.columns.treated[row]
        })
        .collect();

    let error = failure(&data.columns, &[x1, x2], &["x1", "x2"]);

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 3,
            time: 1,
            model: CellModel::ControlRegression,
            source: MleError::SingularDesignMatrix {
                columns: vec!["x1".to_string(), "x2".to_string()],
            },
        }
    );
}

#[test]
fn covariates_that_are_collinear_among_the_treated_name_the_treated_regression() {
    let data = data();
    // 処置群では`x2`が`x1`と同じで、対照では半分ずつ上下にずれる。
    let x1 = data.covariates[0].clone();
    let x2: Vec<f64> = (0..x1.len())
        .map(|row| {
            let shift = if (row / 5) % 2 == 0 { 0.5 } else { -0.5 };
            x1[row] + shift * (1.0 - data.columns.treated[row])
        })
        .collect();
    let input = data
        .columns
        .cross_section()
        .unwrap()
        .with_covariates(&[x1, x2], names())
        .unwrap();

    let error = estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap_err();

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 3,
            time: 1,
            model: CellModel::TreatedRegression,
            source: MleError::SingularDesignMatrix {
                columns: vec!["x1".to_string(), "x2".to_string()],
            },
        }
    );
}

#[test]
fn one_treated_row_per_period_fails_only_in_repeated_cross_sections() {
    // 処置群1個体。パネルは対照の回帰だけなので推定でき、反復クロスセクションは処置群の
    // 回帰が要る。
    let treatment: Vec<Option<i64>> = (0..8).map(|i| (i == 0).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64, (i * i) as f64]).collect();
    let columns = Columns::balanced(&[1, 2], &treatment, &outcomes);
    let x: Vec<f64> = (0..16)
        .map(|row| [3.0, 1.0, 5.0, 2.0, 7.0, 4.0, 0.0, 6.0][row / 2])
        .collect();
    let fit = |input: Result<DidInput, CausalError>| {
        let input = input
            .unwrap()
            .with_covariates(std::slice::from_ref(&x), vec!["x".to_string()])
            .unwrap();
        estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust)
    };

    assert!(fit(columns.input()).is_ok());
    assert_eq!(
        fit(columns.cross_section()).unwrap_err(),
        CausalError::CellEstimation {
            cohort: 2,
            time: 2,
            model: CellModel::TreatedRegression,
            source: CommonError::InsufficientObservations { n: 1, k: 2 }.into(),
        }
    );
}

#[test]
fn as_many_controls_as_coefficients_is_not_enough() {
    // 対照3個体、係数3個。
    let treatment: Vec<Option<i64>> = (0..10).map(|i| (i >= 3).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64, (i * i) as f64]).collect();
    let columns = Columns::balanced(&[1, 2], &treatment, &outcomes);
    let x1: Vec<f64> = (0..20).map(|row| ((row / 2) % 5) as f64).collect();
    let x2: Vec<f64> = (0..20).map(|row| ((row / 2) % 3) as f64).collect();

    let error = failure(&columns, &[x1, x2], &["x1", "x2"]);

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 2,
            time: 2,
            model: CellModel::ControlRegression,
            source: CommonError::InsufficientObservations { n: 3, k: 3 }.into(),
        }
    );
}

#[test]
fn trimming_every_control_of_the_base_period_is_an_error() {
    // 処置群620個体（うち600は両期とも`x = 1`）と対照4個体。対照の基準期の行だけが
    // `x = 1`で、傾向スコアが0.995以上になる。
    let treatment: Vec<Option<i64>> = (0..624).map(|i| (i >= 4).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..624)
        .map(|i| vec![(i % 7) as f64, (i % 5) as f64])
        .collect();
    let columns = Columns::balanced(&[1, 2], &treatment, &outcomes);
    let x: Vec<f64> = (0..624_usize)
        .flat_map(|i| match i {
            0..4 => [1.0, -(i as f64) / 3.0],
            4..24 => [-((i % 4) as f64) / 3.0, -((i % 4) as f64) / 3.0],
            _ => [1.0, 1.0],
        })
        .collect();
    let input = columns
        .cross_section()
        .unwrap()
        .with_covariates(&[x], vec!["x".to_string()])
        .unwrap();

    let error = estimate(&input, ControlGroup::NeverTreated, 0, &CovType::Robust).unwrap_err();

    assert_eq!(
        error,
        CausalError::PropensityScoreControlsAllTrimmed { cohort: 2, time: 2 }
    );
}

#[test]
fn covariate_columns_that_do_not_fit_the_data_are_internal_errors() {
    let input = staggered().input().unwrap();
    for (columns, names) in [
        (vec![vec![0.0; 108]], Vec::new()),
        (vec![vec![0.0; 107]], vec!["x".to_string()]),
    ] {
        let error = input.clone().with_covariates(&columns, names).unwrap_err();
        assert!(
            matches!(error, CausalError::Common(CommonError::Internal { .. })),
            "{error:?}"
        );
    }
}

#[test]
fn too_few_controls_for_the_outcome_regression_is_reported() {
    // 対照2個体、処置8個体。係数は3個。
    let treatment: Vec<Option<i64>> = (0..10).map(|i| (i >= 2).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64, (i * i) as f64]).collect();
    let columns = Columns::balanced(&[1, 2], &treatment, &outcomes);
    let x1: Vec<f64> = (0..20).map(|row| ((row / 2) % 5) as f64).collect();
    let x2: Vec<f64> = (0..20).map(|row| ((row / 2) % 3) as f64).collect();

    let error = failure(&columns, &[x1, x2], &["x1", "x2"]);

    assert_eq!(
        error,
        CausalError::CellEstimation {
            cohort: 2,
            time: 2,
            model: CellModel::ControlRegression,
            source: CommonError::InsufficientObservations { n: 2, k: 3 }.into(),
        }
    );
}

#[test]
fn trimming_every_control_is_an_error() {
    // 共変量がほぼ何も説明しないと、傾向スコアは処置群の割合（1200/1204 > 0.995）になる。
    let treatment: Vec<Option<i64>> = (0..1204).map(|i| (i >= 4).then_some(2)).collect();
    let outcomes: Vec<Vec<f64>> = (0..1204)
        .map(|i| vec![(i % 7) as f64, (i % 5) as f64])
        .collect();
    let columns = Columns::balanced(&[1, 2], &treatment, &outcomes);
    let x: Vec<f64> = (0..2408).map(|row| ((row / 2) % 2) as f64).collect();

    let error = failure(&columns, &[x], &["x"]);

    assert_eq!(
        error,
        CausalError::PropensityScoreControlsAllTrimmed { cohort: 2, time: 2 }
    );
}
