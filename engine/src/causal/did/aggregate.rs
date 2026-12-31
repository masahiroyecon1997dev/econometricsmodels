//! ATT(g,t)の集約（全体・群ごと・イベントスタディ・暦時間）。
//!
//! 群をまたぐ平均は、群の大きさ（群の単位の数。パネルは個体、反復クロスセクションは行）で
//! 重み付けする。大きさの構成比はデータから推定するので、その分を影響関数に足す。平均する値を
//! `a_g`、その平均を`θ`、含まれる群の構成比の和を`P`とすると、群`g`に属する単位の追加の項は
//! `(a_g − θ) / P`（含まれない群の単位は0）。
//!
//! 推定できない(g,t)は集約から除き、残りで重みを作り直す。

use std::collections::{BTreeMap, BTreeSet};

use faer::Mat;

use super::att_gt::{Comparison, EffectInference};
use super::cov::{covariance, inference, std_error};
use super::input::DidInput;
use crate::shared::group_codes::GroupCodes;

/// 全体ATT。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverallEffect {
    pub effect: f64,
    /// 標準誤差が丸め誤差の範囲で0なら`None`。
    pub inference: Option<EffectInference>,
}

/// 相対時点ごとの効果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventStudyEffect {
    pub relative_time: i64,
    /// 平均した群の数。基準期の行は、推定できる比較がある群のうち、基準期がこの相対時点の数。
    pub n_cohorts: usize,
    /// 基準期の行は0。
    pub effect: f64,
    /// 基準期の行と、標準誤差が丸め誤差の範囲で0の行は`None`。
    pub inference: Option<EffectInference>,
}

/// 群ごとの、処置後の効果の平均。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CohortEffect {
    /// 処置が始まる時点の添字。
    pub cohort: usize,
    /// 群の単位の数。
    pub n_treated: usize,
    /// 全体ATTでの重み。
    pub weight: f64,
    /// 平均した処置後の期数。
    pub n_periods: usize,
    pub effect: f64,
    pub inference: Option<EffectInference>,
}

/// 時点ごとの、処置が始まっている群の効果の平均。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalendarEffect {
    /// 時点の添字。
    pub time: usize,
    pub n_cohorts: usize,
    pub effect: f64,
    pub inference: Option<EffectInference>,
}

/// [`aggregate`]の結果。
#[derive(Debug, Clone)]
pub(super) struct Aggregates {
    pub(super) overall: OverallEffect,
    pub(super) event_study: Vec<EventStudyEffect>,
    pub(super) cohort_effects: Vec<CohortEffect>,
    pub(super) calendar_effects: Vec<CalendarEffect>,
    /// 基準期を除くイベントスタディの共分散行列。並びは`event_study_cov_times`。
    pub(super) event_study_cov: Mat<f64>,
    pub(super) event_study_cov_times: Vec<i64>,
    /// 共分散の各行の係数が平均した(g,t)の期の内訳。並びは`event_study_cov_times`。
    pub(super) event_study_periods: Vec<AveragedPeriods>,
}

/// 相対時点の係数が平均した(g,t)に含まれる、処置前の期の種類。
#[derive(Debug, Clone, Copy)]
pub(super) struct AveragedPeriods {
    /// 予期の期間より前の(g,t)を含む。
    pub(super) pre_treatment: bool,
    /// 予期の期間の(g,t)を含む。
    pub(super) anticipation: bool,
}

/// 平均の対象になる1つの値（ある(g,t)の効果か、群の平均）。
struct Item {
    cohort: usize,
    effect: f64,
    scale: f64,
    /// この値を作る`(比較の添字, 重み)`。
    terms: Vec<(usize, f64)>,
}

struct Aggregator<'a> {
    input: &'a DidInput,
    comparisons: &'a [Comparison],
    /// 群（時点の添字）ごとの単位の数。
    sizes: BTreeMap<usize, usize>,
    /// 単位ごとのクラスター。
    clusters: Option<&'a GroupCodes>,
}

impl Aggregator<'_> {
    /// 1つの(g,t)の値。
    fn cell(&self, index: usize, effect: f64) -> Item {
        let comparison = &self.comparisons[index];
        Item {
            cohort: comparison.cohort,
            effect,
            scale: comparison.scale(),
            terms: vec![(index, 1.0)],
        }
    }

    /// `terms`の影響関数の重みつきの和の`factor`倍を`psi`に足す。
    fn add_terms(&self, terms: &[(usize, f64)], factor: f64, psi: &mut [f64]) {
        for &(index, weight) in terms {
            self.comparisons[index].add_influence(self.input, factor * weight, psi);
        }
    }

    /// 群`g`に属する単位の項`deviations[g]`を`psi`に足す。
    ///
    /// クラスターがある場合は、クラスター内の和だけが使われるので、`件数 × 項`を群について
    /// 合計してから1単位に足す。単位ごとに足すと、和が0になるとき（群の項が1つのクラスター内で
    /// 打ち消し合う）の丸め誤差が件数とともに増え、0の判定をすり抜ける。
    fn add_weight_term(&self, deviations: &BTreeMap<usize, f64>, psi: &mut [f64]) {
        let included = self
            .input
            .cohorts
            .iter()
            .enumerate()
            .filter_map(|(unit, cohort)| {
                let g = (*cohort)?;
                deviations.get(&g).map(|&deviation| (unit, g, deviation))
            });
        let Some(clusters) = self.clusters else {
            for (unit, _, deviation) in included {
                psi[unit] += deviation;
            }
            return;
        };
        // `(クラスター, 群)`ごとの件数と項。
        let mut blocks: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();
        for (unit, g, deviation) in included {
            blocks
                .entry((clusters.codes()[unit], g))
                .or_insert((0, deviation))
                .0 += 1;
        }
        // クラスターごとの合計を、そのクラスターの最後の単位に足す。先に足すと、大きな途中の和に
        // 残りの単位の値が足され、丸め誤差が件数とともに増える。
        let mut totals = vec![0.0; clusters.n_groups()];
        for ((cluster, _), (count, deviation)) in blocks {
            totals[cluster] += count as f64 * deviation;
        }
        let mut last_units = vec![0; clusters.n_groups()];
        for (unit, &cluster) in clusters.codes().iter().enumerate() {
            last_units[cluster] = unit;
        }
        for (&unit, total) in last_units.iter().zip(totals) {
            psi[unit] += total;
        }
    }

    /// `items`を群の大きさで重み付けして平均し、`(平均, 尺度)`を返して、影響関数を`psi`に
    /// 書く。`items`の群は重複しないこと。
    fn by_cohort_size(&self, items: &[Item], psi: &mut [f64]) -> (f64, f64) {
        let total: usize = items.iter().map(|item| self.sizes[&item.cohort]).sum();
        let share = |item: &Item| self.sizes[&item.cohort] as f64 / total as f64;
        let effect: f64 = items.iter().map(|item| share(item) * item.effect).sum();
        let scale: f64 = items.iter().map(|item| share(item) * item.scale).sum();

        psi.fill(0.0);
        for item in items {
            self.add_terms(&item.terms, share(item), psi);
        }
        // 構成比を推定した分。`1 / P = 単位数 / total`。
        let inverse_share = self.input.n_units() as f64 / total as f64;
        let deviations: BTreeMap<usize, f64> = items
            .iter()
            .map(|item| (item.cohort, (item.effect - effect) * inverse_share))
            .collect();
        self.add_weight_term(&deviations, psi);
        (effect, scale)
    }
}

/// `comparisons`を集約する。`relative_times`は各比較の相対時点。処置後に推定できる(g,t)が
/// 1つ以上あること（呼び出し側が保証する）。
pub(super) fn aggregate(
    input: &DidInput,
    comparisons: &[Comparison],
    relative_times: &[i64],
    clusters: Option<&GroupCodes>,
    critical_value: f64,
) -> Aggregates {
    let mut sizes = BTreeMap::new();
    for &g in input.cohorts.iter().flatten() {
        *sizes.entry(g).or_insert(0) += 1;
    }
    let aggregator = Aggregator {
        input,
        comparisons,
        sizes,
        clusters,
    };
    // 推定できる、基準期でない(g,t)の`(添字, 効果)`。
    let estimates: Vec<(usize, f64)> = comparisons
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_reference())
        .filter_map(|(i, c)| c.effect().map(|effect| (i, effect)))
        .collect();
    let is_post = |i: usize| comparisons[i].time >= comparisons[i].cohort;
    let mut psi = vec![0.0; input.n_units()];
    let test = |effect: f64, scale: f64, psi: &[f64]| {
        inference(effect, std_error(psi, clusters), scale, critical_value)
    };

    // 群ごと。
    let mut post_cells: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    for &(i, effect) in estimates.iter().filter(|&&(i, _)| is_post(i)) {
        post_cells
            .entry(comparisons[i].cohort)
            .or_default()
            .push((i, effect));
    }
    let cohort_items: Vec<Item> = post_cells
        .iter()
        .map(|(&cohort, cells)| {
            let weight = 1.0 / cells.len() as f64;
            Item {
                cohort,
                effect: cells.iter().map(|&(_, effect)| effect).sum::<f64>() * weight,
                scale: cells
                    .iter()
                    .map(|&(i, _)| comparisons[i].scale())
                    .sum::<f64>()
                    * weight,
                terms: cells.iter().map(|&(i, _)| (i, weight)).collect(),
            }
        })
        .collect();
    let total: usize = cohort_items
        .iter()
        .map(|item| aggregator.sizes[&item.cohort])
        .sum();
    let cohort_effects = cohort_items
        .iter()
        .map(|item| {
            psi.fill(0.0);
            aggregator.add_terms(&item.terms, 1.0, &mut psi);
            let n_treated = aggregator.sizes[&item.cohort];
            CohortEffect {
                cohort: item.cohort,
                n_treated,
                weight: n_treated as f64 / total as f64,
                n_periods: item.terms.len(),
                effect: item.effect,
                inference: test(item.effect, item.scale, &psi),
            }
        })
        .collect();

    // 全体。
    let (effect, scale) = aggregator.by_cohort_size(&cohort_items, &mut psi);
    let overall = OverallEffect {
        effect,
        inference: test(effect, scale, &psi),
    };

    // 時点ごと。
    let mut by_time: BTreeMap<usize, Vec<Item>> = BTreeMap::new();
    for &(i, effect) in estimates.iter().filter(|&&(i, _)| is_post(i)) {
        by_time
            .entry(comparisons[i].time)
            .or_default()
            .push(aggregator.cell(i, effect));
    }
    let calendar_effects = by_time
        .iter()
        .map(|(&time, items)| {
            let (effect, scale) = aggregator.by_cohort_size(items, &mut psi);
            CalendarEffect {
                time,
                n_cohorts: items.len(),
                effect,
                inference: test(effect, scale, &psi),
            }
        })
        .collect();

    // イベントスタディ。同じ群の(g,t)は相対時点が互いに異なる。
    let mut by_relative_time: BTreeMap<i64, Vec<Item>> = BTreeMap::new();
    for &(i, effect) in &estimates {
        by_relative_time
            .entry(relative_times[i])
            .or_default()
            .push(aggregator.cell(i, effect));
    }
    let event_study_cov_times: Vec<i64> = by_relative_time.keys().copied().collect();
    let event_study_periods: Vec<AveragedPeriods> = by_relative_time
        .values()
        .map(|items| {
            let cells = || {
                items
                    .iter()
                    .flat_map(|item| &item.terms)
                    .map(|&(i, _)| &comparisons[i])
            };
            AveragedPeriods {
                pre_treatment: cells().any(Comparison::is_pre_treatment),
                anticipation: cells().any(Comparison::is_anticipation),
            }
        })
        .collect();
    // 推定値の無い相対時点は、基準期の行にする。不等間隔の時点を値で数えると、ある群の基準期と
    // 別の群の推定値が同じ相対時点になりうるが、そのときは推定値だけを平均する。
    let mut reference_cohorts: BTreeMap<i64, usize> = BTreeMap::new();
    let estimated_cohorts: BTreeSet<usize> = estimates
        .iter()
        .map(|&(i, _)| comparisons[i].cohort)
        .collect();
    for (i, comparison) in comparisons.iter().enumerate() {
        if comparison.is_reference() && estimated_cohorts.contains(&comparison.cohort) {
            *reference_cohorts.entry(relative_times[i]).or_insert(0) += 1;
        }
    }

    let mut influences = Mat::<f64>::zeros(input.n_units(), by_relative_time.len());
    let mut rows: BTreeMap<i64, EventStudyEffect> = BTreeMap::new();
    for (column, (&relative_time, items)) in by_relative_time.iter().enumerate() {
        let (effect, scale) = aggregator.by_cohort_size(items, &mut psi);
        for (unit, &value) in psi.iter().enumerate() {
            *influences.get_mut(unit, column) = value;
        }
        rows.insert(
            relative_time,
            EventStudyEffect {
                relative_time,
                n_cohorts: items.len(),
                effect,
                inference: test(effect, scale, &psi),
            },
        );
    }
    for (relative_time, n_cohorts) in reference_cohorts {
        rows.entry(relative_time).or_insert(EventStudyEffect {
            relative_time,
            n_cohorts,
            effect: 0.0,
            inference: None,
        });
    }

    // 検定できない（標準誤差が丸め誤差の範囲で0の）推定値は、共分散の行と列も0にする。
    // 丸め誤差の値を残すと、共分散を使う検定が巨大な統計量を返しうる。
    let testable: Vec<bool> = event_study_cov_times
        .iter()
        .map(|e| rows.get(e).is_some_and(|row| row.inference.is_some()))
        .collect();
    let mut event_study_cov = covariance(&influences, clusters);
    for a in 0..testable.len() {
        for b in 0..testable.len() {
            if !(testable[a] && testable[b]) {
                *event_study_cov.get_mut(a, b) = 0.0;
            }
        }
    }

    Aggregates {
        overall,
        event_study: rows.into_values().collect(),
        cohort_effects,
        calendar_effects,
        event_study_cov,
        event_study_cov_times,
        event_study_periods,
    }
}
