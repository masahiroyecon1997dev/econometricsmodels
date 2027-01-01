//! 群`g`と時点`t`ごとの比較と、その影響関数。
//!
//! どちらのデータの形でも、ATT(g,t)は「符号つきの群の平均の和」になる。パネルは、群`g`と対照の
//! 2群の、個体ごとの変化（時点`t` − 基準期）の平均の差。反復クロスセクションは、群`g`と対照の
//! それぞれを時点`t`と基準期に分けた4群の、値の平均の差の差。
//!
//! 影響関数は`単位数×(g,t)の数`の行列としては持たず、比較の要約（平均と件数）から
//! 必要なときに組み立てる（群と時点が多いと、密な行列は数GBになる）。

use super::doubly_robust::{self, DoublyRobust};
use super::input::{DidInput, Sample};
use super::options::ControlGroup;
use crate::causal::common::CausalError;
use crate::shared::inference::InferenceStat;

/// 効果の推論の値（検定分布は標準正規分布）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectInference {
    pub std_error: f64,
    pub stat: InferenceStat,
}

/// ある群と時点の処置効果ATT(g,t)。`cohort`と`time`は時点の添字。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupTimeEffect {
    pub cohort: usize,
    pub time: usize,
    /// 処置の開始からの経過（`RelativeTime`の数え方）。
    pub relative_time: i64,
    /// 比較に使った処置群の件数。パネルは時点`time`と基準期の両方で観測された個体数、
    /// 反復クロスセクションは時点`time`の観測数。
    pub n_treated: usize,
    /// 対照の件数（数え方は`n_treated`と同じ）。
    pub n_control: usize,
    /// 傾向スコアが0.995以上で、重みを0にした対照の件数。反復クロスセクションは基準期と
    /// 時点`time`の合計。共変量が無い場合と基準期の行は0。
    pub n_trimmed: usize,
    /// 基準期の行は0。比較に要る群のどれかが空なら`None`（反復クロスセクションでは、
    /// 基準期の観測が無い場合を含む）。
    pub effect: Option<f64>,
    /// 基準期の行、推定できない行、標準誤差が丸め誤差の範囲で0の行は`None`。
    pub inference: Option<EffectInference>,
}

/// 比較の群。反復クロスセクションの基準期の観測だけが`*_BASE`に入る。
pub(super) const TREATED: usize = 0;
pub(super) const TREATED_BASE: usize = 1;
pub(super) const CONTROL: usize = 2;
pub(super) const CONTROL_BASE: usize = 3;
/// ATT(g,t)を作るときの、群の平均の符号。
const SIGNS: [f64; 4] = [1.0, -1.0, -1.0, 1.0];

/// ある(g,t)の比較の要約。
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Comparison {
    pub(super) cohort: usize,
    pub(super) time: usize,
    pub(super) base: usize,
    pub(super) control_group: ControlGroup,
    pub(super) anticipation: usize,
    /// このデータの形の比較に要る群。
    required: &'static [usize],
    counts: [usize; 4],
    means: [f64; 4],
    /// 群ごとの、比較に使った値の大きさの二乗平均平方根（丸め誤差の尺度）。
    magnitudes: [f64; 4],
    /// 共変量がある場合の推定（[`Comparison::adjust`]）。
    adjusted: Option<DoublyRobust>,
}

/// 個体が、ある比較で属する側。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Treated,
    Control,
    Unused,
}

/// 単位が比較に加える観測。
pub(super) struct Observation {
    pub(super) part: usize,
    /// パネルは変化、反復クロスセクションは値。
    pub(super) value: f64,
    /// 共変量を取る入力の行。パネルは比較する2期のうち早い方の行。
    pub(super) row: usize,
    /// `value`を作るのに使った値の大きさ（丸め誤差の尺度）。
    magnitude: f64,
}

impl Comparison {
    /// 群`cohort`と時点`time`の比較を作る。呼び出し側が`cohort > anticipation`
    /// （基準期がある）を保証すること。
    pub(super) fn new(
        input: &DidInput,
        cohort: usize,
        time: usize,
        control_group: ControlGroup,
        anticipation: usize,
    ) -> Self {
        let required: &'static [usize] = match input.sample {
            Sample::Panel { .. } => &[TREATED, CONTROL],
            Sample::CrossSection { .. } => &[TREATED, TREATED_BASE, CONTROL, CONTROL_BASE],
        };
        let mut comparison = Self {
            cohort,
            time,
            base: cohort - 1 - anticipation,
            control_group,
            anticipation,
            required,
            counts: [0; 4],
            means: [0.0; 4],
            magnitudes: [0.0; 4],
            adjusted: None,
        };
        let mut counts = [0_usize; 4];
        let mut sums = [0.0; 4];
        let mut squares = [0.0; 4];
        comparison.for_each_observation(input, |_, o| {
            counts[o.part] += 1;
            sums[o.part] += o.value;
            squares[o.part] += o.magnitude * o.magnitude;
        });
        // 空の群の平均は0のままだが、その群が要る比較は`effect`が`None`を返す。
        let per_part =
            |total: [f64; 4]| std::array::from_fn(|part| total[part] / counts[part].max(1) as f64);
        comparison.counts = counts;
        comparison.means = per_part(sums);
        comparison.magnitudes = per_part(squares).map(f64::sqrt);
        // 単純な加算の平均は、誤差が件数とともに増える。偏差の和で補正すると、群内の値が
        // 同じなら平均がその値に一致し、数学的に0の標準誤差が件数によらず小さくなる。
        let means = comparison.means;
        let mut residuals = [0.0; 4];
        comparison.for_each_observation(input, |_, o| residuals[o.part] += o.value - means[o.part]);
        let corrections: [f64; 4] = per_part(residuals);
        for (mean, correction) in comparison.means.iter_mut().zip(corrections) {
            *mean += correction;
        }
        comparison
    }

    /// 基準期そのものの行か。
    pub(super) fn is_reference(&self) -> bool {
        self.time == self.base
    }

    /// 時点`time`が、予期の期間より前か。
    pub(super) fn is_pre_treatment(&self) -> bool {
        self.time + self.anticipation < self.cohort
    }

    /// 時点`time`が予期の期間にあるか。
    pub(super) fn is_anticipation(&self) -> bool {
        self.time < self.cohort && !self.is_pre_treatment()
    }

    /// 比較に使った処置群の件数（時点`time`の側）。
    pub(super) fn n_treated(&self) -> usize {
        self.counts[TREATED]
    }

    /// 対照の件数（時点`time`の側）。
    pub(super) fn n_control(&self) -> usize {
        self.counts[CONTROL]
    }

    /// 共変量を使う二重頑健推定に置き換える。`effect`が`Some`の、基準期でない比較で
    /// だけ呼ぶこと。
    ///
    /// # Errors
    /// [`doubly_robust::fit`]参照。
    pub(super) fn adjust(&mut self, input: &DidInput) -> Result<(), CausalError> {
        self.adjusted = Some(doubly_robust::fit(input, self)?);
        Ok(())
    }

    /// 重みを0にした対照の件数。
    pub(super) fn n_trimmed(&self) -> usize {
        self.adjusted.as_ref().map_or(0, DoublyRobust::n_trimmed)
    }

    /// 群`part`の値の平均。
    pub(super) fn mean(&self, part: usize) -> f64 {
        self.means[part]
    }

    /// ATT(g,t)。比較に要る群のどれかが空なら`None`。
    pub(super) fn effect(&self) -> Option<f64> {
        if let Some(adjusted) = &self.adjusted {
            return Some(adjusted.effect());
        }
        self.required
            .iter()
            .all(|&part| self.counts[part] > 0)
            .then(|| {
                self.required
                    .iter()
                    .map(|&part| SIGNS[part] * self.means[part])
                    .sum()
            })
    }

    /// 単位ごとの影響関数の`weight`倍を`out`（長さは単位数）に足す。影響関数は
    /// `ATT̂ - ATT ≈ Σψ_i / n`となる尺度（`n`は全単位数）。`effect`が`Some`の、基準期でない
    /// 比較でだけ呼ぶこと。
    pub(super) fn add_influence(&self, input: &DidInput, weight: f64, out: &mut [f64]) {
        debug_assert!(self.effect().is_some() && !self.is_reference());
        if let Some(adjusted) = &self.adjusted {
            adjusted.add_influence(input, self, weight, out);
            return;
        }
        let n = input.n_units() as f64;
        self.for_each_observation(input, |unit, o| {
            out[unit] += weight
                * SIGNS[o.part]
                * (n / self.counts[o.part] as f64)
                * (o.value - self.means[o.part]);
        });
    }

    /// 丸め誤差の尺度（比較する値の大きさ）。`cov::is_zero_up_to_rounding`に渡す。
    pub(super) fn scale(&self) -> f64 {
        self.required.iter().map(|&p| self.magnitudes[p]).sum()
    }

    /// この比較に観測を加える単位ごとに`f`を呼ぶ。反復クロスセクションは、時点と基準期の行
    /// だけを走査する。
    pub(super) fn for_each_observation(
        &self,
        input: &DidInput,
        mut f: impl FnMut(usize, Observation),
    ) {
        let mut visit = |unit: usize| {
            if let Some(observation) = self.observation(input, unit) {
                f(unit, observation);
            }
        };
        match &input.sample {
            Sample::Panel { .. } => (0..input.n_units()).for_each(&mut visit),
            Sample::CrossSection { rows, offsets, .. } => {
                let base = (!self.is_reference()).then_some(self.base);
                for t in std::iter::once(self.time).chain(base) {
                    rows[offsets[t]..offsets[t + 1]]
                        .iter()
                        .copied()
                        .for_each(&mut visit);
                }
            }
        }
    }

    fn observation(&self, input: &DidInput, unit: usize) -> Option<Observation> {
        let first_part = match self.arm(input.cohorts[unit]) {
            Arm::Treated => TREATED,
            Arm::Control => CONTROL,
            Arm::Unused => return None,
        };
        match &input.sample {
            Sample::Panel {
                offsets,
                times,
                outcomes,
                rows,
                ..
            } => {
                let observed = offsets[unit]..offsets[unit + 1];
                let position = |time: usize| {
                    times[observed.clone()]
                        .binary_search(&time)
                        .ok()
                        .map(|i| observed.start + i)
                };
                let (at_time, at_base) = (position(self.time)?, position(self.base)?);
                let (now, base) = (outcomes[at_time], outcomes[at_base]);
                let earlier = if self.time < self.base {
                    at_time
                } else {
                    at_base
                };
                Some(Observation {
                    part: first_part,
                    row: rows[earlier],
                    value: now - base,
                    magnitude: now.abs() + base.abs(),
                })
            }
            Sample::CrossSection {
                times, outcomes, ..
            } => {
                // 基準期の行（`time == base`）では、観測は時点の側に入る。
                let part = if times[unit] == self.time {
                    first_part
                } else if times[unit] == self.base {
                    first_part + 1
                } else {
                    return None;
                };
                Some(Observation {
                    part,
                    row: unit,
                    value: outcomes[unit],
                    magnitude: outcomes[unit].abs(),
                })
            }
        }
    }

    fn arm(&self, cohort: Option<usize>) -> Arm {
        match cohort {
            Some(g) if g == self.cohort => Arm::Treated,
            None => Arm::Control,
            Some(g) => match self.control_group {
                ControlGroup::NeverTreated => Arm::Unused,
                // 時点`s`で未処置かつ予期の期間の外、は`s + anticipation < g`。
                ControlGroup::NotYetTreated => {
                    if self.time.max(self.base) + self.anticipation < g {
                        Arm::Control
                    } else {
                        Arm::Unused
                    }
                }
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::did::test_support::Columns;

    /// 個体0は処置なし、1は時点3、2は時点4、3は時点3から処置。
    fn columns() -> Columns {
        Columns::balanced(
            &[1, 2, 3, 4],
            &[None, Some(3), Some(4), Some(3)],
            &[
                vec![1.0, 2.0, 4.0, 7.0],
                vec![0.0, 1.0, 10.0, 12.0],
                vec![5.0, 9.0, 14.0, 30.0],
                vec![2.0, 5.0, 16.0, 20.0],
            ],
        )
    }

    fn input() -> DidInput {
        columns().input().unwrap()
    }

    #[test]
    fn never_treated_controls_give_the_two_by_two_difference() {
        // 群は時点3（添字2）、基準期は添字1。変化は個体1が9、個体3が11、対照の個体0が2。
        let c = Comparison::new(&input(), 2, 2, ControlGroup::NeverTreated, 0);

        assert_eq!((c.base, c.n_treated(), c.n_control()), (1, 2, 1));
        assert_eq!(c.effect(), Some(10.0 - 2.0));
    }

    #[test]
    fn not_yet_treated_controls_are_untreated_in_both_periods() {
        let data = input();
        // t=添字2: 時点4から処置の個体2はまだ未処置なので対照に入る。
        let early = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 0);
        assert_eq!(early.n_control(), 2);
        assert_eq!(early.effect(), Some(10.0 - (2.0 + 5.0) / 2.0));
        // t=添字3: 個体2は処置が始まっているので除く。
        let late = Comparison::new(&data, 2, 3, ControlGroup::NotYetTreated, 0);
        assert_eq!(late.n_control(), 1);
        // 予期が1期あると、個体2は添字2でも対照にならない。
        let anticipated = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 1);
        assert_eq!((anticipated.base, anticipated.n_control()), (0, 1));
    }

    #[test]
    fn a_later_cohort_uses_the_base_period_for_the_control_window() {
        // 群は時点4（添字3）、基準期は添字2。時点3から処置の群は基準期で処置済み。
        let c = Comparison::new(&input(), 3, 0, ControlGroup::NotYetTreated, 0);

        assert_eq!(c.n_control(), 1);
    }

    #[test]
    fn a_comparison_without_controls_has_no_effect() {
        let mut data = input();
        data.cohorts = vec![Some(3), Some(2), Some(3), Some(2)];
        let c = Comparison::new(&data, 2, 3, ControlGroup::NotYetTreated, 0);

        assert_eq!(c.n_control(), 0);
        assert_eq!(c.effect(), None);
    }

    #[test]
    fn influence_is_the_scaled_deviation_from_each_group_mean() {
        let data = input();
        let c = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 0);
        let mut psi = vec![0.0; 4];

        c.add_influence(&data, 1.0, &mut psi);

        // n=4、処置2個体（変化9・11、平均10）、対照2個体（変化2・5、平均3.5）。
        assert_eq!(psi, vec![3.0, -2.0, -3.0, 2.0]);
    }

    #[test]
    fn an_unbalanced_panel_uses_the_entities_observed_in_both_periods() {
        let mut data = columns();
        // 個体1の基準期（添字1）の行を除くと、群の変化は個体3の11だけになる。
        data.remove(5);
        let input = data.input().unwrap();

        let c = Comparison::new(&input, 2, 2, ControlGroup::NeverTreated, 0);
        let mut psi = vec![0.0; 4];
        c.add_influence(&input, 1.0, &mut psi);

        assert_eq!((c.n_treated(), c.n_control()), (1, 1));
        assert_eq!(c.effect(), Some(11.0 - 2.0));
        assert_eq!(psi, vec![0.0; 4]);
    }

    #[test]
    fn a_cohort_without_entities_observed_in_both_periods_has_no_effect() {
        let mut data = columns();
        // 個体1と3の基準期（添字1）の行を除く。
        data.remove(13);
        data.remove(5);
        let c = Comparison::new(&data.input().unwrap(), 2, 2, ControlGroup::NeverTreated, 0);

        assert_eq!((c.n_treated(), c.n_control()), (0, 1));
        assert_eq!(c.effect(), None);
    }

    #[test]
    fn a_cross_section_takes_the_difference_in_differences_of_the_cell_means() {
        let mut data = columns();
        // 群の基準期の観測を1つ減らすと、基準期の平均は個体3の行の5になる。
        data.remove(5);
        let input = data.cross_section().unwrap();

        let c = Comparison::new(&input, 2, 2, ControlGroup::NeverTreated, 0);

        assert_eq!((c.n_treated(), c.n_control()), (2, 1));
        assert_eq!(c.effect(), Some(((10.0 + 16.0) / 2.0 - 5.0) - (4.0 - 2.0)));
        let mut psi = vec![0.0; input.n_units()];
        c.add_influence(&input, 1.0, &mut psi);
        // n=15。時点の行は平均13からの偏差にn/2、基準期の行は1件ずつで偏差0。
        let nonzero: Vec<f64> = psi.into_iter().filter(|&p| p != 0.0).collect();
        assert_eq!(nonzero, vec![-22.5, 22.5]);
    }

    #[test]
    fn a_cross_section_without_base_period_observations_has_no_effect() {
        let mut data = columns();
        data.remove(13);
        data.remove(5);
        let c = Comparison::new(
            &data.cross_section().unwrap(),
            2,
            2,
            ControlGroup::NeverTreated,
            0,
        );

        assert_eq!((c.n_treated(), c.n_control()), (2, 1));
        assert_eq!(c.effect(), None);
    }
}
