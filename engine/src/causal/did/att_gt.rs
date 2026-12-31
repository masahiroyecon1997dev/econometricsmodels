//! 群`g`と時点`t`ごとの2×2比較と、その影響関数。
//!
//! 影響関数は`個体数×(g,t)の数`の行列としては持たず、比較の要約（平均と人数）から
//! 必要なときに組み立てる（群と時点が多いと、密な行列は数GBになる）。

use super::input::DidInput;
use super::options::ControlGroup;
use crate::shared::inference::InferenceStat;

/// ある(g,t)の推論の値（検定分布は標準正規分布）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellInference {
    pub std_error: f64,
    pub stat: InferenceStat,
}

/// ある群と時点の処置効果ATT(g,t)。`cohort`と`time`は時点の添字。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupTimeEffect {
    pub cohort: usize,
    pub time: usize,
    pub n_treated: usize,
    /// 対照の個体数。0なら推定できず、`effect`は`None`。
    pub n_control: usize,
    /// 基準期の行は0。
    pub effect: Option<f64>,
    /// 基準期の行、推定できない行、標準誤差が丸め誤差の範囲で0の行は`None`。
    pub inference: Option<CellInference>,
}

/// ある(g,t)の比較の要約。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Comparison {
    pub(super) cohort: usize,
    pub(super) time: usize,
    pub(super) base: usize,
    pub(super) control_group: ControlGroup,
    pub(super) anticipation: usize,
    pub(super) n_treated: usize,
    pub(super) n_control: usize,
    /// 群`g`と対照の、基準期からの変化の平均。
    mean_treated: f64,
    mean_control: f64,
}

/// 個体が、ある比較で属する側。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Treated,
    Control,
    Unused,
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
        let mut comparison = Self {
            cohort,
            time,
            base: cohort - 1 - anticipation,
            control_group,
            anticipation,
            n_treated: 0,
            n_control: 0,
            mean_treated: 0.0,
            mean_control: 0.0,
        };
        let (mut sum_treated, mut sum_control) = (0.0, 0.0);
        for unit in 0..input.n_units() {
            match comparison.arm(input.cohorts[unit]) {
                Arm::Treated => {
                    comparison.n_treated += 1;
                    sum_treated += comparison.change(input, unit);
                }
                Arm::Control => {
                    comparison.n_control += 1;
                    sum_control += comparison.change(input, unit);
                }
                Arm::Unused => {}
            }
        }
        // 対照が無いときの`mean_control`はNaNになるが、`effect`が`None`を返すので使わない。
        comparison.mean_treated = sum_treated / comparison.n_treated as f64;
        comparison.mean_control = sum_control / comparison.n_control as f64;
        comparison
    }

    /// 基準期そのものの行か。
    pub(super) fn is_reference(&self) -> bool {
        self.time == self.base
    }

    /// ATT(g,t)。対照が無ければ`None`。
    pub(super) fn effect(&self) -> Option<f64> {
        (self.n_control > 0).then_some(self.mean_treated - self.mean_control)
    }

    /// 個体ごとの影響関数を`out`（長さは個体数）に書く。`ATT̂ - ATT ≈ Σψ_i / n`となる
    /// 尺度（`n`は全個体数）。対照がある比較でだけ呼ぶこと。
    pub(super) fn influence(&self, input: &DidInput, out: &mut [f64]) {
        debug_assert!(self.n_control > 0);
        let n = input.n_units() as f64;
        let weight_treated = n / self.n_treated as f64;
        let weight_control = n / self.n_control as f64;
        for (unit, psi) in out.iter_mut().enumerate() {
            *psi = match self.arm(input.cohorts[unit]) {
                Arm::Treated => weight_treated * (self.change(input, unit) - self.mean_treated),
                Arm::Control => -weight_control * (self.change(input, unit) - self.mean_control),
                Arm::Unused => 0.0,
            };
        }
    }

    /// 標準誤差`std_error`が、丸め誤差の範囲で0か。
    ///
    /// 群内の変化がすべて同じ値のときや、群や対照がそれぞれ1つのクラスターに収まるとき、
    /// 標準誤差は数学的には0だが、浮動小数点では`1e-16`程度の値になりうる。そのまま検定すると
    /// 巨大な統計量になる。比較する2期の値の大きさに影響関数の重みを掛けた尺度に対して、
    /// `個体数 × 機械イプシロン`倍以下を0とする（`y`の単位を変えても判定は変わらない）。
    pub(super) fn is_zero_up_to_rounding(&self, input: &DidInput, std_error: f64) -> bool {
        let n = input.n_units() as f64;
        let sum_of_squares: f64 = (0..input.n_units())
            .map(|unit| {
                let count = match self.arm(input.cohorts[unit]) {
                    Arm::Treated => self.n_treated,
                    Arm::Control => self.n_control,
                    Arm::Unused => return 0.0,
                };
                let row = unit * input.n_periods();
                let magnitude =
                    input.outcomes[row + self.time].abs() + input.outcomes[row + self.base].abs();
                (n / count as f64 * magnitude).powi(2)
            })
            .sum();
        let scale = sum_of_squares.sqrt() / n;
        std_error <= n * f64::EPSILON * scale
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

    /// 基準期から時点`time`への変化。
    fn change(&self, input: &DidInput, unit: usize) -> f64 {
        let row = unit * input.n_periods();
        input.outcomes[row + self.time] - input.outcomes[row + self.base]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::did::test_support::Columns;

    /// 個体0は処置なし、1は時点3、2は時点4、3は時点3から処置。
    fn input() -> DidInput {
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
        .input()
        .unwrap()
    }

    #[test]
    fn never_treated_controls_give_the_two_by_two_difference() {
        // 群は時点3（添字2）、基準期は添字1。変化は個体1が9、個体3が11、対照の個体0が2。
        let c = Comparison::new(&input(), 2, 2, ControlGroup::NeverTreated, 0);

        assert_eq!((c.base, c.n_treated, c.n_control), (1, 2, 1));
        assert_eq!(c.effect(), Some(10.0 - 2.0));
    }

    #[test]
    fn not_yet_treated_controls_are_untreated_in_both_periods() {
        let data = input();
        // t=添字2: 時点4から処置の個体2はまだ未処置なので対照に入る。
        let early = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 0);
        assert_eq!(early.n_control, 2);
        assert_eq!(early.effect(), Some(10.0 - (2.0 + 5.0) / 2.0));
        // t=添字3: 個体2は処置が始まっているので除く。
        let late = Comparison::new(&data, 2, 3, ControlGroup::NotYetTreated, 0);
        assert_eq!(late.n_control, 1);
        // 予期が1期あると、個体2は添字2でも対照にならない。
        let anticipated = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 1);
        assert_eq!((anticipated.base, anticipated.n_control), (0, 1));
    }

    #[test]
    fn a_later_cohort_uses_the_base_period_for_the_control_window() {
        // 群は時点4（添字3）、基準期は添字2。時点3から処置の群は基準期で処置済み。
        let c = Comparison::new(&input(), 3, 0, ControlGroup::NotYetTreated, 0);

        assert_eq!(c.n_control, 1);
    }

    #[test]
    fn a_comparison_without_controls_has_no_effect() {
        let mut data = input();
        data.cohorts = vec![Some(3), Some(2), Some(3), Some(2)];
        let c = Comparison::new(&data, 2, 3, ControlGroup::NotYetTreated, 0);

        assert_eq!(c.n_control, 0);
        assert_eq!(c.effect(), None);
    }

    #[test]
    fn influence_is_the_scaled_deviation_from_each_group_mean() {
        let data = input();
        let c = Comparison::new(&data, 2, 2, ControlGroup::NotYetTreated, 0);
        let mut psi = vec![f64::NAN; 4];

        c.influence(&data, &mut psi);

        // n=4、処置2個体（変化9・11、平均10）、対照2個体（変化2・5、平均3.5）。
        assert_eq!(psi, vec![3.0, -2.0, -3.0, 2.0]);
    }
}
