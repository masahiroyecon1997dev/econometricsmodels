//! 帯域幅の自動選択（`mserd`）。左右で共通の、閾値での段差の平均二乗誤差を最小にする`h`と`b`。
//!
//! Calonicoらの解説と補足付録に書かれた手順で、経験則のパイロット幅`c`から`d`・`b`・`h`を順に
//! 求める。`d`・`b`・`h`は次の同じ形で、`V`は左右の分散の和、`B`は偏りの右と左の差、`R`は
//! 正則化項（`d`の段には掛けない）。
//!
//! ```text
//! 幅^(2o+3) = (2ν+1) V / (2 (o+1-ν) (B² + R))
//! ```
//!
//! fuzzyは、各段・各側で、幅`c`の当てはめの`ν`次の係数（`y`と処置）の周りで比を線形化した値
//! （[`Linearization`]）を、その段の分散と偏りの両方に使う。`ν = 0`では係数が段差ではなく片側の
//! 水準なので、幅は`y`の原点に依る（参照の`rdrobust`と同じ）。処置がある側の全観測で一定なら、
//! sharpとして選ぶ。
//!
//! 計算は`running`を値域で、`y`を最大偏差で割った尺度で行う（べき乗が溢れない。結果はどちらの
//! 尺度にも依らない）。

use crate::causal::common::CausalError;
use crate::shared::covariance::unit_leverage_rows;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

use super::input::{RddInput, SideData, count_distinct};
use super::local_fit::{Linearization, Outcome, PolynomialFit, SideRow, build_row};
use super::neighbors::nn_residuals;
use super::options::{Bandwidths, CovType, Kernel, PolynomialOrder, Side};
use super::variance::{is_rounding_noise, is_zero_treatment_effect, side_variance};

/// 正則化項の係数。
const REGULARIZATION: f64 = 3.0;

/// 左右どちらかで同じ値の割合がこれ以上なら、`c`と`d`の窓に[`MIN_UNIQUE`]個の異なる値を含める。
const MASS_POINT_SHARE: f64 = 0.2;

/// 同じ値が多いときに`c`と`d`の窓が含む、各側の異なる値の数。
const MIN_UNIQUE: usize = 10;

/// 途中の当てはめに要るクラスターの数（分散が定義できる最小）。次数が高いので、最後の当てはめの
/// 規則（係数の数より多い）は課さない。
const MIN_PRELIMINARY_CLUSTERS: usize = 2;

/// 片側の全観測（`running`の昇順）。
struct Sample<'a> {
    data: &'a SideData,
    side: Side,
    /// `(running - cutoff) / 値域`。
    distance: Vec<f64>,
}

/// 窓の1つの結果変数。
struct Series {
    values: Outcome,
    /// `nn`の残差（それ以外の`cov_type`は`None`）。
    nn: Option<Vec<f64>>,
}

/// ある幅の窓。
struct Window {
    distance: Vec<f64>,
    weights: Vec<f64>,
    rows: Vec<usize>,
    y: Series,
    /// fuzzyの処置（sharpとして選ぶ場合は`None`）。
    treatment: Option<Series>,
}

/// 窓の当てはめの行列と、`v = 距離 / 幅`。
struct WindowFit {
    fit: PolynomialFit,
    scaled: Vec<f64>,
}

/// 当てはめた1つの係数。
struct Coefficient {
    row: SideRow,
    /// `v = 距離 / 幅`の尺度の係数。
    value: f64,
    /// `value`の分散。
    variance: f64,
}

/// パイロット幅`c`と、その左右の窓（どの段も使う）。
struct Main {
    c: f64,
    windows: [Window; 2],
}

/// 1つの段で求める幅。
struct Target {
    /// 当てはめの次数`o`と、平均二乗誤差を最小にする係数`ν`。
    order: usize,
    nu: usize,
    /// 偏りを推定する当てはめの次数と、左右の幅。
    pilot_order: usize,
    pilot_widths: [f64; 2],
    /// 正則化項の係数（掛けない段は0）。
    regularization: f64,
}

/// 自動選択に共通する指定とデータ。
struct Selector<'a> {
    sides: [Sample<'a>; 2],
    /// `y`を割った尺度。
    y_scale: f64,
    /// fuzzyで、処置を使って幅を選ぶ場合の列名。
    treatment_column: Option<&'a str>,
    kernel: Kernel,
    cov_type: &'a CovType,
}

impl Selector<'_> {
    /// `side`の幅`width`の窓。
    fn window(&self, sample: &Sample<'_>, width: f64) -> Window {
        let inside: Vec<usize> = (0..sample.distance.len())
            .filter(|&i| self.kernel.weight(sample.distance[i], width) > 0.0)
            .collect();
        let data = sample.data;
        // 基準は窓の中で閾値に最も近い観測。
        let base = (0..inside.len())
            .min_by(|&a, &b| {
                sample.distance[inside[a]]
                    .abs()
                    .total_cmp(&sample.distance[inside[b]].abs())
            })
            .unwrap_or(0);
        let running: Vec<f64> = inside.iter().map(|&i| data.running[i]).collect();
        let series = |values: &[f64], scale: f64| {
            let mut values = Outcome::new(inside.iter().map(|&i| values[i]), base);
            values.level /= scale;
            for v in &mut values.deviations {
                *v /= scale;
            }
            Series {
                nn: matches!(self.cov_type, CovType::Nn)
                    .then(|| nn_residuals(&running, &values.deviations)),
                values,
            }
        };
        Window {
            distance: inside.iter().map(|&i| sample.distance[i]).collect(),
            weights: inside
                .iter()
                .map(|&i| self.kernel.weight(sample.distance[i], width))
                .collect(),
            rows: inside.iter().map(|&i| data.rows[i]).collect(),
            y: series(&data.y, self.y_scale),
            treatment: data
                .treated
                .as_deref()
                .filter(|_| self.treatment_column.is_some())
                .map(|treated| series(treated, 1.0)),
        }
    }

    /// `window`に当てはめる`degree`次の行列。
    fn window_fit(
        &self,
        side: Side,
        window: &Window,
        width: f64,
        degree: usize,
    ) -> Result<WindowFit, CausalError> {
        let n_obs = window.distance.len();
        let n_unique = count_distinct(&window.distance);
        let failed = || CausalError::BandwidthSelectionFailed {
            side: side.as_str(),
            n_obs,
            n_unique,
        };
        // 手動指定の窓と同じく、観測は係数より1つ多く要る。
        if n_obs < degree + 2 || n_unique < degree + 1 {
            return Err(failed());
        }
        let scaled: Vec<f64> = window.distance.iter().map(|d| d / width).collect();
        let fit =
            PolynomialFit::preliminary(&scaled, &window.weights, degree).ok_or_else(failed)?;
        Ok(WindowFit { fit, scaled })
    }

    /// `series`を当てはめ、`index`番目の係数とその分散を返す。
    fn coefficient(
        &self,
        side: Side,
        window: &Window,
        window_fit: &WindowFit,
        series: &Series,
        index: usize,
    ) -> Result<Coefficient, CausalError> {
        let WindowFit { fit, scaled } = window_fit;
        let n_obs = window.distance.len();
        let values = &series.values.deviations;
        let row = build_row(
            fit,
            scaled,
            values,
            series.nn.as_deref(),
            fit.influence(index, n_obs),
            &vec![true; n_obs],
            self.cov_type
                .cluster_groups()
                .map(|groups| (groups, window.rows.as_slice())),
        );
        if let Some(clusters) = &row.clusters
            && clusters.groups.n_groups() < MIN_PRELIMINARY_CLUSTERS
        {
            return Err(CausalError::BandwidthSelectionClusterCountTooSmall {
                side: side.as_str(),
                n_clusters: clusters.groups.n_groups(),
                min_clusters: MIN_PRELIMINARY_CLUSTERS,
            });
        }
        if matches!(self.cov_type, CovType::Hc2 | CovType::Hc3) {
            check_leverage(&row.leverage, &window.rows)?;
        }
        let variance = side_variance(&row, self.cov_type)?;
        Ok(Coefficient {
            row,
            value: fit.coefficients(values)[index],
            variance,
        })
    }

    /// `nu`次の係数の周りで比を線形化する。`nu = 0`の係数は基準の値を足した水準。
    fn linearization(
        &self,
        side: Side,
        window: &Window,
        window_fit: &WindowFit,
        treatment: &Series,
        nu: usize,
    ) -> Result<Linearization, CausalError> {
        let level = |series: &Series| if nu == 0 { series.values.level } else { 0.0 };
        let treated = self.coefficient(side, window, window_fit, treatment, nu)?;
        let denominator = treated.value + level(treatment);
        // 窓の中で処置が一定なら、1次以上の係数は0になる。
        if is_zero_treatment_effect(denominator) {
            return Err(
                CausalError::BandwidthSelectionTreatmentVariationInsufficient {
                    column: self.treatment_column.unwrap_or_default().to_string(),
                    side: side.as_str(),
                },
            );
        }
        let y = window_fit.fit.coefficients(&window.y.values.deviations)[nu] + level(&window.y);
        Ok(Linearization {
            ratio: y / denominator,
            denominator,
        })
    }

    /// 当てはめる結果変数の係数。fuzzyは線形化した値を当てはめる。
    fn outcome_coefficient(
        &self,
        side: Side,
        window: &Window,
        window_fit: &WindowFit,
        linearization: Option<Linearization>,
        index: usize,
    ) -> Result<Coefficient, CausalError> {
        let (Some(linearization), Some(treatment)) = (linearization, &window.treatment) else {
            return self.coefficient(side, window, window_fit, &window.y, index);
        };
        let y = &window.y;
        let series = Series {
            values: linearization.outcome(&y.values, &treatment.values),
            nn: y
                .nn
                .as_deref()
                .zip(treatment.nn.as_deref())
                .map(|(y, t)| linearization.apply(y, t)),
        };
        let mut coefficient = self.coefficient(side, window, window_fit, &series, index)?;
        coefficient.row.y_spread = linearization.spread(&y.values, &treatment.values, |_| true);
        Ok(coefficient)
    }

    /// `target`の係数の平均二乗誤差を最小にする幅。
    fn step(&self, main: &Main, target: Target) -> Result<f64, CausalError> {
        let Target {
            order,
            nu,
            pilot_order,
            pilot_widths,
            regularization,
        } = target;
        let c = main.c;
        let mut variance = 0.0;
        let mut bias = [0.0; 2];
        let mut regular = 0.0;
        let mut perfect = true;
        for (s, sample) in self.sides.iter().enumerate() {
            let window = &main.windows[s];
            let window_fit = self.window_fit(sample.side, window, c, order)?;
            let linearization = match &window.treatment {
                Some(treatment) => {
                    Some(self.linearization(sample.side, window, &window_fit, treatment, nu)?)
                }
                None => None,
            };
            let main_fit =
                self.outcome_coefficient(sample.side, window, &window_fit, linearization, nu)?;
            // 分散が丸め誤差しかない側は、残差が0の側と同じ（その比から選ぶ幅に意味がない）。
            perfect &= main_fit.row.perfect_fit
                || is_rounding_noise(main_fit.variance.sqrt(), &[&main_fit.row]);
            // `Var(β_ν) c^(2ν+1)`を、`v`の尺度の係数の分散で書くと`c`倍になる。
            variance += main_fit.variance * c;
            // 次の次数の項が`ν`次の係数に混じる割合。
            let loading: f64 = main_fit
                .row
                .influence
                .iter()
                .zip(&window.distance)
                .map(|(w, d)| w * (d / c).powi(order as i32 + 1))
                .sum();

            let width = pilot_widths[s];
            let window = self.window(sample, width);
            let window_fit = self.window_fit(sample.side, &window, width, pilot_order)?;
            let pilot = self.outcome_coefficient(
                sample.side,
                &window,
                &window_fit,
                linearization,
                order + 1,
            )?;
            let power = width.powi(order as i32 + 1);
            bias[s] = loading * pilot.value / power;
            regular += loading * loading * pilot.variance / (power * power);
        }
        if perfect {
            return Err(CommonError::PerfectFit.into());
        }
        let difference = bias[1] - bias[0];
        let denominator = difference * difference + regularization * regular;
        let ratio = (2 * nu + 1) as f64 * variance / (2.0 * (order + 1 - nu) as f64 * denominator);
        Ok(ratio.powf(1.0 / (2 * order + 3) as f64))
    }
}

/// てこ比が1の観測があれば、その数と最初の入力の行番号を返す。`rows`は窓の観測の行番号。
fn check_leverage(leverage: &[f64], rows: &[usize]) -> Result<(), CausalError> {
    let mut by_row: Vec<(usize, f64)> =
        rows.iter().copied().zip(leverage.iter().copied()).collect();
    by_row.sort_unstable_by_key(|&(row, _)| row);
    let sorted: Vec<f64> = by_row.iter().map(|&(_, h)| h).collect();
    match unit_leverage_rows(&sorted) {
        None => Ok(()),
        Some((n_affected, first)) => Err(CommonError::UnitLeverage {
            n_affected,
            first_row: by_row[first].0,
        }
        .into()),
    }
}

/// 選んだ幅の窓が最後の当てはめに足りるかを調べる。足りなければ、幅の指定ではなく選択の失敗と
/// して報告する（利用者は幅を指定していない）。
fn check_selected(
    input: &RddInput,
    kernel: Kernel,
    bandwidths: Bandwidths,
    order: PolynomialOrder,
    clusters: Option<&GroupCodes>,
) -> Result<(), CausalError> {
    let (p, q) = (order.degree(), order.degree() + 1);
    for (data, side) in [
        (&input.sides.left, Side::Left),
        (&input.sides.right, Side::Right),
    ] {
        for (width, degree) in [
            (bandwidths.bandwidth(), p),
            (bandwidths.bias_bandwidth(), q),
        ] {
            let inside: Vec<f64> = data
                .running
                .iter()
                .copied()
                .filter(|x| kernel.weight(x - input.cutoff, width) > 0.0)
                .collect();
            let (n_obs, n_unique) = (inside.len(), count_distinct(&inside));
            if n_obs < degree + 2 || n_unique < degree + 1 {
                return Err(CausalError::BandwidthSelectionFailed {
                    side: side.as_str(),
                    n_obs,
                    n_unique,
                });
            }
        }
        if let Some(groups) = clusters {
            // 通常の行は`h`の窓、ロバスト行は2つの窓の和（広いほうの幅）の観測でクラスターを数える。
            let (h, b) = (bandwidths.bandwidth(), bandwidths.bias_bandwidth());
            for (width, degree) in [(h, p), (h.max(b), q)] {
                let rows = data
                    .running
                    .iter()
                    .zip(&data.rows)
                    .filter(|&(x, _)| kernel.weight(x - input.cutoff, width) > 0.0)
                    .map(|(_, &row)| row);
                let n_clusters = groups.compact_rows(rows).n_groups();
                let min_clusters = degree + 2;
                if n_clusters < min_clusters {
                    return Err(CausalError::BandwidthSelectionClusterCountTooSmall {
                        side: side.as_str(),
                        n_clusters,
                        min_clusters,
                    });
                }
            }
        }
    }
    Ok(())
}

/// 標本標準偏差（`n - 1`で割る）。
fn standard_deviation(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// 昇順の列の分位点。`n p`が整数なら前後2つの順序統計量の平均、そうでなければ切り上げた順位の値
/// （Rの`quantile`の2型）。
fn quantile(sorted: &[f64], probability: f64) -> f64 {
    let n = sorted.len();
    let position = n as f64 * probability;
    let upper = position.ceil() as usize;
    if position.fract() == 0.0 && upper > 0 && upper < n {
        0.5 * (sorted[upper - 1] + sorted[upper])
    } else {
        sorted[upper.clamp(1, n) - 1]
    }
}

/// カーネルごとの、パイロット幅の経験則の定数。
fn rule_of_thumb_constant(kernel: Kernel) -> f64 {
    match kernel {
        Kernel::Triangular => 2.576,
        Kernel::Epanechnikov => 2.34,
        Kernel::Uniform => 1.843,
    }
}

/// `h`と`b`を選ぶ。
pub(super) fn select_mserd(
    input: &RddInput,
    order: PolynomialOrder,
    kernel: Kernel,
    cov_type: &CovType,
) -> Result<Bandwidths, CausalError> {
    let (p, q) = (order.degree(), order.degree() + 1);
    let data = [&input.sides.left, &input.sides.right];
    // 昇順の左右をつなぐと、全体の昇順になる。
    let distance: Vec<f64> = data
        .iter()
        .flat_map(|d| d.running.iter().map(|x| x - input.cutoff))
        .collect();
    // 各側の、閾値から最も遠い観測までの距離。
    let ranges = [-distance[0], distance[distance.len() - 1]];
    // 両側に観測があり、処置されない側の観測は閾値と違う値なので、正になる。
    let scale = ranges[0].max(ranges[1]);
    let scaled: Vec<f64> = distance.iter().map(|d| d / scale).collect();
    let level = data[0].y[0];
    let y_scale = data
        .iter()
        .flat_map(|d| d.y.iter())
        .fold(0.0, |max, y| f64::max(max, (y - level).abs()));
    let sides = [(data[0], Side::Left), (data[1], Side::Right)].map(|(data, side)| Sample {
        data,
        side,
        distance: data
            .running
            .iter()
            .map(|x| (x - input.cutoff) / scale)
            .collect(),
    });
    // 処置がある側の全観測で一定なら、sharpとして選ぶ。
    let varies = |data: &SideData| {
        data.treated
            .as_deref()
            .is_some_and(|t| t.windows(2).any(|w| w[0] != w[1]))
    };
    let treatment_column = input
        .treatment_column
        .as_deref()
        .filter(|_| data.iter().all(|d| varies(d)));
    let selector = Selector {
        sides,
        treatment_column,
        y_scale: if y_scale > 0.0 { y_scale } else { 1.0 },
        kernel,
        cov_type,
    };

    // 同じ値の数と、各側で閾値から`MIN_UNIQUE`番目に近い値までの距離。
    let mut n_unique = 0;
    let mut heavy = false;
    let mut reach: f64 = 0.0;
    for (s, sample) in selector.sides.iter().enumerate() {
        let mut distinct: Vec<f64> = sample.distance.iter().map(|d| d.abs()).collect();
        if s == 0 {
            distinct.reverse();
        }
        distinct.dedup();
        n_unique += distinct.len();
        let share = 1.0 - distinct.len() as f64 / sample.distance.len() as f64;
        heavy |= share >= MASS_POINT_SHARE;
        reach = reach.max(distinct[distinct.len().min(MIN_UNIQUE) - 1]);
    }
    // 境界の値が重みを持つように、わずかに広げる。
    let widen = 1.0 + f64::EPSILON.sqrt();
    let floor = if heavy { reach * widen } else { 0.0 };
    // 幅は値域で割った尺度なので、値域（左右の大きいほう）は1。
    let limit = 1.0;

    let iqr = quantile(&scaled, 0.75) - quantile(&scaled, 0.25);
    let spread = standard_deviation(&scaled).min(iqr / 1.349);
    let c = (rule_of_thumb_constant(kernel) * spread * (n_unique as f64).powf(-0.2))
        .min(limit)
        .max(floor);
    let main = Main {
        c,
        windows: [
            selector.window(&selector.sides[0], c),
            selector.window(&selector.sides[1], c),
        ],
    };

    // 偏りと分散がともに0（NaN）か分散が0の幅は、標準誤差の定義できないデータ。無限大（偏りが0）は
    // 値域で切る。
    let width = |ratio: f64| {
        if ratio.is_nan() || ratio <= 0.0 {
            Err(CausalError::from(CommonError::PerfectFit))
        } else {
            Ok(ratio.min(limit))
        }
    };
    let first = Target {
        order: q + 1,
        nu: q + 1,
        pilot_order: q + 2,
        pilot_widths: [ranges[0] / scale * widen, ranges[1] / scale * widen],
        regularization: 0.0,
    };
    let d = width(selector.step(&main, first)?)?.max(floor);
    let bias = Target {
        order: q,
        nu: p + 1,
        pilot_order: q + 1,
        pilot_widths: [d, d],
        regularization: REGULARIZATION,
    };
    let b = width(selector.step(&main, bias)?)?;
    let estimate = Target {
        order: p,
        nu: 0,
        pilot_order: q,
        pilot_widths: [b, b],
        regularization: REGULARIZATION,
    };
    let h = width(selector.step(&main, estimate)?)?;
    let bandwidths = Bandwidths::selected(h * scale, b * scale);
    check_selected(input, kernel, bandwidths, order, cov_type.cluster_groups())?;
    Ok(bandwidths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quantile_averages_the_two_order_statistics_at_a_whole_position() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(quantile(&values, 0.25), 2.5);
        assert_eq!(quantile(&values, 0.75), 6.5);
        assert_eq!(quantile(&values[..7], 0.25), 2.0);
        assert_eq!(quantile(&values[..7], 0.75), 6.0);
        assert_eq!(quantile(&[3.0], 0.25), 3.0);
    }

    #[test]
    fn the_standard_deviation_divides_by_one_less_than_the_count() {
        assert_eq!(standard_deviation(&[1.0, 3.0]), 2.0_f64.sqrt());
    }

    /// `y`が処置で決まると、線形化した値の係数の分散は丸め誤差しかない。丸め誤差の尺度を打ち消した後の
    /// 値から取ると、本物の分散と扱う。最後の当てはめも同じエラーを返すので、推定全体からは見えない。
    #[test]
    fn a_linearized_outcome_that_cancels_has_a_variance_of_rounding_noise_only() {
        let running: Vec<f64> = (0..40).map(|i| f64::from(i) / 40.0).collect();
        let treated: Vec<f64> = (0..40).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
        let data = SideData {
            y: treated.iter().map(|t| 0.7 + 0.1 * t).collect(),
            treated: Some(treated),
            rows: (0..40).collect(),
            running,
        };
        let sample = |side| Sample {
            data: &data,
            side,
            distance: data.running.clone(),
        };
        let selector = Selector {
            sides: [sample(Side::Left), sample(Side::Right)],
            y_scale: 1.0,
            kernel: Kernel::Triangular,
            cov_type: &CovType::Hc0,
            treatment_column: Some("enrolled"),
        };
        let window = selector.window(&selector.sides[1], 1.0);
        let window_fit = selector.window_fit(Side::Right, &window, 1.0, 1).unwrap();
        let linearization = Linearization {
            ratio: 0.1,
            denominator: 0.5,
        };
        let coefficient = selector
            .outcome_coefficient(Side::Right, &window, &window_fit, Some(linearization), 0)
            .unwrap();
        assert!(is_rounding_noise(
            coefficient.variance.sqrt(),
            &[&coefficient.row]
        ));
    }
}
