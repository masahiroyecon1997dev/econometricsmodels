//! テストが共有するデータ。

use super::{
    Bandwidths, CovType, Kernel, PolynomialOrder, RddColumnNames, RddEstimator, RddInput,
    RddTreatment, TreatedSide,
};
use crate::causal::common::CausalError;

/// 参照値を作るRのスクリプトと同じ値になるデータ（乱数とlibmを使わない）。
#[derive(Debug)]
pub(super) struct Data {
    pub(super) y: Vec<f64>,
    pub(super) running: Vec<f64>,
}

/// `running`が全て異なる160行。閾値0.1で`y`が1だけ跳ぶ。
pub(super) fn data() -> Data {
    let n = 160;
    let running: Vec<f64> = (0..n)
        .map(|i| 2.0 * (f64::from(i) * 0.618_033_988_749_894_9).fract() - 1.0)
        .collect();
    let y = (0..n)
        .zip(&running)
        .map(|(i, &x)| {
            let noise = (f64::from(i) * 0.754_877_666_246_692_7).fract() - 0.5;
            let jump = if x >= 0.1 { 1.0 } else { 0.0 };
            0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + jump + 0.6 * noise * (1.0 + x.abs())
        })
        .collect();
    Data { y, running }
}

/// `running`を0.05刻みに切り下げて同じ値を作る（`y`は元のまま）。
pub(super) fn tied_data() -> Data {
    let mut data = data();
    for x in &mut data.running {
        *x = (*x * 20.0).floor() / 20.0;
    }
    data
}

/// `running`を1/64刻みに切り下げる（2進で正確に表せ、帯域幅ちょうどの距離ができる）。
pub(super) fn dyadic_data() -> Data {
    let mut data = data();
    for x in &mut data.running {
        *x = (*x * 64.0).floor() / 64.0;
    }
    data
}

/// 閾値0.1から0.15未満の行を除く。
pub(super) fn donut_data() -> Data {
    let data = data();
    let (running, y) = data
        .running
        .into_iter()
        .zip(data.y)
        .filter(|(x, _)| (x - 0.1).abs() >= 0.15)
        .unzip();
    Data { y, running }
}

/// 閾値0.1で`y`が跳ぶ、`running`の関数としての`y`（`data`と同じ式）。
fn outcome(running: &[f64], cutoff: f64) -> Vec<f64> {
    (0..)
        .zip(running)
        .map(|(i, &x): (i32, &f64)| {
            let noise = (f64::from(i) * 0.754_877_666_246_692_7).fract() - 0.5;
            let jump = if x >= cutoff { 1.0 } else { 0.0 };
            0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + jump + 0.6 * noise * (1.0 + x.abs())
        })
        .collect()
}

/// 5行に1行を除いて、閾値0.1のすぐ近くの6つの値に集まる。
pub(super) fn clustered_data() -> Data {
    let running: Vec<f64> = (0..)
        .zip(data().running)
        .map(|(i, x): (i32, f64)| {
            if i % 5 == 0 {
                return x;
            }
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            0.1 + side * 0.01 * f64::from(i % 3 + 1)
        })
        .collect();
    let y = outcome(&running, 0.1);
    Data { y, running }
}

/// `running`を3乗して0に集め、157行にする。
pub(super) fn skewed_data() -> Data {
    let running: Vec<f64> = data().running[..157].iter().map(|x| x * x * x).collect();
    let y = outcome(&running, 0.0);
    Data { y, running }
}

/// `running`を1/6刻みに切り下げる（片側の異なる値が10に満たない）。
pub(super) fn coarse_data() -> Data {
    let mut data = data();
    for x in &mut data.running {
        *x = (*x * 6.0).floor() / 6.0;
    }
    data
}

/// 5行に1行を除いて0.15の1つの値（四分位範囲が0）。
pub(super) fn mostly_one_value_data() -> Data {
    let running: Vec<f64> = (0..)
        .zip(data().running)
        .map(|(i, x): (i32, f64)| if i % 5 == 0 { x } else { 0.15 })
        .collect();
    let y = outcome(&running, 0.1);
    Data { y, running }
}

/// 閾値の下の`y`が一定。
pub(super) fn flat_side_data() -> Data {
    let mut data = data();
    for (y, x) in data.y.iter_mut().zip(&data.running) {
        if *x < 0.1 {
            *y = 2.0;
        }
    }
    data
}

/// 閾値の近くの左が5行だけの400行。左の100行のうち`ties`行が、別の行と同じ値。
pub(super) fn sparse_data(ties: usize) -> Data {
    let mut left = vec![0.08, 0.05, 0.01, -0.04, -0.1];
    left.extend((5..100).map(|i| -0.5 - 0.4 * (f64::from(i) * 0.618_033_988_749_894_9).fract()));
    for j in 0..ties {
        left[5 + j] = left[5 + ties + j];
    }
    let running: Vec<f64> = left
        .into_iter()
        .chain((0..300).map(|i| 0.1 + 0.9 * (f64::from(i) * 0.754_877_666_246_692_7).fract()))
        .collect();
    let y = (0..)
        .zip(&running)
        .map(|(j, &x): (i32, &f64)| {
            let noise = (f64::from(j) * 0.569_840_290_998_053_2).fract() - 0.5;
            let jump = if x >= 0.1 { 1.0 } else { 0.0 };
            0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + jump + 0.6 * noise * (1.0 + x.abs())
        })
        .collect();
    Data { y, running }
}

/// fuzzyのデータ。`running`は[`data`]と同じで、`y`の段差は実際の処置が作る。`takes`は`running`と
/// `[0, 1)`の値`u`から処置を決める。
pub(super) fn fuzzy_data(takes: impl Fn(f64, f64) -> bool) -> (Data, Vec<f64>) {
    let running = data().running;
    let treated: Vec<f64> = (0..)
        .zip(&running)
        .map(|(i, &x): (i32, &f64)| {
            let u = (f64::from(i) * 0.569_840_290_998_053_2).fract();
            if takes(x, u) { 1.0 } else { 0.0 }
        })
        .collect();
    let y = (0..)
        .zip(&running)
        .zip(&treated)
        .map(|((i, &x), &t): ((i32, &f64), &f64)| {
            let noise = (f64::from(i) * 0.754_877_666_246_692_7).fract() - 0.5;
            0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + 0.6 * noise * (1.0 + x.abs()) + t
        })
        .collect();
    (Data { y, running }, treated)
}

/// 閾値0.1で処置の確率が約0.2から約0.8に跳ぶ。
pub(super) fn partial_compliance() -> (Data, Vec<f64>) {
    fuzzy_data(|x, u| {
        u < if x >= 0.1 {
            0.8 - 0.1 * x
        } else {
            0.2 + 0.1 * x
        }
    })
}

/// 推定の指定。既定は閾値0.1・幅0.4と0.6・局所線形・三角カーネル・`nn`。
#[derive(Clone)]
pub(super) struct Settings {
    pub(super) cutoff: f64,
    pub(super) treated_side: TreatedSide,
    /// 帯域幅を自動選択する（`bandwidth`・`bias_bandwidth`は使わない）。
    pub(super) automatic: bool,
    pub(super) bandwidth: f64,
    pub(super) bias_bandwidth: f64,
    pub(super) order: PolynomialOrder,
    pub(super) kernel: Kernel,
    pub(super) cov_type: CovType,
    pub(super) confidence_level: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            cutoff: 0.1,
            treated_side: TreatedSide::Above,
            automatic: false,
            bandwidth: 0.4,
            bias_bandwidth: 0.6,
            order: PolynomialOrder::Linear,
            kernel: Kernel::Triangular,
            cov_type: CovType::Nn,
            confidence_level: 0.95,
        }
    }
}

pub(super) fn fit(data: &Data, settings: Settings) -> Result<RddEstimator, CausalError> {
    fit_with(data, None, settings)
}

/// `treated`を渡すとfuzzy（列名は`enrolled`）。
pub(super) fn fit_with(
    data: &Data,
    treated: Option<&[f64]>,
    settings: Settings,
) -> Result<RddEstimator, CausalError> {
    let names = RddColumnNames {
        y: "y".to_string(),
        running: "score".to_string(),
    };
    let input = RddInput::new(
        &data.y,
        &data.running,
        treated.map(|values| RddTreatment {
            column: "enrolled",
            values,
        }),
        settings.cutoff,
        settings.treated_side,
        names,
    )?;
    let bandwidths =
        Bandwidths::from_options(Some(settings.bandwidth), Some(settings.bias_bandwidth))?
            .expect("both bandwidths are given");
    RddEstimator::fit(
        &input,
        (!settings.automatic).then_some(bandwidths),
        settings.order,
        settings.kernel,
        settings.cov_type,
        settings.confidence_level,
    )
}
