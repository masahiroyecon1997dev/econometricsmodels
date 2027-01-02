//! テストが共有するデータ。

use super::{
    Bandwidths, CovType, Kernel, PolynomialOrder, RddColumnNames, RddEstimator, RddInput,
    TreatedSide,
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

/// 推定の指定。既定は閾値0.1・幅0.4と0.6・局所線形・三角カーネル・`nn`。
#[derive(Clone, Copy)]
pub(super) struct Settings {
    pub(super) cutoff: f64,
    pub(super) treated_side: TreatedSide,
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
    let names = RddColumnNames {
        y: "y".to_string(),
        running: "score".to_string(),
    };
    let input = RddInput::new(
        &data.y,
        &data.running,
        settings.cutoff,
        settings.treated_side,
        names,
    )?;
    let bandwidths =
        Bandwidths::from_options(Some(settings.bandwidth), Some(settings.bias_bandwidth))?
            .expect("both bandwidths are given");
    RddEstimator::fit(
        &input,
        bandwidths,
        settings.order,
        settings.kernel,
        settings.cov_type,
        settings.confidence_level,
    )
}
