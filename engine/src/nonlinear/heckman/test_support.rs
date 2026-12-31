//! テストが共有するデータ。MINSTD（乗算合同法。整数演算が倍精度でも正確）とBox-Muller法で作る。
//! モデルは`s = 1(0.3 + 0.5·x1 + 0.8·z1 + u > 0)`、`y = 1 + 0.7·x1 - 0.4·x2 + ρu + √(1-ρ²)v`
//! （切片なしは両方の切片を0にする）、既定の列は`x = [x1, x2]`、`x_select = [x1, z1]`。

use std::f64::consts::TAU;

use crate::nonlinear::common::SolverType;
use crate::nonlinear::heckman::{HeckmanCovType, HeckmanFitOptions, HeckmanInput};

struct Minstd(u64);

impl Minstd {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0 * 48271 % 2_147_483_647;
        self.0 as f64 / 2_147_483_647.0
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// テストデータの列。`y`は選択されない行が`None`。
#[derive(Debug, Clone)]
pub(super) struct Data {
    pub(super) y: Vec<Option<f64>>,
    pub(super) x1: Vec<f64>,
    pub(super) x2: Vec<f64>,
    pub(super) z1: Vec<f64>,
    pub(super) s: Vec<f64>,
}

pub(super) fn generate(seed: u64, n: usize, rho: f64, include_intercept: bool) -> Data {
    let mut rng = Minstd(seed);
    for _ in 0..10 {
        rng.uniform();
    }
    let (selection_const, outcome_const) = if include_intercept {
        (0.3, 1.0)
    } else {
        (0.0, 0.0)
    };
    let mut data = Data {
        y: Vec::with_capacity(n),
        x1: Vec::with_capacity(n),
        x2: Vec::with_capacity(n),
        z1: Vec::with_capacity(n),
        s: Vec::with_capacity(n),
    };
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        let z1 = rng.normal();
        let u = rng.normal();
        let v = rng.normal();
        let selected = selection_const + 0.5 * x1 + 0.8 * z1 + u > 0.0;
        let y = outcome_const + 0.7 * x1 - 0.4 * x2 + rho * u + (1.0 - rho * rho).sqrt() * v;
        data.y.push(selected.then_some(y));
        data.x1.push(x1);
        data.x2.push(x2);
        data.z1.push(z1);
        data.s.push(f64::from(u8::from(selected)));
    }
    data
}

/// 列と列名を指定して入力を組み立てる（`y`と`selected`の名前は`"y"`・`"s"`）。
pub(super) fn input_from(
    y: Vec<Option<f64>>,
    x: &[(&str, &[f64])],
    selected: Vec<f64>,
    x_select: &[(&str, &[f64])],
    include_intercept: bool,
) -> HeckmanInput {
    HeckmanInput::from_columns(
        y,
        x.iter()
            .map(|(_, c)| c.iter().copied().map(Some).collect())
            .collect(),
        x.iter().map(|(name, _)| (*name).to_string()).collect(),
        selected,
        x_select.iter().map(|(_, c)| c.to_vec()).collect(),
        x_select
            .iter()
            .map(|(name, _)| (*name).to_string())
            .collect(),
        include_intercept,
        "y".to_string(),
        "s".to_string(),
    )
    .unwrap()
}

/// 列名（`"x1"`・`"x2"`・`"z1"`）で`x`と`x_select`を指定した入力。
pub(super) fn input_with(
    data: &Data,
    x: &[&'static str],
    x_select: &[&'static str],
    include_intercept: bool,
) -> HeckmanInput {
    let column = |name: &'static str| match name {
        "x1" => (name, data.x1.as_slice()),
        "x2" => (name, data.x2.as_slice()),
        "z1" => (name, data.z1.as_slice()),
        _ => panic!("unknown column {name}"),
    };
    input_from(
        data.y.clone(),
        &x.iter().map(|&n| column(n)).collect::<Vec<_>>(),
        data.s.clone(),
        &x_select.iter().map(|&n| column(n)).collect::<Vec<_>>(),
        include_intercept,
    )
}

/// `x = [x1, x2]`・`x_select = [x1, z1]`の入力。
pub(super) fn input(data: &Data, include_intercept: bool) -> HeckmanInput {
    input_with(data, &["x1", "x2"], &["x1", "z1"], include_intercept)
}

/// 参照値の比較に使うオプション（Probitは既定より厳しく収束させる）。
pub(super) fn options() -> HeckmanFitOptions {
    HeckmanFitOptions {
        solver: SolverType::Newton,
        max_iter: 100,
        tol: 1e-10,
        raise_on_non_convergence: true,
        cov_type: HeckmanCovType::Classical,
        confidence_level: 0.95,
    }
}
