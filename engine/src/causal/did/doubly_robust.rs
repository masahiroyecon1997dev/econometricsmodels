//! 共変量がある(g,t)の二重頑健推定（Sant'Anna–Zhao 2020）。
//!
//! 傾向スコア`p(x)`は、比較に使う全観測（処置群と対照）のロジット。結果変数の回帰は群と
//! 期ごとの最小二乗。`p(x)`が[`TRIM_LEVEL`]以上の対照は重みを0にする（ロジットと回帰の
//! 推定には含める）。重み（処置群は1、対照は`p/(1-p)`）はそれぞれの群の中で正規化する。
//!
//! 記号は、`s`が比較する期（時点`t`か基準期）、`μ0_s`・`μ1_s`が対照・処置群の回帰の
//! 当てはめ値、`r = y - μ0_s(x)`、`T_s[v]`・`C_s[v]`が期`s`の処置群の平均と、対照の
//! `p/(1-p)`で重み付けした平均。
//!
//! - パネル（`y`は個体ごとの変化、期は1つで回帰は対照だけ）: `ATT = T[r] - C[r]`
//! - 反復クロスセクション（局所的に効率的な推定）: 期ごとの
//!   `τ_s = T_s[r] - C_s[r] + D[μ1_s - μ0_s] - T_s[μ1_s - μ0_s]`（`D`は2期の処置群
//!   すべての平均）の差`ATT = τ_t - τ_base`
//!
//! 影響関数は行列として持たず、係数とk次のベクトルから必要なときに組み立てる。回帰と
//! ロジットは、比較ごとに中心と尺度をそろえた共変量で行う（値はどの一次変換にも依らず、
//! 平均が大きい列の桁落ちだけを避ける）。

use faer::Mat;
use faer::linalg::solvers::SolveLstsq;

use super::att_gt::{CONTROL, CONTROL_BASE, Comparison, TREATED, TREATED_BASE};
use super::input::{Covariates, DidInput, Sample};
use crate::causal::common::{CausalError, CellModel};
use crate::nonlinear::common::{CovType, MleError, MleFitOptions, SolverType};
use crate::nonlinear::logit::{LogitEstimator, LogitInput, logistic};
use crate::shared::error::CommonError;
use crate::shared::linear_algebra::{checked_col_piv_qr, collinear_columns, column_names};

/// 傾向スコアがこの値以上の対照は、重みを0にする。
pub(super) const TRIM_LEVEL: f64 = 0.995;

/// 傾向スコアのロジットの最大反復回数と、収束判定の閾値。
const MAX_ITER: i64 = 100;
const TOLERANCE: f64 = 1e-8;

/// 期の添字。パネルは`AT_TIME`だけを使う（値が2期の変化）。
const AT_TIME: usize = 0;
const AT_BASE: usize = 1;

/// ある(g,t)の二重頑健推定の結果と、影響関数を組み立てるのに要る値。
#[derive(Debug, Clone, PartialEq)]
pub(super) struct DoublyRobust {
    effect: f64,
    n_trimmed: usize,
    /// 比較に使う観測の数。
    n_observations: usize,
    design: Standardization,
    /// 傾向スコアの係数（先頭は切片）。
    propensity: Vec<f64>,
    /// 影響関数の、傾向スコアを推定した分の方向`h`（`-(d - p) z'h`を足す）。
    propensity_direction: Vec<f64>,
    /// 全観測に占める処置群の割合。
    treated_share: f64,
    /// 時点`t`、反復クロスセクションは基準期も。
    periods: Vec<Period>,
}

/// 共変量の中心と尺度。
#[derive(Debug, Clone, PartialEq)]
struct Standardization {
    centers: Vec<f64>,
    scales: Vec<f64>,
}

impl Standardization {
    fn fit(covariates: &Covariates, rows: impl Iterator<Item = usize> + Clone) -> Self {
        let k = covariates.names.len();
        let m = rows.clone().count() as f64;
        let mut centers = vec![0.0; k];
        for row in rows.clone() {
            for (center, &x) in centers.iter_mut().zip(covariates.row(row)) {
                *center += x / m;
            }
        }
        let mut scales = vec![0.0; k];
        for row in rows {
            for ((scale, &center), &x) in scales.iter_mut().zip(&centers).zip(covariates.row(row)) {
                *scale += (x - center).powi(2) / m;
            }
        }
        // 定数の列は全行0のままになり、ランクの検査が切片との共線性として報告する。
        for scale in &mut scales {
            *scale = if *scale > 0.0 { scale.sqrt() } else { 1.0 };
        }
        Self { centers, scales }
    }

    /// `row`行目の、先頭に切片の1を置いた説明変数を`z`に書く。
    fn write(&self, covariates: &Covariates, row: usize, z: &mut [f64]) {
        z[0] = 1.0;
        let values = covariates.row(row);
        for (j, (value, slot)) in values.iter().zip(&mut z[1..]).enumerate() {
            *slot = (value - self.centers[j]) / self.scales[j];
        }
    }
}

/// 1つの期の重みつきの平均と回帰。
#[derive(Debug, Clone, PartialEq)]
struct Period {
    /// ATTを作るときの符号（時点`t`は+1、基準期は-1）。
    sign: f64,
    control: Regression,
    /// 処置群の回帰と、それを使う項の平均。反復クロスセクションだけが持つ。
    treated_regression: Option<TreatedRegression>,
    /// 処置群と対照の`r`の重みつき平均。
    treated_mean: f64,
    control_mean: f64,
    /// 全観測に占める重みの和の割合。
    treated_share: f64,
    control_share: f64,
}

/// 処置群の回帰と、`μ1_s - μ0_s`の平均。
#[derive(Debug, Clone, PartialEq)]
struct TreatedRegression {
    regression: Regression,
    /// 2期の処置群すべてと、この期の処置群での`μ1_s - μ0_s`の平均。
    mean_over_treated: f64,
    mean_over_period: f64,
}

/// 最小二乗の当てはめ`μ(x) = center + z'β`と、影響関数に使う方向`h`。
#[derive(Debug, Clone, PartialEq)]
struct Regression {
    center: f64,
    coefficients: Vec<f64>,
    direction: Vec<f64>,
}

impl Regression {
    fn predict(&self, z: &[f64]) -> f64 {
        self.center + dot(&self.coefficients, z)
    }

    /// `y - μ(x)`。中心を先に引き、値が大きいデータの桁落ちを避ける。
    fn residual(&self, y: f64, z: &[f64]) -> f64 {
        (y - self.center) - dot(&self.coefficients, z)
    }
}

/// 比較の1つの観測。
#[derive(Debug, Clone, Copy)]
struct Unit {
    treated: bool,
    period: usize,
    value: f64,
    row: usize,
}

impl Unit {
    /// 観測の群（`TREATED`等）の添字から作る。
    fn new(part: usize, value: f64, row: usize) -> Self {
        Self {
            treated: part == TREATED || part == TREATED_BASE,
            period: if part == TREATED || part == CONTROL {
                AT_TIME
            } else {
                AT_BASE
            },
            value,
            row,
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `items`（`(重み, 値)`）の重みつき平均。偏差の和で補正し、値がすべて同じなら平均が
/// その値に一致するようにする。重みの和が正であること。
fn weighted_mean(items: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let (total, sum) = items.clone().fold((0.0, 0.0), |(w, s), (weight, value)| {
        (w + weight, s + weight * value)
    });
    let mean = sum / total;
    mean + items.map(|(w, v)| w * (v - mean)).sum::<f64>() / total
}

/// `(g,t)`の比較`comparison`を二重頑健推定する。比較に要る群がすべて空でないこと
/// （[`Comparison::effect`]が`Some`）と、基準期でないことを呼び出し側が保証する。
///
/// # Errors
/// - 傾向スコアのロジットが推定できない（完全分離、共線性、観測数不足等）
/// - どれかの期の対照がすべて打ち切られる
/// - 群と期の回帰が推定できない（観測数が係数の数以下、共線性）
pub(super) fn fit(input: &DidInput, comparison: &Comparison) -> Result<DoublyRobust, CausalError> {
    let Some(covariates) = input.covariates.as_ref() else {
        return Err(CommonError::internal("no covariates for a doubly robust estimate").into());
    };
    let n_periods = match input.sample {
        Sample::Panel { .. } => 1,
        Sample::CrossSection { .. } => 2,
    };
    let cohort = input.periods[comparison.cohort];
    let time = input.periods[comparison.time];

    let mut units = Vec::new();
    comparison.for_each_observation(input, |_, o| units.push(Unit::new(o.part, o.value, o.row)));
    let m = units.len();
    let k = 1 + covariates.names.len();
    let standardization = Standardization::fit(covariates, units.iter().map(|u| u.row));
    let mut values = vec![0.0; m * k];
    for (unit, z) in units.iter().zip(values.chunks_exact_mut(k)) {
        standardization.write(covariates, unit.row, z);
    }
    let design = Design { values, k };
    let names: Vec<String> = std::iter::once("const".to_string())
        .chain(covariates.names.iter().cloned())
        .collect();

    let (propensity, propensity_cov) =
        propensity_score(&units, &design, covariates, &input.names.treated)
            .map_err(|source| propensity_error(cohort, time, source))?;
    let scores: Vec<f64> = design
        .rows()
        .map(|z| logistic(dot(z, &propensity)))
        .collect();
    let treated_weight: Vec<f64> = units.iter().map(|u| f64::from(u.treated)).collect();
    // 打ち切った対照は重み0。
    let control_weight: Vec<f64> = units
        .iter()
        .zip(&scores)
        .map(|(u, &p)| {
            if u.treated || p >= TRIM_LEVEL {
                0.0
            } else {
                p / (1.0 - p)
            }
        })
        .collect();
    let n_trimmed = units
        .iter()
        .zip(&scores)
        .filter(|(u, p)| !u.treated && **p >= TRIM_LEVEL)
        .count();

    let sample = CellSample {
        units: &units,
        design: &design,
        names: &names,
        treated_weight: &treated_weight,
        control_weight: &control_weight,
        cross_section: n_periods == 2,
        mean_z_treated: design.weighted_means(|i| treated_weight[i]),
    };
    let mut periods = Vec::with_capacity(n_periods);
    let mut propensity_moment = vec![0.0; k];
    let mut effect = 0.0;
    for period in [AT_TIME, AT_BASE].into_iter().take(n_periods) {
        if (0..m).all(|i| sample.in_period(period, i, &control_weight) == 0.0) {
            return Err(CausalError::PropensityScoreControlsAllTrimmed { cohort, time });
        }
        let fitted = sample
            .fit_period(comparison, period)
            .map_err(|(model, source)| CausalError::CellEstimation {
                cohort,
                time,
                model,
                source,
            })?;
        for (moment, value) in propensity_moment.iter_mut().zip(&fitted.propensity_moment) {
            *moment += fitted.period.sign * value;
        }
        effect += fitted.period.sign * fitted.effect;
        periods.push(fitted.period);
    }

    // `h = m H⁻¹ v`（`H`はロジットのヘッセ行列で、`H⁻¹`は古典的な共分散行列）。
    let propensity_direction = (0..k)
        .map(|a| {
            m as f64
                * (0..k)
                    .map(|b| propensity_cov.get(a, b) * propensity_moment[b])
                    .sum::<f64>()
        })
        .collect();

    Ok(DoublyRobust {
        effect,
        n_trimmed,
        n_observations: m,
        design: standardization,
        propensity,
        propensity_direction,
        treated_share: treated_weight.iter().sum::<f64>() / m as f64,
        periods,
    })
}

/// 比較の観測の、切片つきの説明変数（行優先の`m×k`）。
struct Design {
    values: Vec<f64>,
    k: usize,
}

impl Design {
    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.k..(i + 1) * self.k]
    }

    fn rows(&self) -> std::slice::ChunksExact<'_, f64> {
        self.values.chunks_exact(self.k)
    }

    fn n_rows(&self) -> usize {
        self.values.len() / self.k
    }

    /// `weight`で重み付けした、列ごとの平均。
    fn weighted_means(&self, weight: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..self.k)
            .map(|j| weighted_mean((0..self.n_rows()).map(|i| (weight(i), self.row(i)[j]))))
            .collect()
    }
}

/// 期ごとの推定に使う、比較の観測と重み。
struct CellSample<'a> {
    units: &'a [Unit],
    design: &'a Design,
    names: &'a [String],
    treated_weight: &'a [f64],
    control_weight: &'a [f64],
    cross_section: bool,
    /// 2期の処置群すべての、説明変数の平均。
    mean_z_treated: Vec<f64>,
}

/// [`CellSample::fit_period`]の結果。
struct FittedPeriod {
    period: Period,
    /// この期の効果（反復クロスセクションは`τ_s`）。
    effect: f64,
    /// 傾向スコアを推定した分の、対照の`(r - C_s[r]) z`の重みつき平均。
    propensity_moment: Vec<f64>,
}

impl CellSample<'_> {
    /// 期`period`の観測なら`weight[i]`、それ以外は0。
    fn in_period(&self, period: usize, i: usize, weight: &[f64]) -> f64 {
        if self.units[i].period == period {
            weight[i]
        } else {
            0.0
        }
    }

    /// 処置群か対照の、期`period`の行への回帰。
    fn regression(
        &self,
        comparison: &Comparison,
        treated: bool,
        period: usize,
    ) -> Result<(f64, LeastSquares), (CellModel, MleError)> {
        let (model, part) = match (treated, period == AT_TIME) {
            (true, true) => (CellModel::TreatedRegression, TREATED),
            (true, false) => (CellModel::TreatedRegression, TREATED_BASE),
            (false, true) => (CellModel::ControlRegression, CONTROL),
            (false, false) => (CellModel::ControlRegression, CONTROL_BASE),
        };
        let rows: Vec<usize> = (0..self.units.len())
            .filter(|&i| self.units[i].treated == treated && self.units[i].period == period)
            .collect();
        let center = comparison.mean(part);
        let y: Vec<f64> = rows.iter().map(|&i| self.units[i].value - center).collect();
        least_squares(self.design, &rows, &y, self.names)
            .map(|fit| (center, fit))
            .map_err(|source| (model, source))
    }

    fn fit_period(
        &self,
        comparison: &Comparison,
        period: usize,
    ) -> Result<FittedPeriod, (CellModel, MleError)> {
        let m = self.units.len();
        let (center, fit) = self.regression(comparison, false, period)?;
        let mut control = Regression {
            center,
            coefficients: fit.coefficients.clone(),
            direction: Vec::new(),
        };
        let residuals: Vec<f64> = self
            .units
            .iter()
            .zip(self.design.rows())
            .map(|(unit, z)| control.residual(unit.value, z))
            .collect();
        let w1 = |i: usize| self.in_period(period, i, self.treated_weight);
        let w0 = |i: usize| self.in_period(period, i, self.control_weight);
        let treated_mean = weighted_mean((0..m).map(|i| (w1(i), residuals[i])));
        let control_mean = weighted_mean((0..m).map(|i| (w0(i), residuals[i])));
        let mean_z_w1 = self.design.weighted_means(w1);
        let mean_z_w0 = self.design.weighted_means(w0);
        let propensity_moment = (0..self.design.k)
            .map(|j| {
                weighted_mean(
                    (0..m).map(|i| (w0(i), (residuals[i] - control_mean) * self.design.row(i)[j])),
                )
            })
            .collect();
        let mut effect = treated_mean - control_mean;

        // 対照の回帰の誤差が効く方向。パネルはこの期の処置群と対照の、反復クロスセクションは
        // 2期の処置群すべてと対照の、`z`の平均の差。
        let reference = if self.cross_section {
            &self.mean_z_treated
        } else {
            &mean_z_w1
        };
        control.direction = fit.direction(&difference(reference, &mean_z_w0), m);

        let treated_regression = if self.cross_section {
            let (center, fit) = self.regression(comparison, true, period)?;
            let treated = Regression {
                center,
                direction: fit.direction(&difference(&self.mean_z_treated, &mean_z_w1), m),
                coefficients: fit.coefficients,
            };
            let gaps: Vec<f64> = self
                .design
                .rows()
                .map(|z| treated.predict(z) - control.predict(z))
                .collect();
            let mean_over_treated =
                weighted_mean((0..m).map(|i| (self.treated_weight[i], gaps[i])));
            let mean_over_period = weighted_mean((0..m).map(|i| (w1(i), gaps[i])));
            effect += mean_over_treated - mean_over_period;
            Some(TreatedRegression {
                regression: treated,
                mean_over_treated,
                mean_over_period,
            })
        } else {
            None
        };

        Ok(FittedPeriod {
            period: Period {
                sign: if period == AT_TIME { 1.0 } else { -1.0 },
                control,
                treated_regression,
                treated_mean,
                control_mean,
                treated_share: (0..m).map(w1).sum::<f64>() / m as f64,
                control_share: (0..m).map(w0).sum::<f64>() / m as f64,
            },
            effect,
            propensity_moment,
        })
    }
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// 傾向スコアのロジットの失敗を、DIDのエラーにする。DIDは反復回数の指定を持たないので、
/// `max_iter`を案内する`NonConvergence`はそのまま返さない。DIDには`tol`の指定も無いので、
/// `tol`を案内する`StoppedShortOfMaximum`も同じ扱いにする。
fn propensity_error(cohort: i64, time: i64, source: MleError) -> CausalError {
    match source {
        MleError::NonConvergence { n_iter } | MleError::StoppedShortOfMaximum { n_iter, .. } => {
            CausalError::PropensityScoreNotConverged {
                cohort,
                time,
                n_iter,
            }
        }
        source => CausalError::CellEstimation {
            cohort,
            time,
            model: CellModel::PropensityScore,
            source,
        },
    }
}

/// 傾向スコア（処置群である確率）のロジットの係数と、その古典的な共分散行列。
fn propensity_score(
    units: &[Unit],
    design: &Design,
    covariates: &Covariates,
    treated_name: &str,
) -> Result<(Vec<f64>, Mat<f64>), MleError> {
    let d: Vec<f64> = units.iter().map(|u| f64::from(u.treated)).collect();
    let columns: Vec<Vec<f64>> = (1..design.k)
        .map(|j| design.rows().map(|z| z[j]).collect())
        .collect();
    let input = LogitInput::from_columns(
        &d,
        &columns,
        covariates.names.clone(),
        true,
        treated_name.to_string(),
    )?;
    let options = MleFitOptions {
        solver: SolverType::Newton,
        max_iter: MAX_ITER,
        tol: TOLERANCE,
        raise_on_non_convergence: true,
        cov_type: CovType::Classical,
        confidence_level: 0.95,
    };
    let estimator = LogitEstimator::fit(input, options)?;
    Ok((estimator.params().to_vec(), estimator.cov_params().clone()))
}

/// [`least_squares`]の結果。
struct LeastSquares {
    coefficients: Vec<f64>,
    /// 当てはめに使った行の列ピボットQR（`Z P = Q R`）の`R`と、`P`の列の元の添字。
    r: Mat<f64>,
    pivots: Vec<usize>,
}

impl LeastSquares {
    /// 影響関数の方向`h = m (Z'Z)⁻¹ v`（`m`は比較の観測数）。`Z'Z = P R'R P'`なので、
    /// `Z'Z`を作らずに2回の三角解で求める（作ると条件数が2乗になり、ほぼ共線な共変量で
    /// 標準誤差だけが不正確になる）。
    fn direction(&self, v: &[f64], m: usize) -> Vec<f64> {
        let k = self.pivots.len();
        let mut a = vec![0.0; k];
        for i in 0..k {
            let solved: f64 = (0..i).map(|j| self.r.get(j, i) * a[j]).sum();
            a[i] = (m as f64 * v[self.pivots[i]] - solved) / self.r.get(i, i);
        }
        let mut b = vec![0.0; k];
        for i in (0..k).rev() {
            let solved: f64 = (i + 1..k).map(|j| self.r.get(i, j) * b[j]).sum();
            b[i] = (a[i] - solved) / self.r.get(i, i);
        }
        let mut h = vec![0.0; k];
        for (&column, value) in self.pivots.iter().zip(b) {
            h[column] = value;
        }
        h
    }
}

/// `design`の`rows`の行に`y`（`rows`の順）を最小二乗で当てはめる。観測数は係数の数より
/// 多いこと（同じだと当てはめが常に厳密になり、影響関数がばらつきを持たない）。
fn least_squares(
    design: &Design,
    rows: &[usize],
    y: &[f64],
    names: &[String],
) -> Result<LeastSquares, MleError> {
    let k = design.k;
    if rows.len() <= k {
        return Err(CommonError::InsufficientObservations { n: rows.len(), k }.into());
    }
    let x = Mat::from_fn(rows.len(), k, |i, j| design.row(rows[i])[j]);
    let qr = checked_col_piv_qr(&x).map_err(|_| MleError::SingularDesignMatrix {
        columns: column_names(&collinear_columns(&x), names),
    })?;
    let beta = qr.solve_lstsq(Mat::from_fn(rows.len(), 1, |i, _| y[i]));
    Ok(LeastSquares {
        coefficients: (0..k).map(|j| *beta.get(j, 0)).collect(),
        r: qr.thin_R().to_owned(),
        pivots: qr.P().arrays().0.to_vec(),
    })
}

impl DoublyRobust {
    pub(super) fn effect(&self) -> f64 {
        self.effect
    }

    pub(super) fn n_trimmed(&self) -> usize {
        self.n_trimmed
    }

    /// 単位ごとの影響関数の`weight`倍を`out`（長さは単位数）に足す。尺度は
    /// [`Comparison::add_influence`]と同じ（`ATT̂ - ATT ≈ Σψ_i / n`、`n`は全単位数）。
    /// `comparison`はこの推定を作った比較であること。
    pub(super) fn add_influence(
        &self,
        input: &DidInput,
        comparison: &Comparison,
        weight: f64,
        out: &mut [f64],
    ) {
        let Some(covariates) = input.covariates.as_ref() else {
            return;
        };
        // 比較の観測についての影響関数を、全単位の尺度にする。
        let weight = weight * input.n_units() as f64 / self.n_observations as f64;
        let mut z = vec![0.0; self.propensity.len()];
        comparison.for_each_observation(input, |index, o| {
            let unit = Unit::new(o.part, o.value, o.row);
            self.design.write(covariates, unit.row, &mut z);
            out[index] += weight * self.influence(&unit, &z);
        });
    }

    /// 1つの観測の影響関数（比較の観測数を尺度にする）。
    fn influence(&self, unit: &Unit, z: &[f64]) -> f64 {
        let score = logistic(dot(&self.propensity, z));
        let d = f64::from(unit.treated);
        let mut psi = -(d - score) * dot(&self.propensity_direction, z);
        // パネルは期が1つで、`unit.period`は常に`AT_TIME`。
        let period = &self.periods[unit.period];
        let residual = period.control.residual(unit.value, z);
        if unit.treated {
            psi += period.sign * (residual - period.treated_mean) / period.treated_share;
        } else {
            if score < TRIM_LEVEL {
                let w = score / (1.0 - score);
                psi -= period.sign * w * (residual - period.control_mean) / period.control_share;
            }
            psi -= period.sign * residual * dot(&period.control.direction, z);
        }
        if unit.treated {
            // 反復クロスセクションの、処置群の回帰を使う項。
            for other in &self.periods {
                let Some(treated) = &other.treated_regression else {
                    continue;
                };
                let gap = treated.regression.predict(z) - other.control.predict(z);
                psi += other.sign * (gap - treated.mean_over_treated) / self.treated_share;
            }
            if let Some(treated) = &period.treated_regression {
                let gap = treated.regression.predict(z) - period.control.predict(z);
                psi -= period.sign * (gap - treated.mean_over_period) / period.treated_share;
                psi += period.sign
                    * treated.regression.residual(unit.value, z)
                    * dot(&treated.regression.direction, z);
            }
        }
        psi
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_converged_propensity_score_is_not_reported_with_max_iter() {
        let error = propensity_error(3, 4, MleError::NonConvergence { n_iter: 100 });
        assert_eq!(
            error,
            CausalError::PropensityScoreNotConverged {
                cohort: 3,
                time: 4,
                n_iter: 100,
            }
        );
        let stopped_short = MleError::StoppedShortOfMaximum {
            n_iter: 2,
            distance: 0.5,
        };
        assert_eq!(
            propensity_error(3, 4, stopped_short),
            CausalError::PropensityScoreNotConverged {
                cohort: 3,
                time: 4,
                n_iter: 2,
            }
        );
        let error = propensity_error(3, 4, MleError::SeparationDetected);
        assert_eq!(
            error,
            CausalError::CellEstimation {
                cohort: 3,
                time: 4,
                model: CellModel::PropensityScore,
                source: MleError::SeparationDetected,
            }
        );
    }

    #[test]
    fn the_direction_of_the_influence_function_solves_the_normal_equations() {
        // 列の大きさをそろえず、ピボットの順が元の順と変わるようにする。
        let rows: Vec<[f64; 3]> = (0..8)
            .map(|i| {
                let i = f64::from(i);
                [1.0, i - 3.5, 10.0 * ((i * 3.0) % 7.0) - 20.0]
            })
            .collect();
        let design = Design {
            values: rows.concat(),
            k: 3,
        };
        let names: Vec<String> = ["const", "a", "b"].map(String::from).to_vec();
        let fit = least_squares(&design, &(0..8).collect::<Vec<_>>(), &[1.0; 8], &names).unwrap();
        assert_ne!(fit.pivots, vec![0, 1, 2]);
        let v = [0.5, -1.0, 2.0];

        let h = fit.direction(&v, 5);

        // `Z'Z h = m v`。
        for (a, &expected) in v.iter().enumerate() {
            let product: f64 = rows.iter().map(|z| z[a] * dot(z, &h)).sum();
            assert!(
                (product - 5.0 * expected).abs() < 1e-9,
                "column {a}: {product}"
            );
        }
    }
}
