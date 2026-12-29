//! 不均衡パネルの2-way REの分散成分（`plm::ercomp`の`effect = "twoways"`、`dfcor = 3`のトレース形）。
//!
//! 3法とも、1段目の回帰の残差から二乗和`q = (Q_w, Q_id, Q_ts)`を作り、期待値の行列`M`と連立させて
//! `M (σ_ε², σ_u², σ_λ²)' = q`を解く。負の`σ_u²`・`σ_λ²`は0に切り上げる（解き直さない）。
//!
//! - `Q_w`: 残差の2-way within変換（交互射影）の二乗和。
//! - `Q_id = Σ_i T_i ē_i²`、`Q_ts = Σ_t N_t ē_t²`。
//!
//! `M`の要素はグループごとの和だけで書けるので、`N×N`・`T×T`の行列は作らない。自由度の`N + T - 1`は、
//! 非連結なパネルでも変えない（`plm`と内部FEの自由度と同じ）。
//!
//! `plm`の式で`id`行の`σ_λ²`の先頭の`N`（`ts`行の`σ_u²`の`T`）は`tr(P_id D_t D_t')`で、同じ組合せが
//! 1行ずつのときだけ水準数になる。重複行を受け付けるので、`shared_cells`でこのトレースそのものを使う。

use faer::Mat;

use super::input::{ReEffects, ReInput};
use super::variance::{
    VarianceComponents, between_regression, column_max_abs, entity_means,
    within_for_variance_component,
};
use super::variance_method::{
    VarianceMethod, check_positive, ensure_effect_variances_identified, group_means, pooled_design,
    trace_of_product, within_fit_residuals,
};
use crate::panel::common::{
    BetweenMeans, PanelDimension, PanelError, ensure_no_singleton_groups, xtx_inverse,
};
use crate::panel::fe::{
    AbsorbedEffects, FeAbsorption, FeCovType, FeEffects, FeEstimator, FeInput, WithinColumns,
    WithinOutput, validate_fit_data, validate_fit_settings, within_transform_columns,
};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::least_squares::residual_sum_of_squares;
use crate::shared::validation::column_is_zero_variance_with_noise;

/// 水準の少ない方の次元の水準数の上限（GLS変換がその次元の2乗の密な行列を節点ごとに分解する）。
const MAX_DENSE_LEVELS: usize = 3000;

/// 水準の少ない方の次元が上限を超えないことを確かめる。入力だけで決まるので、重い射影の前に調べる。
fn check_dense_dimension(input: &ReInput, time: &GroupCodes) -> Result<(), PanelError> {
    let entity = input.entity_codes();
    let (dimension, n_levels) = if entity.n_groups() < time.n_groups() {
        (PanelDimension::ENTITY, entity.n_groups())
    } else {
        (PanelDimension::TIME, time.n_groups())
    };
    if n_levels > MAX_DENSE_LEVELS {
        return Err(PanelError::TwoWayRandomEffectsDimensionTooLarge {
            column: input.effect_names().get(dimension).to_string(),
            n_levels,
            max_levels: MAX_DENSE_LEVELS,
        });
    }
    Ok(())
}

/// `M`の3行と右辺の二乗和`q`。行・列の順は`(w, id, ts)`・`(σ_ε², σ_u², σ_λ²)`。
type Moments = ([[f64; 3]; 3], [f64; 3]);

/// 不均衡パネルの2-wayの分散成分を推定する。内部FE推定は`absorption`の設定で交互射影を回す。
///
/// # Errors
/// - 内部FE推定の失敗（singleton・自由度不足・交互射影の非収束等）は`PanelError`のまま伝播する。
/// - `SwamyArora`のbetween回帰の失敗は`PanelError::BetweenRegressionFailed`。
/// - `WallaceHussain`のプールドOLSが特異なら`PanelError::PooledRegressionFailed`。
/// - `Amemiya`でwithin変動の無い列があれば`PanelError::AmemiyaRequiresWithinVariation`。
/// - `WallaceHussain`・`Amemiya`で`σ_ε²`が0以下なら`PanelError::NonPositiveIdiosyncraticVariance`。
/// - `M`が数値的に特異なら`PanelError::VarianceComponentsMomentsSingular`。
pub(super) fn two_way_unbalanced_variance_components(
    input: &ReInput,
    method: VarianceMethod,
    absorption: &FeAbsorption,
    confidence_level: f64,
) -> Result<VarianceComponents, PanelError> {
    crate::shared::parallelism::ensure_serial();

    let entity = input.entity_codes();
    let time = input.time_codes().ok_or(PanelError::TwoWayRequiresTime)?;
    let (fe, time_varying) = internal_fe_unbalanced(input, absorption, confidence_level)?;
    ensure_effect_variances_identified(input, ReEffects::TwoWay)?;
    let panel = TwoWayPanel {
        entity,
        time,
        absorption,
    };
    let (m, q) = match method {
        VarianceMethod::SwamyArora => swamy_arora_moments(input, &panel, &fe)?,
        VarianceMethod::WallaceHussain => wallace_hussain_moments(input, &panel)?,
        VarianceMethod::Amemiya => {
            let k = input.x().len();
            if time_varying.len() != k {
                let columns = (0..k)
                    .filter(|j| !time_varying.contains(j))
                    .map(|j| input.x_names()[j].clone())
                    .collect();
                return Err(PanelError::AmemiyaRequiresWithinVariation { columns });
            }
            amemiya_moments(input, &panel, &fe)?
        }
    };
    let [sigma2_eps, sigma2_u, sigma2_lambda] =
        solve_three(m, q).ok_or(PanelError::VarianceComponentsMomentsSingular {
            method: method.as_str(),
        })?;
    // Swamy-Aroraの`σ_ε²`は内部FEの残差分散で、完全適合は内部FEが先に弾く。
    if method != VarianceMethod::SwamyArora {
        check_positive(sigma2_eps, method)?;
    }

    Ok(VarianceComponents {
        sigma2_eps,
        sigma2_u: sigma2_u.max(0.0),
        sigma2_lambda: sigma2_lambda.max(0.0),
        fe,
        means: entity_means(input.y(), input.x(), entity),
        time_varying,
        two_way_balanced: false,
    })
}

/// 分散成分の推定に使う2-wayの内部FE推定量と、それに渡した説明変数（2-way within変換後に分散のある列）の
/// 添字。singleton検出を先に行う。
fn internal_fe_unbalanced(
    input: &ReInput,
    absorption: &FeAbsorption,
    confidence_level: f64,
) -> Result<(FeEstimator, Vec<usize>), PanelError> {
    let entity = input.entity_codes();
    let time = input.time_codes().ok_or(PanelError::TwoWayRequiresTime)?;
    ensure_no_singleton_groups(input.effect_names(), &[entity, time])?;
    check_dense_dimension(input, time)?;
    // 設定値の検査は、重い射影より先に行う（`FeEstimator::fit`と同じ順）。
    validate_fit_settings(confidence_level, absorption).map_err(within_for_variance_component)?;
    // `y`と全ての`x`を1回の射影で変換する。時間変化のある列を選んだ後は、同じ列を
    // `FeEstimator::fit_from_within`へ渡して、射影を繰り返さない。
    let k = input.x().len();
    let columns: Vec<&[f64]> = input
        .x()
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(input.y()))
        .collect();
    let within = within_transform_columns(&[entity, time], &columns, absorption, false)
        .map_err(within_for_variance_component)?;
    // 時間変化のある列の選択は、`x`の列だけの射影誤差で行う（`y`の誤差を混ぜない）。
    let x_noise = within.column_noise[..k]
        .iter()
        .fold(0.0_f64, |m, &v| m.max(v));
    let time_varying: Vec<usize> = (0..k)
        .filter(|&j| {
            !column_is_zero_variance_with_noise(&input.x()[j], &within.columns[j], x_noise)
        })
        .collect();
    let fe_input = FeInput::from_re_input(input, &time_varying, ReEffects::TwoWay);
    validate_fit_data(&fe_input, FeEffects::TwoWay).map_err(within_for_variance_component)?;

    let WithinColumns {
        mut columns,
        absorbed,
        column_noise,
        ..
    } = within;
    // 推定に渡す誤差は、`FeEstimator::fit`と同じ、使う列（時間変化の`x`と`y`）の最大。
    let noise = time_varying
        .iter()
        .map(|&j| column_noise[j])
        .chain(column_noise.last().copied())
        .fold(0.0_f64, f64::max);
    // 列の順は`x`・`y`で、入力と同じ本数が返る契約。足りなければ実装の誤り。
    let missing =
        || CommonError::internal("the within transform returned fewer columns than it was given");
    let y = columns.pop().ok_or_else(missing)?;
    let take = |columns: &mut [Vec<f64>], j: usize| {
        columns.get_mut(j).map(std::mem::take).ok_or_else(missing)
    };
    let x = time_varying
        .iter()
        .map(|&j| take(&mut columns, j))
        .collect::<Result<Vec<_>, _>>()?;
    let absorbed = absorbed
        .map(|mut per_column| {
            let y = per_column.pop().ok_or_else(missing)?;
            let x = time_varying
                .iter()
                .map(|&j| {
                    per_column
                        .get_mut(j)
                        .map(std::mem::take)
                        .ok_or_else(missing)
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok::<_, CommonError>(AbsorbedEffects { y, x })
        })
        .transpose()?;
    let fe = FeEstimator::fit_from_within(
        fe_input,
        FeEffects::TwoWay,
        FeCovType::Classical,
        confidence_level,
        WithinOutput {
            y,
            x,
            absorbed,
            noise,
            dummy_leverage: Default::default(),
        },
        true,
    )
    .map_err(within_for_variance_component)?;
    Ok((fe, time_varying))
}

/// 2-wayの次元と、交互射影の設定。
struct TwoWayPanel<'a> {
    entity: &'a GroupCodes,
    time: &'a GroupCodes,
    absorption: &'a FeAbsorption,
}

impl TwoWayPanel<'_> {
    fn within(&self, columns: &[&[f64]]) -> Result<Vec<Vec<f64>>, PanelError> {
        within_transform_columns(&[self.entity, self.time], columns, self.absorption, false)
            .map(|w| w.columns)
            .map_err(within_for_variance_component)
    }

    /// 1段目の残差`e`の`(Q_w, Q_id, Q_ts)`。
    fn quadratic_forms(&self, e: &[f64]) -> Result<[f64; 3], PanelError> {
        let q_w = self.within(&[e])?[0].iter().map(|v| v * v).sum();
        Ok([
            q_w,
            weighted_mean_squares(e, self.entity),
            weighted_mean_squares(e, self.time),
        ])
    }

    /// `N + T - 1`（2つの固定効果が使う自由度）。
    fn absorbed(&self) -> f64 {
        (self.entity.n_groups() + self.time.n_groups() - 1) as f64
    }
}

/// `Σ_g n_g ē_g²`。
fn weighted_mean_squares(e: &[f64], groups: &GroupCodes) -> f64 {
    groups
        .counts()
        .iter()
        .zip(group_means(e, groups))
        .map(|(&n, mean)| n as f64 * mean * mean)
        .sum()
}

/// `tr(P_g D_h D_h') = Σ_g (Σ_h n_gh²) / n_g`（`n_gh`は組合せ`(g, h)`の行数）。同じ組合せの行が
/// 1行ずつなら`g`の水準数。
fn shared_cells(groups: &GroupCodes, others: &GroupCodes) -> f64 {
    let mut cells: Vec<(usize, usize)> = groups
        .codes()
        .iter()
        .copied()
        .zip(others.codes().iter().copied())
        .collect();
    cells.sort_unstable();
    cells
        .chunk_by(|a, b| a == b)
        .map(|cell| (cell.len() as f64).powi(2) / groups.counts()[cell[0].0] as f64)
        .sum()
}

/// Swamy-Arora。1段目はwithin回帰と、`T_i`重みの個体between回帰・`N_t`重みの時点between回帰。
///
/// between回帰の列の選び方は1-way・バランスの2-wayと同じ（`between_regression`）で、自由度には残した列の数を
/// 使う（`plm`は全説明変数を数えるが、別名の列があると`plm`は失敗する）。
fn swamy_arora_moments(
    input: &ReInput,
    panel: &TwoWayPanel<'_>,
    fe: &FeEstimator,
) -> Result<Moments, PanelError> {
    let (entity, time) = (panel.entity, panel.time);
    let x_scales = column_max_abs(input.x());
    let entity_stats = entity_means(input.y(), input.x(), entity);
    let time_stats = entity_means(input.y(), input.x(), time);
    let by_entity = between_regression(
        &entity_stats,
        &x_scales,
        input.x_names(),
        BetweenMeans::Entity,
        Some(&entity_stats.t),
    )?;
    let by_time = between_regression(
        &time_stats,
        &x_scales,
        input.x_names(),
        BetweenMeans::Time,
        Some(&time_stats.t),
    )?;

    let observations = input.nobs() as f64;
    let (n, t) = (entity.n_groups() as f64, time.n_groups() as f64);
    // `tr(B⁻¹C)`。`C`は相手の次元の水準ごとに、行の個体平均（時点平均）を足し合わせた外積の和。
    let cross_entity = cross_trace(&by_entity.basis, entity, time);
    let cross_time = cross_trace(&by_time.basis, time, entity);
    let p_entity = n - by_entity.df_resid as f64;
    let p_time = t - by_time.df_resid as f64;

    let m = [
        [fe.df_resid() as f64, 0.0, 0.0],
        [
            n - p_entity,
            observations - by_entity.weighted_leverage,
            shared_cells(entity, time) - cross_entity,
        ],
        [
            t - p_time,
            shared_cells(time, entity) - cross_time,
            observations - by_time.weighted_leverage,
        ],
    ];
    let q = [
        residual_sum_of_squares(fe.residuals()),
        by_entity.ssr,
        by_time.ssr,
    ];
    Ok((m, q))
}

/// `tr(B⁻¹C)`、`C = Σ_h (Σ_{行∈h} z̄_g(行)) (同)'`、`B = Σ_g n_g z̄_g z̄_g'`。
///
/// `basis`は`√n_g z̄_g'`を行に持つ設計行列のQR分解の`Q`（`q_g' = √n_g z̄_g' R⁻¹`）なので、
/// `z̄_g' R⁻¹ = q_g' / √n_g`を相手の水準`h`ごとに足した二乗和になり、`B⁻¹`を作らない。
fn cross_trace(basis: &Mat<f64>, groups: &GroupCodes, others: &GroupCodes) -> f64 {
    let scale: Vec<f64> = groups
        .counts()
        .iter()
        .map(|&n| 1.0 / (n as f64).sqrt())
        .collect();
    let mut trace = 0.0;
    let mut sums = vec![0.0; others.n_groups()];
    for j in 0..basis.ncols() {
        sums.fill(0.0);
        let column = basis.col_as_slice(j);
        for (&g, &h) in groups.codes().iter().zip(others.codes()) {
            sums[h] += column[g] * scale[g];
        }
        trace += sums.iter().map(|v| v * v).sum::<f64>();
    }
    trace
}

/// 行ごとの`values`（`n × p`）を水準ごとに足した行列（水準数 × p）。
fn group_sums(values: &Mat<f64>, groups: &GroupCodes) -> Mat<f64> {
    let mut sums = Mat::<f64>::zeros(groups.n_groups(), values.ncols());
    for j in 0..values.ncols() {
        let column = values.col_as_slice(j);
        let out = sums.col_as_slice_mut(j);
        for (&v, &g) in column.iter().zip(groups.codes()) {
            out[g] += v;
        }
    }
    sums
}

/// `Z`の、ある次元に関する外積の和。
struct DimensionProducts {
    /// 水準ごとの行の和（水準数 × p）。
    sums: Mat<f64>,
    /// `S = Σ_g (Σ_{行∈g} z)(同)'`
    s: Mat<f64>,
    /// `B = Σ_g n_g z̄_g z̄_g'`
    b: Mat<f64>,
}

impl DimensionProducts {
    fn new(z: &Mat<f64>, groups: &GroupCodes) -> Self {
        let sums = group_sums(z, groups);
        let counts = groups.counts();
        let scaled = Mat::from_fn(sums.nrows(), sums.ncols(), |g, j| {
            sums[(g, j)] / (counts[g] as f64).sqrt()
        });
        Self {
            s: sums.transpose() * &sums,
            b: scaled.transpose() * &scaled,
            sums,
        }
    }

    /// `G = Σ_h (Σ_{行∈h} z̄_g(行)) (Σ_{行∈h} z_行)'`（`g`はこの次元、`h`は相手の次元の水準）。
    fn cross(
        &self,
        groups: &GroupCodes,
        others: &DimensionProducts,
        other: &GroupCodes,
    ) -> Mat<f64> {
        let counts = groups.counts();
        let rows = groups.codes();
        let means = Mat::from_fn(rows.len(), self.sums.ncols(), |i, j| {
            self.sums[(rows[i], j)] / counts[rows[i]] as f64
        });
        group_sums(&means, other).transpose() * &others.sums
    }
}

/// 対角和。
fn trace(a: &Mat<f64>) -> f64 {
    (0..a.nrows()).map(|i| a[(i, i)]).sum()
}

/// Wallace-Hussain。1段目はプールドOLS。
///
/// 式の`(Z'Z)⁻¹`は、`Z`を`[1, X] = QR`の`Q`に置き換えると単位行列になる（`tr`の値は`Z`の列の可逆な
/// 線形変換で変わらない）ので、正規方程式の逆行列を作らない。
fn wallace_hussain_moments(
    input: &ReInput,
    panel: &TwoWayPanel<'_>,
) -> Result<Moments, PanelError> {
    let (entity, time) = (panel.entity, panel.time);
    let (design, y) = pooled_design(input)?;
    let residuals = design.residuals(&y, &design.coordinates(&y));
    let e: Vec<f64> = (0..input.nobs()).map(|i| residuals[(i, 0)]).collect();
    let z = design.q();

    let columns: Vec<&[f64]> = (0..z.ncols()).map(|j| z.col_as_slice(j)).collect();
    let within = panel.within(&columns)?;
    let qz = Mat::from_fn(z.nrows(), z.ncols(), |i, j| within[j][i]);
    let w = qz.transpose() * &qz;

    let by_entity = DimensionProducts::new(z, entity);
    let by_time = DimensionProducts::new(z, time);
    let g_entity = by_entity.cross(entity, &by_time, time);
    let g_time = by_time.cross(time, &by_entity, entity);

    let observations = input.nobs() as f64;
    let (n, t) = (entity.n_groups() as f64, time.n_groups() as f64);
    let m = [
        [
            observations - panel.absorbed() - trace(&w),
            trace_of_product(&w, &by_entity.s),
            trace_of_product(&w, &by_time.s),
        ],
        [
            n - trace(&by_entity.b),
            observations - 2.0 * trace(&by_entity.s) + trace_of_product(&by_entity.b, &by_entity.s),
            shared_cells(entity, time) - 2.0 * trace(&g_entity)
                + trace_of_product(&by_entity.b, &by_time.s),
        ],
        [
            t - trace(&by_time.b),
            shared_cells(time, entity) - 2.0 * trace(&g_time)
                + trace_of_product(&by_time.b, &by_entity.s),
            observations - 2.0 * trace(&by_time.s) + trace_of_product(&by_time.b, &by_time.s),
        ],
    ];
    Ok((m, panel.quadratic_forms(&e)?))
}

/// Amemiya。1段目はwithin推定（切片は`ȳ - x̄'β`）。呼び出し側がwithin変動の無い列を拒否済みで、
/// 内部FEの説明変数は全列。
fn amemiya_moments(
    input: &ReInput,
    panel: &TwoWayPanel<'_>,
    fe: &FeEstimator,
) -> Result<Moments, PanelError> {
    let (entity, time) = (panel.entity, panel.time);
    let e = within_fit_residuals(input, fe);
    let k = input.x().len();
    let observations = input.nobs() as f64;
    let (n, t) = (entity.n_groups() as f64, time.n_groups() as f64);

    // `tr((X̃'X̃)⁻¹ C)`、`C = Σ_g n_g (x̄_g - x̄)(x̄_g - x̄)'`。
    let (trace_entity, trace_time) = if k == 0 {
        (0.0, 0.0)
    } else {
        let inverse = xtx_inverse(fe.within_input().x())?;
        let means: Vec<f64> = input
            .x()
            .iter()
            .map(|column| column.iter().sum::<f64>() / observations)
            .collect();
        let centred = Mat::from_fn(input.nobs(), k, |i, j| input.x()[j][i] - means[j]);
        (
            trace_of_product(&inverse, &DimensionProducts::new(&centred, entity).b),
            trace_of_product(&inverse, &DimensionProducts::new(&centred, time).b),
        )
    };
    let squared_share = |groups: &GroupCodes| {
        groups
            .counts()
            .iter()
            .map(|&c| (c as f64).powi(2))
            .sum::<f64>()
            / observations
    };
    let (entity_share, time_share) = (squared_share(entity), squared_share(time));

    let m = [
        [observations - panel.absorbed() - k as f64, 0.0, 0.0],
        [
            n - 1.0 + trace_entity,
            observations - entity_share,
            shared_cells(entity, time) - time_share,
        ],
        [
            t - 1.0 + trace_time,
            shared_cells(time, entity) - entity_share,
            observations - time_share,
        ],
    ];
    Ok((m, panel.quadratic_forms(&e)?))
}

/// `m x = q`を、行の尺度を揃えた部分ピボット付きの消去法で解く。数値的に特異なら`None`。
fn solve_three(m: [[f64; 3]; 3], q: [f64; 3]) -> Option<[f64; 3]> {
    let mut rows = [[0.0; 4]; 3];
    for (row, (coefficients, value)) in rows.iter_mut().zip(m.iter().zip(q)) {
        let scale = coefficients.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        for j in 0..3 {
            row[j] = coefficients[j] / scale;
        }
        row[3] = value / scale;
    }
    for col in 0..3 {
        let pivot = (col..3).max_by(|&a, &b| rows[a][col].abs().total_cmp(&rows[b][col].abs()))?;
        rows.swap(col, pivot);
        // 行は有限値に尺度を揃えてあるので、ピボットは非有限にならない。
        if rows[col][col].abs() <= 16.0 * f64::EPSILON {
            return None;
        }
        for r in col + 1..3 {
            let factor = rows[r][col] / rows[col][col];
            for j in col..4 {
                rows[r][j] -= factor * rows[col][j];
            }
        }
    }
    let mut x = [0.0; 3];
    for r in (0..3).rev() {
        let known: f64 = (r + 1..3).map(|j| rows[r][j] * x[j]).sum();
        x[r] = (rows[r][3] - known) / rows[r][r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use faer::Side;
    use faer::prelude::Solve;

    use super::*;
    use crate::panel::re::test_support::*;
    use crate::panel::re::variance::swamy_arora_variance_components;

    const METHODS: [VarianceMethod; 3] = [
        VarianceMethod::SwamyArora,
        VarianceMethod::WallaceHussain,
        VarianceMethod::Amemiya,
    ];

    /// 6×4のパネルから、どの個体・時点もsingletonにならないように5行を落とした行。
    fn unbalanced_rows() -> Vec<usize> {
        (0..24)
            .filter(|r| ![1, 6, 11, 12, 19].contains(r))
            .collect()
    }

    fn components(
        input: &ReInput,
        method: VarianceMethod,
    ) -> Result<VarianceComponents, PanelError> {
        two_way_unbalanced_variance_components(input, method, &FeAbsorption::default(), 0.95)
    }

    fn sigmas(vc: &VarianceComponents) -> [f64; 3] {
        [vc.sigma2_eps, vc.sigma2_u, vc.sigma2_lambda]
    }

    fn assert_sigmas(actual: [f64; 3], expected: [f64; 3], tol: f64, label: &str) {
        for (j, name) in ["eps", "u", "lambda"].iter().enumerate() {
            assert_close(
                actual[j],
                expected[j],
                tol,
                &format!("{label} sigma2_{name}"),
            );
        }
    }

    #[test]
    fn two_way_balanced_flag_follows_the_panel_layout() {
        use crate::panel::re::variance_method::variance_components;
        let abs = FeAbsorption::default();
        let unbalanced = subset_input(&unbalanced_rows(), &["x1"], true);
        let balanced = two_way_input(&["x1"]);
        for method in METHODS {
            let run = |input: &ReInput| {
                variance_components(input, ReEffects::TwoWay, method, &abs, 0.95).unwrap()
            };
            assert!(!run(&unbalanced).two_way_balanced, "{method:?} unbalanced");
            assert!(run(&balanced).two_way_balanced, "{method:?} balanced");
        }
    }

    #[test]
    fn variance_components_match_plm_on_an_unbalanced_panel() {
        // R: `plm::ercomp(effect = "twoways")$sigma2`（`re_two_way_small.csv`から同じ5行を除く）。
        use VarianceMethod::{Amemiya, SwamyArora, WallaceHussain};
        #[rustfmt::skip]
        let cases: [(&[&str], VarianceMethod, [f64; 3]); 7] = [
            (&["x1", "x2"], SwamyArora, [0.840_024_374_814_056_2, 0.237_056_023_663_838_3, 0.995_940_939_331_243_3]),
            (&["x1", "x2"], WallaceHussain, [1.237_056_012_407_903, 0.0, 5.824_572_048_492_468]),
            (&["x1", "x2"], Amemiya, [0.840_024_374_814_056_1, 2.310_700_392_902_825, 6.576_820_802_659_829]),
            (&["x1", "xi"], SwamyArora, [0.786_011_518_712_698_7, 0.0, 0.991_975_437_841_510_2]),
            (&["x1", "xi"], WallaceHussain, [0.473_313_280_811_695_5, 5.511_991_521_144_267, 6.878_873_862_600_235]),
            (&["x1", "xt"], SwamyArora, [0.786_011_518_712_698_7, 6.467_607_632_965_408, 3.505_096_016_717_129]),
            (&["x1", "xt"], WallaceHussain, [0.308_873_206_671_078, 4.889_922_608_809_365, 7.478_171_235_299_459]),
        ];
        for (names, method, expected) in cases {
            let input = subset_input(&unbalanced_rows(), names, true);
            let vc = components(&input, method).unwrap();
            assert_sigmas(
                sigmas(&vc),
                expected,
                1e-10,
                &format!("{names:?} {method:?}"),
            );
        }
    }

    // ── 期待値を観測ごとの密行列で書いた参照 ──────────────────────────

    fn solve_spd(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
        a.llt(Side::Lower).unwrap().solve(b)
    }

    /// `A (A'A)⁻¹ A'`
    fn projector(a: &Mat<f64>) -> Mat<f64> {
        a * &solve_spd(&(a.transpose() * a), &a.transpose().to_owned())
    }

    /// 二乗和が`‖F y‖²`のとき、`E‖F y‖² = Σ_c σ_c² ‖F D_c‖²`（`D_ε = I`）。公式を使わずに
    /// `M`と`q`を作る。連結なパネル専用。
    fn dense_reference(input: &ReInput, method: VarianceMethod) -> [f64; 3] {
        let n = input.nobs();
        let entity = input.entity_codes();
        let time = input.time_codes().unwrap();
        let dummies = |g: &GroupCodes| {
            Mat::from_fn(n, g.n_groups(), |i, j| {
                f64::from(u8::from(g.codes()[i] == j))
            })
        };
        let (d_e, d_t) = (dummies(entity), dummies(time));
        let identity = Mat::<f64>::identity(n, n);
        let (p_e, p_t) = (projector(&d_e), projector(&d_t));
        let both = Mat::from_fn(n, d_e.ncols() + d_t.ncols() - 1, |i, j| {
            if j < d_e.ncols() {
                d_e[(i, j)]
            } else {
                d_t[(i, j - d_e.ncols() + 1)]
            }
        });
        let within = &identity - projector(&both);
        let k = input.x().len();
        let x = Mat::from_fn(n, k, |i, j| input.x()[j][i]);
        let z = Mat::from_fn(n, k + 1, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
        let y = Mat::from_fn(n, 1, |i, _| input.y()[i]);
        let xw = &within * &x;
        // within推定の係数の行列`β = H y`。
        let beta = solve_spd(&(xw.transpose() * &xw), &xw.transpose().to_owned());

        let forms: [Mat<f64>; 3] = match method {
            VarianceMethod::SwamyArora => [
                &within - &xw * &beta,
                (&identity - projector(&(&p_e * &z))) * &p_e,
                (&identity - projector(&(&p_t * &z))) * &p_t,
            ],
            VarianceMethod::WallaceHussain => {
                let r = &identity - projector(&z);
                [&within * &r, &p_e * &r, &p_t * &r]
            }
            VarianceMethod::Amemiya => {
                let centre = &identity - Mat::from_fn(n, n, |_, _| 1.0 / n as f64);
                let r = &centre * (&identity - &x * &beta);
                [&within * &r, &p_e * &r, &p_t * &r]
            }
        };
        let mut m = [[0.0; 3]; 3];
        let mut q = [0.0; 3];
        for (s, f) in forms.iter().enumerate() {
            let fy = f * &y;
            q[s] = (0..n).map(|i| fy[(i, 0)] * fy[(i, 0)]).sum();
            for (c, d) in [&identity, &d_e, &d_t].into_iter().enumerate() {
                let fd = f * d;
                m[s][c] = fd.norm_l2().powi(2);
            }
        }
        let [eps, u, lambda] = solve_three(m, q).unwrap();
        [eps, u.max(0.0), lambda.max(0.0)]
    }

    #[test]
    fn variance_components_match_the_dense_expectation_reference() {
        // 欠落の仕方を変えた2つのパネルと、同じ組合せの行を重ねたパネル（`plm`は重複を受け付けない
        // ので、この参照だけが比較相手）。
        let uneven: Vec<usize> = (0..24)
            .filter(|r| ![2, 3, 5, 9, 10, 15, 20].contains(r))
            .collect();
        let repeated: Vec<usize> = unbalanced_rows()
            .into_iter()
            .chain([0, 0, 7, 13, 22])
            .collect();
        for (label, rows) in [
            ("unbalanced", unbalanced_rows()),
            ("uneven", uneven),
            ("repeated", repeated),
        ] {
            for names in [["x1", "x2"], ["x1", "z"]] {
                let input = subset_input(&rows, &names, true);
                for method in METHODS {
                    let vc = components(&input, method).unwrap();
                    assert_sigmas(
                        sigmas(&vc),
                        dense_reference(&input, method),
                        1e-9,
                        &format!("{label} {names:?} {method:?}"),
                    );
                }
            }
        }
    }

    #[test]
    fn swamy_arora_reduces_to_the_balanced_formulas() {
        // バランスパネルでは`N - tr(B⁻¹C)`が0になり、現行の3本の独立な式に一致する。片方の次元でだけ
        // 変わる列（between回帰から落ちる列）を含めて確かめる。
        for names in [
            vec!["x1"],
            vec!["x1", "x2"],
            vec!["x1", "xi", "xt"],
            vec!["xi", "xt"],
        ] {
            let input = two_way_input(&names);
            let general = components(&input, VarianceMethod::SwamyArora).unwrap();
            let balanced =
                swamy_arora_variance_components(&input, ReEffects::TwoWay, 0.95).unwrap();
            assert_sigmas(
                sigmas(&general),
                sigmas(&balanced),
                1e-10,
                &format!("{names:?}"),
            );
            assert_eq!(general.time_varying, balanced.time_varying);
        }
    }

    #[test]
    fn variance_components_do_not_depend_on_row_order_and_swap_with_the_dimensions() {
        let rows = unbalanced_rows();
        let reversed: Vec<usize> = rows.iter().rev().copied().collect();
        let input = subset_input(&rows, &["x1", "x2"], true);
        let c = two_way_columns();
        let pick = |v: &[f64]| rows.iter().map(|&r| v[r]).collect::<Vec<_>>();
        let labels = |v: &[String]| rows.iter().map(|&r| v[r].clone()).collect::<Vec<_>>();
        let swapped = ReInput::from_columns(
            &pick(&c.y),
            &[pick(&c.x1), pick(&x2_values())],
            strings(&["x1", "x2"]),
            &labels(&c.time),
            Some(&labels(&c.entity)),
            "y".into(),
        )
        .unwrap();
        for method in METHODS {
            let base = sigmas(&components(&input, method).unwrap());
            let shuffled = components(&subset_input(&reversed, &["x1", "x2"], true), method);
            assert_sigmas(sigmas(&shuffled.unwrap()), base, 1e-10, "reversed rows");
            let [eps, u, lambda] = sigmas(&components(&swapped, method).unwrap());
            assert_sigmas([eps, lambda, u], base, 1e-10, "swapped dimensions");
        }
    }

    #[test]
    fn columns_without_two_way_within_variation_are_left_out_of_the_internal_fe() {
        let input = subset_input(&unbalanced_rows(), &["xi", "x1", "xt"], true);
        let vc = components(&input, VarianceMethod::SwamyArora);
        // 時点平均の回帰は4時点で4列になり、列数が足りない。
        assert!(matches!(
            vc,
            Err(PanelError::BetweenRegressionFailed { .. })
        ));
        let vc = components(&input, VarianceMethod::WallaceHussain).unwrap();
        assert_eq!(vc.time_varying, vec![1]);
    }

    #[test]
    fn amemiya_rejects_columns_without_two_way_within_variation() {
        let input = subset_input(&unbalanced_rows(), &["x1", "xi", "xt"], true);
        let Err(PanelError::AmemiyaRequiresWithinVariation { columns }) =
            components(&input, VarianceMethod::Amemiya)
        else {
            panic!("expected AmemiyaRequiresWithinVariation");
        };
        assert_eq!(columns, strings(&["xi", "xt"]));
    }

    #[test]
    fn a_projection_that_does_not_converge_names_the_variance_component_regression() {
        let input = subset_input(&unbalanced_rows(), &["x1"], true);
        let absorption = FeAbsorption {
            max_iter: 1,
            ..FeAbsorption::default()
        };
        let err = two_way_unbalanced_variance_components(
            &input,
            VarianceMethod::SwamyArora,
            &absorption,
            0.95,
        )
        .unwrap_err();
        let report = crate::shared::error::ErrorInfo::report(&err);
        assert_eq!(
            report.code(),
            crate::shared::error_catalog::ErrorCode::AbsorptionNotConverged
        );
    }

    #[test]
    fn singleton_groups_and_collinear_columns_are_rejected() {
        // 時点4の行が1つだけ残るパネル。
        let rows: Vec<usize> = (0..24).filter(|r| r % 4 != 3 || *r == 3).collect();
        let err = components(
            &subset_input(&rows, &["x1"], true),
            VarianceMethod::SwamyArora,
        );
        assert!(matches!(err, Err(PanelError::SingletonGroup { .. })));
        // 同じ列を2回渡すと、プールドOLS（Wallace-Hussainの1段目）の前に内部FEが特異で失敗する。
        let input = subset_input(&unbalanced_rows(), &["x1", "x1"], true);
        for method in METHODS {
            assert!(
                matches!(
                    components(&input, method),
                    Err(PanelError::WithinRegressionFailed { .. } | PanelError::InStage { .. })
                ),
                "{method:?}"
            );
        }
        // 個体間でのみ変わる列2本（互いに共線）は内部FEには渡らず、プールドOLSで特異になる。
        let input = subset_input(&unbalanced_rows(), &["x1", "xi", "xi"], true);
        assert!(matches!(
            components(&input, VarianceMethod::WallaceHussain),
            Err(PanelError::PooledRegressionFailed { .. })
        ));
    }

    #[test]
    fn solve_three_pivots_and_rejects_a_singular_matrix() {
        let x = solve_three(
            [[0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [1.0, 1.0, 4.0]],
            [2.0, 3.0, 10.0],
        )
        .unwrap();
        assert_sigmas(x, [1.0, 1.0, 2.0], 1e-14, "pivoting");
        let singular = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]];
        assert_eq!(solve_three(singular, [1.0, 2.0, 3.0]), None);
        assert_eq!(solve_three([[0.0; 3]; 3], [0.0; 3]), None);
    }
}
