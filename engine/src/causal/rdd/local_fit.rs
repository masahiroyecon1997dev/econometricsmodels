//! 片側の局所多項式の当てはめ。窓と重み（[`SideDesign`]。結果変数に依らない）を作ってから、
//! 結果変数ごとに当てはめる（[`SideDesign::fit`]）。fuzzyは`y`・`treated`・比を線形化した値の
//! 3つを同じ窓に通す。
//!
//! 閾値での値（切片）を`y`の線形結合`Σ ω_i y_i`として持つ。通常の推定値は次数`p`・幅`h`の
//! 当てはめの切片。バイアス補正した推定値は、そこから次数`q = p + 1`・幅`b`の当てはめの
//! `p + 1`次の係数で作るバイアスの推定値を引いたもので、やはり線形結合になる。分散は
//! `ω_i`と残差の積から作るので、`X'X`の逆行列を作らない。

use faer::Mat;

use crate::causal::common::CausalError;
use crate::shared::goodness_of_fit::{is_perfect_fit, total_sum_of_squares};
use crate::shared::group_codes::GroupCodes;
use crate::shared::linear_algebra::{checked_col_piv_qr, forward_substitute};
use crate::shared::orthonormal::OrthonormalDesign;

use super::input::{SideData, count_distinct};
use super::neighbors::nn_residuals;
use super::options::{Bandwidths, CovType, Kernel, PolynomialOrder, Side};

/// 1つの行（通常・ロバスト）の、片側分。ベクトルはどれも窓（`h`か`b`の重みが正の観測）の並び。
#[derive(Debug)]
pub(super) struct SideRow {
    /// 切片から[`SideFit::level`]を引いた値。
    pub(super) intercept: f64,
    /// 切片の`y`に対する重み`ω_i`。
    pub(super) influence: Vec<f64>,
    /// 分散に使う残差（使わない観測は0）。
    pub(super) residuals: Vec<f64>,
    /// 残差を出した当てはめのてこ比（その当てはめに入らない観測と`nn`は0）。
    pub(super) leverage: Vec<f64>,
    /// 分散に使う観測の数。
    pub(super) n_used: usize,
    /// 残差を出した当てはめの係数の数。
    pub(super) n_params: usize,
    /// 残差が丸め誤差の範囲で全て0か。
    pub(super) perfect_fit: bool,
    /// この行が使う観測の`|y - level|`の最大（標準誤差の丸め誤差の尺度）。
    pub(super) y_spread: f64,
    /// 分散に使う観測のクラスター（`Cluster`以外は`None`）。
    pub(super) clusters: Option<RowClusters>,
}

/// 1つの行が使う観測のクラスター。
#[derive(Debug)]
pub(super) struct RowClusters {
    /// 分散に使う観測の、窓の中の位置。
    pub(super) members: Vec<usize>,
    /// `members`の順の、クラスターのコード（この行が使う観測に現れるクラスターだけを詰めた番号）。
    pub(super) groups: GroupCodes,
}

/// 閾値の片側の値 = 基準の値 + 基準からの偏差の当てはめ。当てはめる列は偏差で持つ（水準の大きい
/// `y`でも桁落ちせず、一定の列の偏差は厳密に0になる）。
#[derive(Debug)]
pub(super) struct Outcome {
    /// 引いた基準の値。
    pub(super) level: f64,
    /// 基準からの偏差（窓の並び）。
    pub(super) deviations: Vec<f64>,
}

impl Outcome {
    /// `values`（窓の並び）から、`base`番目の値を引く。窓が空なら何もしない。
    pub(super) fn new(values: impl IntoIterator<Item = f64>, base: usize) -> Self {
        let mut deviations: Vec<f64> = values.into_iter().collect();
        let level = deviations.get(base).copied().unwrap_or(0.0);
        for v in &mut deviations {
            *v -= level;
        }
        Self { level, deviations }
    }
}

/// 比`Y / T`を`(y0, t0)`の周りで線形化した結果変数`z = (y - (y0 / t0) t) / t0`。`z`の段差の分散と
/// 偏りが、比の漸近分散と偏りになる。当てはめは線形なので、`z`の残差は`y`と`t`の残差を同じ係数で
/// 組み合わせたものになる。
#[derive(Debug, Clone, Copy)]
pub(super) struct Linearization {
    /// `y0 / t0`。
    pub(super) ratio: f64,
    /// `t0`。
    pub(super) denominator: f64,
}

impl Linearization {
    /// `y`と`t`の偏差か残差を`z`のものにする。
    pub(super) fn apply(self, y: &[f64], treatment: &[f64]) -> Vec<f64> {
        y.iter()
            .zip(treatment)
            .map(|(y, t)| (y - self.ratio * t) / self.denominator)
            .collect()
    }

    /// `z`の偏差。基準の値は段差と残差のどちらにも入らないので持たない（0）。
    pub(super) fn outcome(self, y: &Outcome, treatment: &Outcome) -> Outcome {
        Outcome {
            level: 0.0,
            deviations: self.apply(&y.deviations, &treatment.deviations),
        }
    }

    /// `z`の丸め誤差の尺度。`y`と`ratio t`が打ち消し合うと`z`の大きさは丸め誤差になるので、
    /// 打ち消す前の大きさを使う。`ratio`の丸め誤差は`1 / denominator`倍に増幅されるので、分母が
    /// 1より小さければもう一度割る。
    pub(super) fn spread(
        self,
        y: &Outcome,
        treatment: &Outcome,
        used: impl Fn(usize) -> bool,
    ) -> f64 {
        let amplification = self.denominator.abs() * self.denominator.abs().min(1.0);
        (0..y.deviations.len())
            .filter(|&i| used(i))
            .fold(0.0, |max, i| {
                let size = y.deviations[i].abs() + (self.ratio * treatment.deviations[i]).abs();
                f64::max(max, size / amplification)
            })
    }
}

/// 片側の当てはめ。
#[derive(Debug)]
pub(super) struct SideFit {
    /// 当てはめの前に引いた値。
    pub(super) level: f64,
    pub(super) conventional: SideRow,
    pub(super) robust: SideRow,
}

/// 重み付きの多項式の当てはめ。結果変数は[`PolynomialFit::coefficients`]で与える。
pub(super) struct PolynomialFit {
    design: OrthonormalDesign,
    /// 重みが正の観測の、窓の中の位置。
    members: Vec<usize>,
    sqrt_weights: Vec<f64>,
}

impl PolynomialFit {
    /// 重みが正の観測に`degree`次の多項式を当てはめる。異なる値の数は呼び出し側が先に確かめている
    /// こと。`None`は、値がほぼ重なって当てはめられない（条件数の上限も課す）。
    pub(super) fn new(scaled: &[f64], weights: &[f64], degree: usize) -> Option<Self> {
        Self::decompose(scaled, weights, degree, true)
    }

    /// 帯域幅の選択の途中の当てはめ。条件数の上限は課さず、ランク落ちだけを調べる。外れ値のある
    /// `running`の全体の当てはめは条件数が上限を超えるが、QRの解は精度を保つ。
    pub(super) fn preliminary(scaled: &[f64], weights: &[f64], degree: usize) -> Option<Self> {
        Self::decompose(scaled, weights, degree, false)
    }

    fn decompose(scaled: &[f64], weights: &[f64], degree: usize, guarded: bool) -> Option<Self> {
        let members: Vec<usize> = (0..scaled.len()).filter(|&i| weights[i] > 0.0).collect();
        let sqrt_weights: Vec<f64> = members.iter().map(|&i| weights[i].sqrt()).collect();
        let x = Mat::from_fn(members.len(), degree + 1, |r, c| {
            sqrt_weights[r] * scaled[members[r]].powi(c as i32)
        });
        let design = if guarded {
            OrthonormalDesign::new_checked(&x).ok()?
        } else {
            checked_col_piv_qr(&x).ok()?;
            OrthonormalDesign::new(&x).ok()?
        };
        Some(Self {
            design,
            members,
            sqrt_weights,
        })
    }

    /// 係数の数。
    fn n_params(&self) -> usize {
        self.design.r_factor().ncols()
    }

    /// `y`（窓の並び）を当てはめた、`v = 距離 / 帯域幅`の昇べきの係数。
    pub(super) fn coefficients(&self, y: &[f64]) -> Vec<f64> {
        let weighted = Mat::from_fn(self.members.len(), 1, |r, _| {
            self.sqrt_weights[r] * y[self.members[r]]
        });
        let solved = self
            .design
            .coefficients(&self.design.coordinates(&weighted));
        (0..self.n_params()).map(|c| *solved.get(c, 0)).collect()
    }

    /// `index`番目の係数の、`y`に対する重み（窓の並び。`len`は窓の観測数）。
    pub(super) fn influence(&self, index: usize, len: usize) -> Vec<f64> {
        // β_index = e' R⁻¹ Q' (√w y) なので、R' z = e を解けば重みは √w ∘ (Q z)。
        let transposed = self.design.r_factor().transpose();
        let unit = Mat::from_fn(
            self.n_params(),
            1,
            |r, _| {
                if r == index { 1.0 } else { 0.0 }
            },
        );
        let z = forward_substitute(transposed, &unit);
        let qz = self.design.q() * &z;
        let mut influence = vec![0.0; len];
        for (r, &i) in self.members.iter().enumerate() {
            influence[i] = self.sqrt_weights[r] * *qz.get(r, 0);
        }
        influence
    }

    fn leverage(&self, len: usize) -> Vec<f64> {
        let mut leverage = vec![0.0; len];
        for (&i, h) in self.members.iter().zip(self.design.row_leverages()) {
            leverage[i] = h;
        }
        leverage
    }
}

/// 昇べきの係数の多項式の値。
fn polynomial(coefficients: &[f64], v: f64) -> f64 {
    coefficients
        .iter()
        .rev()
        .fold(0.0, |value, &c| value * v + c)
}

/// 窓に、次数の当てはめに足りる観測と異なる値があるかを調べる。残差の自由度を残すため、
/// 観測は係数より1つ多く要る。
fn check_window(
    distance: &[f64],
    weights: &[f64],
    degree: usize,
    side: Side,
    option: &'static str,
) -> Result<(), CausalError> {
    let inside: Vec<f64> = distance
        .iter()
        .zip(weights)
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&d, _)| d)
        .collect();
    let n_params = degree + 1;
    if inside.len() < n_params + 1 {
        return Err(CausalError::WindowObservationsInsufficient {
            side: side.as_str(),
            option,
            n_obs: inside.len(),
            min_obs: n_params + 1,
        });
    }
    // `distance`は`running`の昇順なので、同じ値は隣り合う。
    let n_unique = count_distinct(&inside);
    if n_unique < n_params {
        return Err(CausalError::WindowDistinctValuesInsufficient {
            side: side.as_str(),
            option,
            n_unique,
            min_unique: n_params,
        });
    }
    Ok(())
}

/// 残差が丸め誤差の範囲で全て0か。`used`の観測の残差平方和を、`y`の総平方和と比べる。
fn is_perfect(residuals: &[f64], y: &[f64], used: &[bool], n_params: usize) -> bool {
    let (y_used, e_used): (Vec<f64>, Vec<f64>) = (0..y.len())
        .filter(|&i| used[i])
        .map(|i| (y[i], residuals[i]))
        .unzip();
    let ssr = e_used.iter().map(|e| e * e).sum();
    is_perfect_fit(ssr, total_sum_of_squares(&y_used, None, true), n_params)
}

/// `y`の線形結合の重み`influence`を持つ量について、分散に要るものを集める。残差は`fit`のもの
/// （`nn`を渡せばその残差）で、`used`の観測だけが持つ。`clusters`は、全体のクラスターと、窓の
/// 観測の入力の行番号。
pub(super) fn build_row(
    fit: &PolynomialFit,
    scaled: &[f64],
    y: &[f64],
    nn: Option<&[f64]>,
    influence: Vec<f64>,
    used: &[bool],
    clusters: Option<(&GroupCodes, &[usize])>,
) -> SideRow {
    let len = y.len();
    let (residuals, leverage) = match nn {
        Some(residuals) => (residuals.to_vec(), vec![0.0; len]),
        None => {
            let coefficients = fit.coefficients(y);
            (
                (0..len)
                    .map(|i| y[i] - polynomial(&coefficients, scaled[i]))
                    .collect(),
                fit.leverage(len),
            )
        }
    };
    let residuals: Vec<f64> = residuals
        .into_iter()
        .zip(used)
        .map(|(e, &u)| if u { e } else { 0.0 })
        .collect();
    let n_params = fit.n_params();
    let clusters = clusters.map(|(groups, rows)| {
        let members: Vec<usize> = (0..len).filter(|&i| used[i]).collect();
        let groups = groups.compact_rows(members.iter().map(|&i| rows[i]));
        RowClusters { members, groups }
    });
    SideRow {
        intercept: influence.iter().zip(y).map(|(w, v)| w * v).sum(),
        perfect_fit: is_perfect(&residuals, y, used, n_params),
        n_used: used.iter().filter(|&&u| u).count(),
        y_spread: (0..len)
            .filter(|&i| used[i])
            .fold(0.0, |max, i| f64::max(max, y[i].abs())),
        influence,
        residuals,
        leverage,
        n_params,
        clusters,
    }
}

/// 行のクラスターが、当てはめの係数の数より多いことを調べる（観測と同じく、係数より1つ多く
/// 要る）。係数の数以下では、係数の共分散行列が特異になり、標準誤差が大きく過小になりうる。
fn check_clusters(row: &SideRow, side: Side, option: &'static str) -> Result<(), CausalError> {
    match &row.clusters {
        Some(clusters) if clusters.groups.n_groups() <= row.n_params => {
            Err(CausalError::WindowClusterCountTooSmall {
                side: side.as_str(),
                option,
                n_clusters: clusters.groups.n_groups(),
                min_clusters: row.n_params + 1,
            })
        }
        _ => Ok(()),
    }
}

/// 片側の窓と重み。結果変数に依らない部分。
pub(super) struct SideDesign {
    /// 窓（`h`か`b`の重みが正）の観測の、[`SideData`]の中の位置。
    pub(super) window: Vec<usize>,
    /// 閾値に最も近い観測の、窓の中の位置（どちらの窓にも入る）。
    pub(super) base: usize,
    /// 窓の観測の入力の行番号。
    pub(super) rows: Vec<usize>,
    /// `h`の重みが正の観測の数。
    pub(super) n_effective: usize,
    running: Vec<f64>,
    scaled_h: Vec<f64>,
    scaled_b: Vec<f64>,
    in_main: Vec<bool>,
    main: PolynomialFit,
    pilot: PolynomialFit,
    conventional_influence: Vec<f64>,
    robust_influence: Vec<f64>,
}

impl SideDesign {
    /// 片側の窓を作り、当てはめの行列を分解する。
    pub(super) fn new(
        data: &SideData,
        side: Side,
        cutoff: f64,
        bandwidths: Bandwidths,
        order: PolynomialOrder,
        kernel: Kernel,
    ) -> Result<Self, CausalError> {
        let (h, b) = (bandwidths.bandwidth(), bandwidths.bias_bandwidth());
        let (p, q) = (order.degree(), order.degree() + 1);

        // 窓（どちらかの重みが正）の観測。
        let window: Vec<usize> = (0..data.y.len())
            .filter(|&i| {
                let d = data.running[i] - cutoff;
                kernel.weight(d, h) > 0.0 || kernel.weight(d, b) > 0.0
            })
            .collect();
        let running: Vec<f64> = window.iter().map(|&i| data.running[i]).collect();
        let distance: Vec<f64> = running.iter().map(|x| x - cutoff).collect();
        let weights_h: Vec<f64> = distance.iter().map(|&d| kernel.weight(d, h)).collect();
        let weights_b: Vec<f64> = distance.iter().map(|&d| kernel.weight(d, b)).collect();
        check_window(&distance, &weights_h, p, side, "bandwidth")?;
        check_window(&distance, &weights_b, q, side, "bias_bandwidth")?;

        // 基準は閾値に最も近い観測。遠い観測を基準にすると、`h`の窓の外の値が`conventional`の行の
        // 丸め誤差を変える。
        let base = (0..window.len())
            .min_by(|&a, &b| distance[a].abs().total_cmp(&distance[b].abs()))
            .unwrap_or(0);
        let scaled_h: Vec<f64> = distance.iter().map(|d| d / h).collect();
        let scaled_b: Vec<f64> = distance.iter().map(|d| d / b).collect();
        let nearly_tied = |option| CausalError::WindowValuesNearlyTied {
            side: side.as_str(),
            option,
        };
        let main =
            PolynomialFit::new(&scaled_h, &weights_h, p).ok_or_else(|| nearly_tied("bandwidth"))?;
        let pilot = PolynomialFit::new(&scaled_b, &weights_b, q)
            .ok_or_else(|| nearly_tied("bias_bandwidth"))?;

        let len = window.len();
        let conventional_influence = main.influence(0, len);
        // 次数p+1の項が切片に混じる割合。`b`の尺度の係数に掛けるので、距離も`b`で割る。
        let bias_loading: f64 = conventional_influence
            .iter()
            .zip(&scaled_b)
            .map(|(l, v)| l * v.powi(q as i32))
            .sum();
        let robust_influence: Vec<f64> = conventional_influence
            .iter()
            .zip(pilot.influence(q, len))
            .map(|(l, m)| l - bias_loading * m)
            .collect();

        let in_main: Vec<bool> = weights_h.iter().map(|&w| w > 0.0).collect();
        Ok(Self {
            rows: window.iter().map(|&i| data.rows[i]).collect(),
            window,
            base,
            n_effective: in_main.iter().filter(|&&u| u).count(),
            running,
            scaled_h,
            scaled_b,
            in_main,
            main,
            pilot,
            conventional_influence,
            robust_influence,
        })
    }

    /// [`SideData`]の並びの列`values`から窓の観測を取り、閾値に最も近い観測の値からの偏差にする。
    pub(super) fn outcome(&self, values: &[f64]) -> Outcome {
        Outcome::new(self.window.iter().map(|&i| values[i]), self.base)
    }

    /// `outcome`を当てはめる。
    pub(super) fn fit(&self, outcome: &Outcome, cov_type: &CovType) -> SideFit {
        let y = &outcome.deviations;
        let nn = matches!(cov_type, CovType::Nn).then(|| nn_residuals(&self.running, y));
        let clusters = cov_type
            .cluster_groups()
            .map(|groups| (groups, self.rows.as_slice()));
        let all = vec![true; y.len()];
        let conventional = build_row(
            &self.main,
            &self.scaled_h,
            y,
            nn.as_deref(),
            self.conventional_influence.clone(),
            &self.in_main,
            clusters,
        );
        let robust = build_row(
            &self.pilot,
            &self.scaled_b,
            y,
            nn.as_deref(),
            self.robust_influence.clone(),
            &all,
            clusters,
        );
        SideFit {
            level: outcome.level,
            conventional,
            robust,
        }
    }

    /// `y`と`treatment`を線形化した値を当てはめる。
    pub(super) fn fit_linearized(
        &self,
        linearization: Linearization,
        y: &Outcome,
        treatment: &Outcome,
        cov_type: &CovType,
    ) -> SideFit {
        let mut fit = self.fit(&linearization.outcome(y, treatment), cov_type);
        fit.conventional.y_spread = linearization.spread(y, treatment, |i| self.in_main[i]);
        fit.robust.y_spread = linearization.spread(y, treatment, |_| true);
        fit
    }
}

/// 両方の行のクラスターが足りることを調べる。クラスターの数は結果変数に依らないので、1つの
/// 当てはめで分かる。
pub(super) fn check_side_clusters(
    fit: &SideFit,
    side: Side,
    bandwidths: Bandwidths,
) -> Result<(), CausalError> {
    check_clusters(&fit.conventional, side, "bandwidth")?;
    // ロバスト行の窓は2つの窓の和なので、広いほうの幅を案内する。
    let wider = if bandwidths.bias_bandwidth() >= bandwidths.bandwidth() {
        "bias_bandwidth"
    } else {
        "bandwidth"
    };
    check_clusters(&fit.robust, side, wider)
}
