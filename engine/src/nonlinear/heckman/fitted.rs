//! `HeckmanFitted`（係数・共分散と、予測に必要な状態）。

use faer::Mat;

use crate::nonlinear::probit::ProbitFitted;

/// 推定済みのHeckmanモデルのうち、予測に必要な状態。
#[derive(Debug)]
pub struct HeckmanFitted {
    /// 選択式（1段目のProbit）。全行の`z`・`selected`と`γ̂`・`V_γ`を持つ。この`V_γ`は`cov_type`に
    /// 依らず観測情報行列の逆行列なので、`γ̂`の標準誤差には使わず、`cov_params`の`γ`のブロックを使う
    pub(super) selection: ProbitFitted,
    /// アウトカム式の説明変数（全行。切片の列は含まない）
    pub(super) x_columns: Vec<Vec<Option<f64>>>,
    /// アウトカム式の係数名（切片ありなら先頭が"const"）
    pub(super) outcome_param_names: Vec<String>,
    /// 係数`[β, γ, β_λ]`
    pub(super) params: Vec<f64>,
    /// `params`と同じ並びの分散共分散行列
    pub(super) cov_params: Mat<f64>,
    /// 両方の式に切片があるか
    pub(super) include_intercept: bool,
}

impl HeckmanFitted {
    pub fn selection(&self) -> &ProbitFitted {
        &self.selection
    }

    pub fn x_columns(&self) -> &[Vec<Option<f64>>] {
        &self.x_columns
    }

    pub fn outcome_param_names(&self) -> &[String] {
        &self.outcome_param_names
    }

    pub fn selection_param_names(&self) -> &[String] {
        self.selection.input().param_names()
    }

    pub fn params(&self) -> &[f64] {
        &self.params
    }

    pub fn cov_params(&self) -> &Mat<f64> {
        &self.cov_params
    }

    pub fn include_intercept(&self) -> bool {
        self.include_intercept
    }
}
