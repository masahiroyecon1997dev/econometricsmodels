//! FE-2SLSの過剰識別検定（`cov_type`に追従する）。
//!
//! `cov_type=Classical`はSargan検定（`sargan.rs`）。`Hc1`〜`Hc3`・`Cluster`は、構造残差から対応する
//! 重み`S`を作り、その`S`でGMMを再推定した解のHansen J（`shared/gmm_overid.rs`。IVの2SLSと共有する）。
//! 重みは固定効果つきGMMの`FeWeightType`（`FeWeightType::for_cov_type`。`c_stat`と同じ対応）で、
//! 吸収した効果の補正の倍率も同じ（`FeWeightType::s_scale`）。このため同じ重みの2段階の固定効果つきGMMの
//! Hansen Jと一致する。`Dk`は重みの型が無いので検定しない（`None`）。定義と理由は
//! `docs/spec/fe-iv-spec.md`3.4節。

use faer::Mat;

use super::sargan::fe_sargan_test;
use crate::panel::common::PanelError;
use crate::panel::fe::FeCovType;
use crate::panel::fe_iv::common::FirstStageWithin;
use crate::panel::fe_iv::gmm::FeWeightType;
use crate::shared::error::CommonError;
use crate::shared::gmm_overid::{ReweightedHansenJ, reweighted_hansen_j};
use crate::shared::gmm_weight::WeightType;
use crate::shared::overid_kind::OverIdKind;

/// 過剰識別検定の統計量。`df`はχ²分布の自由度。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct FeOverIdTest {
    pub(super) kind: OverIdKind,
    pub(super) statistic: f64,
    pub(super) p_value: f64,
    pub(super) df: usize,
}

/// [`fe_overid_test`]の入力。
pub(super) struct FeOverIdInput<'a> {
    pub(super) cov_type: &'a FeCovType,
    /// 第一段階のwithin変換済みの行列（`x = Z̃ = [x̃_exog, z̃]`、`y_endog = x̃_endog`）。内生変数が
    /// 無ければ`None`。弱操作変数診断が後で使うので借りる（`Z̃`を複製しない）。
    pub(super) first_stage: Option<&'a FirstStageWithin>,
    pub(super) k_exog: usize,
    pub(super) k_instruments: usize,
    /// 構造残差`ỹ − X̃β̂`（n×1）。
    pub(super) residuals: &'a Mat<f64>,
    /// 構造残差の二乗和。
    pub(super) ssr: f64,
    /// 吸収した効果の数。
    pub(super) neffects: usize,
}

/// `cov_type`に追従する過剰識別検定。自由度は`len(instruments) − len(x_endog)`
/// （呼び出し側が`len(instruments) >= len(x_endog)`を検証済み）。次の場合は`None`:
/// - 丁度識別、または内生変数が無い（IV本体は内生変数が無くても検定するが、固定効果つきの2SLSは
///   第一段階が無い構成を対象にしない）。
/// - `cov_type=Dk`。
/// - `cov_type=Cluster`でクラスター数`G`が全操作変数の数`l = k_exog + k_instruments`より少ない。
/// - `Hc1`〜`Hc3`・`Cluster`で、重み・再推定が数値的にほぼ特異（`reweighted_hansen_j`）。
///
/// # Errors
/// 上の`None`にする条件以外の失敗（到達不能な内部の不整合）。
pub(super) fn fe_overid_test(
    input: &FeOverIdInput<'_>,
) -> Result<Option<FeOverIdTest>, PanelError> {
    let FeOverIdInput {
        cov_type,
        first_stage,
        k_exog,
        k_instruments,
        residuals,
        ssr,
        neffects,
    } = *input;
    let Some(first_stage) = first_stage else {
        return Ok(None);
    };
    let k_endog = first_stage.y_endog.ncols();
    if k_instruments <= k_endog || matches!(cov_type, FeCovType::Dk { .. }) {
        return Ok(None);
    }
    let df = k_instruments - k_endog;
    let n = residuals.nrows();
    // `Z̃ = [x̃_exog, z̃]`は第一段階の設計行列。
    let z = &first_stage.x;

    if matches!(cov_type, FeCovType::Classical) {
        return Ok(Some(fe_sargan_test(z, residuals, ssr, neffects, df)?));
    }

    // `cluster`の`groups`は、`cov_type`の要件の検査（`check_cov_requirements`）が必須にしている。
    // コードの複製は行ごとの整数1個分。
    let weight = FeWeightType::for_cov_type(cov_type.clone()).ok_or_else(|| {
        CommonError::internal("the overidentification test has no weight for this covariance")
    })?;
    // 共有の核は重みの種類だけを見て、クラスターのグループは別の引数で受け取る。
    let (weight_type, cluster) = match &weight {
        FeWeightType::Classical => {
            return Err(CommonError::internal(
                "the classical covariance has no robust overidentification test",
            )
            .into());
        }
        FeWeightType::Robust => (WeightType::Robust, None),
        FeWeightType::Cluster { groups } => (WeightType::Cluster { groups: None }, Some(groups)),
    };
    // `X̃ = [x̃_exog, x̃_endog]`。被説明変数には構造残差を渡す（`J`は同じ。`ỹ`を作り直さない）。
    let x = || {
        Mat::from_fn(n, k_exog + k_endog, |i, j| {
            if j < k_exog {
                *z.get(i, j)
            } else {
                *first_stage.y_endog.get(i, j - k_exog)
            }
        })
    };
    let test = reweighted_hansen_j(
        z,
        x,
        &ReweightedHansenJ {
            weight_type: &weight_type,
            cluster,
            hac: None,
            y: residuals,
            residuals,
            s_scale: weight.s_scale(n, neffects),
            df,
        },
    )?;
    Ok(test.map(|test| FeOverIdTest {
        kind: OverIdKind::HansenJ,
        statistic: test.statistic,
        p_value: test.p_value,
        df,
    }))
}
