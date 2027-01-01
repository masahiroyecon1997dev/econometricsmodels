//! `FeInput`（FEの入力データ）と、FEの固定効果方向・`cov_type`の型別名。

use crate::panel::common::{PanelCovType, PanelError, PanelInput};
use crate::shared::alternating_projections::{DEFAULT_MAX_SWEEPS, DEFAULT_TOLERANCE};
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;

/// FEの入力データ。`ReInput`と同じ型（[`PanelInput`]）で、コンパイラは区別しない。
pub type FeInput = PanelInput;

/// 交互射影（不均衡な2-wayと3次元以上）で固定効果を除くときの打ち切りの設定。バランスな2-wayと1-wayは閉形式で
/// 計算するので使わない（値の検査はどちらでも行う）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeAbsorption {
    /// 収束の許容度。1回の掃引で引く水準平均の絶対値の最大が、列の絶対値の最大のこの割合以下に
    /// なったら収束とする。正の有限値。
    pub tol: f64,
    /// 掃引（全グループの平均を1回ずつ引く操作）の上限回数。`1`から`10000`。
    pub max_iter: i64,
}

impl Default for FeAbsorption {
    fn default() -> Self {
        Self {
            tol: DEFAULT_TOLERANCE,
            // 掃引の既定の上限は、`max_iter`の許す最大（`MAX_ITER_LIMIT`）と同じ。
            max_iter: DEFAULT_MAX_SWEEPS as i64,
        }
    }
}

impl FeAbsorption {
    /// 値の範囲を検査する。
    ///
    /// # Errors
    /// `max_iter`が範囲外なら`PanelError::InvalidMaxIter`、次に`tol`が正の有限値でなければ
    /// `PanelError::InvalidTol`（Logit・Probit・Tobit・GMMと同じく`max_iter`が先）。
    pub(crate) fn validate(&self) -> Result<(), PanelError> {
        use crate::shared::validation::{MAX_ITER_LIMIT, MAX_ITER_MIN};
        if !(MAX_ITER_MIN..=MAX_ITER_LIMIT).contains(&self.max_iter) {
            return Err(PanelError::InvalidMaxIter {
                max_iter: self.max_iter,
            });
        }
        if !(self.tol.is_finite() && self.tol > 0.0) {
            return Err(PanelError::InvalidTol { tol: self.tol });
        }
        Ok(())
    }
}

/// FEの固定効果の方向。吸収する次元は`effects`の先頭から数える（`fe.rs`のモジュールdoc
/// 「`FeEstimator::fit`のパイプライン」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeEffects {
    /// 個体のみ（`fe-spec.md`3.1節）。入力に2つ目以降の次元があっても使わない。
    OneWay,
    /// 個体 + 時点（`fe-spec.md`1章）。入力の2つ目の次元が時間次元になる（無ければ
    /// `PanelError::TwoWayRequiresTime`）。3つ目以降の次元があっても使わない。
    TwoWay,
    /// 3つ以上の次元（`effects`の全ての列）。入力が3つ以上の次元を持つこと。バランスパネルでも
    /// 閉形式は使わず、交互射影で固定効果を除く。
    MultiWay,
}

impl FeEffects {
    /// この方向で固定効果が吸収する次元（`groups`は効果の各次元のコード、`effects`の順）。個体、2-wayなら
    /// 時点、`MultiWay`は全ての次元。`FeEstimator::fit`と`FeTwoSlsEstimator::fit`が最初に呼び、以降の
    /// 1-way/2-way/高次元の分岐は`self`ではなく戻り値の長さで区別する。
    ///
    /// # Errors
    /// 2-wayなのに2つ目の次元が無ければ`PanelError::TwoWayRequiresTime`、`MultiWay`なのに次元が3つ
    /// 未満なら`CommonError::Internal`（呼び出し側の実装誤り）。
    pub(crate) fn levels(self, groups: &[GroupCodes]) -> Result<Vec<&GroupCodes>, PanelError> {
        match self {
            Self::OneWay => Ok(groups.iter().take(1).collect()),
            Self::TwoWay if groups.len() >= 2 => Ok(groups.iter().take(2).collect()),
            Self::TwoWay => Err(PanelError::TwoWayRequiresTime),
            Self::MultiWay if groups.len() >= 3 => Ok(groups.iter().collect()),
            Self::MultiWay => Err(CommonError::internal(
                "multi-way effects need at least three dimensions",
            )
            .into()),
        }
    }
}

/// FEが対応する`cov_type`。[`PanelCovType`]の別名（`fe.rs`のモジュールdoc「`cov_type`対応」参照）。
pub type FeCovType = PanelCovType;
