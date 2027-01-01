//! REの入力データ・個体効果の方向・`cov_type`の型別名。

use crate::panel::common::{PanelCovType, PanelEffects, PanelInput};

/// REの入力データ。`FeInput`と同じ型（[`PanelInput`]）で、コンパイラは区別しない。
/// REが使うのは効果の2次元目（時点）までで、3次元以上の入力は`fit()`が弾く。
pub type ReInput = PanelInput;

/// REの個体効果の方向。[`PanelEffects`]の別名。
pub type ReEffects = PanelEffects;

/// REの標準誤差計算方式。[`PanelCovType`]の別名。
pub type ReCovType = PanelCovType;
