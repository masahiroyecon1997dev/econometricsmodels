//! DIDの推定の指定（対照群・共分散の種類）。

use crate::shared::group_codes::GroupCodes;

/// 対照群の取り方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlGroup {
    /// データの期間中に処置されない単位（個体。反復クロスセクションは行）。
    NeverTreated,
    /// 比較する2期の両方で未処置（予期の期間にも入っていない）の、群`g`以外の単位。
    /// 処置されない単位を含む。
    NotYetTreated,
}

/// 標準誤差の種類。どちらも影響関数から計算し、小標本の補正はしない。
#[derive(Debug, Clone, PartialEq)]
pub enum CovType {
    /// 抽出の単位（パネルは個体、反復クロスセクションは行）を独立とみなす。
    Robust,
    /// クラスターを独立とみなす。`groups`は行ごとのコードで、パネルでは個体内で
    /// 一定であること。
    /// `column`はエラーに載せる列名。
    Cluster {
        groups: Option<GroupCodes>,
        column: String,
    },
}
