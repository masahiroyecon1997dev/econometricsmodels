//! 過剰識別検定の種類（`overid_statistic`がどの検定の値か）。
//!
//! 種類は推定量・`cov_type`・重みで決まり、統計量を計算する分岐（`Classical`はSargan、それ以外は
//! Hansen J）と同じ場所で決める。GMMは古典重みや1段階で値がSarganと一致しても、式はHansen Jなので
//! 常に`HansenJ`。統計量が`None`のときは種類も`None`（呼び出し側が`Option`の組で持つ）。

/// 過剰識別検定の種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverIdKind {
    /// 等分散を前提にしたSargan検定。
    Sargan,
    /// 重み行列つきのHansen J検定。
    HansenJ,
}

impl OverIdKind {
    /// 公開APIの文字列（`"sargan"`・`"hansen_j"`）。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sargan => "sargan",
            Self::HansenJ => "hansen_j",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_str_is_the_public_vocabulary() {
        assert_eq!(OverIdKind::Sargan.as_str(), "sargan");
        assert_eq!(OverIdKind::HansenJ.as_str(), "hansen_j");
    }
}
