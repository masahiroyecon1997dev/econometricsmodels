//! RDDの指定（カーネル・次数・分散・処置される側・帯域幅）。

use crate::causal::common::CausalError;
use crate::shared::group_codes::GroupCodes;

/// カーネル。`u = (x - c) / h`に対する重み。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `1 - |u|`（`|u| < 1`）。
    Triangular,
    /// `1 - u²`（`|u| < 1`）。定数倍は推定値にも標準誤差にも影響しない。
    Epanechnikov,
    /// `|u| <= 1`で1。
    Uniform,
}

impl Kernel {
    /// 中心からの距離が`distance`の観測の、帯域幅`bandwidth`での重み。窓の外は0。
    pub(super) fn weight(self, distance: f64, bandwidth: f64) -> f64 {
        let u = distance.abs() / bandwidth;
        match self {
            Self::Triangular => (1.0 - u).max(0.0),
            Self::Epanechnikov => (1.0 - u * u).max(0.0),
            // 割り算の丸めで境界の観測が外れないよう、距離そのもので比べる。
            Self::Uniform if distance.abs() <= bandwidth => 1.0,
            Self::Uniform => 0.0,
        }
    }
}

/// 局所多項式の次数。バイアス補正はこれより1次高い当てはめを使う。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolynomialOrder {
    /// 局所線形。
    Linear,
    /// 局所2次。
    Quadratic,
}

impl PolynomialOrder {
    /// 次数。
    pub fn degree(self) -> usize {
        match self {
            Self::Linear => 1,
            Self::Quadratic => 2,
        }
    }
}

/// 分散の推定量。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CovType {
    /// 最近傍法（近傍の数は[`NN_MATCHES`]）。
    Nn,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    /// クラスターロバスト（CR1）。片側ごと・行ごとに、その行が使う窓の観測だけでクラスターを数え、
    /// `G/(G-1) * (n-1)/(n-k)`で補正する。閾値をまたぐクラスターも、左右は独立に扱う。
    Cluster {
        /// 行ごとのクラスターのコード（入力の行と対応する長さ`n`）。`None`は
        /// `CommonError::MissingClusterColumn`になる。
        groups: Option<GroupCodes>,
    },
}

impl CovType {
    /// `Cluster`のグループ（それ以外、または`groups=None`は`None`）。
    pub(super) fn cluster_groups(&self) -> Option<&GroupCodes> {
        match self {
            Self::Cluster { groups } => groups.as_ref(),
            _ => None,
        }
    }
}

/// `CovType::Nn`の近傍の数（同じ距離の観測があれば、これより多くなる）。
pub const NN_MATCHES: usize = 3;

/// 処置される側。閾値ちょうどの値は処置される側に含める。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreatedSide {
    /// `running >= cutoff`。
    Above,
    /// `running <= cutoff`。
    Below,
}

/// 閾値の左（下）か右（上）か。`TreatedSide`で入れ替えない。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// エラーと結果のキーに使う名前。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// 左右それぞれの値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BySide<T> {
    pub left: T,
    pub right: T,
}

/// 2つの帯域幅（指定した値か、自動選択の値）。どちらも正の有限の値。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bandwidths {
    bandwidth: f64,
    bias_bandwidth: f64,
}

impl Bandwidths {
    /// 自動選択が求めた値（正の有限の値であることは呼び出し側が確かめる）。
    pub(super) fn selected(bandwidth: f64, bias_bandwidth: f64) -> Self {
        Self {
            bandwidth,
            bias_bandwidth,
        }
    }

    /// 利用者の指定から作る。両方とも`None`なら`None`（自動選択）。
    ///
    /// # Errors
    /// 片方だけの指定、または正の有限でない値。
    pub fn from_options(
        bandwidth: Option<f64>,
        bias_bandwidth: Option<f64>,
    ) -> Result<Option<Self>, CausalError> {
        let (bandwidth, bias_bandwidth) = match (bandwidth, bias_bandwidth) {
            (None, None) => return Ok(None),
            (Some(h), Some(b)) => (h, b),
            (Some(_), None) => {
                return Err(CausalError::BandwidthPairIncomplete {
                    given: "bandwidth",
                    missing: "bias_bandwidth",
                });
            }
            (None, Some(_)) => {
                return Err(CausalError::BandwidthPairIncomplete {
                    given: "bias_bandwidth",
                    missing: "bandwidth",
                });
            }
        };
        for (option, value) in [("bandwidth", bandwidth), ("bias_bandwidth", bias_bandwidth)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(CausalError::BandwidthNotPositiveFinite { option, value });
            }
        }
        Ok(Some(Self {
            bandwidth,
            bias_bandwidth,
        }))
    }

    /// 推定に使う幅（`h`）。
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    /// バイアスの推定に使う幅（`b`）。
    pub fn bias_bandwidth(&self) -> f64 {
        self.bias_bandwidth
    }
}

/// 帯域幅の決め方。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandwidthMethod {
    /// 利用者の指定。
    Manual,
    /// 左右で共通の、平均二乗誤差を最小にする自動選択（`mserd`）。
    Mserd,
}

impl BandwidthMethod {
    /// 結果に出す名前。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Mserd => "mserd",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_uniform_kernel_weights_an_observation_at_the_bandwidth() {
        assert_eq!(Kernel::Triangular.weight(0.4, 0.4), 0.0);
        assert_eq!(Kernel::Epanechnikov.weight(-0.4, 0.4), 0.0);
        assert_eq!(Kernel::Uniform.weight(-0.4, 0.4), 1.0);
        assert_eq!(Kernel::Uniform.weight(0.4000001, 0.4), 0.0);
        assert_eq!(Kernel::Triangular.weight(0.1, 0.4), 0.75);
        assert_eq!(Kernel::Epanechnikov.weight(0.2, 0.4), 0.75);
    }

    #[test]
    fn bandwidths_are_both_given_or_both_omitted() {
        assert_eq!(Bandwidths::from_options(None, None), Ok(None));
        let both = Bandwidths::from_options(Some(1.0), Some(2.0))
            .unwrap()
            .unwrap();
        assert_eq!((both.bandwidth(), both.bias_bandwidth()), (1.0, 2.0));
        for (h, b, missing) in [
            (Some(1.0), None, "bias_bandwidth"),
            (None, Some(1.0), "bandwidth"),
        ] {
            assert!(matches!(
                Bandwidths::from_options(h, b),
                Err(CausalError::BandwidthPairIncomplete { missing: m, .. }) if m == missing
            ));
        }
    }

    #[test]
    fn a_bandwidth_that_is_not_positive_and_finite_is_rejected() {
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            for (h, b, option) in [(bad, 1.0, "bandwidth"), (1.0, bad, "bias_bandwidth")] {
                assert!(matches!(
                    Bandwidths::from_options(Some(h), Some(b)),
                    Err(CausalError::BandwidthNotPositiveFinite { option: o, .. }) if o == option
                ));
            }
        }
    }
}
