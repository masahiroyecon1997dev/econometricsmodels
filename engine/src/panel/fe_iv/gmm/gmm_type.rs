//! 固定効果つきGMMの推定方式（`FeGmmType`）と重みの種類（`FeWeightType`）。
//!
//! `iv::gmm`の`GmmType`・`WeightType`と同じ形だが、固定効果つきGMMが持たない重み（行単位の
//! Newey-West）を型で表せないようにしてある（行単位のNewey-Westは時点の順序を行ごとに渡せず
//! パネルに使えない。Driscoll-Kraay型の重みはミクロパネルで実用にならない）。クラスターの列は
//! 必須で、`Option`にしない。計算は`shared::gmm_iteration`の`GmmType`に直して行う。

use crate::panel::fe::FeCovType;
use crate::shared::gmm_iteration::GmmType;
use crate::shared::gmm_weight::WeightType;
use crate::shared::group_codes::GroupCodes;

/// 固定効果つきGMMの重み行列`S`（モーメント条件の分散共分散行列）の種類。
///
/// `cov_type`（標準誤差の報告方法）とは独立の概念で、点推定自体に影響する。
#[derive(Debug, Clone, PartialEq)]
pub enum FeWeightType {
    /// 等分散前提。`W ∝ (Z̃'Z̃)⁻¹`となり、2SLSと数値的に一致する。
    Classical,
    /// 不均一分散頑健。within変換した誤差は個体内で相関するので、小`T`では勧めない
    /// （`gmm.rs`のモジュールdoc「`Robust`重みの限界」）。
    Robust,
    /// クラスター頑健。`groups`は長さが観測数に等しい整数コード（個体など）。クラスター数は、過剰識別なら
    /// 操作変数の数`l`以上、丁度識別なら`l`より多く要る。
    Cluster { groups: GroupCodes },
}

/// 固定効果つきGMMの推定方式。矛盾した組み合わせ（1段階GMMに重み、など）を型で表現できない。
#[derive(Debug, Clone, PartialEq)]
pub enum FeGmmType {
    /// 1段階GMM。`W₀ = (Z̃'Z̃)⁻¹`のみで打ち切る（2SLSと同じ点推定）。
    OneStep,
    /// 2段階の効率的GMM。1段階目の残差から`weight`に応じた重み行列を構築して再推定する。
    TwoStep { weight: FeWeightType },
    /// 反復GMM。重み行列の再構築を、係数が`tol`で収束するか、初回推定を含めて`max_iter`回
    /// （3以上）に達するまで繰り返す。
    Iterated {
        weight: FeWeightType,
        max_iter: i64,
        tol: f64,
    },
    /// 連続更新GMM（CUE）。`J(β) = m(β)'S(β)⁻¹m(β)`を、2段階GMMの解を開始点に最小化する。`max_iter`は
    /// オプティマイザの反復の上限（3以上。`Iterated`と同じ範囲）、`tol`は収束判定の閾値
    /// （`shared::gmm_cue`のモジュールdoc）。`weight`は`Classical`・`Robust`・`Cluster`。
    Cue {
        weight: FeWeightType,
        max_iter: i64,
        tol: f64,
    },
}

impl FeWeightType {
    /// 重みの選択を持たない2SLSで、`cov_type`の系統に対応する重み（過剰識別検定と`c_stat`が使う。
    /// IVの2SLSと同じ規則）: `Classical`は`Classical`、`Hc1`〜`Hc3`は`Robust`（`S`にHC1・HC2・HC3の
    /// 補正は無い）、`Cluster`は同じクラスター。`Dk`は重みを持たないので`None`。`groups`の無い`Cluster`も
    /// `None`（`fit`が先に弾く）。`cov_type`を値で受け、`cluster`列のグループは移す。
    pub fn for_cov_type(cov_type: FeCovType) -> Option<Self> {
        match cov_type {
            FeCovType::Classical => Some(Self::Classical),
            FeCovType::Hc1 | FeCovType::Hc2 | FeCovType::Hc3 => Some(Self::Robust),
            FeCovType::Cluster { groups } => groups.map(|groups| Self::Cluster { groups }),
            FeCovType::Dk { .. } => None,
        }
    }

    /// Hansen J・C統計量が`S`に掛ける、吸収した効果の補正の倍率。`Classical`・`Robust`は
    /// `n/(n − neffects)`、`Cluster`は1（`gmm.rs`のモジュールdoc「`s_used`の尺度とHansen J」）。
    ///
    /// 呼び出し側は`n > neffects`を保証する（`prepare_within`が`n > k + neffects`を検査する）。
    pub(in crate::panel::fe_iv) fn s_scale(&self, n: usize, neffects: usize) -> f64 {
        debug_assert!(n > neffects);
        match self {
            Self::Classical | Self::Robust => n as f64 / (n - neffects) as f64,
            Self::Cluster { .. } => 1.0,
        }
    }

    /// 共有コアが受け取る`WeightType`に直す（クラスターのコードは複製する）。
    pub(super) fn to_weight_type(&self) -> WeightType {
        match self {
            Self::Classical => WeightType::Classical,
            Self::Robust => WeightType::Robust,
            Self::Cluster { groups } => WeightType::Cluster {
                groups: Some(groups.clone()),
            },
        }
    }
}

impl FeGmmType {
    /// 点推定に使った重みの[`FeWeightType::s_scale`]。`OneStep`の`S`は`Classical`と同じ`σ̂²Z̃'Z̃`。
    pub(super) fn s_scale(&self, n: usize, neffects: usize) -> f64 {
        match self {
            Self::OneStep => FeWeightType::Classical.s_scale(n, neffects),
            Self::TwoStep { weight } | Self::Iterated { weight, .. } | Self::Cue { weight, .. } => {
                weight.s_scale(n, neffects)
            }
        }
    }

    /// 共有の反復コアが受け取る`GmmType`に直す（クラスターのコードは複製する）。
    pub(super) fn to_gmm_type(&self) -> GmmType {
        match self {
            Self::OneStep => GmmType::OneStep,
            Self::TwoStep { weight } => GmmType::TwoStep {
                weight: weight.to_weight_type(),
            },
            Self::Iterated {
                weight,
                max_iter,
                tol,
            } => GmmType::Iterated {
                weight: weight.to_weight_type(),
                max_iter: *max_iter,
                tol: *tol,
            },
            Self::Cue {
                weight,
                max_iter,
                tol,
            } => GmmType::Cue {
                weight: weight.to_weight_type(),
                max_iter: *max_iter,
                tol: *tol,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::common::TimeKeys;
    use crate::shared::kernel::HacKernel;

    fn cluster() -> FeWeightType {
        let labels: Vec<String> = (0..6).map(|i| format!("g{}", i % 2)).collect();
        FeWeightType::Cluster {
            groups: GroupCodes::from_labels_without_keys(&labels),
        }
    }

    #[test]
    fn the_weight_of_a_covariance_type_follows_its_family() {
        let groups = GroupCodes::from_labels_without_keys(&["x", "y", "x", "y"].map(String::from));
        let weight = FeWeightType::for_cov_type;
        assert_eq!(weight(FeCovType::Classical), Some(FeWeightType::Classical));
        for hc in [FeCovType::Hc1, FeCovType::Hc2, FeCovType::Hc3] {
            assert_eq!(weight(hc), Some(FeWeightType::Robust));
        }
        assert_eq!(
            weight(FeCovType::Cluster {
                groups: Some(groups.clone())
            }),
            Some(FeWeightType::Cluster { groups })
        );
        assert_eq!(weight(FeCovType::Cluster { groups: None }), None);
        let dk = FeCovType::Dk {
            kernel: HacKernel::Bartlett,
            bandwidth: None,
            time: TimeKeys::lexicographic(vec!["1".to_string()]),
        };
        assert_eq!(weight(dk), None);
    }

    /// 各方式・各重みが、同じ内容の共有側の`GmmType`・`WeightType`に写る。
    #[test]
    fn conversion_preserves_the_type_and_its_settings() {
        assert_eq!(FeGmmType::OneStep.to_gmm_type(), GmmType::OneStep);
        for (fe, shared) in [
            (FeWeightType::Classical, WeightType::Classical),
            (FeWeightType::Robust, WeightType::Robust),
        ] {
            assert_eq!(
                FeGmmType::TwoStep { weight: fe.clone() }.to_gmm_type(),
                GmmType::TwoStep {
                    weight: shared.clone()
                }
            );
            assert_eq!(
                FeGmmType::Iterated {
                    weight: fe.clone(),
                    max_iter: 7,
                    tol: 1e-5
                }
                .to_gmm_type(),
                GmmType::Iterated {
                    weight: shared.clone(),
                    max_iter: 7,
                    tol: 1e-5
                }
            );
            assert_eq!(
                FeGmmType::Cue {
                    weight: fe,
                    max_iter: 9,
                    tol: 1e-4
                }
                .to_gmm_type(),
                GmmType::Cue {
                    weight: shared,
                    max_iter: 9,
                    tol: 1e-4
                }
            );
        }
        let FeWeightType::Cluster { groups } = cluster() else {
            unreachable!("`cluster()` returns the cluster weight");
        };
        assert_eq!(
            FeGmmType::TwoStep { weight: cluster() }.to_gmm_type(),
            GmmType::TwoStep {
                weight: WeightType::Cluster {
                    groups: Some(groups)
                }
            }
        );
    }
}
