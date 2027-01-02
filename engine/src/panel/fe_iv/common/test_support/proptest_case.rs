//! FEIVの`fit`のproperty-basedテストが使う、ランダムなパネルとその変形
//! （`two_sls/fit/tests/proptests.rs`と`gmm/fit/tests/proptests.rs`が共有する）。

use faer::Mat;
use proptest::collection;
use proptest::prelude::*;

use super::super::input::{FeIvInput, RoleColumns};
use crate::panel::fe::{FeCovType, FeEffects};
use crate::shared::group_codes::GroupCodes;

const MAX_PERIODS: usize = 6;

/// 外生変数`x`・内生変数`d`・操作変数`z1`・`z2`を1つずつ持つパネル。1-way（アンバランスを含む）と
/// 2-way（バランス）を`effects`で切り替える。`d`は操作変数が強く効き、`y`の誤差と相関する。
#[derive(Debug, Clone)]
pub(in crate::panel::fe_iv) struct FeIvCase {
    pub(in crate::panel::fe_iv) effects: FeEffects,
    entity: Vec<usize>,
    time: Vec<usize>,
    pub(in crate::panel::fe_iv) y: Vec<f64>,
    pub(in crate::panel::fe_iv) x: Vec<f64>,
    pub(in crate::panel::fe_iv) d: Vec<f64>,
    pub(in crate::panel::fe_iv) z1: Vec<f64>,
    pub(in crate::panel::fe_iv) z2: Vec<f64>,
    /// 行の並べ替え用の乱数キー。
    keys: Vec<u64>,
    /// 個体・時点ごとの、`y`に足す定数。
    entity_shift: Vec<f64>,
    time_shift: Vec<f64>,
}

impl FeIvCase {
    pub(in crate::panel::fe_iv) fn input(&self) -> FeIvInput {
        let labels = |prefix: &str, codes: &[usize]| -> GroupCodes {
            let labels: Vec<String> = codes.iter().map(|c| format!("{prefix}{c}")).collect();
            GroupCodes::from_labels(&labels)
        };
        let mut dimensions = vec![labels("e", &self.entity)];
        if self.effects == FeEffects::TwoWay {
            dimensions.push(labels("t", &self.time));
        }
        let x_exog = vec![self.x.clone()];
        let x_endog = vec![self.d.clone()];
        let instruments = vec![self.z1.clone(), self.z2.clone()];
        FeIvInput::from_group_codes(
            &self.y,
            "y".to_string(),
            RoleColumns {
                names: vec!["x".to_string()],
                columns: &x_exog,
            },
            RoleColumns {
                names: vec!["d".to_string()],
                columns: &x_endog,
            },
            RoleColumns {
                names: vec!["z1".to_string(), "z2".to_string()],
                columns: &instruments,
            },
            dimensions,
        )
        .unwrap()
    }

    /// `y`に個体ごと（2-wayは時点ごとも）の定数を足す。
    pub(in crate::panel::fe_iv) fn with_fixed_effects_in_y(&self) -> Self {
        let mut case = self.clone();
        for (r, value) in case.y.iter_mut().enumerate() {
            *value += self.entity_shift[self.entity[r]];
            if self.effects == FeEffects::TwoWay {
                *value += self.time_shift[self.time[r]];
            }
        }
        case
    }

    /// 行を並べ替え、個体の番号を逆順に付け替える。
    pub(in crate::panel::fe_iv) fn permuted(&self) -> Self {
        let mut order: Vec<usize> = (0..self.y.len()).collect();
        order.sort_by_key(|&r| self.keys[r]);
        let pick = |column: &[f64]| -> Vec<f64> { order.iter().map(|&r| column[r]).collect() };
        let last_entity = self.entity_shift.len() - 1;
        Self {
            entity: order
                .iter()
                .map(|&r| last_entity - self.entity[r])
                .collect(),
            time: order.iter().map(|&r| self.time[r]).collect(),
            y: pick(&self.y),
            x: pick(&self.x),
            d: pick(&self.d),
            z1: pick(&self.z1),
            z2: pick(&self.z2),
            ..self.clone()
        }
    }

    /// `y`を`factor`倍する。
    pub(in crate::panel::fe_iv) fn with_scaled_y(&self, factor: f64) -> Self {
        let mut case = self.clone();
        case.y.iter_mut().for_each(|value| *value *= factor);
        case
    }
}

pub(in crate::panel::fe_iv) fn fe_iv_case_strategy() -> impl Strategy<Value = FeIvCase> {
    (any::<bool>(), 6..=8usize, 4..=MAX_PERIODS)
        .prop_flat_map(|(two_way, n_entities, n_periods)| {
            let sizes = if two_way {
                Just(vec![n_periods; n_entities]).boxed()
            } else {
                collection::vec(3..=MAX_PERIODS, n_entities).boxed()
            };
            (Just(two_way), sizes)
        })
        .prop_flat_map(|(two_way, sizes)| {
            let n: usize = sizes.iter().sum();
            let n_entities = sizes.len();
            let column = move |bound: f64| collection::vec(-bound..bound, n);
            (
                Just(two_way),
                Just(sizes),
                // `x`・`z1`・`z2`・`d`の誤差・`y`の誤差。
                (
                    column(10.0),
                    column(10.0),
                    column(10.0),
                    column(3.0),
                    column(3.0),
                ),
                collection::vec(any::<u64>(), n),
                collection::vec(-50.0f64..50.0, n_entities),
                collection::vec(-50.0f64..50.0, MAX_PERIODS),
            )
        })
        .prop_map(
            |(two_way, sizes, (x, z1, z2, v, e), keys, entity_shift, time_shift)| {
                let mut entity = Vec::new();
                let mut time = Vec::new();
                for (i, &size) in sizes.iter().enumerate() {
                    for t in 0..size {
                        entity.push(i);
                        time.push(t);
                    }
                }
                let d: Vec<f64> = (0..v.len()).map(|r| z1[r] + z2[r] + v[r]).collect();
                let y: Vec<f64> = (0..v.len())
                    .map(|r| x[r] + d[r] + 0.5 * v[r] + e[r])
                    .collect();
                FeIvCase {
                    effects: if two_way {
                        FeEffects::TwoWay
                    } else {
                        FeEffects::OneWay
                    },
                    entity,
                    time,
                    y,
                    x,
                    d,
                    z1,
                    z2,
                    keys,
                    entity_shift,
                    time_shift,
                }
            },
        )
}

/// `cov_type`の選択。`Cluster`の`groups`は推定を呼ぶ側のヘルパーが個体にする。
pub(in crate::panel::fe_iv) fn fe_iv_cov_strategy() -> impl Strategy<Value = FeCovType> {
    prop_oneof![
        Just(FeCovType::Classical),
        Just(FeCovType::Hc1),
        Just(FeCovType::Hc2),
        Just(FeCovType::Hc3),
        Just(FeCovType::Cluster { groups: None }),
    ]
}

/// 列ベクトル（k×1）の`factor`倍を`Vec`にする。
pub(in crate::panel::fe_iv) fn scaled(column: &Mat<f64>, factor: f64) -> Vec<f64> {
    (0..column.nrows())
        .map(|j| *column.get(j, 0) * factor)
        .collect()
}

/// 相対誤差`1e-6`（下限は絶対値1）で一致することを確かめる（`fe/fit/tests/proptests.rs`と同じ方針）。
pub(in crate::panel::fe_iv) fn assert_all_approx_eq(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (j, (a, e)) in actual.iter().zip(expected).enumerate() {
        let tol = 1e-6 * e.abs().max(1.0);
        assert!(
            (a - e).abs() <= tol,
            "{label}[{j}]: actual={a}, expected={e}"
        );
    }
}
