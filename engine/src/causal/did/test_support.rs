//! DIDのテストで共有するフィクスチャ。

use super::input::{DidColumnNames, DidInput};
use crate::shared::group_codes::GroupCodes;

/// 個体×時点の縦持ちの列。
#[derive(Debug, Clone)]
pub(super) struct Columns {
    pub(super) y: Vec<f64>,
    pub(super) treated: Vec<f64>,
    pub(super) treatment_time: Vec<Option<i64>>,
    pub(super) entity: Vec<String>,
    pub(super) time: Vec<i64>,
}

impl Columns {
    /// 個体ごとの処置時点`treatment`（対照は`None`）と`outcomes[個体][時点]`から作る。
    pub(super) fn balanced(
        times: &[i64],
        treatment: &[Option<i64>],
        outcomes: &[Vec<f64>],
    ) -> Self {
        let mut columns = Self {
            y: Vec::new(),
            treated: Vec::new(),
            treatment_time: Vec::new(),
            entity: Vec::new(),
            time: Vec::new(),
        };
        for (unit, (g, ys)) in treatment.iter().zip(outcomes).enumerate() {
            for (&t, &y) in times.iter().zip(ys) {
                columns.y.push(y);
                columns.treated.push(if g.is_some() { 1.0 } else { 0.0 });
                columns.treatment_time.push(*g);
                // ゼロ埋めして、個体のコードの順を`unit`の順にする。
                columns.entity.push(format!("{unit:04}"));
                columns.time.push(t);
            }
        }
        columns
    }

    pub(super) fn input(&self) -> Result<DidInput, crate::causal::common::CausalError> {
        DidInput::new(
            &self.y,
            &self.treated,
            &self.treatment_time,
            GroupCodes::from_labels(&self.entity),
            &self.time,
            names(),
        )
    }
}

pub(super) fn names() -> DidColumnNames {
    DidColumnNames {
        y: "y".to_string(),
        treated: "treated".to_string(),
        treatment_time: "adopt".to_string(),
        entity: "id".to_string(),
        time: "year".to_string(),
    }
}

/// 18個体×6期の決定的なデータ。個体0-5は処置されず、6-11は時点3、12-17は時点5から処置。
pub(super) fn staggered() -> Columns {
    let times: Vec<i64> = (1..=6).collect();
    let treatment: Vec<Option<i64>> = (0..18)
        .map(|i| match i {
            0..6 => None,
            6..12 => Some(3),
            _ => Some(5),
        })
        .collect();
    let outcomes: Vec<Vec<f64>> = (0..18_i64)
        .map(|i| {
            times
                .iter()
                .map(|&t| {
                    let effect = match treatment[i as usize] {
                        Some(g) if t >= g => 2.0,
                        _ => 0.0,
                    };
                    ((i * 7 + t * 13 + i * t * 3) % 17) as f64 + effect
                })
                .collect()
        })
        .collect();
    Columns::balanced(&times, &treatment, &outcomes)
}

/// [`staggered`]の行ごとのクラスター（個体の番号を7で割った余り）。
pub(super) fn staggered_clusters() -> GroupCodes {
    let labels: Vec<String> = (0..18)
        .flat_map(|i| std::iter::repeat_n(format!("{}", i % 7), 6))
        .collect();
    GroupCodes::from_labels(&labels)
}
