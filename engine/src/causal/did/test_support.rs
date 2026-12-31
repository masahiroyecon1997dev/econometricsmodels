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

    /// 行の順を逆にする。
    pub(super) fn reverse(&mut self) {
        self.y.reverse();
        self.treated.reverse();
        self.treatment_time.reverse();
        self.entity.reverse();
        self.time.reverse();
    }

    /// `row`行目を取り除く。
    pub(super) fn remove(&mut self, row: usize) {
        self.y.remove(row);
        self.treated.remove(row);
        self.treatment_time.remove(row);
        self.entity.remove(row);
        self.time.remove(row);
    }

    /// 個体の列を使わず、行を抽出の単位にした入力。
    pub(super) fn cross_section(&self) -> Result<DidInput, crate::causal::common::CausalError> {
        DidInput::repeated_cross_section(
            &self.y,
            &self.treated,
            &self.treatment_time,
            &self.time,
            names(),
        )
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

/// [`staggered`]から`(個体 * 5 + 時点 * 3) % 11 == 0`の行を除いた不均衡なデータと、その行ごとの
/// クラスター（[`staggered_clusters`]と同じ割り当て）。
pub(super) fn unbalanced() -> (Columns, Vec<String>) {
    let mut columns = staggered();
    let mut clusters: Vec<String> = (0..18)
        .flat_map(|i| std::iter::repeat_n(format!("{}", i % 7), 6))
        .collect();
    for row in (0..108).rev() {
        let (unit, time) = (row / 6, row % 6 + 1);
        if (unit * 5 + time * 3) % 11 == 0 {
            columns.remove(row);
            clusters.remove(row);
        }
    }
    (columns, clusters)
}
