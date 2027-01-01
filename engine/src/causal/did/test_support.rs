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
                // ゼロ埋めして、個体のコードの順を`unit`の順にする（100万個体未満）。
                columns.entity.push(format!("{unit:06}"));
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

/// 27個体×6期で、群の大きさがそろわないデータと、行ごとのクラスター（個体の番号を7で割った
/// 余り）。個体0-7は処置されず、8-13は時点3、14-17は時点4、18-26は時点5から処置。
pub(super) fn uneven() -> (Columns, Vec<String>) {
    let times: Vec<i64> = (1..=6).collect();
    let treatment: Vec<Option<i64>> = (0..27)
        .map(|i| match i {
            0..8 => None,
            8..14 => Some(3),
            14..18 => Some(4),
            _ => Some(5),
        })
        .collect();
    let outcomes: Vec<Vec<f64>> = (0..27_i64)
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
    let clusters = (0..27)
        .flat_map(|i| std::iter::repeat_n(format!("{}", i % 7), 6))
        .collect();
    (Columns::balanced(&times, &treatment, &outcomes), clusters)
}

/// [`uneven`]から`(個体 * 5 + 時点 * 3) % 11 == 0`の行を除いた不均衡なデータ。
pub(super) fn uneven_unbalanced() -> (Columns, Vec<String>) {
    let (mut columns, mut clusters) = uneven();
    for row in (0..columns.y.len()).rev() {
        let (unit, time) = (row / 6, row % 6 + 1);
        if (unit * 5 + time * 3) % 11 == 0 {
            columns.remove(row);
            clusters.remove(row);
        }
    }
    (columns, clusters)
}

/// 個体ごとの処置時点から、[`staggered`]と同じ式の結果を持つデータと、行ごとのクラスター
/// （個体の番号を7で割った余り）を作る。
pub(super) fn formula(times: &[i64], treatment: &[Option<i64>]) -> (Columns, Vec<String>) {
    let outcomes: Vec<Vec<f64>> = treatment
        .iter()
        .zip(0_i64..)
        .map(|(g, i)| {
            times
                .iter()
                .map(|&t| {
                    let effect = if g.is_some_and(|g| t >= g) { 2.0 } else { 0.0 };
                    ((i * 7 + t * 13 + i * t * 3) % 17) as f64 + effect
                })
                .collect()
        })
        .collect();
    let clusters = (0..treatment.len())
        .flat_map(|i| std::iter::repeat_n(format!("{}", i % 7), times.len()))
        .collect();
    (Columns::balanced(times, treatment, &outcomes), clusters)
}

/// 24個体×6期で、処置されない個体が無い。個体0-7は時点3、8-15は時点4、16-23は時点6から処置。
pub(super) fn without_never_treated() -> (Columns, Vec<String>) {
    let times: Vec<i64> = (1..=6).collect();
    let treatment: Vec<Option<i64>> = (0..24).map(|i| Some([3, 4, 6][i / 8])).collect();
    formula(&times, &treatment)
}
