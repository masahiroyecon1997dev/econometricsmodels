//! 複数のファイルのテストが共有するフィクスチャ。

use super::cov_type::PanelCovType;
use crate::shared::group_codes::GroupCodes;

/// テストの`Cluster { groups: None }`は「`entity`（`effects`の1つ目）でクラスタリングする」の略記。
/// 推定量は`cluster`の省略を受け付けないので、渡す前にここで明示指定に置き換える。省略そのものの
/// エラーを確かめるテストは、これを通さずに呼ぶ。
pub(crate) fn cluster_on_entity(cov_type: PanelCovType, entity: &GroupCodes) -> PanelCovType {
    match cov_type {
        PanelCovType::Cluster { groups: None } => PanelCovType::Cluster {
            groups: Some(entity.clone()),
        },
        other => other,
    }
}

pub(super) fn labels(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| s.to_string()).collect()
}

pub(super) fn codes(values: &[&str]) -> GroupCodes {
    let labels: Vec<String> = values.iter().map(|s| s.to_string()).collect();
    GroupCodes::from_labels(&labels)
}
