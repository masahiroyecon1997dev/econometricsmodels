//! バランスパネルの判定のテスト。

use crate::panel::common::covers_every_combination;
use crate::panel::fe::test_support::*;
use crate::shared::group_codes::GroupCodes;
use crate::shared::test_timeout::{NUMERIC_TEST_LIMIT, within_timeout};

fn codes(values: &[&str]) -> GroupCodes {
    GroupCodes::from_labels(&strings(values))
}

#[test]
fn shuffled_rows_cover_every_combination_when_entities_and_periods_differ() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "shuffled_rows_cover_every_combination_when_entities_and_periods_differ",
        || {
            // 3エンティティ×2時点（n_entities != n_periods）で、行を観測順に並べていない。
            let entity = codes(&["c", "a", "b", "a", "c", "b"]);
            let time = codes(&["2", "1", "2", "2", "1", "1"]);
            assert!(covers_every_combination(&entity, &time));
        },
    );
}

#[test]
fn a_duplicate_pair_offsetting_a_missing_one_is_not_balanced() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "a_duplicate_pair_offsetting_a_missing_one_is_not_balanced",
        || {
            // 3×2。(a,1)が重複し(a,2)が欠落するが、n_obs=6=3*2で件数は一致してしまう。
            let entity = codes(&["a", "a", "b", "b", "c", "c"]);
            let time = codes(&["1", "1", "1", "2", "1", "2"]);
            assert!(!covers_every_combination(&entity, &time));
        },
    );
}

#[test]
fn a_missing_combination_is_not_balanced() {
    within_timeout(
        NUMERIC_TEST_LIMIT,
        "a_missing_combination_is_not_balanced",
        || {
            let entity = codes(&["a", "a", "b"]);
            let time = codes(&["1", "2", "1"]);
            assert!(!covers_every_combination(&entity, &time));
        },
    );
}
