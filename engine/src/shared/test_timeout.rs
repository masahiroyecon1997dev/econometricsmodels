//! テスト用: 終わらない計算を、ハングではなくテストの失敗にする。
//!
//! 数値計算の反復（連分数・ニュートン法・分位点の探索）が収束しないと、`cargo test`は
//! 止まったままになり、CIのジョブがタイムアウトするまで原因が分からない。[`within_timeout`]は
//! 閉包を別スレッドで走らせ、制限時間を過ぎたらテスト名つきで失敗させる。
//! 止まったスレッドは取り消せないが、テストのプロセスが終わるときに消える。
//! 制限は、正常なときの実行時間（ミリ秒）より十分長く、CIの全体の上限より十分短くする。

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;
use std::time::Duration;

/// 数値部品のテストの既定の制限時間（正常時は数ミリ秒、遅いCIのデバッグビルドでも1秒未満）。
pub(crate) const NUMERIC_TEST_LIMIT: Duration = Duration::from_secs(10);

/// proptestの1ケースの制限時間（ミリ秒）。`fit`を通す1ケースは通常数十ミリ秒。
const PROPTEST_CASE_TIMEOUT_MS: u32 = 10_000;

/// `cases`件で、1ケースの制限時間を持つproptestの設定。`ProptestConfig::with_cases`の代わりに使う
/// （制限が無いと、収束しないケースでプロパティテスト全体が止まる）。
pub(crate) fn proptest_config(cases: u32) -> proptest::test_runner::Config {
    proptest::test_runner::Config {
        cases,
        timeout: PROPTEST_CASE_TIMEOUT_MS,
        ..proptest::test_runner::Config::default()
    }
}

/// `f`を別スレッドで実行して結果を返す。`limit`以内に終わらなければ`label`つきでパニックする。
/// `f`の中のパニック（`assert!`の失敗）は、そのままこのスレッドへ伝える。
pub(crate) fn within_timeout<T, F>(limit: Duration, label: &str, f: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    // スレッドに名前を付け、内部のアサーション失敗の出力にテスト名が出るようにする。
    let spawned = std::thread::Builder::new()
        .name(label.to_string())
        .spawn(move || {
            // 受け手が既に諦めていれば送信は失敗するが、捨ててよい。
            let _ = sender.send(catch_unwind(AssertUnwindSafe(f)));
        });
    if let Err(error) = spawned {
        panic!("{label}: could not start the worker thread: {error}");
    }
    match receiver.recv_timeout(limit) {
        Ok(Ok(value)) => value,
        Ok(Err(payload)) => resume_unwind(payload),
        Err(_) => panic!("{label}: did not finish within {limit:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_the_value_when_the_closure_finishes() {
        assert_eq!(within_timeout(Duration::from_secs(5), "ok", || 7), 7);
    }

    #[test]
    #[should_panic(expected = "slow: did not finish within")]
    fn fails_with_the_label_when_the_closure_does_not_finish() {
        within_timeout(Duration::from_millis(50), "slow", || {
            std::thread::sleep(Duration::from_secs(3));
        });
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn propagates_a_panic_from_the_closure() {
        within_timeout(Duration::from_secs(5), "panics", || panic!("boom"));
    }

    mod proptest_timeout {
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(ProptestConfig {
                cases: 1,
                timeout: 100,
                failure_persistence: None,
                ..ProptestConfig::default()
            })]

            /// 1ケースが制限を超えると、proptestがそのケースを失敗にする。
            #[test]
            #[should_panic(expected = "failed in other process")]
            fn a_case_that_exceeds_the_limit_fails(_x in 0..1i32) {
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
        }
    }
}
