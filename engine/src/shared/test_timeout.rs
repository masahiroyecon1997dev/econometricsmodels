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

/// `f`を別スレッドで実行して結果を返す。`limit`以内に終わらなければ`label`つきでパニックする。
/// `f`の中のパニック（`assert!`の失敗）は、そのままこのスレッドへ伝える。
pub(crate) fn within_timeout<T, F>(limit: Duration, label: &str, f: F) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        // 受け手が既に諦めていれば送信は失敗するが、捨ててよい。
        let _ = sender.send(catch_unwind(AssertUnwindSafe(f)));
    });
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
}
