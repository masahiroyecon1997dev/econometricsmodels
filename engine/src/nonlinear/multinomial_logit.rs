//! 多項ロジット（順序のないカテゴリの最尤推定）。入力データ`MultinomialLogitInput`（`y`のカテゴリと
//! 基準カテゴリの検査を含む）を子モジュールに置く。推定量と`fit`はまだ無い。
//!
//! ## モデル
//!
//! `P(y = j | x) = exp(x'β_j) / Σ_l exp(x'β_l)`で、基準カテゴリ`b`は`β_b = 0`とする。係数の組は
//! 基準以外の`J-1`個。
//!
//! # ファイル構成
//!
//! - `input.rs`: `MultinomialLogitInput`と`y`のカテゴリの検査

mod input;

pub use input::MultinomialLogitInput;
