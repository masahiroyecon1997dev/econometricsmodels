//! `fit`のテスト。テーマ別に子モジュールへ分ける。
//!
//! - `basic.rs`: 基本挙動（既知の係数の復元・適合度・getter・成功する完全適合や定数のyなど）
//! - `reference.rs`: 参照実装・閉形式・独立再計算との照合
//! - `cov_type.rs`: `cov_type`別の共分散・検定統計量
//! - `validation.rs`: 入力検証・エラー返却（完全適合・定数のyをエラーとして返すものを含む）・検証順序
//! - `unbalanced_two_way.rs`: 不均衡パネルの2-way（対称平方根で変換する経路）
//! - `null_model.rs`: 説明変数の無いモデル（切片だけ）と級内相関
//! - `proptests.rs`: property-basedテスト

mod basic;
mod cov_type;
mod null_model;
mod proptests;
mod reference;
mod unbalanced_two_way;
mod validation;
