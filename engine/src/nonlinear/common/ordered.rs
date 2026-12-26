//! 順序モデル（順序ロジット・順序プロビット）が共有する数式の核: リンク（`ln F`・`ln f`・`f'/f`）の
//! トレイトと2つの実装、区間の確率の対数空間の骨格、負の対数尤度・勾配・Hessian・スコア、限界効果。
//!
//! 入力・`*Fitted`・`fit`の流れ（配管）は手法ごとに持ち（Logit/Probitと同じ形）、数値的に繊細で
//! リンクに依らない部分だけをここで共有する（数値の修正を1か所で済ませるため）。カテゴリの検証・閾値の
//! 名前・中心化・ランクチェック・分離のLPは、それぞれ`validation`・`standardize`・`initial`・
//! `nonlinear::separation`にある。
//!
//! # ファイル構成
//!
//! - `link.rs`: `OrderedLink`と`LogisticLink`・`NormalLink`
//! - `model.rs`: 区間の確率の対数とその微分・対数尤度・カテゴリ別確率
//! - `problem.rs`: `OrderedProblem<L>`（`CostFunction`/`Gradient`/`Hessian`・スコア）
//! - `marginal_effects.rs`: カテゴリごとの限界効果の`w`・`s`と`OrderedMarginalEffects`

mod link;
mod marginal_effects;
mod model;
mod problem;

pub(crate) use link::{LogisticLink, NormalLink};
pub use marginal_effects::OrderedMarginalEffects;
pub(crate) use marginal_effects::{OrderedFittedForMarginalEffects, ordered_marginal_effects};
pub(crate) use model::{category_probabilities, cutpoints_increasing, ordered_log_likelihood};
pub(crate) use problem::OrderedProblem;
