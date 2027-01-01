//! 順序モデル（順序ロジット・順序プロビット）が共有する数式の核: リンク（`ln F`・`ln f`・`f'/f`）の
//! トレイトと2つの実装、区間の確率の対数空間の骨格、負の対数尤度・勾配・Hessian・スコア、限界効果。
//!
//! 入力・`*Fitted`・`fit`の流れ（配管）は手法ごとに持ち（Logit/Probitと同じ形）、数値的に繊細で
//! リンクに依らない部分だけをここで共有する（数値の修正を1か所で済ませるため）。順序モデルだけが使う
//! 入力検査と中心化もここに置く。多項ロジットと共有するカテゴリの検証は`common/validation.rs`、
//! 分離のLPは`nonlinear::separation`にある。
//!
//! # ファイル構成
//!
//! - `link.rs`: `OrderedLink`と`LogisticLink`・`NormalLink`
//! - `model.rs`: 区間の確率の対数とその微分・対数尤度・カテゴリ別確率
//! - `problem.rs`: `OrderedProblem<L>`（`CostFunction`/`Gradient`/`Hessian`・スコア）
//! - `marginal_effects.rs`: カテゴリごとの限界効果の`w`・`s`と行の並べ替え（結果の型は`common/marginal_effects.rs`の`CategoryMarginalEffects`）
//! - `validation.rs`: `fit()`冒頭の検査（カテゴリ数の範囲・閾値の名前・定数列・ランク）
//! - `scale.rs`: `CenteredScale`（切片の無いモデルの中心化と逆変換）

mod link;
mod marginal_effects;
mod model;
mod problem;
mod scale;
mod validation;

pub(crate) use link::{LogisticLink, NormalLink};
pub(crate) use marginal_effects::{OrderedFittedForMarginalEffects, ordered_marginal_effects};
pub(crate) use model::{category_probabilities, cutpoints_increasing, ordered_log_likelihood};
pub(crate) use problem::OrderedProblem;
pub(crate) use scale::CenteredScale;
pub(crate) use validation::{
    ORDERED_MAX_CATEGORIES, ORDERED_MIN_CATEGORIES, cutpoint_names,
    validate_full_rank_with_cutpoints, validate_no_constant_regressors,
    validate_no_cutpoint_name_collision,
};
