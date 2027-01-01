# engine/src/nonlinear/common/ 実装ノート（標準化・順序モデルのリンク）

このファイルは `engine/src/nonlinear/common/` 配下のファイルを読み書きするときだけ自動ロードされる（親の`engine/src/nonlinear/CLAUDE.md`も一緒にロードされる）。ファサードの`common.rs`を読むだけではロードされない。設計の背景・実測は`docs/spec/nonlinear-common.md`1章・9章が正本。ソルバーの罠は`optimizer/CLAUDE.md`にある。

## 標準化（`standardize`・`ordered/scale`）

- **順序モデルは切片が無くても平均を引く（`CenteredScale`。閾値が平均を吸収し`τ̃ = τ - x̄'β`）。`ColumnScale`の切片なしの扱い（平均を引かない）を順序モデルに使わない**: 平均の大きい列が閾値の方向とほぼ共線になり、標準化空間のHessianが悪条件になる。回帰ガード: `ordered_logit/fit/tests/convergence.rs`の`centering_keeps_the_standardized_hessian_well_conditioned`、`common/ordered/scale.rs`の`centered_scale_*`。
- **切片ありの標準化は平均も引き、切片なしは引かない（`standardize_columns`/`ColumnScale`）。切片との共線性による悪条件はパラメータ化の側で直し、ソルバーの初期化に頼らない**: 平均の大きい列が切片とほぼ共線になり、標準化後のHessianの条件数が桁違いに大きくなる。回帰変数間の相関はcenteringでは直らず、ソルバーの初期行列で補う。**centeringのテストは反復数ではなく標準化後Hessianの条件数を見る**（`FaerBfgs`/`FaerLbfgs`の初期逆Hessianが反復数の悪化を隠す）。テストで標準化空間の値を作るときは`ColumnScale::standardize_params`を使う（`p * stds`では切片の補正が抜ける）。回帰ガード: `logit/fit/tests/convergence.rs`・`probit/fit/tests/convergence.rs`の`standardized_hessian_is_well_conditioned_for_columns_with_large_means`、`common/standardize.rs`の`standardize_and_destandardize_round_trips_with_intercept`・`standardize_columns_without_intercept_does_not_subtract_the_mean`・`destandardize_cov_params_applies_the_intercept_adjusted_linear_map`。詳細: `docs/spec/nonlinear-common.md`1.3節「スケール依存への対処（標準化）」。

## 順序モデルのリンク（`common/ordered/`）

- **順序モデルの確率に`U_CLAMP`型のクランプを使わず、`ln F`は深い裾でも有限なもの（正規は`shared::normal::ln_normal_cdf`。`normal_cdf(x).ln()`は約`x<-38.5`で`-∞`）にする。スコアの比は`exp(ln f - ln P)`で作り、端のカテゴリ（`±∞`）では`g = f'/f`を呼ばず項を0にする**: クランプは`a`・`b`が同じ値に潰れて`P=0`になり、`P`経由の比は深い裾で`0/0`になる。正規の`g(±∞)=∓∞`は`0·∞=NaN`を作る。`η`を含むHessianの重みは`IntervalTerms`の`d2_eta*`を使い、`d2_upper`等を足し直さない（狭い区間で桁落ちする。回帰ガード: `eta_second_derivative_is_accurate_for_a_narrow_interval`）。回帰ガード: `common/ordered/model.rs`の`interval_terms_stay_finite_and_concave_in_the_far_tail`・`interval_terms_match_finite_differences`、`ordered_probit/fit/tests/convergence.rs`の`all_solvers_converge_from_a_far_tail_starting_point`、`shared/normal.rs`の`ln_normal_cdf_*`。
