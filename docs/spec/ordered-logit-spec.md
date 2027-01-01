# OrderedLogit 仕様書

順序ロジット（潜在変数＋閾値モデル、最尤推定）の確定済み仕様。`engine/src/nonlinear/ordered_logit.rs`
（ファサード）と`ordered_logit/`（入力・`OrderedLogitFitted`・`fit`。数式の核は`nonlinear/common/ordered/`）・
`engine_pybind/src/nonlinear/ordered_logit.rs`・
`python_package/econometricsmodels/nonlinear/ordered_logit.py`として実装済み。

OrderedProbitと共通の判断（入力の検証・パラメータ化・最適化・数値安定化・分離検出・標準誤差・API面・
テスト方針・未実装）は[`nonlinear-common.md`](./nonlinear-common.md)11章に置き、ここにはロジスティックの
リンクに固有の内容だけを書く。定義式の正本は公開ページ
[`docs/methods/ordered_logit.md`](../methods/ordered_logit.md)、引数と結果の意味の正本はdocstring。

## 1. 内部実装の計算仕様

- **リンク（`LogisticLink`）**: `ln F(x)`は`x ≥ 0`で`-ln(1+e^{-x})`、`x < 0`で`x - ln(1+e^x)`（指数が
  オーバーフローしない側）。`ln f(x) = ln F(x) + ln F(-x)`、`f'/f = -tanh(x/2)`。
- **初期値**: 閾値は累積比率のロジット`ln(p/(1-p))`。
- `bfgs`/`lbfgs`と`newton`の差の目安として`OrderedLogitOptions.tol`のdocに書く`5e-7`は、検証シナリオの
  実測の最大（実データのクラスターの`lbfgs`で`4.5e-7`）に基づく。

## 2. テスト

テストの構成・リファレンス・データは[`nonlinear-common.md`](./nonlinear-common.md)11.8節。ロジスティック固有の点:

- 許容誤差は`ordered_logit_reference`・`ordered_logit_crosscheck`・`ordered_logit_api`（実測値と根拠は
  `tests/support/common/_tolerances_nonlinear.py`）。`large_means`のSE系は専用の値。
- 合成データは、`near_separation`が`β1=8`（分離せず、SEがbaselineの約9倍）、`boundary_df1`がseed 4、`boundary_df0`（`n=k+K-1=3`、残差自由度0）がseed 37（`x`と`y`の順序が単調だと分離するので、非単調で本実装・statsmodels・polrがそろって収束するseedを選んだ）。`boundary_df0`は`hc1`・`cluster`・`opg`が定義できない（または特異になる）ため`classical`・`hc0`だけで比べる。
- engineの参照値（statsmodels）は`ordered_logit/fit/tests/reference.rs`。
- 準完全分離（最上位カテゴリだけのダミー）を`raise_on_non_convergence=false`で推定すると、engineのテストの
  データでは`SingularHessian`になる（OrderedProbitは`converged=false`の結果。どちらも11.5節の契約の範囲内で、
  テストは実際の結果を固定している）。

性能比較は`docs/performance/ordered_logit.md`。
