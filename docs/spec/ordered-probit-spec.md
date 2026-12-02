# OrderedProbit 仕様書

順序プロビット（潜在変数＋閾値モデル、最尤推定）の確定済み仕様。`engine/src/nonlinear/ordered_probit.rs`
（ファサード）と`ordered_probit/`（入力・`OrderedProbitFitted`・`fit`。数式の核は`nonlinear/common/ordered/`）・
`engine_pybind/src/nonlinear/ordered_probit.rs`・
`python_package/econometricsmodels/nonlinear/ordered_probit.py`として実装済み。

OrderedLogitと共通の判断（入力の検証・パラメータ化・最適化・数値安定化・分離検出・標準誤差・API面・
テスト方針・未実装）は[`nonlinear-common.md`](./nonlinear-common.md)11章に置き、ここには正規分布の
リンクに固有の内容だけを書く。定義式の正本は公開ページ
[`docs/methods/ordered_probit.md`](../methods/ordered_probit.md)（リンクに依らない部分は
[`docs/methods/ordered_logit.md`](../methods/ordered_logit.md)を参照する形にして、数式の正本を2つにしない。
usage・APIのページは単独で読めるように自己完結させる）。引数と結果の意味の正本はdocstring。

## 1. 内部実装の計算仕様

- **リンク（`NormalLink`）**: `ln F`は`shared::normal::ln_normal_cdf`。
  - `x > 0`は`ln1p(-½·erfc(x/√2))`、`-20 < x ≤ 0`は`ln(½·erfc(-x/√2))`、`x ≤ -20`は漸近展開（12項）。
  - `erfc`の値の対数だけでは、深い左裾で0になり（`x ≲ -37.5`）、右裾で`ln(1-Φ(-x))`の小さい値を失う。
    Probitの`U_CLAMP`は順序モデルでは使えない（`nonlinear-common.md`11.4節）。
  - 高精度の参照値との一致と、切り替え点の両側の式の一致を`shared/normal.rs`の単体テストで確かめる。
- **端のカテゴリ**: `f'/f = -x`は`±∞`で無限大になるので、端（`a = +∞`・`b = -∞`）では項を0にする
  （`0·∞ = NaN`にしない）。
- **初期値**: 閾値は`Φ⁻¹(累積比率)`。比率が`½`を超えるときは`-Φ⁻¹(1-p)`にして、上側の裾の精度を保つ。
- `bfgs`/`lbfgs`と`newton`の差の目安として`OrderedProbitOptions.tol`のdocに書く`2e-7`は、検証シナリオの
  実測の最大（`many_regressors`の`bfgs`で`2.4e-7`）に基づく。

## 2. 裾が軽いことによる挙動

- 端のカテゴリが他と大きく離れたデータは、分離していなくても閾値の周りの尤度が数値的に平らになり、
  Hessianの条件数が非常に大きくなる。
- 分離データでは、既定の`max_iter`で収束せず`NOT_CONVERGED`が先に出ることがある（`nonlinear-common.md`11.5節）。
- 観測がごく少ないデータ（`boundary_df1`、`n=4`）では、`newton`が既定の`tol`で最大値の`1.3e-7`手前で止まる
  （`tol`の定義どおりの停止）。

## 3. テスト

テストの構成・リファレンス・データは[`nonlinear-common.md`](./nonlinear-common.md)11.8節。正規分布固有の点:

- 許容誤差は`ordered_probit_reference`・`ordered_probit_crosscheck`・`ordered_probit_api`（実測値と根拠は
  `tests/support/_tolerances_nonlinear.py`）。
- **Rの確率の比較だけ絶対誤差の下限`1e-15`を置く**: `polr`の`predict()`はCDFの差で確率を作るので、
  `near_separation`のごく小さい確率が桁落ちする。
- 合成データは、`near_separation`が`β1=6`（SEの膨らみがlogitの`β1=8`と同程度）、`boundary_df1`がseed 7
  （logitのseedはprobitでは分離する）。
- engineの参照値（statsmodels）は`ordered_probit/fit/tests/reference.rs`。

性能比較は`docs/performance/ordered_probit.md`。反復回数の上限のガードは、補償和と`BelowCostResolution`の
退行を検知しない（同ノート参照）。

## 4. 既知の限界

- `predict(new_data=...)`で`|x'β|`が約`2e154`を超えると、`ln Φ`が両端とも`-∞`になり、確率が`NaN`になる
  （現実のデータでは起きない大きさ）。
