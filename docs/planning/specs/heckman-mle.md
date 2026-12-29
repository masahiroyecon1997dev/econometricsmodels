# Heckman MLE 設計ノート

`Heckman`の`estimator="mle"`の設計。two-stepの確定仕様は`docs/spec/heckman-spec.md`で、実装が終わったら
このノートの内容をそちらへ移す。

## 決定事項（2026-12-29、ユーザー確認済み）

- **境界解（`ρ → ±1`）は分離と同じ扱い**: 検出して専用のエラー`SELECTION_CORRELATION_AT_BOUND`にする。
  `raise_on_non_convergence=false`なら`converged=false`で返す（打ち切った点で共分散が計算できないときは
  同じエラー）。
- **判定は`|atanh ρ̂| > 8`**（`|ρ̂| > 0.9999998`。収束の有無によらない）。
  - 参照実装（`sampleSelection`）で各40回推定すると、`|ρ̂| > 0.999`は`n=100`・`ρ=0.95`で19回、`n=50`・
    `ρ=0.9`で25回、`n=200`・`ρ=0`で0回。小標本・高相関では珍しくない。
- **`rho`・`sigma`の信頼区間は`値 ± z·SE`**（係数・Tobitの`sigma`・`sampleSelection`と同じ）。
- **`estimator`の既定は`"two_step"`のまま**。
- **`solver`・`max_iter`・`tol`・`raise_on_non_convergence`は同時尤度にだけ効く**。初期値を作るtwo-stepは
  既定の設定で計算する。初期値の選択式Probitが失敗したら`stage=SELECTION_EQUATION`のエラー。

## 境界解の実測（閾値の根拠）

模擬データ（`n`=50〜1000、真の`ρ`=0〜0.999、7条件×300seed）を`max_iter`=35で推定した`|atanh ρ̂|`。

| ソルバー | 収束した解 | 収束しなかった点 |
|---|---|---|
| `newton` | 全て6未満 | ほぼ全て10以上（640件中638件） |
| `bfgs`・`lbfgs` | 全て6未満 | 3未満〜10以上に散らばる（反復不足を含む） |

- 収束しない点は実際に境界解。同じデータで`sampleSelection`が`|ρ̂| < 0.999`で止まる例でも、本実装の方が
  対数尤度が高く、`sampleSelection`が上回る例は無かった（91件）。
- 反復が足りないだけの内点の解もある（`|atanh ρ̂| ≈ 2`で37反復）。閾値により非収束と区別される。
- **限界**: `bfgs`・`lbfgs`は境界へ向かう途中でline searchが失敗することがあり（`max_iter`=300で2100件中
  200〜700件）、停止点が無いので境界解と判定できず`LINE_SEARCH_FAILED`になる。`newton`では起きない。

## 実装の状況

タスク1（engineの同時尤度）で、タスク2の`cov_type`とタスク3の予測・限界効果も入った（共通部品の
`cov_params_for_type`がそのまま使え、予測を推定量の種類に対応させないと中間状態が壊れるため）。

- `engine/src/nonlinear/heckman/problem.rs`（尤度・スコア・Hessian）・`fit_mle.rs`。入口は
  `HeckmanEstimator::fit_mle(input, MleFitOptions)`。
- `HeckmanFitted`は`HeckmanEstimatorKind`（`TwoStep`・`Mle`）を持ち、`from_parts`の第1引数になった。
- 直交座標（`common/scaled_design.rs`）と`y`の2の冪スケール（`common/standardize.rs`）はTobitから移した。
- `SELECTION_CORRELATION_AT_BOUND`は`engine_pybind`が`estimator="mle"`を受けるまでPythonから出せないので、
  `tests/support/_errors.py`の`UNREACHABLE_CODES`に入れた。タスク4で`MIGRATED_CODES`へ移す。

## 既存の方針から決まること

- `params["auxiliary"]`は`rho`・`sigma`の順。`cov_params`も元の尺度（`ρ`・`σ`）で、内部の尺度からはデルタ法。
- 内部の最適化変数は`(γ, β, atanh ρ, ln σ)`。ソルバーは`newton`（既定）・`bfgs`・`lbfgs`。
- 初期値はtwo-stepの推定値。`|ρ̂|`が1以上なら内側へ寄せる。
- `cov_type`は`classical`（観測情報行列の逆行列）・`opg`・`hc0`・`hc1`・`cluster`。小標本補正はTobitと同じ形で、
  `n`は全行数、パラメータ数は`k_x + k_select + 2`。`opg`はtwo-stepではエラー。
- `log_likelihood`・`aic`・`bic`を持つ。`df_resid = n - (k_x + k_select + 2)`。
- 選択バイアスの検定は`atanh ρ`のWald検定（LR検定は出さない）。
- 参照実装は`sampleSelection::selection(method="ml")`。`vcov`が`classical`、`sandwich`・`vcovCL`で`hc0`と
  クラスターが取れる（two-stepと違い主な値を直接照合できる）。

## タスク分割

1. engine: 同時尤度（値・スコア・Hessian）と`classical`の推定。収束・境界解・分離の扱い
2. engine: `opg`・`hc0`・`hc1`・`cluster`
3. engine: 予測・限界効果（`rho`・`sigma`についての微分）
4. engine_pybind: `estimator="mle"`と結果・pickle
5. python_package: ラッパーとdocstring
6. 参照値フィクスチャとテスト
7. 公開ドキュメントと仕様書
8. 性能比較
