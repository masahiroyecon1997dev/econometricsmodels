# Heckman 仕様書

Heckmanの標本選択モデル（Tobit II型）の確定済み仕様。`engine/src/nonlinear/heckman.rs`（ファサード）と
`heckman/`・`engine_pybind/src/nonlinear/heckman/`・`python_package/econometricsmodels/nonlinear/heckman.py`
として実装済み。非線形モデルの共通基盤（[`nonlinear-common.md`](./nonlinear-common.md)）に乗り、書いていない点は
Tobit・Probitと同じ。推定量・共分散・検定・予測・限界効果の定義式の正本は公開ページ
[`docs/methods/heckman.md`](../methods/heckman.md)で、ここには重複させず、判断の理由と実装上の注意を置く。

## 1. 公開API

`Heckman(data, y, x, selected, x_select, options=HeckmanOptions(...)).fit() -> HeckmanResults`

- 4つの列はどれも必須なので`data`の後ろに置く（[`api-conventions.md`](./api-conventions.md)）。段階ではなく方程式の
  役割で名付ける（MLEには段階がない）。`x`と`x_select`は重なってよい。
- 1クラスで、推定量は`HeckmanOptions.estimator`で選ぶ。受け付けるのは`"two_step"`だけで、MLEが入るまで`"mle"`は
  受け付けない。
- `include_intercept`は1つで両方の式に効く。`solver`・`max_iter`・`tol`・`raise_on_non_convergence`は1段目の
  Probitに効く。
- engineは`linear/`に依存せず、最小二乗は`shared/`を使う。

## 2. 入力の検証

利用者向けのエラーの一覧は`docs/guide/validation.md`。

- **除外制約**（`x_select`に`x`に無い列が1つ以上）は、列名で`fit()`の冒頭にengineが調べる（`EXCLUSION_RESTRICTION_MISSING`）。
  列の役割の検査は、他の手法と同じく`engine_pybind`に置く。
- `selected`が全行で同じ値の場合は`OUTCOME_CONSTANT`ではなく`SELECTION_INDICATOR_CONSTANT`にする
  （`OUTCOME_CONSTANT`の文面は切片・順序モデル向けで合わない）。0/1以外の値は`OUTCOME_NOT_BINARY`。
- どちらの式で起きたエラーかは`stage`（`SELECTION_EQUATION`・`OUTCOME_EQUATION`）で示す
  （[`error-handling.md`](./error-handling.md)）。
- 欠損値は他の手法と違う。engineの入力は`y`・`x`を全行分の`Option<f64>`で受ける（選択されない行の`x`は後で予測に使う）。

  | 列 | 選択された行 | 選択されない行 |
  |---|---|---|
  | `y` | nullはエラー | nullであること（非nullはエラー） |
  | `x` | nullはエラー | nullでも値があってもよい |
  | `selected`・`x_select`・`cluster` | nullはエラー | nullはエラー |

  - 選択されない行の`y`に値を許さないのは、記録された値が黙って使われないことを避けるため。`NaN`はnullではないので、
    `hint`は`fill_nan(None)`を案内する。
  - `NaN`・`±inf`は、選択されない行の`x`でもエラー（他の手法と同じ）。
  - 値の大きさの窓は、`y`・`x`では選択された行にだけ掛ける。

## 3. 推定と共分散の判断

- **`|ρ̂| > 1`は±1に丸め、`σ̂ = |β̂_λ|`にして整合させる**（係数は変えない。`rho_truncated`で公開する）。丸めないと
  `1 - ρ̂²δ_i`が負になりえて、classicalの共分散が正定値にならないことがある。
- **`cov_type`は`classical`・`hc0`・`hc1`・`cluster`**。素のOLSの標準誤差は`ρ ≠ 0`で誤りなので出さない。
- **サンドイッチのbreadはモーメントの正しい微分にする**。2段目の`γ`微分の、残差を含む項（期待値0）も残す
  （定式化の誤りに頑健で、Probitの`hc0`が観測情報行列を使うのと揃う）。
- **`hc1`・`cluster`の小標本補正は、行列全体に1つの係数**（`n`は全行数、`k`は両方の式の全パラメータ数）。1つの推定系
  として多項ロジット等と揃える。選択式の`hc1`は単独のProbitと少し違い（`hc0`は一致）、選択された行が少ないと
  アウトカム式の補正は弱めになる。
- クラスター数は、2以上かつアウトカム式の傾きの数より多いこと（全体のWald検定のための条件）。選択式の傾きの数は
  条件に含めない。
- **2段目の列順は`[const, λ, xの傾き]`**で、公開の並び`[β, γ, β_λ]`と違う。全体のWald検定の対象を末尾の列に置くため。

## 4. 結果の形

- 係数ごとの量は、方程式（`outcome`・`selection`・`auxiliary`）を外側にした入れ子の`dict`。`param_names`は式ごとに
  名前が違うので、多項ロジットのような`list[str]`ではなく方程式をキーにした`dict`。`params_table()`は他の手法と同じ
  行指向の表に`equation`の列を足す。
- `sigma`・`rho`はスカラーのプロパティ。two-stepでは標準誤差を出さない。
- モデル全体の統計量は、方程式ごとではなく1組。`df_resid`は、1段目が`n_obs - k_select`、2段目が
  `n_selected - k_x - 1`で1つの値が無いので`None`。対数尤度・情報量規準はMLEだけ。疑似R²・自由度調整済みR²は持たない。
- 全体のWald検定はアウトカム式の傾きだけ（切片と逆ミルズ比を除く）。選択式の傾きの検定は作らない。
- **選択バイアスが無い検定は`fit()`で計算してプロパティにする**（推定量の識別に属する検定。CLAUDE.md 2章）。
  MLEでもLR検定は出さない（頑健な共分散と合わない）。
- **検定分布はz**。two-stepは`λ`が推定値で誤差も不均一なので、有限標本で厳密なt分布は係数に無い。`ρ = 0`の下で
  逆ミルズ比のt値が厳密に`t(n1 - k_x - 1)`に従うのは素のOLSの標準誤差を使う場合で、本パッケージは係数表と同じ補正済み
  （または頑健な）標準誤差を使うので当てはまらない。
- 残差は持たない（Tobitと同じ）。
- 学習データの`predict()`・`augment()`のnullは、`target`が使う列がnullの行だけにする（理由が分からなくならない
  ように、他の理由ではnullにしない）。`new_data`のnullはエラー。
- 限界効果の`at`の代表点は全行で取る。どの`target`の限界効果も`x`の値に依らないので、選択されない行の`x`がnullでも
  計算できる。

## 5. テスト

- **engineの単体テストの参照値**は、独立な計算（R）と`sampleSelection`の値をコードに書いたもの。
  `benchmark/nonlinear/references/heckman_engine_values.py`で作り直せる。
- **Pythonの照合の参照値は3組**。ケースの定義は`benchmark/nonlinear/heckman_cases.py`（生成スクリプトとテストが共有）。
  許容誤差は`tests/support/_tolerances_nonlinear.py`と`docs/guide/verification.md`。

  | フィクスチャ | 参照 | 確かめるもの |
  |---|---|---|
  | `heckman.json` | R `sampleSelection`（1.2-16） | classical。内部のProbitの収束条件を渡せないので許容誤差は`1e-7` |
  | `heckman_crosscheck.json` | Rで定義式から組んだ独立の計算 | 全`cov_type`・方程式をまたぐブロック・`rho`の丸め・限界効果・予測・的中表 |
  | `heckman_momentfit.json` | R `momentfit`（積み上げたモーメントの丁度識別のGMM） | `hc0`とクラスター |

- `momentfit`のモーメントの式はこちらで書き、推定値を初期値にするので、確かめられるのは微分とサンドイッチの組み立てまでで、
  点推定は確かめない。`hc1`は無い。
- Rの`glm()`のProbitは期待情報行列の共分散を返すので、独立な計算ではそのまま使わない。
- 列の尺度が`10^9`違うデータはフィクスチャに入れない（3つのR参照実装がいずれも特異で失敗する）。単位の変更は
  `test_unit_invariance.py`が確かめる。
- 実データはWooldridgeの`mroz`（`lwage`と就業`inlf`）。自然な群の列が無い（`city`は2群）ので、クラスターは`age`。

### 5.1 `sampleSelection` 1.2-16との違い

定義式から組んだ独立の計算と比べた結果。

| 量 | `\|ρ̂\| ≤ 1` | `\|ρ̂\| > 1` |
|---|---|---|
| `γ̂`・`b` | 一致 | 一致 |
| `V_γ`（観測情報行列の逆行列） | 一致 | 一致 |
| `σ̂`・`ρ̂` | 一致 | 丸めない（`ρ̂`が1を超えたまま返る） |
| `V_b` | 一致 | 丸める前の`σ̂`・`ρ̂`で計算する（本パッケージの定義とは標準誤差が大きく違う） |
| `Cov(b,γ̂)` | `NA` | `NA` |

- 方程式をまたぐブロックと、丸める場合の`σ̂`・`ρ̂`・`V_b`は独立な計算と照合する。同じ計算を丸めない場合の
  `sampleSelection`の値と合わせて、計算そのものを確かめる。
- `sampleSelection`のtwo-stepには`sandwich::vcovHC`が使えないので、頑健な共分散は上の独立な計算と`momentfit`で確かめる。
- 丸めの違いは、公開の`docs/guide/inference-conventions.md`に書く。

## 6. 未実装: MLE

`estimator="mle"`は未実装。着手時に次を決める。

- 初期値（two-stepの推定値。`|ρ̂| = 1`の場合の扱い）とソルバー。尤度は大域凹ではない。
- `rho`・`sigma`の信頼区間（係数と同じ`値 ± z·SE`か、`atanh`・`ln`の尺度から変換するか）。
- 分離・退化（`ρ → ±1`、`σ → 0`）の検出とエラー。
- `cov_type`（Tobitと同じ`classical`・`opg`・`hc0`・`hc1`・`cluster`を想定）。

MLEを足すときに決まっていること: `params["auxiliary"]`は`rho`・`sigma`にする。`log_likelihood`・`aic`・`bic`を持ち
（パラメータ数は`k_x + k_select + 2`、`n`は全行）、`df_resid`は`n_obs - (k_select + k_x + 2)`。選択バイアスの検定は
`atanh(ρ)`のWald検定。参照実装は`sampleSelection::selection`。
