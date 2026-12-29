# Heckman 設計ノート

標本選択モデル（Tobit II型）の実装前の設計。実装が完了したら`docs/spec/heckman-spec.md`へ集約する。
定義式の正本は、作成後の公開ページ`docs/methods/heckman.md`にする。

非線形モデルの共通基盤（`docs/spec/nonlinear-common.md`）に乗り、書いていない点はTobit・Probitに合わせる。
1〜5章は決定事項、6章はMLEの着手時に決める項目。

## 1. スコープと公開API

```python
Heckman(data, y, x, selected, x_select, options=HeckmanOptions(...)).fit()  # -> HeckmanResults
```

- 1クラスで、`HeckmanOptions.estimator = "two_step" | "mle"`（既定`"two_step"`）。
- two-stepを先に実装して公開する。MLEは後のリリース。MLEが入るまで`"mle"`は受け付けない。
- 置き場所は`engine/src/nonlinear/heckman.rs`＋`heckman/`。最小二乗は`shared/`を使い、`linear/`には依存しない。
- 参照実装はRの`sampleSelection::selection`（両推定量）。

### 1.1 引数

| 引数 | 型 | 内容 |
|---|---|---|
| `y` | `str` | アウトカム。選択された行だけで観測される |
| `x` | `list[str]` | アウトカム式の説明変数 |
| `selected` | `str` | 選択の指示（`Boolean`、または0/1の数値） |
| `x_select` | `list[str]` | 選択式の説明変数。除外制約の列だけでなく全て書く |

- 4つとも必須の列なので`data`の後ろに置く。段階ではなく方程式の役割で名付ける（MLEには段階がない）。
- `x`と`x_select`は重なってよい。

### 1.2 `HeckmanOptions`

`estimator`・`cov_type`・`include_intercept`・`confidence_level`・`cluster`・`solver`・`max_iter`・`tol`・
`raise_on_non_convergence`。

- `include_intercept`は1つで、両方の式に効く。
- two-stepの`solver`・`max_iter`・`tol`・`raise_on_non_convergence`は、1段目のProbitに効く。

## 2. 入力の検証

- **除外制約**: `x_select`に、`x`に無い列が1つ以上必要（切片は数えない）。列名で`fit()`の冒頭に調べる。
- 列の役割: `y`は`x`・`x_select`・`selected`に含められない。`selected`は`x`・`x_select`に含められない。
  1つのリスト内の重複は不可。
- `include_intercept=True`のときの`"const"`の衝突は、IVと同じ検査。
- `selected`は文字列を受け付けない。0/1以外の値は`OUTCOME_NOT_BINARY`。全て0か全て1はエラー
  （新しい`code`の`SELECTION_INDICATOR_CONSTANT`。`OUTCOME_CONSTANT`の文面は切片・順序モデル向けで
  合わない）。
- 除外制約の違反は新しい`code`の`EXCLUSION_RESTRICTION_MISSING`。
- 選択された行の`y`が定数（`include_intercept=True`）なら`OUTCOME_CONSTANT`、2段目が完全適合なら
  `PERFECT_FIT`。どちらも`stage=OUTCOME_EQUATION`を付ける。
- 列の役割の検査は、他の手法と同じく`engine_pybind`に置く。engineは除外制約を列名で調べる。
- どちらの式で起きたエラーかは`stage`（`SELECTION_EQUATION`・`OUTCOME_EQUATION`）で示す。
- 選択された行数は`k_x + 1`（アウトカム式と逆ミルズ比）より多いこと。
- 選択式のProbitの分離は、既存の検査で検出する。
- `x_select`のランクは全行で、`[x, 逆ミルズ比]`のランクは選択された行で調べる（`DESIGN_MATRIX_SINGULAR`）。

### 2.1 欠損値

| 列 | 選択された行 | 選択されない行 |
|---|---|---|
| `y` | nullはエラー | nullであること（非nullはエラー） |
| `x` | nullはエラー | nullでも値があってもよい |
| `selected`・`x_select`・`cluster` | nullはエラー | nullはエラー |

- `NaN`・`±inf`は、選択されない行の`x`でもエラー（他の手法と同じ）。
- 選択されない行の`y`が非nullの場合の`hint`は、nullにすることと、`NaN`はnullではないので`fill_nan(None)`を
  使うことを案内する。
- engineの入力は、`y`と`x`を全行分の`Option<f64>`で受ける（選択されない行の`x`は後で予測に使う）。
- `engine_pybind`に、指定した行のnullを許す列抽出を足す。`accepted-data.md`・`validation.md`も直す。

## 3. 推定（two-step）

`s_i = selected`、`z_i`は`x_select`の行、`n`は全行数、`n1`は選択された行数。

1. 全行で`s`を`z`にProbit回帰して`γ̂`を得る。
2. 選択された行で`λ_i = φ(z_i'γ̂) / Φ(z_i'γ̂)`を作り、`y`を`W = [X, λ]`に最小二乗して`b = (β̂, β̂_λ)`を得る。

`δ_i = λ_i (λ_i + z_i'γ̂)`（0と1の間）、`e`を2段目の残差として、

```
σ̂² = e'e / n1 + β̂_λ² · mean(δ_i)
ρ̂  = β̂_λ / σ̂
```

### 3.1 `|ρ̂| > 1`

±1に丸め、`σ̂ = |β̂_λ|`にして整合させる（Stataの`heckman, twostep`の既定`rhosigma`と同じ考え方）。係数は
変えない。丸めたことは結果の`rho_truncated: bool`で公開する。丸めないと`1 - ρ̂² δ_i`が負になりえて、
下の共分散が正定値にならないことがある。

### 3.2 `cov_type`

受け付けるのは`classical`・`hc0`・`hc1`・`cluster`。`opg`と`hac`はtwo-stepでは受け付けない。素の
OLSの標準誤差は出さない。

**classical**（Heckman 1979の解析的な補正）。`V_γ`はProbitの観測情報行列の逆行列、`Δ = diag(δ_i)`。

```
V_b      = σ̂² (W'W)⁻¹ [ W'(I - ρ̂²Δ)W + ρ̂² (W'ΔZ) V_γ (Z'ΔW) ] (W'W)⁻¹
Cov(b,γ̂) = β̂_λ (W'W)⁻¹ (W'ΔZ) V_γ
```

方程式をまたぐブロックも埋める（`cov_params`と、`expected_selected`の限界効果で使う）。

**hc0・hc1・cluster**: 1段目のスコアと2段目の正規方程式を積み上げたモーメント条件のサンドイッチ分散。
meatは全行で足し、クラスターも全行の列で作る。

- breadはモーメントの正しい微分にする。2段目の`γ`微分の、残差を含む項（期待値0）も残す（定式化の誤りに
  対して頑健で、Probitの`hc0`が観測情報行列を使うのと揃う）。
- `hc1`・`cluster`の小標本補正は、`n`を全行数、`k`を全パラメータ数（`k_x + k_select + 1`）にし、行列全体に
  1つの係数を掛ける。選択式の`hc1`の標準誤差は単独のProbitと少し違い（`hc0`は一致）、選択された行が
  少ないとアウトカム式の補正は弱めになる。
- クラスター数は、2以上かつアウトカム式の傾きの数より多いこと（全体のWald検定のための条件）。選択式の
  傾きの数は条件に含めない。
- 参照値は独立な計算を主にし、R `momentfit`（積み上げたモーメントの丁度識別のGMM）で`hc0`を照合する
  （合成データで相対差`1e-7`以内の一致を確認済み。モーメントの式はこちらで書くので、確かめられるのは
  微分とサンドイッチの組み立てまで）。`sampleSelection`のtwo-stepには`sandwich::vcovHC`が使えない。

## 4. 結果

### 4.1 係数の形

方程式を外側、係数名を内側にした入れ子。外側のキーは`outcome`・`selection`・`auxiliary`の3つ。

```python
params = {
    "outcome":   {"const": ..., "x1": ...},
    "selection": {"const": ..., "x1": ..., "z1": ...},
    "auxiliary": {"inverse_mills_ratio": ...},   # mleでは {"rho": ..., "sigma": ...}
}
```

- `std_errors`・`test_stats`・`p_values`・`conf_int`も同じ形。`cov_params`も同じキーの並びにする
  （`cov_params[方程式a][係数a][方程式b][係数b]`）。
- `sigma`・`rho`は、両推定量でスカラーのプロパティとしても読める。two-stepでは標準誤差を出さない。
- `param_names`は方程式をキーにした`dict[str, list[str]]`（`params`と同じ3つのキー）。係数名が方程式で
  違うので、多項ロジットのような`list[str]`にはできない。
- `params_table()`は他の手法と同じ行指向の1つの表で、`param_name`の直後に`equation`の列を足す。

### 4.2 モデル全体の統計量

- 方程式ごとではなく、モデルで1組。
- `n_obs`は全行数、`n_selected`は`selected=1`の行数。
- `df_model`はアウトカム式の傾きの数。`df_resid`はMLEでは`n_obs - (k_select + k_x + 2)`、two-stepでは
  `None`（1段目は`n_obs - k_select`、2段目は`n_selected - k_x - 1`で、モデルで1つの値が無い）。
- `log_likelihood`・`aic`・`bic`はMLEだけ（パラメータは`k_x + k_select + sigma + rho`、`n`は全行）。
  two-stepは`None`。疑似R²・自由度調整済みR²は持たない。
- 全体のWald検定はアウトカム式の傾き（切片と逆ミルズ比を除く）。`cov_type`に従い、`fit()`で計算する。
  選択式の傾きのWald検定は作らない。
- 選択バイアスが無い（`ρ = 0`）の検定は、`fit()`で計算してプロパティ（`selection_bias_statistic`・
  `selection_bias_p_value`）にする。two-stepは逆ミルズ比の係数の検定、MLEは`atanh(ρ)`のWald検定。
  LR検定は出さない（頑健な共分散と合わない）。
- two-stepの`converged`・`n_iter`は、1段目のProbitの値。

### 4.3 検定分布

係数の検定と`ρ = 0`の検定は、両推定量とも**z分布**（`stat_dist="normal"`）。

- two-stepは`λ`が推定値で、誤差も不均一なので、有限標本で厳密なt分布は係数には無い。漸近正規性だけが
  根拠なので、GMM・MLEと揃える。
- 例外として、`ρ = 0`の下では誤差が選択式の誤差と独立になり、**素のOLSの**標準誤差で作った逆ミルズ比の
  t値は`t(n1 - k_x - 1)`に厳密に従う。本パッケージの検定は係数表と同じ補正済み（または頑健な）標準誤差を
  使うので、この性質は当てはまらず、z分布にする。

### 4.4 `predict`・`augment`・限界効果

`target`は次の3つで、既定は`"expected_latent"`。

| `target` | 値 | 使う列 |
|---|---|---|
| `expected_latent` | `x'β` | `x` |
| `expected_selected` | `x'β + ρσ λ(z'γ)` | `x`・`x_select` |
| `prob_selected` | `Φ(z'γ)` | `x_select` |

- `marginal_effects()`・`marginal_effects_cov()`は最初の版に含め、同じ`target`で出す。`at`は他の非線形モデルと
  同じ`"overall"`（既定）・`"mean"`・`"median"`。デルタ法は
  `(β, γ, β_λ)`の共分散（方程式をまたぐブロックを含む）を使う。
- 限界効果の行は、`expected_latent`が`x`、`prob_selected`が`x_select`、`expected_selected`が両方の和集合
  （`x`の順の後に`x_select`だけの変数）。両方にある変数は、直接の効果と選択を通じた効果を合わせた1行。
- `at`の平均・中央値は全行で取る。どの`target`の限界効果も`x`の値に依らないので、選択されない行の`x`が
  nullでも計算できる。
- 学習データの`predict()`・`augment()`は、選択の有無に関わらず、その`target`が使う列がそろう行に値を出す。
  nullになるのは使う列がnullの行だけで、他の理由ではnullにしない（理由が分からなくならないようにする）。
  `new_data`のnullはエラー。
- `pred_table(threshold=0.5)`は選択式の的中表（学習データの全行）。形はLogit・Probitと同じ
  （`actual`は`selected`の値、列は`predicted_0`・`predicted_1`）。
- 残差は持たない（Tobitと同じ）。

## 5. 追加で触るもの

- `tests/cross_method/`への登録、エラーカタログ、pickle、公開ドキュメント（`usage/`・`api/`・`methods/`と
  `guide/`の表。`guide/validation.md`の分類表の行は、手法の公開と同時に足す）。
- バインディングを足したら、`tests/support/_errors.py`の`UNREACHABLE_CODES`から
  `SELECTION_INDICATOR_CONSTANT`・`EXCLUSION_RESTRICTION_MISSING`を外す。
- `sampleSelection`は`.devcontainer/Dockerfile`で1.2-16に固定している（依存の`mvtnorm`・`VGAM`も固定）。
- 実データはWooldridgeの`mroz`（`lwage`と就業`inlf`）を使う。
- engineの単体テストの参照値は、独立な計算（R）と`sampleSelection`の値をコードに書いたもの。
  `benchmark/nonlinear/references/heckman_engine_values.py`で作り直せる。
- Pythonの照合の参照値は3組: `sampleSelection`（`heckman.json`。内部のProbitの収束条件を渡せないので
  許容誤差は`1e-7`）、独立な計算（`heckman_crosscheck.json`）、`momentfit`（`heckman_momentfit.json`。
  `hc0`とクラスター）。ケースの定義は`benchmark/nonlinear/heckman_cases.py`。

### 5.1 参照実装の挙動（two-step、`sampleSelection` 1.2-16で確認）

合成データで、定義式から組んだ独立の計算と比べた結果。

| 量 | `\|ρ̂\| ≤ 1` | `\|ρ̂\| > 1` |
|---|---|---|
| `γ̂`・`b` | 一致 | 一致 |
| `V_γ`（観測情報行列の逆行列） | 一致 | 一致 |
| `σ̂`・`ρ̂` | 一致 | 丸めない（`ρ̂`が1を超えたまま返る） |
| `V_b` | 一致 | 丸める前の`σ̂`・`ρ̂`で計算する（本パッケージの定義とは標準誤差が大きく違う） |
| `Cov(b,γ̂)` | `NA` | `NA` |

- 方程式をまたぐブロックと、丸める場合の`σ̂`・`ρ̂`・`V_b`は、独立な計算（Probitと最小二乗からの自前計算）と
  照合する。同じ計算を丸めない場合の`sampleSelection`の値と合わせて、計算そのものを確かめる。
- 丸めの違いは、公開ドキュメントの他パッケージとの違いに書く。
- Rの`glm()`のProbitは期待情報行列の共分散を返すので、独立な計算ではそのまま使わない。
- 頑健な共分散の照合は3.2節。

## 6. MLEの着手時に決める項目

- 初期値（two-stepの推定値。`|ρ̂| = 1`の場合の扱い）とソルバー。尤度は大域凹ではない。
- `rho`・`sigma`の信頼区間（係数と同じ`値 ± z·SE`か、`atanh`・`ln`の尺度から変換するか）。
- 分離・退化（`ρ → ±1`、`σ → 0`）の検出とエラー。
- `cov_type`（Tobitと同じ`classical`・`opg`・`hc0`・`hc1`・`cluster`を想定）。
