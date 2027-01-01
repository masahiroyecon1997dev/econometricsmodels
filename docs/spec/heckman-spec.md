# Heckman 仕様書

Heckmanの標本選択モデル（Tobit II型）の確定済み仕様。`engine/src/nonlinear/heckman.rs`（ファサード）と
`heckman/`・`engine_pybind/src/nonlinear/heckman/`・`python_package/econometricsmodels/nonlinear/heckman.py`
として実装済み。非線形モデルの共通基盤（[`nonlinear-common.md`](./nonlinear-common.md)）に乗り、書いていない点は
Tobit・Probitと同じ。推定量（two-stepと最尤推定）・共分散・検定・予測・限界効果の定義式の正本は公開ページ
[`docs/methods/heckman.md`](../methods/heckman.md)で、ここには重複させず、判断の理由と実装上の注意を置く。

## 1. 公開API

`Heckman(data, y, x, selected, x_select, options=HeckmanOptions(...)).fit() -> HeckmanResults`

- 4つの列はどれも必須なので`data`の後ろに置く（[`api-conventions.md`](./api-conventions.md)）。段階ではなく方程式の
  役割で名付ける（MLEには段階がない）。`x`と`x_select`は重なってよい。
- 1クラスで、推定量は`HeckmanOptions.estimator`で選ぶ（`"two_step"`が既定、`"mle"`）。既定をtwo-stepにするのは、
  MLEが小標本で境界解になりうるため。
- `include_intercept`は1つで両方の式に効く。`solver`・`max_iter`・`tol`・`raise_on_non_convergence`は、two-stepでは
  1段目のProbitに、MLEでは同時尤度にだけ効く（MLEの初期値を作るtwo-stepは既定の設定で走らせる。利用者の設定は
  推定したい最適化に向けたもので、初期値の失敗で結果が変わらないようにする）。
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
- **2段目と共分散は、選択式の説明変数を標準化した座標で計算し**、選択式の共分散を最後に元の尺度へ戻す。元の尺度の
  `V_γ`は切片の分散が説明変数の平均の2乗で大きくなり、`ΔZ`との2次形式が桁落ちするため（平均が標準偏差の`1e9`倍の
  列で、逆ミルズ比の係数の標準誤差が桁違いになる）。
- **限界効果のデルタ法も、`γ`を標準化した座標の共分散（`HeckmanFitted`の`cov_standardized`）で求める**。
  元の尺度の`cov_params`の`γ`のブロックは同じ理由で桁落ちする。`β`の傾きは元の尺度でも桁落ちしないので、
  置き換えるのは`γ`だけ。共分散は、two-stepでは2段目の計算の座標のまま、MLEでは最適化の座標からの逆変換で
  `γ`のヤコビアンを恒等行列にして作る。

## 4. 結果の形

- 係数ごとの量は、方程式（`outcome`・`selection`・`auxiliary`）を外側にした入れ子の`dict`。`param_names`は式ごとに
  名前が違うので、多項ロジットのような`list[str]`ではなく方程式をキーにした`dict`。`params_table()`は他の手法と同じ
  行指向の表に`equation`の列を足す。
- `sigma`・`rho`はスカラーのプロパティ。two-stepでは標準誤差を出さない。MLEでは`params["auxiliary"]`の
  `rho`・`sigma`でもあり、標準誤差を持つ。`rho`・`sigma`の信頼区間は係数と同じ`値 ± z·SE`（Tobitの`sigma`・
  `sampleSelection`と同じ）。
- モデル全体の統計量は、方程式ごとではなく1組。`df_resid`は、1段目が`n_obs - k_select`、2段目が
  `n_selected - k_x - 1`で1つの値が無いので`None`。MLEは`n_obs - (k_x + k_select + 2)`。対数尤度・情報量規準はMLEだけ。
  疑似R²・自由度調整済みR²は持たない。
- 全体のWald検定はアウトカム式の傾きだけ（切片と逆ミルズ比を除く）。選択式の傾きの検定は作らない。
- **選択バイアスが無い検定は`fit()`で計算してプロパティにする**（推定量の識別に属する検定。CLAUDE.md 2章）。
  MLEは`atanh ρ`のWald検定で、LR検定は出さない（頑健な共分散と合わない）。
- **検定分布はz**。two-stepは`λ`が推定値で誤差も不均一なので、有限標本で厳密なt分布は係数に無い。`ρ = 0`の下で
  逆ミルズ比のt値が厳密に`t(n1 - k_x - 1)`に従うのは素のOLSの標準誤差を使う場合で、本パッケージは係数表と同じ補正済み
  （または頑健な）標準誤差を使うので当てはまらない。
- 残差は持たない（Tobitと同じ）。
- 学習データの`predict()`・`augment()`のnullは、`target`が使う列がnullの行だけにする（理由が分からなくならない
  ように、他の理由ではnullにしない）。`new_data`のnullはエラー。
- 限界効果の`at`の代表点は全行で取る。どの`target`の限界効果も`x`の値に依らないので、選択されない行の`x`がnullでも
  計算できる。

## 5. 最尤推定の判断

- **内部の最適化変数は`(γ, β, atanh ρ, ln σ)`**で、両方の式の設計行列を標準化して直交座標に移し、`y`を2の冪で割る
  （`common/scaled_design.rs`・`common/standardize.rs`。Tobitと共有）。共分散は座標の上で求め、デルタ法で
  `(β, γ, ρ, σ)`に戻す。
- **初期値はtwo-stepの推定値**。`|ρ̂|`が0.99を超える場合は内側へ寄せる（`±1`では`atanh ρ`が無限大）。
- **`ρ → ±1`は分離と同じ扱い**: `|atanh ρ̂| > 8`（`|ρ̂| > 0.9999998`。収束の有無によらない）なら
  `SELECTION_CORRELATION_AT_BOUND`。`raise_on_non_convergence=false`なら`converged=false`で返し、打ち切った点で
  共分散が計算できないときは同じエラーにする。
  - 参照実装（`sampleSelection`）で各40回推定すると、`|ρ̂| > 0.999`は`n=100`・`ρ=0.95`で19回、`n=50`・`ρ=0.9`で
    25回、`n=200`・`ρ=0`で0回で、小標本・高相関では珍しくない。
  - 閾値は模擬データの`|atanh ρ̂|`の実測（`n`=50〜1000、真の`ρ`=0〜0.999、7条件×300seed、`max_iter`=35）から。
    収束した解は全て6未満、`newton`で収束しなかった点は640件中638件が10以上。反復が足りないだけの内点の解
    （`≈ 2`で37反復）も非収束と区別される。収束しない点は実際に境界解で、`sampleSelection`が`|ρ̂| < 0.999`で止まる
    例でも本実装の方が対数尤度が高かった（91件）。
  - **限界**: `bfgs`・`lbfgs`は境界へ向かう途中でline searchが失敗することがあり（`max_iter`=300で2100件中
    200〜700件）、停止点が無いので境界解と判定できず`LINE_SEARCH_FAILED`になる。`newton`にはline searchが無い。
- **収束は2階条件も要る**: 同時尤度は鞍点を持ち、勾配だけの収束判定は鞍点でも通る（`cov_type="opg"`は
  Hessianを使わないので、そのまま推定値として返ってしまう）。どのsolverでも、停止点のコストHessianが正定値で
  なければ非収束にする。
- **`newton`は、内点の極大に着かなければやり直す**（`fit_mle.rs`の`optimize_likelihood`）。1回目は他の手法と同じ
  生のステップで、停止点が鞍点・境界・非収束（または最適化がエラー）なら、同じ初期値から、Hessianが正定値でない点で
  正定値にしたステップだけを使って解き直す（`run_solver_keeping_problem_avoiding_saddles`）。やり直しが内点の極大なら
  それを返し、そうでなければ1回目の結果を返す（1回目が鞍点のときは、境界解などのやり直しの結果を返す）。
  やり直しがエラーで終わったときは1回目の結果を返す。
  - 模擬データ（`n`=20・30・50・100、`ρ`=0・0.5・0.9、各400seed）で、生のステップだけでは鞍点が43件
    （`opg`で推定値として返る）、`newton`が失敗して`bfgs`は解ける標本が13〜15件あった（`n`=20〜50、各1200件中）。
    やり直しを入れると鞍点は0件、後者は4〜7件になり、生のステップで解けていた標本の結果は変わらない。
  - **正定値にしたステップを最初から使わない理由**: 解ける標本がかえって減る（`n`=20で328→295件等）。不定符号の点
    から対数尤度が上がる方向は境界に向かうことが多く、生のステップの方が内点の極大に着く。ステップ幅の上限や固有値の
    絶対値を使う形も同じ傾向だった。
- **尤度が多峰なら、two-stepの初期値から達した局所解を返す**（公開ページに明記する）。模擬データ各200回で、収束した
  内点解より高い尤度が`ρ → ±1`側などにあった割合は、`n=50`・`ρ=0.9`で約27%、`n=100`・`ρ=0.9`で約6%、
  `n=200`・`ρ=0.9`で約1%、`n=100`・`ρ=0`で1.5%、`n=500`で0件。境界側の点は退化した解で推定値として使いにくく、
  `sampleSelection`も初期値からの局所最適化である。境界側も探索するオプションはGitHub Issueで検討する。
- 選択の分離は最適化の前にLPで判定する（完全分離の発散点では計算できないので、`raise_on_non_convergence=false`でも
  エラーになることがある）。
  - **判定が数値的に完了しないときは分離と同じ扱いにしない**（`raise_on_non_convergence=false`）: `converged=false`に
    するだけで`newton`のやり直しは行う。後の計算が失敗したら`SEPARATION_CHECK_FAILED`を返し、`ρ`が境界に達して
    いれば、停止点で確かめた事実である`SELECTION_CORRELATION_AT_BOUND`を優先する。元の失敗の原因は利用者に
    見えなくなるが、分離でないと確認できていないのでそちらを知らせる（LPの失敗は実測のデータで起きていない）。
- 小標本補正の`n`は全行数、パラメータ数は`k_x + k_select + 2`（Tobitと同じ形）。`opg`はtwo-stepでは受け付けない。

## 6. テスト

- **engineの単体テストの参照値**は、独立な計算（R）と`sampleSelection`の値をコードに書いたもの。
  `benchmark/nonlinear/references/heckman_engine_values.py`で作り直せる。
- **two-stepのPythonの照合の参照値は3組**（最尤推定は6.2）。ケースの定義は`benchmark/nonlinear/heckman_cases.py`（生成スクリプトとテストが共有）。
  許容誤差は`tests/support/common/_tolerances_nonlinear.py`と`docs/guide/verification.md`。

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

### 6.1 `sampleSelection` 1.2-16との違い（two-step）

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

### 6.2 最尤推定の照合

| フィクスチャ | 参照 | 確かめるもの |
|---|---|---|
| `heckman_mle.json` | R `sampleSelection`（`method = "ml"`）と`sandwich` | 全`cov_type`の係数・共分散と対数尤度 |
| `heckman_mle_crosscheck.json` | Rで定義の尤度を直接最大化する独立の計算 | 上に加えて推論の表・情報量規準・検定・限界効果・予測・的中表 |

- ケースからは、境界解になる2シナリオと、尤度が多峰で参照実装が内点解に達しない`truncated_positive`を除く。
- `sampleSelection`は勾配の閾値を`1e-10`にする（`1e-12`だと列の単位が大きいデータで丸め誤差に埋もれて反復の上限に
  達する）。`vcov`の特異判定の閾値（`eigentol`）も下げ、`sandwich`・`vcovCL`には逆行列を明示して渡す（列の単位が
  大きいだけの行列を特異とみなして`NA`を返すため）。
