# MultinomialLogit 設計ノート

多項ロジット（順序のないカテゴリの最尤推定）の実装前の設計。実装が完了したら`docs/spec/multinomial-logit-spec.md`へ集約する。定義式の正本は、作成後の公開ページ`docs/methods/multinomial_logit.md`にする。

非線形モデルの共通基盤（`docs/spec/nonlinear-common.md`）に乗り、書いていない点は順序モデル（同11章）とLogitに合わせる。

## 1. 公開API

```python
MultinomialLogit(data, y="choice", x=["x1", "x2"],
                 options=MultinomialLogitOptions(base_category=1)).fit()
```

- クラスは`MultinomialLogit`・`MultinomialLogitOptions`・`MultinomialLogitResults`。
- `MultinomialLogitOptions`は`LogitOptions`のフィールドに`base_category: int | None = None`を足したもの（`cov_type`・`include_intercept`・`confidence_level`・`cluster`・`solver`・`max_iter`・`tol`・`raise_on_non_convergence`）。

### 1.1 被説明変数

- 連続した整数コードの数値だけを受け付ける。開始の値は任意。String・Categorical・Enumは受け付けない。
- 欠番はエラー（自動で詰めない。観測の無いカテゴリを隠さない）。
- カテゴリ数は3〜10。2カテゴリはLogit・Probitを使う。
- 順序モデルと同じ`validate_categorical_y`・`validate_consecutive_categories`を使う（上下限だけ別の定数）。エラーの`code`も同じものを再利用する。

### 1.2 基準カテゴリ

- 既定はデータ中の最小コード。`base_category`で変える。
- データに無いコードは`ValidationError`（新しい`code`: `BASE_CATEGORY_NOT_IN_OUTCOME`）。整数以外の型は`TypeError`（`bool`も拒否）。
- 係数は基準カテゴリ以外の`J-1`組。予測確率・的中表・限界効果は基準を含む`J`カテゴリ。

### 1.3 結果の形

方程式（基準以外のカテゴリ）を外側、係数名を内側にした入れ子にする。外側のキーは`str(code)`で`predict()`と同じ。順はカテゴリの昇順。

| メンバー | 型 |
|---|---|
| `params`・`std_errors`・`test_stats`・`p_values` | `dict[str, dict[str, float]]` |
| `conf_int` | `dict[str, dict[str, tuple[float, float]]]` |
| `cov_params` | `dict[str, dict[str, dict[str, dict[str, float]]]]`（`[カテゴリa][係数a][カテゴリb][係数b]`） |
| `param_names` | `list[str]`（方程式の中の係数名。全方程式で共通。切片は`"const"`） |
| `categories` | `list[int]`（基準を含む`J`個） |
| `base_category` | `int` |
| `params_table()` | `list[dict]`。行は（カテゴリ, 係数）の順で、`param_name`の直後に`category`（`int`）を足す |

engineとpybindは平坦な長さ`(J-1)k`のベクトル（カテゴリが外側）で持ち、入れ子はPythonで組み立てる。

他の手法と同じ名前・同じ意味のスカラー: `dep_var_name`・`n_obs`・`df_model`・`df_resid`・`log_likelihood`・`log_likelihood_null`・`lr_statistic`・`lr_p_value`・`lr_df`・`pseudo_r_squared`・`aic`・`bic`・`converged`・`n_iter`・`cov_type`・`solver`・`stat_dist`（`"normal"`）・`stat_df`（`None`）。

`repr`は`results_repr`が平坦な係数を前提にするので、カテゴリの列を持つ形を足す。

### 1.4 メソッド

- `predict(new_data=None)`: `dict[str, Series]`（基準を含む`J`個。名前は`predicted_probability_<code>`）。
- `augment(new_data=None)`: `predicted_probability_<code>`を`J`列足す。衝突は1列も足す前に調べる。
- `pred_table()`: 学習データの`J×J`。同点は小さいコード。予測されないカテゴリの列も0で残す。
- `marginal_effects(at="overall", confidence_level=0.95)`: （`x`の列, カテゴリ）ごとの行。キーは順序モデルと同じ。切片は除き、0/1の列も連続として扱う。
- `marginal_effects_cov(at="overall")`: キーは順序モデルと同じ`"name[code]"`の2段。カテゴリをまたぐ効果の和が0なので行列は特異。

`marginal_effects_cov`だけキーが平坦になる（`cov_params`は入れ子）。行と列は係数ではなく効果（説明変数×カテゴリ）なので、順序モデルと形を揃える。

## 2. 推定

### 2.1 パラメータと最適化

- パラメータは`p = (J-1)k`個（`k`は切片を含む列数）。対数尤度は大域凹。確率は対数空間（log-sum-exp）で計算する。
- 基準カテゴリはカテゴリ番号の割り当てで直接指定して推定する（推定後の変換はしない）。
- `newton`（既定）・`bfgs`・`lbfgs`。`tol`の意味と既定はLogitと同じ。
- 標準化はLogitと同じ（切片ありは中心化と尺度、切片なしは尺度だけ）を方程式ごとに適用する。共分散の逆変換は、同じ変換を対角ブロックに並べる。
- 初期値は傾き0。切片ありは`ln(n_j / n_base)`、切片なしは0。

### 2.2 `cov_type`と推論

- `classical`・`opg`・`hc0`・`hc1`・`cluster`。z検定。
- 小標本補正の`k`は総パラメータ数`p`。`hc1`・`opg`・`cluster`は`n > p`を要求する。
- クラスター数は傾きの総数`q = (J-1)(k - k_constant)`より多いことを要求する。

### 2.3 適合度

- 帰無モデルは切片だけのモデル（`log_likelihood_null_from_counts`）。
- `df_model = lr_df = (J-1)(k-1)`、`df_resid = n - p`、`aic`・`bic`は`p`を数える。
- `include_intercept=False`でも同じ式にする（Logitと同じ。帰無モデルが入れ子でない点も同じ注意を公開ページに書く）。`(J-1)(k-1) = 0`なら`lr_df`は`None`。

### 2.4 検査の順序

`confidence_level` → `max_iter` → `tol` → 整数 → カテゴリ数 → 欠番 → `base_category` → 観測数（`n ≤ k`。`hc1`・`opg`・`cluster`は`n ≤ p`も） → クラスター数 → 定数の`y` → ランク → 最適化 → 分離。

- 列の役割の検査（`x`が空・重複・`"const"`の衝突）は、`extract_mle_columns`の順のまま。
- 定数の`y`は、切片の有無に関わらず`OUTCOME_CONSTANT`（カテゴリの数で判定する。順序モデルと同じ）。
- ランク落ち（切片ありの定数列を含む）は、Logitと同じ`DESIGN_MATRIX_SINGULAR`。

### 2.5 分離検出

他の離散選択モデルと同じく必須。有限の最尤推定量が無い条件は、`d_base = 0`として、全観測`i`と全`j ≠ y_i`で`x_i'(d_{y_i} - d_j) ≥ 0`を満たす`d ≠ 0`が存在すること（基準の選び方に依らない）。`separation/multinomial.rs`に行の作り方を置き、既存の制約生成LPを使う。

LPの変数は`(J-1)k`個で、行は観測ごとに`J-1`本。回帰テストで確かめてあるのは約50変数まで。

**今の単体法（`DenseSimplex`、主問題）は遅い**（2026-12-26の試作。多項の行だけを足して実測）: 180変数（`J=10`・`k=20`）は数値的には解ける（102回で失敗0）が、分離の無いデータが`n=10,000`で約2秒、境界に近いデータは十数秒以上、全観測の完全分離は`n=100,000`で約400秒かかる。変数が270なら8秒、540なら約600秒。制約生成の定数を変えても改善しない。

**決定: 多項ロジットの分離検出は双対の形で解く。2値・順序・Tobitは`DenseSimplex`のままにする**（2026-12-26）。全モデルの置き換えは試作して取りやめた（下の「既知の弱点」のとおり、悪条件のデータで今の単体法より失敗が多い）。

双対の形（試作で確かめたもの）:

- `λ ≥ 0`で`Σ τ_r λ_r + ‖c + U'λ‖₁`を最小化する（`U`は単位長の行、`c`は行の和）。単体乗数の符号を反転したものが`θ`で、分離の判定は今と同じ（最大マージン`> 1e-6`）。
- 基底の逆行列（変数の数の正方行列）を持つ改訂単体法で、100回ごとに再分解する。残差の変数は0を通り越せる（長いステップの比検定）。制約の追加は列の追加なので、前の基底から続けられる。
- `τ_r`は、今の右辺の摂動と同じ大きさ（`1e-11`〜`2e-11`）にする。**付けないと、ほぼ分離を分離とする今の境界が変わる**。
- **`c`の成分ごとに、符号の向きの`1e-9`級の摂動を足す**。無いと、`c`の多くが0のLPで最初の基底が退化し、ピボット上限まで終わらない。
- **最適と判定した基底の`λ`が非負であることを確かめる**。比検定は負の値を0として扱うので、確かめないと、最適でない解で「分離なし」と判定しうる。

試作の実測（releaseビルド、1スレッド。最初の作業集合を`max(4p, 256)`行、1ラウンドに足す行を`max(64, p)`本にしたとき。`p`は変数の数）:

| 条件 | 時間 |
|---|---|
| 180変数、`n=1,000〜100,000`（分離の有無を問わない21ケース） | 0.5〜1.7秒（完全分離の`n=100,000`だけ3.4秒） |
| 分離なし、`n=10,000`、270・360・540・720変数 | 3・8・39・108秒 |
| 完全分離、`n=10,000`、270・360・540変数 | 7・18・90秒 |

- **定数**: 2値・順序の今の定数（128行・64本）のままだと、180変数の分離なしが1.5〜2.4秒になる。作業集合は2,000行を超えるので、今の上限も使えない。多項は別の定数にする。
- **判定**: 多項のデータは全制約のLP（scipyのHiGHS）と56件で一致。
- **中心化**: 切片ありでは、順序モデルのように行を中心化する（平均の大きい列がある場合に速い。`n=10,000`が2.8秒→0.5秒）。切片なしでは中心化できない。
- **行の実装**: `BLOCK_ROWS`（2048）は`J-1`で割り切れないことがあるので、`margins_into`はブロックの境界で観測が分かれる場合を扱う。
- **置き場所**: 列生成で基底を引き継ぐので、`LinearProgramSolver`トレイト（1つのLPを解く）には乗らない。分離検出の側に別の部品として置く。

**悪条件のデータは今の単体法で解き直す。解き直すのは変数150個まで**（2026-12-26）。ほぼ同じ列があるデータでは、双対が数値的に完了しないことがあるので、失敗したときだけ`DenseSimplex`で最初から解き直す。解き直しも失敗するか、変数が151個以上なら`SEPARATION_CHECK_FAILED`。

実装版の測定（`J`と説明変数の数を6通り、`n`は200と2,000、傾きの強さ4通り、種3つ。変数は9〜88個。「相対差」はほぼ同じ列と元の列の差。各約110件）:

| 相対差 | 双対の失敗 | `DenseSimplex`の失敗 | 両方の失敗 |
|---|---|---|---|
| 同じ列なし | 0 | 0 | 0 |
| `1e-5` | 7 | 1 | 0 |
| `1e-6` | 14 | 0 | 0 |
| `1e-7` | 17 | 0 | 0 |
| `1e-8` | 23 | 0 | 0 |

どちらも失敗しなかったケースの分離の判定は一致した。上の格子では両方の失敗は無かったが、別の格子（レビューで実施。3,456件、変数63個以下）では9件あった。すべてほぼ同じ列があるデータで、`SEPARATION_CHECK_FAILED`は無くならない。双対の修復策（負の`λ`の入れ替え・許容幅の緩和・摂動を変えた解き直し）は、残る失敗があるので採らない。

変数の上限の根拠（`J=10`・`n=2,000`、相対差`1e-8`。双対が失敗した場合の解き直し）:

| 変数 | 解き直した件数 | 成功 | 解き直しの時間 |
|---|---|---|---|
| 90・108 | 7 | 7 | 0.2〜1.6秒 |
| 144 | 2 | 2 | 3〜46秒 |
| 180 | 1 | 0 | 141秒で失敗 |
| 288 | 1 | 0 | 971秒で失敗 |

144変数以上は件数が少ないので、上限は目安。

閾値は今の`1e-6`のまま（区間で分かれるデータに重なりを足すと、重なり`1e-3`以上は分離なし、`1e-7`以下は分離あり）。

## 3. 構成

- engine: `nonlinear/multinomial_logit.rs`（ファサード）＋`multinomial_logit/`（`input.rs`・`fit.rs`・`problem.rs`・`fitted.rs`・`marginal_effects.rs`）。
- `MultinomialLogitInput::from_columns`が`include_intercept`と`base_category`を持つ（Tobitの打ち切り境界と同じ扱い。`MleFitOptions`は共通のまま）。値の検査は`fit`。
- スコアは`ScoreRows`で行ブロックごとに供給する。
- 限界効果`P_j(β_jm - Σ_l P_l β_lm)`は、共通骨格`g = w·β_m`の形にならない。ヤコビアンはこの手法で作り、`(効果, J, cov)`から推論統計量を組み立てる部分を`marginal_effects_from_w_s`から切り出して共有する（実装済み: `marginal_effects_from_jacobian`。結果の型は順序モデルと共通の`CategoryMarginalEffects`、`_lib`では`CategoryMarginalEffectsResult`）。
- pickleは順序モデルと同じ形（`y`・`x`は`source_data`から作り直し、`categories`・`base_category`は状態に持つ）。

## 4. テストの方針

- 主リファレンスはstatsmodels `MNLogit`、クロスチェックはR `nnet::multinom`＋`sandwich`。
- statsmodels（0.15.0）の`HC1`は`HC0`と同じ値なので、`hc1`はRと、`hc0`に`n/(n-p)`を掛けた値で照合する。
- statsmodelsの基準は最小コードなので、`base_category`の指定はコードを並べ替えたデータと照合する。
- 切片なしの`df_model`はstatsmodelsも`(J-1)(k-1)`で、2.3と一致する。
- 限界効果はstatsmodels `get_margeff`とR `marginaleffects`。どちらも効果・標準誤差・z値・p値・信頼区間を全シナリオ×`cov_type`で照合した（実装済み）。
- R `nnet::multinom`の点推定はBFGSで1e-7〜1e-6に止まるので、解析的なHessianと`estfun`のスコアでNewtonの仕上げをする（1回で1e-9に入る）。`vcov.multinom`の擬似逆行列は`large_means`でSEが壊れるので`solve`を使う。`scale_variance`は尺度を戻して推定する。`marginaleffects`は列を平均0にずらしたモデルで評価する（0/1の列の離散差分と、平均の大きい列の数値微分の誤差を避ける）。
- 実データはwooldridge `alcohol`の`status`（3カテゴリ、n=9,822）。`keane`はパッケージに無い。個体や州の列が無いので、クラスターは年齢（35群）。
- `tol`のdocの`bfgs`/`lbfgs`と`newton`の差の目安は`4e-6`（実測の最大3.5e-6）。
- 参照値との照合は絶対誤差の下限を置かない（`scale_variance`の係数は約1e-7、限界効果は約1e-9で、下限があると照合が効かない）。既定の`tol`の`newton`は相関の強い設計や係数の多い設計で最尤点の手前に止まるので、`moderate_multicollinearity`・`high_condition_number`・`k_max`・`many_regressors`の4つは`tol=1e-8`で照合する。
- IIA仮定の検定（Hausman-McFadden）はv1の対象外。
