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

**要確認（実装の最初に試す）**: LPの変数は`(J-1)k`個で、行は観測ごとに`J-1`本。回帰テストで確かめてあるのは約50変数まで。`J=10`・`k=20`では180変数になるので、数値的に完了するかと時間を先に測る。行の尺度と閾値もこのモデルで較正する。

## 3. 構成

- engine: `nonlinear/multinomial_logit.rs`（ファサード）＋`multinomial_logit/`（`input.rs`・`fit.rs`・`problem.rs`・`fitted.rs`・`marginal_effects.rs`）。
- `MultinomialLogitInput::from_columns`が`include_intercept`と`base_category`を持つ（Tobitの打ち切り境界と同じ扱い。`MleFitOptions`は共通のまま）。値の検査は`fit`。
- スコアは`ScoreRows`で行ブロックごとに供給する。
- 限界効果`P_j(β_jm - Σ_l P_l β_lm)`は、共通骨格`g = w·β_m`の形にならない。ヤコビアンはこの手法で作り、`(効果, J, cov)`から推論統計量を組み立てる部分を`marginal_effects_from_w_s`から切り出して共有する。
- pickleは順序モデルと同じ形（`y`・`x`は`source_data`から作り直し、`categories`・`base_category`は状態に持つ）。

## 4. テストの方針

- 主リファレンスはstatsmodels `MNLogit`、クロスチェックはR `nnet::multinom`＋`sandwich`。
- statsmodels（0.15.0）の`HC1`は`HC0`と同じ値なので、`hc1`はRと、`hc0`に`n/(n-p)`を掛けた値で照合する。
- statsmodelsの基準は最小コードなので、`base_category`の指定はコードを並べ替えたデータと照合する。
- 切片なしの`df_model`はstatsmodelsも`(J-1)(k-1)`で、2.3と一致する。
- 限界効果はstatsmodels `get_margeff`とR `marginaleffects`。対応する範囲は、テスト作成時に確かめる。
- IIA仮定の検定（Hausman-McFadden）はv1の対象外。
