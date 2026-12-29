# python_package/econometricsmodels/nonlinear/ 実装ノート（Logit/Probit/Tobit/OrderedLogit/OrderedProbit/MultinomialLogit/Heckman）

配下を読み書きすると自動ロードされる。背景は`docs/spec/nonlinear-common.md`6章・10章・11章と各手法のspec。`probit.py`は`logit.py`と、`ordered_probit.py`は`ordered_logit.py`と同型。フィールドの意味はdocstringが正本。

## 確定済みのスコープ（再提案しない）

- **`summary()`は作らない。`*Options`は`_lib`から再輸出する**
- **`predict(new_data=None)`の値は確率（Tobitは`target`ごとの量）でOLSのような点予測ではないと、docstringのNoteに書く。`pred_table()`・`censoring_fit_check()`の新規データ対応は未対応**: 詳細: `logit-spec.md`3.6節。
- **`augment`の列名はLogit/Probitが`"predicted_probability"`、Tobitが`"predicted_{target}"`、順序モデルが`"predicted_probability_<コード>"`**: Tobitを固定名にすると2回目が衝突する。

## Tobit

- **`params`等は末尾に`"sigma"`を含み（`sigma`は`params["sigma"]`）、`x`の`"sigma"`列は`ValidationError`**: 詳細: `tobit-spec.md`2章。
- **`log_likelihood_null`・`lr_statistic`・`pseudo_r_squared`・`pred_table()`は出さず、`wald_*`と`censoring_fit_check()`を出す**: `y`が連続。
- **`target`と`new_data`は独立したキーワード引数（`target`の既定は`"expected_observed"`）。打ち切り境界の検査はengineに任せる**: 詳細: `tobit-spec.md`1章・3.5節。

## 順序モデル

- **`predict()`は`{str(code): 確率の列}`の`dict`で、`target`は付けない（別の量は別メソッド）**: キーがデータで決まる結果は`dict`（ユーザー承認済み）。キーの組み立てはPython側。
- **`pred_table()`は`[{"actual": code, "predicted_<code>": n}]`の`K`行で、予測されないカテゴリの列も0で残す。Logit/Probitも同じ行指向**: `_lib`は行列を返すだけ（ユーザー確認済み）。
- **閾値は`params`の`x`の後ろに`"下|上"`の名前で並ぶ。名前を分解させず`categories`・`cutpoints`・`cutpoint_names`で公開し、`include_intercept`は無い。`x`の列名との衝突はengineが`CUTPOINT_NAME_COLLISION`にするのでPython側で重複して検査しない**
- **`marginal_effects()`は（`x`の列, カテゴリ）ごとの行で、`category`（`int`）を`param_name`の直後に足す。行の組み立ては`_results_utils.category_marginal_effect_rows`**: `_lib`は別のクラス`CategoryMarginalEffectsResult`を返す（`MarginalEffectsResult`のpickleの状態を変えないため）。多項ロジットも同じ行の形・同じ`_lib`のクラス・同じ組み立てで、カテゴリは基準を含む。

## 多項ロジット

- **係数ごとの結果はカテゴリ（`str(code)`。基準を除く）と係数名の入れ子で、`cov_params`は4段。表は`params_table()`の`category`の行、`predict()`は基準を含む`dict`**: 組み立ては`_results_utils.by_category_param`等。手法横断テストで平坦な`params`を前提にするものは、入れ子用の分岐か別の確認を足す。

## Heckman

- **係数ごとの結果は方程式（`outcome`・`selection`・`auxiliary`）と係数名の入れ子で、`_lib`に`param_names`は無い（`outcome_param_names`・`selection_param_names`から組み立てる。ユーザー確認済み）**: `raw.param_names`を前提にする共通ヘルパー・手法横断テストには、方程式用の関数（`_results_utils.equation_*`・`by_equation_param`）か分岐を使う。

## 結果

- **共通の属性は全クラスに足し、`tests/cross_method/test_mle_result_consistency.py`の集合も更新する**
- **統計量のキーは`test_stat`（`stat_dist="normal"`・`stat_df=None`）。`marginal_effects()`の行のキーは`params_table()`と同じ名前（`effect`だけ固有）にし、フィクスチャの`margeff`も同名にする**: 詳細: `nonlinear-common.md`4章。
- **コンストラクタは検証せず、`fit()`で初めて`_lib.fit_*`を呼ぶ**
