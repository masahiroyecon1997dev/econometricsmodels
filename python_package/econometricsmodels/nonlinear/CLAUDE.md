# python_package/econometricsmodels/nonlinear/ 実装ノート（Logit/Probit/Tobit/OrderedLogit/OrderedProbit）

このファイルは `python_package/econometricsmodels/nonlinear/` 配下のファイルを読み書きするときだけ自動ロードされる。ここに書くのは「削除するとClaudeが同じ間違いを繰り返す」レベルの既知の罠と確定済みの判断のみ。詳細は`docs/spec/nonlinear-common.md`6章・10章・`docs/spec/logit-spec.md`・`docs/spec/probit-spec.md`・`docs/spec/tobit-spec.md`（順序モデルは`docs/spec/nonlinear-common.md`11章と`ordered-logit-spec.md`・`ordered-probit-spec.md`）が正本。`probit.py`は`logit.py`と、`ordered_probit.py`は`ordered_logit.py`と同型（クラス・フィールド・メソッドの構成が同じ）で、`tobit.py`・`ordered_logit.py`は同じ骨格に下の差分を足したもの。

**エントリの書式**: `**ルール（してはいけないこと）**: 理由を1〜2行。回帰ガード: テスト名。詳細: specの節`。

## 確定済みのスコープ（再提案しない）

ユーザー承認済みで見送り・決定が確定している。「使いやすさ」を理由に再提案しない（`linear/CLAUDE.md`と同じ運用）。

- **`summary()`は実装しない。`LogitOptions`/`ProbitOptions`/`TobitOptions`/`OrderedLogitOptions`/`OrderedProbitOptions`は`_lib`から再輸出する**: OLSと同じ。
- **`predict(new_data=None)`はOLSと同じシグネチャ・`None`の意味で、戻り値は観測順の`list[float]`（順序モデルだけは下の「順序モデル（OrderedLogit・OrderedProbit）固有」の`dict`）。ただし値は確率（Tobitは`target`ごとの量）で、OLSのような点予測ではないことをdocstring（Note節）に明記する**: OLSからの類推で誤解されやすい。`pred_table()`・`censoring_fit_check()`の新規データ対応は未対応。詳細: `docs/spec/logit-spec.md`3.6節、`docs/spec/tobit-spec.md`3.6節。
- **`augment(new_data=None)`の列名は、Logit/Probitが固定の`"predicted_probability"`、Tobitが`"predicted_{target}"`、順序モデルが`"predicted_probability_<コード>"`（`K`列、下の「順序モデル固有」）**: Tobitを固定名にすると複数の`target`を積み上げる2回目が列名の衝突で失敗する。詳細: `docs/spec/nonlinear-common.md`10章。

## Tobit固有

- **`params`・`std_errors`・`test_stats`・`p_values`・`conf_int`・`params_table()`は末尾に`"sigma"`を含む（`sigma`プロパティは`params["sigma"]`と同値）。`x`に`"sigma"`という列名があれば`ValidationError`**: `engine_pybind`の`TobitResult`が`param_names`に`"sigma"`を足して`(k+1)`長にしているので、Python側は`dict(zip(...))`するだけ。詳細: `docs/spec/tobit-spec.md`2章。
- **`log_likelihood_null`・`lr_statistic`・`pseudo_r_squared`は提供せず、`wald_statistic`/`wald_p_value`を提供する。`pred_table()`の代わりに`censoring_fit_check()`（`category`・`observed_rate`・`model_implied_rate`の`list[dict]`）**: `y`が連続で的中表は意味を持たない。詳細: `docs/spec/nonlinear-common.md`5章、`docs/spec/tobit-spec.md`3.6節。
- **`predict()`/`marginal_effects()`/`augment()`は`target`（`"expected_latent"`・`"expected_observed"`・`"prob_uncensored"`・`"expected_uncensored"`、既定`"expected_observed"`）を取り、`target`と`new_data`は独立したキーワード引数**: 詳細: `docs/spec/tobit-spec.md`3.5節・3.6節。
- **打ち切り境界の検査（両方`None`・`lower >= upper`・非有限・`y`が境界外・非打ち切り観測が0件）はengineが`ValidationError`にし、Python側で重複して検査しない**: 詳細: `docs/spec/tobit-spec.md`1章。
- **完全な多重共線性は`solver`によらず`fit()`冒頭のランクチェックが`ComputationError`にするので、検出経路を`solver`でparametrizeしなくてよい。ただし非既定の`solver`の文字列×特異な入力×`ComputationError`のAPI境界テストは残す**: `solver`の文字列のパースと配線は`solver`ごと。詳細: `docs/spec/nonlinear-common.md`1.4節。

## 順序モデル（OrderedLogit・OrderedProbit）固有

- **`predict()`は`{str(code): 観測順の確率}`の`dict[str, list[float]]`（`categories`の昇順）。`target`は付けず、形を変える量（クラス・累積確率）が要るときは別メソッドで足す**: キーがデータで決まる結果は`dict`という2章の規則の適用（ユーザー承認済み）。`_lib`は`K`本の列を返すだけで、キーの組み立てはこのモジュールの責務。`augment()`の列は`"predicted_probability_" + キー`（`K`列）。
- **`pred_table()`は引数なしで、`[{"actual": code, "predicted_<code>": n, ...}, ...]`（`K`行・各行`K`列、`categories`の順）**: 予測されないカテゴリの列も0で残す（statsmodelsも同じ。statsmodelsとの違いは、0始まりの位置のラベルと`All`の合計の行・列が無いこと）。
- **閾値は`params`等に`x`の列の後ろで並び、名前は`"下側のコード|上側のコード"`。名前の文字列を分解させず、`categories`・`cutpoints`・`cutpoint_names`で構造を公開する**: `x`の列名との衝突はengineが`CUTPOINT_NAME_COLLISION`にするので、Python側で重複して検査しない。`include_intercept`は無い（閾値が切片の役割をする）。
- **`marginal_effects()`はまだ無い（別タスク）**: `tests/cross_method/test_mle_result_consistency.py`は`marginal_effects`を手法固有の集合で扱っている。実装したら共通の集合へ戻す。

## 結果

- **`LogitResults`/`ProbitResults`/`TobitResults`/`OrderedLogitResults`/`OrderedProbitResults`に共通の属性を足すときは全クラスに足し、`tests/cross_method/test_mle_result_consistency.py`の集合も更新する**: 公開属性の集合（共通＋手法固有、ラッパーと`_raw`の両方）をこのテストが固定している。
- **`params`等は係数名→値の`dict[str, float]`、行指向は`params_table()`で、統計量のキーは`test_stat`に統一する（z検定なので`stat_dist="normal"`・`stat_df=None`）**: 詳細: `docs/spec/nonlinear-common.md`4章。
- **`marginal_effects()`の行のキー（`param_name`・`effect`・`std_error`・`test_stat`・`p_value`・`conf_lower`・`conf_upper`）は`params_table()`と同じ統計量名にし、ベンチマークのフィクスチャJSON（`margeff`）のキーも同名で、テストで読み替えない**: `effect`だけ限界効果固有。
- **Logit/Probitの`pred_table()`は`[{"actual": 0, "predicted_0": .., "predicted_1": ..}, {"actual": 1, ...}]`の行指向`list[dict]`で返し、ラベル付けはこのモジュールの責務**: `_lib`は2×2の`Vec<Vec<f64>>`（`table[actual][predicted]`）を返すだけ。行指向の`list[dict]`慣習を優先した（ユーザー確認済み）。
- **コンストラクタは引数を保持するだけで検証せず、`fit()`で初めて`_lib.fit_*`を呼ぶ**: OLSと同型。

## テスト

- **各手法のテストは`test_<手法>_api.py`（構造・API）・`test_<手法>_validation.py`（エラーパス）・`test_<手法>_reference.py`（主リファレンス）・`test_<手法>_crosscheck.py`（R）に分ける。Tobitのapi・validationは`tests/conftest.py`の`censored_dataset`（`y=0`で左打ち切り）を使う**: OLS/WLSと同じ分担。
- **OrderedLogit・OrderedProbitのテストの本体は`tests/support/_ordered_choice_checks.py`に1つだけ置き、`test_ordered_{logit,probit}_*.py`は手法（`OrderedChoiceModel`）を渡す薄いラッパーにする（片方のファイルにだけテストを足さない）。フィクスチャの生成も`benchmark/nonlinear/fixtures/_ordered_fixtures.py`の共有ビルダー**: 両手法の違いはリンクと許容誤差だけ。Logit/Probitの`_binary_choice_checks.py`と同じ形。
