---
paths:
  - tests/**/*
---

# テストファイルの構成（tests/）

テスト方針の全体は`testing-policy.md`。ここは`tests/`のファイル分け・見出し・命名の規約。

## テストファイルの構成規約

手法ごとのテストは、次の4種類のファイルに分ける（`tests/<系統>/test_<手法>_*.py`）。手法が増えても同じ構成・命名に揃える。

- **ファイル = 結果別**:
  - `_api.py`: 成功パスの構造・結果型・オプション反映。
  - `_validation.py`: `ValidationError`/`ComputationError`の境界を確認するテスト。入力・オプションを弾くテストは、拒否する別名の確認（`cov_type="nonrobust"`の拒否等）も含めてこちらに置く。境界の反対側の成功パス（分離と誤検出しない、境界ちょうどで収束する等）も、境界のテストと対にして同じ見出しの下に置く（離すと、境界のどちら側を何が守っているかが読み取れなくなるため）。
  - `_reference.py`: 主リファレンス（statsmodels/linearmodels/R `AER`等）との数値照合。
  - `_crosscheck.py`: 独立実装（R）との数値照合。
- **見出し = 機能別**（`# ── predict() ──`のようなセクション見出し）。見出しの文言と並び順は次のとおりに揃える（該当する機能がある手法のみ）。1ファイルが大きくなっても、見出しの軸（機能別）を結果別に変えない。
  - `_api.py`: 「成功パス・結果型」「API構造」「オプションの反映」「predict()」「augment()」「pred_table()」「censoring_fit_check()」「marginal_effects()」の順。手法固有の見出し（`fixed_effects`・ハウスマン検定・OLSとの不変条件・`hac_bandwidth_used`等）はこれらの後ろに置く。
    - 手法固有の見出しの並びは、手法固有の機能（`fixed_effects`・ハウスマン検定・OLSとの不変条件・IVの`GMM（estimator="gmm"）`等）→「統計的健全性チェック（クラスターSE）」→ HAC/DKの実使用値（「HACの実使用値（hac_bandwidth_used）」「Driscoll-Kraayバンド幅の実使用値（dk_bandwidth_used）」）の順。HAC/DK/GMMのテストを「成功パス・結果型」に置かない。
    - 見出し内の並びは、手法間で共通のテストを先頭に同じ順で置き、手法固有のテストを後ろに置く（同名のテストが手法ごとに別の位置にあると、抜けに気づけないため）。「成功パス・結果型」は`test_fit_succeeds_and_returns_<手法>_results`→`test_default_options_use_*`→その他。「API構造」は手法固有の構造（FE/REの`n_groups`、Tobitの`sigma`、順序モデルのカテゴリと閾値、IVの第一段階等）だけを置く。全手法に共通の構造（`param_names`・`params_table()`・`conf_int`・`params`等のキー・`n_obs`・`dep_var_name`）は`tests/cross_method/test_result_structure.py`の`CASES`が1か所で覆うので、`_api.py`に書き写さない。「オプションの反映」は`test_cov_type_is_case_insensitive`→`test_confidence_level_changes_interval_width`→`test_include_intercept_false_*`→HACのオプション→solver等のその他のオプション。
  - `_validation.py`: 「ValidationError（入力データ）」「ValidationError（predict()のnew_data）」「ValidationError（augment()）」「ValidationError（オプション）」「ValidationError（marginal_effects()）」「ComputationError」「例外クラスの継承」の順。入力データを主題で分ける場合は「ValidationError（入力データ: 重み列）」のように`入力データ:`に続けて主題を書く。「使われないオプション」は「ValidationError（オプション）」の下に置く。
  - `_reference.py`/`_crosscheck.py`: 「凍結フィクスチャとの数値照合（合成データ）」「凍結フィクスチャとの数値照合（オプション）」「凍結フィクスチャとの数値照合（実データ）」の順（FE/REのように実データを特定する場合は「（実データ: Wooldridge wagepan）」と書いてよい）。凍結フィクスチャを使わない照合（ライブ statsmodels 等）はその後ろに「ライブ <リファレンス> との照合」として置く。見出しが1つだけのファイルにも付ける。
    - 合成データ節の並びは、ベースライン → `predict`（あれば）→ クラスター（`cluster` → `cluster_imbalanced` → `cluster_g2`/`g3` → `cluster_ill_conditioned`）→ HAC → 手法固有のシナリオ（`multi_endog`・`df1`・`weight_in_x`等）。オプション節は`no_intercept`/`include_intercept_false` → `confidence_level` → solver/method（クラスター・HAC付きの組み合わせは単独の直後）。
    - テスト名は`test_<シナリオ>_matches_<参照名>`。ベースライン（合成データの標準シナリオ）はシナリオを省き`test_matches_<参照名>`とする（`synthetic_`は付けない。FEの1-way/2-wayは`test_matches_<参照名>_one_way`/`_two_way`）。切片なしのオプションは`no_intercept`、solverの指定は`solver`（`method`にしない）で表す。
    - FE/REの「境界値」節は合成データ節の後・実データ節の前に置く。ハウスマン検定などの手法固有の主題の節は実データ節の後ろに置く。
  - `tests/cross_method/`の横断テスト: 見出しは論点別（例: 既定の`cov_type`、`cov_type`連動、不均衡パネル）。見出しの中は手法の順（linear → nonlinear → iv → panel、linearはOLS → WLS、nonlinearはLogit/Probit → Tobit、panelはFE → RE）に並べ、どの手法のどの論点が欠けているかが一覧で分かるようにする。補助関数（`_fe`・`_re`・`_iv`等）は先頭にまとめる。
- **主題別ファイル**: 上記4種類に収まらない大きな主題（White検定などの事後診断、二元配置、Mundlak、第一段階回帰、GMM等）は、`test_<手法>_<主題>.py`として別ファイルにしてよい。その中でも、数値照合と構造・エラーの区別は上のファイル分割に倣う。
- **`include_intercept=False`の置き場**: `_api.py`には構造・配線（`param_names`に`const`が出ない、`df_model`、収束）だけを置き、statsmodels/R/linearmodelsとの数値照合は凍結フィクスチャを使う`_reference.py`/`_crosscheck.py`に置く。`predict()`/`augment()`のように独立したAPI面のスモーク級照合に限り、`_api.py`でライブstatsmodels照合を行ってよい（各`_api.py`のモジュールdoc参照）。
- **文字列オプション・文字列引数の大文字小文字**: 大文字小文字を区別しない文字列のオプション（`cov_type`・`solver`・`estimator`・`gmm_weight_type`・`gmm_type`・`variance_method`）とメソッドの文字列引数（`marginal_effects`の`at`・`target`、`predict`/`augment`の`target`、診断検定の`statistic`）は、各手法が受け付ける全ての値について、`tests/support/common/_helpers.py`の`CASE_SPELLINGS`（小文字・全大文字・先頭のみ大文字・大小交互）×値の網羅で`test_<名前>_is_case_insensitive`（引数は`test_marginal_effects_target_is_case_insensitive`のように対象のメソッド名を含めてよい）に集約する。オプションは`_assertions.assert_option_case_insensitive`（`res.<オプション>`が正規形（小文字）で返ることと、全ての綴りで正規形と同一の推定結果になること。内部で`assert_same_estimates`を使う）、メソッド引数は`_assertions.assert_argument_case_insensitive`（戻り値が正規形のときと等しいこと）を使い、ラベルだけを見る別テストは作らない。クラスターが必要な値（`cluster`）は専用データを使う引数にして同じテストに含める。新しい文字列のオプション・引数を足したら、同じ形のテストを足す。
- **共通の命名**: 結果型は`test_fit_succeeds_and_returns_<手法>_results`。件数・被説明変数名・パラメータ名の並び・`params_table()`・`conf_int`は全手法共通なので`tests/cross_method/test_result_structure.py`で確かめる。新しい手法は、そこの`CASES`に`fit`の呼び方と期待する`param_names`の並びを足す（2-way・不均衡・`include_intercept=False`のように並びや経路が変わる設定があれば、それも別のケースにする）（`_api.py`に同じ検査を足さない）。
- **solverの収束**: `_api.py`のsolver別テストは`converged`のみを確認する（最尤解との一致は`_reference.py`が厳しい許容誤差で担う）。
- **数値の比較**: `assert abs(...) < tol`や`pytest.approx`を直書きせず、`_assertions.assert_close`（`label`を渡せる）を使う。`pytest.approx`はruffの`TID251`（`pyproject.toml`の`banned-api`）が検出する（例外はエラーの`params`の照合: `_errors.approx_param`と、`raises_error`がそれを受け付けることのテストだけ。どちらも`# noqa: TID251`に理由を書く）。許容誤差のリテラルを直書きせず、系統別の`_tolerances_<系統>.py`（`linear`・`nonlinear`・`iv`・`panel`、横断テストは`cross_method`）に実測の最大差とマージンの根拠をコメントして置き、`_tolerances.py`が結合して公開する`TOLERANCES`から引いて`functools.partial`で束縛するか、モジュール定数に取り出して使う（キーが系統間で重複するとimport時に`ValueError`）（キーはテストファイル名の接頭辞。本実装内の不変条件の比較は`<手法>_api`のキー）。
  - 係数名キーの辞書は`assert_dict_close`で比べる（キー集合の一致も確かめる）。並びの比較も辞書にして比べる: 係数の並び（statsmodelsの配列等）は`dict(zip(res.param_names, values, strict=True))`、残差・予測値のように位置で対応づける値は`_assertions.indexed`。`conf_int`のようにタプルを値に持つ辞書は、下限・上限の辞書に分けて比べる。
  - 本実装内の不変条件（行・列の順、入力の型、恒等式）で差が0か機械イプシロン程度のときは、演算順の違い（プラットフォーム・BLASの差）で出る差の余裕として`1e-12`を下限にする。それより大きい実測には約10倍のマージンを置く。リファレンスや、本実装と別のアルゴリズムで計算し直した値（numpy・scipy・手計算）との比較は、実測が小さくても基本方針の`1e-8`（`RTOL_MACHINE_PRECISION`）で比べる（依存パッケージの更新で差が動きうるため）。公表値（教科書・論文の表）との比較は、表示桁の丸めの半分を`atol`にする。
  - **「差が閾値より大きい」ことの確認**（並べ替え・補正・オプションが効いていること）は、`_assertions.assert_differs`（スカラー）・`assert_dict_differs`（辞書）で書く。閾値は`TOLERANCES`の`min_rel_*`に置き、実測の最小の相対差の約1/10にする（効果が弱まったら気づけるように）。`assert_dict_differs`は全てのキー（`keys`で名指ししたキー）で差を求め、「どれか1つが変われば通る」確認にはしない。
  - **`assert_close`を使わない比較**: 次は「許容誤差内の一致」ではないので、`abs`・範囲比較を直書きしてよい（比較の意図を1行のコメントで書く）。(a) DGPの真値や教科書の水準への**回復バウンド**（リファレンス比較ではなく、分離誤検知・退化の回帰ガード。`0.5 < res.sigma < 2.0`のような範囲比較を含む。許容幅は`TOLERANCES`の「実測の最大差＋マージン」ではなく、回復を判定する緩いバンド）。(b) データの前提条件の確認（重みと説明変数の相関、行列式の下限等）。(c) 確率・p値の`0 <= p <= 1`のような値域の確認。標準誤差に比例する幅（`abs(b - 真値) < 5 * se`）も固定の許容誤差ではないので同様。
  - 値が極小になりうる比較（確率の裾等）は絶対誤差の下限を付けず（`atol=0.0`）、相対誤差だけで比べる。
- **docstring**: 現在の挙動と理由だけを書く。「従来は〜だった」「〜に統合した」のような変更履歴、レビュー指摘・ユーザー確認の記録は書かない（経緯はgit logが持つ）。回帰ガードとして「過去にこの入力で〜が起きた」ことが、そのテストの存在理由を説明する場合に限り、理由として残してよい。シナリオの件数は書かず、`NUMERIC_SCENARIOS`のように定数名で参照する。
- **OrderedLogit・OrderedProbitのテスト本体は`tests/support/nonlinear/_ordered_choice_checks.py`に1つだけ置き、`test_ordered_{logit,probit}_*.py`は手法を渡す薄いラッパーにする**: 両手法の違いはリンクと許容誤差だけ（片方だけに足さない）。フィクスチャも`benchmark/nonlinear/fixtures/_ordered_fixtures.py`の共有ビルダー。Logit/Probitの`_binary_choice_checks.py`と同じ形。
- Tobitの`_api.py`・`_validation.py`は`tests/conftest.py`の`censored_dataset`（`y=0`で左打ち切り）を使う。
- 完全な多重共線性は`solver`によらず`fit()`冒頭のランクチェックが弾くので、検出経路を`solver`でparametrizeしない。非既定の`solver`の文字列×特異な入力×`ComputationError`のAPI境界テストは残す（文字列のパースと配線は`solver`ごと）。
- `test_validation_order`の`feiv_gmm`は`base_opts={"estimator": "gmm"}`にし、重みが`cluster`列を使うケースでは`gmm_weight_type="cluster"`を明示する（GMMの既定の重み`classical`は`cluster`列を使わない）。
