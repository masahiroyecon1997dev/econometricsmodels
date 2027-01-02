# engine_pybind/src/iv/ 実装ノート（IV: 2SLS/GMM/k-class）

配下を読み書きすると自動ロードされる。背景は`docs/spec/iv-spec.md`（3.10節がバインディング）。

## 構成と検査の順序

- **`IVOptions`/`IVResult`/`build_iv_input`/`fit`は`iv/common/`に置き、手法ごとに分けない**: `fit_iv`が`IVOptions.estimator`で振り分ける単一の入口。詳細: `iv-spec.md`3.10節。
- **構造方程式の検査（`validate_iv_fit_inputs`）は`compute_first_stage`より前に呼び、`q`・`k`・`l`の式を複製しない**: 先に第一段階を回すと`FirstStageFailed`に隠れる。回帰ガード: `tests/iv/test_iv_validation.py`の`test_observation_count_boundaries`・`test_cluster_count_boundaries`・`test_cluster_count_between_structural_and_first_stage_slopes_leaves_first_stage_f_undefined`。詳細: `iv-spec.md`1.1節。
- **`build_iv_input`の報告順を変えるときは`tests/cross_method/test_validation_order.py`を合わせる。GMMの重みの列もここで抽出して`BuiltIvInput.plan`で渡し、`gmm_max_iter`は`i64`のままengineに渡す**: 負値もengineが範囲エラーにする。

## GMMのオプション

- **GMM専用オプションは既定`None`にし、使うモードでだけ実効既定値に解決する。使わないモードでの明示指定は`check_iv_options`で`ValidationError`。`cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`は`cov_type`と`gmm_weight_type`のどちらかが使えば有効**: 黙って無視すると書き忘れに気づけない。`one_step`は重みをengineに渡さず、結果の`gmm_weight_type`も`None`。詳細: `iv-spec.md`3.3節。
- **`gmm_weight_type="hac"`も`hac_time`必須。`cluster`・`hac_*`は`cov_type`と共用し、重み用のフィールドを足さない**: 詳細: `iv-spec.md`3.10節。

## 結果

- **`IVResult`は`build_result`が一度だけ組み立てる。足すフィールドは、共通なら`IvEstimate`、推定量ごとに違うなら`EstimatorSpecific`（`Default`なし）へ**: 分岐の書き漏れをコンパイラが検出する。
- **統計量は`test_stats`（分布は`stat_dist`・`stat_df`）、`converged`・`n_iter`は2SLSでも持つ。推定量で結果の型や形を分けない。`overid_*`は2SLSがSargan系（`cov_type`に追従）、GMMがHansen J。2SLSのクラスターの`stat_df`は`G-1`で`df_resid`と一致しない**: 詳細: `iv-spec.md`2章・3.2節。
- **`first_stage`は推定量を保持せず、`fit`がすぐ`OLSResult`に変えた複製を返す（Python側の結果が初回の参照で1回だけ受け取る）。その`f_statistic`は弱操作変数の部分Fとは別物。二重計算をなくす変更は着手前にユーザーに確認する**: 詳細: `iv-spec.md`3.7節。
- **内生変数名をキーにする`dict`は`x_endog`の順で返し、`HashMap`をpyclassの外へ返さない（`#[pyo3(get)]`も付けない）**: 順序が呼ぶたびに変わる。値は`dict_in_x_endog_order`。FEIVも同じ。回帰ガード: `test_per_endogenous_results_follow_the_order_of_x_endog`。詳細: `iv-spec.md`3.10節。
- **GMMのWu-Hausmanには第一段階の`OLSResult`の残差を借用で`fit_with_first_stage_residuals`に渡す（engineは列の数と長さしか検査しない）**: 詳細: `iv-spec.md`3.6節。

## 事後診断（`cragg_donald()`・`kleibergen_paap()`・`effective_f()`・`c_stat()`）

- **`fit()`では計算せず、保持する`source_data`・`options`・列名から`Rebuilt`が`fit()`と同じ入力を作り直す**: 詳細: `iv-spec.md`3.4.4節。
- **`c_stat()`の引数は`resolve_c_stat_target`（FEIVと共用）が検査し、モデルに無い名前は`COLUMN_NOT_FOUND`ではなく`C_STATISTIC_UNKNOWN_VARIABLE`、両方未指定はここで`C_STATISTIC_NOTHING_TO_TEST`を返す。重みは`two_step`・`iterated`・`cue`なら`fit()`の重み（`cue`はC統計量もCUEの最小値で、`fit()`の`gmm_max_iter`・`gmm_tol`を使う）、それ以外（2SLS・1段階GMM）は`weight_type_for_cov_type`。前者では`cov_type`の列を抽出しない（`build_iv_input_with(.., needs_cov_type=false)`。`BuiltIvInput.cov_type`は`None`で、アクセサ`cov_type()`は`INTERNAL_ERROR`を返す）**: `COLUMN_NOT_FOUND`の`hint`は`data`の列を指すので合わない。新しい事後診断は`test_pickle.py`の`TRANSIENT`・`test_gil_release.py`・`test_keyword_only_arguments.py`に登録する。詳細: `iv-spec.md`3.9.1節。
- **`diagnostics.rs`の出力型と`c_stat`の引数検査はFEIVも使う**: 変えるときは`panel/fe_iv/`も確認する。

## k-class（`estimator="liml"`・`"kclass"`）

- **事後診断の臨界値は、`built.plan.estimator.is_k_class()`で`diagnostics.rs`が外す**: 表は2SLS用。診断を足すときに臨界値を持つなら同じ扱いにする。詳細: `iv-spec.md`3.12節。

## 重み（`IVOptions.weight`）

- **`weight`はGMM以外（`check_iv_options`が`estimator="gmm"`との併用を`OPTION_UNUSED`で弾く）。列は`IVOptions::data_columns()`に入れ、`build_iv_input`が`IvInput::from_columns_weighted`に渡す。事後診断の`Rebuilt`は`data_columns()`から同じ重みの入力を作り直すので、重みの経路を別に書かない。`c_stat()`は引数の検査の後、再推定の前に`C_STATISTIC_WEIGHT_NOT_SUPPORTED`にする**: 重み付きGMMは未対応。詳細: `iv-spec.md`3.11節。
- **`first_stage`は`FirstStageResult`（`OLSResult`か`WLSResult`）を持ち、重みありは`wls_estimator_to_result_from_scaled`で`WLSResult`にする。第一段階の結果（`OLSResult`・`WLSResult`）の`source_data`は、`fit`が`IVResult::retain_source`で`IVResult`と同じDataFrameへの参照として付ける（構築時は`None`で、付け忘れるとaugment・事後診断が`INTERNAL_ERROR`）。pickleは`PickleField for Vec<(String, FirstStageResult)>`が両方を復元する**: 回帰ガード: `tests/iv/test_iv_weighted_api.py`の`test_first_stage_is_the_wls_with_the_same_weight`・`test_weighted_result_and_its_first_stage_survive_pickle`、`tests/iv/test_iv_first_stage.py`の`test_first_stage_diagnostics_match_direct_ols`、`tests/cross_method/test_pickle.py`の`test_iv_pickle_holds_the_training_data_once`。

## Rust側の罠

- **共有エラー型にバリアントを足したら`cargo test --workspace`まで確かめる**: パッケージ境界の破壊は`-p engine`で出ない。
- **テストからしか呼ばれない関数（とその呼び出し先）には`#[expect(dead_code)]`ではなく`#[allow(dead_code)]`**: `--all-targets`で`unfulfilled_lint_expectations`になる。
