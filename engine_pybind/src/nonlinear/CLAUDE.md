# engine_pybind/src/nonlinear/ 実装ノート（Logit/Probit/Tobit/OrderedLogit/OrderedProbit/MultinomialLogit/Heckman）

配下を読み書きすると自動ロードされる。背景は`docs/spec/nonlinear-common.md`（10章がバインディング、11章が順序モデル）と各手法のspec・`pickle-support.md`。全系統に共通する規約は`.claude/rules/engine-pybind-boundary.md`。

## 入力の組み立て

- **役割・列名の検証は`shared/validation.rs`を使う。MLE固有は`cov_type`・`solver`・`at`のパース（`nonlinear/common.rs`）と、Tobitの`"sigma"`列名の検査・`target`のパース（`tobit/`）**
- **検査の順序は`extract_mle_columns`の1か所で決め、手法固有の`x`列名の検査は`extra_x_check`に関数で渡す（`SelectedData`・`Bound`は渡さない）。正規形の文字列は`CovKind::name()`/`solver_name()`から作り、小文字化し直さない**: 順序は`test_validation_order.py`が固定し、GILを持ち込むと`fit`のGIL解放が崩れる。詳細: `nonlinear-common.md`10章。

## `*Options`と`*Result`

- **MLEの`*Options`・`*Result`の共通フィールドを共有のstruct・trait・`macro_rules!`にまとめない**: PyO3のフラットなkwargsと、他手法の結果との一貫性を保つ。詳細: `nonlinear-common.md`10章。
- **共通フィールド・共通属性を変えるときは全クラスを同時に直す（順序モデルは`include_intercept`を持たない）。`tol`の既定は`resolve_mle_tol_default`のまま**: 回帰ガード: `test_mle_options_consistency.py`・`test_mle_result_consistency.py`（集合も更新する）・`test_options_repr.py`。
- **`*Result`は非公開の`fitted`（`*Fitted`）に委譲し、`predict`・`marginal_effects`等の計算を`engine_pybind`に書かない。`predict`/`augment`の`new_data`は`fitted.predict_new_data`経由。`*Result`に`Clone`を付けない**: リンクの選択をpybindに持ち込まない。
- **`augment`の列名はLogit/Probitが`"predicted_probability"`、Tobitが`"predicted_{target}"`、順序モデルが`"predicted_probability_<コード>"`。`source_data`は常に保持する**: Tobitを固定名にすると複数の`target`の2回目が衝突する。詳細: `tobit-spec.md`3.6節。
- **`ordered_probit.rs`は`ordered_logit.rs`の複製で、片方だけ直さない**: 配管は手法ごとに複製し、数式の核（engineの`nonlinear/common/ordered/`）だけを共有する。
- **順序モデルは`include_intercept: false`で、閾値名の衝突は`extra_x_check`で見ずengineが`CUTPOINT_NAME_COLLISION`にする。`augment`は全`K`列の衝突を先に調べてから足す**: 閾値の名前は`y`のコードで決まる。
- **多項ロジットの`_lib`の結果は係数ごとの量を平坦な`(J-1)k`（基準以外のカテゴリが外側）で持ち、`param_names`は1つの方程式の`k`個。入れ子はPythonで組み立てる**: pickleは指定された`base_category`と`categories`を持つ。`marginal_effects`は順序モデルと同じ`CategoryMarginalEffectsResult`を返す。
- **順序モデルのpickleの`categories`は`source_data`の`y`から作り直さず保持する。`rebuild_columns`の`n_params`は傾きの数**: 復元時の`y`の検査が整合の確認になる。回帰ガード: `test_pickle.py`の`ORDERED_TAMPERED_PARTS`。
- **pickleの状態に`y`・`x`を入れず、`source_data`から`rebuild_columns`で取り直す**: 詳細: `pickle-support.md`。

## Heckman

- **`y`・`x`は`extract_f64_column(s)`ではなく`extract_nullable_f64_column`で読み、`selected`を読んだ後で行ごとに検査する（`check_selected_rows`・`check_unselected_rows_are_null`）**: 選択されない行のnullは正しい入力。大きさの窓は選択された行の値にだけ掛ける。`selected`が0でも1でもない行は検査せず、エンジンの`OUTCOME_NOT_BINARY`に任せる（ここで非選択とみなすと別のエラーが先に出る）。回帰ガード: `numeric.rs`の`selected_rows_must_be_*`・`unselected_rows_must_be_null_*`、`tests/nonlinear/test_heckman_validation.py`。
- **pickleの状態には`V_γ`（`fitted.selection().cov_params()`）と推定量の名前も入れる**: two-stepの`cov_params`の`γ`のブロックは`cov_type`に依るので`V_γ`は作り直せず（限界効果用の標準化した座標の共分散2つも同じ理由で状態に入れる）、係数の末尾の補助パラメータの数は推定量で違う。回帰ガード: `test_pickle.py`の`HeckmanResult`の見本（`hc0`）と`test_restored_heckman_result_keeps_every_method`の`mle`。

## テストの制約

- **`#[cfg(test)]`で`PyErr::to_string()`・`Result<_, PyErr>`の`unwrap`をしない。文言は`ErrorReport::full_text()`か純粋関数で確かめる**: GILを要求してpanicする。
- **`fit`は`cargo test`から呼べないのでPythonから確かめる。`build_*_input`は`polars::DataFrame`を受ける形を保つ**: 詳細: `nonlinear-common.md`10章。
