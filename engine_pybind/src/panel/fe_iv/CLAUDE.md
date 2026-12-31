# engine_pybind/src/panel/fe_iv/ 実装ノート（FEIV）

配下を読み書きすると親の`panel/CLAUDE.md`と一緒に自動ロードされる。背景は`docs/spec/fe-iv-spec.md`4章。

- **2SLSとGMMは1つのクラス（`FEIVOptions.estimator`）にし、結果の項目・メソッドに推定量の差を作らない**: IVと同じインターフェース。詳細: `fe-iv-spec.md`2.1節・2.4節。
- **`gmm_weight_type`の既定は`classical`、`cluster`重みは`cluster`列が必須。語彙は`classical`・`robust`・`cluster`で、`hac`は`OPTION_UNKNOWN_VALUE`。`iv/common`の`GmmKind`・`WeightKind`は使い回さない。`tol`・`max_iter`は交互射影用で`gmm_*`とは別**: 詳細: `fe-iv-spec.md`2.3節。
- **使わないオプションの明示指定は`check_fe_iv_options`で`OPTION_UNUSED`。`estimator="gmm"`の`cluster`は`cov_type`か重みのどちらかが使えば有効**: 判定表は`option_values.rs`の`mod tests`。
- **診断・`c_stat()`は呼び出しのたびに、`fixed_effects`はPython側の結果の初回の参照で、推定量を作り直す（`with_estimator`、`Estimated`の両アームを書く）。`c_stat`の重みはGMMなら`fit()`の重み（`gmm_type="cue"`のときだけ、`fit()`と同じ`gmm_max_iter`・`gmm_tol`でCUE版。`c_statistic_cue`）、2SLSなら`cov_type`の系統（`dk`は再推定の前に弾く）。`needs_cov_type=false`のGMMでは`BuiltFeIvInput`の`cov_type`が`None`で、`take_cov_type()`は`INTERNAL_ERROR`を返す**: 詳細: `fe-iv-spec.md`2.5節・3.5節。
- **内生変数名をキーにする`dict`は`x_endog`の順（`dict_in_x_endog_order`）**: Python側のラッパーは並べ替えない。詳細: `iv-spec.md`3.10節。
- **`first_stage`の`FEResult`は`panel/fe.rs`の部品（`fe_result_fields`等）、診断の出力型は`iv/common/`を使う**: 変えるときは両側を確認する。
- **新しい`#[pyclass]`は`tests/cross_method/test_pickle.py`の`SAMPLES`に足す。`cluster`・`dk`の標準誤差の数値は`tests/panel/test_fe_iv_reference.py`・`test_fe_iv_gmm_reference.py`が照合する**: 詳細: `fe-iv-spec.md`6.1節・6.2節。
