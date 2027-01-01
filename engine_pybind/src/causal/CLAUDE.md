# engine_pybind/src/causal/ 実装ノート（DID）

配下を読み書きすると自動ロードされる。

- `causal/did/`は、引数の検査と列の取り込み（`input`）・`*Options`（`options`）・結果（`result`）。`time`と`treatment_time`の整数化は`shared/column_extraction/event_time.rs`。
- **`fit`は`cargo test`から呼べないので、配線と数値はPythonから確かめる（`tests/causal/test_did_api.py`・`test_did_validation.py`が公開APIから確かめる）**: 推定の数値の照合は`engine`の単体テストが持つ。
- **`treatment_time`の対照群の行の値は順位づけに含めない（`Some(0)`で渡す）**: 値があること自体がエラーで、順位に混ぜると処置群の順位がずれる。回帰ガード: `a_value_on_a_control_row_is_kept_as_present_without_being_ranked`。
