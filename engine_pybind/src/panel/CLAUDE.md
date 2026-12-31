# engine_pybind/src/panel/ 実装ノート（FE/FEIV/RE）

配下を読み書きすると自動ロードされる。背景は`docs/spec/panel-common.md`（4.7節がバインディング）・`fe-spec.md`・`re-spec.md`・`fe-iv-spec.md`（4章がバインディング）。FEIVだけの罠は`fe_iv/CLAUDE.md`（`panel/fe_iv.rs`を読むだけではロードされないので、手法をまたぐ変更では明示的に読む）。

## 構成

- FE・REは`panel/fe.rs`・`re.rs`に`*Options`/`*Result`・`build_*_input`・`fit`を置き、共有（エラー変換・`cov_type`と`effects`の検査と抽出・`n_groups`）は`panel/common.rs`。FEIVは`panel/fe_iv.rs`＋`fe_iv/`。
- **`fit`は`cargo test`から呼べないので数値はPythonから確かめる（FEIVの`test_fe_iv_binding.py`・`test_fe_iv_gmm_binding.py`は`_lib`を直接呼ぶ）**: 詳細: `panel-common.md`4.7節。

## FE・RE

- **`n_groups`は非公開の`effects`・`group_counts`（pickleの状態キーも同じ）から作り、`engine_pybind`で数え直さない**: 数はengineが数えた値（FE・FEIVは`FeEstimator::n_groups()`、REは`ReInput`の個体数と推定量の時点数）。
- **FEの推論・AIC/BIC・R²は`FeEstimator`の値、名前・`n_obs`は`within_input()`。REの`log_likelihood`・`aic`・`bic`は`estimator()`の値をそのまま使う**: 詳細: `re-spec.md`3.3節。
- **FEの固定効果は`LazyFixedEffects`で遅延計算する。推定量は先に`Arc`に包んで`LazyFixedEffects::new`と`fe_result_fields`の両方に渡し、仮の値を入れて後から上書きしない**: 使わない利用者に作らせない。`Arc`共有で`FEResult`は`Clone`できる。詳細: `fe-spec.md`3.5節。
- **水準ごとの表（`fixed_effects`・`theta_*`）は`common.rs`の`level_frame`が`source_data`の列から作る。engineの結果・pickleの状態は文字列キーのまま。新しい値の列名を足すときは`PanelModel::level_value_column`で`fit()`時に衝突を弾く**: 詳細: `docs/spec/api-conventions.md`8章。
- **`x=[]`はバインディングで拒否し（例外はREの`null_model=True`だけ。指定の無いREは`ROLE_EMPTY`でなく`NULL_MODEL_REQUIRED`）、`FEOptions`に`include_intercept`を足さない**: 他手法と揃える。回帰ガード（engine側のk=0）: `fe_estimator_fit_with_no_regressors_estimates_fixed_effects_only_model`。詳細: `panel-common.md`4.7節。
- **`cov_type`の既定は`"classical"`で、`cluster`列を`effects`で補わない。`hc0`は未知の値と区別して`COV_TYPE_NOT_AVAILABLE_FOR_MODEL`**: 暗黙のクラスター列は誤りに気づけない。詳細: `panel-common.md`3.1節・3.2節。
- **`cov_type`の検査は値（`parse_panel_cov_kind`・`parse_dk_kernel`）→組合せ（`check_panel_cov_options`）→列（`resolve_{fe,re}_cov_type`）の3段。非整数の`dk_bandwidth`の検査`check_dk_bandwidth_is_accepted`は`check_panel_cov_options`の末尾にあり、通らないFEIVのGMM経路は自分で呼ぶ。報告順を変えるときは`test_validation_order.py`を合わせる。役割の検査のテストは`validate_panel_roles`を直接呼ぶ形で`common.rs`に集める**: 詳細: `panel-common.md`4.7節。
- **`dk`は`dk_time`必須で`effects`にフォールバックせず、`dk_time`は入力型ではなく`CovType::Dk`の`time`にだけ渡す**: 詳細: `panel-common.md`1.1節。
- **`effects`の列の型は位置で決まる（`[0]`は同一性、`[1]`は時点、FEの3つ目以降は同一性）。エラーの`argument`は`"effects"`、列は`column`。REの順序の入れ替えはバランスパネルで検出できないのでドキュメントとテストで保証する**: 詳細: `re-spec.md`1章。
- **`effects`・`cluster`・`dk_time`は行ごとの`String`を作らずにコード化し、順序と値のまとめ方はengineに任せる。`extract_group_key_column`はテストのオラクルとしてだけ残す**: 詳細: `panel-common.md`4.7節。
- **空・空白だけのラベルは`factorize_checked_key`の1か所で`COLUMN_BLANK_LABEL`にする（`"NA"`は正当なラベル）。オラクルと比べるテストに空文字列を使わない**: オラクルはこの検査を持たない。詳細: `panel-common.md`4.7節。
- **`REOptions`のフィールドは末尾に足し、`variance_method`は`build_re_input`の中でパースする**: `FEOptions`と先頭の並びを揃える（`repr`とAPIページに出る）。

## Rust側の罠

- **`PanelError`にバリアントを足したら`cargo test --workspace`まで確かめる**: `report()`の`code`の足し忘れはengineのコンパイルエラーになる。
- **本番未接続でテストから呼ぶ関数を足すときは、呼び出し先の`#[expect(dead_code)]`を`#[allow]`にする**: `--all-targets`で`unfulfilled_lint_expectations`になる。
