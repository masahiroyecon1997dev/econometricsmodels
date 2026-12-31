# engine/src/iv/common/ 実装ノート（第一段階・Wu-Hausman）

このファイルは `engine/src/iv/common/` 配下のファイルを読み書きするときだけ自動ロードされる（親の`engine/src/iv/CLAUDE.md`も一緒にロードされる）。ファサードの`common.rs`を読むだけではロードされない。弱操作変数の診断の罠は、`engine/src/shared/`の核と共有するので`.claude/rules/engine-weak-instruments.md`にある（`weak_instruments.rs`・`first_stage.rs`を読むと一緒にロードされる）。設計の背景は`docs/spec/iv-spec.md`3.6節・3.7節が正本。

## 第一段階

- **第一段階の`OlsInput`には、焼き込み済みの定数項列を除いた素の`x_exog`と`include_intercept=input.has_intercept()`を渡す（`without_baked_in_intercept`）。`include_intercept=false`で二重切片を避けない**: `has_intercept`は`k_constant`も兼ねるので、`false`だと第一段階の`r_squared`が静かに誤り（参照実装との比較では検出できない）、`G=2`の最小ケースが`ComputationError`になる。Wu-Hausmanの拡張回帰も同じ。回帰ガード: `two_sls/cov/tests/validation.rs`の`fit_succeeds_with_cluster_g2_boundary_when_x_exog_is_empty`、`tests/iv/test_iv_api.py`の`test_cluster_g2_boundary_succeeds_when_x_exog_is_empty`、`tests/iv/test_iv_first_stage.py`。詳細: `docs/spec/iv-spec.md`3.7節。

- **重みあり（`IvInput::sqrt_weights()`が`Some`）の`IvInput`は`y`・`x_exog`（定数項列を含む）・`x_endog`・`instruments`が`sqrt(w)`倍済み。第一段階・Wu-Hausmanの`OlsInput`は`from_column_slices`ではなく`ols_input_from_iv_columns`で作る。`has_intercept`の切片列を作り直す箇所を足したら必ずこれを使う**: 通常の構築口だと切片列が`1`のままになり、重みが静かに誤る（係数は一致しても診断がずれる）。回帰ガード: `two_sls/fit/tests/weighted.rs`の`fit_equals_the_unweighted_fit_of_the_manually_scaled_data`（`from_scaled_column_slices`の切片を`1.0`にすると落ちる）。詳細: `docs/spec/iv-spec.md`3.11節。

## Wu-Hausman

- **Wu-Hausman（`common/wu_hausman.rs`、2SLS・GMM共通）は`fit()`の`cov_type`に追従し、想定内の失敗（拡張回帰の`PerfectFit`・`SingularMatrix`・`InsufficientObservations`・`InsufficientClustersForInference`・`NearSingularMatrix`・`UnitLeverage`）だけを`None`にする。それ以外は`HausmanRegressionFailed`として伝播する**: 補助回帰は`OlsEstimator`ではなく`AuxiliaryFit`（`linear/ols/auxiliary.rs`）なので、その事前検査を変えるとここに及ぶ。広すぎる`Err(_)`のキャッチは将来の実装バグを`None`で隠す。拾う失敗は`is_expected_failure`に明示する。結果は`?`ではなく`match`で振り分ける。詳細: `docs/spec/iv-spec.md`3.6節。
- **Wu-Hausmanのp値の分母自由度は拡張回帰の推論の自由度（`cluster`は`G-1`、それ以外は拡張回帰の`df_resid` = 主構造式の`df_resid - n_endog`）。統計量とp値は別々に照合する**: 主構造式の自由度を流用しても統計量は機械精度で一致し、p値だけがずれるので見逃しやすい。詳細: `docs/spec/iv-spec.md`3.6節。
