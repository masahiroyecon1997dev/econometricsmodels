# IV: 重み付き2SLS（`IVOptions.weight`）の実装メモ

実装中の一時的なメモ。実装が完了したら、設計判断と理由を`docs/spec/iv-spec.md`へ集約し、このファイルは削除する（CLAUDE.md 13章）。
GitHub Issueは#521（2SLS）、GMMは#770、FE・RE・FEIVは#602。

## 1. 決定事項

- **範囲**: 2SLSのみ・analytic weightのみ。`weight`と`estimator="gmm"`の併用は`ValidationError`（GMMは別Issue）。FEIVは変更しない。
- **API**: `IVOptions.weight: str | None = None`。検証はWLSと同じ（有限・厳密に正・`weight != y`。`x_exog`・`x_endog`・`instruments`に含めるのは許可）。
- **表現**: `IvInput`の構築時に`y`・`x_exog`（切片列を含む）・`x_endog`・`instruments`へ`sqrt(w)`を焼き込む。2SLS・Sargan・Wald・弱操作変数診断はスケール後の行列にそのまま当てる。
- **切片列の罠**: 第一段階・Wu-Hausmanは`OlsInput`に`include_intercept=has_intercept()`を渡して切片列を作り直す。スケール済みの列では切片が`1`のままになるので、`sqrt(w)`を切片に使う構築口を足す。
- **残差**: 公開する`residuals`は元スケール。スケール後の残差を`sqrt(w)`で割って出す（元の行列を二重に持たない。重みが全て1なら厳密に一致）。共分散・Wald・過剰識別はスケール後の残差を使う。
- **SST**: スケール後の`ỹ`と`sqrt(w)`から`Σ(ỹ − ȳ√w)²`で出す（元の`y`は不要）。R²・調整済みR²・完全フィット・定数`y`の判定に使う。
- **正規化**: 重みは正規化しない（WLSと同じ）。定数倍で結果が不変であることをテストで固定する。
- **診断**: 重み付きの診断は全て実装する。独立した参照が無いもの（KP rk Wald F・有効F・MOP・Stock-Yogo）は`verification-details.md`に「参照なし」と明記する。C統計量はGMMの範囲（#770）。
- **`first_stage()`**: 重みありは`WLSResults`、なしは`OLSResults`。型ヒントは`dict[str, OLSResults | WLSResults]`。共通基底クラスは作らない。

## 2. 診断の一致確認（実施済み）

`sqrt(w)`スケール後のデータに本パッケージを当てた値と、重みを直接渡した参照実装（R `ivreg2r`、linearmodels `IV2SLS(weights=)`）を比較した。広い重み（`exp(N(0,1))`）と整数重み、内生変数1個・2個、classical・hc0の60項目。

- 58項目が`1e-13`以下で一致: 係数、標準誤差（classical）、Sargan、Hansen J（hc0）、部分F、Cragg-Donald、Kleibergen-Paap rk LM、Wu-Hausman（classical）。
- 2項目の差（比`0.5`）は重みと無関係: Wu-Hausman（hc0）が本パッケージはF形式、linearmodelsの`wooldridge_regression`はχ²形式（重みなしでも同じ比）。
- 独立した参照が無い: KP rk Wald F（`ivreg2r`はrobustでもCragg-Donaldを返す）、有効F、MOP、Stock-Yogo。
- 未検査: R²・調整済みR²・完全フィット判定（重み付き`SST`）。実装時にテストで固定する。

## 3. 作業手順と進捗

1. [x] `OlsInput`の重み付き構築口（スケール済み列＋`sqrt_weights`、`SST`）と`IvInput`の重み（engine、テスト込み）
2. [x] 第一段階・Wu-Hausman・2SLS `fit`・定数`y`の判定への重み付け（engine）
3. [x] engine_pybind: `IVOptions.weight`・`check_iv_options`・`build_iv_input`・第一段階の型・`Rebuilt`
4. [x] Python: 型ヒント・docstring
5. [x] ベンチマークのフィクスチャ（`benchmark/iv/`）とpytest
6. [x] 公開ドキュメント・`docs/spec/iv-spec.md`・各CLAUDE.md

## 4. リスク

- 切片列の再構築（第一段階・Wu-Hausman）。重みなし一致・定数倍不変・参照照合の3種で押さえる。
- 定数`y`・完全フィットの判定は重み付き`SST`で行う。
- 事後診断の`Rebuilt`が重みを通すこと。重みあり・なしの両方をテストする。
- `first_stage()`の型が`weight`の有無で変わる。型ヒントとdocstringで明示する。

## 5. 進捗ログ

- 手順1・2（engine）完了。`cargo test -p engine`・`clippy --all-targets -D warnings`・`fmt --check`は通過。未コミット。
  - 追加: `IvInput::from_columns_weighted`・`sqrt_weights()`・`to_original_scale()`、`IvError::NonPositiveWeight`（`WEIGHT_NOT_POSITIVE`を再利用）、`OlsInput::from_scaled_column_slices`（pub(crate)）、`shared::goodness_of_fit::scaled_total_sum_of_squares`、`iv/common/input.rs`の`ols_input_from_iv_columns`（第一段階・Wu-Hausmanが使う）。
  - `TwoSlsEstimator`の`residuals`は元スケール。共分散・Wald・過剰識別はスケール後の残差で計算済み。
  - GMMへの重みありの`IvInput`は`validate_iv_fit_inputs`が`INTERNAL_ERROR`で弾く（利用者向けの`ValidationError`は`engine_pybind`が先に出す）。
  - テスト: `two_sls/fit/tests/weighted.rs`（重み1一致・定数倍不変・手で`sqrt(w)`倍したデータとの一致・元スケールの残差と重み付きR²・定数yの判定）。切片列を`1.0`に戻す変異で失敗することを確認済み。
- 手順3・4（engine_pybind・Python）の実装を完了。動作確認（`weight="w"`の2SLS、`first_stage()`が`WLSResults`、`weight`+`estimator="gmm"`が`ValidationError`、`c_stat()`が`C_STATISTIC_WEIGHT_NOT_SUPPORTED`）で、`ivreg2r`の係数・Sargan・Cragg-Donald・KP rk LMと一致。pytest（`tests/cross_method`・`tests/iv`）の全体実行は未確認。
  - `engine::linear::wls::weighted_fit_from_scaled`（重み付き第一段階の元スケールの値・適合度）、`engine_pybind`の`wls_estimator_to_result_from_scaled`、`WLSResult.source_data`を`Option`に（第一段階は`None`。`augment()`は`AUGMENT_REQUIRES_NEW_DATA`）、`FirstStageResult`（`OLSResult`/`WLSResult`）。
  - 新しいエラーコード`C_STATISTIC_WEIGHT_NOT_SUPPORTED`（重み付きの結果の`c_stat()`。重み付きGMMは別Issue）。`error_codes.py`・`docs/guide/error-codes.md`は再生成済み。
- 旧: 手順3。第一段階の結果型（重みありは`WLSResult`相当）をどう作るかを`engine_pybind/src/linear/wls`で確認する。
- 手順5・6完了。フィクスチャ`iv_weighted_crosscheck.json`（`benchmark/iv/fixtures/generate_iv_weighted_crosscheck_fixtures.py`、R側は`benchmark/iv/references/run_ivreg2r_weighted.R`）、`tests/iv/test_iv_weighted_crosscheck.py`（18件）・`tests/iv/test_iv_weighted.py`（24件）。公開ドキュメント（`docs/api|methods|usage/iv.md`・`guide/validation.md`・`verification*.md`）・`docs/spec/iv-spec.md`3.11節・各CLAUDE.md・CHANGELOGを更新済み。`tests/cross_method`・`tests/iv`・`tests/linear`は全て通過（18790件）。
- 残り: `cargo test -p engine_pybind`の完了確認、`rust-reviewer`・`python-reviewer`・`testing-completeness-reviewer`の指摘対応、`/review-docs`、コミット（署名）。完了後にこのファイルを削除し、決定事項は`docs/spec/iv-spec.md`3.11節に集約済み。
- レビュー（rust・python・testing）の指摘に対応: クロスチェックを設定9通り（classical・hc0・hc1・cluster（重みが内で変動／一定）・hac、切片なしのclassical・hc0・hc1）×R²・全体F・t・p・CI・`cov_params`に拡張（`iv_weighted_cov_crosscheck.json`を追加）、挙動テストに極端な定数倍・重みの幅・null/inf/文字列の重み・最小標本・第一段階の全体F・`predict`を追加、engineにproptest3件（定数倍・並べ替えの不変、整数の重み＝行の複製）、`iv.py`のdocstring、CHANGELOG（pickle非互換）、`verification*.md`。全体pytest（`--check-error-coverage --check-cov-coverage --check-no-skips`）30702件通過。
- 残り: `/review-docs`。完了後にこのファイルを削除する。
