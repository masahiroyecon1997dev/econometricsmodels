# engine_pybind/src/linear/ 実装ノート（OLS/WLS）

配下を読み書きすると自動ロードされる。背景は`docs/spec/ols-spec.md`3.5節・3.6節・3.9〜3.11節と`wls-spec.md`。全系統に共通する規約（バージョン固定・列の取り込みと検証・`*Options`）は`.claude/rules/engine-pybind-boundary.md`。

## cov_typeとオプション

- **`cov_type`の検査は`parse_cov_kind`（値）→`check_cov_options`（未使用→`hac_time`・`cluster`の欠落）→`resolve_cov_type`（列）の3段で、`&OLSOptions`ではなくフィールド値を取る。`cluster`・`hac_time`は該当する`cov_type`のときだけ抽出する。`hac`は`hac_time`必須で、行順を時間順とみなす経路を足さない**: IVの`gmm_weight_type="hac"`も同じ関数を使う。詳細: `ols-spec.md`3.2節「HAC」・3.6節。
- **`WLSOptions`は`OLSOptions`と同じフィールドを独立に持ち、共通の構造体に切り出さない**: PyO3のコンストラクタはフラットなkwargsが前提。詳細: `wls-spec.md`1章。

## 結果と事後診断

- **`augment()`は取り込んだ`DataFrame`ではなく保持する`source_data`に列を足し、既存の列名は上書きせず`ValidationError`。`OLSResult.source_data`は`Option`**: 第一段階の結果として作る経路があるため。詳細: `ols-spec.md`3.5節。
- **`OLSResult`・`WLSResult`の`#[pymethods]`は`ols/result.rs`・`wls.rs`の1ブロックにし、事後診断の本体はOLS・WLS共通の`linear/diagnostics.rs`の自由関数（`DiagnosticModel`に対して汎用）にしてメソッドが`guard`で包んで呼ぶ。`guard`と`py.detach`の位置を変えない**: 詳細: `ols-spec.md`3.6節。
- **WLSの事後診断は、`source_data`の重みの列（`WLSResult.weight_name`）から`sqrt(w)`を作り直し、重み付き残差で検定する。Breusch-Godfrey・RESET・Durbin-Watsonは`X`・切片列・（RESETは当てはめ値）も`sqrt(w)`倍、White・Breusch-Paganの補助回帰の説明変数は元の列のまま。取り込む列に重みの列を足し忘れない**: 重みを掛けない残差は`X`と直交せず統計量が不正になる。回帰ガード: `tests/linear/test_wls_diagnostics.py`。
- **事後診断は`source_data`と`param_names`から`x`だけを取り込み直す。`has_intercept`は保持フィールドを使い、`param_names[0] == "const"`から推定しない**: `include_intercept=false`で`x`に`"const"`列がありうる。詳細: `ols-spec.md`3.6節・3.9節。
- **事後診断の引数は`&Bound<PyAny>`で受けて`extract_strict_*`で型を厳密に検査する。元データの有無の検査は型の検査より後。`nlags`は`i64`のままengineに渡し、範囲はengineが検査する。Breusch-Paganの`variables`はモデルの`x`・`y`との重複を検査しない**: モデル外の列や`y`も使える仕様。詳細: `ols-spec.md`3.10節・3.11節。
