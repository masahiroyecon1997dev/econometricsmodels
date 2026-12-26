# python_package/econometricsmodels/linear/ 実装ノート（OLS/WLS）

配下を読み書きすると自動ロードされる。背景は`docs/spec/ols-spec.md`・`wls-spec.md`。

## 確定済みのスコープ（再提案しない）

ユーザー承認済み。「使いやすさ」を理由に再提案しない（CLAUDE.md 2章の非交渉事項に準ずる）。

- **`summary()`とDataFrame版の`conf_int()`は作らない。短い`__repr__`を`summary()`へ育てない**: 薄いラッパーのスコープ。詳細: `ols-spec.md`2章。
- **`predict(new_data=None)`の1メソッドで観測順の`polars.Series`（名前`predicted`）を返す（`fitted_values`の別名は作らず、区間は別メソッド）。WLSの重みは予測値に関与しない**: 詳細: `ols-spec.md`3.4節。
- **`augment(new_data=None)`だけがDataFrameを返し、列名は`"predicted"`。フラグで戻り値の型を変えない。Pythonは素通しする**: 詳細: `ols-spec.md`3.5節。
- **事後診断は`fit()`で計算せず、`DiagnosticResult`継承の結果へ詰め替えるだけ。`breusch_godfrey_test`の`time`・`nlags`は必須。Breusch-Paganの`variables`はモデル外の列・`y`も拒否しない。`jarque_bera_test`は引数なし。`reset_test`の`powers`は異なる2以上の整数でキーワード専用（デフォルト`(2, 3)`）。`durbin_watson_test`の`time`は必須で`alternative`・`method`はキーワード専用（`df`・`df_denom`は`None`、`method`の既定は`"exact"`で暗黙の切替えなし）。WLSも同じ6つの診断を重み付き残差で持つ（`WLSResults`のdocstringは`OLSResults`のものを土台に、重み付き残差で検定する旨を足す）。IV構造方程式向けの診断は未対応**: 詳細: `ols-spec.md`3.9〜3.14節・`wls-spec.md`3.8節。
- **`*Options`は`_lib`から再輸出し、`params`等は`dict[str, float]`、`residuals`は`polars.Series`（Rust側のgetterで作る）。DataFrameに変換しない（`augment()`を除く）**

## 実装パターン

- **コンストラクタは引数を保持するだけで`fit()`で初めて`_lib`を呼び、`*Results`は`_raw`を持つ薄いラッパーにする**: 詳細: `.claude/rules/python-style.md`。
- **`dict`化・`conf_int`・`cov_params`・行の組み立て・`__repr__`は`_results_utils.py`のヘルパーを使う。プロパティとdocstringは各クラスに残し、基底クラスにしない**: 手法ごとにメンバーが分岐する。
