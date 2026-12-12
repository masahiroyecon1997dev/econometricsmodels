# engine/src/linear/diagnostics/ 実装ノート（事後診断）

配下を読み書きすると親の`linear/CLAUDE.md`と一緒に自動ロードされる。背景は`docs/spec/ols-spec.md`3.9〜3.11節、公開形は`inference-conventions.md`6章。理由の詳細はコードのdocコメントにある。

- **White・Breusch-Paganの補助回帰は列を標準化して`OlsEstimator::fit_auxiliary`に渡し、エラーは`aux_fit_error`で検定の文脈に言い換える。BPはWhiteと補助回帰以降を共有し、違いは候補項と`studentize`（LMだけ。Koenker版`n·R²`か元の`ESS/2`。Fは同じ）**: 標準化しないと条件数の検査で誤って失敗し、`fit`にすると完全フィット等の判定が加わる。
- **`R²`を`max(0.0)`で丸める前に`is_finite()`を判定する**: `f64::max`はNaNを無視する。回帰ガード: `validate_aux_r_squared_rejects_undefined_values_and_clamps_rounding_noise`。
- **Whiteは定数の説明変数を含む項を値の比較を待たず除く**: `c*x_k`（`c != 1`）は重複判定をすり抜けてランク落ちになる。回帰ガード: `white_drops_terms_that_involve_a_constant_other_than_one`。
- **Jarque-Beraは補助回帰を使わず、残差を平均で中心化し最大偏差で割ってからモーメントを取る。p値は`exp(-JB/2)`**: 中心化しないと切片なしのモデルで統計量がstatsmodels・Rとずれる。`m²`を作る式はアンダーフロー・オーバーフローする。回帰ガード: `jarque_bera_is_invariant_to_scale_sign_and_location_of_the_residuals`。詳細: `docs/spec/ols-spec.md`3.12節。
- **Breusch-Godfreyは`OlsEstimator::fit`を使わず列ピボットQRで`SSR_u`だけを求め、列を中心化しない。行列は`try_reserve`してから埋める**: 切片なしは中心化で列空間が変わる。Fの分子`Σû² - SSR_u`はOLS残差でだけ成り立つ（WLS等では過大）。確保の失敗は`BREUSCH_GODFREY_MATRIX_TOO_LARGE`。
