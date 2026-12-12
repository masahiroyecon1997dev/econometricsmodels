# engine/src/linear/diagnostics/ 実装ノート（事後診断）

配下を読み書きすると親の`linear/CLAUDE.md`と一緒に自動ロードされる。背景は`docs/spec/ols-spec.md`3.9〜3.11節、公開形は`inference-conventions.md`6章。理由の詳細はコードのdocコメントにある。

- **White・Breusch-Paganの補助回帰は列を標準化して`OlsEstimator::fit_auxiliary`に渡し、エラーは`aux_fit_error`で検定の文脈に言い換える。BPはWhiteと補助回帰以降を共有し、違いは候補項と`studentize`（LMだけ。Koenker版`n·R²`か元の`ESS/2`。Fは同じ）**: 標準化しないと条件数の検査で誤って失敗し、`fit`にすると完全フィット等の判定が加わる。
- **`R²`を`max(0.0)`で丸める前に`is_finite()`を判定する**: `f64::max`はNaNを無視する。回帰ガード: `validate_aux_r_squared_rejects_undefined_values_and_clamps_rounding_noise`。
- **Whiteは定数の説明変数を含む項を値の比較を待たず除く**: `c*x_k`（`c != 1`）は重複判定をすり抜けてランク落ちになる。回帰ガード: `white_drops_terms_that_involve_a_constant_other_than_one`。
- **Jarque-Beraは補助回帰を使わず、残差を平均で中心化し最大偏差で割ってからモーメントを取る。p値は`exp(-JB/2)`**: 中心化しないと切片なしのモデルで統計量がstatsmodels・Rとずれる。`m²`を作る式はアンダーフロー・オーバーフローする。回帰ガード: `jarque_bera_is_invariant_to_scale_sign_and_location_of_the_residuals`。詳細: `docs/spec/ols-spec.md`3.12節。
- **RESETは`F`の分子の自由度を足した列の本数ではなくランクで数え、従属する列は`independent_columns_in_order`（列順、許容誤差`1e-7`）で除いてから解く。`ŷ`は最大絶対値で割ってから冪をとる**: `ŷ`が少数の値しか取らないと`ŷ^p`が`X`に従属し、そのまま`checked_col_piv_qr`に渡すと特異で失敗する。R `resettest`・statsmodels `linear_reset`は本数で数えるので、退化ケースだけ一致しない。回帰ガード: `reset_counts_the_rank_of_the_added_columns_for_the_degrees_of_freedom`・`reset_does_not_depend_on_the_order_of_powers_or_the_scale_of_the_model`。詳細: `docs/spec/ols-spec.md`3.13節。
- **Breusch-Godfreyは`OlsEstimator::fit`を使わず列ピボットQRで`SSR_u`だけを求め、列を中心化しない。行列は`try_reserve`してから埋める**: 切片なしは中心化で列空間が変わる。Fの分子`Σû² - SSR_u`はOLS残差でだけ成り立つ（WLS等では過大）。確保の失敗は`BREUSCH_GODFREY_MATRIX_TOO_LARGE`。
- **Durbin-Watsonの厳密p値は`MAM`の固有値（`n - k`個、0も捨てない）からImhofの反転式で求め、積分は線形区間（`θ`の動きが`π`以内）＋対数軸の区間に分ける。正規近似は`Q`の基底の`k×k`の量だけで求める**: 小さい`n - k`では被積分関数が`u^{-1-m/2}`でしか減衰せず、線形軸のままでは打ち切れない。R `dwtest`（Pan）は`n=500`で最大4.4e-4ずれるので、照合は独立な`scipy.integrate.quad`で行う。詳細: `docs/spec/ols-spec.md`3.14節。
- **Breusch-Godfrey・RESET・Durbin-Watsonの切片列は`InterceptColumn`（`Absent`・`Ones`・`Values`）で渡す。WLSは`x_columns`・残差・当てはめ値を`sqrt(w)`倍し、切片列も`Values(sqrt(w))`にする。`bool`に戻して切片列を1固定にしない**: WLSの変換後のモデルの切片列は`sqrt(w)`で、`1`にすると設計行列が違い、残差が`X`と直交しなくなってFの分子が過大になる。White・Breusch-Pagan・Jarque-Beraは補助回帰の説明変数と残差を呼び出し側が渡すので変更が要らない。回帰ガード: `breusch_godfrey_takes_the_intercept_column_as_given_for_weighted_models`（RESET・Durbin-Watsonにも同名の形）。
