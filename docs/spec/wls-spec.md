# WLS 仕様書

WLS（Weighted Least Squares）の確定済み仕様。数式・定義の正本は公開ページ[`docs/methods/wls.md`](../methods/wls.md)（英語）で、本書は実装上の判断・内部構成・テスト方針を記す（定義式は重複させない）。`engine/src/linear/wls.rs`（ファサード）と`engine/src/linear/wls/`・
`engine_pybind/src/linear/wls.rs`・`python_package/econometricsmodels/linear/wls.py`として
実装済み。OLSに強く依存する設計のため、共通する式・理由は[`ols-spec.md`](./ols-spec.md)を参照し、
本ドキュメントではWLS固有の差分のみを記載する。

## 1. API引数

3層構成: `WLS(data, y, x, weight, options=options).fit() -> WLSResults`（python_package）→
`fit_wls(data, y, x, weight, options) -> WLSResult`（engine_pybind）→
`OlsInput::from_columns_weighted` + 既存`OlsEstimator::fit`（engine、無変更で再利用）。

- `weight: str`は`y`/`x`と同格の**必須のトップレベル引数**（`WLSOptions`側には置かない）。
  理由: `cluster`/`hac_time`は`cov_type`に応じた条件付きでデフォルトのある設定だが、`weight`は
  必須でデフォルトがない。置き場所の基準（必須なら引数、任意ならOptions）と`weight`が単数形の理由は
  [`api-conventions.md`](./api-conventions.md)を参照。
- 専用の`WLSOptions`型を持ち、`OLSOptions`と完全に同一のフィールド
  構成（`cov_type`/`include_intercept`/`confidence_level`/`cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time`、
  意味論もOLSと完全に同じ）を持つ独立したpyclassとして実装する。結果型`WLSResult`が独立型なのと
  対称にするためと、将来WLS固有のオプションが必要になった際に`OLSOptions`/OLS利用者へ影響を
  与えずに拡張できるようにするため、`OLSOptions`を再利用せず独立型にしている。このフィールド重複自体は意図的に共通base
  構造体へ切り出さない（PyO3の`#[pyclass]`コンストラクタがフラットなkwargs surface前提の
  ため。`IVOptions`が`OLSOptions`と同種のフィールドを独立再定義している既存precedentとも
  一貫している。理由は`nonlinear-common.md`10章と同じ）。
- 重みはanalytic weight（分散の逆数に比例、正規化不要）。frequency weight/probability weightは
  対象外。
- **重みの検証**: 0以下（0を含む）・NaN・無限大は常にエラー（`ValidationError`）とし、該当観測を
  自動的に落とすことはしない（欠損値ポリシーと同じ考え方、[`docs/guide/validation.md`](../guide/validation.md)）。NaN/Infは既存の`column_extraction::extract_f64_column`が`weight`列にも適用される
  ことで検出されるため、追加実装が必要なのは0以下の値の検証のみ。ゼロ重みの許容（観測除外の手段
  としての活用）は将来の別issue。
- `weight`は`y`と重複してはならない（`weight == y`はエラー）。`y`を独立変数としても使うのと
  同型の致命的な問題のため。一方`x.contains(weight)`は許容する（重みに使った列を説明変数
  としても含める実務上の利用例があるため、例: 人口規模で重み付けしつつ人口規模自体を
  説明変数として含める）。`include_intercept=True`時の`"const"`列衝突チェック等、
  OLSの検証はそのまま踏襲する。

## 2. 結果構造体

`WLSResult`は`OLSResult`とフィールド構成が同一（`params`/`std_errors`/.../`aic`/`bic`）だが、
型としては別に定義する（重み付き残差等、WLS固有フィールドが将来追加される可能性があり、
`OLSResult`との乖離リスクをOptions（共有）より高く見積もったため）。

- `hac_bandwidth_used`・`hac_kernel_used`（`cov_type="hac"`のとき実際に使われたバンド幅とカーネル、他は`None`）は`OLSResult`と同じ
  意味（`ols-spec.md`「結果構造体」参照）。`WlsEstimator`が内部で保持する`OlsEstimator`の値をそのまま使う。
- `n_clusters`・`cluster_used`も`OLSResult`と同じ意味（`cov_type="cluster"`のときだけ値を持つ。
  `ols-spec.md`「結果構造体」参照）。
- 重みの列名（`weight_name`）を非公開で保持する（`Option`だが、利用者が手にする結果は常に`Some`。重みありIVの
  第一段階の結果は`IVOptions.weight`）。事後診断が`source_data`の重みの列から`sqrt(w)`を作り直すため。pickleの状態に入る。
- `residuals`は**元スケール（unweighted）の残差** `ε_i = y_i - x_i'β̂`を公開する（statsmodelsの
  `.resid`相当）。理由: 残差プロット等の診断用途では元スケールの方が直感的で、OLSの`residuals`
  とも定義が揃う。重み付き残差（`.wresid`相当、`ε̃_i = sqrt(w_i)ε_i`）はPhase1では公開しない。

## 3. 内部実装の計算仕様

### 3.1 `sqrt(w)`変換によるOLS計算式の再利用

`OlsEstimator::fit`（正規方程式ソルバー・標準誤差・適合度統計量の計算本体）は無変更のまま再利用
する。変換が必要なのは設計行列の組み立て（`OlsInput::from_columns_weighted`）のみ。

**罠（切片列の重み付け）**: `x_columns`とyを先に`sqrt(w)`倍してから既存の`from_columns`を呼ぶ実装
は誤り。`from_columns`が内部で追加する切片列（すべて1.0）が重み付け前のまま残ってしまい、
`include_intercept=true`時の設計行列が数学的に不正になる（切片列も`sqrt(w_i)`倍が必要）。
重み変換は設計行列の組み立てそのものの中で行う（`weights: Option<&[f64]>`を取るヘルパーに
`from_columns`本体を委譲し、`None`のときは現状と全く同じ、`Some`のときは切片列も含め各行に
`sqrt(w_i)`を掛ける）。

この設計により、**「重みが全て1のときWLSはOLSと数値的に完全一致する」という不変条件が同じ
コードパスを通ることで構造的に保証される**（テストは回帰検知として位置づけられる）。

### 3.2 エラー型

WLSは`OlsEstimator::fit`をそのまま呼ぶため、既存の`LeastSquaresError`（`engine::linear::common`）
バリアントがそのまま当てはまる。重み固有のエラーとして以下の2バリアントを追加し、OLS/WLS共通の
エラー型として使い続ける（専用の`WlsError`型は新設しない）。

- `WeightDimensionMismatch { y_rows, weight_rows }`: 重み配列と`y`の行数不一致（防御的チェック）。
- `NonPositiveWeight { column, row, weight }`: 重みが0以下（NaN含む）。`column`は重みの列名で、`from_columns_weighted`が`weight_name`として受け取る（`report()`が`argument="weight"`・`data_argument="data"`を足す）。

被説明変数が定数（`OUTCOME_CONSTANT`、切片あり）と完全フィット（`PERFECT_FIT`）の判定は
`OlsEstimator::fit`の判定（`ols-spec.md`3.3節）をそのまま使う。総平方和は変換後の$\tilde y$ではなく
`OlsInput`が元の$y$と重みから保持する値（切片ありは重み付き平均で中心化した$\sum w_i(y_i-\bar y_w)^2$、
切片なしは$\sum w_i y_i^2$。次節のR²と同じ`SST`）を使い、判定は重み付き残差平方和で行う。

### 3.3 標準誤差

classical / HC0〜HC3 / HAC / cluster とも、変換後データ（$\tilde x_i=\sqrt{w_i}x_i$,
$\tilde y_i=\sqrt{w_i}y_i$, $\tilde\varepsilon_i=\sqrt{w_i}\hat\varepsilon_i$）に
[`ols-spec.md`](./ols-spec.md)「標準誤差」と同じ式をそのまま適用する（新しい計算式の導出は不要。
statsmodelsの`WLS`も内部的に同じ変換方式`wexog=sqrt(weights)*exog`で実装されており、この設計は
そのままstatsmodelsとの数値一致が期待できる）。

- クラスターのグループ分け自体（`cluster`によるグルーピング）は重み変換の影響を受けない
  （グループ内で合計する対象が変換後の値になるだけ）。小標本補正・自由度の扱いもOLSと同じ。
  クラスター数`G <= 傾き係数の数q`は`InsufficientClustersForInference`（`ValidationError`）
  ——`WlsEstimator::fit`は変換後データで`OlsEstimator::fit`に委譲するため、
  この検証もOLS実装（`ols-spec.md`「`G ≤ q`の境界」）をそのまま継承する。
- HAC・cluster・時間順序（`hac_time`）を含め、ラグ選択式・小標本補正・自由度切替はすべて
  観測数`n`・クラスター数`G`のみに依存し重みには依存しないため、OLSと同じ式・同じオプションを
  そのまま使う。

### 3.4 適合度統計量（OLSと異なり要注意）

`f_statistic`・`f_p_value`・係数・標準誤差・t値・p値・信頼区間は変換後データへの代入のままで
正しい。一方、**`r_squared`・`adj_r_squared`・`log_likelihood`（→`aic`/`bic`）は変換後データに
OLSの計算式をそのまま適用するだけでは誤りになる**（statsmodelsとのクロスチェックで、R²相対誤差
0.2〜1%程度、対数尤度に加法的なずれが実際に発生することを確認済み）。

**R²・対数尤度**の定義式（重み付き平均による`SST`、ヤコビアンに由来する対数尤度の補正項
$\tfrac12\sum_i\ln w_i$）は公開ページ[`docs/methods/wls.md`](../methods/wls.md)が正本。
実装上の要点は、`SST`を変換後$\tilde y$の単純平均ではなく元の$y$の重み付き平均で中心化すること
（切片なしは代入のままで正しい）と、対数尤度に補正項が必要なこと。AIC/BICはこの対数尤度から
通常通り計算する。

**実装**: `OlsEstimator`/`OlsInput`自体は重みを一切知らない設計を維持したまま、
`WlsEstimator::fit`側（元の、変換前の`y`・重みにアクセスできる層）で上記5フィールドを計算し直す
`weighted_fit_statistics`関数（`wls/statistics.rs`。`fit_wls`が呼ぶ）で計算している（`residuals`と同じ
「WLS固有の後処理を`WlsEstimator`層に置く」パターン）。式そのもの（R²・調整済みR²・対数尤度・AIC・BIC）は
OLS・FEと共有の`shared::goodness_of_fit::gaussian_goodness_of_fit_from_sums`に1か所だけ持ち、WLSは
重み付き平均の`SST`（`total_sum_of_squares`）を渡して、ヤコビアン補正を`with_log_likelihood_shift`で足す。
結果は`GaussianGoodnessOfFit`で、`WlsEstimator`は5フィールドをこの1つにまとめて持つ。`fit`の入力は
`WlsInput`（構造体リテラルで組み立てる）で、`OlsEstimator::fit(input, cov_type, confidence_level)`と同じ3引数。

### 3.5 `predict()`

`WLSResults.predict(new_data: pl.DataFrame | None = None) -> pl.Series`。
OLSの`predict()`（`ols-spec.md`「predict()」）と完全に同じ設計・シグネチャを適用する。

- **重みは予測値の計算に一切関与しない**。「学習データに対する重み付き予測値」という概念自体が
  存在しない: 予測値は常に$\hat y_i = x_i'\hat\beta$（元スケール）であり、これは`residuals`
  （`ε_i = y_i - x_i'\hat\beta$、上記「結果構造体」参照）と対をなす値そのもの。`new_data=None`
  （学習データ）でも`new_data`指定時（新規データ、out-of-sample）でも同じ式を使うため、
  当初挙げていた「学習データに対する予測値は変換後（重み付き）データではなく元スケールを
  返すべきか」という論点は、実装してみると「そもそも重み付きの版という選択肢が存在しない」
  ことが分かり解消した。
- **実装**: `WlsEstimator`に`fitted_values`フィールド（`residuals`と同じ`fit()`時点で計算する
  元スケールの`ŷ_i`）を追加し、`engine_pybind`側の`WLSResult::predict()`は`new_data=None`なら
  これを返す。`new_data`指定時は`engine::linear::ols::predict_new_data`（OLS用に実装済みの
  純粋関数、係数と設計行列だけから予測値を計算し重みの概念を持たない）をそのまま再利用する
  （`WlsEstimator`が内部で`OlsEstimator`をラップする設計のため、この関数はWLS/OLSのどちらで
  推定した係数にも同じように使える）。
- 戻り値は観測順の`polars.Series`（名前`predicted`。OLSと統一）。

### 3.6 `augment()`

`WLSResults.augment(new_data: pl.DataFrame | None = None) -> pl.DataFrame`。
OLSの`augment()`（`ols-spec.md`「augment()」）と同じ設計・シグネチャ（`interval`・`confidence_level`を含む）を適用する。
予測値（`predicted`）と信頼区間（`interval="confidence"`）は`predict()`と同様、重みが計算に関与しない
（信頼区間は`x0'Vx0`だけ）。重みが関与するのは予測区間（`interval="prediction"`）だけで、下の「区間」にある。`WLSResult`（Rust）は`fit()`に渡された元の
`polars.DataFrame`を非公開保持し（`Option`だが、`WLS.fit()`と、重み付きIVの`first_stage`を作る`IVResult`の`fit`が
結果を組み立てた後に必ず付ける。`OLSResult`と同じ）、`augment(new_data=None)`はそれに予測値の列を足して返す
（推定に使わない列も残る。`ols-spec.md`「augment()」）。

#### 区間

OLSの区間（`ols-spec.md`「区間（`interval`）」）の判断をそのまま適用し、予測区間の誤差分散だけが違う。

- 予測区間の分散は`σ̂²/w0 + x0'Vx0`（`w0`は新規観測の重み）。新規観測の誤差分散は重みに反比例するため、
  行ごとの重みが要る。`σ̂² = Σ w_i u_i² / df_resid`（`u_i`は元スケールの残差、`w_i`は学習時の重み）で、
  `classical`の`cov_params = σ̂²(X'WX)⁻¹`のスケールと同じ。
- `new_data`を指定した予測区間では、`new_data`に学習時と同じ名前の重みの列が必要（読むだけで出力には足さない）。
  列が無いときに重み1とみなさず`ValidationError`にする（重みの意味を黙って変えない。`COLUMN_NOT_FOUND`）。
  `new_data`の重みは`fit()`の重みと同じ取り込み（有限・最大絶対値が`[1e-70, 1e70]`の窓）を通し、0以下は
  `WEIGHT_NOT_POSITIVE`（`data_argument`は`new_data`）。`new_data`の`x`列だけは窓を掛けない（`x'β`が飽和した
  予測値を返すため）が、重みは分散を`1/w0`倍するので窓の外では`σ̂²/w0`が表せなくなり、窓を保つ。
  `new_data=None`では学習時の重み（保持している`source_data`の重みの列）を使う。信頼区間は重みを要らない。
- statsmodelsの参照値は`get_prediction(exog, weights=w0)`、Rは`predict.lm(newdata, interval="prediction", weights=w0)`。

### 3.7 テスト

- 許容誤差: classical/HC0-3/clusterはOLSと同じ`rtol_strict=1e-8`（`tests/support/common/_tolerances_linear.py`の`wls_crosscheck`）（Rとの実測でほぼ機械精度）。
  HACもOLSと同じ`rtol_strict`（R側は`NeweyWest(adjust = FALSE)`。`adjust = TRUE`（`NeweyWest`の既定は`FALSE`。`kernHAC`・`vcovHAC`の既定）は共分散に
  `n/(n-k)`を掛けるが本実装・statsmodelsは掛けず、WLSでもこのスカラー倍だけが差の全てで、
  OLSと同じ値になる。以前の`rtol_hac=5e-2`（実測約4.3%）は現在の入力では再現しない）。
- 実データセット: `401ksubs`（`fsize==1`の単身世帯サブサンプル、n=2017）、Wooldridge Example
  8.5・8.6と同じ変数構成`nettfa ~ inc + incsq + age + agesq + male + e401k`、重みは`1/inc`
  （`inv_inc`列）。Example 8.6のfeasible GLS（分散モデル自体の推定）は本実装のスコープ外のため
  不採用、既知の重み列を渡す設計に合わせた。
- 合成データセット（`benchmark/linear/datasets.py`の`NUMERIC_SCENARIOS`）はOLS実装時から
  `weight`列（heteroskedasticシナリオは`1/sigma_i^2`、他は`uniform(0.5, 1.5)`）を含むため、
  WLS用の追加実装は不要だった。heteroskedasticの重みは最大/最小が約240倍と広いが`|x1|`にだけ
  依存し、x1・x2・x3との相関はほぼ0。
- 説明変数に依存し範囲の広い重みは、専用の凍結データ`synthetic_baseline_wide_regressor_weight.csv`
  （`constants.WLS_REGRESSOR_WEIGHT_DATASET`。wideデータ〔n=100・x1..x8〕の`weight`だけを
  `exp(0.5*x1 - 0.5*x2)`に置き換えたもの。最大/最小が約35、x1・x2との相関の絶対値が約0.6）で
  確認する。heteroskedasticを置き換えず併存させる（重みと`|x1|`の関係を見る既存の検証を残す
  ため）。乱数を使わないので`synthetic_baseline_wide.csv`と既存シナリオの乱数順序は変わらない。
  `NUMERIC_SCENARIOS`には入れない（重みを使わない手法のフィクスチャに波及するため）。
  statsmodels（`wls.json`）とR（`wls_crosscheck.json`）に、全`cov_type`（HAC含む）と
  クラスター（行番号%10、G=10 > 傾き8個）を持たせ、相対誤差1e-8（実測は機械精度）で照合する。
  `test_wls_api.py`の`regressor_weight_dataset`も同じ凍結データを読む。
- `tests/linear/` の4ファイル分担（`test_wls_api.py`／`test_wls_validation.py`／
  `test_wls_reference.py`〔statsmodels主リファレンス〕／`test_wls_crosscheck.py`〔Rクロスチェック〕）
  は OLS と同じ。

### 3.8 事後診断（White・Breusch-Pagan・Breusch-Godfrey・Jarque-Bera・RESET・Durbin-Watson）

`WLSResults`は`OLSResults`と同じ6つの事後診断を、同じ引数・同じ結果型（`DiagnosticResult`の継承型）で持つ
（`docs/spec/ols-spec.md`3.9〜3.14節、公開形は`docs/spec/inference-conventions.md`6章）。`fit()`では計算しない。

- **重み付き残差`sqrt(w)·û`で検定する。残差の選択引数は作らない**: WLSは`sqrt(w)`倍したデータへのOLSで、重み付き残差は
  重み付き`X`と直交するので、OLSの式（Breusch-GodfreyのFの分子、RESETの`SSR_r - SSR_u`、Durbin-Watsonの分布）が
  変換後のモデルでそのまま成り立つ。元スケールの残差（`residuals`）は分散不均一を前提にした推定のもとで等分散を
  期待する対象ではなく、`X`とも直交しないので、検定に使うと不正な統計量になる（選べる引数を足すと誤った方を選ぶ余地が
  増えるだけ）。帰無仮説は「重み付けの後の誤差が等分散・無相関・正規」で、White・Breusch-Paganの棄却は
  「重みが分散不均一を取り除いていない」ことを意味する。
- **補助回帰の説明変数**: White・Breusch-Paganは**元の列**（重みを掛けない）と定数で行う（`variables`も元の列）。
  帰無仮説が「重み付き誤差の分散が`x`に依存しない」ことで、`variables`が元の列名で指定される設計とも揃う。
  Breusch-Godfrey・RESET・Durbin-Watsonはモデル自身の設計行列で定義される検定なので、変換後の`X`（切片列は
  `sqrt(w)`。Breusch-Godfreyは補助回帰に定数を足さない）を使い、RESETの冪は重み付き当てはめ値`sqrt(w)·ŷ`から作る。
  Jarque-Beraは重み付き残差だけを使う。重みが全て1ならOLSと一致し、重みの定数倍で統計量は変わらない。
- **実装**: 本体はOLS・WLS共通の`engine_pybind/src/linear/diagnostics.rs`（`DiagnosticModel`に対して汎用）。
  WLSの結果は重みの列名（`WLSResult.weight_name`。非公開で、重みあり`IV`の第一段階の結果も`IVOptions.weight`を持つ）
  と`source_data`から`sqrt(w)`を作り直す。engineは`InterceptColumn`（`Absent`・`Ones`・`Values`）で切片列を受け取り、
  WLSは`Values(sqrt(w))`を渡す（Breusch-Godfrey・RESET・Durbin-Watson。White・Breusch-Pagan・Jarque-Beraは
  補助回帰の説明変数と残差を呼び出し側が渡すので変更が要らない）。OLSの結果は変わらない。
- **リファレンス**: statsmodelsは`WLS.wresid`を`het_white`・`het_breuschpagan`・`jarque_bera`・`durbin_watson`に渡し
  （補助回帰は元の列と定数）、RESETは変換後データ（`wendog`・`wexog`）へのOLSに`linear_reset`を当てる。
  Breusch-Godfreyはstatsmodelsが定数列を持たないモデルの補助回帰に定数を足す（WLSの切片列`sqrt(w)`は定数と
  みなされない）ので対象外で、Rのみで照合する。
  **Rの`lmtest`を重み付きの`lm(weights = )`に直接当てた値は使わない**: `bptest`は重みを独自に扱い（元スケールの残差の
  二乗を重み付き最小二乗で補助回帰する別の検定）、`bgtest`は重みを無視して重みなしで再推定し、`dwtest`は重み付き回帰を
  拒否し、`resettest`は変換後のモデルと値が異なる（確認済み）。Rの参照値は、`weighted.residuals()`と`model.matrix()`から
  作った`sqrt(w)`倍の変換後データを重みなしの`lm`に当てて作る（`run_wls_diagnostics_crosscheck.R`）。`sqrt(w)`倍の構成は
  本実装と同じなので、独立性は検定の計算の分に限られる（statsmodelsの`wresid`との一致が重みの扱いの独立な確認）。
- **許容誤差**（`tests/support/common/_tolerances_linear.py`の`wls_diagnostics_*`）: 統計量・p値は相対`1e-8`（実測は
  `1e-12`級）。RESETのF版は`many_regressors`だけ、`linear_reset`の桁落ちでOLSと同じく`1e-5`（実測1.6e-6）。
  厳密なDurbin-Watson p値のRとの比較は絶対`1e-2`（実測の最大は`baseline_wide_regressor_weight`の両側5.2e-3、片側2.6e-3。
  OLSの最大4.4e-4より大きい）。独立な数値積分（`tests/support/linear/_durbin_watson_oracle.py`。OLSと共有）とは`1e-8`で一致し、
  ずれはRのPanのアルゴリズム側にある。実データ（n=2017）は厳密な計算が`O(n^3)`なので正規近似だけを照合する。
  非既定の冪のRESETも同じ桁落ちを受ける（実測と項目別の許容誤差は`_tolerances_linear.py`）。F統計量・p値だけが少し
  ずれるケースはその項目だけ緩め、`many_regressors`の`(2, 4)`・`(2, 3, 4)`はF・LMとも0.14〜10%ずれるので
  statsmodelsとは照合しない（Rとは全ケースで機械精度で一致する）。
- **既定以外のオプションの照合**: `breusch_pagan_test(variables=...)`を、合成データでは、モデルに無い列
  `z_extra`だけ（`outside`）・`x1`との組合せ（`mixed`）・モデルに無い2列（`two_outside`）・全説明変数の並べ替え
  （`reordered_all`）で、Wooldridge実データ（`401ksubs`）では、モデルに無い実列`marr`だけと`inc`との組合せで照合する。
  補助変数に重みを掛けないことの確認が目的で、`z_extra`・`z_extra2`は行番号だけから決まる列
  （`with_wls_diagnostic_extra_column`。乱数も凍結データも使わない）なので、重みを掛けると統計量が変わる
  （`marr`も同様に、重みを掛けた実装との差をテストで確かめる）。`reset_test(powers=...)`は、合成データでは
  `(2,)`・`(2, 4)`・`(2, 3, 4)`、実データでは`(2, 3, 4)`を照合する。変換後のモデルは切片列を持たず`lmtest::resettest`が
  当てはめ値を中心化しないので、全ての冪で`resettest`とも一致する（`native_*`）。Durbin-Watsonの`method="normal"`は既定の
  オプションの照合（`test_durbin_watson_matches_r`）で済んでいる。
- **テスト**: `tests/linear/test_wls_diagnostics.py`（変換後データへのOLSとの一致、重み1でOLSと一致、重みの定数倍で不変、
  OLSと異なること、引数の大文字小文字、エラー、pickle）、`test_wls_diagnostics_reference.py`（statsmodels。
  フィクスチャ`wls_diagnostics.json`）、`test_wls_diagnostics_crosscheck.py`（R。`wls_diagnostics_crosscheck.json`）。
  ケースは合成データ（OLSのWhite検定のシナリオ、`baseline_wide_regressor_weight`、極端な重み
  `baseline_extreme_weight`〔`10^(3 sin(0.7 i))`の専用凍結データ〕、切片なし）と`401ksubs`・`401ksubs_polynomial`
  （式は`nettfa ~ inc + age + male + e401k`と、多項式項を含む`nettfa ~ inc + incsq + age + agesq + male + e401k`、重み`1/inc`。横断面なので、Breusch-Godfrey・Durbin-Watsonは行順を
  時間順とみなした数値の照合に留まる）。重みあり`IV`の第一段階の`WLSResults`の診断は、直接の`WLS`と
  `tests/iv/test_iv_weighted_api.py`で照合する。
- **ほぼ従属な補助回帰の項**: Whiteの補助回帰が多項式項（`inc`と`incsq`等）でほぼ従属になるモデルは、OLSと同じく
  従属な項を列順で除いて続行する（`docs/spec/ols-spec.md`3.9節）。実データは`401ksubs_polynomial`（式は
  `nettfa ~ inc + incsq + age + agesq + male + e401k`）で、statsmodelsの照合は`het_white`ではなく除いた項の補助回帰、
  Rは`bptest`と一致する。
