# OLS 仕様書

OLS（最小二乗法）の確定済み仕様。`engine/src/linear/ols/`・`engine/src/shared/`（共分散・Wald検定・最小二乗・適合度の部品）・`engine_pybind/src/linear/ols/`・
`python_package/econometricsmodels/linear/ols.py`として実装済み。パフォーマンス比較の詳細は
[`../performance/ols.md`](../performance/ols.md)、CI/CD・セキュリティはmethod非依存のため
[`ci-cd-notes.md`](./ci-cd-notes.md)を参照。

数式・定義の正本は公開ページ[`docs/methods/ols.md`](../methods/ols.md)（英語）。本書は実装上の判断・内部構成・テスト方針・ベンチマーク上の注意を記す（定義式は重複させない）。

## 1. API引数

3層構成: `OLS(data, y, x, options=options).fit() -> OLSResults`（python_package）→
`fit_ols(data, y, x, options) -> OLSResult`（engine_pybind、PyO3境界）→
正規方程式ソルバー・標準誤差計算（engine）。

- `y: str`（単一列名）、`x: list[str]`（複数列名）。`y`を`list[str]`にしない理由:
  Phase1〜6（VAR等の一部時系列手法を除く）でyは常に1変数であり、型で単一性を保証する。
- `OLSOptions`（`#[pyclass]`、python_packageは再輸出のみ）:

  | フィールド | 型 | デフォルト | 説明 |
  |---|---|---|---|
  | `cov_type` | `str` | `"classical"` | `"classical"` / `"hc0"`〜`"hc3"` / `"cluster"` / `"hac"`（大小無視） |
  | `include_intercept` | `bool` | `True` | `True`なら設計行列の先頭に定数列を自動追加する |
  | `confidence_level` | `float` | `0.95` | 信頼区間の信頼水準、`(0, 1)` |
  | `cluster` | `str \| None` | `None` | `cov_type="cluster"`時のグループキー列名（`data`内の列）。他の`cov_type`で指定すると`ValidationError` |
  | `hac_bandwidth` | `float \| None` | `None` | `cov_type="hac"`時のカーネルのバンド幅。`[0, n-1]`で、非整数は`hac_kernel="qs"`だけ。`None`ならカーネルによらず`floor(4*(n/100)^(2/9))`。他の`cov_type`で指定すると`ValidationError` |
  | `hac_kernel` | `str \| None` | `None` | `cov_type="hac"`時のカーネル。`"bartlett"`（`None`も同じ）/`"parzen"`/`"qs"`（大小無視）。他の`cov_type`で指定すると`ValidationError` |
  | `hac_time` | `str \| None` | `None` | `cov_type="hac"`時の時系列順序列（**必須**。未指定は`ValidationError`）。列の値は全行で互いに異なること（同値が1組でもあれば`ValidationError`）。他の`cov_type`で指定すると`ValidationError` |

- `include_intercept=True`のとき`x`に`"const"`列があるとエラー（自動追加する定数項と衝突）。
  `x`に自前の定数列を含める重複検出は行わず、生じる多重共線性は`SingularMatrix`に委ねる。
- 欠損値（null・NaN/無限大）は常にエラー。listwise deletionはしない。理由と全手法共通のエラー条件は公開ページ[`docs/guide/validation.md`](../guide/validation.md)を参照。
- 検定分布は**t分布**（正規分布ではない）。`cov_type`がHC系/clusterでもF検定はロバストWald検定に切り替える。
- `confidence_level`は`fit()`時に一度だけ使用し、結果に固定して含める（再計算用の可変引数は提供しない）。

## 2. 結果構造体

`OLSResult`（`#[pyclass]`、`skip_from_py_object`）が公開する配列＋名前リスト:
`params` / `std_errors` / `test_stats` / `p_values` / `conf_lower` / `conf_upper` / `param_names` /
`residuals` / `dep_var_name` / `n_obs` / `cov_type`（実際に使われた種別の小文字文字列） / `hac_bandwidth_used` / `hac_kernel_used` / `n_clusters` / `cluster_used` /
`r_squared` / `adj_r_squared` / `f_statistic` / `f_p_value` / `f_df_num` / `f_df_denom` /
`df_resid` / `df_model` / `log_likelihood` / `aic` / `bic`。

- `df_resid = n - k`、`df_model`は定数項を除く傾き係数の数。`f_df_num = df_model`、`f_df_denom`は
  検定に使った自由度（`df_resid`、`cov_type="cluster"`のときだけ`G-1`）。
- `f_statistic`/`f_p_value`/`f_df_num`/`f_df_denom`は、全体F検定が定義できないとき**4つとも`None`**
  （`float | None`）。定義できないのは、傾き係数が無いとき（NaNではなく`None`。Python APIは
  `x`が空だと拒否するため通常は起きない）と、`IVResults.first_stage`が返す第一段階回帰で
  `cov_type="cluster"`のクラスター数`G`が第一段階の傾き係数の数`q`以下のとき（`rank(Ŝ) ≤ G-1 < q`で
  傾き部分行列が構造的に特異。`iv-spec.md`2章・3.7節）。後者のため、engineには`G <= q`でも
  全体F検定だけを`None`にして続行する`OlsEstimator::fit_with_optional_f_test`がある。
  `OlsEstimator::fit`（`OLS(...).fit()`・WLS・FE・REの各`fit`が使う）は従来どおり`G <= q`を
  `ValidationError`で拒否する。FE・RE・WLSの`f_statistic`/`f_p_value`も同じ`float | None`。

- `hac_bandwidth_used`・`hac_kernel_used`: `cov_type="hac"`のとき実際に使われたバンド幅（`float`。
  `hac_bandwidth`明示指定ならその値、未指定なら経験則の値。engineの`resolve_hac_bandwidth`の戻り値）と
  カーネル名。`hac`以外は`None`。入力のオプション（`None`のまま）とは別フィールドで、ユーザー指定値は
  書き換えない。
- `n_clusters`/`cluster_used`: `cov_type="cluster"`のときだけ値を持つ（それ以外は`None`）。`n_clusters`は
  `G`で、`cov_params.rs`が`df_inference = G-1`を決めるときに使う`validate_cluster_groups`の戻り値を
  そのまま保持する（`stat_df == n_clusters - 1`）。`cluster_used`は`OLSOptions.cluster`の列名で、
  `engine`は列名を知らないため`engine_pybind`が`cov_type`がクラスターのときだけ付ける。結果だけから
  自由度と小クラスター数の注意点を読めるようにするための公開（保存したJSONの読み手が`cluster`列を
  再現しなくてよい）。
- `conf_int`は`conf_lower`/`conf_upper`の2配列に分割（engine内部表現・pyo3実装の簡潔さを優先）。
- `k×kの分散共分散行列（cov_params）`は`cov_type`に応じた値を`OLSResult.cov_params`（行ごとの
  `list[list[float]]`、`param_names`順）として公開し、Python側の`OLSResults.cov_params`が
  `dict[str, dict[str, float]]`（名前→名前→値）に組み直す。理由: 係数の結合検定・線形結合
  （`b1 + b2`）の標準誤差・デルタ法を利用者が自分で計算できるようにするため。`params`/`std_errors`
  と同じくキーが利用者の列名で決まる結果なので`dict`にする（`docs/spec/inference-conventions.md`6章）。
  `std_errors`はこの対角成分の平方根で、全手法・全`cov_type`で一致する（`tests/cross_method/
  test_cov_params.py`）。`OlsEstimator`自体は非公開フィールドとして保持し、クレート内の他系統からの
  部分Wald検定の再利用にも使う（`OlsEstimator::wald_test_last_columns(q)`。設計行列の末尾`q`列の係数を、その推定量を`fit()`した
  `cov_type`の共分散と自由度で検定する。IVのWu-Hausmanが使う。外部で計算した共分散・自由度で検定したいFE・REは、下位の
  `shared::wald::wald_f_test`を直接呼ぶ）。
- `summary()`（テキスト整形）・DataFrame版の`params_table()`/`conf_int()`は作らない
  （プログラムから呼び出して使う設計方針上、テキスト表示・対話的操作を前提に
  しないため）。
- 例外として、全手法の`*Results`に短い`__repr__`を持たせる（デバッグ・ノートブックでの確認用）。
  1行目に被説明変数・`n_obs`・`cov_type`、続けて係数ごとの`param`と`std_error`の2列だけを出す。
  R²・p値・診断を足すと`summary()`に近づくため含めない。例外は`cov_params`のランク落ちの1行
  （`cov_params_rank_deficient`が`True`のときだけ末尾に出す。理由は`inference-conventions.md`7章）。係数が10個を超えるときは先頭9行・省略行
  （`... (N more)`）・最終行を出す（最終行を残すのは、末尾に置かれるTobitの`sigma`が隠れないようにするため）。
  係数名は1行にエスケープし、30文字を超えると`…`で切る。幅は文字数で数えるため、全角の名前では桁がずれうる。
  書式は公開APIではなく（機械可読な出力は`params_table()`）、`eval`での往復も求めない
  （`*Options`の`__repr__`とは違う）。整形は`_results_utils.results_repr`に1つだけ置く。
- python_package層（`OLSResults`）:
  - `params`/`std_errors`/`test_stats`/`p_values`/`conf_int`: 係数名→値の`dict`（O(1)取り出し用）。
  - `params_table()`: 行指向`list[dict]`（REST APIレスポンスにそのまま使える形）。行のキーは対応する属性名の単数形:
    `param_name`（`param_names`）・`param`（`params`）・`std_error`（`std_errors`）・`test_stat`（`test_stats`）・
    `p_value`（`p_values`）。`conf_lower`/`conf_upper`は`conf_int`の下限・上限。Tobitの`sigma`の行も同じキーで、
    値が係数でなくても`param`で正確に表せる。`marginal_effects()`の行は`param`の代わりに`effect`を持つ。
  - `residuals`: `Vec<f64>`をRust側のgetterで`polars.Series`（名前`residuals`）にして返す（`shared/series.rs`）。

## 3. 内部実装の計算仕様

### 3.1 設計行列・係数計算

- 係数は、ピボットなしQR `X = QR`から`β̂ = R⁻¹Q'y`で求める（残差は`y - Q(Q'y)`）。共分散・全体Fと同じQR
  1本を使い、n×kの列ピボットQRと`(X'X)⁻¹`は走らせない（最初の実装は列ピボットQRを残して2本目のQRを足し、n=100万の
  classicalで146→229ms（+50〜60%）遅くなった。QR1本への統合後は変更前より約20〜30%速い）。
  以下の特異性判定は、列を単位ノルムに揃えたこの`R`（k×k）の列ピボットQRに対して行う（`X`の列を揃えた
  行列と同じ特異値を持ち、閾値は相対`k·ε`で、列の単位に依らない。2SLS・FE・RE・FE-IVも同じ`new_checked`で判定する。条件数が1e12を超える設計は完全な共線として列名つきの`DESIGN_MATRIX_SINGULAR`にする（ダミー変数トラップ・重複列の条件数は1e14〜1e16で、ランク判定の閾値の境界に来て`DESIGN_GRAM`に転ぶのを防ぐ）。Logit・Probit・Tobitだけが`X`の列ピボットQRで求める従来の形）。以下の説明のうち`X`の`col_piv_qr`とあるのは、
  OLSでは`R`の`col_piv_qr`に読み替える。さらに、列を単位ノルムに揃えた`R`の条件数が5e7を超える設計は
  `MATRIX_NEAR_SINGULAR`（`DESIGN_GRAM`）で弾く（`X'X`のCholeskyで止めていた従来の受け入れ範囲を保つ。
  QRのままだと`cond(X)`が1e8〜1e15の設計も通るが、そこでは係数が静かに大きくずれる）。
  `X'Xβ=X'y`をCholeskyで解く方式は
  不採用（`X'X`の明示計算で条件数が2乗になり不利な上、QRなら特異性検出と計算を同時に行える）。
- 特異性判定は相対閾値: `col_piv_qr`の`R`対角成分のうち`threshold = k * f64::EPSILON * |R[0,0]|`
  未満のものがあればランク落ち（絶対閾値は不採用、データスケール依存を避けるため）。この比較は
  `diag.is_nan() || diag <= threshold`という形で、NaNも明示的に検出する（`include_intercept=false`
  かつ全説明変数列がゼロという設計行列全体が完全にゼロのケースで、`col_piv_qr`が列選択時の0除算に
  よりR対角成分にNaNを生成しうるため。単純な`<=`比較だとNaNとの比較が常にfalseになりすり抜ける）。
- `(X'X)⁻¹`（`shared::covariance::xtx_inverse`）は`X'X`自体のCholesky分解で求める（QR分解の`R`因子から
  導出する案は実測で高速化しないことを確認済み）。OLSの標準誤差は`R⁻¹M̃R⁻ᵀ`で作るので使わない
  （RE・Wallace-Hussainのトレース形は`(Z'Z)⁻¹ = R⁻¹R⁻ᵀ`を`OrthonormalDesign::gram_inverse`で作る）。
- **回帰変数が0個（k=0）**: 公開の`OlsEstimator::fit`は`NoRegressors`で拒否する。0列を扱えるのは`OrthonormalDesign`
  （係数が空・残差が`y`）で、構造的にk=0が起こりうる呼び出し元（FEの`x=[]`の固定効果のみのモデル、部分F統計量の
  制限モデル）がこれを直接使う。REの最終回帰（定数列を必ず足す）は構造的にk=0にならない。WLSは利用者の入力をそのまま受け、
  `fit`の検査に守られているだけ。IVの第二段階は`OlsEstimator`を使わないので`validate_second_stage`が自前で
  `NoRegressors`（`SecondStageFailed`）にする（Pythonからは`engine_pybind`の`x_endog`の空の検査が先）。nonlinearは
  別の`validate_has_regressors`で拒否する。
- **設計行列を手放す経路**: `OlsEstimator::fit_releasing_design`は`OrthonormalDesign::new_checked_owned`で設計行列をその場で
  分解し、設計行列・QRの格納・`Q`（`3·n·k`）が同時に生きる`fit`を`2·n·k`にする（推定量は設計行列を持たず、
  `OlsInput::x()`を後で呼ぶとpanicする）。係数・標準誤差・統計量・残差は`fit`とビット単位で同じで、違うのは
  `fitted_values()`が`Q·b̃`になる点だけ（`Xβ̂`と丸めの範囲でずれ、条件数に応じて上限`5e7`で相対`1e-8`級まで）。
  `engine_pybind`のOLS・WLSが使う。REの最終回帰・IVの第一段階のように後で`input().x()`を読む呼び出し元は`fit`のまま。
  `AuxiliaryFit`は`OlsEstimator`を作らず`Q`・`R`・`b̃`・残差だけを持つ補助回帰（REのハウスマン検定、IVのWu-Hausman）。
  事前検査（回帰変数の有無・信頼水準・観測数・クラスター数・被説明変数）は`preflight`を`fit_ols`と`AuxiliaryFit::fit`が
  共有し、検査や順序を片方だけ変えない。非有限値を含む入力で特定される列名は`fit`と異なりうる（復元した設計行列で
  特定するため）。

### 3.2 標準誤差

classical / HC0〜HC3 / HAC / cluster の定義式、検定分布、自由度の正本は公開ページ[`docs/methods/ols.md`](../methods/ols.md)。
本節は実装上の判断とベンチマーク照合上の注意のみを記す。

**classical**: **statsmodelsは`cov_type`がclassical以外だと既定で正規分布(`use_t=False`)を使うが、本プロジェクトは
全`cov_type`でt分布に統一する**。ベンチマーク照合時は`use_t=True`を明示指定する必要がある。

**HC0〜HC3**: HC2/HC3は`h_ii`が1の行（1行だけ非ゼロのダミー等）があると、その行の残差が0で重み
`1/(1-h_ii)`が`0/0`になる。丸め誤差で`h_ii`が1のわずかに下になった行は、残差の丸めノイズが増幅されて
列の単位などで値が変わる。以前は`MATRIX_NEAR_SINGULAR`（原因を指さない）か任意の値の標準誤差が返っていた
ため、`1 - h_ii <= 1e-10`（`shared::covariance::UNIT_LEVERAGE_TOLERANCE`。丸めでちょうど1の行は
`1 - h_ii`が約2e-16）の行があれば`UNIT_LEVERAGE_OBSERVATION`（`ComputationError`）にする。検査は
`shared::covariance::hc_scales`の1か所で、OLS・WLS・2SLS・GMM・FE・RE・FEIVの全てがここを通る。
KP・有効Fの診断は従来どおり`None`（診断統計量なので`fit()`を止めない）。閾値の直上では`1 - h_ii`の
相対誤差が約1e-5で、テストの許容誤差（1e-8）を保証する線ではなく、任意の値が返るのを防ぐ線である。

**HAC**（カーネルとバンド幅の定義は`docs/methods/ols.md`の`"hac"`）:
- カーネルはBartlett（既定。Newey-West）・Parzen・Quadratic Spectral。重みと使うラグは
  `shared::kernel::HacKernel`が持ち、パネルのDriscoll-Kraayと共有する。
- バンド幅: 指定値はカーネルが受ける値（非整数はQSだけ）で`0 <= L <= n-1`かを検証する。未指定時の経験則は
  データ非依存の式（EViews等でも使われる）で、Bartlett向けの目安を全カーネルに使う。データ依存の自動
  バンド幅選択は主リファレンスのstatsmodelsに同等機能がなく未実装。
- QSは打ち切りが無く全ラグを使う。ラグごとに積を足すと`O(n²k²)`になるので、重みのToeplitz行列を
  タイルに区切って行列積にする（`O(n²k)`。`shared::covariance`の`add_all_lags`）。
- **QSのバンド幅の上限**: `q ≥ 1.2n/L`（`q`は支える次元の数）を入力だけから判定して弾く
  （`HacKernel::rank_deficient_bandwidth_limit`）。QSのスペクトル窓は`|ω| ≤ 6π/(5L)`の外で0なので、重みの行列の
  実効的なランクは約`1.2n/L`で、これが傾きの数以下だと共分散がほぼ特異になる。行列は数値的には特異でないことが
  多く、特異性の判定では止まらない（ノイズだけのデータで全体Fが`1e8`を超えた）。
  - **境界を`r ≤ q`（`r = 1.2n/L`）にした理由**: クラスター数`G ≤ q`・DKの時点数`T ≤ q`と同じ「ランクの上限が
    支える次元以下」で、Fの爆発もこの領域で起きる（帰無仮説が真の模擬データ、`n = 200`・`q = 20`のF÷臨界値の
    中央値: `r/q = 0.75`で`1.4e5`、`1.0`で30、`1.25`で5.3、`2.0`で1.7。Bartlettは順に2.6・1.9・1.6・1.2）。
  - **上限の内側でも過大棄却は残る**: 多くの係数の同時検定はどのカーネルでも棄却しすぎる（同じ`r/q = 2`で棄却率は
    QSが90%、Bartlettが71%）。これより厳しい境界には根拠が無いので、公開ドキュメントの注意にとどめる。
  - OLSの個々の係数の標準誤差は`r < q`でもBartlettと大差ない。それでも`fit()`ごと弾くのは、クラスター数の不足と
    扱いを揃えるため。GMMの重み行列では標準誤差も壊れる（`r/l = 0.75`で実際のばらつきの5%、`l`はモーメント数）。
  - 扱いはクラスター数の不足と同じ線引き: 構造式の全体F/Wald・REのHausman・GMMの重み行列は`ValidationError`、
    第一段階の全体F・2SLSの過剰識別検定・Wu-Hausmanは`None`、弱操作変数の診断・C統計量は未定義。
- `hac_time`は必須（未指定は`ValidationError`）。行順を時系列順とみなす暗黙の既定は置かない:
  データが時系列順に並んでいなくてもエラーにならず、時系列順のHACに見える誤った結果が黙って
  返るため、時間順は常に列で明示させる（行順がそのまま時間順なら、`df.with_row_index("t")`
  等で行番号の列を足して渡す。statsmodelsやRの`sandwich`は行順を使い時点列を取らない、
  意図的な差）。`engine`の`CovType::Hac.time_order`も`Option`ではなく必須の`Vec<f64>`で、
  行順を既定とする経路はengineにも無い。昇順ソートしたインデックスで
  ラグ付き自己共分散を計算する（`OlsInput`自体は並べ替えない。Python側に返す残差配列と
  元DataFrameの行対応を保つため）。
- `hac_time`の値は全行で互いに異なることを要求する。同値があると順序が定まらず、engineの
  ソートは同値の行を行順で黙って並べてしまい、時系列順のHACに見える結果を返すため、
  `engine_pybind`が`ValidationError`にする（全値同一も同じ）。比較は元のdtypeの値で行い
  （整数・`Date`・`Datetime`・`Decimal`は物理表現の`i128`、浮動小数は値。`Boolean`は値が2種類しかなく
  順序が定まらないため、dtypeの時点で拒否する）、engineには
  値ではなく昇順の位置（順位）を渡す。f64へ変換すると2^53超の整数やナノ秒の`Datetime`が
  同値に潰れて、この検査をすり抜けるため。
- **パフォーマンス上の罠**: `k×k`という小さい出力サイズの行列積で、faer既定の並列実行は
  ディスパッチオーバーヘッドが計算本体を上回り逐次より遅くなる（実測n=10,000,k=2で6倍悪化）。
  `shared::covariance::kernel_meat`内でのみ`Par::Seq`を明示指定して回避している。他手法で同様の小さい行列の
  頻繁な積を書く場合も並列化の要否を実測してから決めること。
- statsmodelsとの照合は`cov_kwds={"maxlags": L}, use_t=True`。`use_correction`（小標本補正）は
  既定の`False`のままで一致することを確認済み。`L`は主リファレンス（statsmodels）もRクロスチェックも
  本実装の自動選択式（`benchmark.common.hac_auto_lag(n)`）に揃え、どちらのフィクスチャにも`hac_lag`として残す
  （statsmodelsとの照合は`hac_bandwidth`を省略し、`hac_bandwidth_used`が`hac_lag`と一致することも確認する）。
  自動選択とは別に、baselineで`hac_bandwidth`を明示した`0`（HC0相当）・`1`もstatsmodels・Rの両方と照合する。
- Parzen・QSは、statsmodelsに同等の指定が無いのでlinearmodelsの`cov_type="kernel"`を主リファレンスに、
  Rの`sandwich::vcovHAC`（重みは`sandwich::kweights`）をクロスチェックにする（`benchmark/linear/hac_kernel_cases.py`）。
  バンド幅の意味はstatsmodelsの`maxlags`・linearmodelsの`bandwidth`が本実装と同じで、`sandwich`の`bw`は
  Bartlett・Parzenが本実装の値+1、QSが同じ値。

**クラスター**: 式は`methods/ols.md`。
- グループ化は**キーの辞書順に整数コードを振る`GroupCodes`（`BTreeMap`と同じ反復順）を使う
  （`HashMap`は禁止）**: `HashMap`はプロセスごとのハッシュシードで
  反復順序が変わり、浮動小数点加算の非結合性により`fit()`を複数回呼ぶと標準誤差が1 ULP程度ぶれる
  非決定性バグを起こす（`fit_cluster_std_errors_are_deterministic_across_repeated_fits`で固定）。
  クラスター系の実装を今後増やす場合も同じ罠がある。
- `CovType::Cluster { groups }`は整数コード化済みの`Option<GroupCodes>`で受け取る（`engine_pybind`が
  クラスター列のラベルから作って渡す）。`fit()`はクラスター数の検証と集計に同じコードを使う。
- 小標本補正は常に適用し、無効化オプションは設けない（statsmodels
  `cov_cluster`の既定`use_correction=True`と一致）。
- 自由度を`cov_type="cluster"`のときのみ`G-1`に切り替えるのは、statsmodelsの既定
  `df_correction=True`・計量経済学の標準的慣行に合わせたもの。`df_resid`自体は常に`n-k`。
- **`G ≤ q`の境界（`ValidationError`）**: $\hat S = \sum_g S_g S_g'$は、クラスター
  寄与スコアの総和がゼロ（正規方程式$X'e = 0$）になるため`rank(Ŝ) ≤ G - 1`。F検定が使う`q×q`
  （`q = k - k_constant` = 傾き係数の数）部分行列は`G ≤ q`のとき構造的に特異になる（`G = q`
  ちょうども数学的には常に特異。`rank(Ŝ) ≤ G`という緩い上限で考えると`G = q`は「境界」に見えるが、
  実際の上限は`G - 1`）。`G`（クラスター列のユニーク数）も`q`（説明変数の列数）も入力だけから
  判定できるため、行列計算を待たず`fit()`冒頭で`InsufficientClustersForInference`
  （`ValidationError`）として弾く。「クラスタ数境界の成功パス」のテストは`G > q`（厳密不等号）を
  保つ必要がある。OLS/WLS/Tobit/Logit/Probit/IV(2SLS,GMM)横断で統一。
  - `G > q`でも傾き係数間の準多重共線性（単位を揃えても残る悪条件）で`q×q`部分行列が数値的に
    ほぼ特異になるケースは事前判定できないため、`ensure_well_conditioned_symmetric_matrix`による
    `ComputationError`（次節）がbackstopとして残る。
- `G < 2`は`InsufficientClusters`で検証（0除算によるNaN伝播・パニックを防ぐため）。
- **集計は`shared::covariance::cluster_meat`・`cluster_correction`に一本化**（OLS・nonlinear・2SLS・GMM・panelが共有し、
  加算順をここ1か所で保つ）。行を観測順に1回走査して`G×k`のバッファへコードで足し込む。1つの`(g, a)`の合計は
  「そのクラスターの行を観測順に足す」ままなので、クラスターごとに行インデックスを引く旧実装とビット単位で一致する。
  旧実装はクラスターの行が散らばったデータで読み出しが飛び飛びになり遅かった（n=100万・k=5で1回0.05〜0.13秒、
  行走査は0.003〜0.02秒。列ごとに全行を走査する形は行走査より遅い）。
- **コード化は呼び出し側で一度だけ**: `engine_pybind`の`extract_cluster_groups`は行ごとの`String`を作らず、列の値そのもの
  （文字列・整数の内部表現・浮動小数のビット列）でハッシュして仮コードを振り、ユニークな値ごとにだけ文字列表現を作って
  `GroupCodes::from_factorized_without_keys`に渡す。順序（ラベルの辞書順）と同じ文字列になる値のまとめ方は`engine`の
  `GroupCodes`だけが持つので、`from_labels`と同じコードになる。浮動小数の`-0.0`と`0.0`は文字列表現が違うので別グループ
  （polarsの`unique`/`group_by`は同一視するので置き換えない）。以前は`String`列を検証で`HashSet`、集計で`BTreeMap`と
  走査し直し、n=100万・G=10万で1回約0.17秒と約0.43秒かかった。抽出+コード化は約0.05〜0.15秒→約0.02〜0.08秒、
  `Vec<String>`の約60MBを節約。クラスター用のコードはキーを持たない（`keys()`を呼ぶとpanic。キーが要るのはパネルの
  entity/time/固定効果だけ）。コードの行数が`n`と違う入力は`ClusterDimensionMismatch`（`GroupCodes`が公開型のため。
  無いと長いコードはpanic、短いコードは先頭の行だけの標準誤差を静かに返す）。`GroupCodes`の`==`はキーを見ない。
- **HC・HAC・クラスターの演算順序は変えない**（`resid * x`を先に作ってから積み上げる、`bread * meat * bread`の結合順）。
  変えると最終桁がずれ、`1e-8`の照合は通っても過去の出力とのビット一致が崩れる。HACとクラスターはスコアを返す
  クロージャ`score(i, a)`で受け、n×kの行列を追加で確保しない（HCは`S'S`のためスコア行列を作る）。

グループのコード化は`engine_pybind`で一度だけ行う。`fit()`内で列を走査し直す実装は、n=100万で1回0.2〜0.4秒かかった。

### 3.3 適合度統計量

- R²・調整済みR²・対数尤度・AIC/BIC・F統計量の定義式は[`docs/methods/ols.md`](../methods/ols.md)。
  R²の総平方和は`include_intercept`で中心化/非中心化を切り替える（statsmodelsの`k_constant`分岐と一致）。
  F統計量は`cov_type`によらず単一の式で、`q=0`は`f64::NAN`（0除算回避）。
- **`Σ`が数値的にほぼ特異な場合の検出**: 傾き係数が準共線の設計行列では、`Σ`の条件数が
  倍精度の限界を超えるが非ピボットCholesky分解自体は失敗せず無意味なF統計量を返しうる
  （実測でstatsmodelsとの相対誤差5e10程度）。`ensure_well_conditioned_symmetric_matrix`
  （`crate::shared::linear_algebra`、nonlinear系統とも共有）が`SelfAdjointEigen`で実際の固有値を求め、
  最大固有値との相対比で判定しCholesky分解前に`CommonError::NearSingularMatrix`
  （`matrix=COEFFICIENT_COVARIANCE`、`code`は`MATRIX_NEAR_SINGULAR`、`ComputationError`）で止める。
  **判定と二次形式は`Σ`ではなく、相関スケール化した`C = D^{-1/2} Σ D^{-1/2}`（`D = diag(Σ)`）で行う**
  （`shared::wald::wald_quadratic_form`）。`β'Σ⁻¹β = z'C⁻¹z`（`z = D^{-1/2}β`）は同じ値で、列の単位を
  変えても`C`と`z`は変わらない。`Σ`の固有値で判定していた間は、1列を`1e9`倍するだけ（傾き係数の
  分散の比が`1/(k·ε)`≈2e15を超える）で、係数も標準誤差も計算できるデータが失敗した（OLS・WLS・FE・
  RE・Tobit・IV・FEIV。Logit・Probitは内部で標準化し全体Wald検定を持たないため影響なし）。
  対角が正の有限値でない（ゼロ行列・負の分散）ときは`C`を作れず、同じく`NearSingularMatrix`にする。
  列の単位とは関係なく、`hc1`・`cluster`のサンドイッチ共分散`B M B`（`B = (X'X)⁻¹`）は傾きの相関が
  約`1 - 1e-11`より高いと（データ依存）`B`の明示的な逆行列の桁落ちで数値的に正定値でなくなり、
  相関スケール化しても止まっていた（classicalは通る）。**現在は直交座標（ピボットなしQR `X = QR`）で
  求める**: 統計量は`b̃_S' M̃_SS⁻¹ b̃_S`（`b̃ = Q'y`、`M̃`は`x = Q`・`xtx_inv = 単位行列`で既存のmeat
  構築部品を呼んで得る）、係数の共分散は`V = R⁻¹M̃R⁻ᵀ`（`shared::orthonormal`）。傾きの相関が`1 - 5e-13`でも、厳密な有理数演算との相対誤差は
  `1e-11`（`tests/support/common/_exact_wald.py`）。標準誤差は旧経路との差が凍結データ79件で最大`2e-12`。
  この経路はOLS・WLS・IV 2SLS・FE・RE・FE-IV。IV GMM・FE-GMMは白色化した操作変数の座標（`iv-spec.md`）、Tobitは標準化した設計行列の直交座標`Q`（`tobit-spec.md`3.3節）。 共通の設計・受け入れ境界・テスト方針は`orthogonal-coordinates.md`。
- **被説明変数が定数（`OUTCOME_CONSTANT`）**: 切片のあるモデルで`y`が（丸め誤差の範囲で）全行で
  同じ値だと、中心化した総平方和が0でR²が定義できない。入力だけから分かるので、QR分解より前に
  `ValidationError`にする。切片なしのモデルでは定数でも非中心化の総平方和が正なので対象外。
  判定はFEの分散ゼロ検出（`REGRESSOR_NO_WITHIN_VARIATION`）と同じ相対閾値
  （`shared::validation::has_no_variation`: 平均で中心化した値の標準偏差が、`y`の最大絶対値×
  観測数×`ε`以下）で、`0.1 + 0.2`と`0.3`のような1 ulpの違いも定数とみなす。**観測数が非常に多く
  平均が標準偏差より桁違いに大きい`y`（例: 観測数100万で、平均の`2e-10`倍未満しか変動しない値）は
  定数と判定される。**
- **完全フィット（`PERFECT_FIT`）**: 残差平方和が総平方和の`k·ε`倍以下（`SSR <= k·ε·SST`、
  `1 - R² <= k·ε`と同じ。`ε = f64::EPSILON`、`k`は係数の数、`SST`はモデルのR²の総平方和）だと、
  `σ̂² = 0`で標準誤差とF検定が定義できない。残差が厳密に0にならず丸め誤差が残るデータで、
  成功してF統計量が`1e35`のような無意味な値になったり、クラスターのときだけ`MATRIX_NEAR_SINGULAR`
  になったり、と結果がデータの丸め誤差で変わっていたため、共分散・F検定を計算する前（係数の計算の
  直後）に、総平方和に対する相対閾値で`ComputationError`にする。判定は
  `shared::goodness_of_fit::is_perfect_fit`の1か所で、OLS・WLS・FE・IVが共有する。**閾値は残差の
  大きさではなく平方和の比に対するもので、残差の標準偏差が`y`の標準偏差の約`1e-8`倍以下
  （`R² > 1 - 1e-15`程度）のデータが対象になる**（実データの当てはまりではまず起きず、合成データで
  式どおりに`y`を作ったときに起きる）。会計恒等式のように`y`が説明変数の厳密な関数のデータは
  推定できなくなる（残差が0の回帰には標準誤差が無い）。
  - 総平方和は平均で中心化するため、平均が標準偏差より桁違いに大きい`y`でも、丸め誤差の残差を
    検出できる（平均が標準偏差の`1e8`倍までは、丸め誤差だけの`y`を全て検出することを実測した。
    `1e10`倍を超えると丸め誤差が信号に近づき、F統計量が`1e14`程度の有限値で成功する。そこまで
    精度が落ちたデータは、完全フィットかどうかを判別できる情報自体が残っていない）。
  - `SST`は元の`y`から計算する（`OlsInput`が保持する）。WLSは変換後の`sqrt(w)y`ではなく重み付き平均で
    中心化した`Σw(y-ȳ_w)²`（切片なしは`Σwy²`）。
  - 診断検定の補助回帰、REの準偏差変換後の回帰とハウスマンの補助回帰は判定しない
    （`OlsEstimator::fit_auxiliary`。被説明変数が元のモデルの`y`でない、または残差が元のモデルの
    残差でないため。完全フィットは元のモデルの回帰が先に検出する）。IVのWu-Hausman拡張回帰は
    元の`y`の回帰なので判定し、完全フィットなら検定統計量だけ`None`にする（`iv-spec.md`3.6節）。

### 3.4 `predict()`

- `OLSResults.predict(new_data: pl.DataFrame | None = None) -> pl.Series`
  （`OLS`側ではなく`OLSResults`側。`OLS`はfit前の設定を保持するだけのステートレスな値のため）。
- `new_data=None`（デフォルト）: 学習データに対する予測値`ŷ = Xβ̂`を返す（`fit()`時に計算し
  内部に保持。独立したプロパティとしては公開せず`predict()`経由のみ）。
- `new_data`指定時: 新規データに対する予測値（out-of-sample）。`x`と同じ列名を持つ列を含む必要が
  ある（列名でマッチング、列順不問）。`include_intercept=True`でfitした場合、定数項の列は
  `new_data`に含めない（自動付加される）。
- 新しいデータは有限なら受け付けるので、`x_j β_j`や部分和が`f64`の範囲を超えうる。線形予測子は
  通常の和が有限でないときだけ、大きい項を縮小して足し直す
  （`shared::design_matrix::new_data_linear_predictor`。非線形モデルの`predict(new_data)`も同じ関数を通す）。
  「`NaN`のときだけ」にしないのは、部分和だけが溢れると誤った`±inf`が列の順序しだいで返るため。
  エラーにしないのは、真の値が範囲外の`±inf`に意味がある（確率の0・1）ため。
- 戻り値は観測順の`polars.Series`（名前`predicted`。`residuals`と同じ形）。Rust側で`Vec<f64>`から直接作り、Pythonのリストを経由しない。学習データ・新規データのどちらでも
  同じ型で返す（統計学の慣習では学習データへの予測を「fitted values」、新規データへの予測を
  「predicted values」と呼び分けるが、本APIは`new_data`の有無で戻り値の型・構造を変えない
  設計方針のため呼び分けない）。点予測だけを返すので単一キーの`dict`にする意味がなく、
  1要素ごとに`dict`を作るコストも避けられる。将来、信頼区間・予測区間を足す場合は
  `predict()`にキーを足さず（引数で戻り値の型が変わるのを避けるため）、別メソッドとして追加する
  （statsmodelsの`get_prediction()`と同じ分け方）。
- **Logitとの命名整合**: `LogitEstimator::predict()`（学習データの予測確率のみを返す設計、
  statsmodelsの`results.predict(exog=None)`と同型）が先に実装・マージ済みだったため、OLS側を
  この命名（`fitted_values`プロパティを作らず`predict(new_data=None)`に一本化）に揃えた。
- エラーハンドリングは列不足・型不一致・NaN/無限大とも既存の`ValidationError`の枠組みをそのまま使う
  （専用のエラーバリアントは新設しない）。

### 3.5 `augment()`

- `OLSResults.augment(new_data: pl.DataFrame | None = None, *, interval: Literal["confidence", "prediction"] | None = None, confidence_level: float | None = None) -> pl.DataFrame`。
  `new_data`の意味・エラーハンドリングは`predict()`と完全に同じ。戻り値が
  `Series`ではなく、ソースデータ（`new_data=None`なら学習データ、
  指定時は`new_data`）に予測値の列（`"predicted"`）を付加したpolars DataFrameを返す点が異なる。
  `interval`を指定したときの区間の列は下の「区間（`interval`）」。
- **プロジェクト全体の「DataFrameは返さない」方針（2章）の唯一の例外**。予測値と元データの行対応を
  分かりやすくしたいというユーザー要望（R `broom::augment()`が先行事例）に応えるため。既存の
  `predict()`/`residuals`/`params_table()`は変更せず、この用途専用の新規メソッドとして追加した
  （フラグで戻り値の型を変える設計はboolean trapのため不採用）。
- **付ける列は予測列・残差列・区間の列**。残差列は`new_data=None`のときだけ（`interface-decisions.md`1.8）。
  区間の列は`interval`を指定したときだけで、既定（`None`）では付けない（不要な列を足さない）。
  列順は`new_data=None`なら`residuals`・`predicted`・`lower`・`upper`、`new_data`指定時は
  `predicted`・`lower`・`upper`。`predicted`・`lower`・`upper`をどちらの場合も末尾の連続したブロックにして、
  区間の列が`predicted`から離れないようにする（残差の列は未リリースの機能なので、`predicted`の前に移しても
  公開済みの版に対する破壊的変更にならない）。
- **実装層は`engine_pybind`**（`python_package`側で`predict()`の結果を`with_columns()`するだけでも
  実現できるが、列名衝突のエラー送出のしやすさを優先しユーザー判断でRust側に置いた）。
  `OLSResult`（Rust）に`fit()`に渡された元の`polars.DataFrame`を`source_data: Option<RetainedFrame>`として
  非公開保持し（列を共有する浅いコピーで、データはコピーしない）、`new_data=None`ではそれに予測値の列を
  足して返す。推定に使わない列（取り込めないdtypeの列を含む）もそのまま残る。`new_data`指定時は`predict()`と
  同じ`x`列抽出＋`engine::linear::ols::predict_new_data`を再利用し、`x`列を読んだ`new_data`の浅いコピー
  （`SelectedData.source`）に予測値の列を足す。`new_data`自体に足さないのは、列を読んでから足すまでの
  Pythonのメソッド呼び出しの間に他のスレッドが`new_data`をその場で書き換えると、予測値が違う値の行に付く
  （行を足されると長さが合わず内部エラーになる）ため。
- **列名衝突は`ValidationError`**（ソースデータに既に`"predicted"`列（`interval`指定時は`"lower"`・`"upper"`も）がある場合、`include_intercept=True`
  時の`"const"`列衝突と同じ発想で黙って上書きしない。`engine_pybind::shared::augment::append_predicted_column`）。
- `IVResult.first_stage`の`OLSResults`も、`fit()`に渡されたDataFrameへの参照（`IVResult`と同じオブジェクトで
  コピーしない）を持つので、`augment(new_data=None)`は`OLS`の結果と同じく動く。`source_data`は`Option`だが、
  結果を組み立てた側（`OLS.fit()`と`IVResult`の`fit`）が必ず付けるので、`None`は到達不能で`INTERNAL_ERROR`にする
  （FE・RE・IVと同じ`shared::retained_frame::retained_source`）。

#### 区間（`interval`）

式は`docs/methods/ols.md`「Predictions」が正本。ここには実装上の判断だけを置く。

- **`predict()`は変えない**。戻り値の型を引数で変えないため（上の`predict()`の項）、区間は`augment()`の列として足す。
  `augment()`は元から`DataFrame`を返すので、列が増えても戻り値の型は変わらない。`Series`を返す専用メソッド
  （`predict_interval()`）は後続で足す余地を残し、区間の計算は`augment()`に直接書かず独立した関数
  （`engine::linear::ols`）にする。
- **引数**: `interval`（`"confidence"`＝平均の信頼区間、`"prediction"`＝新規観測の予測区間、`None`＝付けない）と
  `confidence_level`（`fit()`のオプションと同じ名前。省略時は`fit()`時の値）。1回の呼び出しで選べる区間は1つ
  （両方欲しいときは2回呼ぶ）。`confidence_level`の範囲外は既存の`CONFIDENCE_LEVEL_OUT_OF_RANGE`（`ValidationError`）。
  省略時の値のために、結果は`fit()`時の`confidence_level`を保持する（pickleの状態に入る）。
- **`cov_type`**: 信頼区間は`cov_type`で選んだ共分散を使うので全`cov_type`で使える。
  予測区間は誤差分散`σ̂²`の項が同分散を仮定するため`cov_type="classical"`のときだけで、それ以外は`ValidationError`
  （専用のエラーコード）。堅牢な共分散の予測区間を黙って計算しない。
- **分布と自由度**: 係数の信頼区間と同じ`t`分布で、信頼区間の自由度は`stat_df`（クラスターは`G-1`、他は`df_resid`）。
  予測区間は`classical`限定なので`df_resid`。分位点は係数の信頼区間と同じ`critical_value`（大自由度の補正つき）。
- **検査の順**: `interval`の値 → 予測区間の`cov_type` → `confidence_level`の範囲 → データの列（`x`列・WLSは重みの列）。
  列の取り込みより前に、引数だけで分かる誤りを報告する。
- **`x0'Vx0`の計算**: `cov_params`（`V`）を使わず、結果が持つQR分解の`R`と直交座標のミート`M̃`から、
  `R'z = x0`を解いて`z'M̃z`で求める（`orthogonal-coordinates.md`1章）。説明変数の平均が標準偏差より
  桁違いに大きいと`V`の切片の分散が平均の2乗で大きくなり、`x0'Vx0`が桁落ちするため（平均が標準偏差の
  `1e7`倍で幅が1%程度ずれる）。`z`の精度の落ち方は平均と標準偏差の比に比例するだけで、切片のない
  モデルで定数の列が`x`にある場合も同じ。`R`と`M̃`は結果のフィールドでpickleの状態に入る。
  回帰ガード: `tests/cross_method/test_large_offset.py`・`predict_interval.rs`の
  `interval_width_does_not_depend_on_the_offset_of_a_regressor`。
- **`σ̂²`**: 結果に持たず`residuals`と`df_resid`から`Σu²/df_resid`で再計算する（`classical`の`cov_params`の
  スケールと同じ値）。
- **`new_data`の扱い**: `predict()`と同じ`x`列の抽出を共有し、`x`の行列（切片の列を含む）を取り出す経路を足す。
  `x0'Vx0`（`z`の前進代入と2次形式）は行ごとに`O(k²)`。
- テストの参照は statsmodels の`get_prediction().summary_frame()`（主）と R の`predict.lm(interval=)`
  （classical のみ。クロスチェック）。

### 3.6 engine/engine_pybind間のデータ受け渡し・エラー変換

- Arrowゼロコピーは Python→Rust境界（`pyo3-polars`の`PyDataFrame`）の受け渡しを指す。
  polars DataFrame→`faer::Mat<f64>`は2段階: `engine_pybind`が列ごとに`Vec<f64>`へ抽出
  （`shared::column_extraction::extract_f64_column`）→`engine`（`OlsInput::from_columns`）が
  `faer::Mat`を組み立てる。この2回のコピー自体は許容する（QR分解本体のコストに対して無視できる）。
- `engine`はpolars/PyO3を知らない。列名が要る検証（`y`/`x`重複、`"const"`衝突、`x`空リスト）は
  `engine_pybind`側の責務。`confidence_level`範囲は`engine`側が検知するため
  `engine_pybind`側で重複チェックしない。`hac_time`・`cluster`の欠落は、データを読む前の順位で
  報告するので`check_cov_options`が弾く（engineの`cluster`の検査はRust APIの備え）。
- `engine::linear::common::LeastSquaresError` → `PyErr`対応表。各バリアントは`ErrorInfo::report()`で
  カタログ（`engine/src/shared/error_catalog.rs`）の`code`と`params`になり、Python例外のクラスは
  `code`ごとのカタログのクラスで決まる（`code`ごとの文面・`params`は`docs/guide/error-codes.md`）:

  | `LeastSquaresError` | `code` | Python例外 |
  |---|---|---|
  | `Common(InsufficientObservations)` | `INSUFFICIENT_OBSERVATIONS` | `ValidationError` |
  | `Common(MissingClusterColumn)` | `CLUSTER_REQUIRED` | `ValidationError` |
  | `Common(InsufficientClusters)` | `CLUSTER_COUNT_TOO_SMALL` | `ValidationError` |
  | `Common(InsufficientClustersForInference)` | `CLUSTER_COUNT_NOT_ABOVE_SLOPES` | `ValidationError` |
  | `Common(InvalidConfidenceLevel)` | `CONFIDENCE_LEVEL_OUT_OF_RANGE` | `ValidationError` |
  | `Common(InvalidHacBandwidth)` | `HAC_BANDWIDTH_OUT_OF_RANGE` | `ValidationError` |
  | `Common(HacBandwidthNotInteger)` | `HAC_BANDWIDTH_NOT_INTEGER` | `ValidationError` |
  | `NonPositiveWeight`（WLS） | `WEIGHT_NOT_POSITIVE` | `ValidationError` |
  | `SingularMatrix` | `DESIGN_MATRIX_SINGULAR` | `ComputationError` |
  | `Common(NearSingularMatrix { matrix })` | `MATRIX_NEAR_SINGULAR` | `ComputationError` |
  | `Common(OutcomeConstant)` | `OUTCOME_CONSTANT` | `ValidationError` |
  | `Common(PerfectFit)` | `PERFECT_FIT` | `ComputationError` |
  | `Common(DimensionMismatch \| ClusterDimensionMismatch \| NoRegressors \| Internal)`・`WeightDimensionMismatch`・`InterceptColumnLengthMismatch` | `INTERNAL_ERROR` | `ComputationError` |

  `engine_pybind`が同じ`DataFrame`の列から`y`・`x`・`weight`を作るため、`INTERNAL_ERROR`の行は
  Python APIからは起こらない（起きたら実装の誤り）。事後診断検定のバリアント（`InvalidNlags`等）の
  対応は`error-codes.md`を参照。

  `impl From<LeastSquaresError> for PyErr`は書けない（`LeastSquaresError`・`PyErr`ともこのクレート
  外定義の型でorphan ruleに抵触）。関数`least_squares_error_to_pyerr`（`to_pyerr(&err)`を呼ぶだけ）として
  実装し`.map_err(...)?`で変換する。
- バージョン固定: `pyo3=0.29.3` / `polars=0.55.2` / `pyo3-polars=0.28.0`（すべて`=`固定）。
  `pyo3-polars=0.28.0`が`pyo3="^0.29"`・`polars="^0.55.1"`を要求するための組み合わせ。互換性は数字ではなく
  `pyo3-polars`が使う`polars_ffi::version_0`という安定版FFIプロトコルで担保される。
- **使う列だけ取り込む**: `fit_*`と`predict()`/`augment()`の`new_data`は、`PyDataFrame`への変換（全列をArrow経由で取り込む）を
  直接行わず、`check_dataframe`（`polars.DataFrame`か。違えば`TypeError`）→`select_columns`で**推定に指名された列だけ**を取り込む
  （`SelectedData.frame`と元のオブジェクト`SelectedData.source`）。未使用の`UInt128`列がpolars-coreのpanicを、`Extension`列が
  `ComputeError`を起こすのを避けるため（`UNREADABLE_DTYPES`）。ネスト型（`List`・`Array`・`Struct`・`Map`）はどの役割にも
  使えないので、指名されても取り込まない（取り込むと、内側の型やチャンクの分かれ方によって行数が壊れるかpanicし、dtypeの
  エラーではなく`INTERNAL_ERROR`になるため）。指名する列は`fit_*`が`y`・`x`等と各`*Options::data_columns()`
  （`cluster`・`hac_time`・`time`・`dk_time`）から作るので、**列名を持つオプションを足したら`data_columns()`に足す**（足さないと
  `COLUMN_NOT_FOUND`になる）。存在しない列は選ばず、取り込まないdtypeの列は`Null`型の目印の列に置き換え、どちらも列を引く側
  （`extract_f64_column`・`missing_column_error`）が`COLUMN_NOT_FOUND`・`COLUMN_UNSUPPORTED_DTYPE`にする。検査の順序は列を引く位置で
  決まる（`tests/cross_method/test_validation_order.py`）。`augment()`は取り込んだ`DataFrame`ではなく元のオブジェクトに予測値を
  足すので、推定に使わない列も出力に残る（参照を持つだけでコピーしない）。
- **役割の検査**: `engine_pybind/src/shared/validation.rs`の`validate_role_non_empty`・`validate_no_duplicate_within_role`・`validate_no_const_collision`・
  `validate_no_duplicate_roles`を全手法が使い、同じ検査を独自実装しない。`y`/`x`は`validate_common_roles`（OLS・Logit・Probit・Tobit）か
  `validate_weighted_roles`（WLS）でまとめて呼び、「空の`x`→`y`/`x`の重複→（WLSのみ）`weight`/`y`の重複→`x`内の重複→`"const"`」の順に
  する（役割間の重複を先に報告し、`docs/guide/validation.md`の順序を全手法で揃える。`weight`を別に呼ぶと崩れる）。
- **列どうしの行数の不一致は検査しない**: 同じDataFrameから抽出する限り到達不能（polarsのDataFrameは全列が同じ長さ）。
- **`cov_type`の検査は3段**: `parse_cov_kind`（値。正規形は`CovKind::name()`）→`check_cov_options`（`cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`の
  未使用→`hac_time`・`cluster`の欠落）→`resolve_cov_type`（列を抽出して`CovType`にする）。`fit`の報告順はDataFrameを見ない検査→役割→
  `y`/`x`（WLSは`weight`）の列→`cluster`/`hac_time`の列。関数は`&OLSOptions`ではなく個々のフィールド値を取り、`OLSOptions`・`WLSOptions`・
  `IVOptions`の`fit`が展開して渡す。`cluster`・`hac_time`は該当する`cov_type`のときだけ抽出する。`WLSOptions`は`OLSOptions`と同じ
  フィールドを独立に持つ（共通の構造体にしない理由は`nonlinear-common.md`10章と同じ）。
- **事後診断の配線**: `OLSResult`の`#[pymethods]`は`ols/result.rs`に1ブロックだけ置き（`multiple-pymethods`を使わない）、本体は
  `linear/diagnostics.rs`の自由関数（`run_white_test`等。WLSと共通で`DiagnosticModel`に対して汎用）で、メソッドが`guard`で包んで呼ぶ。`OLSResult`は推定量を持たないので、
  `source_data`と`param_names`から`x`の列だけを取り込み直し、保持している残差と合わせてengineに渡す（`source_data`が
  無ければ到達不能で`INTERNAL_ERROR`）。`has_intercept`は保持フィールドを使う（`include_intercept=false`で`x`に`"const"`列が
  ありうるので`param_names[0]`から推定しない）。引数は`&Bound<PyAny>`で受けて`extract_strict_text`/`extract_strict_int`/
  `extract_column_list`で型を厳密に検査する（`bool`・`float`は`TypeError`）。`nlags`は`i64`のままengineに渡す（範囲と飽和はengine）。
  Breusch-Paganの`variables`はモデルの`x`・`y`との重複を検査しない（モデル外の列・`y`も`Z`にできる）。元のデータの有無の検査は
  型の検査より後。

### 3.7 テスト

- 許容誤差: classical/HC0-3/cluster/係数はRとの実測で相対誤差1e-14程度のため`rtol_strict=1e-8`（`tests/support/common/_tolerances_linear.py`の`ols_crosscheck`）。
  HACも同じ`rtol_strict`（R側は`NeweyWest(adjust = FALSE)`。`adjust = TRUE`（`NeweyWest`の既定は`FALSE`。`kernHAC`・`vcovHAC`の既定）は共分散に
  `n/(n-k)`を掛けるが本実装・statsmodelsは掛けず、このスカラー倍だけが差の全てで、
  小標本（n=20）・高次元（k=21）を含む全合成シナリオで機械精度一致する）。
- HACの実データは時系列のWooldridge `prminwge`（`lprepop ~ lmincov + lusgnp`、年次昇順でn=38、
  行順を`hac_time`にする）でstatsmodels・Rの両方と照合する。横断面の`wage1`/`gpa2`/`mroz`はHACの対象外。
- `tests/linear/` に4ファイルで役割分担する:
  `test_ols_api.py`（成功パスの構造・API・オプション反映・`predict()`/`augment()`）/
  `test_ols_validation.py`（`ValidationError`/`ComputationError`パス）/
  `test_ols_reference.py`（statsmodels主リファレンスとの数値照合、`ols.json`＋ライブ照合）/
  `test_ols_crosscheck.py`（R独立実装、`ols_crosscheck.json`）。一般的なテスト方針は
  `.claude/rules/testing-policy.md`を参照。
- `hac_bandwidth_used`（自動選択の値）は、`tests/linear/test_ols_api.py`が複数の標本サイズ
  （境界`n=51200`を含む）でPython側の独立実装`benchmark.common.hac_auto_lag`と直接比較する
  （Rust側`shared::covariance::resolve_hac_bandwidth`との式の一致の直接検証。WLS・IV・FE/REのDKも各`*_api.py`で同様）。
- OLSの照合にpyfixestは使わない（v0.60.0のHC2/HC3がfixestと系統的に乖離し、HC1用の小標本補正が
  加わっているとみなすと説明できる差だったため。原因は断定していない。性能比較にも使わない:
  [`../performance/ols.md`](../performance/ols.md)）。
- 実データセット: `wage1`（`lwage ~ educ + exper + tenure`）・
  `gpa2`（`colgpa ~ sat + hsperc + tothrs`）・
  `mroz`（`inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6`、Logit/Probitと同じ
  回帰式。被説明変数が0/1の線形確率モデルで、分散がxに依存するためclassicalとHC0-3の差が大きく出る）の
  Wooldridgeデータセット3つ、classical/HC0-3で主リファレンス（statsmodels、`test_ols_reference.py`）・
  独立実装（R、`test_ols_crosscheck.py`）の両方と照合する。`mroz`はクラスターに使える自然なカテゴリ列が
  無く（`city`はG=2でG<=qのため`ValidationError`）、HACも時系列順が無いため対象外。
- 列数・列順に依存するapiテスト（`param_names`の並び、`params_table`/`conf_int`のキー、
  `predict()`/`augment()`の列の扱い、`include_intercept=False`）は、共有の`dataset`（説明変数2列）
  ではなく凍結済みの`synthetic_baseline_wide.csv`（`wide_dataset`フィクスチャ、n=100・x1..x8、
  切片を含む真の係数は全て0.75以上離した値、`benchmark.linear.constants.WIDE_BETA`）で行う。2列だと
  列の取り違えは1通りの入れ替えしか起こり得ず、3列以上が絡むバグを検出できないため。真の係数との
  近さ（標準誤差の5倍以内）で並びを確認し、係数・標準誤差・t値・p値・信頼区間が列名ごとに
  statsmodelsと一致することを`test_ols_reference.py`（WLSは`test_wls_reference.py`）で確認する。WLSの`test_wls_api.py`も同じデータを使う
  （重みは同CSVの`weight`列）。列数に依存しない`ValidationError`系は小さい`dataset`のまま。
  `wage1`はさらに地域ダミー（northcen/south/west、基準northeast）から合成したregion列
  でのクラスターロバストSE（実データでのグループ列、4グループ・不均衡サイズ）も両方で検証する。
- `engine`側は上記の固定シナリオ単体テストに加え、property-basedテスト（`proptest`、
  `engine/src/linear/ols/fit/tests/proptests.rs`）で不変条件を検証する（詳細な方針は
  `engine-testing.md`「property-basedテスト」参照）。対象プロパティ: 定数項ありなら残差和は常に0、
  yのスカラー倍で係数（切片含む）も同じ倍率でスケールする、xの列順序を入れ替えても係数名で
  対応付ければ値は変わらない、HC0の標準誤差は常にHC1以下。いずれも意図的なバグ注入により
  実際に検出できることを確認済み。
- `white_test()`（3.9節）・`breusch_godfrey_test()`（3.10節）は、診断検定1つで1ファイルにまとめた
  `test_ols_white.py`・`test_ols_breusch_godfrey.py`に置く（上記4分割と同じ区分を1ファイル内に持つ）。
- 上記4ファイルの役割分担（リファレンス実装との数値照合）とは別に、`test_ols_api.py`に
  クラスターロバストSEの統計的健全性チェックを1本持つ
  （`test_cluster_se_exceeds_classical_under_intra_cluster_correlation`）。
  既存のクラスター系テストは誤差i.i.d.なデータに疑似グループラベルを後付けしたもので、
  「クラスターロバストSEが真のクラスター内相関がある状況で意図通り機能するか」は未検証
  だった。説明変数・誤差の両方にクラスター内相関を
  持たせたMoulton型DGPを使い、クラスターSEが古典的SEより明確に大きくなることを確認する
  （seed固定、実測レンジに対し十分なマージンを持たせた閾値で判定）。リファレンス実装との
  数値比較ではなく本実装内で完結した健全性チェックのため、`freeze.py`の固定CSVパイプラインは
  経由せずテスト内でDGPを都度生成する。

### 3.8 パフォーマンス（要約）

releaseビルド（`maturin develop --release`）必須（debugビルドは最大140倍遅い）。
classical/HC1/clusterはstatsmodels以上に高速、HACも大規模データではほぼ互角。
メモリはengineが一貫して最小。詳細な実測データは[`../performance/ols.md`](../performance/ols.md)参照。
faerのグローバル並列度は`engine::shared::parallelism::ensure_serial()`で常時`Par::Seq`に固定
している（tall-skinnyな設計行列では暗黙の全コア並列化が高速化せず、多コア機・負荷下で
不安定になったため。`.claude/rules/rust-style.md`「パフォーマンス」、実測は`docs/performance/ols.md`）。

### 3.9 `white_test()`（事後診断）

- `OLSResults.white_test(*, statistic: Literal["lm", "f"] = "lm") -> WhiteTestResult`。事後診断なので
  `fit()`では計算せず、利用者が選んで呼ぶ（`docs/spec/inference-conventions.md`6章）。結果型は検定共通の
  frozen dataclass `DiagnosticResult`（`statistic`/`p_value`/`df`/`df_denom`/`distribution`、`to_dict()`）
  を継承した`WhiteTestResult`（追加フィールド`aux_terms`/`dropped_terms`）。`distribution`は
  `Literal["chi2", "f"]`の文字列（`stat_dist`と同じ流儀）。
- **定義**: 補助回帰・統計量の定義は[`docs/methods/ols.md`](../methods/ols.md)。LM/F版は戻り値を分けず`statistic`引数で選ぶ（型を単純にするため）。
- **補助回帰は常に定数を含める**（元のモデルが`include_intercept=False`でも同じ）。`aux_terms`の
  先頭は常に補助回帰の定数`"const"`。元のモデルに定数が無くても補助回帰の定数があることを結果で
  読めるようにするため。元のモデルが`include_intercept=False`で`x`に`"const"`という名前の列を
  持つ場合は`"const"`が2つ現れるが、先頭が補助回帰の定数である（位置で区別できる）。
- **項と除外ルール**: 項は`x`の各列・各列の二乗・列の組の積の順（ラベルは`"x1"`/`"x1^2"`/`"x1:x2"`）。
  定数列（全て0を含む）と、先に採用した項と数値的に同一の列（相対許容誤差1e-12。ダミーの二乗
  `d*d == d`、排他的ダミー同士の積が全て0になる場合等）を除き、除いた項を`dropped_terms`に返す。
  定数の説明変数（`include_intercept=False`のモデルに入れた定数列）を含む項は、その定数倍の別の項
  なので値の比較を待たず全て除く。**`df`は除外後の項の数（ランクに基づく）**。`fit()`は完全な
  多重共線性を`ComputationError`で弾くが、補助回帰の重複はテスト自身の構成（`d² = d`）から機械的に
  生じ利用者のモデル指定の誤りではないため、ここでは除いて続行する（何を使ったかは結果で見える）。
  さらに、標準化後の列で補助回帰の定数と先に採用した項の線形結合でほぼ表せる項（`independent_columns_in_order`、
  許容誤差1e-7、Rの`lm`と同じ値。ただし判定は標準化した列に対して行い、Rは生の列に対して行うので、平均に対して変動が1e-7未満の列はRだけが落とす）を列順で後ろから除き、`dropped_terms`の末尾に足す。保存時に丸められた
  二乗列（`401ksubs`の`incsq`は`inc²`と最大で相対6e-8違う）は1e-12の重複判定を超えるが従属に近く、除かないと
  列を単位ノルムに揃えた条件数が`5e7`を超えて失敗した。除いても必ず条件数のガードを通るわけではなく、許容誤差をわずかに超える列が多数残るとガードで失敗する。観測数の検査は従属列を除く前の列数（定数・重複を除いた数）で行い、
  値の偶然で観測数不足を通さない。Breusch-Paganも同じ除外を共有する。
  ラベルは出力専用で、式としてパースしない・引数に受け付けない（formula方式を採らない方針
  〔CLAUDE.md 2章〕は入力の設計の話）。
- **数値の扱い**: 補助回帰の各列は標準化してから回帰する。定数ありの`R²`は列の平行移動・スケールで
  変わらないが、生の値のままだと平均が標準偏差より桁違いに大きい変数（賃金・人口等）の二乗項が
  元の列とほぼ共線になり、`fit()`の特異性判定・条件数チェックで誤って失敗するため（実測: 平均5e3、
  SD1e3の列で失敗）。`R²`が非有限、または1以上ならF統計量が定義できず`ComputationError`
  （`f64::max`はNaNを無視して0.0を返すため、丸める前に非有限を判定する）。
- **エラー**: `statistic`が不正・観測数が補助回帰の列数（定数込み）以下
  （`LeastSquaresError::InsufficientObservationsForAuxRegression`、`CommonError::
  InsufficientObservations`は元のモデルの`k`を指すためメッセージを分けた）・全ての`x`が定数は`ValidationError`。従属列を除いたあとも
  補助回帰が推定できない場合は`ComputationError`（メッセージに
  `White test`と補助回帰であることを含め、元のモデルの共線性と取り違えないようにする）。
- **実装**: engineの`linear::diagnostics::white_test`（`x`の列・列名・残差を受け取り、補助回帰に
  `OlsEstimator::fit`〔`CovType::Classical`〕を再利用）。`OLSResult`は`OlsEstimator`を保持しないため
  `engine_pybind`が元のデータと`param_names`から`x`の列だけを取り込んで渡す（`linear/common.rs`の`predict_out_of_sample`と同じ経路、
  `augment()`と同様に元のデータが無ければ`ValidationError`）。LM/Fの両方をengineが計算し、
  `statistic`の選択は`engine_pybind`。p値は`statrs`の`sf`（`1 - cdf`は裾で潰れるため使わない）。
- **リファレンスとの関係**: statsmodels `het_white`は補助回帰の項の重複・従属を除かないが、補助回帰を`OLS`で
  当てはめ自由度をランク（`df_model = rank - k_constant`）で数えるため、ダミーの二乗のような重複列
  があっても本実装と一致する（`SingularMatrixWarning`は出る）。Rは`lmtest::bptest(studentize = TRUE)`
  （Koenker版、`n·R²`）。F版はRに専用関数が無いため同じ補助回帰の`lm`から計算する。いずれも
  `lm`のエイリアス処理でランクに基づく自由度になる。**ほぼ従属な項は、Rは`lm`の許容誤差1e-7でエイリアスにして
  本実装と一致するが、`het_white`は残すので`df`・統計量が異なる**。そのため`401ksubs_polynomial`（`WHITE_NEAR_DEPENDENT_TERMS`）の
  statsmodelsの照合は、`het_white`ではなく、その項を除いた補助回帰を`OLS`で当てはめた値（Rと同じ項の集合）と行う。
- **テスト**: `tests/linear/test_ols_white.py`の1ファイルにまとめる（構造・エラーパス・statsmodels凍結
  フィクスチャ`ols_white.json`・Rクロスチェック`ols_white_crosscheck.json`）。合成データの
  `WHITE_SYNTHETIC_SCENARIOS`（`baseline_df1`〔n=5で補助回帰に足りない〕・`scale_variance`・
  `perfect_multicollinearity`〔元の`fit()`が失敗〕を除く、説明変数1個の`baseline_k1`を含む）、
  baselineの`include_intercept=False`、Wooldridge実データ（`wage1`・`gpa2`・ダミーを含む
  `wage1_dummies`・二乗列を含む`wage1_polynomial`・保存時に丸められた二乗列でほぼ従属な項が出る`401ksubs_polynomial`・排他的ダミーの`wage1_region`・線形確率モデルの`mroz`）を、statsmodels・R
  の両方と照合する。観測数の境界（`n = k`で拒否、`n = k + 1`で成功し`df_denom = 1`）と、重複除外後の
  列数での境界判定も確認する。許容誤差は`ols_white_reference`/`ols_white_crosscheck`（`rtol=1e-8`、
  実測最大相対誤差約2e-12）。p値は絶対誤差フロアを使わず相対誤差のみで比較する（裾の1e-39級の
  p値が`sf`ではなく`1 - cdf`で0に潰れる回帰を検出するため）。engine側は`diagnostics/`配下の各ファイルの`mod tests`（statsmodels値との照合、ダミー・定数・スケール・
  NaN残差・共線等）。

### 3.10 `breusch_godfrey_test()`（事後診断）

- `OLSResults.breusch_godfrey_test(time: str, nlags: int, *, statistic: Literal["lm", "f"] = "lm")
  -> BreuschGodfreyTestResult`。事後診断なので`fit()`では計算しない（`docs/spec/inference-conventions.md`
  6章）。結果型は`DiagnosticResult`を継承した`BreuschGodfreyTestResult`（追加フィールド`nlags`。
  `df`と同じ値だがラグ次数を直接読めるよう別に持つ）。
- **`time`と`nlags`は必須引数**。行順を時間順とみなす暗黙の既定は置かない（`hac_time`と同じ理由。
  横断面データでは順序に意味が無く、この検定自体が意味を持たない。パッケージは警告を出さない）。
  `nlags`も、statsmodelsの既定`min(10, n//5)`・Rの`order = 1`のどちらも恣意的な値のため既定を置かない。
  `nlags`は`int`（`bool`・`float`は`TypeError`）、1以上（未満は`ValidationError`）。
- **定義**: 補助回帰・統計量の定義は[`docs/methods/ols.md`](../methods/ols.md)（Greene・R `lmtest::bgtest`と同じ）。`û`は`X`と直交するOLS残差なので、LM版は補助回帰の残差二乗和`SSR_u`だけから`n·(1 - SSR_u/Σû²)`と書ける。
- **サンプル前期間のラグは0で埋める**（statsmodels・R `bgtest`の既定・Stataと同じ）。補助回帰の観測数は
  常に`n`。観測を落とす版（R `fill = NA`）は対応する主リファレンスが無いため提供しない。
- **補助回帰は元のモデルの`X`をそのまま使い、`include_intercept=False`でも定数を足さない**（R・Greeneの定義）。
  statsmodelsは切片なしのモデル（`k_constant == 0`）でだけ補助回帰に定数を足すため定義が異なり、
  このケースはRのみで照合する（切片ありはstatsmodels・Rの両方）。
- **時間順**: `time`はデータ（`fit()`に渡したDataFrame）の列名。値の昇順が時間順で、`hac_time`と同じ
  `extract_time_order_ranks`で順位にする（整数・浮動小数・`Decimal`・`Date`・`Datetime`、同値・欠損値・
  NaN・無限大は`ValidationError`）。**値の間隔（欠番）は見ず、並べた順にラグを取る**。
- **数値の扱い**: 補助回帰は`OlsEstimator::fit`を使わず、列ノルムでスケールした列ピボットQRで
  `SSR_u`を直接求める（必要なのは`SSR_u`だけ）。Whiteと違い列を標準化（中心化）しないのは、切片なしの
  モデルを元の`X`のまま扱うため中心化すると列空間が変わるから（`SSR_u`は列の正のスケールでは変わらない）。
  完全適合（`SSR_u`が`k_aux·ε·Σû²`以下）はFの分母が0になるため`ComputationError`。
  補助回帰の行列は`allocate_aux_matrix`で`try_reserve`してから埋め（サイズのオーバーフローと確保失敗を
  `BREUSCH_GODFREY_MATRIX_TOO_LARGE`にする。QRの内部複製分も試しに確保する）、列のスケールはその場で書き換えて複製を増やさない。
  `nlags`に割合・固定値の上限を置かないのは統計的に正当化できないため（上限は`n > k + nlags`のみ）。
- **エラー**: `statistic`不正・`nlags < 1`・観測数が補助回帰の列数`k + nlags`以下
  （`InsufficientObservationsForAuxRegression`）・`time`列の不備・元のデータが無い結果は
  `ValidationError`、型違い（`time`/`statistic`が`str`でない・`nlags`が`int`でない）は`TypeError`。
  補助回帰が特異（ラグが`X`と共線）・残差が全て0・完全適合・非有限は`ComputationError`
  （メッセージに`Breusch-Godfrey test`を含め、元のモデルの共線性と取り違えないようにする）。
  残差が全て0・完全適合は元の`fit()`が先に`ComputationError`にするためPython経由では
  到達しにくく、Rustの単体テストで担保する。
- **実装**: engineの`linear::diagnostics::breusch_godfrey_test`（説明変数の列・`has_intercept`・残差・
  時間の順位・`nlags`）。`engine_pybind`が元のデータから`x`と時間列だけを取り込んで渡す
  （`white_test()`と同じ経路、元のデータが無ければ`ValidationError`）。LM/Fの両方をengineが
  計算し、`statistic`の選択は`engine_pybind`。
- **リファレンス**: 切片ありはstatsmodels `acorr_breusch_godfrey`（主）とR `bgtest`（`type = "Chisq"/"F"`、
  `fill = 0`）、切片なしはR `bgtest`のみ。
- **テスト**: `tests/linear/test_ols_breusch_godfrey.py`の1ファイル（構造・エラーパス・statsmodels凍結
  フィクスチャ`ols_breusch_godfrey.json`・Rクロスチェック`ols_breusch_godfrey_crosscheck.json`）。
  合成データ（`BG_SYNTHETIC_SCENARIOS`、行番号を時間列にする）×`nlags = 1, 4`、切片なし（baseline・
  autocorrelated、Rのみ）、Wooldridge実データ`phillips`（`inf ~ unem`、行を無作為に並べ替えて`year`を
  時間列として渡す）を照合する。許容誤差は`ols_breusch_godfrey_reference`/`_crosscheck`（`rtol=1e-8`、
  実測最大相対誤差約6e-12、p値は相対誤差のみ）。観測数の境界（`n = k + nlags`で拒否、
  `n = k + nlags + 1`で成功し`df_denom = 1`）、時間列による並べ替え、時間列のdtype、`cov_type`非依存も確認する。
- **`nlags`の上限とメモリ**: 上限は数理的な条件`n > k + nlags`（`df_denom >= 1`）だけで、観測数に対する
  割合や固定値の上限は置かない（統計的に正当化できる線がなく、R・statsmodelsも置かない）。補助回帰は
  `n × (k + nlags)`の行列を作るため、`nlags`が`n`に近く`n`が大きいと確保できないことがある。行列の
  サイズ計算のオーバーフローと確保の失敗（QR分解が内部で確保する同サイズの複製を含む）は、プロセスを
  異常終了させず`ComputationError`（`nlags`を小さくするよう促す）にする。ただしLinuxのメモリの
  オーバーコミットにより、確保には成功しても実際に使うと終了させられる場合は検知できない。

### 3.11 `breusch_pagan_test()`（事後診断）

- `OLSResults.breusch_pagan_test(*, variables: list[str] | None = None, statistic: Literal["lm", "f"] = "lm", studentize: bool = True)
  -> BreuschPaganTestResult`。`fit()`では計算しない事後診断（`docs/spec/inference-conventions.md`
  6章）。結果型は`DiagnosticResult`を継承した`BreuschPaganTestResult`（追加フィールドは
  `WhiteTestResult`と同じ`aux_terms`・`dropped_terms`）。`cov_type`には依存しない。
- **定義**: 補助回帰・統計量の定義は[`docs/methods/ols.md`](../methods/ols.md)。`studentize=True`（既定）はKoenkerの標準化版（R `bptest(studentize = TRUE)`・statsmodels `het_breuschpagan(robust = True)`と同じ）、`studentize=False`は元のBreusch-Pagan（1979）の`ESS/2`版（誤差の正規性を仮定する。R `bptest(studentize = FALSE)`・`robust = False`と同じ）。LM統計量だけが変わり、F版・自由度・補助回帰の項は同じ（`R²`は`u²`のスケールに依らない）。`ESS/2`は`R²·Σ(u²-m)²/(2m²)`（`m = mean(u²)`）として補助回帰の`R²`から求め、補助回帰は両版で共通。`studentize`は`bool`のみ（`None`・整数は`TypeError`）で、キーワード専用。
- **`variables`**: 不均一分散の原因と疑う変数の列名のリスト（`x`と同じくlist渡し、式は使わない）。
  既定（`None`）はモデルの説明変数。**モデルに入っていない列や`y`列も指定できる**（拒否しない。
  BP検定の本質は`Z`を利用者が選ぶことで、R `varformula`・statsmodels `exog_het`も同じ）。型・検査は`x`と
  同じ（`list`以外・`str`以外の要素は`TypeError`、空リスト・同じ列名の重複・存在しない列・数値として
  使えないdtype・欠損値/NaN/無限大は`ValidationError`）。ただし`"const"`という列名は拒否しない
  （`aux_terms`の先頭の定数と紛れるが位置で区別できる）。
- **補助回帰は常に定数を含める**（`include_intercept=False`でも同じ）。`aux_terms`の先頭は常に`"const"`、
  項のラベルは列名そのまま。White検定と同じ除外ルール: 定数列と、先に指定した列と数値的に同一の列
  （相対許容誤差1e-12）を除いて`dropped_terms`に返し、**`df`は除外後の列数（ランクに基づく）**。
  除くのは定数と完全に同一な列だけで、`2 * x1`のような同一ではない共線列は除かず`ComputationError`
  （全カテゴリのダミーと定数の組み合わせも同様。`white_test()`と同じ制限）。補助回帰の各列は標準化して
  から回帰する（`R²`は変わらず、平均の大きい変数でも失敗しない）。
- **エラー**: `statistic`が不正・観測数が補助回帰の列数（定数込み`q + 1`）以下・全ての`variables`が定数は`ValidationError`。補助回帰が除外後も特異、
  または`R²`が定義できない（残差の二乗が定数等）場合は`ComputationError`（メッセージに
  `Breusch-Pagan test`と補助回帰であることを含める）。
- **実装**: engineの`linear::diagnostics::breusch_pagan_test`（`z`の列・列名・残差を受け取る）。
  `white_test`と補助回帰以降の処理（項の除外・標準化・統計量・p値、`squared_residual_aux_test`）を共有し、
  違いは補助回帰の説明変数（`x`・二乗・交差項か、`variables`そのものか）だけ。`engine_pybind`が
  元のデータから`variables`（既定は`param_names`から取り出した`x`）の列だけを取り込んで渡す。
  p値は`statrs`の`sf`。
- **リファレンスとの関係**: 主リファレンスはstatsmodels `het_breuschpagan(robust=True)`。`exog_het`に
  定数が無いと補助回帰に定数を入れないため、常に定数列を足して渡す。**LMのp値の自由度を列数-1で数え
  列のランクを見ない**ため、定数列・重複列を含む`Z`は除いた後の列を渡す（`reference_variables`）。
  定数・重複を落とす挙動そのものはR `lmtest::bptest(studentize = TRUE)`（自由度は補助回帰の
  ランク-1）にそのまま渡して照合する。F版はRに専用関数が無いため同じ補助回帰の`lm`から計算する。
- **テスト**: `tests/linear/test_ols_breusch_pagan.py`の1ファイルにまとめる（構造・エラーパス・
  statsmodels凍結フィクスチャ`ols_breusch_pagan.json`・Rクロスチェック`ols_breusch_pagan_crosscheck.json`）。
  合成データの`BP_SYNTHETIC_CASES`（`Z`＝モデルのxで`WHITE_SYNTHETIC_SCENARIOS`、`baseline`の`Z`をモデルの
  一部・モデル外の列にしたケース、切片なし、定数列・重複列を含むケース、`baseline_df1`〔n=5で`df_denom = 1`の成功パス。White検定では列数不足〕、誤差分散が`|x1|`に比例する`heteroskedastic`で`Z = |x1|`にして実際に棄却する裾のp値の経路）と、Wooldridge実データ
  （`hprice1`・`hprice1_log`〔教科書の例8.4の公表値とも照合〕・`wage1`・モデル外の列を`Z`にした
  `wage1_outside_model`・線形確率モデルの`mroz`）を、statsmodels・Rの両方と照合する。観測数の境界（`n = q + 1`で拒否、
  `n = q + 2`で成功し`df_denom = 1`）も確認する。許容誤差は`ols_breusch_pagan_reference`/
  `ols_breusch_pagan_crosscheck`（`rtol=1e-8`、実測最大相対誤差約2e-12）。p値は相対誤差のみで比較する。

### 3.12 `jarque_bera_test()`（事後診断）

- `OLSResults.jarque_bera_test() -> JarqueBeraTestResult`。引数なし。`fit()`では計算しない事後診断
  （`docs/spec/inference-conventions.md`6章）。結果型は`DiagnosticResult`を継承した
  `JarqueBeraTestResult`（追加フィールドは`skewness`・`kurtosis`）。`distribution="chi2"`・`df=2`・
  `df_denom=None`。
- **定義**: [`docs/methods/ols.md`](../methods/ols.md)。補助回帰を使わず、残差だけから計算する
  （`engine/src/linear/diagnostics/jarque_bera.rs`）。元のデータを再抽出しない。
- **中心化と自由度**: 残差を平均で中心化してからモーメントを取る。切片なしのモデルの残差は平均が0とは
  限らず、statsmodels `jarque_bera`・R `tseries::jarque.bera.test`も中心化するため、これに揃える。
  `n`は観測数のままで、回帰係数の数による補正はしない（自由度は2）。尖度は超過尖度ではなく`K`が3の定義
  （statsmodelsと同じ。`kurtosis`フィールドもこの値）。
- **数値の扱い**: 残差を最大偏差で割ってからモーメントを取り、残差が極端に大きい・小さいときの
  桁あふれ・アンダーフローを避ける（`S`・`K`は尺度に依らない）。p値は`χ²(2)`の上側確率`exp(-JB/2)`
  （自由度2の閉形式。`1 - cdf`のように裾で潰れない）。残差が空・非有限・数値的に定数（分散0）のときは
  `DIAGNOSTIC_STATISTIC_UNDEFINED`（`test="JARQUE_BERA"`）。
- **リファレンスとの関係**: 主リファレンスはstatsmodels `jarque_bera`、独立実装はR
  `tseries::jarque.bera.test`。`tseries`のp値は`1 - pchisq`で計算され裾が桁落ちする（強く非正規な残差で
  0に潰れる）ため、Rのp値は`tseries`の統計量から`pchisq(lower.tail = FALSE)`で求めて照合し、
  `tseries`自身のp値は十分大きいケース（`min_p_tseries`以上）だけ照合する。Rは歪度・尖度を返さないので、
  それらは中心化したモーメントによる定義式の確認に留まる。
- **テスト**: `tests/linear/test_ols_jarque_bera.py`の1ファイルにまとめる（構造・定義式との一致・エラー
  パス・statsmodels凍結フィクスチャ`ols_jarque_bera.json`・Rクロスチェック`ols_jarque_bera_crosscheck.json`）。
  合成データの`JB_SYNTHETIC_SCENARIOS`（`baseline_df1`〔n=5〕を含む）と切片なしのケース、Wooldridge
  実データの`JB_WOOLDRIDGE_CASES`を両リファレンスと照合する。許容誤差は`ols_jarque_bera_reference`/
  `ols_jarque_bera_crosscheck`（`rtol=1e-8`、実測最大相対誤差約2e-12）。

### 3.13 `reset_test()`（事後診断）

- `OLSResults.reset_test(*, powers: tuple[int, ...] | list[int] = (2, 3), statistic: Literal["lm", "f"] = "lm")
  -> ResetTestResult`。`fit()`では計算しない事後診断（`docs/spec/inference-conventions.md`6章）。
  結果型は`DiagnosticResult`を継承した`ResetTestResult`（追加フィールドは`powers`・`dropped_powers`）。
  `powers`にデフォルトがあるのでキーワード専用。`cov_type`には依存しない。
- **定義**: [`docs/methods/ols.md`](../methods/ols.md)。当てはめ値`ŷ`の冪を足した回帰の残差二乗和から
  `F`と`LM = n·(SSR_r - SSR_u)/SSR_r`を求める（`engine/src/linear/diagnostics/reset.rs`）。足すのは
  `ŷ`の冪だけ（regressor・princompの型は扱わない）。
- **`powers`**: 異なる2以上の整数（空・重複・2未満は`RESET_POWERS_INVALID`の`ValidationError`）。1は
  `X`に入っている、0は定数、負・分数は`ŷ`が負で定義できず、多項式近似という検定の趣旨から外れる。
  緩めるのは後方互換の変更で済むため、最初は厳しくする。型は`list`/`tuple`の`int`（`bool`・`float`は
  `TypeError`）。
- **自由度はランク**: 足した列のうち、元の列・先に足した列に従属するもの（`ŷ`が少数の値しか取らず
  `ŷ^p`が`X`の列空間に入る）をRの`lm`と同じ規則（列順に見て従属する列を除く、許容誤差`1e-7`）で除き、
  残った列数を`df`にする。除いた冪は`dropped_powers`。全ての冪が従属すると`F`の分子の自由度が0で
  定義できず`DIAGNOSTIC_STATISTIC_UNDEFINED`。**R `lmtest::resettest`・statsmodels `linear_reset`は
  列の本数で数える**ため、退化したケースだけこの2つと異なる（通常のケースは一致）。
- **`ŷ`の扱い**: 最大絶対値で割ってから冪をとる（`ŷ^p`の桁あふれ・アンダーフローを避ける。列の
  スケールは`SSR_u`に影響しない）。`SSR_u`は列ノルムでスケールした列ピボットQRで解く（Breusch-Godfrey
  と同じ。補助回帰の行列は`X`と同サイズなので確保失敗の専用エラーは持たない）。
- **リファレンスとの関係**: 主リファレンスはstatsmodels `linear_reset(test_type="fitted", use_f=True)`
  （F版。LM版は無いので`n·(SSR_r - SSR_u)/SSR_r`を独立に計算）。Rは`lm`に`fit^p`を足して`anova`
  （`lm`が従属する列を落とし、`anova`は残差自由度の差で数えるのでランク基準）。`lmtest::resettest`は
  `y`を標準化し切片ありでは`y`を中心化してから`ŷ`を作る（既定の`2:3`では足した列が張る空間が同じで
  一致するが、連続でない冪では別の定義になる）うえ、自由度は列の本数なので、冪が`2:3`で従属が
  無いケースだけ参考値として照合する。`many_regressors`（`ŷ`の冪の列がほぼ共線）では、`linear_reset`が
  係数から作るWald検定のFが桁落ちして残差二乗和ベースの値と1.7e-6ずれる（LM版は一致）。
- **テスト**: `tests/linear/test_ols_reset.py`の1ファイルにまとめる（構造・定義式との一致・退化ケース・
  エラーパス・statsmodels凍結フィクスチャ`ols_reset.json`・Rクロスチェック`ols_reset_crosscheck.json`）。
  合成データの`RESET_SYNTHETIC_CASES`（White検定と同じシナリオ＋`baseline`の冪の組＋切片なし）と
  Wooldridge実データの`RESET_WOOLDRIDGE_CASES`を両リファレンスと照合する。許容誤差は
  `ols_reset_reference`/`ols_reset_crosscheck`（`rtol=1e-8`、`many_regressors`のF版だけ`1e-5`）。

### 3.14 `durbin_watson_test()`（事後診断）

- `OLSResults.durbin_watson_test(time, *, alternative="greater", method="exact") -> DurbinWatsonTestResult`。
  `fit()`では計算しない事後診断。結果型は`DiagnosticResult`を直接継承（追加フィールドは`nobs`・`method`・
  `alternative`）。`time`は必須（Breusch-Godfreyと同じ。`extract_time_order_ranks`、同値は`ValidationError`）。
  `cov_type`には依存しない。`statistic`引数は持たない（LM/F版が無い）。
- **`df`・`df_denom`を持たない**: 統計量の帰無分布が`X`に依存する非標準の分布でχ²でもFでもない。
  `df`を`int | None`に広げず、`DiagnosticResult`を共通部分（`statistic`・`p_value`・`distribution`）に
  絞り、`df`・`df_denom`は継承型`ChiSquareFResult`に移した（他の検定とC統計量はこちらを継承）。
  `distribution`は`"dw_exact"`（`method="exact"`）と
  `"normal"`（`method="normal"`）。
- **`method`の既定は`"exact"`で、標本サイズによる暗黙の切替えはしない**（R `dwtest`の`n < 100`で
  厳密という既定は採らない）。厳密法は`O(n³)`・メモリ`O(n²)`で、`n`の上限は設けず、遅いことを
  docstringと公開ドキュメントで案内する（`n=1500`で約0.8秒）。大きい`n`は`method="normal"`。
- **厳密法の計算**: `P(d ≤ c) = P(Σ(λ_i - c) z_i² < 0)`をImhofの反転式で求める
  （`engine/src/linear/diagnostics/durbin_watson.rs`）。`λ_i`は`MAM`の大きい方から`n - k`個の固有値で、
  `MAM`は`Q`（時間順の`X`の正規直交基底）から`A - Q(AQ)' - (AQ - QG)Q'`（`G = Q'AQ`）として組む。
  積分は`u ∈ [0, u1]`（`ρ(u)`が`e^40`になる所まで）を16点Gauss-Legendreの区間（`θ`の動きが`π`以内）で、
  残りを`s = ln u`の対数軸で`1/ρ`が無視できるまで積む。Pan（R `dwtest`）のアルゴリズムは使わない:
  Rの厳密p値は`n=500`で最大4.4e-4ずれ、独立な`scipy.integrate.quad`の積分と本実装が1e-14台で一致する。
- **固有値は0も捨てない**: R `dwtest`は`ev > 1e-10`だけを使うが、`n - k`個の固有値はすべて分布の一部。
  違いは固有値が厳密に0のとき（`X`が定数と直交する等）だけ。
- **正規近似**: `E[d] = P/(n-k)`、`Var[d] = 2(Q - P·E[d])/((n-k)(n-k+2))`（`P = tr(MA)`、`Q = tr((MA)²)`）
  の正規分布。`O(nk²)`で、`Q`の基底から`tr(Q'AQ)`・`‖AQ‖²_F`・`tr((Q'AQ)²)`だけで求める（Rと同じ式）。
- **p値の向き**: `greater`は`P(d ≤ d_obs)`、`less`は`1 - それ`、`two-sided`は`2·min`（正規近似でも同じ）。
- **リファレンス**: statsmodels `durbin_watson`（統計量のみ）、R `lmtest::dwtest`（`exact = TRUE`/`FALSE`×
  3つの対立仮説）、独立なnumpy/scipyの計算（`MAM`の固有値＋`quad`）。許容誤差は統計量・正規近似が
  `1e-8`、厳密p値はRに対して絶対`1e-3`（Panの誤差）、独立計算に対して絶対`1e-8`。
- **テスト**: `tests/linear/test_ols_durbin_watson.py`。フィクスチャは`ols_durbin_watson.json`
  （statsmodels）・`ols_durbin_watson_crosscheck.json`（R）。ケースは`DW_*`（Breusch-Godfreyと同じ）。

## 4. 未実装・未対応

- 診断検定のうち、D'Agostino-Pearson等（別メソッドとして順次追加。時間順が必要な検定は
  時間列を必須引数とする、`docs/spec/inference-conventions.md`6章）
- IVの構造方程式向けの事後診断（Pagan-Hall・Cumby-Huizinga等）。2SLSの残差は`X`と直交せずOLSの式が使えない。
  OLSの6つの診断は、WLS（重み付き残差・重み付き`X`で検定する。`wls-spec.md`3.8節）と、`IVResults.first_stage`の
  `OLSResults`・`WLSResults`（元のデータを保持する）で使える
- `predict()`の信頼区間・予測区間（`augment(interval=...)`で対応。`Series`を返す専用メソッド`predict_interval()`は未実装、3.5節参照）。
  Logit・Probit・Tobitの区間（線形予測子と確率のどちらにデルタ法を使うか）も未対応
- HACの完全なデータ依存バンド幅自動選択（Newey & West 1994）: 参照実装がなく数値照合手段がないため見送り
- `SingularMatrix`のエラーメッセージを状況に応じて分岐させる（優先度低）
