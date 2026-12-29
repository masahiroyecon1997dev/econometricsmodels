# IV 仕様書

IV（操作変数法: 2SLS/GMM/LIML/k-class）の確定済み仕様。`engine/src/iv/`（`two_sls.rs`/`gmm.rs`/`k_class.rs`、共通基盤は
`engine/src/iv/common.rs`と`common/`）・`engine_pybind/src/iv/common/`・
`python_package/econometricsmodels/iv/iv.py`として実装済み。`estimator="2sls"`/`"gmm"`/`"liml"`/`"kclass"`を
単一の`IV`/`IVResults`ペアで扱う設計のため、本ドキュメントは全ての推定量を扱う（LIML・k-classに固有の
事項は3.12節）。

## 1. API引数

3層構成: `IV(data, y, x_exog, x_endog, instruments, options=options).fit() -> IVResults`
（python_package）→ `fit_iv(data, y, x_exog, x_endog, instruments, options) -> IVResult`
（engine_pybind）→ `TwoSlsEstimator::fit` / `GmmEstimator::fit` / `KClassEstimator::fit`（engine、
`IVOptions.estimator`で振り分け）。

### 1.1 `y` / `x_exog` / `x_endog` / `instruments`

- 引数とOptionsの置き場所の基準と、`x`ではなく`x_exog`/`x_endog`にする理由は[`api-conventions.md`](./api-conventions.md)を参照。
- `y: str`、`x_exog: list[str]`（外生説明変数）、`x_endog: list[str]`（内生説明変数）、
  `instruments: list[str]`（操作変数）をすべて独立の引数として渡す（OLSの`y`/`x`と同格、
  bareネーミング）。
- **`instruments`は除外操作変数（excluded instruments）のみ**を指定する。`x_exog`に含めた
  列を`instruments`に重複して渡す必要はない（渡すと`ValidationError`）。第一段階の設計行列
  （全操作変数`Z`）は内部で`x_exog ++ instruments`をunionして構築する（Stata
  `ivregress`・`linearmodels.IV2SLS(dependent, exog, endog, instruments)`と同じ方式）。
  過剰識別検定の自由度が`len(instruments) - len(x_endog)`とそのまま一致し、`x_exog`分を
  差し引く補正が不要になる。
- `x_exog`は空リストを許容する（内生変数のみのモデルも成立するため）。**`x_endog`/
  `instruments`はいずれも独立に最低1要素を要求し、空リストは`ValidationError`**。
  `x_endog=[]`は実質OLSと等価な退化ケースであり「そもそもIVを使用すること自体が誤り」と
  判断し、`OLS`への切り替えなしにそのまま`IV`に渡せる利便性よりも誤用防止を優先した。
  `x_endog`/`instruments`は独立に検証するため、「操作変数はあるが対応する内生変数が無い」
  誤用も検出できる。
- **`fit()`冒頭の検査順**（`engine::iv::common::validate_iv_fit_inputs`。2SLS・GMM・`engine_pybind`が共有する）:
  `confidence_level`の範囲 → `gmm_type="iterated"`の`gmm_max_iter` → `gmm_tol` → 識別の順序条件 → 観測数 →
  クラスター数 → QSのバンド幅の上限（`cov_type=hac`。`ols-spec.md`「標準誤差」のHAC）→ 被説明変数の定数。設定値の検査をデータの大きさに依る検査より先に行い、OLS・Logit・Probit・Tobitと
  順序を揃える（`error-handling.md`5.2節）。2SLSの`confidence_level`は段階の包みが付かない（`fit()`冒頭で一度だけ検査する。第一段階の
  `OlsEstimator`に任せると、観測数などの後に段階つきで報告されることになる）。
- **識別の順序条件**（`len(instruments) >= len(x_endog)`）を満たさない場合は`fit()`冒頭
  （第一段階回帰の前）で`IvError::InsufficientInstruments`（`ValidationError`）にする。
- **観測数**（`engine::iv::common::validate_iv_fit_inputs`が呼ぶ`validate_observation_counts`）は`fit()`冒頭（第一段階回帰の前）で、
  構造方程式の`n <= k`（`k = k_exog + k_endog`、定数項込み）を共通の`InsufficientObservations`で、
  次に第一段階の`n <= l`（`l = k_exog + len(instruments)`、定数項込み）を
  `IvError::InsufficientObservationsForFirstStage`（`ValidationError`）で拒否する。`l >= k`
  のため構造方程式を先に報告しないと第一段階の`k`に隠れる。`n <= l`は診断のdegradeでは済まない:
  `n = l`では第一段階が完全に当てはまり`X̂ = X`となって2SLSがOLSと一致し（GMMも
  `W₀ = (Z'Z)⁻¹`でOLSに縮退）、`n < l`では`Z'Z`が特異になる。クラスター数が第一段階の
  傾き係数の数以下のとき全体F検定だけを`None`にできる（3.1節）のとは異なり、`X̂`の元になる推定
  そのものが成立しない。
- **被説明変数が定数・完全フィット**: 切片があり`y`が全行で同じ値なら`OUTCOME_CONSTANT`
  （`ValidationError`、`validate_iv_fit_inputs`が呼ぶ`validate_outcome_not_constant`。第一段階より前に弾く）。構造残差
  $y - X\hat\beta$（第二段階回帰の残差ではない）の平方和が`y`の総平方和の`k·ε`倍以下なら
  `PERFECT_FIT`（`ComputationError`、判定は`ols-spec.md`3.3節と同じ`is_perfect_fit`）。GMMは
  重み行列`S`が0になって逆行列が特異になる前に、初期推定（2SLSと同じ点推定）の構造残差で判定する。
  第一段階は内生変数ごとの`OlsEstimator::fit_with_optional_f_test`なので、操作変数が内生変数を
  完全に予測する（第一段階の残差が0）と、その内生変数の文脈（`stage=FIRST_STAGE`）で
  `PERFECT_FIT`になる（診断ではなく`fit()`全体を拒否する。2SLSがOLSに一致する退化も含め、
  標準誤差が定義できない回帰を結果に残さない）。第二段階・部分F統計量の制限モデルは判定しない
  （行列版の関数で、`OlsEstimator`を使わない。第二段階は`X̂`への回帰で、判定は構造残差で行う）。Wu-Hausman拡張回帰は
  元の`y`の回帰なので判定し、完全フィットなら3.6節のとおり検定統計量だけ`None`にする。
- **バリデーション**（`engine_pybind::iv::common::build_iv_input`）:
  - `y`/`x_exog`/`x_endog`/`instruments`間の重複列名は`ValidationError`。
  - 各ロール内部（`x_exog`/`x_endog`/`instruments`それぞれ）の重複列名も`ValidationError`。
  - `include_intercept=True`のとき、`x_exog`だけでなく`x_endog`/`instruments`のいずれかに
    `"const"`列が含まれていても`ValidationError`。`x_exog`側でのみ自動追加
    される切片列と、構造方程式本体・`first_stage()`双方の`param_names`が衝突し、
    `dict(zip(param_names, params))`構築時に真の切片係数が後勝ちでサイレントに
    上書きされるため、衝突源が`x_endog`/`instruments`側でも同じ実害が生じる。

### 1.2 `IVOptions`（`#[pyclass]`）

| フィールド | 型 | デフォルト | 説明 |
|---|---|---|---|
| `estimator` | `str` | `"2sls"` | `"2sls"` / `"gmm"` / `"liml"` / `"kclass"`（大小無視） |
| `kappa` | `float \| None` | `None` | k-classのκ。`estimator="kclass"`で必須、他では`ValidationError`（3.12節） |
| `fuller_alpha` | `float \| None` | `None` | Fuller修正。`estimator="liml"`のみ（3.12節） |
| `cov_type` | `str` | `"classical"` | `"classical"` / `"hc0"`〜`"hc3"` / `"cluster"` / `"hac"`（大小無視）。`estimator="gmm"`でも`gmm_weight_type`とは独立の軸（最終的な報告用SE計算） |
| `include_intercept` | `bool` | `True` | `x_exog`側の設計行列にのみ定数列を自動追加する。`x_endog`/`instruments`には自動追加しない |
| `confidence_level` | `float` | `0.95` | |
| `cluster` | `str \| None` | `None` | `cov_type="cluster"`時（`gmm_weight_type="cluster"`とも共用）のグループキー列名。どちらからも使われないモードで指定すると`ValidationError` |
| `hac_bandwidth` | `float \| None` | `None` | `cov_type="hac"`時（`gmm_weight_type="hac"`とも共用）のカーネルのバンド幅。`[0, n-1]`で、非整数は`hac_kernel="qs"`だけ。`None`なら自動計算。どちらからも使われないモードで指定すると`ValidationError` |
| `hac_kernel` | `str \| None` | `None` | HACのカーネル（`"bartlett"`（`None`も同じ）/`"parzen"`/`"qs"`）。共分散とGMMの重みで共用。どちらからも使われないモードで指定すると`ValidationError` |
| `hac_time` | `str \| None` | `None` | `cov_type="hac"`時（`gmm_weight_type="hac"`とも共用）の時系列順序列（**どちらかがHACなら必須**、未指定は`ValidationError`。値は全行で互いに異なること。同値があれば`ValidationError`、`ols-spec.md`「標準誤差」のHAC参照）。どちらからも使われないモードで指定すると`ValidationError` |
| `gmm_weight_type` | `str \| None` | `None` | GMMの点推定に使う重み行列（`gmm_type="two_step"`/`"iterated"`/`"cue"`のみ。`None`は実効既定値`"classical"`）: `"classical"` / `"robust"` / `"cluster"` / `"hac"`（`cov_type`と同じ語彙。旧名`unadjusted`/`kernel`と別名`homoskedastic`/`heteroskedastic`は受け付けない）。`estimator="2sls"`と`gmm_type="one_step"`で指定すると`ValidationError` |
| `gmm_type` | `str \| None` | `None` | GMMの推定方式（`estimator="gmm"`のみ、`None`は実効既定値`"two_step"`。`estimator="2sls"`で指定すると`ValidationError`）: `"one_step"`（1段階、重み`(Z'Z)⁻¹`のみ）/ `"two_step"`（2段階の効率的GMM）/ `"iterated"`（収束まで反復）/ `"cue"`（連続更新GMM、3.3.2節）。大文字小文字は区別しない |
| `gmm_max_iter` | `int \| None` | `None` | `"iterated"`の最大推定回数（初回推定を含む）、`"cue"`のオプティマイザの最大反復回数。3以上10000以下。`None`は実効既定値`100`。`"one_step"`/`"two_step"`/`estimator="2sls"`で指定すると`ValidationError` |
| `gmm_tol` | `float \| None` | `None` | `"iterated"`・`"cue"`の収束許容誤差。`None`は実効既定値`1e-6`。`"one_step"`/`"two_step"`/`estimator="2sls"`で指定すると`ValidationError` |
| `raise_on_non_convergence` | `bool \| None` | `None` | `gmm_type="iterated"`・`"cue"`で収束しなければ`True`でエラー、`False`で`converged=False`のまま結果を返す。`None`は実効既定値`True`。それ以外の`gmm_type`・`estimator="2sls"`で指定すると`ValidationError` |
| `windmeijer` | `bool` | `False` | 2段階GMMの係数分散にWindmeijer（2005）補正を使う（3.3.1節）。`estimator="gmm"`・`gmm_type="two_step"`・`gmm_weight_type`が`robust`/`cluster`/`hac`のときだけ`True`にでき、それ以外は`OPTION_UNUSED`、`cov_type`が重みと対応しないと`WINDMEIJER_COV_TYPE_MISMATCH`（`ValidationError`） |

- **`cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time`は`cov_type`と`gmm_weight_type`（GMM）で共用する**
  （`IVOptions`に別フィールドを増やさない設計。異なるクラスター変数を使い分けたいニーズが
  出てきたら別フィールド化を検討）。
- **`gmm_weight_type`（GMMの点推定に使う重み行列）と`cov_type`（最終的な報告用SE計算）を
  分離する**（`linearmodels.IVGMM`と同じ構造）。GMMは他のモデルと異なり`cov_type`相当の
  選択（重み行列の仮定する誤差構造）が点推定自体に影響するため、この分離をしないと
  「SEを変えたら係数も変わる」という他モデルには無い挙動を`cov_type`の名の下に隠すことに
  なり紛らわしい。
- **丁度識別（`len(instruments) == len(x_endog)`）では、GMMの点推定は`gmm_weight_type`に
  よらず2SLSと数値的に一致する**（GMMの一般的性質: モーメント条件を正確に0にできるため
  重み行列が点推定に影響しない）。共通GMM推定コアで自然に吸収され、特別な分岐は不要。
- **2SLSはGMMの特殊ケース**（`gmm_weight_type="classical"`、`gmm_type="one_step"`または`"two_step"`）として
  点推定は数値的に一致するが（`fit_matches_two_sls_point_estimate_when_weight_type_is_classical`）、実装は
  意図的に独立させ、`TwoSlsEstimator`を`GmmEstimator`に委譲しない。理由:
  - 2SLSが要るのは重みの1通りだけで、`GmmType`と重みの組み合わせ全体を引きずるのは過剰設計になる。
  - 持つ推論統計量が違う（2SLSはt・F分布とSargan、GMMはz・χ²分布とHansen J）。
  - 2SLSは第一段階回帰の当てはめ値と残差を推定の中で使う。GMMはモーメント条件`Z'(y-Xβ)=0`を直接使い、
    第一段階が要るのはWu-Hausman検定だけ。

  Wu-Hausmanの補助回帰（3.6節）と、共分散・検定の中立な計算（3.1節）は共有する。
- 欠損値（null・NaN/無限大）は常にエラー（方針は[`docs/guide/validation.md`](../guide/validation.md)）。

## 2. 結果構造体

`IVResult`（`#[pyclass]`）が公開する項目: `params` / `std_errors` / `test_stats` / `stat_dist` / `stat_df` / `p_values` /
`conf_lower` / `conf_upper` / `param_names` / `residuals` / `dep_var_name` / `n_obs` /
`df_resid` / `df_model` / `converged` / `n_iter` / `cov_type` / `hac_bandwidth_used` / `hac_kernel_used` / `estimator` / `gmm_weight_type` /
`wald_statistic` / `wald_p_value` / `wald_dist` / `wald_df_num` / `wald_df_denom` /
`r_squared` / `adj_r_squared` / `weak_instrument_f_statistics` / `weak_instrument_f_df_num` /
`weak_instrument_f_df_denom` / `overid_df` / `wu_hausman_df_num` / `wu_hausman_df_denom` /
`overid_statistic` / `overid_p_value` / `wu_hausman_statistic` / `wu_hausman_p_value`。

- **`test_stats`と`stat_dist`/`stat_df`**: 1つの`IVResult`型を`estimator="2sls"`（t分布）・
  `estimator="gmm"`（z分布）の両方が共有するため、統計量は全手法共通の`test_stats`とし、
  分布は`stat_dist`（`"t"`/`"normal"`）と`stat_df`（t分布の自由度。正規分布は`None`）で示す。
  2SLSの`cov_type="cluster"`は`df_resid`ではなく`G-1`を使うため、`stat_df`は実際に使った
  自由度である（`df_resid`とは限らない）。
- **`hac_bandwidth_used`・`hac_kernel_used`**: 実際に使われたHACのバンド幅（`float`。指定値、未指定なら
  経験則`floor(4*(n/100)^(2/9))`）とカーネル名。`cov_type="hac"`、または`estimator="gmm"`かつ
  `gmm_type`が`two_step`/`iterated`/`cue`で`gmm_weight_type="hac"`のとき`Some`、それ以外は`None`
  （`hac_bandwidth`・`hac_kernel`は`cov_type`と`gmm_weight_type`で共用のため、両方がHacでも値は同じ。
  engine層では両者が異なる場合`cov_type`側を優先する）。`first_stage()`の各`OLSResult`も同じ`cov_type`で
  推定されるため、HACなら同じ値を持つ。
- **`n_clusters`・`cluster_used`**: 実際に使われたクラスター数`G`と`cluster`列名。`cov_type="cluster"`、または
  `estimator="gmm"`かつ`gmm_type`が`two_step`/`iterated`で`gmm_weight_type="cluster"`のとき値を持ち、
  それ以外は`None`（`cluster`は`cov_type`と`gmm_weight_type`で共用のため、両方がクラスターでも`G`は同じ。
  engine層では`cov_type`側のグループを優先する）。2SLSの`stat_df`は`G-1`。`first_stage()`の各`OLSResult`も
  同じ`cov_type`・`cluster`で推定されるため、クラスターなら同じ値を持つ。
- **`estimator`**: `IVOptions.estimator`を正規化した小文字文字列（`"2sls"`/`"gmm"`/`"liml"`/`"kclass"`）。
  常に反映される。
- **`kappa`**: 型は`Option<f64>`。`"liml"`・`"kclass"`で実際に使ったκ（Fullerは修正後の値）、他は`None`。
- **`gmm_weight_type`**: 型は`Option<String>`。`estimator="gmm"`のときだけ
  `Some(String)`（`IVOptions.gmm_weight_type`を正規化した小文字文字列）、
  `estimator="2sls"`では概念自体が存在しないため常に`None`。
- **`converged`/`n_iter`**: `estimator="2sls"`では常に`converged=true`・`n_iter=1`
  （2SLSは閉形式・非反復のため）。`estimator="gmm"`では実際の反復回数・収束判定結果を返す
  （`gmm_type="iterated"`以外は収束判定を行わないため常に`converged=true`、`n_iter`は1・2）。
- **`gmm_type`**: `estimator="gmm"`では実際に使った推定方式（小文字に正規化）、`estimator="2sls"`では常に`None`。
  `gmm_type="one_step"`では`gmm_weight_type`は使われないため結果の`gmm_weight_type`も`None`。
- **`n_groups`（FE/REの`effects`ごとのグループ数）は含めない**（IVはパネル構造を前提としない）。
- **`log_likelihood`/`aic`/`bic`は除外する**（2SLS/GMMは尤度ベースの推定法ではなく、
  Stataの`ivregress`もデフォルトでは出力しない。正規性を仮定した疑似尤度を計算して
  OLS/FE/REと同じフィールド名で返すと、異なる推定基準の値を同列に比較できるかのように
  誤解させるため統計的な誠実さを優先して含めない）。
- **`r_squared`/`adj_r_squared`はFE/REのような3分割はせず、OLSと同じ単一フィールド**
  （IVはパネルのwithin/between区別を持たない）。
- **全体検定は`wald_statistic`/`wald_p_value`/`wald_dist`/`wald_df_num`/`wald_df_denom`**。
  2SLSはF型（Wald統計量を傾き係数の数で割ったもの、
  `wald_dist="f"`、`wald_df_denom`は`df_resid`で`cov_type="cluster"`のときだけ`G-1`）、
  GMMは割らないχ²型（`wald_dist="chi2"`、`wald_df_denom=None`）。どちらもWald検定なので
  `wald`という名前が正確で、OLSの`f_statistic`に相当するのは2SLSの`wald_statistic`。
  OLSが`cov_type`がHC系/clusterのときF検定をロバストWald検定に切り替える挙動は2SLSも
  同じ、GMMは常にロバストWald（χ²）（GMMはz分布と決定済みで古典的F検定の正当化が無い
  ため）。
- **検定統計量の自由度**: `overid_df`（Sargan/Hansen J、χ²、`len(instruments) - len(x_endog)`、
  統計量が`None`のとき`None`。3.5節）、`wu_hausman_df_num`/`wu_hausman_df_denom`（F、分子は内生変数の数、
  分母は拡張回帰の`df_inference`）、`weak_instrument_f_df_num`/`weak_instrument_f_df_denom`
  （分子は除外操作変数の数、分母は第一段階回帰の残差自由度。内生変数ごとの辞書だが自由度は
  共通のためスカラー）。統計量が`None`/NaNのときは自由度も`None`。
- **`cov_params`（k×kの分散共分散行列）は`cov_type`に応じた値をPython側に公開する**（OLSと同じ方針、`ols-spec.md`「結果構造体」参照）。`TwoSlsEstimator`/`GmmEstimator`が`fit()`で計算した行列を保持し、`std_errors`はその対角成分の平方根。
- **第一段階回帰結果は`first_stage()`という別メソッド**に切り出す（`fit()`の戻り値本体には
  含めない。非線形モデルの`marginal_effects()`分離方針を踏襲）。`first_stage() -> dict[str,
  OLSResults]`。キーは`x_endog`の変数名、値は既存の`OLSResults`型（新規のIV専用型は
  作らない）。第一段階回帰は`x_endog[i] ~ x_exog + instruments`、`estimator`によらず同じ
  （`engine::iv::common::compute_first_stage`を共有）。
- 弱操作変数診断・過剰識別検定・Wu-Hausman検定はいずれも`fit()`の結果本体に含める
  （別メソッド化しない）。
- `summary()`は実装しない。python_package層（`IVResults`）の`params_table()`は行指向
  `list[dict]`で、キーは`param_name`/`param`/`std_error`/`test_stat`/`p_value`/`conf_lower`/`conf_upper`。

## 3. 内部実装の計算仕様

### 3.1 `cov_type`（標準誤差）

`classical` / `hc0`〜`hc3` / `cluster` / `hac`をサポートする。IVはパネル構造を前提としない
ため、`hac`はOLSの実装（グローバルな時系列順序に対する通常のNewey-West型）をそのまま
踏襲する（Driscoll-Kraay型は不要）。デフォルトは`"classical"`（OLS踏襲。FE/REと異なり
`effects`のような常在するグルーピング列が無いため`"cluster"`をデフォルトにする根拠が無い）。

- **2SLSの分散はサンドイッチ型**: `(X'PzX)^-1 X'Pz Ω Pz X (X'PzX)^-1`（`Ω`の推定方法が
  `cov_type`で変わる）。`X̂`（射影後の予測値）と構造残差`e`をOLSの対応する公式に当てはめた形で、
  `covariance_stage`（`engine/src/iv/two_sls/cov.rs`）が`shared::covariance`の
  `classical_cov_params`・`hc_cov_params`・`hac_cov_params`・`cluster_cov_params`を`X̂`・`e`で
  呼ぶ。スコアに依存する部分（HCのレバレッジ定義、小標本補正の分母）は推定量ごとに決めて共有関数へ
  値として渡し、中立な計算（古典の共分散、外積の和、Newey-WestのBartlettカーネル和、クラスターの
  蓄積と小標本補正、HACラグ数の解決、Wald二次形式）は`shared::covariance`・`shared::wald`に
  一本化する（加算順・`Par::Seq`の指定・対称化といった数値上の判断を1か所に固定するため）。
  Wald二次形式（対称化込み）も共有版（`wald_f_test`・`wald_chi2_test`）を使う。
  OLS固有の調整はここに持ち込まない。GMMのモーメント共分散行列（`shared/gmm_weight.rs`）と`cov_type`用の
  `Ω̂`（`gmm/sandwich.rs`）も同じ共有関数を`Z`で呼ぶ。カーネル和やWaldの形まで推定量ごとに持つと、`Par::Seq`の指定や
  Waldの対称化のような数値上の修正が複製の数だけ必要になり、適用漏れが起きる（対称化が無いと、傾きが
  準共線のときWald統計量が大きく外れる。`tests/cross_method/test_wald_ill_conditioned.py`）。
- **GMMのSEサンドイッチは常に一般形**: `Avar(β̂) = B⁻¹(X'ZWΩ̂WZ'X)B⁻¹`
  （`B=X'ZWZ'X`、`W=S_used⁻¹`は点推定に実際に使った重み）。`gmm_weight_type`と`cov_type`は
  独立な選択のため一般に一致せず、「効率的GMM」の特殊ケースでも`B⁻¹`のみへの簡略化分岐は
  しない（実装が単一経路になり単純）。この代数と、Hansen J統計量は、`Ω̂`・自由度を引数に取る
  共有関数（`shared/gmm.rs`）で、固定効果つきのGMMも同じ関数を呼べる形にしてある。
- **HC2/HC3のレバレッジ補正**: レバレッジは`h_ii = x̂_i'(X'PzX)^-1 x̂_i`
  （`X̂`ベース、実際の設計行列に対して直接計算する）。GMMの`gmm_weight_type`にはHC2/HC3相当の
  区分が無い（成分ごとに異なるレバレッジ補正はGMMの重み行列のスカラー不変性の議論と
  相性が悪いため）。
- **クラスター系の小標本補正は構造方程式のパラメータ数`k`に対して適用する**（操作変数の
  本数`l`（過剰識別なら`l>k`）ではない）。「外積を取る対象の次元（`l`）」と「自由度として
  消費した数（`k`）」を混同しないよう区別する。
- **`cov_type="cluster"`はクラスター数`G`が構造方程式の傾き係数の数`q`（`k - k_constant`）
  より多くなければならない**（`G <= q`は`CommonError::InsufficientClustersForInference`＝
  `ValidationError`。`rank(Ŝ) ≤ G-1`のためロバストWald/F（χ²）検定の`q×q`
  部分行列が構造的に特異。`fit()`冒頭で構造方程式の`q`を使って弾く。判定は
  `engine::iv::common::validate_iv_fit_inputs`（内部の`validate_structural_cluster_count`）に集約し、`TwoSlsEstimator::fit`/
  `GmmEstimator::fit`冒頭と`engine_pybind`の`fit`（`compute_first_stage`より前）が共有する。
  第二段階は行列版の点推定で、共分散の検証は走らない（第一段階の`OlsEstimator::fit`は第一段階の
  `q`で検証し、`FirstStageFailed`にラップされるため区別される）。**構造方程式では
  `G > q`でも、第一段階の傾き係数の数`q_first = k_exog傾き + k_instruments (>= q)`が`G`以下の
  ときは、第一段階の全体F検定（`first_stage()`の`f_statistic`/`f_p_value`/`f_df_num`/
  `f_df_denom`）だけを`None`にして`fit()`は成功する**（第一段階のロバストWald/F検定が構造的に
  特異になるが、診断でしかなく、係数・標準誤差・弱操作変数診断は有効なため。構造方程式の結果は
  全体Wald検定を必須の出力に持つので、`G <= q`は上のとおり拒否したまま）。第一段階の推定は
  `OlsEstimator::fit_with_optional_f_test`（`G <= q`でも`G >= 2`ならF検定だけ定義なしにして続行）
  を使う（`compute_first_stage`）。OLS/WLS/Tobit/Logit/Probit/IVの主結果は横断
  統一。Wu-Hausman拡張回帰は`q_aug = q + k_endog`で`G <= q_aug`になりうるが、実際に使う
  末尾`k_endog`列の部分行列は`rank(Ŝ) ≤ G-1 ≥ k_endog`なら計算可能なので`wu_hausman_*`を
  `None`へdegradeする（3.6節）。
- **GMMの`gmm_weight_type="cluster"`の重み行列`S`（l×l、全操作変数の本数`l`）が`G<l`で
  特異になる問題は別軸**（`cov_type=Cluster`の`G<=q`とは対象・閾値が異なる）。
  過剰識別（`l>k`）は`G<l`、丁度識別（`l==k`）は`G<=l`（`Z'ê=0`により`rank(S)≤G-1`）で
  `CommonError::InsufficientClustersForWeightMatrix`＝`ValidationError`。`fit()`冒頭で
  `gmm_type="two_step"`/`"iterated"`/`"cue"`のとき検証する（`"one_step"`は`gmm_weight_type`を
  使わないため検証しない）。悪条件の`ComputationError`はbackstopとして残る。
- **過剰識別でも`"iterated"`・`"cue"`は`G == l`を弾く（下限`l+1`）**: `M`（クラスターごとのモーメントの和、`G×l`）が
  正方で正則だと`m'S⁻¹m = 1'M(M'M)⁻¹M'1 = G`が係数にもデータにも依らない。`cue`は目的関数が定数になり、開始点
  （2段階の推定値）を収束として返す。`iterated`は多くの場合`S`が特異になる係数へ向かって進み、収束判定を満たしても
  報告されるHansen Jが推定値で作り直した値（`G`）と一致しない（`l=3`・`G=3`の200個の乱数データで185件）。
  linearmodelsは`IVGMMCUE`を同じ下限で弾くが、反復GMMは弾かない（本実装は意図して弾く）。`two_step`は`S`が固定で
  `J`が係数に依るので下限は`l`のまま。モーメントの行が全て0のクラスター（固定効果つきで、個体内で操作変数が
  変化せず外生変数も無い個体）があると`G > l`でも同じ退化が起きるが、検査しない（起きる条件が狭く、丸め誤差の
  ため0の行の判定に閾値が要る）。
- **GMMの重み行列`S`には小標本補正を入れない**: `β̂(W)`は`S`の正のスカラー倍で変わらない（`W=S⁻¹`が分子・分母で
  相殺する）ので、HC1の`n/(n-k)`やクラスターの`(G/(G-1))((n-1)/(n-k))`のような一様な補正は意味を持たない
  （`gmm_point_estimate_is_invariant_to_positive_scaling_of_s`）。HC2/HC3のレバレッジ補正は成分ごとに違うので、この
  理屈が使えず、`gmm_weight_type`にHC2/HC3相当の区分は無い。共分散のサンドイッチも同じスケール不変性で、`one_step`の
  `S_used`に`σ̂²₀Z'Z`を使っても`cov_params`は変わらない（`fit_computes_hc1_std_errors_matching_manual_formula_with_one_step_gmm`）。
- **GMMの`cov_type=classical`は残差を中心化して`σ̂² = Σ(êᵢ-ē)²/df_resid`を作る**: 2SLS/OLSは定数項があれば正規方程式で
  `ē=0`だが、GMMの一次条件`X'ZWZ'ê=0`は`gmm_weight_type=classical`以外では`ē=0`を保証しない（`robust`・`cluster`・`hac`で
  最大0.003%程度ずれる）。linearmodelsの`HomoskedasticWeightMatrix`も常に中心化する（docstringに明記）。HC0-3・HAC・
  クラスターの`Ω̂`はlinearmodelsも`center=False`が既定なので中心化しない。手計算のオラクルが実装と同じ非中心化を
  複製すると検出できないので、`gmm_weight_type≠classical`で独立に検証する。
- **クラスター列は`engine_pybind`が一度だけ整数コード（`GroupCodes`）にして渡し、engineは借りて使う**（検証・集計・
  第一段階・Wu-Hausmanの拡張回帰で同じコード）。`cov_type`と`gmm_weight_type`のコードは、同じ列名でも別々に渡される
  別物。第一段階には`cov_type`ごと渡すが、2SLSは第一段階の推定量を保持しないのでコードは結果の寿命まで残らない。

### 3.2 検定分布

**2SLSとGMMで分ける**。

- **2SLS**: t分布（OLS系）。自由度は`df_resid`。
- **GMM**: z分布。2-step efficient GMMはM推定量としての漸近正規性が根拠であり、有限標本の
  t分布としての正当化がない（非線形モデル・MLE系のz分布判断と同じ理由）。
- `linearmodels`の`IV2SLS`/`IVGMM`は`fit(debiased=False)`（既定）で正規分布・
  `fit(debiased=True)`でt分布/F分布を返す（Stataの`ivregress`の`small`オプションと同じ
  発想）。本実装の2SLSは`cov_type`によらず常にt分布/F分布、GMMは常にz分布という設計の
  ため、`linearmodels`のデフォルト（`debiased=False`）とは2SLS側で異なる（ベンチマーク
  照合時は`debiased=True`を明示指定する必要がある）。GMM側は`linearmodels`の既定
  （`debiased=False`→z分布）と一致する。

### 3.3 GMMの推定方式（`gmm_type`/`gmm_max_iter`/`gmm_tol`）

- **GMMは白色化した操作変数の空間でのOLSとして解き、共分散・全体Wald・Hansen Jもその座標で求める**（初期推定・古典的重みは`Z`のQR、ロバスト・クラスター・HACの重みは`S`を明示的に作らずCholeskyか`S = A'A`の`A`のQR）。式・ガード（`GMM_BREAD`・`GMM_WEIGHT`）・精度・限界は[`orthogonal-coordinates.md`](./orthogonal-coordinates.md)4.2節。
- **QSのHAC重みの精度の限界（バンド幅が大きいとき）**: バンド幅が大きくなるほど`S`の条件数が大きくなる。`Z`の条件とは別の要因で、直交基底での白色化でも残る。60桁の10進演算の値との相対誤差の実測（2段階GMM、`cov_type`も`hac`、操作変数は独立な正規乱数、モーメント条件`l = 8`・`16`）:
  - 係数は、計算できた全ケース（`n = 200`・`500`、バンド幅`10`〜`n - 1`）で`2e-11`以下。
  - `l = 8`の標準誤差は、バンド幅が`n/2`以下なら`1.6e-10`以下。バンド幅`n - 1`では`n = 200`で`2e-7`、`n = 500`で`4e-6`（`S`の条件数`1e12`・`6e13`。Hansen Jは`3.5e-8`まで）で、基本の`1e-8`を外れる。同じケースのlinearmodelsは`4e-6`・`7e-4`。
  - `l = 16`・`n = 200`はバンド幅`50`で`S`の条件数が`7e16`になり、`MATRIX_NEAR_SINGULAR`で止まる（linearmodelsも失敗する）。

  既定のバンド幅`floor(4*(n/100)^(2/9))`（`n = 500`で`5`）はこの範囲から遠いので、バンド幅の上限を狭めたり警告を足したりはしない。Parzenは測っていない。

- **用語**: 「1-step GMM」（`gmm_type="one_step"`）は残差に基づく重みの再構築を一切行わず
  アドホックな`W₀=(Z'Z)⁻¹`のみで打ち切る推定（2SLSと同じ結果）。「2-step efficient GMM」
  （`"two_step"`、既定）は「初期推定→残差からS構築→S⁻¹で再推定」の2段階手続き。
  「反復GMM」（`"iterated"`）はこの手続きを収束するまで（または上限まで）繰り返す。
  実装は「直前の残差からSを再構築→再推定」を`while`ループで繰り返すだけで、方式間で
  アルゴリズムを分岐させる必要はない。
- **選択肢を方式名にした理由**: 利用者が選びたいのは推定方式であり回数ではない。回数の整数で
  表すと「2が2段階GMM」という対応を知らないと読めず、許容誤差の有無で意味が切り替わる。
  「ちょうどn回で打ち切る反復」は実務上の需要がないため表現しない。
- **`gmm_max_iter`/`gmm_tol`は`"iterated"`・`"cue"`専用**: `"one_step"`/`"two_step"`で指定すると
  `ValidationError`。`IVOptions`は既定値と明示指定を区別できないため既定値は`None`とし、
  `"iterated"`・`"cue"`のときだけ実効既定値（`gmm_max_iter=100`、`gmm_tol=1e-6`）に解決する。
  `estimator="2sls"`で指定しても`ValidationError`。
- **選んだモードで使われないオプションは黙って無視せず`ValidationError`にする**:
  `cov_type="cluster"`の書き忘れでclassicalの標準誤差が黙って返るのを防ぐため。
  `gmm_type`/`gmm_weight_type`/`gmm_max_iter`/`gmm_tol`/`raise_on_non_convergence`は
  `estimator="gmm"`のときのみ、`gmm_weight_type`はさらに`gmm_type`が`"two_step"`/
  `"iterated"`/`"cue"`のとき、`gmm_max_iter`/`gmm_tol`/`raise_on_non_convergence`は`"iterated"`・
  `"cue"`のときのみ有効。`cluster`/`hac_bandwidth`/`hac_kernel`/`hac_time`は`cov_type`と`gmm_weight_type`の
  どちらか一方でも使えば有効。実効既定値を持つオプションは、指定有無を区別する
  ため既定値を`None`にして使われるモードでのみ実効既定値に解決する。
- **`gmm_max_iter`は初回推定を含めて数え、3以上10000以下を必須とする**（linearmodelsの`iter_limit`と
  同じ数え方。上限は`max_iter`と共通の`MAX_ITER_LIMIT`で、収束しない問題が実質的に終わらなく
  なるのを防ぐ）。上限2回の反復は「two_stepに収束判定を付けたもの」になり紛らわしいため、
  2段階が欲しい場合は`gmm_type="two_step"`を使う（エラーメッセージでも案内する）。
- **収束判定**: 係数のelementwise・絶対誤差と相対誤差の併用（`tol = max(rtol * |前回値|,
  atol)`、`atol = min(gmm_tol, 1e-8)`）。既定の`gmm_tol = 1e-6`では`atol = 1e-8`で、`gmm_tol`を
  `1e-8`より小さくすると係数がゼロ付近でも判定が厳しくなる。全係数が満たして初めて収束とする。
- **未収束時の挙動**: `raise_on_non_convergence=true`（既定）なら`IvError::
  GmmNonConvergence`（`ComputationError`）、`false`なら`converged=false`のまま結果を返す
  （MLEの`raise_on_non_convergence=false`→`converged=False`と同じ意味論）。
  `raise_on_non_convergence`・`converged`が意味を持つのは`"iterated"`・`"cue"`のときだけで、
  `"one_step"`/`"two_step"`は常に`converged=true`、`n_iter`は実際の推定回数（1・2）。
- **engine層の型**: 矛盾した組み合わせを型で表現できないよう、`GmmType::{OneStep,
  TwoStep { weight }, Iterated { weight, max_iter, tol }, Cue { weight, max_iter, tol }}`のenumにし、`weight_type`も
  バリアントに含める。`OneStep`は`weight_type`を持たない（検証もしない）。

#### 3.3.1 Windmeijer補正（`windmeijer`）

定義式は`docs/methods/iv.md`「Windmeijer correction」。ここは実装上の判断と理由。

- **核は`shared/gmm_windmeijer.rs`**（FE-IVも使えるよう行列だけを受け取り、系統のエラー型に依存しない）。
  `V_c = V₂ + DV₂ + V₂D' + DV₁D'`を、2段階目の白色化座標`Z̃`で組む。`S(β̂₁)=LL'`のとき`Z`を`Z̃`に置き換える
  と`S`・`∂S/∂β_j`・`Ω̂`は`L⁻¹(・)L⁻ᵀ`になるだけで同じ和の式で得られ、`V₂=(Ĝ'Ĝ)⁻¹`
  （`covariance(&I)`）、`D_j=−V₂Ĝ'(∂S̃_j m̃)`（`Ĝ=Z̃'X`、`m̃=Z̃'ê₂`）になる。`S⁻¹`は作らない
  （`.claude/rules/engine-gmm-core.md`の白色化の規則と同じ理由）。
- **`D`に要るのは`(∂S/∂β_j)m̃`だけなので、`∂S/∂β_j`（l×l）は作らず行列ベクトル積で求める**:
  `O(lags·n·l)`で済む（l×lを作ると`O(lags·n·l²)`）。`∂S/∂β_j`は、`S`がスコア`u_i=ê_iz_i`の双線形形式
  であることから、微分`du_i=−x_ijz_i`との対称なクロス和（ロバスト・クラスターは`h=0`、HAC(Bartlett)は各ラグ）。
- **`V₁`は1段階目の`Q`（`Z`のQR）で作った`S_Q`を、1段階目の解の`covariance`に渡して得る**。
  1段階目の解は`gmm_iterate`に持たせず、補正側で`Z`のQRを作り直す（`O(nl²)`）。`GmmIteration`を
  変えず、FE-IVの呼び出し箇所に影響させないため。
- **小標本補正`c`は`V_c`全体に掛ける**（`hc1`は`n/(n-k)`、`cluster`は`G/(G-1)・(n-1)/(n-k)`、`hc0`・`hac`は1）。
  `V₂`・`V₁`は`S`に比例し`D`は`S`のスケールに依らないので、`S`に`c`を掛けるのと同じ。
- **`V₂`は`S(β̂₁)`（1段階目の残差）を`Ω̂`にした効率的GMMの分散**で、補正なしの一般形のサンドイッチ
  （`Ω̂`が2段階目の残差）とは過剰識別のとき値が違う。Windmeijer（2005）・`xtabond2`と同じ定義。
  丁度識別では`D=0`で両者が一致する（回帰ガード: `gmm/fit/tests/windmeijer.rs`）。
- **適用できる組み合わせ**は`gmm_type="two_step"`、重みが`robust`/`cluster`/`hac`、`cov_type`が重みと対応
  （`hc0`・`hc1`↔`robust`、`cluster`↔`cluster`、`hac`↔`hac`）。`classical`の重みは`β̂₂`が`S`のスカラー倍に
  依らず補正が恒等的に0、`hc2`・`hc3`はレバレッジ補正が重み行列の形にならない、`iterated`は1段階目の推定値への
  依存の形が違う。`cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`は`cov_type`と重みで共用なので、対応する`cov_type`なら
  同じ列・ラグ・時系列順になる。利用者向けの検証（`OPTION_UNUSED`・`WINDMEIJER_COV_TYPE_MISMATCH`）は
  `engine_pybind`が行い、engineは不適合を`INTERNAL_ERROR`で返す（Rust APIの誤用）。
- **点推定・Hansen J・C統計量・Wu-Hausmanは変えない**。`cov_params`・標準誤差・検定統計量・全体Waldが補正済みの
  分散から作られ、全体Waldの直交座標は`GmmSolution::wald_coordinates_for`で`M̃=RVRᵀ`として得る。
- **検証**: `shared/gmm_windmeijer.rs`の`mod tests`が、`D`を2段階目の写像`β̂₁↦β̂₂(S(β̂₁))`の中心差分で
  求めた独立の`V_c`と照合する（ロバスト・クラスター・HAC（ラグ0・3・時系列順が逆）、傾き1つと2つ）。外部の
  参照実装との照合は、クラスター重みだけ`plm::pgmm`（階差GMMを`IV`に写す。ロバスト・HACの重みは参照が無い）で
  行い、詳細は`docs/guide/verification-details.md`。

#### 3.3.2 連続更新GMM（`gmm_type="cue"`）

定義式は`docs/methods/iv.md`「Continuously updated GMM」。ここは実装上の判断と理由。

- **`gmm_weight_type`・`gmm_max_iter`・`gmm_tol`・`raise_on_non_convergence`を使い回し、`cov_type`の扱いは変えない**: 新しい引数を増やさず、重みの種類は点推定の選択として`two_step`・`iterated`と同じ語彙にする。共分散は`B⁻¹(X'ZWΩ̂WZ'X)B⁻¹`を`β̂_cue`・`W = S(β̂_cue)⁻¹`で評価するだけ（linearmodelsの`IVGMMCUE`と同じ）。
- **`J`は`n`で割らない生の和（Hansen Jと同じ尺度）**: 重みを`S`のスカラー倍にしても`β̂_cue`は変わらない。`Classical`は`S = σ̂²(β)Z'Z`（中心化しない）で、LIMLに一致する（`linearmodels`の`IVLIML`が厳密なオラクル）。
- **最適化はargminのL-BFGSと解析的勾配**: 勾配の`∂S`の項はWindmeijer補正と共有の`moment_covariance_derivative_products`で、書き直さない。変数は2段階GMMの標準誤差で割った`u`にする（L-BFGSの最初のステップが変数の単位や`n`に左右されない）。開始点は同じ重みの2段階GMMの推定値で、非凸なので局所解でありうる（大域探索はしない）。
- **argminの直線探索（`MoreThuenteLineSearch`）は非有限のコストを棄却せず`Err`で失敗する**（`nonlinear`のL-BFGSの実測）ので、試行点で`S(β)`の白色化が失敗したときや直線探索が失敗したときは、それまでに評価した中で`J`が最小の点を`converged=false`で返す（`raise_on_non_convergence=true`なら`NOT_CONVERGED`）。開始点での失敗は通常のエラー。
- **収束判定は係数（最後の1反復の前後、`iterated`と同じ判定）と、勾配（Newtonステップの長さ`‖R⁻ᵀ∇_βJ‖₂/2 ≤ gmm_tol`、`R'R = Ĝ'Ĝ`）の両方**: `J`は最適点の近くで平坦で、ステップ幅だけの判定は最適点の手前で満たされるため。最適化の変数を`u = R(β − β̂₂)`にすると`J`のHessianが`2I`に近く、勾配の長さの半分が最適点までの距離（2段階GMMの標準誤差の単位）になり、`n`・`y`・説明変数の単位に依らない。当初は`J/n`の勾配を係数の大きさ`max(|β_j|, 1)`で重みづけした最大成分で判定したが、係数の尺度が大きいデータ（`card`）で`J`の丸め誤差で届かない精度を要求し、収束と判定されなかったので変えた。最適化の変数を標準誤差で割るだけの対角のスケーリングでは、説明変数の相関が高い列（`exper`と`expersq`）で100反復でも収束しなかったので、`R`で条件を整えている。
- **丁度識別は最適化せず2SLSの解を返す（`n_iter = 2`・`converged = true`）**: `l = k`では`Z'e(β) = 0`の解が重みによらず一意で、`two_step`・`iterated`も同じ点推定になる。エラーにしないのは、`gmm_type`を固定して操作変数の本数だけ変えるプログラムが丁度識別のときだけ失敗するのを避けるため。最適化を回すと、解の周りで`J`が平坦になり、cluster/HACの`S(β)`が試行点で特異になる偽の失敗が起きうる。
- **C統計量は`cue`のときだけ`J_e`・`J_c`を`Z_full`・`Z_c`でのCUEの最小値にする**: `S_c(β)`は全ての`β`で`S_e(β)`の部分行列なので`J_e(β) ≥ J_c(β)`、よって`C ≥ 0`は2段階GMMと同じ保証。最小化が収束しないときは`C_STATISTIC_UNDEFINED`（収束しない`J`は上に外れて差が意味を持たない）。外部の参照は無いので、同じ手順を別の最適化アルゴリズムで解くnumpy・scipyのオラクル（`c_statistic_oracle.py`の`cue=True`）と照合する（古典的な重みの閉形式の解でオラクル自体を検証）。最小化は2段階GMMの推定値からの局所探索なので、`J_e`・`J_c`が局所解になりうる。妥当でない操作変数を含む誤設定のモデル（目的関数が多峰）では、同じ開始点でも最適化アルゴリズムによって着く局所解が違うことがあり、オラクルと一致しない。照合は妥当なモデルで行う。
- **`windmeijer=True`は使えない**: 補正は2段階GMMの1段階目の推定値への依存の補正で、CUEにはその依存が無い（`OPTION_UNUSED`）。
- **固定効果つき（FEIV）の`cue`も同じ核を使う**: 詳細は`docs/spec/fe-iv-spec.md`3.5節。

### 3.4 弱操作変数診断（`weak_instrument_f_statistics`）

- **x_exogを直交化した後の操作変数係数のみを検定する「部分F統計量」として専用計算する**
  （`linearmodels.iv.results.FirstStageResults.diagnostics`と同じ方式）。`first_stage()`が
  返す`OLSResults.f_statistic`（x_exog込みの全回帰係数に対する検定）とは別物。
- 内生変数ごとに計算し`dict[str, float]`で`fit()`の主結果に含める。
- **常に等分散前提、`cov_type`には依存しない**。理由: (1) Stock-Yogoの臨界値
  表自体が等分散前提でキャリブレーションされている（v1では臨界値照合はしないが意味合いは
  引き継ぐ）、(2) `OlsEstimator`が係数の分散共分散行列全体を公開していないため。
  `estimator="2sls"`/`estimator="gmm"`ともに同じ計算方式（`engine::iv::common::
  compute_first_stage`を共有）。
- **v1のスコープ**: 生の部分F統計量のみ返す。Cragg-Donald統計量とStock-Yogo臨界値はエンジンに
  実装済み（3.4.1節）だが、Pythonには未公開（バインディングは別途）。
- `x_exog=[]`かつ`include_intercept=false`（制限モデルに回帰変数が1つも無い）の退化ケース
  はSSRを`y_endog`自体の二乗和として直接計算する特別扱いをしている。
- 制限モデルの設計行列は、full column rankと検証済みの制限なしモデルの列の部分集合なので必ずfull column rankで、
  列を単位ノルムに揃えた条件数も全体以下（特異値の交差定理）。そのため制限モデルの`OrthonormalDesign::new_checked`の
  失敗は理論上到達不能として`?`で伝えるだけにしている（`xtx_inverse`と同じ防御的な`Result`化）。

#### 3.4.1 Cragg-Donald統計量とStock-Yogo臨界値

内生変数が複数あるとき、内生変数ごとの部分Fでは見えない、操作変数群全体としての弱さを調べる診断。

- **定義**: 外生変数`X`（定数列を含む。平均を引かず、他の列と同じく偏回帰で落とす）で内生変数`Y`と
  除外操作変数`Z`を直交化し、`Ỹ`を`Z̃`に回帰した当てはめ値`Ŷ`・残差`E`から`A=Ŷ'Ŷ`、`S=E'E`、
  `G=S^{-1/2}'AS^{-1/2}`（`S=LL'`のCholeskyで`L⁻¹AL⁻ᵀ`）を作り、
  `CD = λ_min(G)·(n − k_exog − q − n_absorbed)/q`（`q`は除外操作変数の数）。Stataの`ivreg2`の
  "Cragg-Donald Wald F statistic"と同じ定義で（リポジトリで数値を照合したのはlinearmodelsだけ）、
  内生変数が1個なら部分F統計量に一致する。`G`は半正定値なので、丸めで最小固有値が負になったら0に
  打ち切る。ランクの判定の前に各列をノルム1にそろえるので、列の単位に依存しない。
  `n_absorbed`は固定効果で吸収したパラメータ数（固定効果が無ければ0）。p値は無い（検定ではない）。
- **`cov_type`に依存しない**（等分散前提。3.4節と同じ判断）。ロバスト版はKleibergen-Paap（3.4.2節）と
  Montiel Olea-Pflueger（3.4.3節）。
- **定義できないとき共有関数は`None`**（`compute_cragg_donald`が`WeakInstrumentStatisticUndefined`に直す。理由は区別しない）: 内生変数が
  無い、識別不足（`q < k`）、自由度が1未満、`X`がフルランクでない、`Z`または`Y`の列が`X`の張る空間に
  ほぼ入っている（直交化で元のノルムの`√ε`未満）、`Z̃`がフルランクでない、`S`が数値的に特異
  （内生変数が共線。固有値で確かめる）、いずれかの内生変数の第一段階が完全フィット
  （`SSR <= q·ε·SST`）、入力に非有限値がある。Pythonへの公開（3.4.4節）では、`compute_*`が入力を見るだけで分かる理由を先に
  `Err`にし、残りは1つの`Err`（`WeakInstrumentStatisticUndefined`）にまとめる。正本はここ（`cragg_donald`のdocと`iv/CLAUDE.md`は要点だけ）。
- **臨界値**（`shared/stock_yogo.rs`）: 2SLSの相対バイアス（`b`=0.05/0.10/0.20/0.30。内生変数1〜3個、
  `K2`が`n+2`〜30）と、5%のWald検定のサイズ歪み（`r`=0.10/0.15/0.20/0.25。内生変数1〜2個、
  `K2`が`n`〜30）の2表のみ。表に無い組み合わせは`None`。統計量が臨界値を超えれば5%水準で
  「操作変数は弱い」を棄却する。LIMLとFullerには別の表があるが持たないので、`estimator="liml"`・`"kclass"`では
  臨界値を返さない（3.12節）。
- **値の出典と検証**: 表は著者のワーキングペーパー（NBER Technical Working Paper 284、2001年8月、
  2002年10月改訂版）のTable 1・Table 2を、PDFから機械的に取り出して転記した。単体テストで、欠損セルの
  位置・水準と`K2`と内生変数の数に対する単調性・隣り合う`K2`の差の滑らかさ・広く引用される値との
  一致を固定した（`shared/stock_yogo.rs`）。全セルは、R `ivreg2r`の`diagnostics()`（Stata `ivreg2`由来の表）
  の臨界値と`tests/iv/test_iv_stock_yogo_ivreg2r_crosscheck.py`で照合し、差は0（`K2`が内生変数の数以上30まで。
  `ivreg2r`は100まで持つので、`K2 > 30`は本実装が`None`で照合しない）。2つの表はどちらもStock-Yogoに
  由来するので、確かめるのは転記で、論文そのものではない。
- **`K2 > 30`を`None`のままにする理由**: 表の出典（上のワーキングペーパー）が30までで、`ivreg2r`の31〜100の
  値は出典を確認できなかった。`ivreg2r`のサイズの表は`K2 > 33`で1次式のように並び（傾きが一定）、バイアスの表も
  `K2 <= 30`からなだらかにつながるだけなので、補間か外挿の可能性が高い。`ivreg2r`はGPL-3、本パッケージはMITで、
  値の出どころも不明なため取り込まない。また臨界値は`K2`を固定した弱操作変数漸近論の値で、標本に対して操作変数が
  多い設計では意味が薄い。Stock-Yogoの臨界値はこの漸近分布の数値計算で作られた値なので、拡張するなら
  Staiger-Stock(1997)の極限分布から自前で計算し、`K2 <= 30`の全セルの再現を条件にする（バイアスは
  Skeels-Windmeijer(2018)の閉形式が使える見込み。サイズは閉形式が無いかもしれない）。
- **統計量の検証**: linearmodels 7.1の`cragg_donald_f`と、エンジンの単体テストと同じデータで
  相対差1e-15（内生変数1個・2個）で一致する。その値をテストに定数として埋めて回帰ガードにした
  （`weak_instruments.rs`）。単体テストは、閉形式（2×2の固有値）、
  内生変数1個での部分Fとの一致、`n_absorbed`の自由度、Frisch-Waugh-Lovell（個体ダミー入りと
  within変換+`n_absorbed`）、列のスケール不変性（単位が1e-14〜1e9違う列を含む）、操作変数が
  無関係でも非負、`q=1`で除外操作変数が`X`の張る空間にある場合、内生変数の一方だけ完全フィット、
  非有限値、`None`になる各条件を固定する。Pythonからの数値照合はバインディングの後（別途）。

出典:

- Stock, J. H. and Yogo, M. (2005), "Testing for Weak Instruments in Linear IV Regression", in
  Andrews, D. W. K. and Stock, J. H. (eds.), *Identification and Inference for Econometric Models:
  Essays in Honor of Thomas Rothenberg*, Cambridge University Press（臨界値表とg_min統計量の定義）。
  ワーキングペーパー版はNBER Technical Working Paper 284。
- Cragg, J. G. and Donald, S. G. (1993), "Testing Identifiability and Specification in Instrumental
  Variable Models", *Econometric Theory* 9(2), 222-240（ランク統計量）。
- Baum, C. F., Schaffer, M. E. and Stillman, S. (2007), "Enhanced routines for instrumental
  variables/generalized method of moments estimation and testing", *Stata Journal* 7(4), 465-506
  （`ivreg2`の"Cragg-Donald Wald F statistic"との対応）。

#### 3.4.2 Kleibergen-Paap統計量

Cragg-Donaldを、不均一分散・クラスター・自己相関に頑健にした診断。`shared/kleibergen_paap.rs`の
`kleibergen_paap_lm`（rk LM。過小識別の検定）と`kleibergen_paap_f`（rk Wald F）を、
`iv/common/weak_instruments.rs`の`compute_kleibergen_paap(&IvInput, &CovType)`が`IvInput`から呼ぶ。

- **定義**: 外生変数で直交化した`Ỹ`・`Z̃`（列は二乗平均1にそろえる）の`Θ̂ = Q_zz^{-1/2}'Q_zx Q_xx^{-1/2}`
  （`Q`は`Z̃'Z̃/n`等）を特異値分解し、最小特異値に属する右特異ベクトル`B⊥`（長さ`k`）と、
  それ以降の左特異ベクトルの基底`A⊥`（`q−k+1`本）で`λ = A⊥'Θ̂B⊥`を作る。
  統計量は`n·λ'V̂_λ⁻¹λ`で、帰無仮説（`Θ`のランクが`k−1`）の下で`χ²(q−k+1)`に従う（Kleibergen and Paap
  2006）。`V̂_λ`は一次段階のスコア`v_i⊗z̃_i`（`vec(Q_zx)`の標本平均の被積分）を`λ`の方向へ射影した
  `q−k+1`次元のスコア`ψ_i = (v_i'·B⊥'Q_xx^{-1/2}')·(z̃_i'·A⊥'Q_zz^{-1/2}')`の共分散（平均を引かず、
  自由度補正なし）。**射影するとクロネッカー積の`qk×qk`行列を作らずに済み**、meatは共有の
  `hc_meat`・`cluster_meat`・`kernel_meat`をそのまま使える。LMのスコアの`v_i`は`Ỹ`、rk Wald Fでは
  `Ỹ`を`Z̃`に回帰した残差。
- **`cov_type`ごとの共分散**: `Classical`（射影後は`ω·I`。LMはAndersonの`n·r²_min`、FはCragg-Donaldに
  一致）、`Hc0`〜`Hc3`（スコア全体に行スケールを掛ける。`Hc1`は`√(n/(n−q−k_exog−n_absorbed))`、
  `Hc2`・`Hc3`は`[X_exog, Z]`のレバレッジ`h_i`による`1/√(1−h_i)`・`1/(1−h_i)`）、`Cluster`、`Hac`（カーネルと
  バンド幅は共有の`kernel_meat`と同じ定義）。`1−h_i ≤ 1e-10`の行があるHC2・HC3は`None`（診断統計量なので`fit()`を止めない。閾値と検査は共有の`hc_scales`と同じ`UNIT_LEVERAGE_TOLERANCE`。係数の標準誤差のHC2・HC3は同じ条件で`UNIT_LEVERAGE_OBSERVATION`の`ComputationError`）。レバレッジは`[X_exog, Z]`だけから計算し、吸収した効果の分を
  含まないので、`n_absorbed > 0`のHC2・HC3も`None`（個体ダミーを回帰子に入れた定義と食い違うため。固定効果つき
  2SLSで吸収した効果のレバレッジを受け取る口を足すまでの扱い）。
- **rk Wald Fの小標本の補正**（`l = q + k_exog`）: `F = W/q`に、`Classical`・`Hac`は`(n−l−n_absorbed)/n`、
  `Cluster`は`(n−l−n_absorbed)(G−1)/(G(n−1))`を掛ける。`Hc1`は行スケールの中に同じ補正を含むので
  追加の係数が無く、`Hc0`・`Hc2`・`Hc3`は補正なし。これはStataの`ivreg2`・linearmodelsの定義（`robust`は
  HC0のWald統計量`W`に`(n−l)/n`を掛ける。meatに`n/(n−l)`を掛けるHC1と同じ）と同じ値になるよう置いたもので、**linearmodelsの`robust`のFは
  このプロジェクトの`Hc1`に、`robust`のLMは`Hc0`に対応する**。LMには自由度補正が無い
  （`Hc1`のLMだけ行スケールで`√(n/(n−l−n_absorbed))`が入る）。
- **参照が無い範囲**: linearmodelsの`first_stage`のKleibergen-Paapは`robust`（HC0）・クラスター（一元）・カーネルHAC
  （Bartlett・Parzen・QS）を持ち、`ivreg2`は`robust`・クラスター・Bartlett HACだけ（`ivreg2r`はカーネルの指定によらず
  Bartlettで計算する）。`Hc2`・`Hc3`、`Hc1`のLM、`n_absorbed`つきのロバスト版はこのプロジェクトの拡張で、
  linearmodelsの`_rk_chi2`に行スケールを掛けたスコアを渡す独立な計算（クロネッカー積をそのまま使う形）と
  照合した。DK（Driscoll-Kraay）は未対応で、固定効果つき2SLSで時点ごとに合計したスコアを`kernel_meat`に
  渡す分岐を足す（`ScoreCovariance`に1バリアント）。
- **定義できないとき`None`**（LMとWald Fは独立に判定する）: 3.4.1節と同じ条件に加えて、最小の正準相関が1
  （完全フィット）、スコアの共分散が正定値でない（クラスター・観測が少なすぎる。linearmodelsは一般化逆行列と
  自由度の減少で警告つきの値を返すが、ここでは使わない）、クラスターが2未満、クラスターや時間順の長さが行数と
  違う。
- **HAC・DKのQSは、実効ランク（約`1.2m/L`）が支える次元以下なら未定義にする**（KPは`d = q−k+1`、有効Fは除外操作変数の数、
  C統計量は`Z_full`の列数、GMMの重み行列は`l`で`ValidationError`。`ols-spec.md`「標準誤差」のHAC）。
- **クラスター・DKは群の数`G`（DKは時点数）が`d = q−k+1`以下なら、ランクの判定の前にLM・Wald Fとも
  未定義にする**: Wald Fのスコアは合計が0なので共分散の階数が`G−1 < d`になる。LMは`G < d`ならランク落ちし、
  `G = d`ではデータに依らない値になる（クラスターと`bandwidth = 0`のDKでは`G`）ので、p値がデータを反映しない。
  ランクの判定だけに任せると丸め誤差に左右される。
- **fixestの`kpr`は参照にしない**: `fitstat(m, "kpr")`はiid、または内生変数と操作変数が同数のときだけ実装
  され、実測ではrk LM・rk Wald Fのどちらにも一致しない（n=240で内生変数1個・操作変数3個のiid:
  `kpr`=0.904に対しLM=35.77・F=13.72。同数でiid: 1.64に対しLM=22.99・F=25.10。同数のheteroは24.51で、
  rk Wald Fの24.82に`(n−l)/n`を掛けた値に近い）。参照はlinearmodelsを使う。
- **検証**: linearmodels 7.1の`kleibergen_paap`・`kleibergen_paap_f`と、unadjusted・robust・clustered・
  kernelで相対差1e-9以内に一致する（n=12の2種類と、n=240の合成データ。値を定数として埋めて回帰ガードにした）。
  `Classical`のWald FはCragg-Donald、LMは`n·λ/(1+λ)`（`λ`はCragg-Donaldの最小固有値）に一致する。単体テストは、
  列のスケール・操作変数の正則な線形結合への不変性、行の並べ替えと`Hac`の時間順、`n_absorbed`が入る場所、
  個体ダミー入り（`n_absorbed=0`）とwithin変換＋`n_absorbed`の一致（Frisch-Waugh-Lovell。等分散・HC0・HC1・
  クラスター・HAC）、`q = k`、`None`になる各条件を固定する。最小の2つの特異値が重なるとき`λ`の方向が一意でなく、
  ロバスト版の値が不安定になりうるが、検出はしていない（既知の限界）。Pythonからの数値照合はバインディングの後（別途）。

出典（3.4.1節に加えて）:

- Kleibergen, F. and Paap, R. (2006), "Generalized reduced rank tests using the singular value
  decomposition", *Journal of Econometrics* 133(1), 97-126（rkランク統計量）。
- Kleibergen, F. and Schaffer, M. E. (2007), "ranktest: Stata module to test the rank of a matrix using
  the Kleibergen-Paap rk statistic", Statistical Software Components S456865, Boston College
  （`ivreg2`が使うrk LMとrk Wald Fの実装）。

#### 3.4.3 Montiel Olea-Pflueger有効F統計量

内生変数が1個のときの、ロバストな弱操作変数の診断。`shared/effective_f.rs`の`effective_f`（行列版）を、
`iv/common/weak_instruments.rs`の`compute_effective_f(&IvInput, &CovType, alpha)`が呼ぶ。

- **定義**（Montiel Olea and Pflueger 2013）: 外生変数（定数列を含む。平均は引かない）で内生変数`Y`と除外操作変数`Z`を
  直交化し、`Z̃'Z̃/n = I`となるように直交正規化する（統計量はこの変換に依らない）。`π̂ = Z̃'Y/n`、`V̂2`を`π̂`の
  共分散の推定値（`Ŵ2 = n·V̂2`）として、
  `F_eff = π̂'π̂/tr(V̂2)`（論文 Eq. (3)）。`Classical`なら`Ŵ2 = ω̂_22·I`でCragg-Donaldの`F`に一致し、操作変数1個なら
  頑健な`t²`（Kleibergen-PaapのWald F）に一致する。
- **`cov_type`と小標本の係数**: Kleibergen-Paap（3.4.2節）と同じ規約（`shared/score_covariance.rs`）。`Ŵ2 = c·meat/n`で、
  `Classical`・`Hac`は`c = n/(n−l−n_absorbed)`、`Hc1`は行スケール`√(n/(n−l−n_absorbed))`に含み、`Hc0`・`Hc2`・`Hc3`は補正なし、
  `Cluster`は`G/(G−1)·(n−1)/(n−l−n_absorbed)`（`l`は除外操作変数と外生変数の数）。`Hc2`・`Hc3`のレバレッジは`[X_exog, Z]`
  だけから計算し、吸収した効果の分を含まないので、`n_absorbed > 0`では`None`。
- **臨界値**（Patnaik近似）: 有効自由度
  `K_eff(x) = tr(Ŵ2)²(1+2x)/[tr(Ŵ2²) + 2x·tr(Ŵ2)·λ_max(Ŵ2)]`（Eq. (4), (33)。`Ŵ2`のスケールに依らず`1 ≤ K_eff ≤ K`）、
  臨界値は`χ²_{K_eff}(x·K_eff)`の上側`α`点を`K_eff`で割ったもの（Eq. (32)）。有効Fがこれを超えれば、水準`α`で
  「Nagarバイアスがベンチマークの`τ`倍を超える」を棄却する。**単純版TSLS**は`x = 1/τ`（`τ`は5/10/20/30%）。
  非心カイ二乗分布の分位点は`statrs`に無いので、ポアソン混合のCDFと二分法で自前に実装した
  （`shared/noncentral_chi_squared.rs`）。ポアソンの重みは最頻値を1とした相対値を漸化式でたどって正規化する
  （`ln Γ`を使わず、非心度が大きくても桁落ちが共通の係数になって消える）。非心度の上限は`ncp/2 ≤ 1e9`（超えると`None`）。
  水準`1 − α`が1に近すぎる（`α`が1e-8より小さい）と、CDFの丸め誤差が水準に対して無視できず、分位点の精度が落ちる。
- **一般化版（非単純版）TSLS**: 被説明変数`y`を渡すと、`y`の誘導形の残差もスコアに加えた`2K×2K`の`Ŵ`（ブロックは`W1`（`y`）・`W12`・
  `W2`（内生変数））から、`x = B_TSLS(Ŵ)/τ`で臨界値を作る（Eq. (5)）。`B_TSLS`は`β`ごとに`S1 = W1 − 2βW12 + β²W2`、
  `S12 = W12 − βW2`、`S2 = W2`として、`sup_{β, C0} |tr(S12) − 2C0'S12C0| / √(tr(S1)·tr(S2))`（Eq. (19), (21)）。
  `C0`についての上限は`S12`の対称部分の最小・最大固有値で解析的に取れ、`β`についての上限は、`β = c + s·sinh u`
  （`u ∈ [−30, 30]`の3000区間の等間隔の格子。`c`の近くは線形、遠くは対数間隔）で局所最大を探し、左隣より丸め誤差を超えて
  大きい点のうち値の大きい上位16個を黄金分割で詰め、`β → ±∞`の極限（`max_λ |1 − 2λ/tr W2|`）も候補にする。
  `(c, s)`は2通り: `(0, β₀)`（`β₀ = √(tr W1/tr W2)`）と、`tr S1(β)`の最小点まわり`(β*, δ)`（`β* = tr W12/tr W2`、
  `δ = √(min tr S1/tr W2)`、`tr S1(β) = min tr S1 + tr W2 (β − β*)²`の形で桁落ちを避ける）。**後者が要る理由**: 被説明変数と
  内生変数の誘導形の誤差がほぼ比例する（`min tr S1/tr W1`が小さい。内生性が強いと起こる）と、`β*`の近くに幅`δ`の鋭い山ができ、
  前者の格子の刻みでは取りこぼして`B_TSLS`を過小評価する（反保守的）。`min tr S1 ≤ 1e-12·tr W1`は未定義として`None`にする。
  格子は`tan`ではなく`sinh`にした（`tan`だと`|β|`の非常に大きいところの山が端の1区間に埋もれた）。1回の計算で`K×K`の固有値分解を
  約6000回＋精緻化に行うので、`K`が数十を超えると秒単位になりうる（公開時に計測して格子の粗さを見直す）。
  同次分散（`Ŵ = Ω⊗I_K`、`classical`）では`B_TSLS = |1 − 2/K|`で、論文の公表値（`τ = 0.10`、`α = 0.05`で`K = 3`が8.53、
  `K = 30`が12.27）を再現する。被説明変数の形が不正・`Ŵ`が不定値・`v1 = βv2`の完全な比例などでは、一般化版だけが`None`
  （統計量と単純版は返す）。
- **未実装**: LIMLの臨界値（`B_LIML`。`estimator="liml"`・`"kclass"`では臨界値を返さない。3.12節）、内生変数が2個以上（原論文は1個。拡張を実装した参照実装が無く、
  検証手段が無いので`None`）。
- **`Ŵ2`が特異のとき**: 論文は`Ŵ2`の正定値を仮定するので、Kleibergen-Paapに揃えて未定義とする（最小固有値が最大固有値の
  `1e-10`倍以下は`None`）。丸め誤差の範囲の負の固有値は0にそろえ、最小固有値が
  最大固有値の`-1e-10`倍より小さい不定値も`None`。
- **定義できないとき共有関数は`None`**（`compute_effective_f`が`WeakInstrumentStatisticUndefined`に直す。内生変数が1個でない・`alpha`が範囲外は先に`EffectiveFEndogenousCount`・`AlphaOutOfRange`）: 内生変数が1個でない、操作変数が無い、`alpha`が(0,1)の外、
  3.4.1節と同じ前処理の条件（`X`がフルランクでない、`Z`が`X`の張る空間に入る、`Z̃`が共線）、一次段階が完全フィット
  （`1 − R² ≤ 1.4e-14`。Kleibergen-Paapと同じ基準で、Cragg-Donaldの`q·ε`に合わせて境界を確かめる）、
  HC2・HC3でレバレッジが1・`n_absorbed > 0`、クラスターが2未満、`Hac`の`lags >= n`・時間順の長さの不一致、
  自由度`n − l − n_absorbed`が1未満、非有限値。
- **検証**: 論文のTable 1（`K_eff = 1..30`、`x = 3.33・5・10・20`の上側5%点）の120セルを、公表値の小数第2位まで
  再現する（`x = 3.33`の列は`10/3`）。非心カイ二乗分布はscipy 1.18と照合した。単体テストは、`Classical`でCragg-Donald、
  操作変数1個でKleibergen-PaapのWald Fとの一致（`Classical`・HC0〜HC3・クラスター・HAC）、固有値(3, 1)の手計算、
  `1 ≤ K_eff ≤ K`、列のスケール・操作変数の線形結合・行の並べ替えへの不変性、個体ダミー入りとwithin変換＋`n_absorbed`の
  一致（Frisch-Waugh-Lovell）、`None`になる各条件を固定する。第三者のソフトウェアを実行した値との照合は、
  ivDiagで行う（`tests/iv/test_iv_weak_diagnostics_crosscheck.py`、3.4.4節）。

出典（3.4.1節に加えて）:

- Montiel Olea, J. L. and Pflueger, C. (2013), "A Robust Test for Weak Instruments", *Journal of Business &
  Economic Statistics* 31(3), 358-369（有効F統計量とPatnaik臨界値）。

### 3.5 過剰識別検定（`overid_statistic`/`overid_p_value`）

過剰識別検定（2SLSは`cov_type`に追従、GMMはHansen J）を`fit()`の結果本体に含める（別メソッド化しない。
推定量そのものの妥当性・識別に属する検定のため。`docs/spec/api-conventions.md`）。定義式は
[`docs/methods/iv.md`](../methods/iv.md)が正本。

- 自由度は`len(instruments) - len(x_endog)`。**丁度識別（自由度0）の場合は`None`**。
- **`overid_test`（`"sargan"`/`"hansen_j"`）は、どの検定の値かを示す**。種類は統計量を作る分岐と同じ場所で決め
  （engineの`shared/overid_kind.rs`の`OverIdKind`。`TwoSlsEstimator::overid_kind()`・`GmmEstimator::hansen_j_kind()`）、
  PyO3層は`as_str()`で文字列にするだけ。GMMは古典重み・1段階でSargan統計量と値が一致しても式はHansen Jなので
  常に`"hansen_j"`。統計量が`None`のときだけ`None`。
- **2SLSは`cov_type`に追従する**（Wu-Hausmanと同じ。弱操作変数診断が常に等分散前提なのとは対照的）。
  `classical`はSargan、それ以外は2SLS残差から`cov_type`に対応する重み`S`を作り、その`S`で
  GMMを再推定した解でのHansen J（`two_sls/overid.rs`。再推定の核は固定効果つきの2SLSと共有の
  `shared/gmm_overid.rs`で、`shared/gmm_iteration.rs`の`gmm_whiten_for_weight`と`shared/gmm.rs`の`gmm_solve`を
  `gmm_iterate`のループ本体と共有する）。理由と性質:
  - **2SLS推定値そのものでの`(Z'e)'S⁻¹(Z'e)`は採らない**。2SLSは`S⁻¹`を重みに使わないので`Z'e`の
    漸近分散は`S`ではなく（階数`l-k`の特異行列）、`S⁻¹`はその一般化逆行列にならず、不均一分散下で
    χ²に従わない（単発のMonte Carlo（テストには含めない）、不均一分散・n=400・自由度3・名目5%・3000回で棄却率6.5%。再推定した版は3.5%）。
    再推定した`J`は、ロバストなscore検定（Wooldridge, 1995）と代数的に同じ量で、同じ重みの2段階GMMの
    Hansen Jと一致する（`two_sls/overid.rs`の`equals_the_two_step_gmm_hansen_j_of_the_same_weight`、
    Pythonの`test_overid_statistic_of_2sls_equals_gmm_hansen_j_of_the_same_weight`）。
  - **`hc0`〜`hc3`は同じ値**。`S`は小標本補正もレバレッジ補正も入れない素の`Σ ε̂ᵢ²zᵢzᵢ'`
    （`gmm_weight_type="robust"`と同じ。`J`は`S`の尺度に依存するので、`n/(n-k)`のような一様な補正も
    入れない。クラスターの`(G/(G-1))((n-1)/(n-k))`、HACのBartlettカーネル以外の補正も同様）。
  - **`None`になる条件**（`fit()`は失敗させない。診断1つのために必須の出力を捨てない。失敗にすると、近共線な外生変数×クラスターで
    2SLSの推定そのものが`ComputationError`になる。`tests/cross_method/test_near_collinear_exact.py`が守る）: 丁度識別、`cov_type=cluster`でクラスター数`G`が全操作変数の数`l`より少ない
    （`rank(S) ≤ G`で`S`が必ず特異。`gmm_weight_type="cluster"`は点推定に必要なので
    `InsufficientClustersForWeightMatrix`で弾くのとは対照的）、`cov_type=hac`のQSで`S`の実効ランクが`l`以下、重みの白色化・`Ĝ`の分解が
    `NearSingularMatrix`（`GmmWeight`・`GmmBread`）で失敗する（近共線な外生変数×クラスターの重みなど。
    同じ入力で`gmm_weight_type="cluster"`のGMMも失敗する）。この2種類以外の失敗は伝播する。
    `None`のとき`overid_df`も`None`。
  - 検証: linearmodelsの`IVGMM`（2段階、同じ重み）のHansen J（主）と、hc0では`wooldridge_overid`（同じ値）、
    R `momentfit`の2段階GMMのHansen J（クロスチェック）。`hc2`・`hc3`は補正を入れない定義のため
    `hc0`と同じ参照値と比べる（`tests/iv/test_iv_reference.py`・`test_iv_crosscheck.py`）。
- **GMMのHansen J検定**（`gmm/hansen_j.rs`）は点推定に使った重み行列`S`（`gmm_weight_type`依存）をそのまま
  流用するのが定義そのもの（`J=(Z'ê)'S⁻¹(Z'ê)`）。`S`は`n`で正規化していない生の和のため
  `n`で割ってはならない（標準形`J=n·ḡₙ'Ŝ⁻¹ḡₙ`に代入すると`n`は完全に相殺する）。
  `one_step`・`gmm_weight_type=Classical`時の`S`は`σ̂²・Z'Z`（`σ̂²`スケーリング必須、
  Classical以外の`Robust`/`Cluster`/`Hac`と絶対スケールを揃えるため）。
  `gmm_weight_type=Classical`かつ`two_step`のHansen Jは2SLSのSargan統計量と数値的に
  一致する。
- **Sargan・GMMのHansen Jの計算失敗は`None`にせず`IvError`として伝播する**（理論上到達不能なため。
  Sarganは`Z = QR`の`‖Q'e‖²`で求め、`Z'Z`を分解しないので失敗しない（`Z`のフルランクは第一段階が
  検証済み。残るエラーは自由度0だけ）。Hansen Jが使う行列は点推定で既に反転成功済みの行列の再利用）。
  2SLSのロバストな版は新しい行列（`S`・`Ĝ`）を作るので、上のとおり別扱い。

### 3.6 内生性検定（`wu_hausman_statistic`/`wu_hausman_p_value`）

「Wu-Hausman検定（回帰ベース）」は、**第一段階残差を構造式に追加回帰し係数のジョイント
有意性を検定する方式**（`linearmodels.iv.results.IVResults.wooldridge_regression`相当）で
実装する（SSR差に基づく古典公式の`wu_hausman`とは別物）。

- **`fit()`に渡された`cov_type`に対応させる**（弱操作変数診断とは対照的な判断）。
  `linearmodels`の`wooldridge_regression`が「fit時と同じcovarianceでのWald検定」という
  仕様のため。
- `fit()`の結果本体に含める（内生変数全体のジョイント検定のみ、変数ごとのサブセット検定は
  v1スコープ外）。
- **`estimator="gmm"`でも計算する。同じデータ・`cov_type`なら2SLSと同じ値になる（検定分布もF分布のまま。GMMの係数のz・χ²とは違い、補助回帰の最小二乗のWald検定）**: 補助回帰は第一段階残差を
  足した最小二乗で、第二段階の係数もGMMの重みも使わないため。そのため`cov_type`に従い、`gmm_weight_type`
  には従わない（重みを使う内生性検定は事後診断の`c_stat()`、3.9節）。計算は`iv/common/wu_hausman.rs`
  で2SLSと共有する（`fit`・`failure`の扱いも同じ）。GMMの`fit`は、点推定・共分散・Waldの後（構造式のエラーを
  先に返す）に補助回帰を回す。第一段階の残差は、`GmmEstimator::fit`が自分で第一段階を回して求めるか、
  `fit_with_first_stage_residuals`で呼び出し側から借用で受け取る（`engine_pybind`は診断のために第一段階を先
  に回しているので、その`OLSResult`の残差を借りて、二重に回さず複製もしない。渡す残差は第一段階のOLS残差で、
  engineは列の数と長さしか検査しない）。点推定に使った行列と重みは補助回帰の前に手放し、第一段階の
  残差と同時に持つ時間を短くする。`fit`が回す側（`engine`の単体利用）の第一段階の失敗は`FirstStageFailed`。
- **想定内の理由で失敗した場合は`fit()`全体を失敗させず`None`にする**（`FirstStageFailed`/
  `SecondStageFailed`の"all-or-nothing"方針とは意図的に異なる）。想定内の理由は5つ:
  (1) 拡張回帰が完全フィット（`y`が第二段階の説明変数と第一段階残差で丸め誤差の範囲で
  厳密に説明される。`sigma^2 = 0`でワルド統計量が定義できない）、第一段階残差が他の列と共線に
  なり設計行列が特異になる（第一段階の残差が0になる退化ケースは第一段階が`PERFECT_FIT`で
  先に止めるので、この経路には来ない）、(2) 拡張回帰は第二段階より内生変数の数だけ
  列が多い（`k_exog+2*k_endog`列）ため、境界的なサンプルサイズでは第二段階は成功するが
  拡張回帰は観測数不足になりうる。(3) `cov_type`がHC2・HC3で、拡張回帰のレバレッジが1の行がある
  （`UnitLeverage`。構造式・第一段階が通っても、列が多い拡張回帰では起こりうる。係数の標準誤差の
  `UnitLeverage`は`fit()`を失敗させる。FE-IVも同じ扱い）。(4) `cov_type=cluster`で、拡張回帰の傾き係数の数
  （残差の列の分だけ構造式より多い）に対してクラスター数が足りない（`InsufficientClustersForInference`）。
  (5) 拡張回帰のWald検定などが数値的にほぼ特異（`NearSingularMatrix`。傾き係数間の準多重共線性等）。
  **それ以外の失敗は`None`へ握りつぶさず`IvError::HausmanRegressionFailed`として伝播する**（広すぎる`Err(_)`
  キャッチで実装バグを隠さないため）。
- `x_endog=[]`のときも`None`（同じ意味論に統合）。
- **p値のF分布の分母自由度は拡張回帰の推論の自由度**（`cov_type=cluster`は`G-1`、それ以外は拡張回帰の`df_resid`で、
  主構造式の`df_resid - n_endog`。`AuxiliaryFit::wald_last_columns`が返す値）。統計量は主モデルの自由度に依存しないので、
  主構造式の`df_resid`を流用しても統計量は機械精度で一致し、p値だけが最大0.2%程度（`small_n`、自由度37と36）ずれる。
  統計量とp値は別々に照合する。

### 3.7 `first_stage()`

- 各内生変数`x_endog[i]`について`x_endog[i] ~ x_exog + instruments`を通常のOLSで推定
  （`OlsEstimator → OLSResult`変換は`linear::ols::ols_estimator_to_result`を再利用）。
- `estimator`によらず`engine::iv::common::compute_first_stage`から構築する共通ロジック
  （GMMでも2SLSと同じ診断情報を提供する）。
- **`estimator="2sls"`では第一段階回帰が二重計算になる**（`fit`が明示的に1回、
  `TwoSlsEstimator::fit`が内部でもう1回）。`TwoSlsEstimator`は第一段階の推定量を保持せず
  （第二段階に要る当てはめ値とWu-Hausmanに要る残差の列だけを取り出して手放す）、`IVResult`へ
  移せる推定量が無いため、OLS自体が軽量という前提で許容した設計判断。第一段階の推定量
  （設計行列を持つ）は`compute_first_stage_with`が内生変数ごとに消費して手放し、
  同時に持つ設計行列を1つに抑える（内生変数の数だけ`fit`の終わりまで持つと、ピークメモリが
  その数に比例して増えた）。
- **第一段階の`OlsInput`には、焼き込み済みの定数項列を除いた素の`x_exog`と`include_intercept=input.has_intercept()`を渡す**
  （`common/input.rs`の`without_baked_in_intercept`）。`OlsInput.has_intercept`は切片列の追加と`k_constant`の両方を兼ねるので、
  二重切片を避けようとして`false`を渡すと`k_constant=0`になる。`r_squared`・`adj_r_squared`（TSSの中心化）はエラーにならず
  静かに誤り、F検定の`q`が1つ増えて`G=2`・`q=1`の最小ケースが`ComputationError`になる。`params`・`std_errors`は
  `k_constant`に依存しないので、参照実装との比較では検出できない（`tests/iv/test_iv_first_stage.py`が同じ入力の`OLS`と
  直接比べる）。Wu-Hausmanの拡張回帰も同じ渡し方。第二段階・部分Fの制限モデル・Sarganは`OlsInput`を経由せず、
  定数項込みの`x_exog`をそのまま行列として使う。
- 返す`OLSResults.f_statistic`/`f_p_value`は`x_exog`の寄与を含む通常のOLS F検定であり、
  弱操作変数診断の部分F統計量（3.4節）とは別物。
- **`cov_type="cluster"`でクラスター数`G`が第一段階の傾き係数の数`q_first`以下（構造方程式は
  `G > q_struct`）のときは、その第一段階回帰の`f_statistic`/`f_p_value`/`f_df_num`/`f_df_denom`が
  `None`になる**（2章・3.1節）。標準誤差・t検定・信頼区間は`G-1`自由度で計算され、弱操作変数F
  （3.4節）は古典的なネストF検定で`cov_type`・`G`に依存しないため値が出る。ただしこの
  弱操作変数Fは等分散前提の統計量で、クラスターが少ないときにクラスターロバストな関連性の
  根拠にはならない（`G`の大小によらない既存の限界）。なお`G`が小さいときのクラスターロバスト
  標準誤差は下方バイアスが大きく信頼性が低い（`G-1`自由度のt分布を使うのはその緩和にすぎない）。
  この領域の第一段階は診断として読み、F検定が`None`になる＝標準誤差が十分に信頼できる、
  という意味ではない。

### 3.8 engine_pybind: エラー変換

`engine::iv::common::IvError` → `PyErr`対応（`iv_error_to_pyerr`、`engine_pybind/src/iv/common/
error.rs`）:

| `IvError` | `code`（カタログ） | 例外 |
|---|---|---|
| `Common(CommonError)`（`InvalidHacBandwidth`・`HacBandwidthNotInteger`を含む） | `CommonError`と同じ | `CommonError`と同じ |
| `InsufficientInstruments` | `INSUFFICIENT_INSTRUMENTS` | `ValidationError` |
| `InsufficientObservationsForFirstStage` | `INSUFFICIENT_OBSERVATIONS_FOR_FIRST_STAGE` | `ValidationError` |
| `InsufficientClustersForWeightMatrix` | `GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL`（`min_clusters`は丁度識別と`iterated`・`cue`で`l+1`、過剰識別の`two_step`で`l`） | `ValidationError` |
| `InvalidGmmMaxIter` / `InvalidGmmTol` | `GMM_MAX_ITER_OUT_OF_RANGE` / `TOLERANCE_NOT_POSITIVE_FINITE` | `ValidationError` |
| `GmmNonConvergence` | `NOT_CONVERGED`（`iter_option="gmm_max_iter"`。`MleError::NonConvergence`と同じ分類: パラメータの不正ではなく計算過程で発覚した問題） | `ComputationError` |
| `FirstStageFailed` / `SecondStageFailed` / `HausmanRegressionFailed` | 内部の`LeastSquaresError`の`code`に`stage`（`FIRST_STAGE`・`SECOND_STAGE`・`WU_HAUSMAN_REGRESSION`）を付ける（`stage`を付けてよい`code`のみ） | `code`のクラスで決まる |

`IvError`（`engine`）・`PyErr`（`pyo3`）はどちらもこのクレート外定義の型のためorphan ruleに
より`impl From`は書けず、関数として実装し`.map_err(iv_error_to_pyerr)?`で変換する
（`ErrorInfo::report()`の`code`・`params`から例外を作る）。

### 3.9 C統計量（difference-in-Hansen、`engine::iv::gmm::compute_c_statistic`）

定義: 同じ構造方程式（`X = [x_exog, x_endog]`）を、検定するモーメント条件`B`を含む操作変数`Z_full = [x_exog, B₁, instruments]`と、
含まない`Z_c`で推定し、Hansen Jの差`C = J_e − J_c`を`χ²(|B|)`で検定する。`B₁`は外生性を検定する`x_endog`の一部（自分自身を
操作変数に加える）、`B₂`は直交性を検定する除外操作変数の一部（`Z_c`から外す）で、同時に指定してよい（`Z_c = [x_exog, instruments \ B₂]`）。
手順はHayashi (2000) pp. 218-221, 232-234、Baum-Schaffer-Stillman (2003) 4.4節、linearmodelsの`IVGMMResults.c_stat`と同じ:

1. `Z_full`で2段階GMM。1段階目の重みは`(Z_full'Z_full)⁻¹`、2段階目は1段階目の残差から作った`S_e`の逆行列。このJが`J_e`。
2. `S_e`のうち`Z_c`に当たる行・列の部分行列`S_c`を取り、`S_c⁻¹`を重みに`Z_c`で推定したJが`J_c`（**`S_e⁻¹`の部分行列ではない**）。
3. 共通の`S`から作るので`C ≥ 0`（丸めで負になる分は0に丸める）。`Z_c`が丁度識別なら`J_c = 0`で`C = J_e`。

判断:

- **`gmm_type`・`gmm_max_iter`・`cov_type`に依存せず、重みの種類だけを引き継ぐ**（常に2段階）。`one_step`の結果でも、`gmm_weight_type`と同じ設定の2段階の統計量になる。
  linearmodelsも元のモデルの方式に関係なく、同じ重みの種類で2段階（既定）で推定する。
- **2SLSには`weight_type_for_cov_type`で重みを決める**: `Classical`→`Classical`（差のSargan）、`Hc0`〜`Hc3`→`Robust`（`S`にHC1・HC2・HC3の補正は無い）、`Hac`・`Cluster`は同じ。
  2SLSの`overid_statistic`は`cov_type`に追従する（3.5節）。C統計量の重みの決め方（ここ）と、過剰識別検定の
  重みの決め方（`two_sls/overid.rs`）は同じ対応（`Hc0`〜`Hc3`→素のロバスト）。
- **クラスターは`G < l_full`（`Z_full`の列数）を構造的な特異として未定義**にする（`S_e`のランクは`G`以下。`Z_full`は常に過剰識別）。linearmodelsも、クラスター数が足りないと無効な統計量（`InvalidTestStatistic`）を返す（`G=6`・`l_full=7`で確認）。
  検定する変数が増えるほど`l_full`が増えるので、`fit()`が通るクラスター数でも未定義になりうる。
  `gmm_type="cue"`のC統計量は`G == l_full`も未定義にする（`J_e`が係数に依らず`G`になる。3.1節と同じ退化）。
  `Z_c`は`Z_full`より列が少ないので追加の検査は要らない。
- **定義できないときはエラー**: `C_STATISTIC_UNDEFINED`（`ComputationError`。操作変数の共線・初期推定の完全フィット・`S_e`のランク落ち）と、`C_STATISTIC_NOTHING_TO_TEST`（`ValidationError`）。
  外した後の除外操作変数が内生変数より少ないときは`C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS`（`ValidationError`。既存の`INSUFFICIENT_INSTRUMENTS`は文面と`hint`が「操作変数を足す」で、検定する操作変数を減らす案内にならない）。`target`の添字の誤りは`INTERNAL_ERROR`（呼び出し側の責務）。
- `Z_c`が丁度識別なら`J_c`は厳密に0を返す（推定しない）。
- **定数項なしの`Classical`はlinearmodelsと一致しない**: linearmodelsは`Classical`の`σ̂²`を残差を中心化して作るが、ここでは`fit()`のHansen Jと同じく中心化しない。定数項があれば残差の平均が0で一致する。`Robust`・`Hac`・`Cluster`は定数項なしでも一致する（`robust`・`hac`をテストで固定）。
- `S`は`n`で割らない生の和、Jも`n`で割らない（3.5節）。重み行列の構築は`shared/gmm_weight.rs`の`moment_covariance`で、`gmm_iterate`と共有する。

検証: 内生性の検定はlinearmodels 7.1の`c_stat`（`1e-14`台で一致するnumpy版を介して、`engine/src/iv/gmm/c_statistic/tests/reference.rs`に値を固定）、
操作変数の直交性はlinearmodelsに無いので、同じnumpy版の値（`IVGMM`の`weight_matrix`・`estimate_parameters`・`_j_statistic`を部品にした別の計算と`1e-13`で一致を確認）。
恒等式（`C = J_e − J_c`、丁度識別で`C = J_e`、`J_e`が`GmmEstimator`のHansen Jと一致）と、操作変数・被説明変数のスケール、行の並べ替えへの不変性もテストする。

#### 3.9.1 Python公開（`IVResults.c_stat`）

`IVResults.c_stat(*, variables=None, instruments=None)`。弱操作変数診断（3.4.4節）と同じく、`fit()`では計算しない事後診断のメソッドで、`source_data`・`options`から`build_iv_input`で入力を作り直して
`compute_c_statistic`を呼ぶ（2SLSでも1段階GMMでも2段階GMMでも同じ）。判断:

- **戻り値は`CStatisticResult(DiagnosticResult)`**: 統計量・p値・自由度・分布を持つ検定なので、ルートCLAUDE.md 2章の「検定は`DiagnosticResult`の継承型」に沿う。継承型に、検定した変数名（`x_endog`の順）・操作変数名（`instruments`の順）・2つのJ統計量を足す。`distribution`は`"chi2"`、`df_denom`は`None`。
- **重みの決め方**: `estimator="gmm"`で`gmm_type`が`two_step`・`iterated`なら`gmm_weight_type`（`cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`を含む）、2SLSと`gmm_type="one_step"`（重み行列を持たない）は`cov_type`の系統（`weight_type_for_cov_type`）。1段階GMMは点推定が2SLSと同じなので2SLSと同じ扱いにした。`two_step`・`iterated`の`c_stat`は`cov_type`を使わないので、入力の組み立てで`cov_type`の列（`cluster`・`hac_time`）を抽出しない（n=1,000,000で時間が1〜2割減り、`cov_type`だけがクラスターのときはピークRSSも下がる）。2SLSと1段階GMMは`cov_type`から重みを作るので抽出する。
  `gmm_type`・`gmm_max_iter`・`gmm_tol`・（GMMの）`cov_type`には依存しない。
- **名前はPython側で位置にする**: `variables`は`x_endog`、`instruments`は除外操作変数の名前。空の一覧は`ROLE_EMPTY`、重複は`ROLE_DUPLICATE_COLUMN`、モデルに無い名前は`C_STATISTIC_UNKNOWN_VARIABLE`（`ColumnNotFound`は`hint`が`data`の列の綴りを指し、役割の名前としては合わないので別コード）、
  両方とも指定が無い場合・外した後の操作変数が足りない場合・`S_e`が特異な場合は、engineの`C_STATISTIC_NOTHING_TO_TEST`・`C_STATISTIC_TOO_MANY_TESTED_INSTRUMENTS`・`C_STATISTIC_UNDEFINED`。型の誤りは`TypeError`。
- **検証**: 内生変数の外生性はlinearmodelsの`IVGMMResults.c_stat`とライブで照合（フィクスチャJSONは作らない。3.4.4節のCD・KP・有効Fと同じ）。除外操作変数の直交性と同時の検定は、linearmodelsに無いので`benchmark/iv/references/c_statistic_oracle.py`（numpyの独立実装）と照合し、
  オラクル自体を`tests/iv/test_c_statistic_oracle.py`でlinearmodelsの`c_stat`と`IVGMM`の部品（`weight_matrix`・`estimate_parameters`・`_j_statistic`）に照合する。Rには該当する実装が無い（`momentfit`・`ivreg`・`AER`・`plm`にC統計量は無い）。
  Rのクロスチェックは、`benchmark/iv/references/run_momentfit_c_stat.R`が`momentfit`の部品（モーメント共分散`S`・GMM推定・Hansen J）で出し、「`S`の部分行列を重みにする」「Jの差を取る」手順はスクリプトが組む。
  独立性は部品の範囲（HAC・クラスターの`S`、推定、Jを本実装・numpyと別実装で確認）で、手順そのものの正しさはlinearmodelsとの照合が担保する（`gmm`パッケージは1段階目の重みが単位行列で、既存のGMMクロスチェックでも不採用）。
  `tests/iv/test_iv_c_statistic_crosscheck.py`が`iv_c_statistic_crosscheck.json`（生成は`generate_iv_c_statistic_crosscheck_fixtures.py`、検定の定義は`benchmark/iv/constants.py`の`C_STAT_*`）と照合する。
  対象は全`NUMERIC_SCENARIOS`（外生性・除外操作変数`z2`の直交性）、複数内生変数（`MULTI_ENDOG_SCENARIOS`、外生性・同時・直交性）、切片なし、`card`で、重みはclassical/robust/hac/cluster。
  `momentfit`の設定は`run_momentfit.R`と同じ（HACの`bw`はラグ数+1・`adjust=FALSE`、クラスターは`cadjust=FALSE`、HAC/クラスターの重みは`vcov()`から作って明示的に渡す、classicalの`S`は非中心化の`σ̂²`を自前で組む）。
  実測の最大相対差はlinearmodels等との照合で合成データ約1e-12以下・`card`で8.2e-12（許容は1e-10）、Rとの照合で合成データ1e-12以下・`card`で1.0e-11（許容は1e-10）。2SLSは対応する重みの`IVGMM`で照合する。

### 3.10 engine_pybind: 構成・報告順・結果の組み立て

- **構成**: `IVOptions`/`IVResult`/`build_iv_input`/`fit`は`engine_pybind/src/iv/common/`に責務ごとのファイル（`options`・`option_values`・
  `gmm_setup`・`input`・`result`・`fit`・`error`・`diagnostics`）で置き、2SLS/GMMの手法ごとには分けない（`fit_iv`が`estimator`で
  振り分けるので、系統内で共有するロジックとして`common`に置く）。`cov_type`の値は`linear::common::parse_cov_kind`、列は
  `resolve_cov_type`でOLS/WLSと型・文面を揃える。組合せの検査はGMMのオプションを持つので自前の`check_iv_options`。
- **報告順**: DataFrameを見ない検査（`parse_iv_option_values`: `estimator`→`cov_type`→`gmm_type`→`gmm_weight_type`の値。
  `check_iv_options`: 使われないオプション→必須の`hac_time`・`cluster`の欠落（`cov_type`が先、`gmm_weight_type`が後））→役割（`x_endog`・
  `instruments`が空でない→役割間の重複→役割内の重複→`"const"`の衝突）→`y`/`x_exog`/`x_endog`/`instruments`の列→オプションの列
  （`cov_type`は`resolve_cov_type`、GMMの重みは`resolve_gmm_setup`）。重みの列も`build_iv_input`で抽出し、`BuiltIvInput`の
  `plan`（`IvPlan`）で`fit`に渡す。`gmm_type`・`gmm_weight_type`の未知の値は、使われるかによらず値の検査で報告する。
  `gmm_max_iter`は`i64`のままengineに渡し、負値も含めた範囲と`gmm_tol`はengineが`confidence_level`の次に検査する。
  `tests/cross_method/test_validation_order.py`が固定する。`fit_frame`は、構造方程式の検査（`validate_iv_fit_inputs`）を
  `compute_first_stage`より前に呼ぶ（1.1節）。
- **GMMの重みの列**: `gmm_weight_type="hac"`も`hac_time`が必須（`require_hac_time`。文面は要求している設定名を示す）。
  `cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`は`cov_type`と共用し、`IVOptions`に別フィールドを足さない（`cov_type`と重みで別の
  クラスター列が要るニーズが出たら別フィールドを検討する）。`resolve_weight_type`は`WeightType`を組み立てるので
  `resolve_cov_type`とは独立の実装。
- **結果の組み立て**: `fit.rs`の`build_result`が一度だけ行う。2SLSとGMMで同じ値は`IvEstimate`から、推定量ごとに違う値
  （収束・反復、GMMの設定、Waldの分布、過剰識別検定、Wu-Hausman）は`EstimatorSpecific`（`Default`なしで全フィールド必須）
  から詰める。`IVResult`にフィールドを足すときはどちらに足すかを選び、両分岐の書き漏れはコンパイラが検出する。正規形の
  文字列（`cov_type`・`estimator`・`gmm_type`・`gmm_weight_type`）は`name()`から作り、小文字化し直さない。
- **`first_stage()`**: 第一段階の`OlsEstimator`は`compute_first_stage_with`で`ols_estimator_to_result`により`OLSResult`へ変えて
  すぐ手放し、`first_stage()`は複製して返す（推定量そのものは保持しない）。各結果には`fit`が
  `retain_source`で、`IVResult`と同じ元のDataFrameへの参照を付ける（`augment()`と事後診断のため。コピーしない）。2SLSの第一段階の二重計算（3.7節）を
  なくすなら`TwoSlsEstimator`に第一段階の結果を外から渡す`fit`の変種を足す案があるが、着手前に確認する。GMMの
  Wu-Hausmanには、この第一段階の`OLSResult`の残差を借用で渡す（3.6節）。
- **内生変数名をキーにする`dict`は`x_endog`の順**: `first_stage()`は`x_endog`の順の`Vec`から、
  `weak_instrument_f_statistics`は保持する`HashMap`を`x_endog`の順に読んで（`dict_in_x_endog_order`）
  組み立てる。`HashMap`をそのまま返すと順序が実行ごとに変わる。バインディングが順序を決めるので、
  Python側のラッパーは並べ替えない。FEIVも同じ関数を使う。

### 3.11 重み付き2SLS（`IVOptions.weight`）

2SLSとk-class（LIMLを含む）がanalytic weightの列`weight`を受け取る（GMM・FE・RE・FEIVは未対応）。判断:

- **表現は`IvInput`の構築時の`sqrt(w)`倍**（`IvInput::from_columns_weighted`）。`y`・`x_exog`（自動追加の定数項列を含む）・`x_endog`・
  `instruments`の各行に`sqrt(w_i)`を掛け、`sqrt_weights()`を保持する。2SLSの点推定・共分散・Wald・Sargan・過剰識別のGMM再推定・部分F・
  Cragg-Donald・Kleibergen-Paap・有効Fは、スケール後の行列にそのまま当てるので無変更で重み付きになる（WLSが`OlsEstimator`を無変更で
  再利用するのと同じ。`docs/spec/wls-spec.md`3.1節）。重みが全て1なら重みなしと同じコードパスで数値が一致する。
- **切片列を作り直す箇所が罠**: 第一段階とWu-Hausmanの拡張回帰は、`has_intercept`に従って`OlsInput`に切片列を作らせる。スケール済みの列に
  通常の`from_column_slices`を使うと切片が`1`のままになり、重みが静かに誤る。`ols_input_from_iv_columns`（`OlsInput::from_scaled_column_slices`）が
  切片列を`sqrt(w)`にし、`SST`は元の`y`の重み付き平均で中心化した値をスケール後の`ỹ`から`Σ(ỹ-ȳ_w√w)²`で求める（元の`y`は持たない）。
- **残差は元の尺度で公開し、内部はスケール後**: `TwoSlsEstimator::residuals`は`ε̃/√w`。共分散・Wald・過剰識別は`ε̃`で計算し終えてから変換する
  （元の行列を二重に持たないためで、重みが1なら値は変わらない。WLSは元の列から再計算するが、IVは割り算で十分）。`R²`・調整済み`R²`・
  完全フィットの判定・定数`y`の判定（`original_y`）も重み付き`SST`・元の尺度で行う。
- **正規化しない**: 係数・標準誤差・Wald・Sargan・Hansen J・第一段階の統計量・CD・KPは重みの定数倍で不変（検査は相対閾値）。
  `ssr`などの絶対尺度に依る内部量と、WLSと同じ`log_likelihood`のヤコビアン補正だけが尺度に依るが、IVの公開値には出ない。
- **`first_stage()`は重みありなら`WLSResults`**: 第一段階は同じ重みのWLS回帰。`weighted_fit_from_scaled`（`linear/wls/statistics.rs`）が
  元の尺度の当てはめ値・残差と、重み付きの`R²`・対数尤度・AIC・BICをスケール後の推定量から得て、`engine_pybind`が`WLSResult`にする
  （`FirstStageResult`が`OLSResult`か`WLSResult`を持つ。`WLSResult.source_data`は`OLSResult`と同じく`Option`で、第一段階の結果は構築時だけ`None`。`fit`が`retain_source`で`IVResult`と同じDataFrameへの参照を付ける）。
  型ヒントは`dict[str, OLSResults | WLSResults]`で、共通基底クラスは作らない（結果の型をまたぐ共通性は別に決める）。
- **検証**: `weight`は有限・厳密に正（`WEIGHT_NOT_POSITIVE`・NaNは`COLUMN_NON_FINITE`）、`y`と同じ列は`ROLE_COLUMN_OVERLAP`、`x_exog`・`x_endog`・
  `instruments`に含めるのは可。`estimator="gmm"`と併用すると`OPTION_UNUSED`（`check_iv_options`。GMMの`gmm_weight_type`の重み行列とは別物）。
  engineも`validate_iv_fit_inputs`でGMMへの重みありの入力を弾く（`INTERNAL_ERROR`）。
- **`c_stat()`は重みありの結果で`C_STATISTIC_WEIGHT_NOT_SUPPORTED`**: 重み行列が重み付きデータで未定義（重み付きGMMの機能）。引数の検査の後、再推定の前に弾く。
  事後診断（`cragg_donald()`等）は`IVOptions.data_columns()`に`weight`が入るので、`Rebuilt`が`fit()`と同じ重みの`IvInput`を作り直す。
- **テスト**: `tests/iv/test_iv_weighted_crosscheck.py`（linearmodels `IV2SLS(weights=)`と`ivreg2r::ivreg2(weights=)`。
  フィクスチャ`iv_weighted_crosscheck.json`は広い重み・整数の重み・60群の集計データ×内生変数1個・2個×設定9通り
  （classical・hc0・hc1・cluster（重みがクラスター内で変動／一定）・hac、切片なしのclassical・hc0・hc1）。係数・標準誤差・共分散行列・
  t値・p値・信頼区間・R²・調整済みR²・全体F・Sargan/Hansen J・Wu-Hausman・部分F・CD・KP rk LM・rk Wald F。linearmodelsのrobustのLMはhc0、Fはhc1に対応するので、もう一方では比べない）、`tests/iv/test_iv_weighted.py`（重み1の一致・定数倍の不変・手で`sqrt(w)`倍したデータとの一致（事後診断を含む）・
  元の尺度の残差・第一段階がWLSと一致（全体Fを含む）・極端な定数倍と重みの幅・null/inf/文字列の重み・最小標本・pickle・検証）、engineの`two_sls/fit/tests/weighted.rs`（切片列を`1.0`に戻す変異で落ちることを確認済み）と`proptests.rs`（定数倍・並べ替えの不変、整数の重み＝行の複製。操作変数を`sqrt(w)`倍しない変異で失敗することを確認済み）。
  参照が無い: 有効F・MOP・Stock-Yogoの臨界値（linearmodelsに有効Fは無く、臨界値は重みに依らない）。KP rk Wald Fはlinearmodelsだけが参照（`ivreg2r`はrobustでもCDを返す）。linearmodelsのWooldridge回帰ベース検定はχ²形式で、
  本実装のF形式（内生変数の数で割った値）と比べるときに自由度を掛ける。

### 3.12 LIML・k-class（`estimator="liml"`・`"kclass"`）

定義式は`docs/methods/iv.md`「`"liml"` and `"kclass"`: the k-class」。ここは実装上の判断と理由。

- **`IV`の`estimator`の値にする**（別のクラスにしない）: モデルの指定・結果の型・第一段階が2SLSと同じで、
  2SLSはκ=1のk-class。`"liml"`には`kappa`を持たせず`"kclass"`と分ける（指定すると中身がLIMLでなくなるため）。
- **値の範囲**: `kappa`は有限で0以上（0がOLS。負のκに標準的な意味は無い）、`fuller_alpha`は有限の正の値。
  検査はengine（`KClassSpec::validate`）で、`confidence_level`の次・識別の前。`kappa`の欠落（`KAPPA_REQUIRED`）は
  データを読まないバインディングが弾く。
- **Fullerで`κ`が負になる`alpha`はエラー**（`FULLER_ALPHA_TOO_LARGE_FOR_DATA`。`alpha > κ_LIML(n − l)`）: 指定の`κ`が0以上で
  あることと揃える。受け付けると推定値がOLSを越えて動き、標準誤差が`alpha`とともに0に近づく結果をエラーなしで返す。
  `κ_LIML`が要るので`ComputationError`。上限ちょうどは受け付け、`κ`の丸め誤差は0に丸める。
- **構成**: `engine/src/iv/k_class/`の`KClassEstimator`。2SLSは委譲せず独立のまま。第一段階の列の取り出し・`X̂`・
  総平方和・残差の尺度の変換は`iv/common/second_stage.rs`、共分散のmeatは`two_sls`の`covariance_stage`、
  過剰識別検定は`two_sls`の`overid_test`を共有する。
- **κ_LIML**は固有値を直接求めず、`D = M_X1 W − M_Z W`と`M_X1 W = QR`から`ν = σ_min(D R⁻¹)²`、
  `κ = 1/(1 − ν)`にする（1に近いときの桁落ちが無い）。丁度識別は計算せず`1`（2SLSと厳密に一致させる）。
- **分解するのは`M_X1 W`で、`M_Z W`ではない**: 内生変数と操作変数の間に厳密な一次関係があるデータ
  （`card`で`exper = age − educ − 6`、`age`を操作変数にする等）は`M_Z W`が特異になる。2SLSも古典的な重みの
  CUEも推定でき、LIMLの最小値も定義できるので、エラーにしない。同じ理由で、観測数の条件は2SLSと同じ
  （`n > l`。`M_Z W`の階数が足りなくてもよい）。linearmodelsの`IVLIML`は`M_Z W`が特異だと失敗するので、
  この場合の参照値は無く、古典的な重みのCUE・最小の根であることの確認（engine）で照合する。自由度1の
  参照値も同じ理由で、κを指定するケースだけが持つ。
- **直交座標**: `X̂ = QR`、`H̃ = I − (κ−1)R⁻ᵀV'VR⁻¹`で`H = R'H̃R`を作らずに解く。`H̃`が正定値でなければ、
  指定の`κ > 1`は`KAPPA_TOO_LARGE_FOR_DATA`、それ以外は`MATRIX_NEAR_SINGULAR`（`K_CLASS_MOMENT`）。
  `V = M_Z X`は外生変数の列が0なので作らず、第一段階の残差から`V'V`・`V'y`を求める。
- **κ_LIMLが解けないときの完全フィット**: `y`の平均が大きい等で`[y, x_endog]`の残差の列が丸め誤差の分だけ独立になると、
  完全フィットでも条件数の判定に落ちる。失敗したときだけ`y`の当てはまりを調べ、丸め誤差の範囲なら他の推定量と同じ
  `PERFECT_FIT`にする。`y`の残差がそれより大きく条件数だけが上限を超える帯は、2SLSは推定できLIMLは`K_CLASS_MOMENT`になる。
- **推論**: t・F分布（2SLSと同じ）。classicalは`s² H⁻¹`、それ以外は`H⁻¹ (meat) H⁻¹`で、meatは2SLSと同じ
  （スコアは`X̂ = P_Z X`と推定量の構造残差、HC2・HC3のレバレッジは`X̂`の射影の対角）。
  `covariance_stage`に直交座標の`Q`を渡せばこの定義になる（`xtx_inv`に`H⁻¹`を渡すとレバレッジが`x̂'H⁻¹x̂`になる）。
- **robust系の適用範囲**: `X̂`をスコアに使う形は`√n(κ−1) → 0`のとき（LIML・Fuller・2SLS）に妥当で、固定した
  κには理論の裏付けが無い（`κ=0`はOLSのロバスト標準誤差に一致しない）。公開ページに定義式・前提・この挙動を書く。
  `kclass`だけスコアを`(I−κM_Z)X`にする案（`κ=0`でOLSに一致）は採らなかった: `kclass`のrobust分散を外部の
  参照と照合できなくなり、`kappa=κ_LIML`と`"liml"`の標準誤差が一致しなくなる。
- **過剰識別検定**: `"liml"`（Fuller含む）は2SLSと同じ定義を推定量の構造残差に当てはめる（classicalはSargan、
  それ以外はその残差から重みを作るHansen J。linearmodelsの`sargan`・`wooldridge_overid`、ivreg2rと一致）。
  `"kclass"`は任意のκでχ²になる根拠が無いので`None`。
- **Wu-Hausman・第一段階・部分F・Kleibergen-Paap・`c_stat()`**は推定量に依らないので2SLSと同じ。
- **`cragg_donald()`・`effective_f()`の臨界値は`None`**（統計量は返す）: いまの表は2SLSの偏り用で、LIML・Fullerには
  別の表がある。`EffectiveFResult.simplified_critical_values`もこのため`None`になりうる。
- **重み**: 2SLSと同じ`sqrt(w)`倍。Fullerの`n − l`の`n`は観測数（重みの和ではない）。
- **検証**: 主はlinearmodels `IVLIML`、独立実装はR `ivreg2r`（`method="liml"`・`fuller`・`kclass`。複数の内生変数も扱う）。
  ケースと推定量の設定は`benchmark/iv/k_class_cases.py`。HC2・HC3は参照が無いので、engineの手計算・numpyの独立計算・
  `kappa=1`での2SLSとの一致で確かめる（`tests/iv/test_iv_k_class.py`）。cluster・hacの過剰識別検定の参照は
  ivreg2rだけ。
- **未対応**: 固定効果つきIV（`FEIV`）、Stock-YogoのLIML・Fullerの表、有効FのLIML臨界値、多数操作変数に頑健な
  推定量・標準誤差。

## 4. テスト

- **第一段階の結果が元のデータを保持すること**: `tests/iv/test_iv_first_stage.py`の後半が、`augment()`と事後診断6種を、
  同じ列を`OLS`に直接渡した結果と比べる（推定量・`cov_type`（`cluster`・`hac`の列を含む）・切片の有無・シナリオ別。
  診断は`cov_type`に依らないので`OLS`には渡さない）。重みありの`WLSResults`は`tests/iv/test_iv_weighted.py`で`WLS`の直接の
  `augment()`と比べる。pickle・`copy`は`tests/cross_method/test_pickle.py`（往復後の診断、DataFrameが1回だけ入ること、
  `IVResults`との同一性）。結果の`source_data`が`None`の状態は`retain_source`の付け忘れでしか起きず、Pythonから構成できない
  ので`INTERNAL_ERROR`の経路は直接テストしない（付け忘れは上のテストが落ちる）。
- **Python主リファレンス**: `linearmodels`（`IV2SLS`＝2SLS、`IVGMM`＝GMM）。
- **Rクロスチェック（2SLS）**: `ivreg`。`classical`/`hc0`〜`hc3`/
  `cluster`/`hac`の`vcov`を`coeftest()`経由でそのまま使える。`summary(model,
  diagnostics=TRUE)`は`vcov.`に行列を渡すと常にclassical（iid）vcovにフォールバックする
  仕様のため、`weak_instrument_f_statistics`（設計自体が常にclassical）と、classicalの
  `overid_statistic`（Sargan）はcov_typeによらず一律クロスチェックできる。`cov_type`が
  classical以外の`overid_statistic`はivregに対応する検定が無いので、`momentfit`の2段階GMMの
  Hansen J（同じ重みの種類）と比べる（`generate_iv_crosscheck_fixtures.py`の`_run_ivreg`。
  `ivreg`の`summary`のSarganは`cov_type`に追従しない）。主リファレンスの`IVGMM`も同じ量
  （`benchmark/iv/references/linearmodels_ref.py`の`_overid_for_cov_type`）。`wu_hausman_statistic`/`wu_hausman_p_value`も
  `summary(diagnostics=TRUE, vcov.=<関数>)`でcov_type別のロバスト共分散を診断表に反映できるため、
  全cov_typeでクロスチェックする（`benchmark/iv/references/run_ivreg.R`参照）。ただしclusterの
  p値のみ、`ivreg`のWald検定がF分布の分母自由度にクラスター数を反映しないため一致しない。
  統計量はそのまま比較し、p値は`ivreg`の統計量とF(`n_endog`, `G-1`)から再計算して本実装と比較する
  （`tests/iv/test_iv_crosscheck.py`の`_check_result`の`n_clusters`）。
- **Rクロスチェック（GMM）**: `ivreg`はGMM非対応のため、R `momentfit`（1.0-1、`gmm`パッケージの
  後継）を使う（`benchmark/iv/references/run_momentfit.R`、フィクスチャ
  `iv_gmm_crosscheck.json`、テスト`tests/iv/test_iv_gmm_crosscheck.py`）。`gmm`パッケージは
  1段階目の重みが単位行列で固定され、linearmodels・本実装の`(Z'Z)⁻¹`と揃えられないため
  採用しない。`iv_gmm.json`（linearmodels）と同じ構成（`NUMERIC_SCENARIOS`×classical重み×
  cov_type、baselineの他の重み・重みと共分散の組み合わせ、過剰識別の棄却シナリオ（`invalid_instrument`）の
  robust重み、複数内生変数（`MULTI_ENDOG_SCENARIOS`、classical以外の重みは`MULTI_ENDOG_OTHER_WEIGHT_TYPES`）、
  Wooldridge `card`）を、
  係数・標準誤差・z値・p値・信頼区間・`n_obs`/`df_resid`・ロバストWald・Hansen Jで照合する。
  **対象外**: hc2/hc3（linearmodels・momentfitとも非対応で、GMMのHC2/HC3は外部参照なし）、
  反復GMM・1段階GMM（フィクスチャがclassical重みのみで、反復しても2SLSと同じ結果になる。
  収束判定も実装ごとに異なる）、弱操作変数F・R²（2SLSのivregクロスチェックと重複、
  momentfitは出さない）。
  - **momentfitを揃えるための設定と、揃えないと一致しない原因**（`run_momentfit.R`のヘッダ
    コメントが実装の正本。実測で確定し、全ケース相対誤差1e-10以下で一致）:

    | 現象 | 原因 | Rスクリプトでの対処 |
    |---|---|---|
    | HAC・クラスター重みで係数が合わない（HACで約1e-2） | momentfit 1.0のバグ（1.0-1で修正。NEWSに記載）。`evalWeights`はHAC・クラスターで`chol(pivot=TRUE)`の因子を保持するが、`quadra`が`attr(w@w, "pivot")`でなく`attr(w, "pivot")`を見ていたためピボットが失われた（qr型のiid・MDSは`w@w$pivot`を使うため影響しなかった） | 1.0-1以上を使い（`.devcontainer/Dockerfile`でピン留め）、iid・MDSと同じく重みの作成をmomentfitに任せる |
    | 頑健な重みで係数が約1e-6ずれる | 既定の`initW = "ident"`（1段階目が単位行列）、`centeredVcov = TRUE`（モーメントを中心化） | `initW = "tsls"`、`centeredVcov = FALSE` |
    | Hansen Jが約0.2%ずれる | `specTest`の既定は最終推定値の残差で重みを作り直す。linearmodels・本実装は推定に使った重みを使う | `specTest(fit, wObj = <推定時の重み>)` |
    | HAC重みのカーネルが合わない | momentfitの`bw`はBartlettの分母で`bw = ラグ数 + 1`。既定は`prewhite = 1`、QSカーネル、`adjust = TRUE`（Sを`n/(n-q)`倍。係数は不変だがJが変わる） | `kernel = "Bartlett"`、`bw = lag + 1`、`prewhite = FALSE`、`adjust = FALSE` |
    | classical共分散の標準誤差が約0.3%ずれる | momentfitの`iid`は`σ̂² = sd(e)²`（中心化して`n-1`で割る）、本実装・linearmodelsは中心化した残差二乗和を`n-k`で割る（`debiased=True`） | 一般サンドイッチ（`sandwich = TRUE`、meatを`iid`モデルで計算）の標準誤差に`√((n-1)/(n-k))`を掛ける |
    | cluster共分散の標準誤差が約5.6%ずれる | linearmodelsの補正は`G/(G-1)·(n-1)/(n-k)`（Stata流）、momentfitは`G/(G-1)`のみ | `cadjust = TRUE`に加え`√((n-1)/(n-k))`を掛ける |
    | hc1・hac共分散 | 差なし | hc1は`df.adj = TRUE`、hacは`adjust = FALSE`（同じ帯域幅） |

    補正係数はスクリプト内のスカラー手計算で、独立検証として効くのは重み行列・ブレッド・
    ミート行列本体（momentfitの計算）。z値・p値・信頼区間・ロバストWaldは係数・標準誤差・
    共分散行列からの計算（momentfitがネイティブに出す統計量ではない）。
  - 許容誤差は`tests/support/_tolerances_iv.py`の`iv_gmm_crosscheck`（rtol 1e-8、atol 1e-8）。
- **許容誤差**: 相対誤差1e-8＋絶対誤差フロア1e-10（`tests/support/_tolerances_iv.py`の`iv_reference`）を
  基本。`classical`/`hc0`〜`hc1`/`cluster`/`hac`は
  `linearmodels`と(`cov_type`, `debiased`)の対応（`classical`↔(`unadjusted`,
  `debiased=True`)、`hc0`↔(`robust`, `debiased=False`)、`hc1`↔(`robust`,
  `debiased=True`)、`cluster`↔(`clustered`, `debiased=True`)、`hac`↔(`kernel`(bartlett),
  `debiased=False`)）で`params`/`std_errors`が実質機械精度（実測1e-10以下）で一致する。`hc2`/
  `hc3`は`linearmodels`では検証できない（`linearmodels.iv.covariance`にhc2/hc3相当が
  無い）ため、R `ivreg`+`sandwich::vcovHC(type="HC2"/"HC3")`で検証する。`f_p_value`は
  浮動小数点アンダーフローに近い極小値（1e-9〜1e-12オーダー）のケースで相対誤差比較が
  意味を持たないため絶対誤差フローを使う。
- **実データセット**: Wooldridge `card`（Card 1995、大学近接操作変数`nearc2`/`nearc4`に
  よる教育の収益率推定`lwage ~ CARD_X_EXOG + educ`）。`test_iv_reference.py`
  （linearmodels）・`test_iv_crosscheck.py`（ivreg）の両方で全`cov_type`をクロス
  チェックする。GMMも同じ`card`で、`test_iv_gmm_reference.py`（linearmodels、classical重み×
  全cov_type＋robust/hac重み×classical共分散）・`test_iv_gmm_crosscheck.py`（momentfit）の
  両方を照合する（クラスターは居住地域の列でのcluster共分散（classical重み）だけで、
  cluster重みは含めない）。
- **HACのテストは`lags=None`（自動）・`lags=Some(正の値)`（Bartlettの重み付けループ本体）・`time_order`の3種をそろえる**:
  `lags=Some(0)`（HC0と一致する退化ケース）とエラーパスだけではループ本体が一度も通らず、`cargo llvm-cov`の%では
  気づきにくかった。2SLSは`two_sls/cov/tests/hac.rs`の`manual_hac_std_errors`（素朴な二重ループの独立計算）、GMMの重みは
  `gmm/fit/tests/weight_robust_hac.rs`。単純なgetter（`dep_var_name()`・`nobs()`・`k()`）も値のテストが読まずに
  未カバーになったので、`fit_succeeds_when_over_identified`でまとめて読む。
- **HACのParzen・QS**: ケースは`benchmark/iv/hac_kernel_cases.py`。カーネルの和は全推定量が共有するので、全バンド幅を
  持つのは2SLSと2段階GMMだけで、LIML・Fuller・k-class・1段階GMM・反復GMM・CUE・重みか共分散の片方だけがHACの組は、既定と指定の
  2つにする。主はlinearmodels（`IV2SLS`・`IVLIML`・`IVGMM`・`IVGMMCUE`）、クロスチェックはivreg2r（GMMの標準誤差は
  定義が違うので係数とHansen Jだけ）と`momentfit`（GMMの標準誤差・検定と`c_stat()`）。1段階GMMのHansen Jは
  Sargan統計量なので、linearmodelsは`IV2SLS`の`sargan`を参照にする。Kleibergen-Paapはlinearmodelsの`first_stage`、
  有効Fはnumpyのオラクルと比べる（`test_iv_hac_kernel_diagnostics.py`）。C統計量の直交性・同時の検定は
  `linearmodels_c_stat.py`とライブで比べる（`test_iv_c_statistic.py`）。
- **property-basedテスト**: 生成器・`IvCase`・`assert_approx_eq`は`common/proptest_support.rs`に一本化し、2SLSとGMMが
  共有する。`x_endog`は操作変数の正の重み付き和＋第一段階誤差で生成し、`prop_assume!(fit().is_ok())`を安全弁にする。
  丁度識別と過剰識別を生成器の引数で切り替える。2段階GMMの重みは`Z`の列の変換に追従するので、`Z`の列を定数倍する
  バグ注入は列順序の不変性では検出されない見込みで、注入は`X`側の列で行う（そうして失敗を確認した）。`n > 50`のときだけ
  発現する注入にすると、`n`が小さい固定値のテストでは出ずproptest（`n=40..=80`）だけが失敗することを確かめられる。
  注入で生成された`proptest-regressions/`はコミットしない。
- テストファイル: `tests/iv/test_iv_api.py`（成功パスの構造・API・オプション反映）/
  `test_iv_validation.py`（`ValidationError`/`ComputationError`パス）/
  `test_iv_reference.py`（linearmodels、2SLS）/ `test_iv_gmm_reference.py`（linearmodels、
  GMM）/ `test_iv_crosscheck.py`（R ivreg、2SLS）/ `test_iv_gmm_crosscheck.py`（R momentfit、GMM）。

## 5. 未実装・未対応

- 重み付きGMM（`weight`と`estimator="gmm"`、重みありの`c_stat()`）と、FE・RE・FEIVの重み
- 固定効果つきIVのLIML・k-class、Stock-YogoのLIML・Fullerの表、有効FのLIML臨界値（3.12節）
- Montiel Olea-Pflueger有効Fの複数内生変数への拡張（3.4.3節）
- Wu-Hausman検定の変数ごとのサブセット検定（現状は内生変数全体のジョイント検定のみ）

### 3.4.4 弱操作変数診断のPython公開

`IVResults.cragg_donald()`・`kleibergen_paap()`・`effective_f(*, alpha=0.05)`。`fit()`では計算しない事後診断のメソッドで、
結果が`fit()`に渡した`DataFrame`への参照（`source_data`）・列名・`IVOptions`の複製を保持し、呼び出し時に`build_iv_input`で
`IvInput`を作り直して`compute_*`を呼ぶ（2SLSでもGMMでも同じ）。判断:

- **事後診断のメソッドにする**: `alpha`・`cov_type`の選択が利用者のものになる、`fit()`の計算量（IVの性能比較）を増やさない、
  C統計量（`source_data`を保持して2回GMMを推定し直す）と同じ仕組みを共有できる。Sargan・Wu-Hausman（2SLSとGMM）・部分Fは`fit()`のプロパティ。
- **`cov_type`は`fit()`のものを使う**（メソッドの引数にしない）。`cluster`・`hac_bandwidth`・`hac_kernel`・`hac_time`の列も`fit()`のオプションから。
  CDは等分散で`cov_type`に依存しない。
- **戻り値は診断ごとの専用のfrozen dataclass**（`DiagnosticResult`を継承しない。CDと有効Fにp値が無いため）。臨界値は
  水準をキーにした`dict`（CD: バイアス表0.05/0.10/0.20/0.30・サイズ表0.10/0.15/0.20/0.25、有効F: `tau`0.05/0.10/0.20/0.30）で、
  表に無い組合せは`None`。KPはrk LM（統計量・自由度・p値）とrk Wald Fを独立に`Optional`で持つ。
- **定義できないときは`None`ではなくエラー**: エンジンの`compute_*`は`Result<_, IvError>`。理由は、入力を見るだけで分かるもの
  （`ALPHA_OUT_OF_RANGE`・`EFFECTIVE_F_ENDOGENOUS_COUNT`、`ValidationError`）と、行列の特異性（`WEAK_INSTRUMENT_STATISTIC_UNDEFINED`、
  `ComputationError`、文面は診断名のみを変える）。後者はエンジンの下位関数の`None`をまとめたもので、原因（共線・完全フィット・共分散のランク落ち）は
  文面の括弧内に列挙するだけで区別しない（識別不足・自由度・設定の誤りは`fit()`が先に弾くので、診断では事実上到達しない）。
  KPはLMとWald Fの両方が未定義のときだけエラー。
- 検証: CD・KPはlinearmodelsの`first_stage`（`cragg_donald_f`・`kleibergen_paap`・`kleibergen_paap_f`。`robust`のFは`hc1`、LMは`hc0`に対応）、
  有効Fは`benchmark/iv/references/mop_oracle.py`（`tests/iv/test_iv_weak_diagnostics.py`）。実測の最大相対差は1e-13。
- ivDiagとの照合（独立クロスチェック）: 内生変数1個・`hc1`/`cluster`の範囲で、`ivDiag()`の`F.standard`をCD、`F.robust`/`F.cluster`をKPのrk Wald F、`eff_F`（`prec=14`。`ivDiag()`は有効Fを4桁に丸める）を有効Fと比べる。
  ivDiagはrk LM・臨界値・複数の内生変数を返さない。フィクスチャは`iv_weak_diagnostics_crosscheck.json`（`generate_iv_weak_diagnostics_crosscheck_fixtures.py`、アダプタ`ivdiag_ref.py`・`run_ivdiag.R`）。
  実測の最大相対差はCD 2.1e-14・rk Wald F 2.3e-14・有効F 1.7e-12（実データ`card`。合成データは1e-13以下）。
