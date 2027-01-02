# RE 仕様書

RE（Swamy-Arora GLSによる変量効果パネル回帰）の確定済み仕様。`engine/src/panel/re.rs`（ファサード）・`engine/src/panel/re/`（共通基盤
は`engine/src/panel/common.rs`）・`engine_pybind/src/panel/re.rs`・
`python_package/econometricsmodels/panel/re.py`として実装済み。FE/RE共通の設計判断（`effects`の
引数設計、結果フィールドの共通コア、`cov_type`のサポート対象・デフォルト、内部実装の
共通化方針、リファレンス実装・テスト方針）は
[`panel-common.md`](./panel-common.md)を参照し、本ドキュメントには
RE固有の内容のみを記載する。FEとの共有範囲は[`fe-spec.md`](./fe-spec.md)も参照。

## 1. API引数

3層構成: `RE(data, y, x, effects, options=options).fit() -> REResults`（python_package）→
`fit_re(data, y, x, effects, options) -> REResult`（engine_pybind）→ `ReEstimator::fit`
（engine、準偏差変換したデータを`OlsEstimator`へ委譲）。

- `y: str`、`x: list[str]`はOLSと同じ。`effects: list[str]`は独立の必須引数（1〜2要素。1要素=1-way、2要素=2-way。
  `effects[0]`が個体、`effects[1]`が時点）。3要素以上は`EFFECTS_TOO_MANY`（`ValidationError`）。
  `REOptions`に`time`は無い（理由は`panel-common.md`1.1節）。REの`effects`の順序には意味がある
  （`sigma2_u`・`theta_entity`が`effects[0]`、`sigma2_lambda`・`theta_time`が`effects[1]`）。パネルの形によらず
  入れ替えてもモデルが対称（不均衡の対称平方根は一意）なので検証では検出できず、ドキュメントとテストで保証する。
- `REOptions`（`#[pyclass]`）:

  | フィールド | 型 | デフォルト | 説明 |
  |---|---|---|---|
  | `cov_type` | `str` | `"classical"` | `"classical"` / `"hc1"`〜`"hc3"` / `"cluster"` / `"dk"`（大小無視）。`"hc0"`は非対応 |
  | `confidence_level` | `float` | `0.95` | |
  | `dk_time` | `str \| None` | `None` | `cov_type="dk"`時のDK時点列（`FEOptions.dk_time`と同名・同じ意味。`"dk"`では必須で、`effects`の列は借用されない）。RE自身の準偏差変換には使わない。`"dk"`以外で指定すると`ValidationError` |
  | `cluster` | `str \| None` | `None` | クラスターのグループキー列名。`cov_type="cluster"`では必須（未指定は`CLUSTER_REQUIRED`。`effects`の列は借用しない。`panel-common.md`参照）。他の`cov_type`で指定すると`ValidationError` |
  | `dk_bandwidth` | `float \| None` | `None` | DK HACのバンド幅（`FEOptions.dk_bandwidth`と同じ。`fe-spec.md`3.3節）。省略時は自動計算。`cov_type="dk"`以外で指定すると`ValidationError` |
  | `dk_kernel` | `str \| None` | `None` | DK HACのカーネル（`FEOptions.dk_kernel`と同じ。`fe-spec.md`3.3節）。ハウスマン検定の補助回帰も同じカーネルを使う |
  | `variance_method` | `str` | `"swamy_arora"` | 分散成分の推定法: `"swamy_arora"`（既定、3.1節）/ `"wallace_hussain"` / `"amemiya"`（3.1.2節。`plm`の`random.method`の`swar`・`walhus`・`amemiya`）。大小無視。1-way・2-wayとも指定でき、末尾に置く（先頭5個の並びは`FEOptions`と同じ。引数はキーワード専用）。未知の値は`ValidationError` |
  | `tol` | `float \| None` | `None`（`1e-12`） | 不均衡の2-wayで、分散成分のwithin回帰が使う交互射影の打ち切り（`FEOptions.tol`と同じ意味・既定値・検査）。バランスと1-wayは閉形式で使わないが、値の範囲は常に検査する |
  | `max_iter` | `int` | `10000` | 交互射影の最大反復数（1〜10,000）。超えると`ABSORPTION_NOT_CONVERGED`（`stage`は`VARIANCE_COMPONENT_WITHIN_REGRESSION`）。`FEOptions.max_iter`と同じ |
  | `null_model` | `bool` | `False` | 説明変数の無いモデル。`x=[]`が必須で、`x=[]`にはこの指定が必須（下の「`x=[]`は`null_model=True`のときだけ受け付ける」） |

- **`variance_method`の名前と値**: `cov_type`と取り違えず、`plm`の`random.method`と同じ語を使う。値は省略しない
  小文字のスネークケース。1-way・2-wayの片方だけに付けると非対称になるため両方に付ける。
- **`effects`と`dk_time`は別物（`FEOptions`と同じ規約、`panel-common.md`1.1節）**: `effects`は
  RE構造（1-wayか2-wayか）を決める列で、`dk_time`はDriscoll-Kraay HAC（`cov_type="dk"`）専用の
  時点列。`cov_type="dk"`では`dk_time`が必須で、`effects`の列を借用しない（意図と違う列が
  選ばれても気づけないため）。2-wayでも`dk_time`は`effects[1]`と別の時間粒度を指定できる。
  エンジンでは`ReInput`の2つ目の次元が2-wayの時間次元、DKの時点列は`ReCovType::Dk { time }`（必須の
  `TimeKeys`）で別に渡す（FEの`FeCovType::Dk.time`と同じ）。`effects`の列は`y`・`x`と重複できず、
  `effects`内でも重複できない。
- **個体（2-wayは時点も）が1つだけの入力は全推定法で拒否する**（`EFFECT_GROUPS_TOO_FEW`）: その効果の分散は
  識別できない。Wallace-Hussain・Amemiyaはbetween回帰を持たず、バランスの形は分散0を、不均衡の2-wayの連立は
  丸め誤差だけの行を解いた値を返すので、推定法によらず分散成分の推定より前に検査する。singletonの検出より
  前に置くのは、(個体, 時点)が重複しない2-wayのパネルで水準が1つだと相手の次元の全ての群がsingletonになり、
  `SINGLETON_GROUP`の案内どおりに行を除くとデータが無くなるため。観測数不足（`INSUFFICIENT_OBSERVATIONS`）を
  流用しないのは、必要なのが観測の追加ではなく2つ目の水準で、説明変数の無いモデルでは列も減らせないため。
- **`x=[]`は`null_model=True`のときだけ受け付ける**: `x=[]`は分散成分と級内相関を推定するnullモデル
  （マルチレベル分析の"null model"）になる。指定なしで受け付けると、スクリプトで組み立てた`x`が意図せず
  空になったときに定数項だけの結果が黙って返り、`x=[]`を拒否する他の手法とも挙動が食い違うので、
  `REOptions.null_model`を明示させる。指定なしの`x=[]`は、指定の方法を`hint`で案内するために
  他の手法の`ROLE_EMPTY`ではなく`NULL_MODEL_REQUIRED`にする。指定ありで`x`が
  空でなければ`OPTION_UNUSED`（条件は`x=[]`）。名前を`icc`にしないのは、級内相関は説明変数があっても
  考えられる量（条件付き）で、`x`を空にする指定だと伝わらないため。engineの`ReInput`は`k = 0`を
  受け付ける（指定の検査はバインディングだけが持つ）。
- **1-way REも2-way REも不均衡パネルをサポートする**（重複した（個体, 時点）の行も受け付ける。FEの2-wayと同じ扱い）。
  2-wayは`covers_every_combination`（`n == N×T`で全組合せが1行ずつ）で分け、バランスは3つの重みの閉形式、
  それ以外は対称平方根による変換（3.2節）。検証の順序は、singleton検出（個体・時点）→水準の少ない方の次元の上限
  （3,000。`TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`、`ValidationError`）。上限は対称平方根が節点ごとに
  その次元の2乗の密行列を分解することに由来し、入力だけで決まるので重い交互射影より前に検査する。バランスと
  1-wayには課さない。
- **singletonエンティティの扱いがlinearmodelsより厳格**: REのσ_ε²推定は内部で1-way FE推定を
  呼び出しその残差分散を再利用する設計（3.4節）のため、`FeInput`と同じsingleton検証を
  継承し`T_i=1`のエンティティを含むデータは`PanelError::SingletonGroup`で失敗する。一方
  `linearmodels.RandomEffects`自身はsingletonエンティティを問題なく処理できる（該当行の
  entity-demean値が単に0になるだけで、REの数学的定義自体はsingletonを許容するため）。この
  相違は「σ_ε²の推定はFEのwithin回帰の残差分散をそのまま利用する」という設計の意図的な
  帰結であり、ベンチマーク/テストフィクスチャは全エンティティ`T_i>=2`を確保して作成する。
- between回帰は切片+傾き`K_b`個で`K_b+1`パラメータのため個体数`N > K_b+1`が必要（`N <=
  K_b+1`だと`EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS`。`K_b`は定数列と別名の列を落とした後の
  傾きの数で、落とす列が無ければ説明変数の数`k`。`linearmodels`自身も`N=k+1`ちょうど
  で`ZeroDivisionError`になることを実地確認済み）。
- 欠損値（null・NaN/無限大）は常にエラー（方針は[`docs/guide/validation.md`](../guide/validation.md)）。

## 2. 結果構造体

`REResult`（`#[pyclass]`）が公開する項目: `params` / `std_errors` / `test_stats`（**t検定**） /
`p_values` / `conf_lower` / `conf_upper` / `param_names`（`param_names[0]`は常に`"const"`） /
`residuals` / `dep_var_name` / `n_obs` / `df_resid` / `df_model` / `n_groups`（`dict[str, int]`、`effects`の列名→グループ数、`effects`の順） / `sigma2_eps` / `sigma2_u` / `sigma2_lambda`（2-wayのみ） / `theta_entity` / `theta_time`（2-wayのみ） / `cov_type` / `dk_bandwidth_used` / `dk_kernel_used` /
`f_statistic` / `f_p_value`（傾き係数が無ければ`None`） / `log_likelihood` / `aic` / `bic` / `r_squared_within` /
`r_squared_between` / `r_squared_overall` / `hausman_statistic` / `hausman_p_value` /
`hausman_df`。

- **`n_groups`**: `effects`の列名をキーにした`dict[str, int]`（FEと同じ定義、`fe-spec.md`「結果構造体」
  参照）。1-wayは1項目、2-wayは2項目（2つ目は時点の数）。`dk_time`は含まない。
- **`hausman_*`・`r_squared_*`は1-way・2-wayとも計算される**（3.6・3.7節）。`hausman_*`が`None`に
  なるのは、検定できる傾き係数が無いとき（1-wayは時間変化のある列が無い、2-wayは2-way within変換後に
  分散のある列が無い、または残りがすべて識別できない列）だけ。
- **`icc`**: `σ_u² / (σ_u² + σ_ε²)`。説明変数の無い1-wayだけ値を持つ（定義が1つに定まる場合に限る）。
  `σ_u²`を0に切り上げた場合は0。`σ_ε² > 0`は、個体内で`y`が一定の入力を内部FEの分散ゼロの検査が拒否することで保証される。
- **`variance_method`**: 実際に使った推定法（正規化した小文字の`str`。`sigma2_*`・θが、どの推定法の値かを示す）。
- **分散成分と準偏差変換の重み**: `sigma2_eps`（σ_ε²）・`sigma2_u`（σ_u²、負の推定値は0に切り上げた値）は1-way・
  2-wayとも`float`。`sigma2_lambda`（σ_λ²、同じく0に切り上げ）は2-wayのみで1-wayは`None`。重みは1-way・
  2-wayで同じ形にする:
  - `theta_entity`: `DataFrame[effects[0]の列, theta]`（`api-conventions.md`8章）。値は`1 - sqrt(σ_ε² / (T_i σ_u² + σ_ε²))`で、バランスの2-wayでは全個体が`θ₁`。不均衡の2-wayでも同じ式（`T_i`は個体の観測数）の値を返すが、これは説明用の値で、変換はこの重みでは再現できない（3.2節）。
  - `theta_time`: 2-wayのみ（1-wayは`None`）の`DataFrame[effects[1]の列, theta]`で、時点の時間順。値は`1 - sqrt(σ_ε² / (N_t σ_λ² + σ_ε²))`で、バランスでは全時点が`θ₂`（不均衡は上と同じく説明用の値）。
  - 2-wayの全体平均の重み`θ₃`は公開しない。分散成分から定まり、GLS変換の内部でだけ使う。公開する項目を
    個体・時点の重みに揃えるのは、不均衡パネルの2-way GLSが3つの重みの変換では表せないため。
  - 値は`plm::ercomp`の`σ²`・`theta`（1-wayは不均衡パネルも）と一致し、1-wayは`linearmodels`の
    `variance_decomposition`・`theta`とも一致する（不均衡パネルは`fit(small_sample=True)`のとき。既定の
    `small_sample=False`はσ_u²の式が違う、3.1節）。
- **`dk_bandwidth_used`**: `cov_type="dk"`のとき実際に使われたバンド幅（FEと同じ意味、`fe-spec.md`
  「結果構造体」参照）。`dk`以外は`None`。ハウスマン検定の補助回帰が内部で解決するバンド幅は
  本体と同じ値だが、この項目はRE本体の`fit()`で解決した値を報告する。
- **`n_clusters`・`cluster_used`**: `cov_type="cluster"`のときのクラスター数`G`と列名（FEと同じ意味、`fe-spec.md`
  「結果構造体」参照）。`cluster`以外は`None`。
- **REは切片を持つ**ため`param_names[0]`が常に`"const"`になる（FEはwithin変換で切片が構造的
  に消えるため無い）。
- **`estimator()`（内部委譲した`OlsEstimator`）とRE自身のgetterの使い分けはFEと同型だが
  `aic`/`bic`の扱いだけ異なる**: `params`/`param_names`/`residuals`/`dep_var_name`/`n_obs`/
  `log_likelihood`/`aic`/`bic`は`estimator()`からそのまま取得する——`ReEstimator`自身は
  `aic()`/`bic()`メソッドを持たない（REの`df_model`が`OlsInput::k()`と自動的に一致する設計
  のため、FEのような独自再計算が不要、後述「`df_resid`」参照）。`std_errors`/`test_stats`/
  `p_values`/`conf_lower`/`conf_upper`/`df_resid`/`df_model`/`f_statistic`/`f_p_value`/
  `r_squared_*`/`hausman_*`はRE自身のgetterから取得する。
- **RE自身に`fixed_effects`のような追加メソッドは無い**: ハウスマン検定は`fit()`内で
  自動計算済みの値をそのまま`REResult`のフィールドとして持つだけで済む（FEの
  `fixed_effects`のような別メソッド化は不要）。`REResult`に`estimator`のような非公開
  フィールドも無く、`#[derive(Clone)]`を問題なく維持できる。
- `summary()`は実装しない。python_package層（`REResults`）の`params_table()`はFEと同じキー
  構成（`param_name`/`param`/`std_error`/`test_stat`/`p_value`/`conf_lower`/`conf_upper`）。

## 3. 内部実装の計算仕様

### 3.1 分散成分の推定（Swamy-Arora法）

R `plm`のデフォルト（`random.method="swar"`、`ercomp`）に従う。不均衡パネルでは`plm`は自由度の
補正種別`dfcor`を3に固定してトレース項のモーメント方程式を解き、本実装も同じ式を使う。バランス
パネルではこの式が`linearmodels.RandomEffects`の式（と`plm`の`dfcor = 2`の簡約形）に代数的に一致する。
定義式は`docs/methods/re.md`。

- **`linearmodels`の式ではなく`plm`の式にする理由**: 2-way REの参照は`plm`だけになるため、`linearmodels`の式で
  不均衡の1-wayを推定すると、同じオプション値`swamy_arora`が1-wayと2-wayで別の推定量を指す。`linearmodels`の
  式を別の値として残すこともしない。
- **時間不変の説明変数（片方の次元でしか変動しない列を含む）は許容する**: REは個体効果・時点効果が説明変数と
  無相関という前提を置くので、これらの係数も識別できる（時点効果と共線になるのはFEの話）。内部のFE推定には
  within変換後に分散のある列だけを渡し（次項）、between回帰からは平均が単位間で一定の列を落とす。最終回帰・
  `df_model`・F統計量・`cov_type`は全列を使う。切片と共線な定数列や時間不変の列同士の共線はbetween回帰では
  別名として落ちるため、最終回帰の特異性（`QuasiDemeanedRegressionFailed`、`ComputationError`）で検出する。
- **σ_ε²（idiosyncratic variance）**: 内部1-way FE推定（`FeEstimator::fit(OneWay,
  Classical)`）のwithin回帰残差平方和／`FeEstimator::df_resid()`。内部FE推定に渡す説明変数は
  within変換後に分散がある列（時間変化のある列、`k_tv`個）だけで、時間不変の列は渡さない
  （FEは分散ゼロの列を拒否するため。REは時間不変の説明変数を許容する、上の項目）。そのため
  `df_resid() = n - k_tv - N`になる（`N`=個体数）（`plm`・`linearmodels` 7.1と同じ）。全説明変数が時間不変でも成立する（FEは説明変数0個を
  受け付ける）。分散がゼロかどうかの判定はFEの分散ゼロ検出と同じ相対閾値。
  - 被説明変数の検査もこの内部FE推定が担う（RE自身は重複して持たない）: `y`が個体ごとに定数
    （`σ_ε²`を推定するwithin変動が無い）なら`OUTCOME_CONSTANT_WITHIN_ENTITY`（`ValidationError`、
    文脈句は付けない）、within回帰の残差が0（ノイズ無しのデータ。`σ_ε² = 0`で`θ = 1`となり
    最終回帰の定数列が0になる）なら`PERFECT_FIT`（`ComputationError`、`stage`は
    `VARIANCE_COMPONENT_WITHIN_REGRESSION`）。内部FEで検出しないと、最終回帰の特異性
    （`DESIGN_MATRIX_SINGULAR`）として現れて原因が分からない。
    **閾値のすぐ上の狭い帯**（σ_ε²を求めるwithin回帰の相対ノイズが約`3e-8`付近。下は`PERFECT_FIT`、約`1e-7`以上は通常どおり推定できる）は完全フィットではないが、
    σ_ε²が極小で`θ ≈ 1`となり、最終回帰の準偏差変換した定数列`1 - θ_i`がほぼ0になる。これは
    定数列が他の列より桁違いに小さい（単位の違いにすぎない）だけで共線ではなく、全体のWald/F検定は
    相関スケール化した部分行列で判定するため、推定できる（`θ → 1`のRE推定は個体内推定に収束し、
    傾きはFEと一致する）。最終回帰は被説明変数が準偏差変換後の値で元のモデルの総平方和が当てはまらない
    ため、完全フィットの判定は足さない（`test_re_variance_components.py`の
    `test_noise_just_above_the_perfect_fit_threshold_estimates_the_within_slope`で固定）。
- **σ_u²（individual variance）**: エンティティ平均`[1, x̄ᵢ.]`への、観測数`T_i`で重み付けした
  between回帰（個体平均を観測レベルに展開したプールドOLSと同じ。`plm`の`Between`モデル）の
  重み付き残差平方和`Q_id = Σ T_i ê_i²`から、`plm`の`dfcor = 3`の2行目のモーメント方程式
  `(N − p)σ_ε² + (O − tr(B⁻¹S))σ_u² = Q_id`を解く（`B = Σ T_i z̄_i z̄_i'`、`S = Σ T_i² z̄_i z̄_i'`、
  `p = K_b + 1`、`O`は総観測数）。負なら0に切り上げる。
  - **実装**: `√T_i`倍した行のQR（`OrthonormalDesign`）で重み付き最小二乗を解き、
    `tr(B⁻¹S) = Σ T_i h_i`（`h_i`は重み付き設計行列のレバレッジ、`row_leverages`）で求める。
    `B⁻¹`も`S`も作らない。分母は`N > p`なら正（`h_i ≤ 1`・`Σ h_i = p`）。
  - **バランス・不均衡で式を切り替えない**: `T_i`が全て等しいと`O − tr(B⁻¹S) = T(N − p)`・
    `Q_id = T·SSR_b`で、`SSR_b/(N − p) − σ_ε²/T`（`linearmodels`・`plm`の`dfcor = 2`）に一致する。
    Wallace-Hussain・Amemiyaと違い閉形式とトレース形の不連続が無いので、`plm`のバランス判定
    （`is.pbalanced`は時点集合まで見る）と本実装の判定の食い違いも問題にならない。
  - `linearmodels`（7.1）は既定の`small_sample=False`では、不均衡パネルで重みなしのbetween回帰と
    調和平均`t_bar = N / Σ(1/T_i)`による`ssr/(N − p) − σ_ε²/t_bar`を使い、別の推定量になる。
    `small_sample=True`では`√T_i`で重み付けしたbetween回帰とトレース形の分母を使い、本実装・`plm`と
    機械精度で一致する（不均衡パネルの2つ目の参照、4章）。
  - `plm`のソースには調和平均を使う分岐も残っているが、不均衡パネルでは`dfcor`が3に固定されるので到達しない。
  - `plm`は不均衡パネルの相関ランダム効果（`x`と`x̄_i`を両方入れるMundlak型）で、`B`が特異に
    なり`system is computationally singular`で失敗する。本実装は次の規則で別名の列をbetween回帰から
    落として推定する（`Q_id`・ランク・`Σ T_i h_i`はどちらの列を落としても同じ）。
  - between回帰の列: 平均が個体間で一定の列（バランスパネルで時点間でのみ変わる
  列等）は切片と共線になるため、between回帰から落とし`K_b`にも数えない（`plm`と同じ。最終回帰には
  全列が残る。2-wayの規則と同じ、3.1.1節）。さらに、切片・前の列の線形結合になる列も落とす
  （次の「between回帰から落とす列」）。
- **自由度は委譲先の値を使う**: σ_ε²の分母は内部FEの`df_resid()`（`n - k_tv - N`）、σ_u²の`N − p`は
  between回帰が実際に残した列の数から決める。`n`・`N`・`k`から式を組み立て直さない（時間不変の列・
  落とした列の数え方を委譲先と一致させるため）。

### 3.1.1 2-wayの分散成分（Swamy-Arora、バランスパネル）

`effects`が2要素で全組合せが1行ずつのバランスパネルでは、`plm::ercomp(effect = "twoways", method = "swar")`の
式と同じ、3つの独立な式で3つの成分を決める（数値照合済み。不均衡は3.1.3節）。`N`は個体数、
`T`は時点数、`n = NT`。既定を2-wayもSwamy-Aroraにするのは、1-wayと推定量の系統を揃え、`plm`の
`random.method`の既定とも一致させるため。

- **σ_ε²**: 内部の2-way FE推定（`FeEstimator::fit(TwoWay, Classical)`、説明変数は2-way within変換後に
  分散のある列`k_tv`個だけ）の残差平方和／`FeEstimator::df_resid()`（`n - N - T + 1 - k_tv`）。
- **σ_u²**: entity平均へのbetween回帰（`[1, x̄ᵢ.]`）の残差平方和を`N - K_b - 1`で割った値から
  `σ_ε²/T`を引く（`max(0, ·)`）。
- **σ_λ²**: time平均へのbetween回帰（`[1, x̄.ₜ]`）の残差平方和を`T - K_b - 1`で割った値から
  `σ_ε²/N`を引く（`max(0, ·)`）。
- **between回帰から落とす列**: 平均が単位間で一定の列（entity平均の回帰では時点間でのみ変わる列、
  time平均の回帰では個体間でのみ変わる列）は切片と共線になるため、その回帰から除き`K_b`にも数えない
  （`plm`と同じ）。一定かどうかは平均の標準偏差が`単位数·ε·max|x̄|`以下かで判定する。
  その後、残りの列のうち切片・前の列の線形結合で表せる列も落とし、`K_b`にも数える対象から外す
  （Rの`lm`と同じ規則: 列順に見て、前の独立な列への射影残差のノルムが元の列のノルムの`1e-7`倍以下
  なら従属。列順で後ろの列を落とす）。個体平均`x̄`を説明変数に加える相関ランダム効果（Mundlak型）
  では、個体平均の回帰で`x`と`x̄`の個体平均が同じ列になり、後ろの列が落ちる。残差平方和とランクは
  どちらを落としても変わらないため`σ_u²`は列順によらない（`plm`の`ercomp`と一致）。時点平均を加える
  2-wayでは時点平均の回帰で同様に別名になる。
  単位数が`K_b + 1`以下なら`EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS`（`ValidationError`。個体平均・時点平均の
  どちらの回帰かは`stage`に入る。`K_b`は別名を落とした後の数）。足りないのは観測ではなく個体（時点）なので、
  `INSUFFICIENT_OBSERVATIONS`ではなく列名を持つ専用の`code`にする。必要な単位数は文面にも`params`にも
  載せない（残す列は単位平均で選ぶので、数えた`K_b + 1`は単位数で頭打ちになり、単位を増やすと変わる）。別名を落とした後の設計行列は
  通常特異にならない（非有限値などでは`BetweenRegressionFailed`で失敗する）。最終回帰の設計行列は全列を残すため、
  完全共線は`QuasiDemeanedRegressionFailed`（`ComputationError`）のまま。
- **θ**: 3つの重み`θ₁ = 1 - σ_ε/σ₁`・`θ₂ = 1 - σ_ε/σ₂`・`θ₃ = θ₁ + θ₂ - 1 + σ_ε/σ₄`
  （`σ₁² = σ_ε² + Tσ_u²`・`σ₂² = σ_ε² + Nσ_λ²`・`σ₄² = σ_ε² + Tσ_u² + Nσ_λ²`）。`θ₃ ≠ θ₁θ₂`で、
  `σ_u² = 0`または`σ_λ² = 0`なら`θ₃ = 0`。`plm`の`ercomp`のθ（id・time・total）と機械精度で一致する。

### 3.1.2 `variance_method`: Wallace-HussainとAmemiya

`variance_method`は分散成分（σ_ε²・σ_u²、2-wayはσ_λ²も）の推定法を選ぶ。GLS変換・`cov_type`・
ハウスマン検定・パネル固有R²の式は推定法によらず同じで、変わるのは分散成分と、そこから決まるθ・
係数・標準誤差・F統計量だけ（内部のFE推定は全推定法で作り、ハウスマン検定とwithin R²が再利用する）。
参照実装は`plm`（`random.method = "walhus"`・`"amemiya"`）だけで、`linearmodels`にはSwamy-Arora
しか無い。`plm`のNerlove法は対象にしない。

3法は同じ枠組みで、1段目の回帰の残差`e`から二乗和を作り、期待値の行列`M`と連立させて解く。負の
σ_u²・σ_λ²は0に切り上げる。

- **1段目の回帰**: `wallace_hussain`は切片と全説明変数へのプールドOLS（時間不変の列も入れる）、
  `amemiya`はwithin推定（内部FEの係数。切片は`ȳ - x̄'β̂_within`）。
- **二乗和**: `Q_w = Σ(within変換した e)²`、`Q_id = Σ_i T_i ē_i²`、2-wayは`Q_ts = Σ_t N_t ē_t²`。
  within変換は1-wayがentity、2-wayがentityとtime。
- **バランス**（1-wayは全個体の観測数が等しい、2-wayは全組合せが1行ずつ）は`plm`の`dfcor = 1`の閉形式:
  `σ_ε² = Q_w/(O - N)`（2-wayは`O - N - T + 1`、`K`は引かない）、`σ_u² = Q_id/(T·N) - σ_ε²/T`、
  `σ_λ² = Q_ts/(N·T) - σ_ε²/N`（`O`は総観測数、`N`は個体数、`T`は時点数）。
- **不均衡の1-way**は`plm`の`dfcor = 3`（固定）のトレース項の式で、`M·(σ_ε², σ_u²)ᵀ = (Q_w, Q_id)ᵀ`を
  2×2の連立として解く。`Z = [1, X]`、`B = Σ_i T_i z̄_i z̄_i'`、`S = Σ_i T_i² z̄_i z̄_i'`、
  `W = Z'Z - B`として、`wallace_hussain`は`M_w,ν = O - N - tr((Z'Z)⁻¹W)`、
  `M_w,η = tr((Z'Z)⁻¹W(Z'Z)⁻¹S)`、`M_id,ν = N - tr((Z'Z)⁻¹B)`、
  `M_id,η = O - 2tr((Z'Z)⁻¹S) + tr((Z'Z)⁻¹B(Z'Z)⁻¹S)`。`amemiya`は`M_w,ν = O - N - K`、`M_w,η = 0`、
  `M_id,ν = N - 1 + tr((X̃'X̃)⁻¹C)`（`C = Σ_i T_i(x̄_i - x̄)(x̄_i - x̄)'`）、`M_id,η = O - ΣT_i²/O`。
  不均衡の2-wayは3.1.3節。

閉形式とトレース形は、同じバランスパネルでも値が異なる（`plm`が切り替えている）。つまり、1行落として
不均衡にすると`wallace_hussain`・`amemiya`の値は連続でなくなる。1-wayは時点列を持たないため、`plm`の
`is.pbalanced`（同じ時点集合も要求する）ではなく「全個体の観測数が等しい」でバランスを判定する。
観測数が等しく時点がずれたパネルでは、`plm`がトレース形を使う一方で本実装は閉形式を使うため、値が
異なる（テストのパネルでσ_u²が約5〜11%）。

**`amemiya`が拒否する入力**: 1段目がwithinだけなので、within変動の無い説明変数（時間不変の列。2-wayでは
個体間でのみ・時点間でのみ変わる列も）があると、その効果が残差に残ってσ_u²が偏る。`plm`は不均衡
パネルでは拒否し、バランスパネルでは時間不変の列を無視して推定する。本実装は一律に`ValidationError`で
拒否し、列の名前を示して`swamy_arora`・`wallace_hussain`を案内する（時点間でのみ変わる1-wayの列は
個体内で変動するため使える）。`wallace_hussain`は時間不変の列・全列が時間不変でも推定できる。

**失敗する入力**: `wallace_hussain`のプールドOLSが特異（`ComputationError`）、σ_ε²が正でない
（`ComputationError`。`plm`は0に切り上げてθが`NaN`になる）、トレース形の連立が特異
（`ComputationError`）。内部のFE推定の失敗（singleton・自由度不足）は`swamy_arora`と同じ。

**`swamy_arora`**は3.1節の式（`plm`の`swar`）で、バランス・不均衡で式を切り替えない（3.1節）。

### 3.1.3 不均衡パネルの2-wayの分散成分（3法）

全組合せが1行ずつでない2-way（欠落・重複行のあるパネル）は、3法とも`plm::ercomp(effect = "twoways")`の
`dfcor = 3`のトレース形に従う（`engine/src/panel/re/variance_two_way.rs`）。1段目の回帰の残差`e`から3本の
二乗和`(Q_w, Q_id, Q_ts)`を作り、3×3の行列`M`と連立させて`M (σ_ε², σ_u², σ_λ²)ᵀ = Q`を直接解く。負の
`σ_u²`・`σ_λ²`は0に切り上げる（解き直さない）。`M`の特異は`VarianceComponentsMomentsSingular`
（`ComputationError`）で、個体と時点が同じ区分のとき（3法とも）に起きる。

記号: `O`観測数、`N`個体数、`T`時点数、`n_ts = N + T - 1`、`z`は`[1, x]`の行、`z̄_i`・`z̄_t`は個体平均・時点平均。

- `Q_w`: 1段目の残差の2-way within変換（交互射影）の二乗和。`Q_id = Σ_i T_i ē_i²`、`Q_ts = Σ_t N_t ē_t²`。
- **swamy_arora**: 1段目はwithin回帰（`k_w`は時間変化のある列の数）と、`T_i`重みの個体between回帰・`N_t`重みの
  時点between回帰。between回帰の列は1-wayと同じ規則（平均が単位間で一定の列と別名の列を落とす）で選び、
  自由度には**残した列の数**`p`を使う（`plm`は全説明変数を数えるが、別名があると`plm`自体が失敗する）。
  `w`行は`(O - n_ts - k_w, 0, 0)`、`id`行は`(N - p_e, O - tr(B_e⁻¹S_e), N' - tr(B_e⁻¹C_e))`、`ts`行は
  `(T - p_t, T' - tr(B_t⁻¹C_t), O - tr(B_t⁻¹S_t))`（個体と時点を入れ替えたもの）。
  `B_e = Σ_i T_i z̄_i z̄_i'`、`S_e = Σ_i T_i² z̄_i z̄_i'`、`C_e = Σ_t (Σ_{行∈t} z̄_i)(Σ_{行∈t} z̄_i)'`。
- **wallace_hussain**: 1段目はプールドOLS（全列）。`A = (Z'Z)⁻¹`、`W = (QZ)'(QZ)`（`Q`は2-way within変換）として
  `w`行は`(O - n_ts - tr(AW), tr(AWAS_e), tr(AWAS_t))`、`id`行は
  `(N - tr(AB_e), O - 2tr(AS_e) + tr(AB_eAS_e), N' - 2tr(AG_e) + tr(AB_eAS_t))`、`ts`行はその入れ替え。
  `S_e = Σ_i (T_i z̄_i)(T_i z̄_i)'`、`G_e = Σ_t (Σ_{行∈t} z̄_i)(Σ_{行∈t} z_行)'`。
- **amemiya**: 1段目はwithin推定（切片は`ȳ - x̄'β̂`）。`w`行は`(O - n_ts - k, 0, 0)`で、`σ_ε²`だけを含むので
  `σ_ε² = Q_w / (O - n_ts - k) > 0`（負にならない。完全適合は内部FEが先に弾く）。`id`行は
  `(N - 1 + tr((X̃'X̃)⁻¹C_e), O - ΣT_i²/O, N' - ΣN_t²/O)`。
- どの和もグループごとの集計で書け、`N×N`・`T×T`の行列は作らない。
- **自由度は非連結なパネルでも`N + T - 1`**（`plm`・内部FEと同じ。実際のダミーのランク`N + T - (連結成分の数)`
  より大きい）。この選択は期待値を厳密には不偏でなくする（`w`行の`σ_ε²`の係数が、連結成分の数-1だけ違う）が、
  `plm`と一致することを優先した。
- **重複行**: `id`行の`σ_λ²`の係数の先頭の`N'`と、`ts`行の`σ_u²`の`T'`は、`plm`の式では`N`・`T`（水準数）だが、
  本来は`tr(P_id D_t D_t') = Σ_i Σ_t n_it² / T_i`（と時点側。`n_it`は組の行数、`shared_cells`）。同じ組が1行ずつの
  ときだけ水準数に一致する。`plm`は重複行を受け付けないので`plm`の照合では分からず、期待値を観測ごとの
  密行列で直接書いた参照（`variance_components_match_the_dense_expectation_reference`）で守る。
- `plm`との差: `plm`の`swar`は、Mundlak型（`x`と個体平均・時点平均）を別名の列を数えたまま時点数と比べて失敗する。
  個人内一定の列があると、2-way within変換後に残る丸め誤差（`wagepan`で約`1e-8`）をwithin回帰に含めて自由度を1つ
  失い、`σ_ε²`が相対`4e-4`ずれる（本実装は丸め誤差の列を分散なしと判定して落とす）。

### 3.2 θ（準偏差変換の重み）

`θ_i = 1 - sqrt(σ_ε² / (T_i・σ_u² + σ_ε²))`（Baltagiの教科書通りの式、`compute_theta`が
エンティティごとに計算）。REはentity方向のみのため`T_i`を直接使うこの式は教科書レベルで
不均衡対応済みであり、FEの2-wayのような反復アルゴリズムは不要。

`quasi_demean_transform`（`quasi_demean_column`をθパラメータ化した共通の準偏差変換関数、FEは
全エンティティに`θ_i = 1.0`を渡す特殊ケースとして扱う）を`y`・各`x`列に適用する。**REは
切片を持つ**ため、切片復元用の定数列（すべて1.0）にも同じθを適用してから
`include_intercept=false`で`OlsEstimator::fit_auxiliary`に渡す（`linearmodels.RandomEffects.fit()`の
ソースで、`exog`に含まれる定数列自体も他の説明変数と同じ`quasi_demean`処理を受けている
ことを確認済み）。単純に`include_intercept=true`を使うと変換されない生の`1.0`列になって
しまうため、この手動追加が必要。

**2-wayのGLS変換**は`y - θ₁ȳᵢ. - θ₂ȳ.ₜ + θ₃ȳ..`で、`y`・各`x`列と切片復元用の定数列（変換後は
`1 - θ₁ - θ₂ + θ₃`倍）に適用してから`include_intercept=false`で`OlsEstimator::fit_auxiliary`に渡す。
`quasi_demean_column`は1つのグルーピングしか扱えず、FEの2-wayのように「entityでquasi-demean→
その結果をtimeでquasi-demean」の2段階適用（θ₁・θ₂のみ使う）では`θ₃ ≠ θ₁θ₂`のためGLS変換に
ならない。そこで3つの平均を同時に引く`quasi_demean_two_way`（`panel/common/transform.rs`、バランスパネル前提）を
用意した。θ=(1,1,1)で2-way within変換、θ=(θ₁,0,0)・(0,θ₂,0)で1-wayのRE（entity方向・time方向）、
θ=(0,0,0)で変換なし（pooled OLS）になる。分散成分でも、`σ_u²`か`σ_λ²`の片方が0なら残りの成分だけの
1-way REに、両方0ならpooled OLSに退化する（`θ₃`は0、3.1.1節）。

**不均衡な2-wayのGLS変換**は、重みの閉形式が無いので`M = σ_ε Ω^{-1/2}`（`Ω = σ_ε² I + σ_u² D_u D_u' +
σ_λ² D_λ D_λ'`の対称平方根）を`y`・各`x`列・定数列に掛ける（`engine/src/panel/re/symmetric_root.rs`）。
係数は変換後の列の最小二乗で求める（`Ω⁻¹`でWoodburyの正規方程式を直接解く方が、分散比が極端なときに不正確）。
古典的な分散は1-way・バランスと同じ`s²(X*'X*)⁻¹`（`plm`の不均衡2-wayの`vcov`は`σ_ε²`が掛かっておらず参照にしない）。

- **式**: `A = Ω/σ_ε² = I + ρ_a D_a D_a' + ρ_b D_b D_b'`（`ρ = σ²/σ_ε²`）の`A^{-1/2} = (2/π)∫_0^∞ (A + s²I)⁻¹ ds`
  を、Hale-Higham-Trefethen (2008)の楕円関数の変数変換と中点則で離散化する。`A`の固有値は`[1, κ]`、
  `κ = 1 + ρ_a max T_g + ρ_b max N_h`で、節点数は`ceil((ln κ + 3)·16 ln10 / 2π²)`。節点ごとの
  `(cI + ρ_a D_a D_a' + ρ_b D_b D_b')⁻¹`は、`a`の準偏差変換と、`b`の水準数`n_b`の密行列
  `S = I + ρ_b D_b' Ω_a⁻¹ D_b`の分解で解く（Woodbury）。`a`は水準数の多い方、`b`は少ない方
  （対称平方根は一意なので入れ替えで値は変わらない）。
- **退化**: `σ_u²`・`σ_λ²`の片方が0なら残る次元の準偏差変換、両方0なら恒等変換（積分しない）。
- **計算量の設計**: 節点ごとの重みは`a`の水準の観測数`τ`にしか依存しないので、行の走査は節点の外にまとめ、
  水準は`τ`の等しいものどうしで処理する。節点ごとの`n_b×n_b`行列は合計約100MB（`NODE_BUDGET`）まで保持し、
  外積の和は、水準あたりの行数が少なければ組を直接足し込み、多ければ密な行列積（下三角だけ）で作る。
  `τ`ごとの外積の和を全節点で使い回す経路と、節点ごとに重み付きの和を直接作る経路は、演算量の見積もり
  （`reusing_tau_sums_pays_off`。定数`SPARSE_PAIR_COST`・`ACCUMULATE_COST`は実測から丸めた値）で選ぶ。
  `τ`の種類が多く水準が分散しているパネルで、使い回す経路が直接作るより約10倍遅かったため。加算は下三角だけ。
- **次元の上限**: 小さい方の次元が3,000水準まで（`n_b`の密行列を節点ごとに分解するため。超えると
  `TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`、`ValidationError`）。
- **分散比の限界**: 節点の行列が数値的に正定値でなくなると`TWO_WAY_TRANSFORM_SINGULAR`（`ComputationError`、`variance_ratio`
  を報告）。小さいパネルで約`1e22`、25万行では`1e14`で起きた。`x`の列は`1e14`まで閉形式との差が`2e-13`以下だが、
  定数列の精度は`ρ·ε`程度に落ちる（`1e8`で`2e-10`、`1e12`で`3e-8`。実害は小さい見込みだが係数では未確認）。
- **実測**（逐次、WSL2、負荷のある状態、`fit`に使う7列。`n_a × n_b`と行数）: 100,000×10（76万行）0.11秒、
  10,000×100（71万行）0.10秒、5,000×500（175万行）0.79秒、10,000×1,000（100万行）3.5秒、
  10,000×3,000（10万行）4.9秒、5,000×3,000（150万行）20秒、1,000×3,000（200万行）13秒、3,000×3,000（600万行）25秒。
  追加のピークメモリは出力の列を含めて最大約470MB。`τ`の種類が約600あるパネル（3,000×1,500で90万行）は24秒、
  3,000×600は1.5秒（経路の選択前は300秒・24秒）。
- **公開の`theta_*`**: 不均衡の2-wayでは、水準ごとの`1 - sqrt(σ_ε² / (n_g σ² + σ_ε²))`を返すが、変換はこの重みで
  再現できない（説明用の値）。`plm::ercomp`の`theta`（観測ごとのベクトルで名前が水準）と一致する。
- **ハウスマン検定**: 定数項は未変換の`1`。`X̃`は個体と時点のダミーへの射影を引いた列（交互射影）。
  `X* - X̃`が全観測で一定にならないので、識別できない列の判定は線形従属（定数項・`X*`・前の`X̃`）が担う。
  数値積分の誤差は2段目の線形従属の判定（相対`1e-7`）より十分小さい。

### 3.3 `df_resid`/`df_model`

**`df_resid = n - k`**（FEの`n - N - k`とは異なる式。REはGLS変換でありFEのように
個体ダミー相当の自由度を消費しない）。`df_model = k`（変換済み定数列を含む設計行列の全列数、
`OlsInput::k()`）。2-wayも同じ式で、時点ダミー相当の自由度も消費しない（`plm`の`df.residual`と一致）。

`OlsInput::k()`は`include_intercept`フラグの値に関わらず設計行列の実際の列数を返すため、
`ReEstimator::fit`が`include_intercept=false`で変換済み定数列を手動追加していても、
`estimator().input().k()`は`linearmodels`の`wx.shape[1]`（`df_resid = wy.shape[0] -
wx.shape[1]`）と自動的に一致する。委譲先の`OlsEstimator`の`aic()`/`bic()`はそのままREの値になる。
標準誤差・t値・p値・信頼区間は、委譲先の値（`Classical`固定）を使わず、`ReEstimator`が全`cov_type`で
計算し直す（3.4節）。

一方`estimator().f_statistic()`/`f_p_value()`・`r_squared()`/`adj_r_squared()`はこの時点でも
正しくない（`has_intercept()==false`扱いになるため）。正しいF統計量・パネル固有R²は
下記3.4節・3.5節でRE独自に計算し直す。

### 3.4 `cov_type`対応

`linearmodels.RandomEffects.fit()`と同じく、**REは`cov_type`によらず常に`extra_df=0`**（FEのような`neffects`・「クラスター変数がentityを包含するか」の
条件分岐が一切不要）。REの変換済み設計行列には「省略された固定効果ダミー」が無く、切片も
含め全パラメータが実際に列として含まれているため、HC2/HC3のレバレッジもFEのLSDV相当の
フルレバレッジ補正ではなく、素の`h_ii = x_i(X'X)⁻¹x_i'`（実際の設計行列に対して直接計算する
だけ）で足りる。

`cov_type`ごとの共分散の計算（`panel/common/cov_params.rs`）はFE/REで共有し（`panel_cov_params`）、
違いは`PanelStructure`で選ぶ（REは`k_correction=df_model`・素のレバレッジ`shared::covariance::leverages`）。

`ReEstimator`は`cov_type`に関わらず常に自前のフィールド（`std_errors`/`test_stats`/`p_values`/
`conf_lower`/`conf_upper`/`cov_type`）を保持する（Classical/HC1のような「`OlsEstimator`
委譲でも数値的に正しい」cov_typeであっても、Cluster/HACとの非対称なAPIを避けるため）。

- **2-wayも同じ規約**: 小標本補正・レバレッジ・自由度は1-wayと変わらず、`cluster`はどちらでも必須。
  個体と時点の同時クラスタリングは未対応（5章）。
- **HC2/HC3の参照実装が無い**: `linearmodels`は`RandomEffects`・`PanelOLS`どちらも
  "heteroskedastic"（HC1相当）しか持たない。REは`plm::vcovHC(fit, method="white1",
  type="HC2"/"HC3")`と比べる（バランス・不均衡とも`plm`自身のREと機械精度で一致する）。
- `ReCovType::Cluster`の`q`（傾き係数の数、切片を除く）は`df_model - 1`。`ReCovType::Dk`は
  `time`（必須の`TimeKeys`、`REOptions.dk_time`由来）を持つ。2-wayの時間次元（`ReInput`の2つ目の次元、`effects[1]`由来）とは独立で借用しない。
- **`Cluster`・`Dk`はfixest（R）・Stata型の小標本補正**: `linearmodels`の`n/(n-k)`型は、fixest・Stataの
  `xtreg,re vce(cluster)`利用者が期待する値と一致しないので使わない。REは`extra_df`が常に`0`
  （固定効果ダミーが設計行列に無くFEのようなネスト判定が不要）なため、`Cluster`の`K`
  （`panel_cluster_cov_params`の`(n-1)/(n-K)`）は単純に`df_model`を渡せばよい——`OlsEstimator`自身の
  `cluster_cov_params`と数式的に同一になる（`plm::vcovHC(type="sss")`と同じ式）。`Dk`もfixestの
  `vcov="DK"`に合わせ、`K=df_model`・`G`相当は`t_periods`（FEの`Dk`と同じ式、`fe-spec.md`3.3節）。
- **t検定・信頼区間の自由度（`df_inference`）は`cov_type=Cluster`のとき`G-1`、`Dk`のとき
  `t_periods-1`に切り替える**（fixestの`ssc()`既定`t.df="min"`、FEと同じ
  パターン）。それ以外（Classical/HC1-3）は`df_resid`のまま。**F統計量（3.5節）も
  同じ`cov_params`・`df_inference`のWald検定**（FEと同じ）。

### 3.5 F統計量

傾き係数`df_model - 1`個（定数項を除く）が同時にゼロという帰無仮説のWald F検定
（`F = β'V⁻¹β / q`、`q = df_model - 1`）。**FEと同じく`cov_type`に連動する**: `cov_type`別に
計算した`cov_params`（3.4節）の傾き係数部分行列を`wald_f_test`（OLS本体の検定の再利用、
サンドイッチ計算を複製しない）で検定し、分母自由度`f_df_denom`は`df_inference`
（`cluster`で`G-1`、`dk`で`t_periods-1`、それ以外は`df_resid`）で、t検定・信頼区間の
`stat_df`と常に一致する（`tests/cross_method/test_test_dfs.py`が全`cov_type`で固定している）。`classical`のとき
`plm::pwaldtest(test = "F")`の既定（古典的分散共分散行列・`df.residual`）、ロバストの
ときは`pwaldtest(test = "F", vcov = ...)`の統計量と一致する。傾き係数が0個（`df_model==1`）なら
NaN。失敗（共分散部分行列のほぼ特異性）は`PanelError::FTestFailed`。

**`linearmodels`のSST/SSR方式ではなくplm定義を採用した理由**: `linearmodels.RandomEffects.
fit().f_statistic`（`_PanelModelBase._f_statistic`）は、「定数項を除く」際の比較対象
（`weps_const`）を、実際にモデルに含まれる変換済み定数列（`1-θ_i`、エンティティごとに
異なる）ではなく**変換済みyの単純平均**（`y - mean(y)`）で計算する。このため教科書的な
入れ子モデル比較（`total_ss >= residual_ss`）の保証が無く、**極端に不均衡なパネル
（`T_i`の差が大きい）で負値になる**（`linearmodels`自身でも実地確認済み、T_i={2,2,15}等）。
Wald二次形式は`V`が正定値である限り負値にならず、FEのF統計量（Wald検定）とも揃う。
バランスパネル（`θ`が全エンティティ共通）では両定義が一致し、不均衡パネルでは一致しない。

- 2-wayも同じWald形式。`linearmodels`は2-way REを持たないので、SST/SSR型には参照も無い。
- 検証は`plm::pwaldtest(test = "F", vcov = ...)`の統計量（hc2/hc3/cluster/dk、
  `tests/panel/test_re_crosscheck.py`）と`linearmodels`の`f_statistic_robust`
  （classical/hc1、バランスパネル、`tests/panel/test_re_reference.py`）との数値比較。`plm`とは
  バランス・不均衡とも全`cov_type`で機械精度で一致する（`tests/support/common/_tolerances_panel.py`の
  `re_crosscheck.rtol`）。
  `linearmodels`の`res.f_statistic`（SST/SSR方式、`cov_type`非依存）はバランスパネルの
  classicalでのみ一致するため比較に使わない。
- 傾き係数が1個のケースは「1自由度のF検定は両側t検定と代数的に等価」
  （`f_statistic = test_stat²`）を全`cov_type`でエンジンの単体テストが固定している。

### 3.6 パネル固有R²

FEの`r_squared_between`/`r_squared_overall`をそのまま流用できず、RE独自に実装している
（無理な共通化はしない方針）。差異は3点:

- **TSSの中心化有無**: REは`has_constant=True`のため中心化TSS（`Σ(y-ȳ)²`）を使うが、FEは
  `has_constant=False`扱いのため非中心化TSSを使う。
- **当てはめ値への切片`β0`の有無**: FEは固定効果自体を含めない「弱いR²」を意図的に採用する
  が、REは真の切片係数`β0`を含めて当てはめる（`fitted = β0 + Σ_j x_j・β_j`）。
- **`r_squared_between`の重み**: REは各個体を観測数`T_i`で重み付けし、TSSは全観測の平均`ȳ`の
  まわりで取る（`1 − Σ T_i (ȳ_i − ŷ_i)² / Σ T_i (ȳ_i − ȳ)²`）。分母は全平方和の分解
  `Σ(y − ȳ)² = Σ(y − ȳ_i)² + Σ T_i (ȳ_i − ȳ)²`の個体間の部分で、分散成分のbetween回帰（3.1節、
  重み`T_i`）とも揃う。`T_i`が等しいバランスパネルでは重みなしの値と一致する。FEの`r_squared_between`は
  切片を含まない非中心化の別の統計量（重みなし、`fe-spec.md`）で、不均衡パネルではFEとREの定義が
  異なる（FEを揃えるかは別途検討中）。
  `linearmodels`の`_prepare_between`は重み`T_i/mean(T)`を計算するが、サンプルウェイト未指定なら1に
  上書きするため、不均衡パネルの`linearmodels`の`rsquared_between`は（`small_sample`に依らず）
  重みなしの値になる。

`r_squared_within`はFEと同じ定義（θ=1固定の通常のwithin変換、REの`θ_i`とは無関係）。
`linearmodels`の早期リターン（`has_constant`かつ傾き係数0個なら3種とも`0.0`）に倣い、
`df_model==1`なら3種とも`0.0`とする。時間不変の列はwithin変換後の値が0なので、`r_squared_within`には
時間変化のある列の係数だけが効く。**2-wayでも定義は同じで、withinだけがFEの2-wayと揃えて個体と時点の
両方でdemeanする**: `r_squared_within`は2-way within変換した`y`・`x`に傾きを当てはめたR²（時間変化のある
列が無ければ`0.0`）、`r_squared_between`は個体平均への当てはめ、`r_squared_overall`は生の`y`・`x`への
当てはめ（どちらも切片込みの中心化TSS）。`plm`の`r.squared`は変換後の回帰のR²を返すだけで対応する参照が
無く、検証は`plm`の係数から定義どおりに計算した独立な値との照合になる。`r_squared_between`が負値になりうる（`linearmodels`のSST/SSR方式のF統計量と
同型の性質。F統計量自体は3.5節のWald形式で負値にならない）ことも実地確認済み。検証は
`linearmodels`（`cov_type="unadjusted"`）の`rsquared_within`/`rsquared_between`/`rsquared_overall`と
直接数値比較し（不均衡パネルは`rsquared_within`/`rsquared_overall`だけ）、不均衡パネルの
`r_squared_between`は外部の参照が無いため、手計算
（`tests/support/panel/_re_oracle.py`の`r_squared`。個体平均を観測に展開した値への当てはめとして書く）と、
engineの単体テスト（`plm`の係数から定義どおりに計算した値、全平方和の分解との整合）で確かめる。

### 3.7 ハウスマン検定

`hausman_statistic`/`hausman_p_value`/`hausman_df`は`RE.fit()`内で自動計算され、`REResult`
にのみ含まれる（`FEResult`には追加しない）。**回帰ベース（補助回帰）版**（Wooldridge (2010)
10.7.3節、`plm::phtest(method = "aux", effect = "individual")`相当）。

- **方式**: 準偏差変換済みの`y*`を、定数項（**準偏差変換前の`1`**）・準偏差変換済みの傾き
  `X*`・within変換済みの`X̃`にpooled OLSで回帰し、`X̃`の係数`k`個が同時に
  ゼロというWald検定を行う（共分散はRE本体の`cov_type`に連動、下記）。統計量はWald統計量
  （`k × F`、χ²版、`plm`と一致させるため）、p値は
  `χ²_k.sf(stat)`、`hausman_df = k`。`k`は傾き係数のうち時間変化のある列の数`k_tv`で、
  `X*`は全傾き、`X̃`は時間変化のある列だけ（時間不変の列のwithin変換後は全ゼロ列で、比較に
  寄与しない）。さらに、**`X̃`の列のうち識別できない列は検定対象から外す**: バランスパネルで時点間で
  のみ変わる列（年トレンド等）は個体平均が個体間で一定になり、`x*_j = x̃_j + 定数`で未変換の定数項と
  共線になるため、その係数は識別できない（`x*_j - x̃_j`が全観測で一定かで判定する）。外した分だけ
  `hausman_df`は小さくなり、検定できる列が残らなければ`None`。時点間でのみ変わる列が無い入力の結果は
  変わらない（`plm`の`phtest(method = "aux")`はこの入力で添字エラーになる）。個体平均・時点平均を
  説明変数に加える相関ランダム効果（Mundlak型）では、`x̃_j`が定数項・`X*`・前の`x̃`の線形結合になる
  列（個体平均を加えた`x_j`の`x̃_j`）も同様に外す（次の「識別できない`X̃`の列の判定」）。統計量は構造的に非負で、二次形式版の
  `abs()`や非正定値の問題が生じない。バランスパネルでは共通σ²を使った古典的ハウスマン
  検定と数値的に一致する。
- **定数項の扱い**: `plm`は`reX`から定数列を除き補助回帰に未変換の`1`を足す。バランス
  パネルでは`θ_i`が全個体共通のため変換済み定数列を使う版と同値だが、不均衡パネルでは
  値が異なる。本実装は`plm`に合わせる。
- **比較相手はRE本体と同じ個体効果構造のFE**: 1-wayは個体のみ、`effects`が2要素の2-wayは
  個体+時点の2-way FE。`X̃`はRE本体が分散成分推定に使う内部FE（1-wayは1-way、2-wayは2-way）の
  within変換から得る（2-wayでは2-way within変換後に分散のある列だけ、`hausman_df`はその数）。
  `REOptions.dk_time`（`cov_type="dk"`専用）の有無は結果に影響しない（`dk_time`は`cov_type="dk"`の
  時点列にのみ使う）。2-wayの補助回帰の`X*`は3つのθで変換した全傾き、`y*`も同じ変換で、定数項は
  未変換の`1`（1-wayと同じ）。
- **時間不変の列・片方の次元でしか変わらない列があるとき、`plm`は参照にならない**: `phtest(method = "aux")`は
  `reX`と`feX`の列数が等しい前提で係数を位置で選ぶため、`X̃`ではなく`X*`の係数を検定する。参照値は、
  補助回帰を独立に再現して`X̃`を名前で選んだ値（4章）。
- **識別できない`X̃`の列の判定**: まず列ごとに`x*_j - x̃_j`が全観測で一定の列を外す。1-wayのバランス
  パネルの時点間でのみ変わる列のほか、2-wayでは個体平均も時点平均も一定の交互作用列（`x* = x̃`）が
  該当する。次に、残った`x̃_j`のうち、定数項・`X*`・前の`x̃`の線形結合になる列を外す（Rの`lm`と
  同じ規則と許容誤差`1e-7`、列順で後ろの列を落とす）。個体平均`x̄ᵢ`を説明変数に加える相関ランダム
  効果（Mundlak型）では、`x*_j - x̃_j = (1-θ)·x̄ᵢ`が加えた個体平均の列で表せるため`x̃_j`が別名になる
  （2-wayでは個体平均と時点平均の両方を加えたとき）。落とすのは検定対象の`x̃`側だけ（最終回帰が
  通っていれば`[1, X*]`は通常独立で、`x̃`は補助回帰の列順で最後のため`X*`の列は落ちない）で、`X*`の列同士が従属なら
  補助回帰が特異になり`fit()`が失敗する。複数の`x̃`が別名になる入力では、どの`x̃`が落ちるかが列順に
  依存する。別名を落とすと検定する帰無仮説は、加えた平均の列を許した条件付きの「残りの`x̃`の係数がゼロ」になる
  （落とした`x̃`の係数は、加えた平均の列の係数と区別できない）。許容誤差`1e-7`は非中心化ノルムに対する相対値で、
  平均に対して変動が`1e-7`倍以下の列は定数に近い列として落ちる。許容誤差を超えていても相対`1e-4`程度までの近共線
  （別名ではないが近い列）は、ロバスト共分散の補助回帰が数値的にほぼ特異になって`ComputationError`になることがある。`plm`の`phtest(method = "aux")`は検定する係数を位置で選ぶため、この
  入力で別の係数を検定し、統計量が式の列順で変わる（参照値には使わない。テストは名前で選ぶ）。
  `Amemiya`は時間不変の個体平均の列を拒否するため、相関ランダム効果とは併用できない
  （`swamy_arora`・`wallace_hussain`で使う）。
- **`cov_type`連動**: 補助回帰のWald検定の共分散はRE本体の`cov_type`に対応させる
  （専用オプションは設けない）。`cov_type="cluster"`ではcluster-robust版（Wooldridgeの
  robust Hausman検定）になり、既定の`cov_type="classical"`では帰無仮説のもとでREが完全に効率的
  （等分散・系列無相関）という前提の古典版になる。前提が崩れる場合にclassical版は
  サイズが歪みうる。

  | RE本体の`cov_type` | 補助回帰の共分散 | `plm`の参照 |
  |---|---|---|
  | `classical` | OLSの`CovType::Classical`（`AuxiliaryFit`） | `phtest(method = "aux")` |
  | `hc1`/`hc2`/`hc3` | OLSの`CovType::Hc1`/`Hc2`/`Hc3`（`AuxiliaryFit`） | `vcovHC(method = "white1", type = "HC1"/"HC2"/"HC3")` |
  | `cluster` | `panel_cluster_cov_params`を補助回帰に適用（`cluster`列） | `vcovHC(method = "arellano", type = "sss")` |
  | `dk` | Driscoll-Kraay（`panel_driscoll_kraay_cov_params`を補助回帰に適用） | `vcovSCC(maxlag = dk_bandwidth, type = "HC1")` |

  - **補助回帰とRE本体の`cluster`・`dk`は同じfixest型の補正を使う**（同一の`REResult`内で補正式を
    混在させない）。違うのは補助回帰が別の回帰（説明変数`2k+1`個）である点だけ。
  - **`cluster`に`effects`の先頭以外を指定した場合**: `plm`がクラスターにできるのはgroup/timeのみで
    リファレンスが無い。式自体はOLS本体の`CovType::Cluster`（statsmodelsで検証済み）と同じ
    ため計算して値を返す（`plm`との照合はentityクラスターのみ）。
  - **`dk`のバンド幅**: RE本体と同じ解決規則（`dk_bandwidth`、省略時
    `floor(4*(T/100)^(2/9))`）。スケールは補助回帰の`(t_periods/(t_periods-1))×
    ((n-1)/(n-k_aux))`（RE本体のDkと同じfixest型補正。Wald検定の分母自由度も
    `t_periods-1`に揃える）。カーネル（`dk_kernel`）もRE本体と同じ。
  - 統計量の定義（Wald統計量）は`cov_type`によらず一定で、Wu-Hausman（IV、F版）とは異なる。
  - **`dk`のハウスマン検定は帰無仮説が真でも過剰に棄却することがあるが、挙動は変えず公開ドキュメントに
    書くだけにする**（`docs/methods/re.md`「Hausman test with Driscoll-Kraay」）。原因は2つ。
    (1) `Ŝ`を`T`個の時点スコアから作るので、`χ²`が`k`次元の共分散の推定のばらつきを織り込まない
    （全体F検定にも共通）。(2) 時点スコアの和が正規方程式で0になるため、個体内で時間一定の成分が
    `Ŝ`に入らず、between方向の分散を個体内の時間変動から推し量る。個体効果の分散が説明変数に依存すると
    `T`を増やしても直らない（`N=100`・`T=200`で棄却率0.23〜0.27）。
  - **採らなかった対処**: 参照分布の差し替えは、(1)は直る（時点スコアがiid正規の条件でシミュレートした
    臨界値なら、独立同分布の設計で約5%）が(2)が残り、検出力が低く、`plm`・全体F検定と揃わなくなる。
    `T > 2k`の要求は効果がない（`T=12`・`k=5`で0.63のまま）。`dk`だけ検定を`None`にする・個体クラスターで
    計算するのは公開している挙動の変更で、クラスターも横断面の依存があると過剰棄却する。
  - `cluster`ではクラスター数`G`が補助回帰の傾き係数の数`2k`を超える必要がある
    （RE本体は`G > k`で足りるため、RE本体が成功してもfitが失敗しうる）。
  - `dk`の`dk_kernel="qs"`も、補助回帰の傾き係数の数でバンド幅の上限を調べる（`validate_dk_rank`、
    `stage=HAUSMAN_REGRESSION`。RE本体の上限より最大2倍厳しい）。本体の傾きの数だけでは、補助回帰の
    共分散がほぼ特異な入力が通り、統計量が爆発する（帰無仮説が真の模擬データ、`T = 40`・説明変数5個・
    `L = 9`で、χ²の5%臨界値に対する中央値が5倍・最大282倍。Bartlettは1.2倍・8倍）。
- **`None`になるのは検定できる傾き係数が無い場合のみ**（時間変化のある列が無い、または残りがすべて
  別名の列のとき。説明変数がすべて時間不変の場合や、全ての時間変化列の個体平均を加えた場合に
  発生する。`x=[]`は拒否される）。補助回帰のランク落ち・Wald検定の特異性など、計算自体が成立しない場合は
  `hausman_*`を`None`にせず`RE.fit()`が失敗する（設計行列の多重共線性でエラーにするのと
  同じ方針。HC2・HC3の補助回帰にレバレッジが1の行があるときの`UNIT_LEVERAGE_OBSERVATION`も同じ）。ロバストに
  検定するのは対象の`k×k`ブロックだけなので、補助回帰の係数全体の共分散が極端に悪条件でも、そのブロックが
  良条件なら成功する。ロバスト共分散が構造的に特異になる場合が典型で、`cluster`ではクラスター数`G`が
  補助回帰の傾き係数の数（`X*`の全傾きと、別名を除いた`X̃`の和。時間不変の列も別名も無ければ`2k`）以下
  （`ValidationError`、OLSの`InsufficientClustersForInference`と
  同じ事前検証）、`dk`では時点数`T`がRE本体の傾き係数の数`q`（時間不変の列も数える。ハウスマン検定の対象より
  多いか同数）以下（`T <= q`、`ValidationError`、全体F検定の条件。
  DK共分散のrankは`T-1`以下のため。FEのF検定と同じ事前検証
  `PanelError::InsufficientDkPeriodsForInference`。数値的な特異性判定に任せると、理論上0の固有値に乗る
  丸め誤差が閾値を超えて巨大な無意味な統計量を返しうる。`T=6`・`k=6`で約3回に2回すり抜けることを実測）。RE本体は成功する入力でも、`cov_type="cluster"`で
  `G <= 2k`の場合はfitが失敗するため、`cov_type="classical"`等を指定するか
  クラスター数を増やす。singleton entity等による内部1-way FE推定の失敗は、
  分散成分（σ_ε²）推定が先に失敗するため`RE.fit()`自体が失敗する（時間不変変数は
  内部FE推定に渡さないので失敗の原因にならない）。
- **`fit()`中のピークRSS**: REの`fit()`のピークはハウスマン検定の補助回帰（設計行列`[1, X*, X̃]`の`2k+1`列にQRの格納と`Q`が載る）にある（n=100万・k=5・一方向で、エンジンのライブヒープのピークが約65列、1列=8MB）。次の2つで下げた。(1) 準偏差変換後の`y`・`x`の`Vec`は`OlsInput`を作った後で解放し、最終回帰・共分散・ハウスマン検定は`estimator.input()`の列を借りる（同じ列を二重に持たない）。(2) classicalのハウスマン補助回帰は`AuxiliaryFit::fit_without_q`で`Q`を組み立てず、`Q'y`と残差をHouseholder列から求める。classicalのmeatは`σ²I`で`Q`の行を読まないため。HC1〜3・クラスター・DKは`Q`の行が要るので従来どおり`Q`を作る。(2)の統計量は`Q`を作る版と丸め誤差の範囲（相対`1e-10`以内）で一致する。ハーネス（`performance/compare_re.py`、n=100万・k=5・engine単独）のピークRSSは、classicalで約860→約750MB、HC1・クラスターで約865→約825〜840MB。Pythonの結果は`ReEstimator`を保持しない（値をコピーして`fit()`の最後に手放す）ので、結果の寿命の保持は無い。
- **`Var(β_FE)-Var(β_RE)`の二次形式（教科書の形のハウスマン統計量）は採らない**: 非正定値になりえ、
  `abs()`で隠すと負の二次形式が「大きな正の統計量」に化ける。

### 3.8 engine_pybind: エラー変換

`fe-spec.md`「engine_pybind: エラー変換」と同じ`PanelError` → `PyErr`変換（`panel_error_to_
pyerr`、FE/RE共有）を使う。RE固有の追加バリアントは`EffectGroupsTooFew`・
`EffectGroupsNotAboveCoefficients`（個体・時点の数の不足。専用の`code`で`ValidationError`）と、
`BetweenRegressionFailed`（between回帰の失敗）・`QuasiDemeanedRegressionFailed`（最終的な準偏差変換後の
委譲回帰の失敗）。後の2つはいずれもFEの`WithinRegressionFailed`と同じく内側の`LeastSquaresError`の
分類に従う（特異行列等なら`ComputationError`、それ以外は`ValidationError`）。

## 4. テスト

- Python主リファレンス: `linearmodels.RandomEffects`（`fit(small_sample=True)`、classical/hc1。
  バランスパネルでは既定と同じ値）。Rクロスチェック: `plm`（`model="random"`、
  `benchmark/panel/run_plm_benchmark.R`）。
- **`residuals`**: 準偏差変換後の回帰の残差`y* - X*b = σ_ε·Ω^(-1/2)(y - Xb)`で、推定した変量効果を除いた値
  （`y - Xb`ではない）。1-way・バランスな2-wayは`plm`の`residuals(model)`と、1-wayは`linearmodels`の
  `RandomEffects.resids`（`small_sample=True`）と行ごとに機械精度で一致する（`re_residuals.json`、
  `tests/panel/test_re_residuals.py`）。不均衡な2-wayは`plm`が変換前の`y - Xb`を返すので参照にならず、
  密な`Ω^(-1/2)(y - Xb)`と比べる（`σ_ε·Ω^(-1/2)`は、バランスな場合の閉形式の準偏差変換`θ₁・θ₂・θ₃`を
  不均衡に一般化したもの）。
- **不均衡パネルの1-way**: `plm`（分散成分・θ・係数・全`cov_type`の標準誤差・F統計量・ハウスマン検定）と
  `linearmodels`（`small_sample=True`、classical/hc1の分散成分・θ・係数・標準誤差・F統計量・
  within/overall R²。`re.json`の`unbalanced`・`time_invariant_unbalanced`・
  `time_invariant_multi_unbalanced`・`wagepan_unbalanced`）の2つと機械精度で比べる。
  `linearmodels`の既定（`small_sample=False`）はσ_u²の式が違う（3.1節）。`rsquared_between`は
  `linearmodels`が重み付けしないため比べない（3.6節）。さらに独立のクロスチェックとして、`plm`の分散成分（`ercomp`の`sigma2`）から密な`Ω = σ_ε² I + σ_u² ZZ'`を
  組んだ`statsmodels.GLS`で、係数・classicalと個体クラスターの標準誤差・係数の分散共分散行列・
  傾きのF検定を比べる（`re_gls.json`・`re_gls_cov.json`、`tests/panel/test_re_gls.py`）。不均衡の
  実データは、wagepanから個体IDの4での余りで行を落とした`wagepan_unbalanced`（観測数2・4・7・8）を
  `plm`と全`cov_type`・ハウスマン検定・分散成分で比べる（`re_crosscheck.json`）。statsmodelsの`GLS`は`Ω⁻¹`のCholesky分解で白色化し、本実装の準偏差変換
  （`Ω^{-1/2}`に比例）とは個体ごとの直交変換だけ異なる。classicalと個体クラスターの共分散はこの変換で
  変わらないが、HC1〜HC3は観測ごとのスコアが変わるため比べられない。σ_u²そのものの参照は`plm`と
  `linearmodels`（`small_sample=True`）で、手計算（`tests/support/panel/_re_oracle.py`の`swamy_arora_one_way_sigma2_u`、`plm`と同じ定義の式を
  観測ごとの行列で書いたもの）は補助の検算。
- **【例外】** `cov_type="cluster"`/`"dk"`の標準誤差・推論統計量は
  `linearmodels`ではなく`plm`を正とする（本実装のStata・R型の補正（3.4節参照）が、`linearmodels`独自の
  `n/(n-k)`補正と違うため）。参照値は`plm::vcovHC(method = "arellano",
  type = "sss")`（cluster）・`plm::vcovSCC(maxlag = <bandwidth>, type = "sss")`（dk。バンド幅は
  本実装の既定式`floor(4*(T/100)^(2/9))`で求めた値を明示的に渡す）で、`plm`はz検定のため
  t統計量・p値・信頼区間は`plm`の標準誤差から本実装と同じt分布（自由度clusterは`G-1`、
  dkは`T-1`）で計算し直す（この自由度の選択自体は本実装と同じ規約の手計算で、独立検証が
  及ぶのは補正係数込みの標準誤差まで）。clusterの`G-1`のみ、plmの準偏差変換済みデータに
  statsmodelsのクラスターロバストOLS（`use_t=True`）を当てた値でも検証する
  （`re_statsmodels_cluster.json`、バランス・不均衡パネル）。dkの`T-1`はstatsmodelsに
  同じ規約がなく第2リファレンスがない。`classical`/`hc1`は引き続き`linearmodels`と
  数値一致で検証する。
  `cluster`に`effects`の先頭以外の列を指定する場合は、`plm::vcovHC`がgroup/timeしかクラスターに
  できないため、`plm`の準偏差変換済み設計行列・応答に`lm` + `sandwich::vcovCL(type = "HC1",
  cadjust = TRUE)`を当てた値を参照値にする（entityクラスターでは`vcovHC(arellano, sss)`と
  機械精度で一致を確認済み）。クラスター不均衡（サイズ[2,3,5,10,30,50]）と、境界の成功パス
  （ハウスマン検定の補助回帰が`G > 2k`を要するため`k=1`・`G=3`）を持つ。
- 許容誤差: Classical/HC1は`linearmodels`と相対誤差`1e-8`（`tests/support/common/_tolerances_panel.py`の
  `re_reference`。実測は`1e-9`〜`1e-14`程度、不均衡パネルも同じ水準）で数値完全一致。Cluster/DK・
  HC2/HC3の`plm`クロスチェックは、標準誤差・推論統計量・F統計量を全シナリオ`1e-8`で
  比べる（`tests/support/common/_tolerances_panel.py`の`re_crosscheck.rtol`）。不均衡パネルも`plm`自身のREと
  機械精度で一致し、clusterの`G/(G-1)`欠落（seに約1.3%）のような補正式の取り違えも検出できる。
- **ハウスマン検定は`plm::phtest(method = "aux", effect = "individual", vcov = ...)`のみを参照値と
  する例外規定**（`linearmodels`のソースに`hausman`という文字列が一切登場せず専用実装が
  無いことを確認済み。通常の「Python主リファレンス＋Rクロスチェック」の2系統検証の例外）。
  バランス・不均衡パネルとも機械精度で一致する。`cov_type`別
  （`benchmark/panel/run_plm_hausman_benchmark.R`）に全6種を照合し、ロバスト共分散が構造的に
  特異なシナリオ（`many_regressors`のcluster/dk）は`fit()`が`ValidationError`/`ComputationError`で
  失敗することを確認する。
- **`variance_method`（Wallace-Hussain・Amemiya。不均衡の1-wayはSwamy-Aroraも）**: 参照実装は`plm`
  （`random.method = "walhus"`・`"amemiya"`・`"swar"`）のみで、`linearmodels`には無い（単一リファレンスの
  例外。不均衡の1-wayのSwamy-Arora自体は、既定の`variance_method`として`re.json`で
  `linearmodels`（`small_sample=True`）とも比べる）。観測数が等しく時点がずれたパネルの
  Swamy-Arora（`ow_equal_counts_shifted_time_swamy_arora`）は、トレース形が閉形式に一致するため
  `plm`と一致することを固定する。`tests/panel/test_re_variance_method.py`が、
  `re_variance_method.json`（`benchmark/panel/fixtures/generate_re_variance_method_fixtures.py`、1-wayは
  バランス・不均衡（トレース項の式）・準バランス・時間不変の列・時点間のみ変わる列・実データ、2-wayは
  バランス）の分散成分・θ・係数・標準誤差・F統計量・ハウスマン検定を代表ケースで全`cov_type`照合し、
  plmと同じ定義の式を観測ごとの行列で書いた手計算（`tests/support/panel/_re_oracle.py`）とも比べる。許容誤差は
  `tests/support/common/_tolerances_panel.py`の`re_variance_method`（機械精度。絶対年の列を含む入力のみ丸め誤差が拡大する統計量で
  `1e-6`）。手計算との照合は全ケース×全`cov_type`で行い、plmの準偏差変換済みデータへのstatsmodels
  OLSで対数尤度・AIC・BICとクラスターロバスト推論（`G-1`の自由度）を全ケースで照合する（パネル固有R²は
  手計算だけが参照）。個体効果なし・時点効果なしのDGPで`σ_u²`・`σ_λ²`が0に切り上げられる場合
  （θ=0、GLSがプールドOLSに退化）も、バランス・不均衡の1-wayと2-wayでplmと照合する。観測数が
  等しく時点がずれたパネルは、plmと値が異なること（本実装は閉形式、plmはトレース形）自体を固定する。
  拒否する入力（Amemiyaとwithin変動の無い列。複数列・全列・実データ・2-wayを含む）はフィクスチャを持たず
  例外だけを確かめる。不均衡の1-wayのWallace-Hussainで`σ_ε²`が負になる入力（`ComputationError`）と、
  個体数が傾き係数の数+1のとき`swamy_arora`だけが失敗することも固定している。不均衡パネルの
  相関ランダム効果（Mundlak型）の`swamy_arora`は、`plm`が特異で失敗するため手計算だけが参照
  （`Case.hand_only_methods`）。
- **時間不変の説明変数**: 主リファレンスは`plm`（`re_time_invariant.json`、`tests/panel/test_re_time_invariant.py`。
  手計算とも比べる）。`linearmodels`（7.1）も時間不変の列をwithin回帰の自由度に数えないので、一部のシナリオは
  classical/hc1で`re.json`とも比べる。ハウスマン検定は`run_plm_hausman_tilde_benchmark.R`が補助回帰を再現した
  値が参照で、between/overall R²は`plm`に相当する統計量が無く、定義どおりの独立な計算と比べる。
- **バランスの2-way（単一リファレンスの例外）**: `linearmodels`は2-way REを持たないので、参照は`plm`
  （`effect = "twoways"`・`random.method = "swar"`）だけ（`re_two_way.json`、
  `tests/panel/test_re_two_way_reference.py`）。全`cov_type`で係数・推論統計量・F統計量・分散成分・3つのθ・
  ハウスマン検定を比べる。ハウスマン検定は補助回帰を再現して`X̃`を名前で選んだ値（3.7節）。対数尤度・AIC・BIC・
  パネル固有R²は`plm`が持たず`plm`の係数からの手計算（独立性は限定的）で、対数尤度・AIC・BICは`plm`の重みで
  変換したデータのstatsmodels OLSとも比べる。説明変数がすべて一次元でしか変わらない入力は`plm`が失敗するため、
  手計算（`tests/support/panel/_re_oracle.py`）だけが参照。許容誤差は`tests/support/common/_tolerances_panel.py`の
  `re_two_way`（機械精度。絶対年の列を含む入力の丸め誤差に敏感な統計量だけ緩める）。
- **不均衡の2-way**（重複行を含む）: `plm`の`vcov`・F統計量・`phtest`が使えないので参照を3つに分ける
  （`re_two_way_unbalanced.json`・`re_two_way_unbalanced_cov.json`、`tests/panel/test_re_two_way_unbalanced_reference.py`、
  生成は`benchmark/panel/fixtures/generate_re_two_way_unbalanced_fixtures.py`）。
  ① `plm`: 3法の係数・分散成分・`theta`、およびDriscoll-Kraay（`plm`の分散成分から密な行列の固有値分解で対称平方根を作って
  変換した列に、`plm`のpoolingモデルの`vcovSCC`を当てる。ハウスマン検定は`w`列を足した補助回帰のWald）。
  ② 独立な手計算（`tests/support/panel/_re_oracle.py`）: 同じ密な固有値分解の変換に、classical・HC1〜HC3・clusterは
  statsmodelsのOLS、DKはnumpy（カーネルの重みはlinearmodelsの関数）。分散成分は二乗和の期待値
  `Σ_c σ_c² ‖F R D_c‖²`を観測数×観測数の行列で直接書いて解く（`plm`のトレース形は使わない）。全統計量・全`cov_type`・
  3法を比べ、`cluster`の別列・時点クラスター、`dk_time`の別列、カーネル（Bartlett・Parzen・QS）・バンド幅・
  `confidence_level`も照合する。重複行は`plm`が受け付けないので②だけが参照。非連結パネルの`N + T - 1`は
  `rank(D) - (N + T - 1)`の補正を`w`行の`σ_ε²`に足して合わせる。
  ③ statsmodels: 密な`Ω`を`sigma`に渡した`GLS`（係数・classicalの標準誤差・F統計量）と、変換後のデータの`OLS`
  （対数尤度・AIC・BIC）。観測数×観測数の分解が重い（`wagepan`で約20秒）ので、③と「`plm`の分散成分を手計算に
  与える」検算は合成データだけ。
  データは`benchmark/panel/datasets.py`の`re_two_way_unbalanced_panels`（欠落率の低・高、ほぼ非連結・非連結、観測数の偏り、
  合成の各シナリオを間引いたもの、片方の次元でしか変わらない列、絶対年、Mundlak型、重複行）と不均衡版`wagepan`
  （`educ`ありは`plm`の`swar`が丸め誤差で`σ_ε²`をずらすので`wallace_hussain`だけ`plm`と照合し、`educ`なしは`swar`も照合。
  年は`plm`のbetween回帰が特異になるので1980年からの年数）。
  `plm`が失敗するMundlak型の`swar`は手計算だけが参照。DKは時点数が傾き係数の数以下だと推定できない。
  許容誤差は`re_two_way_unbalanced`（機械精度。実測最大`1.3e-9`、`wagepan`の時点の重みは`7.4e-9`で`1e-7`、
  絶対年は`1.5e-8`で`1e-7`）。依存の独立性の限界: 密な逆平方根（`dense_two_way.py`）は`plm`用データの準備と手計算が共有する。
  バリデーション（`tol`・`max_iter`・次元の上限・非収束・`amemiya`の拒否・負の`σ_ε²`・モーメントの特異・不均衡での共線・完全適合・
  自由度・クラスター数・DK時点数）は`tests/panel/test_re_two_way_validation.py`。
- `aic`/`bic`は`estimator()`（内部`OlsEstimator`）からそのまま取得するため、FEのような
  Rクロスチェック限定の例外は無く`linearmodels`と直接比較できる。

## 5. 未実装・未対応

- **nullモデルの観測数1の群**: 内部のFE推定を使うため、`x=[]`でも`SingletonGroup`になる。混合モデルの
  ソフトウェアは観測数1の群を受け付けるので、受け付けるには分散成分の推定を内部FEから切り離す必要がある。
- **説明変数がある場合・2-wayの級内相関**: `icc`は`None`。条件付きの級内相関や、時点の分散を含めた割合は
  定義が複数ある（`sigma2_*`から計算できる）。
- **不均衡の2-wayの未確認事項**: Wansbeek and Kapteyn (1989)の推定量との対応。分散比が`1e14`を超えて
  `TWO_WAY_TRANSFORM_SINGULAR`になる手前の領域の精度（小さいパネルで`1e14`までは2-way FEに理論どおり近づくことを
  確認済み）。非連結パネルの分散成分の期待値が不偏でないこと（`N + T - 1`の選択、3.1.3節）。分散成分の内部FEと
  分散ゼロ判定で`x`の交互射影を2回回している（時間は未計測）。
- **個体と時点の2-way clustering**: クラスターは1列だけ（FE/RE共通、`panel-common.md`3.2節）。
