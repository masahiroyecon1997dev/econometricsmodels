# FE 仕様書

FE（固定効果パネル回帰、within推定）の確定済み仕様。`engine/src/panel/fe.rs`（ファサード）・`engine/src/panel/fe/`（共通基盤は
`engine/src/panel/common.rs`）・`engine_pybind/src/panel/fe.rs`・
`python_package/econometricsmodels/panel/fe.py`として実装済み。FE/RE共通の設計判断（`effects`の
引数設計、結果フィールドの共通コア、`cov_type`のサポート対象・デフォルト、内部実装の
共通化方針、リファレンス実装・テスト方針）は
[`panel-common.md`](./panel-common.md)を参照し、本ドキュメントには
FE固有の内容のみを記載する。

## 1. API引数

3層構成: `FE(data, y, x, effects, options=options).fit() -> FEResults`（python_package）→
`fit_fe(data, y, x, effects, options) -> FEResult`（engine_pybind）→ `FeEstimator::fit`
（engine、within変換したデータの設計行列を`OrthonormalDesign::new_checked`でQR分解し、`β̂ = R⁻¹Q'ỹ`を求める）。

- `y: str`、`x: list[str]`はOLSと同じ。`effects: list[str]`は独立の必須引数（`y`/`x`と同格、1〜5要素。1要素=1-way、
  2要素=2-way、3要素以上=高次元。`effects[0]`が個体、`effects[1]`が時点、3つ目以降は同一性だけのキー）。6要素以上は`EFFECTS_TOO_MANY`
  （`ValidationError`）。`FEOptions`に`time`は無い（理由は`panel-common.md`1.1節）。
- `FEOptions`（`#[pyclass]`）:

  | フィールド | 型 | デフォルト | 説明 |
  |---|---|---|---|
  | `cov_type` | `str` | `"classical"` | `"classical"` / `"hc1"`〜`"hc3"` / `"cluster"` / `"dk"`（大小無視）。OLSと異なり`"hc0"`は非対応（`FeCovType` enum自体が持たない、専用エラーメッセージで弾く） |
  | `confidence_level` | `float` | `0.95` | |
  | `cluster` | `str \| None` | `None` | クラスターのグループキー列名。`cov_type="cluster"`では必須（未指定は`CLUSTER_REQUIRED`。`effects`の列は借用しない。`panel-common.md`参照）。他の`cov_type`で指定すると`ValidationError` |
  | `dk_time` | `str \| None` | `None` | DK HACの時点列（`cov_type="dk"`では必須、未指定は1-way・2-wayとも`ValidationError`）。`effects`とは独立で、2-wayでも常にこちらがDK計算に使われる（`effects`の列は借用しない）（固定効果は四半期、DKは年次、等も指定できる）。`cov_type="dk"`以外で指定すると`ValidationError` |
  | `dk_bandwidth` | `float \| None` | `None` | DK HACのバンド幅（時点数`t`ベース、OLSの`hac_bandwidth`とは基準が違うため別名）。`[0, t-1]`で、非整数は`dk_kernel="qs"`だけ（3.3節）。省略時は`floor(4*(t/100)^(2/9))`で自動計算。`cov_type="dk"`以外で指定すると`ValidationError` |
  | `dk_kernel` | `str \| None` | `None` | DK HACのカーネル。`"bartlett"`（`None`も同じ）/ `"parzen"` / `"qs"`（大小無視、別名なし）。`cov_type="dk"`以外で指定すると`ValidationError` |

- **`include_intercept`は無い**: withinの変換で切片が構造的に消えるため、OLS/WLS/IVと異なり
  このオプション自体が意味を持たない（`FeEstimator::fit`は`OlsInput::from_columns`を常に
  `include_intercept=false`で作る）。
- **`x`は空リストを許容しない**: 固定効果のみのモデル（`k=0`）は個体・時間固定効果によるyの分解という
  別の操作で、説明変数ゼロは因果推論として意味を持たないため。**この検証は`engine_pybind`層のみ**
  （`build_fe_input`の`validate_role_non_empty`）。`engine`側（`FeInput::from_group_codes`・
  `FeEstimator::fit`）はk=0を受理する（`FeEstimator::fit`は`OlsEstimator`を経由せず、0列も受理する
  `OrthonormalDesign`（QR）を直接使う。REの最終回帰は定数列を含むので`k=0`にならない）。
- 列名を受け取る引数は`effects`/`cluster`/`dk_time`のいずれも`_col`サフィックスを
  付けない（`y`/`x`と同じ規約）。`dk_time`は`cov_type="dk"`の値を接頭辞にした名前。
- **2-wayは不均衡パネルも扱う**（組合せが欠けてよい）。同じ`(effects[0], effects[1])`が複数の行にあってもよい
  （`effects`の列は州と郡のような組合せでもよく、entity/timeの意味を持たない）。重複は検査しない。
  バランスパネルの判定は「`n_obs == 個体数 * 時点数`かつ重複なし」（`covers_every_combination`。重複と欠落が
  相殺して行数が`N × T`に一致する入力もバランスとは見なさない）で、バランスのときだけ閉形式、それ以外は
  交互射影（重複する行も不均衡の一種）。2-way REも
  同じ判定で、GLS変換の閉形式（バランス）と不均衡の経路を分ける（`re-spec.md`）。1-wayは不均衡パネルも
  無条件でサポートする。
- **1-wayは個体と時点の組の重複を検証しない**。1-wayには時点の列が無く、組という概念自体が
  ないため（個体内の観測の並びと数だけが意味を持つ。同じ行が重複していても各行は独立な
  観測として扱う）。`cov_type="dk"`と`dk_time`を併用する場合も、重複する`(effects[0], dk_time)`は
  検証せず、DKの時点ごとのクロスセクション和でそのまま二重に数える。重複を弾くかどうかは
  利用者側の判断とし、検証は追加しない（意図した挙動）。
- **singletonは自動除外せず常に`ValidationError`**（`validate_no_singleton_groups_one_way`/
  `_two_way`。within変換の前に生の`effects`の列を直接見て検出し、下流の特異行列エラーと
  して偶発的に検出される形にはしない）。2-wayは個体・時点双方を対称に検出する（両方
  該当時は個体側を報告）。エラーの`argument`は`"effects"`で、どの列かは`column`に入る
  （`SINGLETON_GROUP`の`group`はsingletonの値、`n_dropped_rows`は取り除くことを繰り返したときに落ちる行の総数で、
  2-wayでは個体のsingletonを落とすと時点のsingletonができる連鎖を含む。行は自動では落とさず、利用者が判断する）。
- **生の値が全ての行で同じ説明変数は`ValidationError`（`REGRESSOR_CONSTANT`）**、被説明変数が全ての行で同じなら
  `OUTCOME_CONSTANT`（`has_no_variation`の相対閾値）。固定効果を除く前に分かる事実なので、除いた後の分散ゼロと分ける。
- **within変換後に分散ゼロになる説明変数は`ValidationError`**（`validate_no_zero_variance_
  regressors`。時間不変変数（1-way）・2-wayでtime FEと完全共線な列を同じロジックで検出する。
  閾値は絶対値ではなく相対値: 変換前の元の列の最大絶対値×観測数×`f64::EPSILON`と比較する）。
- **被説明変数にwithin変動が残らなければ`ValidationError`（`OUTCOME_CONSTANT_WITHIN_ENTITY`）**:
  `y`がどの個体内でも定数（1-way）、または個体効果と時点効果だけで説明される（2-way）と、
  within変換後の`y`は0になり固定効果が説明するものが残らない。説明変数と同じ
  `column_is_zero_variance`の相対閾値（変換前の`y`の最大絶対値×観測数×`f64::EPSILON`）で判定する
  （`0.1`を3回足して3で割ると丸め誤差が残るため、厳密な等値では見逃す）。説明変数の検査の後に行う。
- **完全フィットは`ComputationError`（`PERFECT_FIT`）**: within回帰の残差平方和が、within変換後の
  `y`の総平方和（非中心化の$\sum\tilde y^2$）の`k·ε`倍以下だと、標準誤差とF検定が定義できない
  （`ols-spec.md`3.3節と同じ判定、`is_perfect_fit`）。`PanelError::WithinRegressionFailed`に包んで
  共分散・F検定より前に止める（`stage`は`WITHIN_REGRESSION`）。
- 欠損値（null・NaN/無限大）は常にエラー（方針は[`docs/guide/validation.md`](../guide/validation.md)）。`include_intercept`が無いため`"const"`列との衝突検証も
  無い。

## 2. 結果構造体

`FEResult`（`#[pyclass]`）が公開する項目: `params` / `std_errors` / `test_stats`（**t検定**） /
`p_values` / `conf_lower` / `conf_upper` / `param_names`（切片なし） / `residuals` /
`dep_var_name` / `n_obs` / `df_resid` / `df_model` / `n_groups`（`dict[str, int]`、`effects`の列名→グループ数、`effects`の順） / `cov_type` / `dk_bandwidth_used` / `dk_kernel_used` / `f_statistic` /
`f_p_value` / `f_df_num` / `f_df_denom`（`(k, df_resid)`、`k=0`で`f_statistic`/`f_p_value`ともども`None`） / `log_likelihood` / `aic` / `bic` / `r_squared_within` / `r_squared_between` /
`r_squared_overall`。

**`residuals`の定義**: 全ての`effects`の効果を除いた残差`y - Xb - α̂`（within回帰の残差。`y`と同じスケール）。
`y - Xb`ではない。`fixest`の`resid`・`linearmodels`の`PanelOLS.resids`と同じ値で、多元FEは`fixest`と行ごとに
照合している（`fe_multi_way`）。FEIVの構造残差も、効果を除いた値（`docs/spec/fe-iv-spec.md`）。

- **`dk_bandwidth_used`**: `cov_type="dk"`のとき実際に使われたバンド幅（`dk_bandwidth`明示指定ならその値、
  未指定なら`resolve_dk_bandwidth`が`floor(4*(t/100)^(2/9))`で解決した値、`t`は`dk_time`のユニーク数）。
  `dk`以外は`None`。OLS/IVの`hac_bandwidth_used`とは基準が観測数`n`でなく時点数`t`のため別名にしている。
  整数値でもカーネルによらず`float`（カーネルで型が変わると扱いにくい）。
- **`n_clusters`・`cluster_used`**: `cov_type="cluster"`のとき`cluster`列のクラスター数`G`と列名（それ以外は`None`）。
  `stat_df`は`G-1`で、`G`は`panel_cov_params`が検証して返す値をそのまま保持する（`effects`の列でなくても同じ）。
- **`dk_kernel_used`**: `cov_type="dk"`のとき使われたカーネルの名前（未指定でも`"bartlett"`が入る）。
  `dk`以外は`None`。`dk_bandwidth`の意味がカーネルで変わる（下記3.3節）ので、結果だけで読めるようにする。
- **`n_groups`は`effects`の列名をキーにした`dict[str, int]`**（`effects`の順。項目数は`effects`の
  列数）: `FEResult`は`effects`（列名）と`group_counts`（件数）を保持し、`n_groups` getterで`dict`にする。
  件数は`FeEstimator::n_groups()`（`fit`が吸収した次元ごとの水準数）から取り、数え直さない。固定の
  `n_entities`/`n_periods`ではなく列名キーにした理由は`panel-common.md`2.1節。REの`n_groups`も同じ定義
  （`re-spec.md`2章）。
- **`FeEstimator`は`OlsEstimator`を保持しない**: 係数・残差・`(X̃'X̃)⁻¹`・適合度は
  直交座標のQR（`β̂`・残差・`M̃`）から、`std_errors`/`test_stats`/`p_values`/
  `conf_lower`/`conf_upper`/`df_model`/`df_resid`/`f_statistic`/`f_p_value`/`aic`/`bic`/
  `r_squared_*`は`cov_type`・パネル自由度調整を反映してFE自身が計算する。素の最小二乗の
  `df_resid = n - k`を前提にした統計量を使うと、`neffects`が反映されない。
- **`fixed_effects()`（固定効果自体）は`fit()`の戻り値本体に含めず別メソッド**（IVの
  `first_stage()`と同じ「追加結果は別メソッド」方針）。`FEResult`は非公開フィールドの
  `LazyFixedEffects`で推定量を`Arc`に持ち、初回の`fixed_effects()`かpickleのときに
  `FeEstimator::fixed_effects()`を計算して保持する（`Arc`で共有するので`FEResult`は`Clone`を
  派生できる。`panel-common.md`4.7節）。
- `summary()`は実装しない（structured-data-only出力方針）。
- python_package層（`FEResults`）: `params`/`std_errors`/`test_stats`/`p_values`/`conf_int`は
  係数名→値の`dict`。`params_table()`は行指向`list[dict]`（キーは`param_name`/`param`/`std_error`/
  `test_stat`/`p_value`/`conf_lower`/`conf_upper`、OLSと同じ）。

## 3. 内部実装の計算仕様

### 3.1 within変換

polarsではなく`engine`側は抽出済みのコード（`GroupCodes`）を直接扱う。1-wayとバランスな2-wayは
`quasi_demean_column`（θ=1固定、[`re-spec.md`](./re-spec.md)3.2節参照）を使う。バランスの判定は
`covers_every_combination`（`n == N×T`かつ全組合せがちょうど1回。同じ組合せが重複する行は許すが、その入力は
組合せが欠けるので必ず不均衡側に入る）。3次元以上は、バランスでも閉形式が無く、常に交互射影で計算する
（`within_transform_multi_way`）:

- **1-way**: `quasi_demean_column`を1回呼ぶだけ（`ỹ_i = y_i - ȳ_i.`）。
- **2-way**: 閉形式の二重デミーニング`ỹ_it = y_it - ȳ_i. - ȳ_.t + ȳ..`を直接計算するのでは
  なく、「entityでquasi-demean（θ=1）→ その結果をtimeでquasi-demean（θ=1）」という2段階の
  `quasi_demean_column`呼び出しで実装している。バランスパネルではこの2段階が閉形式と厳密に
  一致する（独立検算のproptestでも検証している）。時点のキー未指定は
  `PanelError::TwoWayRequiresTime`。
  - **導出**: エンティティ数`N`・時点数`T`のバランスパネル（`n=NT`）で、entity-demean後の列を
    `e_it = y_it - ȳ_i.`とすると、`(1/N)Σ_i e_it = ȳ_.t - (1/N)Σ_i ȳ_i. = ȳ_.t - ȳ..`
    （各エンティティの観測数がすべて`T`なので`(1/N)Σ_i ȳ_i. = ȳ..`が成り立つ）。`e_it`を
    timeでquasi-demeanすると`e_it - (ȳ_.t - ȳ..) = y_it - ȳ_i. - ȳ_.t + ȳ..`となり閉形式と一致する。
    不均衡パネルでは`(1/N)Σ_i ȳ_i. ≠ ȳ..`となりうるためこの等式が成り立たない。
- **不均衡な2-wayと3次元以上**（全組合せがそろわない、または3列以上）は、各次元（`effects`の列）の水準平均を順に引く**交互射影**
  （`shared/alternating_projections`）で、全ダミー変数への最小二乗の残差を求める。
  - 収束判定は、1回の掃引で引く水準平均の絶対値の最大が`tol × 尺度`以下。尺度は第1掃引で水準を除いた後の
    列の絶対値の最大で、水準の大きい列でもグループ内の変動に対する相対精度になる（下限は元の列の
    最大値の`16ε`倍）。2掃引ごとにIrons–Tuck加速を入れる。上限は`max_iter`（1〜10000、既定10000）掃引で、
    届かなければ`ABSORPTION_NOT_CONVERGED`（`ComputationError`）。つながりが細い鎖状のパネルは掃引回数が
    鎖の長さの2乗に比例して増える（長さ20で約900、50で約6000、200で約86000）。
  - 掃引で残る誤差は、隣り合う掃引の変化量の比`ρ`から`変化量 · ρ/(1−ρ)`と見積もり（`Projected::error_bound`）、
    分散ゼロ・定数のy・完全適合の判定しきい値に足す（`column_is_zero_variance_with_noise`）。緩い`tol`はこの
    検出も粗くする。
  - 連結成分（水準を頂点、行を辺とするグラフ。次元が3つ以上でも行が各次元の水準を結ぶ）が複数あっても傾きは
    識別される。自由度は成分の数や入れ子の次元によらず`k + ΣG − (次元数 − 1)`（fixestとlinearmodelsの
    既定と同じ。ダミー行列のランクは成分の数・入れ子のぶんだけ小さい）。
  - HC2/HC3のレバレッジは、ダミーだけの回帰のレバレッジ（`dummy_leverage`）とwithin変換後のレバレッジの和。
    ダミーのレバレッジは、最大の次元を消去し、残りの次元の水準を並べた`L`本の列（`L`は最大の次元を除いた水準数の合計）の
    密な行列`M = W'W − Σ_g c_g c_g'/n_g`（`g`は消去した次元のグループ、`c_g`はグループ内の水準の出現回数）を解いて求める
    （`O(n(K−1)² + Σ_g d_g² + L³)`、`d_g`はグループ内の異なる水準の数、`L ≤ 3000`、超えれば`LEVERAGE_DIMENSION_TOO_LARGE`。2次元ではこれが水準の少ない方の効果の水準数）。
    `M`は連結成分と次元間のネスト（3次元以上では、ある次元のダミーが別の次元のダミーの和になる）でランク落ちするため、
    列ピボット付きQRでランクを見て独立な列だけを解く（打ち切りは`L × ε × max diag(W'W)`）。判定を誤って
    レバレッジが`[0, 1]`を外れたときは、黙って返さず`MATRIX_NEAR_SINGULAR`にする。全組合せがそろう2次元は
    閉形式で、この行列を作らない。
  - `fixed_effects()`は`fit`が保存した列ごとの効果から`effects(y) − Σβ̂_j effects(x_j)`を組み立て、連結成分ごとに
    2つ目以降の各次元の基準水準（成分内でコードが最小の水準。2つ目は時間順、3つ目以降は文字列にした値の辞書順）を
    0にする（そのぶんを個体の効果に足す）。入れ子の次元など、基準化しても分離できない効果があるため、
    識別されるのは行ごとの効果の和だけ（`FixedEffects::MultiWay`）。

`FeEstimator::fit`のパイプラインは「吸収する次元の解決（`absorbed_levels`） → 設定値の検査
（`confidence_level` → `max_iter` → `tol`。データを見る検査より先に行い、Logit・Probit・Tobit・IVと順序を揃える） →
singleton検出（全次元） → 生の定数列の検査 → within変換 → 自由度検証 → 分散ゼロ検出 →
`cov_type`の要件（`check_cov_requirements`） → QR（`new_checked`。Frisch-Waugh-Lovell定理により
within変換後の最小二乗点推定はFE推定量と数学的に一致） → `cov_type`別の共分散行列計算 →
自由度調整後の統計量再計算」の順。`OlsEstimator`は経由しない（FEが使うのは`β̂`・残差・
`(X̃'X̃)⁻¹`・適合度だけで、`cov_type`ごとの標準誤差・F検定はFE自身が計算し直すため）。
ランク落ちは`R`（k×k）の列ピボットQRで判定し、n×kの列ピボットQRと`(X̃'X̃)⁻¹`は走らせない（2本目のQRを足した版は
FEが+25〜41%遅く、QR1本で変更前並みに戻った）。

**設計行列を手放す経路とピークRSS**: `engine_pybind`のFEは`FeEstimator::fit_releasing_design_with_absorption`を呼ぶ。
within変換後の設計行列を`OrthonormalDesign::new_checked_owned`でその場でQR分解し、推定量に持たせない（`OlsEstimator::fit_releasing_design`と同じ考え方。`ols-spec.md`参照）。
Pythonの結果が`fit()`の後に`within_input`から読むのは係数名・被説明変数名・観測数だけで、固定効果の復元（`fixed_effects()`）は元の`FeInput`と係数から行うので、`n×k`の設計行列は要らない。
手放した後は`within_input().x()`がpanicする。RE（ハウスマン・分散成分・R²）とFE-IVは推定後に`x()`を読むので、従来の`fit_with_absorption`・`fit_from_within`のまま。
`cov_type=Classical`のときはさらに`Q`を組み立てない（`OrthonormalDesign::new_checked_owned_without_q`）。classicalのmeatは`σ²I`で`Q`の行を読まず、`Q'y`と残差はHouseholder列を`y`に適用して求める。
HC1〜3・クラスター・DKは`Q`の行（スコア・レバレッジ）が要るので従来どおり`Q`を作る。classicalの共分散は`panel_cov_params`を通さず、同じ式（`panel_classical_cov_params`）を`x`なしで直接呼ぶ。
係数・標準誤差・統計量・残差は、classical以外は`fit_with_absorption`とビット単位で同じ。classicalは丸め誤差の範囲（相対`1e-10`以内）で一致する。
n=100万・k=5・classical・1-wayのハーネス（`performance/compare_fe.py`、engine単独。devcontainer上、releaseビルドの数回の計測）のピークRSSは、設計行列を手放して約688→約610MB、`Q`を作らないことで約570MBになった（0.9.0は約540MB）。`fit()`の時間の中央値は変わらない（0.25秒前後。classicalは`Q`との行列積1回がHouseholder列の適用3回になるが、`O(nk)`で`Q`の構築より軽い）。
ハーネスは先に1回`fit()`した結果を保持したまま繰り返すので、ピークは「保持している結果＋進行中の`fit()`」になる。`fit()`中のRSS増分だけを単発で測ると差が見えない。
`Q`を共分散の直後に手放す・`fit`内の残差のVec複製をなくす変更は、測っても効果がなかった（ピークはQRの区間）。

### 3.2 自由度調整

- **1-way**: `df_model = k + N`（`N`=個体数）、`df_resid = n - df_model`。
- **2-way**: `df_model = k + N + T - 1`（`T`=時点数。個体/時点ダミー間の定数項ぶんの
  重複を`+1`補正、LSDVでの有効パラメータ数が`N + T - 1`になることに対応）。
- **3次元以上**: `df_model = k + ΣG_d − (D − 1)`（`D`=次元数、`G_d`=各次元の水準数。`absorbed_parameters`）。
  fixestの`nparams`と同じ数え方で、連結成分・入れ子によるランク落ちは引かない。`InsufficientDegreesOfFreedom`の
  `n_groups`は全次元の水準数のリスト。
- `n <= df_model`は`PanelError::InsufficientDegreesOfFreedom`。`neffects>=1`のため
  `df_model>k`が恒常的に成り立ち、`OlsEstimator::fit`自身の`n<=k`チェックより常に厳格
  （FE経由でOLS側の`InsufficientObservations`が発生することは構造的にない）。
- **t値・p値・信頼区間・F検定の自由度（`df_inference`）は`cov_type=Cluster`のとき`G-1`、
  `Dk`のとき`t_periods-1`に切り替える**（fixestの`ssc()`既定`t.df="min"`。
  それ以外（Classical/HC1-3）は`df_resid`のまま）。AIC/BICは`log_likelihood`
  自体（`SSR/n`のみに依存しdf非依存。`gaussian_goodness_of_fit`の`log_likelihood`）をそのまま再利用し、
  ペナルティ項の乗数だけ`k`から`df_model`に差し替える（`df_resid`ベース、`df_inference`とは
  無関係）。
- **F統計量（`f_statistic`/`f_p_value`）**: 傾き係数`k`個が同時にゼロという帰無仮説のWald
  F検定（`linearmodels.PanelOLS.f_statistic`「H0: All parameters ex. constant are zero」と
  同じ定義。固定効果ダミー自体は検定対象に含めない——`fixest`の`fitstat(m, "f")`はFEダミーも
  含めたモデル全体のF検定で定義が異なるためクロスチェックに使わず、同じ傾き係数のみの検定である
  `fixest::wald()`を使う）。`wald_f_test`
  （OLS本体の関数を`pub(crate)`化して再利用）をFEの`cov_type`別`cov_params`・`df_inference`で
  呼ぶ形でサンドイッチ計算の複製を避ける（`k_constant=0`固定）。失敗は
  `PanelError::FTestFailed`。

### 3.3 `cov_type`対応

`FeCovType` enum（`Classical`/`Hc1`/`Hc2`/`Hc3`/`Cluster{groups}`/`Dk{bandwidth, time}`）を
`OlsEstimator`の`CovType`とは別に新設（HC0を含まない、無効な組み合わせを型で表現不可能にする
設計）。`OlsEstimator`のcov_type計算式はそのまま流用できない。linearmodels/fixestとの照合上、
次の3点が異なる:

1. **HC0はスコープ外**（仕様判断。fixest 0.14.2は`vcov = "HC0"`を受け付けないが、plm 2.6.7は提供するため、他パッケージの有無は理由にしない）。
2. **HC1〜HC3は独自計算**: HC1は小標本補正係数が`n/(n-k)`ではなく`n/df_resid`。HC2/HC3の
   レバレッジは、within変換後の設計行列ではなくLSDV相当のフルレバレッジ
   `h_ii_full = 1/T_entity(i) + h_ii_within`（1-wayは分割回帰＝Frisch-Waugh-Lovellのレバレッジ
   分解則、2-wayはさらに`+ 1/N_time(i) - 1/n`）を使う（fixestと数値一致確認済み）。
3. **Clusterも独自計算**:
   補正係数はOLSと同じ`(G/(G-1))×((n-1)/(n-K))`だが、**`K`（`(n-1)/(n-K)`の分母）は
   fixestの`ssc()`小標本補正（既定`K.fixef="nonnested"`）に合わせたFE固有ロジック**
   （`fe_cluster_k_correction`、`engine/src/panel/common/fe_adjustment.rs`）で決める——linearmodelsが
   使っていた単純な`extra_df`分岐（`n/(n-extra_df-k)`のみ、`G/(G-1)`補正なし）とは
   異なる。fixest 0.14.2の`ssc_compute_K`の定義の確認と数値実験で確定した式（合わせるのは式だけで、
   fixestのコードは含まない）:
   FE次元（1-wayはentityのみ、2-wayはentity+time）それぞれについて、その次元が
   クラスター変数に「ネスト」しているか（各水準がクラスターの単一の値にしか対応しないか）
   で場合分けし、全次元がネスト（1-wayを個体でクラスタリングする典型例）なら
   `K = df_model - nested_size_sum + m`（`m`=FE次元数、`nested_size_sum`=ネストした
   次元の生の水準数の合計）、一部の次元だけネスト（2-way FEで典型）なら
   `K = df_model - (nested_size_sum - count_nested)`、どの次元もネストしない
   （Stataの`xtreg,fe`型）なら`K = df_model`（フルカウント）。最後にfixest自身の
   安全弁`K = max(K, k+1)`を適用する。詳細な導出・具体例は`fe_cluster_k_correction`
   関数doc参照。**fixestとの差（3次元以上で顕在化）**: クラスター列が固定効果の次元の1つそのものの
   ときは、fixestは他の次元がクラスターに入れ子かを調べず（`ssc_compute_K`の近道）、クラスター列と同じ
   次元だけを入れ子として数える。本実装は入れ子の次元を全て数える（`reghdfe`と同じ考え方、判断済み）。
   例: `effects=[entity, time, c]`で個体が`c`に入れ子、`cluster="c"`なら、fixestは`c`だけ、
   本実装は個体と`c`を除く。係数・残差・自由度は一致し、標準誤差・共分散行列は`K`の差による係数倍だけ違う
   （`test_fe_multi_way_reference.py`が係数倍まで確かめる）。
   **2クラスターの退化**: `G=2`かつ吸収したFE次元（常にentity、2-wayではtimeも）のいずれかで
   全水準が2つのクラスターに1観測ずつで`k >= 1`なら、`PanelError::DegenerateClusterTwoGroups`
   として拒否する。典型例は2時点のパネルを時点の列でクラスタリング（個体方向）と、2-way FEで
   個体2つのパネルを個体の列でクラスタリング（時点方向）。within変換は
   吸収した各次元の水準内で和をゼロにするため、そうした水準の2観測で`x̃`・`ẽ`が符号反転し
   （entity方向なら`x̃_i1 = -x̃_i2`・`ẽ_i1 = -ẽ_i2`）、クラスタースコアが`s_1 = s_2`、
   正規方程式`s_1 + s_2 = 0`と合わせて`s_1 = s_2 = 0`、共分散が恒等的にゼロになるため
   （`G > k`の検証は`k=1`で通ってしまう）。1水準でもパターンが崩れれば退化しないため通す。

`cov_type`のデフォルト（`"classical"`）・`cluster`列の抽出は`engine_pybind`層の責務。`FeEstimator::fit`
自体はデフォルトを持たず、`Cluster`の`groups`が`None`なら`PanelError::ClusterColumnRequired`を返す
（`panel-common.md`参照）。2-way clustering（個体+時点同時）はv1スコープ外。

**Driscoll-Kraay型パネルHAC（`FeCovType::Dk { bandwidth, time }`）**: カーネル本体
（カーネルの重み・ラグ項の積算）の定義は`linearmodels.panel.covariance.DriscollKraay`と
合わせる。**小標本補正だけはfixestの`vcov="DK"`（`ssc()`）に従う**。

1. **カーネルはBartlett（既定）・Parzen・QSの閉じた3択**（`shared::kernel::HacKernel`。定義は
   `docs/methods/fe.md`）。OLS/WLS/IVの`hac`はBartlettだけで、パネルと揃っていない。
   - `dk_bandwidth`は実数（`f64`）。QSの重みはバンド幅に連続で実数が一般的で、データ依存の
     バンド幅選択（Andrews 1991）も実数を返す。
   - Bartlett・Parzenは整数値だけを受ける（型でなく値で判定し、`2.0`は受ける）。切り捨て
     （linearmodels）は指定と違う値を黙って使い、`j/(L+1)`に実数の`L`を入れる定義はlinearmodelsと
     一致しない。判定は`HacKernel::accepts_bandwidth`の1か所で、`engine_pybind`はデータを読む前に、
     `engine`は`resolve_dk_bandwidth`で呼ぶ。有限でない値は「整数でない」ではなく範囲外にする。
   - Bartlett・Parzenは`j/(L+1)`で`L`まで、QSは`j/L`で全ラグ`T-1`まで（打ち切りが無い）。
     ラグごとに`k×k`の積を作るとQSは`O(T²k²)`になるので、QSは時点を行とする重みの行列`W`を
     Toeplitzのタイルに区切り、時点ごとのスコア和`ξ_t`を行に並べた`Ξ`から`U = WΞ`を行列積で作って
     `Ξ'U + U'Ξ`を足す（`O(T²k + Tk²)`。`k = 5`・`T`が2,000〜100,000の実測で約9〜24倍速い）。
     Bartlett・Parzenは値を変えないためにラグごとの形のまま（`O(TLk²)`なので、`L`を`T`近くに
     指定するとこの2つも`T`の2乗で遅くなる）。FFTは依存が増えるので使わない。
   - QSの`L = 0`は`L → 0`の極限としてラグ0だけにする（`j/0`を避け、他のカーネルの
     `0`と同じ意味にする）。
   - `L <= T-1`の検証と`t <= q`・時点2つの退化の検査はカーネルによらない（`Ŝ`の階数は`Σ_t h_t = 0`から
     どのカーネルでも`T-1`以下）。
   - QSはさらに`q ≥ 1.2T/L`を弾く（`validate_dk_rank`。理由と境界の選び方は`ols-spec.md`「標準誤差」のHAC）。
   - QSの`L`は尺度なので`T-1`より大きい値も定義でき、`T`が短く系列相関が強いとデータ依存の
     選択値が超えうるが、受けない: 長いラグの重みが増えて（時点のスコアは合計が0なので）`Ŝ`が0に偏る
     ことに加え、重みの式が小さい`z`で桁落ちする
     （`L = 1e8`でラグ1の重みが約0.94になり、本来はほぼ1）。データ依存の選択を足すときに、自動値を
     切り詰めるか上限を広げるかを決める（上限を広げるのは破壊的変更ではない）。
2. **バンド幅**はカーネルによらず`linearmodels`のデフォルトルール`floor(4*(t/100)^(2/9))`（Bartlett向けの
   経験則。Parzen・QS向けの定数・指数は使わない）（`t`=ユニークな
   時点数、OLSの`hac_bandwidth`が観測数`n`ベースなのと違う点に注意）。明示指定は`[0, t-1]`範囲検証
   （`PanelError::InvalidDkBandwidth`）。`t<2`は`G=1`のクラスターと同じ理由
   （`t/(t-1)`が発散する）で`PanelError::InsufficientDkPeriods`として拒否する。
   また`t <= k`（時点数が傾き係数の数以下）も`PanelError::InsufficientDkPeriodsForInference`
   として拒否する: `Ŝ`は時点ごとのスコア`h_t = Σ_i x̃_it·ẽ_it`の外積（とラグ項）の和で、
   正規方程式`Σ_t h_t = X̃'ẽ = 0`により`rank(Ŝ) ≤ t-1`となり、F検定の`k×k`部分行列が
   構造的に特異になるため（クラスターの`G <= k`と同じ構造。数値的な特異性判定に任せると
   丸め誤差次第で巨大な無意味な統計量を返しうるため、入力から事前に判定する）。
   さらに`t=2`かつ全エンティティ（2-wayでは全時点でも）が2時点に1観測ずつで`k >= 1`なら、
   Clusterの2クラスターの
   退化（上記3.）と同じ理由で`Ŝ`が恒等的にゼロになるため
   `PanelError::DegenerateDkTwoPeriods`として拒否する（REは残差がwithin変換されないため対象外）。
3. **時系列順序は列の値の順序で決める**（文字列の辞書順ではない）。整数・浮動小数は数値順、
   `Date`・`Datetime`は時系列順、`Enum`はカテゴリの定義順、文字列・`Categorical`はラベルの
   辞書順。`engine_pybind`が列のdtypeから時間順のコードを作り、`engine`には時点のラベルと
   時間順のコード（`TimeKeys`）で渡す。辞書順を使うと、ゼロ埋めのない整数
   （`1, 10, 11, 2, ...`）等でラグ項が別の時点同士を組み合わせ、標準誤差が黙って変わる。
4. **1-way/2-way両対応**。DKの時点列は`dk_time`（engineでは`FeCovType::Dk.time`）として
   常に明示的に受け取る。未指定は`ValidationError`（`engine_pybind`が弾く）。2-wayの
   `effects[1]`は借用しない。
5. **スケールは`(t_periods/(t_periods-1)) × ((n-1)/(n-K)) × (X̃'X̃)⁻¹ Ŝ (X̃'X̃)⁻¹`**
   （fixestの`ssc()`は時点数`t_periods`をクラスターの`G`と同じ役割で使う。`K`は
   fixestの既定`K.fixef="full"`——DKにはクラスター変数という概念が無くネスト判定
   自体が発生しないため——により常に`K=df_model`）。
6. **`FeCovType::Dk.time`は必須で、`FeInput`の2つ目の次元（`time_codes()`）にはフォールバックしない**: どの列がDKの
   時点かを利用者が明示しないと、意図と違う列が選ばれても気づけないため。`FeInput`の2つ目の次元は
   2-wayの固定効果の時間次元（`effects[1]`）専用で、DKの時点列とは独立。
7. **`bandwidth == t_periods - 1`ではfixestと一致しない（fixest側の実装誤り、本実装は
   標準のBartlettカーネルを維持）**: `bandwidth`が許容範囲`[0, t_periods)`の上限ちょうど
   のとき、fixest 0.14.2の`vcov="DK"`は最後のラグ項（`l = bandwidth`）を落とした値を
   返し、本実装（最後のラグ項まで含める）とこの境界値でのみ数値が一致する。
   `bandwidth <= t_periods - 2`では一致する。
   - **原因**: fixestのC++実装`cpp_driscoll_kraay`（`src/vcov_related.cpp`）の
     off-by-one。R側はBartlett重みの長さ`bandwidth + 2`のベクトル（末尾は0）を渡し、
     C++側は末尾の0を除いた「ラグ`0..=bandwidth`の個数」`L = bandwidth + 1`を数える。
     続けて`if (L > T - 1) L = T - 1;`で上限を課すが、`L`は最大ラグではなく個数なので、
     ラグの上限`T - 1`に対応する上限は`L <= T`でなければならない。`T - 1`と書かれて
     いるため`bandwidth == T - 1`（`L = T`）だけ`L = T - 1`に切り詰められ、最大ラグが
     `T - 2`になる。内側のループが`t < T - l`で境界を自前で処理しているためこの上限は
     不要で、意図的な切り捨てとは考えにくい。`l = T - 1`の項`Γ_{T-1} = ξ_{T-1}'ξ_0`は
     一般に非ゼロで、落とす数学的根拠もない。T=5の乱数スコアで`cpp_driscoll_kraay`を
     直接呼ぶと、`bandwidth = 0..=3`は標準カーネルと機械精度で一致し、`bandwidth = 4`だけ
     「`l = 4`の項を除いた標準カーネル」と機械精度で一致した（標準カーネルとの差は約0.3）。
   - **方針**: fixestのこの挙動は再現しない。標準のBartlettカーネル（linearmodelsの
     `DriscollKraay`・`plm::vcovSCC(maxlag = T-1)`と同じ）を維持する。`plm::vcovSCC`は
     最後のラグ項を落とさず、補正係数を除いて本実装と一致する（第2リファレンスとして
     `fe_plm_crosscheck.json`の`dk_max_bandwidth`が検証する）。エンジンの
     `panel_driscoll_kraay_cov_params`の単体テストは、境界を含む全バンド幅を定義式の
     手計算と照合する。fixestの`DK(lag)`とは`lag <= T - 2`で比較すること。
8. **Parzen・QSの参照実装**: fixestの`vcov_DK`はカーネルを選べないので、主はlinearmodels
   （`debiased=True`の共分散に`T/(T-1)·(n-1)/n`を掛けると本実装の補正になる。FE-IVは対応する推定が
   無いので`DriscollKraay`共分散クラスに直接渡す）、独立クロスチェックは`plm::vcovSCC`の`wj`に
   `sandwich::kweights`を渡したもの。ケースは`benchmark/panel/dk_kernel_cases.py`が1か所で定め、
   FE・RE・FEIVとREのハウスマン検定をまとめて`panel_dk_kernel*.json`に固定する
   （テストは`tests/panel/test_panel_dk_kernel_{reference,crosscheck}.py`）。

### 3.4 パネル固有R²（`r_squared_within`/`between`/`overall`）

素朴に「実際に使ったFE構造でdemeanしたR²」を3種とも定義すると誤るので、次の3点にする
（`linearmodels==7.0`のソースと数値で確認）:

1. **`r_squared_within`は「実際に使ったFE構造でdemeanした残差」を採用**（1-wayはentityの
   み、2-wayはentity+time）。**`linearmodels`自身の`rsquared_within`は常にentityのみの
   demeanで固定**（2-wayモデルでも時間効果を含めない）という別定義のため、2-wayでは意図的に
   数値が食い違う。2-wayの検証は`linearmodels`ではなく`fixest`の`fitstat(model, "wr2")`
   （AIC/BICと同型のRクロスチェック例外）。
2. **`r_squared_between`/`r_squared_overall`は`linearmodels`の`_rsquared`と完全一致**させる。
   FEのxには定数列を含められないため`has_constant=False`分岐（非中心化TSS）が常に適用される。
   `r_squared_overall`は固定効果の切片項を一切含めない元の`y`・`x`に`β̂`だけを当てはめた
   残差ベース。`r_squared_between`はエンティティ平均`ȳ_i.`・`x̄_i.`に`β̂`を当てはめた
   残差ベース。
3. **`r_squared_between`にエンティティ観測数`T_i`による重み付けをしてはいけない**:
   `linearmodels`の`_prepare_between`自体は不均衡パネル用の重み`w_i=T_i/mean(T)`を計算する
   が、`_rsquared`側でサンプルウェイトが全て`1.0`（未指定）なら`w`を無条件に`1.0`へ
   上書きする。FEは`weights`引数をサポートしないためこの重み付けは常に無効（バランスパネルの
   テストのみだと`w_i=1`に退化するため気づかず、不均衡パネルで初めて数値不一致が発覚した
   経緯あり）。

### 3.5 固定効果自体（α_i）の復元

`FeEstimator::fixed_effects()`（`FixedEffects::OneWay(BTreeMap<String, f64>)`/
`TwoWay { entity, time }`/`MultiWay(Vec<Vec<(水準, 効果)>>)`）。推定済み係数から事後的に復元する（`within`変換時のグループ平均を
保持する形は取らず、`FeInput`が保持する変換前の元の`y`/`x`/`entity`/`time`から都度
再計算する）。

- **1-way**: `α_i = ȳ_i. - x̄_i.'β̂`（一意。切片が全てentityに吸収される設計のため正規化の
  任意性が無い）。
- **2-way**: この式をそのまま時点効果に拡張できない——`α_i`に定数`c`を足し`γ_t`から`c`を
  引いても同じ予測値になるため正規化の任意性があり、単純に両方へ当てはめると大域平均が
  二重計上されるバグになる。採用した規約: **`effects[1]`の時間順（DKの時系列順序と同じ、
  上記3.）で最初の値`t_ref`を基準に`γ_{t_ref}=0`とし、`α_i`に大域的な水準を吸収させる**（Stata `areg`・R `fixest`/`lfe`等と
  同型の「片方の基準カテゴリを0にする」慣行）。**`fixest::fixef()`との数値一致は`t_ref`の
  選び方が一致する入力に限られる**（`fixest`自身の基準時点選択は時点列の時間順ではなく
  観測順で最初に現れた値であるため、行の並び順を変えると`fixest`側の基準時点も変わる。
  2-wayの正規化はどの`t_ref`を選んでも数学的に等価なため、本実装は`fixest`の観測順依存の
  挙動は再現せず時間順の規約を優先する）。`fixed_effects()`は常に`{列名: {水準: 効果}}`の入れ子の`dict`（one-wayも1項目の入れ子。キーは
  `effects`の列名で、`effects`の順）で、時点側の`dict`は時間順に並べる。入れ替えると
  キー順と基準期間が変わる（`panel-common.md`1.1節）。
  - **不均衡な2-wayと3次元以上**は上の閉形式が使えず、`fit`が保存した交互射影の次元ごとの効果から組み立て、
    連結成分ごとに2つ目以降の各次元の基準水準（成分内でコードが最小の水準）を0にして個体に足す
    （`absorbed_effects`）。行ごとの効果の和は基準化で変わらず、入れ子の次元では和だけが識別される。
  - **導出**: `E_i = ȳ_i. - x̄_i.'β̂`（entityの残差平均）、`E_t = ȳ_.t - x̄_.t'β̂`（timeの残差平均）、
    `E = ȳ.. - x̄..'β̂`（全体の残差平均）とすると、バランスパネルの2-way ANOVA恒等式
    `E_i + E_t - E = α_i + γ_t`（正規化前、定数`c`が不定）に`γ_{t_ref}=0`の制約を課すと
    `c = E - E_{t_ref}`が定まり、`α_i = E_i - E + E_{t_ref}`、`γ_t = E_t - E_{t_ref}`となる。
  - 代替案（`α_i`・`γ_t`をともに大域平均からの偏差にする対称正規化）は、結果の形（entity/timeの
    2キーのみ）に大域平均を格納する場所が無いため採用しない。

### 3.6 engine_pybind: エラー変換

`engine::panel::common::PanelError` → `PyErr`（`panel_error_to_pyerr`、`common.rs`）。`ErrorInfo::report()`が
`code`・`params`に変換し、`ValidationError`/`ComputationError`の別はカタログの`class`で決まる:

| `PanelError` | `code` | 例外 |
|---|---|---|
| `Common(CommonError)` | `CommonError`と同じ | `CommonError`と同じ |
| `InsufficientDegreesOfFreedom` | `INSUFFICIENT_DEGREES_OF_FREEDOM`（`n_effects`は1-wayで個体数、2-wayで個体数+時点数-1） | `ValidationError` |
| `SingletonGroup` | `SINGLETON_GROUP`（params: `argument`=`"effects"`・`column`・`group`・`n_dropped_rows`。`column`は`effects`の該当要素の列名で、エンジンは`with_effect_names`で受け取り計算には使わない） | `ValidationError` |
| `TwoWayRandomEffectsDimensionTooLarge` | `TWO_WAY_RANDOM_EFFECTS_DIMENSION_TOO_LARGE`（不均衡の2-way REだけ） | `ValidationError` |
| `TwoWayTransformSingular` | `TWO_WAY_TRANSFORM_SINGULAR`（不均衡の2-way REだけ） | `ComputationError` |
| `InvalidTol` / `InvalidMaxIter` | `TOLERANCE_NOT_POSITIVE_FINITE` / `MAX_ITER_OUT_OF_RANGE` | `ValidationError` |
| `LeverageDimensionTooLarge` | `LEVERAGE_DIMENSION_TOO_LARGE`（組合せが欠ける2-wayと3次元以上のHC2/HC3） | `ValidationError` |
| `AbsorptionNotConverged` | `ABSORPTION_NOT_CONVERGED` | `ComputationError` |
| `RegressorConstant` | `REGRESSOR_CONSTANT` | `ValidationError` |
| `ZeroVarianceAfterDemeaning` | `REGRESSOR_NO_WITHIN_VARIATION` | `ValidationError` |
| `Common(OutcomeConstant)` | `OUTCOME_CONSTANT` | `ValidationError` |
| `OutcomeConstantWithinEntity` | `OUTCOME_CONSTANT_WITHIN_ENTITY` | `ValidationError` |
| `WithinRegressionFailed { source: Common(PerfectFit) }` | `PERFECT_FIT`（`stage`は`WITHIN_REGRESSION`） | `ComputationError` |
| `InvalidDkBandwidth` / `InsufficientDkPeriods` / `InsufficientDkPeriodsForInference` | `DK_BANDWIDTH_OUT_OF_RANGE` / `DK_PERIODS_TOO_FEW` / `DK_PERIODS_NOT_ABOVE_COEFFICIENTS` | `ValidationError` |
| `DegenerateDkTwoPeriods` / `DegenerateClusterTwoGroups` | `DK_TWO_PERIODS_DEGENERATE` / `CLUSTER_TWO_GROUPS_DEGENERATE` | `ValidationError` |
| `AmemiyaRequiresWithinVariation` | `AMEMIYA_REQUIRES_WITHIN_VARIATION` | `ValidationError` |
| `EffectGroupsTooFew` / `EffectGroupsNotAboveCoefficients`（RE） | `EFFECT_GROUPS_TOO_FEW` / `EFFECT_GROUPS_NOT_ABOVE_COEFFICIENTS`（後者はbetween回帰の`stage`つき） | `ValidationError` |
| `NonPositiveIdiosyncraticVariance` / `VarianceComponentsMomentsSingular` | `NON_POSITIVE_IDIOSYNCRATIC_VARIANCE` / `VARIANCE_COMPONENTS_MOMENTS_SINGULAR` | `ComputationError` |
| `InStage` | 包んだ`source`の`code`に、起きた計算の`stage`を付ける。REの内部FE（分散成分の推定）の自由度不足・最小二乗・F検定の失敗は`VARIANCE_COMPONENT_WITHIN_REGRESSION`、FE・REのDK時点数不足は`OVERALL_F_TEST` | `source`と同じ |
| `IdentifierDimensionMismatch` / `TwoWayRequiresTime` | `INTERNAL_ERROR`（Python APIからは起こらない） | `ComputationError` |
| `WithinRegressionFailed` / `FTestFailed`（RE: `BetweenRegressionFailed` / `QuasiDemeanedRegressionFailed` / `PooledRegressionFailed` / `HausmanTestFailed`） | 内側の`LeastSquaresError`の`code`に、どの回帰かを示す`stage`を付ける（`stage`を付けてよい`code`のみ） | `code`のクラスで決まる |

`RegressorConstant`・`ZeroVarianceAfterDemeaning`は該当する説明変数を全て`columns`に入れる（`error-handling.md`5.3章）。

`PanelError`はFE/REで共有し、`FeError`/`ReError`は個別に作らない。engine側に新バリアントを
追加したら`ErrorInfo::report()`が対応する`code`を返すようにする（`match`が網羅的なので、
更新漏れはコンパイルエラーで検出される）。

## 4. テスト

- Python主リファレンス: `linearmodels.PanelOLS`（点推定・`cov_type="unadjusted"`/
  パネル固有R²・AIC/BIC等）。Rクロスチェック: `fixest`（`benchmark/panel/
  run_fixest_benchmark.R`）。
- **【例外】** `cov_type="cluster"`/`"dk"`の標準誤差・推論統計量
  （`std_errors`/`test_stats`/`p_values`/`conf_lower`/`conf_upper`）は`linearmodels`
  ではなく`fixest`を正とする（3.3節参照、`linearmodels`独自の`extra_df`補正が
  本実装のfixest・Stata型`G/(G-1)×(n-1)/(n-K)`補正と違うため）。fixestの`ssc()`既定のまま
  1-way・2-wayとも機械精度で一致する（p値・信頼区間を含む）。DKはfixestの既定バンド幅が
  本実装と異なるため、本実装の既定式`floor(4*(T/100)^(2/9))`で求めた値を`DK(lag)`へ明示的に
  渡す。`linearmodels`との比較は`classical`（`unadjusted`）・`hc1`（`robust`）のみ、
  `hc2`/`hc3`は`linearmodels`に無いためfixestのみ。
- 許容誤差: 相対誤差`1e-8`（`tests/support/_tolerances_panel.py`の`fe_reference`・`fe_crosscheck`、
  `.claude/rules/testing-policy.md`の基本方針通り）。実測の一致は`1e-14`程度で、許容誤差は
  それにマージンを載せた基本値のまま。
- **`aic`/`bic`はRクロスチェック（`fixest`）のみで検証する**: `linearmodels.PanelOLS`は
  `aic`/`bic`を一切提供しないため（`rsquared_within`/`between`/`overall`/`inclusive`・
  `loglik`のみ）、通常の「Python主リファレンス＋Rクロスチェック」の2系統検証の例外
  （ハウスマン検定と同型）。
- **2-wayの`r_squared_within`もRクロスチェック（`fixest`）のみ**（3.4節参照、`linearmodels`
  自身が2-wayでも常にentityのみdemeanという別定義のため）。
- F統計量: `linearmodels`と直接比較（`cov_type="unadjusted"`・HC1相当）。加えて
  `fixest::wald(m, keep = <全傾き係数>, vcov = <cov_typeと同じ>)`と、全`cov_type`
  （classical/HC1/HC2/HC3/cluster/dk）×1-way・2-wayで機械精度の一致を確認する
  （`tests/panel/test_fe_crosscheck.py`）。p値はfixestの統計量と`summary`のt検定と同じ分母自由度
  （`degrees_freedom(model, "t", vcov)`）から`pf()`で計算し直す——`wald()`は分母自由度を
  `max(df2, df1 + 1)`に切り上げるため、`G-1 <= q`・`df_resid <= q`の境界（G=2、df_resid=1等）で
  t検定と食い違う自由度を使うため（fixest 0.14.2で確認）。k=1のケースは「1自由度の
  F検定は両側t検定と代数的に等価」という恒等式（`f_statistic = test_stat²`）でHC1/HC2/HC3/
  Cluster/HACを横断検証する。

### 3次元以上の固定効果のテスト

- **主リファレンスはfixest**（`linearmodels.PanelOLS`は個体と時点の2つしか吸収できない）。
  `tests/panel/test_fe_multi_way_reference.py`が`fe_multi_way.json`・`fe_multi_way_cov.json`
  （`benchmark/panel/fixtures/generate_fe_multi_way_fixtures.py`）の全シナリオ×全ケースを機械精度で照合する。
  独立なクロスチェックは`linearmodels.iv.absorbing.AbsorbingLS`の`classical`・`hc1`だけ
  （`test_fe_multi_way_crosscheck.py`。`debiased=True`で小標本補正と自由度が本実装に一致する。固定効果をlsmrで
  除くため、打ち切りを`atol`・`btol`=1e-14に厳しくして機械精度に揃える）。HC2/HC3・cluster・dkはfixestのみ
  （単一リファレンスの例外、`docs/guide/verification-details.md`）。LSDVの手計算オラクルは
  `test_fe_multi_way.py`（係数・classical/HC1/HC2/HC3）。
- **シナリオ**（`benchmark/panel/multi_way_datasets.py`。既存のFE用データと乱数列を共有しない）: 全組合せ
  （格子）・無作為な欠落・3つ目が個体に入れ子・疎・連結成分が2つ・重複行・4次元・小標本・不均一分散。
  クラスター列は、効果の次元そのもの（個体・`c`・`time`）と、効果の外の列（`region`。個体の入れ子で、`nested`では
  `c`も入れ子）。dkは既定と明示のバンド幅。
- **照合する量**: 係数・標準誤差・`t`値・`p`値・信頼区間・共分散行列・`df_model`・`df_resid`・AIC/BIC/対数尤度・
  Within R²・F統計量（fixest）と、行ごとの残差。個々の効果は基準化で値が変わり入れ子では識別されないので、
  効果の和は残差の一致で行ごとに照合する。
- **fixestとの差と回避**: (1) `nested`のHC2/HC3はfixestがダミー行列の線形従属で失敗するため、列空間が同じ
  `entity + time`の式を参照にして自由度に依存しない量だけを比べる。(2) クラスター列が効果の次元そのもののとき、
  fixestは他の次元の入れ子を調べず`K`が大きくなる（3.3節）。そのケース（`nested`の`cluster_c`）は標準誤差を
  `K`の差の係数倍として検証する。
- 再生成は`python -m benchmark.panel.freeze`（CSV）→ `generate_fe_multi_way_{,crosscheck_}fixtures`
  （行列のJSONも同じスクリプトが書く。`benchmark/regenerate_all.py`に登録済み。fixestにはR、`AbsorbingLS`にはlinearmodelsが要る）。

## 5. 未実装・未対応

- **2-way clustering（個体+時点同時）**: v1スコープ外。
- **DKの`bandwidth == t_periods - 1`（許容範囲の上限ちょうど）でfixestと数値不一致**:
  fixestの`cpp_driscoll_kraay`のoff-by-oneが原因で、本実装は標準カーネルを維持する
  （3.3節7.参照）。未対応ではなく意図した差異。
