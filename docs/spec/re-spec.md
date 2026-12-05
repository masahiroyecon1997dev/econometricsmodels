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
  `REOptions.time`は廃止した（理由は`panel-common.md`1.1節）。REの`effects`の順序には意味がある
  （`sigma2_u`・`theta_entity`が`effects[0]`、`sigma2_lambda`・`theta_time`が`effects[1]`）。バランス
  パネルでは入れ替えてもモデルが対称なので検証では検出できず、ドキュメントとテストで保証する。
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

- **`variance_method`の名前と値**: `cov_type`と取り違えず、`plm`の`random.method`と同じ語を使う。値は省略しない
  小文字のスネークケース。1-way・2-wayの片方だけに付けると非対称になるため両方に付ける。
- **`effects`と`dk_time`は別物（`FEOptions`と同じ規約、`panel-common.md`1.1節）**: `effects`は
  RE構造（1-wayか2-wayか）を決める列で、`dk_time`はDriscoll-Kraay HAC（`cov_type="dk"`）専用の
  時点列。`cov_type="dk"`では`dk_time`が必須で、`effects`の列を借用しない（意図と違う列が
  選ばれても気づけないため）。2-wayでも`dk_time`は`effects[1]`と別の時間粒度を指定できる。
  エンジンでは`ReInput.time`が2-wayの時間次元、DKの時点列は`ReCovType::Dk { time }`（必須の
  `TimeKeys`）で別に渡す（FEの`FeCovType::Dk.time`と同じ）。`effects`の列は`y`・`x`と重複できず、
  `effects`内でも重複できない。
- **`x`は空リストを許容しない**: `x=[]`は「説明変数を一切投入しない、分散成分（σ_ε²・
  σ_u²、ICC）のみを推定するnullモデル」として単独で意味を持つ標準的なユースケース
  （マルチレベルモデルの"null model"）だが、他手法（FE・OLS/WLS/Logit/Probit/IV）
  との一貫性を優先し`validate_role_non_empty`で拒否する。nullモデル・ICC推定のサポート自体は
  別途検討中（5章参照）。
- **1-way REは不均衡パネルを無条件でサポートする**（FEの1-wayと同じ扱い）。**2-way RE
  （`effects`が2要素）はバランスパネルのみ**で、不均衡パネルは`ValidationError`（`validate_balanced_panel`を
  FEの2-wayと共有。不均衡の2-way REは未対応、5章）。検証の順序はFEの2-wayと同じで、singleton検出
  （個体・時点）→バランスパネルの検証。
- **singletonエンティティの扱いがlinearmodelsより厳格**: REのσ_ε²推定は内部で1-way FE推定を
  呼び出しその残差分散を再利用する設計（3.4節）のため、`FeInput`と同じsingleton検証を
  継承し`T_i=1`のエンティティを含むデータは`PanelError::SingletonGroup`で失敗する。一方
  `linearmodels.RandomEffects`自身はsingletonエンティティを問題なく処理できる（該当行の
  entity-demean値が単に0になるだけで、REの数学的定義自体はsingletonを許容するため）。この
  相違は「σ_ε²の推定はFEのwithin回帰の残差分散をそのまま利用する」という設計の意図的な
  帰結であり、ベンチマーク/テストフィクスチャは全エンティティ`T_i>=2`を確保して作成する。
- between回帰は切片+傾き`k`個で`k+1`パラメータのため個体数`N > k+1`が必要（`N <=
  k+1`だと`PanelError::BetweenRegressionFailed`。`linearmodels`自身も`N=k+1`ちょうど
  で`ZeroDivisionError`になることを実地確認済み）。
- 欠損値（null・NaN/無限大）は常にエラー（方針は[`docs/guide/validation.md`](../guide/validation.md)）。

## 2. 結果構造体

`REResult`（`#[pyclass]`）が公開する項目: `params` / `std_errors` / `test_stats`（**t検定**） /
`p_values` / `conf_lower` / `conf_upper` / `param_names`（`param_names[0]`は常に`"const"`） /
`residuals` / `dep_var_name` / `n_obs` / `df_resid` / `df_model` / `n_groups`（`dict[str, int]`、`effects`の列名→グループ数、`effects`の順） / `sigma2_eps` / `sigma2_u` / `sigma2_lambda`（2-wayのみ） / `theta`（1-wayのみ） / `theta_entity` / `theta_time` / `theta_total`（2-wayのみ） / `cov_type` / `dk_bandwidth_used` / `dk_kernel_used` /
`f_statistic` / `f_p_value`（傾き係数が無ければ`None`） / `log_likelihood` / `aic` / `bic` / `r_squared_within` /
`r_squared_between` / `r_squared_overall` / `hausman_statistic` / `hausman_p_value` /
`hausman_df`。

- **`n_groups`**: `effects`の列名をキーにした`dict[str, int]`（FEと同じ定義、`fe-spec.md`「結果構造体」
  参照）。1-wayは1項目、2-wayは2項目で、2-wayはバランスパネル必須のため2つ目の件数は各個体の
  観測数と一致する。`dk_time`は含まない。
- **`hausman_*`・`r_squared_*`は1-way・2-wayとも計算される**（3.6・3.7節）。`hausman_*`が`None`に
  なるのは、検定できる傾き係数が無いとき（1-wayは時間変化のある列が無い、2-wayは2-way within変換後に
  分散のある列が無い、または残りがすべて識別できない列）だけ。
- **`variance_method`**: 実際に使った推定法（正規化した小文字の`str`。`sigma2_*`・θが、どの推定法の値かを示す）。
- **分散成分と準偏差変換の重み**: `sigma2_eps`（σ_ε²）・`sigma2_u`（σ_u²、負の推定値は0に切り上げた値）は1-way・
  2-wayとも`float`。`sigma2_lambda`（σ_λ²、同じく0に切り上げ）は2-wayのみで1-wayは`None`。θは、1-wayは
  `theta`（`dict[str, float]`、キーはエンティティIDの文字列表現を辞書順に並べたもの（整数IDでも`"10"`が`"2"`より前）→θ_i。`θ_i`は観測数`T_i`で決まるため不均衡パネル
  でだけ個体間で異なる）、2-wayは`theta_entity`（θ₁）・`theta_time`（θ₂）・`theta_total`（θ₃、θ₁θ₂ではない）
  の`float`で、使わない側は`None`（`hausman_*`と同じ「該当しなければ`None`」の型安定な形）。
  値は`plm::ercomp`の`σ²`・`theta`（1-wayは不均衡パネルも）と一致し、1-wayは
  `linearmodels`の`variance_decomposition`・`theta`とも一致する（不均衡パネルは
  `fit(small_sample=True)`のとき。既定の`small_sample=False`はσ_u²の式が違う、3.1節）。分散成分と`theta*`は
  列名キーにせず意図的にこの形のままにしている（理由は`panel-common.md`2.1節）。
- **`dk_bandwidth_used`**: `cov_type="dk"`のとき実際に使われたバンド幅（FEと同じ意味、`fe-spec.md`
  「結果構造体」参照）。`dk`以外は`None`。ハウスマン検定の補助回帰が内部で解決するバンド幅は
  本体と同じ値だが、この項目はRE本体の`fit()`で解決した値を報告する。
- **REは切片を持つ**ため`param_names[0]`が常に`"const"`になる（FEはwithin変換で切片が構造的
  に消えるため無い）。
- **`estimator()`（内部委譲した`OlsEstimator`）とRE自身のgetterの使い分けはFEと同型だが
  `aic`/`bic`の扱いだけ異なる**: `params`/`param_names`/`residuals`/`dep_var_name`/`n_obs`/
  `log_likelihood`/`aic`/`bic`は`estimator()`からそのまま取得する——`ReEstimator`自身は
  `aic()`/`bic()`メソッドを持たない（REの`df_model`が`OlsInput::k()`と自動的に一致する設計
  のため、FEのような独自再計算が不要、後述「`df_resid`」参照）。`std_errors`/`test_stats`/
  `p_values`/`conf_lower`/`conf_upper`/`df_resid`/`df_model`/`f_statistic`/`f_p_value`/
  `r_squared_*`/`hausman_*`はRE自身のgetterから取得する。
- **RE自身に`fixed_effects()`のような追加メソッドは無い**: ハウスマン検定は`fit()`内で
  自動計算済みの値をそのまま`REResult`のフィールドとして持つだけで済む（FEの
  `fixed_effects()`のような別メソッド化は不要）。`REResult`に`estimator`のような非公開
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
    `VARIANCE_COMPONENT_WITHIN_REGRESSION`）。以前は最終回帰の特異性（`DESIGN_MATRIX_SINGULAR`）に
    落ちていた。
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

`effects`が2要素の2-wayでは、`plm::ercomp(effect = "twoways", method = "swar")`のバランスパネルの
式と同じ、3つの独立な式で3つの成分を決める（数値照合済み。不均衡は対象外）。`N`は個体数、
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
  単位数が`K_b + 1`以下なら`BetweenRegressionFailed`（`ComputationError`ではなく`ValidationError`。
  個体平均・時点平均のどちらの回帰かがメッセージに入る。`K_b`は別名を落とした後の数）。別名を落とした後の設計行列は
  通常特異にならない（非有限値などでは同じバリアントで失敗する）。最終回帰の設計行列は全列を残すため、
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
- **バランス**（1-wayは全個体の観測数が等しい、2-wayは常に）は`plm`の`dfcor = 1`の閉形式:
  `σ_ε² = Q_w/(O - N)`（2-wayは`O - N - T + 1`、`K`は引かない）、`σ_u² = Q_id/(T·N) - σ_ε²/T`、
  `σ_λ² = Q_ts/(N·T) - σ_ε²/N`（`O`は総観測数、`N`は個体数、`T`は時点数）。
- **不均衡の1-way**は`plm`の`dfcor = 3`（固定）のトレース項の式で、`M·(σ_ε², σ_u²)ᵀ = (Q_w, Q_id)ᵀ`を
  2×2の連立として解く。`Z = [1, X]`、`B = Σ_i T_i z̄_i z̄_i'`、`S = Σ_i T_i² z̄_i z̄_i'`、
  `W = Z'Z - B`として、`wallace_hussain`は`M_w,ν = O - N - tr((Z'Z)⁻¹W)`、
  `M_w,η = tr((Z'Z)⁻¹W(Z'Z)⁻¹S)`、`M_id,ν = N - tr((Z'Z)⁻¹B)`、
  `M_id,η = O - 2tr((Z'Z)⁻¹S) + tr((Z'Z)⁻¹B(Z'Z)⁻¹S)`。`amemiya`は`M_w,ν = O - N - K`、`M_w,η = 0`、
  `M_id,ν = N - 1 + tr((X̃'X̃)⁻¹C)`（`C = Σ_i T_i(x̄_i - x̄)(x̄_i - x̄)'`）、`M_id,η = O - ΣT_i²/O`。
  不均衡の2-wayは対象外（`ValidationError`のまま）。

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

### 3.2 θ（準偏差変換の重み）

`θ_i = 1 - sqrt(σ_ε² / (T_i・σ_u² + σ_ε²))`（Baltagiの教科書通りの式、`compute_theta`が
エンティティごとに計算）。REはentity方向のみのため`T_i`を直接使うこの式は教科書レベルで
不均衡対応済みであり、FEの2-wayのような反復アルゴリズムは不要。

`quasi_demean_transform`（`quasi_demean_column`をθパラメータ化した共通の準偏差変換関数、FEは
全エンティティに`θ_i = 1.0`を渡す特殊ケースとして扱う）を`y`・各`x`列に適用する。**REは
切片を持つ**ため、切片復元用の定数列（すべて1.0）にも同じθを適用してから
`OlsEstimator::fit(include_intercept=false)`に渡す（`linearmodels.RandomEffects.fit()`の
ソースで、`exog`に含まれる定数列自体も他の説明変数と同じ`quasi_demean`処理を受けている
ことを確認済み）。単純に`include_intercept=true`を使うと変換されない生の`1.0`列になって
しまうため、この手動追加が必要。

**2-wayのGLS変換**は`y - θ₁ȳᵢ. - θ₂ȳ.ₜ + θ₃ȳ..`で、`y`・各`x`列と切片復元用の定数列（変換後は
`1 - θ₁ - θ₂ + θ₃`倍）に適用してから`OlsEstimator::fit(include_intercept=false)`に渡す。
`quasi_demean_column`は1つのグルーピングしか扱えず、FEの2-wayのように「entityでquasi-demean→
その結果をtimeでquasi-demean」の2段階適用（θ₁・θ₂のみ使う）では`θ₃ ≠ θ₁θ₂`のためGLS変換に
ならない。そこで3つの平均を同時に引く`quasi_demean_two_way`（`panel/common/transform.rs`、バランスパネル前提）を
用意した。θ=(1,1,1)で2-way within変換、θ=(θ₁,0,0)・(0,θ₂,0)で1-wayのRE（entity方向・time方向）、
θ=(0,0,0)で変換なし（pooled OLS）になる。分散成分でも、`σ_u²`か`σ_λ²`の片方が0なら残りの成分だけの
1-way REに、両方0ならpooled OLSに退化する（`θ₃`は0、3.1.1節）。

### 3.3 `df_resid`/`df_model`

**`df_resid = n - k`**（FEの`n - N - k`とは異なる式。REはGLS変換でありFEのように
個体ダミー相当の自由度を消費しない）。`df_model = k`（変換済み定数列を含む設計行列の全列数、
`OlsInput::k()`）。2-wayも同じ式で、時点ダミー相当の自由度も消費しない（`plm`の`df.residual`と一致）。

`OlsInput::k()`は`include_intercept`フラグの値に関わらず設計行列の実際の列数を返すため、
`ReEstimator::fit`が`include_intercept=false`で変換済み定数列を手動追加していても、
`estimator().input().k()`は`linearmodels`の`wx.shape[1]`（`df_resid = wy.shape[0] -
wx.shape[1]`）と自動的に一致する。この副産物として`estimator().std_errors()`/`test_stats()`/
`p_values()`/`conf_lower()`/`conf_upper()`/`aic()`/`bic()`は委譲した時点で既に正しいRE
推定量になっている（`linearmodels.HomoskedasticCovariance`の`cov_type="unadjusted"`実装を
確認済み）ため、FEのように`cov_params`を独自に作り直す必要は無い。

一方`estimator().f_statistic()`/`f_p_value()`・`r_squared()`/`adj_r_squared()`はこの時点でも
正しくない（`has_intercept()==false`扱いになるため）。正しいF統計量・パネル固有R²は
下記3.4節・3.5節でRE独自に計算し直す。

### 3.4 `cov_type`対応

`linearmodels.RandomEffects.fit()`のソース確認で判明した重要な事実——**REは`cov_type`に
よらず常に`extra_df=0`**（FEのような`neffects`・「クラスター変数がentityを包含するか」の
条件分岐が一切不要）。REの変換済み設計行列には「省略された固定効果ダミー」が無く、切片も
含め全パラメータが実際に列として含まれているため、HC2/HC3のレバレッジもFEのLSDV相当の
フルレバレッジ補正ではなく、素の`h_ii = x_i(X'X)⁻¹x_i'`（実際の設計行列に対して直接計算する
だけ）で足りる。

FE実装時（`panel::fe`）のcov_type計算関数（`design_matrix_from_columns`・`xtx_inverse`・
分類/HC/cluster/DriscollKraay計算）は`panel/common/cov_params.rs`にFE/RE共有で移設済み（素のレバレッジは
`shared::covariance::leverages`）——
数式自体はFE実装時から変更しておらず、`k_correction`・レバレッジ配列を引数で受け取る汎用実装の
ため呼び出し側（REは常に`k_correction=df_model`・素のレバレッジ）を差し替えるだけで
再利用できる。

`ReEstimator`は`cov_type`に関わらず常に自前のフィールド（`std_errors`/`test_stats`/`p_values`/
`conf_lower`/`conf_upper`/`cov_type`）を保持する（Classical/HC1のような「`OlsEstimator`
委譲でも数値的に正しい」cov_typeであっても、Cluster/HACとの非対称なAPIを避けるため）。

- **2-wayも同じ規約**: 小標本補正・レバレッジ・自由度は1-wayと変わらず、`cluster`はどちらでも必須。
  個体と時点の同時クラスタリングは未対応（5章）。
- **HC2/HC3の参照実装が無い**: `linearmodels`は`RandomEffects`・`PanelOLS`どちらも
  "heteroskedastic"（HC1相当）しか持たない。REは`plm::vcovHC(fit, method="white1",
  type="HC2"/"HC3")`と比べる（バランス・不均衡とも`plm`自身のREと機械精度で一致する）。
- `ReCovType::Cluster`の`q`（傾き係数の数、切片を除く）は`df_model - 1`。`ReCovType::Dk`は
  `time`（必須の`TimeKeys`、`REOptions.dk_time`由来）を持つ。2-wayの時間次元（`ReInput.time`、`effects[1]`由来）とは独立で借用しない。
- **【linearmodels方式からfixest（R）・Stata型に変更】**: `Cluster`は当初
  `linearmodels`/`plm`に合わせStata流`(G/(G-1))×((n-1)/(n-k))`補正を使わずに独自計算して
  いたが、fixest・Stataの`xtreg,re vce(cluster)`利用者が期待する値と一致しないため変更した。
  REは`extra_df`が常に`0`（固定効果ダミーが設計行列に無くFEのようなネスト判定が不要）
  なため、`K`（`panel_cluster_cov_params`の`(n-1)/(n-K)`）は単純に`df_model`をそのまま
  渡せばよい——`OlsEstimator`自身の`cluster_cov_params`と数式的に同一になる
  （`plm::vcovHC(type="sss")`と同じ式）。`Dk`も同様にfixestの`vcov="DK"`に合わせ、
  `K=df_model`・`G`相当は`t_periods`を使う補正に変更した（FEの`Dk`と同じ式、3.3節参照）。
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
  バランス・不均衡とも全`cov_type`で機械精度で一致する（`tests/support/_tolerances_panel.py`の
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
（`tests/support/_re_oracle.py`の`r_squared`。個体平均を観測に展開した値への当てはめとして書く）と、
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
  | `classical` | `OlsEstimator`のClassical | `phtest(method = "aux")` |
  | `hc1`/`hc2`/`hc3` | `OlsEstimator`のHc1/Hc2/Hc3 | `vcovHC(method = "white1", type = "HC1"/"HC2"/"HC3")` |
  | `cluster` | `OlsEstimator`のCluster（`cluster`列） | `vcovHC(method = "arellano", type = "sss")` |
  | `dk` | Driscoll-Kraay（`panel_driscoll_kraay_cov_params`を補助回帰に適用） | `vcovSCC(maxlag = dk_bandwidth, type = "HC1")` |

  - **【補正式の混在を解消済み】**: 当初、補助回帰は`OlsEstimator`の補正式
    （Cluster: `G/(G-1)·(n-1)/(n-k)`、Stata・R型）を使う一方、RE本体のcluster標準誤差は
    `linearmodels`型の`n/(n-k)`のみだったため、同一の`REResult`内で補正式が混在していた
    （当時の既知の制約）。RE本体のCluster/Dkもfixest（R）・Stata型
    （`K=df_model`を使う`G/(G-1)·(n-1)/(n-K)`、3.4節参照）に揃えたため、この混在は
    解消済み——補助回帰・RE本体のいずれもStata/fixest型の補正を使う（補助回帰は
    RE本体とは別の回帰（説明変数`2k+1`個）である点は変わらない）。
  - **`cluster`に`effects`の先頭以外を指定した場合**: `plm`がクラスターにできるのはgroup/timeのみで
    リファレンスが無い。式自体はOLS本体の`CovType::Cluster`（statsmodelsで検証済み）と同じ
    ため計算して値を返す（`plm`との照合はentityクラスターのみ）。
  - **`dk`のバンド幅**: RE本体と同じ解決規則（`dk_bandwidth`、省略時
    `floor(4*(T/100)^(2/9))`）。スケールは補助回帰の`(t_periods/(t_periods-1))×
    ((n-1)/(n-k_aux))`（RE本体のDkと同じfixest型補正に変更、Wald検定の分母自由度も
    `t_periods-1`に揃える）。カーネル（`dk_kernel`）もRE本体と同じ。
  - 統計量の定義（Wald統計量）は`cov_type`によらず一定で、Wu-Hausman（IV、F版）とは異なる。
  - DKは時点数`T`→∞の漸近論に基づくため、`T`が短いと検定サイズが歪みうる。
  - `cluster`ではクラスター数`G`が補助回帰の傾き係数の数`2k`を超える必要がある
    （RE本体は`G > k`で足りるため、RE本体が成功してもfitが失敗しうる）。
- **`None`になるのは検定できる傾き係数が無い場合のみ**（時間変化のある列が無い、または残りがすべて
  別名の列のとき。説明変数がすべて時間不変の場合や、全ての時間変化列の個体平均を加えた場合に
  発生する。`x=[]`は拒否される）。補助回帰のランク落ち・Wald検定の特異性など、計算自体が成立しない場合は
  `hausman_*`を`None`にせず`RE.fit()`が失敗する（設計行列の多重共線性でエラーにするのと
  同じ方針。HC2・HC3の補助回帰にレバレッジが1の行があるときの`UNIT_LEVERAGE_OBSERVATION`も同じ）。ロバスト共分散が構造的に特異になる場合が典型で、`cluster`ではクラスター数`G`が
  補助回帰の傾き係数の数（`X*`の全傾きと、別名を除いた`X̃`の和。時間不変の列も別名も無ければ`2k`）以下
  （`ValidationError`、OLSの`InsufficientClustersForInference`と
  同じ事前検証）、`dk`では時点数`T`がRE本体の傾き係数の数`q`（時間不変の列も数える。ハウスマン検定の対象より
  多いか同数）以下（`T <= q`、`ValidationError`、全体F検定の条件。
  DK共分散のrankは`T-1`以下のため。FEのF検定と同じ事前検証
  `PanelError::InsufficientDkPeriodsForInference`）。RE本体は成功する入力でも、`cov_type="cluster"`で
  `G <= 2k`の場合はfitが失敗するため、`cov_type="classical"`等を指定するか
  クラスター数を増やす。singleton entity等による内部1-way FE推定の失敗は、
  分散成分（σ_ε²）推定が先に失敗するため`RE.fit()`自体が失敗する（時間不変変数は
  内部FE推定に渡さないので失敗の原因にならない）。
- **旧実装（削除済み）**: `Var(β_FE)-Var(β_RE)`の二次形式に`abs()`を適用する版は、
  非正定値の問題を隠す（負の二次形式が「大きな正の統計量」に化ける）ため置き換えた。

### 3.8 engine_pybind: エラー変換

`fe-spec.md`「engine_pybind: エラー変換」と同じ`PanelError` → `PyErr`変換（`panel_error_to_
pyerr`、FE/RE共有）を使う。RE固有の追加バリアントは`BetweenRegressionFailed`（between回帰の
失敗）・`QuasiDemeanedRegressionFailed`（最終的な準偏差変換後の委譲回帰の失敗）で、いずれも
FEの`WithinRegressionFailed`と同じく内側の`LeastSquaresError`の分類に従う（特異行列等なら
`ComputationError`、それ以外は`ValidationError`）。例えばbetween回帰は`N <= k + 1`（`N`=個体数）
だと内側が観測数不足になり`ValidationError`になる。

## 4. テスト

- Python主リファレンス: `linearmodels.RandomEffects`（`fit(small_sample=True)`、classical/hc1。
  バランスパネルでは既定と同じ値）。Rクロスチェック: `plm`（`model="random"`、
  `benchmark/panel/run_plm_benchmark.R`）。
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
  `linearmodels`（`small_sample=True`）で、手計算（`tests/support/_re_oracle.py`の`swamy_arora_one_way_sigma2_u`、`plm`のソースどおりに
  観測ごとの行列で書いたもの）は補助の検算。
- **【例外】** `cov_type="cluster"`/`"dk"`の標準誤差・推論統計量は
  `linearmodels`ではなく`plm`を正とする（`linearmodels`独自の`n/(n-k)`補正から
  Stata・R型の補正（3.4節参照）に変更したため）。参照値は`plm::vcovHC(method = "arellano",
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
- 許容誤差: Classical/HC1は`linearmodels`と相対誤差`1e-8`（`tests/support/_tolerances_panel.py`の
  `re_reference`。実測は`1e-9`〜`1e-14`程度、不均衡パネルも同じ水準）で数値完全一致。Cluster/DK・
  HC2/HC3の`plm`クロスチェックは、標準誤差・推論統計量・F統計量を全シナリオ`1e-8`で
  比べる（`tests/support/_tolerances_panel.py`の`re_crosscheck.rtol`）。不均衡パネルも`plm`自身のREと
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
  plmのソースどおりに観測ごとの行列で書いた手計算（`tests/support/_re_oracle.py`）とも比べる。許容誤差は
  `tests/support/_tolerances_panel.py`の`re_variance_method`（機械精度。絶対年の列を含む入力のみ丸め誤差が拡大する統計量で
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
- **2-way（単一リファレンスの例外）**: `linearmodels`は2-way REを持たないので、参照は`plm`
  （`effect = "twoways"`・`random.method = "swar"`）だけ（`re_two_way.json`、
  `tests/panel/test_re_two_way_reference.py`）。全`cov_type`で係数・推論統計量・F統計量・分散成分・3つのθ・
  ハウスマン検定を比べる。ハウスマン検定は補助回帰を再現して`X̃`を名前で選んだ値（3.7節）。対数尤度・AIC・BIC・
  パネル固有R²は`plm`が持たず`plm`の係数からの手計算（独立性は限定的）で、対数尤度・AIC・BICは`plm`の重みで
  変換したデータのstatsmodels OLSとも比べる。説明変数がすべて一次元でしか変わらない入力は`plm`が失敗するため、
  手計算（`tests/support/_re_oracle.py`）だけが参照。許容誤差は`tests/support/_tolerances_panel.py`の
  `re_two_way`（機械精度。絶対年の列を含む入力の丸め誤差に敏感な統計量だけ緩める）。
- `aic`/`bic`は`estimator()`（内部`OlsEstimator`）からそのまま取得するため、FEのような
  Rクロスチェック限定の例外は無く`linearmodels`と直接比較できる。

## 5. 未実装・未対応

- **nullモデル・ICC推定のサポート**（`x=[]`、検討中）: 分散成分のみを推定する
  マルチレベルモデルの標準的なユースケースだが、v1は他手法との一貫性を優先し`x`の空リストを
  拒否している。
- **不均衡パネルの2-way RE**: FEの2-wayと同じく`ValidationError`で拒否する（`validate_balanced_panel`を共有）。
  3つの重みの閉形式（3.2節）はバランスパネルでしか成り立たない。`plm`は不均衡の2-wayにも3つの推定法の
  モーメント行列を持つが、数値検証はしていない。
- **個体と時点の2-way clustering**: クラスターは1列だけ（FE/RE共通、`panel-common.md`3.2節）。
