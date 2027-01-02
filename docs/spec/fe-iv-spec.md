# FEIV 仕様書（FE-2SLS・FE-GMM）

FEIV（固定効果つきの操作変数法。`estimator`で2SLSとGMMを切り替える）の確定済み仕様。実体は「within変換＋2SLS/GMM」で線形。
`engine/src/panel/fe_iv.rs`（`common`・`two_sls`・`gmm`の3つの子モジュールを持つ親。`iv/`と同じ構成）・
`engine/src/panel/fe_iv/`（`common/`: 入力型と前段、`two_sls/`: `FeTwoSlsEstimator`、`gmm/`: `FeGmmEstimator`）・
`engine_pybind/src/panel/fe_iv.rs`と`fe_iv/`（`options`・`option_values`・`gmm_setup`・`input`・`fit`・`result`）・
`python_package/econometricsmodels/panel/fe_iv.py`として実装済み。
FE/REと共通の設計判断（`effects`の引数設計・`cov_type`の対応・共通化方針）は[`panel-common.md`](./panel-common.md)、
FEの内部実装（within変換・自由度・`cov_type`・R²・固定効果の復元）は[`fe-spec.md`](./fe-spec.md)、
IV本体（2SLS・GMM・診断）は[`iv-spec.md`](./iv-spec.md)を参照し、本ドキュメントにはFEIV固有の内容のみを記載する。
定義式（推定量・共分散・検定分布・診断）の正本は`docs/methods/fe_iv.md`で、ここには重複させない。

## 1. スコープ

- 対象: `effects`は1〜5列（FEと同じ。1-way・2-way（不均衡も可）・3列以上）。切片は持たない（固定効果が吸収する）。
- 対象外（確定）: First-differences IV、RE-IV（EC2SLS）、Hausman-Taylor。時間不変の内生変数＋時間不変の操作変数は識別されず、
  「固定効果を除くと一定」のエラーになる。
- 自由度は`fixest`に合わせる（`df_model = k + n_absorbed`、`df_resid = n − df_model`。`n_absorbed`の数え方は3.3）。

## 2. API

3層構成: `FEIV(data, y, x_exog, x_endog, instruments, effects, *, options)`（python_package）→
`fit_fe_iv`（engine_pybind）→`FeTwoSlsEstimator::fit`・`FeGmmEstimator::fit`（engine。`estimator`で振り分ける）。
必須の列は`data`の直後（`docs/spec/api-conventions.md`）。コンストラクタでは検証せず、`fit()`で初めて`_lib`を呼ぶ。
`FEIVOptions`は`_lib`の再輸出（独自クラスにしない）。`summary()`・`predict()`は持たない（FEと同じ）。

### 2.1 2SLSとGMMは1つのクラスにする（IVと同じ）

`FEIVOptions.estimator`（`"2sls"`既定・`"gmm"`）で切り替え、`FEIV`・`FEIVResults`は1組にする。IVとのインターフェースが大きく異なると利用者が分かりにくくなるため、IVと同じ形にする（IVで推定量ごとにクラスを分けなかったのも同じ理由）。
2SLSとGMMで結果の項目・メソッドは同じにする（IVのGMMだけが`wu_hausman_*`を持たない差は別Issueで解消する）。**推定量が持たない項目・メソッドは無く**、
`None`やエラーで表す差は設けない。違いは次のとおり:

- 推論の分布（2SLSはt・F、GMMは正規・χ²）、過剰識別検定（2SLSは`cov_type`に追従するSargan・Hansen J、GMMは重みのHansen J。3.4）。
- `c_stat()`の重み: GMMは`fit()`の重み（`one_step`は`Classical`）、2SLSは`cov_type`の系統（3.5）。2SLSの`cov_type="dk"`はDK型の重みが型に無いので
  `C_STATISTIC_COV_TYPE_NOT_SUPPORTED`（`ValidationError`）で弾く（近似を黙って返さない。IVの`hac`は重みに対応があるが、FE-GMMは`Hac`・DKの重みを型に持たない）。
- 第一段階・弱操作変数診断・Wu-Hausmanは第一段階（と最小二乗の補助回帰）だけに依存し、GMMの点推定にも重みにも依らない。`cov_type`は`fit`のもので、GMMの重みとは独立。
  同じデータ・同じ`cov_type`なら2SLSと同じ値になる（3.4）。

### 2.2 `FEIVOptions`

`estimator`（`"2sls"`既定・`"gmm"`）、`cov_type`（既定`"classical"`、`classical`・`hc1`〜`hc3`・`cluster`・`dk`。`hc0`は無い）・`cluster`・`dk_time`・`dk_bandwidth`・`dk_kernel`（`fe-spec.md`3.3節。係数・モーメント条件の分散・弱操作変数の診断が同じカーネルを使う）・`confidence_level`（既定0.95）・
`tol`・`max_iter`（交互射影。FEと同じ）。`cov_type="cluster"`では`cluster`が必須（`panel-common.md`参照）。`dk_time`は`effects`と独立で、`cov_type="dk"`のとき必須
（`effects`の列は借用しない）。`include_intercept`は持たない。

### 2.3 GMMのオプション

上の項目に、`gmm_type`・`gmm_weight_type`・`gmm_max_iter`・`gmm_tol`・`raise_on_non_convergence`を足したもの。名前と規則は`IVOptions`と同じ
（既定`None`→使われるモードの実効既定値。使われないモードでの明示指定は`ValidationError`。`estimator="2sls"`での明示指定も`OPTION_UNUSED`）。決定:

- **`gmm_weight_type`の語彙は`classical`・`robust`・`cluster`の3つ**。`hac`は型に無い（`OPTION_UNKNOWN_VALUE`）。IVの`hac`重みは行単位のNewey-Westで、
  `hac_time`が全行で異なる値を要するためパネルに使えない。DK型の重み（時点ごとに集計したモーメントにカーネル）は、重み行列のランクが時点数`T`以下になり、
  `l`より大きい`T`を要するので、`T`が6前後のミクロパネルでは実用にならない。必要になれば値を足せる（互換）。
- **重みの既定は`classical`**（IVと同じ）。`cov_type`の既定が`classical`であることと揃え、`cluster`列を
  暗黙に補わない（`panel-common.md`参照）。`classical`の2段階GMMは2SLSと同じ点推定になる。パネルでは
  within変換した誤差が個体内で相関する（個体内で和が0）ので、公開ドキュメントでは`cluster`重みを勧める
  （`robust`は小`T`で妥当でない。3.5）。
- `cluster`は`cov_type`と重みで共用し、どちらかが`cluster`なら必須。どちらも使わないときに指定すると`ValidationError`。
- `gmm_type="one_step"`は重み`(Z̃'Z̃)⁻¹`を使い、重みの種類を持たない（`gmm_weight_type`は`None`。指定すると`ValidationError`）。
- `cov_type`は重みと独立のサンドイッチ一般形で決まる（`gmm_weight_type`と自由に組み合わせられる）。`hc0`は無い。

- `windmeijer`（`bool`、既定`False`）はIVと同じ。許すのは`two_step`で、重み`robust`と`cov_type="hc1"`、または重み`cluster`と
  `cov_type="cluster"`（同じ`cluster`列）。使われないモードは`OPTION_UNUSED`、`cov_type`の不一致は`WINDMEIJER_COV_TYPE_MISMATCH`（IVと同じ
  `code`。`allowed`はFEIVに`hc0`が無いので`["hc1"]`か`["cluster"]`）。

### 2.4 結果

`FEIVResults(raw)`は2SLSの項目に加えて`estimator`・`gmm_type`・`gmm_weight_type`（`one_step`と2SLSは`None`）・`windmeijer`（2SLSは`False`）・`n_iter`・`converged`を持つ。
`weak_instrument_f_statistics`・`first_stage`の`x_endog`の順は、`_lib`の結果が保証する（`IVResults`と同じ。
`iv-spec.md`3.10節）。係数・標準誤差・推論・`df_*`・`n_groups`・`dk_bandwidth_used`・`dk_kernel_used`・`n_clusters`・`cluster_used`・`residuals`、
Wald F（`wald_*`）、`first_stage`（`dict[str, FEResults]`）、`weak_instrument_f_*`・`overid_*`（`cov_type`に追従。3.4）・`wu_hausman_*`、R²3つ、`fixed_effects`、
`n_clusters`・`cluster_used`は`cov_type="cluster"`、またはFE-GMMで`gmm_weight_type="cluster"`のときだけ値を持つ（`iv-spec.md`と同じ規則）。
診断メソッド`cragg_donald()`・`kleibergen_paap()`・`effective_f(*, alpha)`（3.4）を持つ。`log_likelihood`・AIC・BICは出さない。

`estimator="gmm"`の結果の推論は`stat_dist="normal"`（`stat_df`は`None`）、`wald_*`は`wald_dist="chi2"`（`wald_df_denom`は`None`、`wald_df_num`は`k`。Waldは`k`で割らない）、
`overid_*`はHansen J。それ以外（R²3つ・`n_groups`・`c_stat()`・第一段階・弱操作変数診断・Wu-Hausman・`fixed_effects`）は2SLSと同じ形。

統計量の命名はIVに合わせる（`wald_*`＋`stat_dist`）。FEの`f_statistic`系ではない。`estimator="2sls"`は`stat_dist="t"`・`wald_dist="f"`、`"gmm"`は
`"normal"`・`"chi2"`（型は`Literal["t", "normal"]`・`Literal["f", "chi2"]`）。

**R²**は構造残差ベースの`r_squared_within`・`_between`・`_overall`（FEと同じ3つ）。係数に`β̂`、`X`に実際の内生変数を使い、
within=`1 − e'e/ỹ'ỹ`、between=個体平均に`β̂`を当てはめた残差、overall=元の`y`・`X`に`β̂`だけを当てはめた残差。負や1超になりうる。
`adj_r_squared`は出さない。IVの`r_squared`（`1 − SSR構造残差/SST`）と揃う。`fixest`の`wr2`は第二段階の残差ベースで定義が違い、照合に使えない（6.2）。

**`residuals`**はwithin変換後の空間での構造残差`ỹ − X̃β̂`（`FEResults.residuals`と同じ空間）。第二段階の残差ではない。

### 2.5 事後診断と`source_data`

診断の公開形は`CLAUDE.md`の規約（推定量の妥当性・識別に属するものは`fit()`時に計算してプロパティ、利用者の選択が入るものは独立メソッド）に従う。

- `fit()`時に計算してプロパティ: 部分F（弱操作変数）・Wu-Hausman（両推定量）、過剰識別検定（2SLSはSarganかHansen J、GMMはHansen J）。
- 事後診断のメソッド: `cragg_donald()`・`kleibergen_paap()`・`effective_f()`・`c_stat()`（いずれも両推定量）。
  `fit()`では計算しない（`fit()`の計算量を増やさない）。`cov_type`は`fit()`のものを使い、メソッドの引数にしない。
- メソッドのために結果が`fit()`に渡した`DataFrame`への参照（`source_data`。コピーしない）・列の役割・解決済みのオプションを保持し、**呼び出しのたびに再推定する**
  （設計行列を結果に持たせない）。呼び出しの間にそのデータを変えないことをdocstringに書く。
- `fixed_effects`はプロパティだが、同じ仕組みで初回の参照時に再推定し、Python側の結果が保持する（`api-conventions.md`7章）。
- 戻り値は診断ごとの専用frozen dataclass（`CraggDonaldResult`・`KleibergenPaapResult`・`EffectiveFResult`。FEIVはIVと共有、組み立ては`_results_utils.py`）。
  p値の無い診断があるので`DiagnosticResult`は継承しない。`CStatisticResult`はIVと**同じ型を使い回す**（`IVResults.c_stat()`・`FEIVResults.c_stat()`）。
  臨界値は水準をキーにした`dict[float, float]`。
- 定義できないときは`None`でなく理由つきのエラー: `ALPHA_OUT_OF_RANGE`・`EFFECTIVE_F_ENDOGENOUS_COUNT`（`ValidationError`）、
  `WEAK_INSTRUMENT_STATISTIC_UNDEFINED`（`ComputationError`）、`C_STATISTIC_UNDEFINED`（`ComputationError`）。原因（共線・完全フィット・共分散のランク落ち・レバレッジ1）は
  1つのコードにまとめ、文面の括弧内に列挙するだけで区別しない。

### 2.6 `first_stage`と`fixed_effects`（両推定量）

- 第一段階は内生変数ごとに`FeEstimator`の後半（変換済みの列を受け取る内部経路）で1回だけ推定し、`X̂`の作成（2SLS）と`first_stage`の両方に使う
  （IVの第一段階が二重に計算される問題を最初から避ける）。ループは`fe_iv/common/first_stage.rs`の`run_first_stages`で、FE-2SLSとFE-GMMが共有する。
  GMMは第一段階を**点推定の前**に回す（共線な外生変数・操作変数を`GMM_WEIGHT`でなく`stage=FIRST_STAGE`・`columns`つきで報告するため。第一段階は点推定に依存しない）。第一段階の要約（残差・係数）は点推定の間も持つが、`tilde`は元々最後まで持つのでピークRSSは変わらない（実測、`docs/performance/fe_iv.md`）。GMMの`fit()`は第一段階の分だけ重くなる。
- `first_stage`は既存の`FEResults`を返す（`f_statistic`等は`None`）。結果を作るとき、**固定効果の値をその場で計算して`LazyFixedEffects::Computed`にする**
  （`FeEstimator`を保持しない。辞書は個体数に比例する小さなもの）。残るのは内生変数ごとの残差（8nバイト）とスカラー・係数類だけで、第一段階側でも
  `fixed_effects`が使える。`FeEstimator`から`FEResult`を作る変換は`engine_pybind`内の`pub(crate)`関数で、Pythonから見える面は増えない。
- `fixed_effects`は`α_i = ȳ_i − x̄_i'β̂`（`β̂`は構造の係数、`X`は実際の内生変数）。`fixest`の`fixef`は`mean(y − Xβ̂)`と中心化の差を除いて一致する。
  基準化はFEと同じ（連結成分ごと）。GMMでは`β̂`がGMMの係数になるだけで同じ復元（`fixed_effects_of`）を呼ぶ。どちらの推定量も構造式の`y`・`X`の`FeInput`は保持せず、
  呼び出し時に`structural_fe_input`で`input`から組み立てる（`fixed_effects`は再推定を伴うので追加のコストは小さく、`fit()`後に`n(1+k)`個の複製を持たない）。
  交互射影が引いた効果（`absorbed`）だけ保持する。

### 2.7 pickle

`source_data`（使った列だけ）を状態に含め、`rebuilt_from`で作り直せる部分は状態に入れない。第一段階の`FEResult`は`Computed`なのでそのままpickleできる。
`FEIVResults`は`DataFrame`とオプションを保持する（診断・`fixed_effects`・`c_stat()`が再推定する）。

## 3. engine

### 3.1 入力型

`PanelIndex`は`Vec<GroupCodes>`＋効果の列名のK次元。DKの時点キーは効果の次元とは別に持つ（`dk_time`は`effects`と独立）。
`FeIvInput { y, dep_var_name, x_exog, x_endog, instruments, index }`は役割ごとの列と名前を`RoleColumns`にまとめて渡す。列は`faer::Mat`ではなく
列スライス（`WithinTransform`が列単位のため）。`x_exog`は空でもよい。`x_endog`・`instruments`は非空（`ROLE_EMPTY`）。

効果の種類は`FeEffects`（`OneWay`・`TwoWay`・`MultiWay`）。1-wayと均衡な2-wayは閉形式、それ以外（不均衡な2-way・3列以上）は交互射影。
`effects`はentity/timeの意味を持たず、同じ組合せの複数行を許す（バランスの判定は「`n == N×T`かつ重複なし」）。

### 3.2 `FeTwoSlsEstimator::fit`

1. `ensure_serial()`、`InsufficientInstruments`（`len(instruments) < len(x_endog)`）。
2. singleton検出（`ensure_no_singleton_groups`。FEの事前検証と同じ関数。FEIV側で複製しない）。観測が1つしかないグループはエラーのまま（欠測値を自動除外しない方針と揃える。除去すると行の対応（`residuals`の長さ・クラスターとDKのキー・`fixed_effects`）が入力とずれ、役割列が4種あるFEIVでは全列で同じ行を落とす仕組みも要る）。
3. 全列（`y`・`x_exog`・`x_endog`・`instruments`）を**1回だけ**within変換する（`prepare_within`。FE-2SLSとFE-GMMで共有。`noise`・グループ索引・連結成分も共有）。
   反復法のため変換が高コストで、第一段階を内生変数ごとに回すと変換が繰り返されるので、変換済みの列を渡す内部経路を最初から設ける。
4. 変換後の分散ゼロ検出（全役割）、`y`の個体内定数、自由度の検証（3.3）。
5. 第一段階: 内生変数ごとに`FeEstimator`の後半で回す（`y=x_endog[j]`、`x=x_exog ++ instruments`、同じ`effects`・`cov_type`）。失敗は`stage=FIRST_STAGE`付き
   （`PanelError::InStage`）。`X̂ = [x̃_exog, x̂̃_endog]`（内生列は第一段階の当てはめ値）。
6. 点推定`β̂ = (X̂'X̂)⁻¹X̂'ỹ`（共有の`two_sls_point_estimate`）、構造残差`e = ỹ − X̃β̂`（`X̃`は実際の内生変数）。完全フィット検査は構造残差で行う
   （`SecondStageFailed`の`stage=SECOND_STAGE`）。
7. `panel_cov_params`に`X̂`と構造残差を渡す。`inference_table`（t分布）、`wald_f_test`。

**第一段階は`iv::two_sls`のコアではなく`FeEstimator`で推定する**。理由: `TwoSlsEstimator`・`compute_first_stage`は自由度が`n − k`固定で、吸収した固定効果の数を
渡せない。`FeEstimator`なら自由度・`cov_type`・F統計量が自動的にFE準拠になり、`first_stage`も`FEResults`で返せる。

第一段階の共分散はIV本体と揃える: 標準誤差が計算できないときはエラー、それ以外は第一段階のFだけを`None`にする。FEの`panel_cov_params`は
クラスター数・時点数が検定する傾きの数以下だとWald Fのために弾くので、`PanelCovInput::tests_slopes`（`false`で`G > q`・`T > q`の検査を省き`f_statistic`を`None`にする）で切り替える。
標準誤差に関わる検査（`G >= 2`、2グループ退化、完全適合）は残す。構造式は`G <= k`でエラー。

**第一段階の`FeEstimator`は推定量に保持しない**: 第一段階の推定量は生の列・within行列・残差を持ち、内生変数の数だけ`fit`の終わりまで
持つとピークメモリがその数に比例して増える（内生3個・操作変数5個、n=100万で第一段階1つにつき約16列分）。`fit_with_first_stages(.., consume)`が、
各第一段階から部分Fと第二段階・Wu-Hausmanに要る量（当てはめ値・残差・係数）を取り出した直後に`consume`へ渡して手放す。推定量が持つのは、
CD・KP・有効Fが読む`FirstStageWithin`（`[x̃_exog, z̃]`を1つと`x̃_endog`の各列。第一段階の`within_input`とビット単位で同じ）だけ。
IV本体の`compute_first_stage_with`と同じ方針。

**構造残差の完全適合の判定**（`structural_fit_is_perfect`）は、交互射影の誤差を`|β̂_j|`倍した各`x`の分まで見積もる
（変換後の列に射影の誤差が残るので、厳密な0と比べない）。

### 3.3 自由度と`n_absorbed`

`neffects`（`n_absorbed`）は`FeEstimator`と同じ`Σn_d − (K−1)`（連結成分の数やネストによるランク落ちは引かない。`fixest`流）。検証は構造式（`n > k + neffects`）が先、
第一段階（`n > l + neffects`、`l = k_exog + k_instruments`）が後（IVの`validate_observation_counts`と同じ層分け）。

共有関数のシグネチャ（単一の`n_absorbed`）は変えず、診断ごとに渡す数を呼び出し側が決める:

| 診断・`cov_type` | `n_absorbed` |
|---|---|
| 古典の部分F・CD・`Classical`・HC系・DK | `neffects`（全部の効果。DKは`fixest`の`K.fixef="full"`） |
| `Cluster` | `fe_cluster_k_correction`の`K − l`（入れ子の次元を除く） |

`lfe`・`ivDiag`は連結成分が複数のパネルで本実装・`fixest`と1ずれる（`lfe`は階数を正確に数える）。入れ子の第3の効果では3者とも真のランクより多く数える。
この差は公開ドキュメントに書く。

**ivDiagのクラスターの`K`**: `ivDiag`のクラスター頑健共分散は`lfe::felm`で、固定効果のどれかがクラスター列にネストすると、ネストしない固定効果も`K`から外す（`fixest`・本実装はネストした効果だけ。1-wayはネストした1効果を切片1個と数えるので一致）。
2-wayで個体・時点・region（個体を含む）のクラスターは、F・有効Fがともに`(N − K_lfe)/(N − K)`倍ずれる（baselineの個体クラスターで160.9対157.5、時点クラスターで348.5対290.9。`K_lfe=4`、`K`は9・43）。
どの効果もネストしない`sector`（行ごとに無作為）のクラスターは一致するので、これで比べる。2-wayの不均衡パネルだけ2e-9〜4e-9ずれる（lfeの反復的な吸収の収束の許容誤差と見られるが、確かめていない）。
`fixest`の`fitstat("cd")`は自由度に`n − n_endog − n_inst − 1`を使い、外生変数と吸収した効果を数えないので、本実装・ivDiagのCragg-Donaldの`F`の`(n − n_endog − n_inst − 1)/(n − 外生変数・操作変数・吸収した効果の数)`倍になる（baselineの1-wayで236/197 = 206.9/172.7）。

クラスターの`K`の規則（`fixest`の`ssc(fixef.K="nested")`）はFEと同じで、効果の列そのものがクラスターのときの扱いは
`fe-spec.md`を参照。

### 3.4 診断（FEIV）

弱操作変数診断（部分F・CD・KP・有効F）とWu-Hausmanは、第一段階（Wu-Hausmanは第一段階の残差を足した最小二乗の補助回帰）だけに依存し、第二段階の推定量にもGMMの重みにも依らない。
実装は`fe_iv/common/`（`first_stage.rs`・`weak_instruments.rs`・`wu_hausman.rs`）にあり、FE-2SLSとFE-GMMが共有する（診断は推定量が自分のフィールドから作る借用ビュー`WeakInstrumentView`を介して呼ぶ）。
有効Fの被説明変数は構造残差から`ỹ = e + X̃β̂`で作るが、`e = ỹ − X̃β̂`なので`β̂`が何でも同じ`ỹ`に戻る（GMMの係数でも同じ）。`cov_type`は`fit`のもので、GMMの重みとは独立。
同じデータ・`cov_type`ならGMMと2SLSで同じ値になる（engineの`gmm/fit/tests/first_stage.rs`が構造6種×`cov_type`×GMM方式で確かめる）。


- **過剰識別検定は`cov_type`に追従する**（IVの2SLSと同じ。`iv-spec.md`3.5節）。`classical`はSargan（次項）、`hc1`〜`hc3`はrobust重み、
  `cluster`はcluster重みのHansen J（`two_sls/overid.rs`。再推定の核はIVと共有の`shared/gmm_overid.rs`）、`dk`は`None`。
  `overid_test`（`"sargan"`/`"hansen_j"`）はIVと同じ`OverIdKind`（`FeTwoSlsEstimator::overid_kind()`・`FeGmmEstimator::hansen_j_kind()`）から作り、
  統計量が`None`のときだけ`None`。GMMは常に`"hansen_j"`。
  - **重みと尺度は固定効果つきGMMと同じ**にする（`FeWeightType::for_cov_type`で`cov_type`から重みを決め（`c_stat`と共用）、`S`の倍率は`FeWeightType::s_scale`）。
    同じ重みの2段階FE-GMMのHansen J（1段階目がFE-2SLS）と一致し、ダミー変数を明示した2SLSのscore検定（Wooldridge, 1995）に
    robustは`(n − n_abs)/n`を掛けた値、clusterはそのままの値とも代数的に一致する。IVと同じく`hc1`〜`hc3`は同じ値で、`S`にHCの補正は入れない。
  - **`dk`を`None`にする**理由: DK型の重みは型に無く、作っても短いパネルではほとんど棄却しない（単発のMonte Carlo（テストには含めない）、
    操作変数が妥当・`N=100`・名目5%・4000回・Bartlett・既定のバンド幅: `T ≤ 20`で0〜0.1%、`T=50`で約2%、`T=200`で約4%）。統計量が時点数で頭打ちになる。
    Sarganを返すと、頑健な`cov_type`で非頑健な値が黙って返る。
  - **`None`になる条件**（`fit()`は失敗させない。IVと同じ）: 丁度識別・内生変数なし、`dk`、`cluster`でクラスター数`G < l = k_exog + k_instruments`、
    重みの白色化・`Ĝ`の分解の`NearSingularMatrix`。
  - 棄却率（同じ条件の単発のMonte Carlo、個体FE）: 不均一分散の`T=6`でSarganは10.7%、robustのJは5.2%、clusterは4.4%。系列相関の`T=20`では
    Sarganが33.6%、robustが32.7%、clusterが4.7%（robustは系列相関を直さない。公開ドキュメントはclusterを勧める）。クラスターが少ないと
    clusterのJは棄却が少なすぎる（10個体・系列相関で2.2%）。
  - 再推定は、within変換した列を手放した後に回し、`Z̃`は弱操作変数診断が使う第一段階の行列を借りる（被説明変数には`ỹ`でなく構造残差を渡す。
    `J`は代数的に同じ）。列を持ったまま`Z̃`を複製すると、n=1,000,000・除外操作変数6本のピークRSSが変更前の約940MBから`cluster`で約1080MBに増えた
    （借用にすると約1000MB、`hc1`は約960MBで変更前と同程度。単発の計測）。
- **Sargan**（`classical`）: 構造残差を`Z̃ = [x̃_exog, z̃]`に回帰した`n·R²`相当。**`σ̂² = e'e/(n − n_absorbed)`**（`fixest`の`sargan`は`e'e/n`で、小`T`で過剰に棄却する。
  実測の棄却率（名目5%、`N=100`）は`e'e/n`で`T=3`が10.5%・`T=6`が7.3%・`T=20`が5.2%、`e'e/(n−N)`で4.8%・5.1%・4.7%。within残差の二乗和の期待値が`σ²(n−N)`なので、
  `n`で割ると統計量が`T/(T−1)`倍になる）。自由度は`len(instruments) − len(x_endog)`で、丁度識別と内生変数なしは`None`（IV本体は内生変数なしで`df = len(instruments)`だが、
  FEIVは内生変数が無い構成を対象にしない）。等分散前提。`fixest`との差は文書で説明する。
- **Wu-Hausman**: 補助FE回帰`ỹ ~ [x̃_exog, x̃_endog, v̂]`（`v̂`は第一段階の残差）を`cov_type`と同じ共分散で回し、`v̂`列のWald F。分母自由度は補助回帰のもの
  （Clusterは`G−1`、DKは`T−1`、それ以外は`n − k − k_endog − neffects`）。`fixest`の`wh`はiid前提なので、classical以外は一致しない（参照の作り方は6.2）。
  補助回帰は`tests_slopes=false`なので、`G`が`k+1`〜`k+k_endog`でも`v̂`の`k_endog × k_endog`部分行列で検定でき値を持つ（IV本体との違い）。
  例外はDKのQSで、バンド幅が補助回帰の傾き`k + k_endog`本を支えられないときは`None`（IV本体と同じ。
  `k_endog`本を支えられるだけでは部分行列がほぼ特異で統計量が爆発する）。
  `None`になる条件: 内生変数なし・補助回帰の自由度不足・`v̂`の分散ゼロ・完全適合・特異・上のQSのバンド幅。それ以外の失敗は`stage=WU_HAUSMAN_REGRESSION`つきで返す。
  構造式の共分散・F検定の後に呼ぶ（構造式のエラーが補助回帰のエラーに隠れないように）。
- **弱操作変数**: 部分Fは`fit()`時のプロパティ。**`cov_type`によらず等分散前提**で、分母自由度は`n − l − n_absorbed`（ロバスト版はKP・MOP）。CD・KP・有効Fは
  推定後のメソッドで、行列を受け取る共有関数（`shared/weak_instruments.rs`・`kleibergen_paap.rs`・`effective_f.rs`・`score_covariance.rs`）を第一段階の設計行列から取り出した行列で呼ぶ。
  - `ScoreCovariance`に`Dk{time, bandwidth}`（時点ごとのスコアの和にBartlett核）と`HcAbsorbed{variant, leverage}`（`n_absorbed > 0`のHC2/HC3。吸収した効果のレバレッジを含む）を持たせる。
    DKのKP・有効Fは実装する。HC2/HC3の吸収レバレッジは`leverage_full(0, levels)`（within変換後の素のレバレッジを0にしたダミー分）。
    ダミーのレバレッジを密な行列で解く場合（不均衡な2-way・3次元以上）は、水準数のほぼ3乗の時間がかかるので、
    `fit`の第一段階・構造式・Wu-Hausmanで1度だけ計算して`DummyLeverageCache`で使い回す（推定量が持つので事後診断も
    計算し直さない。Pythonの結果オブジェクトには残らない）。
  - **DK・クラスターで群の数（時点数・クラスター数）が`d = 除外操作変数の数 − 内生変数の数 + 1`以下のときは、rk LM・rk Wald Fとも未定義にする**（理由は`iv-spec.md`3.4.2節。IVと共通の実装）。
    DKで`T ≤ d`なら`kleibergen_paap()`・`effective_f()`は`ComputationError`になる。
    有効Fのスコアは`2q`次元だが使うのは`q × q`の`Ŵ2`だけで、ランク落ちは既存の閾値が未定義にするので、同じ検査は要らない。
  - 有効Fは`Ŵ2`のランク落ち（最小固有値が最大の`1e-10`倍以下）を未定義にする（KPに揃える）。内生変数が2個以上は未定義（原論文は1個）。
  - Stock-Yogoの臨界値は表をそのまま使う。吸収自由度を統計量の自由度に反映することが条件（反映しないと、10%基準で臨界値を超える確率が`T=2`で77.5%・`T=3`で45.6%・`T=6`で19.2%に膨らむ。
    反映すれば`T=2〜20`で依らず、横断面IVとほぼ同じ）。検証した範囲は内生変数1個・等分散・正規・`K2=3`。

### 3.5 FE-GMM

`FeGmmEstimator`は`FeTwoSlsEstimator`とは別の型（`fe_iv/two_sls/`と`fe_iv/gmm/`。どちらも`fe_iv/common/`の入力型と前段を共有する）。`fit(input, effects, gmm_type: FeGmmType, raise_on_non_convergence, cov_type, confidence_level)`／`fit_with_absorption`。
前段（入力検査・全列のwithin変換・自由度の検証・変換後の分散ゼロの検査）は`prepare_within`でFE-2SLSと共有する。

- **GMMの反復コア・重み行列は`shared/`へ**（`shared/gmm_iteration.rs`・`gmm_weight.rs`・`gmm.rs`・`gmm_c_statistic.rs`。`iv::gmm`も同じコアを呼ぶ）。`GmmEstimator`が自由度`n − k`固定で吸収した効果の数を渡せないため、
  `gmm_iterate`・`sandwich_covariance`を行列受け取り・自由度引数付きに改めて共有する（CUE・Windmeijer補正を二重に書かない）。返すエラーは`IvError`でなく`CommonError`
  （`code`・文面・`params`は不変）。FE-GMMは自前の`Ω̂`（FEのクラスター補正・DK・FEのレバレッジ）を白色化した`Z̃`から作り、`GmmSolution::covariance`に渡す（`iv::gmm`と同じ。`gmm_sandwich_covariance`は参照実装として`cfg(test)`だけに残る）。`panel_cov_params`は変えず、`Cluster`・`Dk`の事前検証と`K`の決め方
  （`panel_cov.rs`の`cluster_setup`・`dk_setup`、DKのスコア和と補正）だけを共有関数に切り出して両方が使う。
- **Windmeijer補正（`FeGmmEstimator::fit_with_windmeijer`、`gmm/windmeijer.rs`）は、IVと共有の`shared/gmm_windmeijer.rs`をwithin変換後の
  行列で呼ぶ**（定義式は`docs/methods/fe_iv.md`、核の判断は`docs/spec/iv-spec.md`3.3.1節）。FEで判断した点:
  - **小標本補正は補正なしの`Ω̂`と同じ係数**（`hc1`は`n/df_resid`、`cluster`は`K`を使うfixest流の係数。`panel_moment_factor`）。丸識別では`D = 0`で、
    補正の有無が一致する（回帰ガード: `gmm/fit/tests/windmeijer.rs`）。`S(β̂₁)`には`s_scale`を掛けない（`S`の定数倍は共分散の尺度で相殺し、
    `s_scale`はHansen J・C統計量だけの補正）。
  - 補正には白色化前の`Z`・`X`・`y`と1段階目の残差が要るので、そのときだけ共分散の計算まで持つ（通常は先に手放す）。
  - 外部の照合は`plm::pgmm`（6.2節）。
- 重みの型は`FeWeightType`（`Classical`・`Robust`・`Cluster{groups}`）、方式は`FeGmmType`。`iv::gmm`の`WeightType`とは別にした（`Hac`を型で表せない。`INTERNAL_ERROR`で弾くより、到達できない型にする）。
  engineは`Cluster{groups}`を明示で受け、`cluster`列が無いときのエラーはバインディングが作る。
- **連続更新GMM（`FeGmmType::Cue{weight,max_iter,tol}`）は`shared/gmm_cue.rs`の核を、within変換後の行列でそのまま呼ぶ**（`to_gmm_type`が`GmmType::Cue`に写し、`gmm_iterate`が2段階まで回してから`gmm_cue_refine`を呼ぶ。FE固有の分岐は`fit.rs`に無い）。
  定義・勾配・収束判定・丁度識別の扱い・再開は`docs/spec/iv-spec.md`3.3.2節。FEで判断した点:
  - **`s_scale`（`n/(n−neffects)`）は最適化に入れない**: `S`の正のスカラー倍は`J(β)`を`1/s_scale`倍にするだけで`β̂`を変えない。Hansen J・C統計量にだけ事後に掛け（`FeGmmType::s_scale`に`Cue`の腕を足しただけ）、最適化の収束判定（`J`の勾配）は未補正の`J`で行う。
  - **`gmm_max_iter`の範囲は`Iterated`と同じ（3〜10,000）**: `GmmType::validate`を共有するので、`Cue`でオプティマイザの反復数の下限が3になるが、IVと揃えた。
  - **`c_stat`は`gmm_type="cue"`のときだけ`J_e`・`J_c`をCUEの最小値にする**（`fe_gmm_c_statistic`の`cue: Option<CueSettings>`。バインディングが`fit()`と同じ`gmm_max_iter`・`gmm_tol`で渡す）。`J_c`は`β̂_e`での制約付き目的関数の値を上限にする（最小化が局所解でも`C ≥ 0`）。この上限の値にも`s_scale`を掛ける。最小化が収束しなければ`CStatisticUndefined`。
- 点推定: `β̂(W) = (X̃'Z̃ W Z̃'X̃)⁻¹X̃'Z̃ W Z̃'ỹ`。`Z̃ = [x̃_exog, z̃]`（`l = k_exog + k_instruments`列）。構造残差の完全適合は段階なしの`CommonError::PerfectFit`（GMMに第二段階は無い）。
- 反復GMMはダミー入りとwithin変換で3回目の推定から一致しない。FE-GMMの反復は**within残差で重みを作る**定義（ダミーのモーメントは`α`で厳密に0にできるので2段階目はwithin変換と一致するが、
  2段階目の最適解は`D'ê ≠ 0`になり、次の重みを作る残差がwithin残差と変わる）。`Classical`重みの反復は2回目で収束し`n_iter=2`。
- **共分散**: 重みと独立のサンドイッチ一般形（`panel_moment_covariance`）。`Ω̂`の小標本補正はFE-2SLSと同じ`fixest`流。HC2・HC3のレバレッジは`Z̃`の素のレバレッジ＋吸収した効果のレバレッジ
  （ダミーを操作変数に入れたときのハット行列の対角と一致）。`cov_params`は丸めの非対称を対称化する。`Wald χ²`の失敗は`Stage::OverallWaldTest`・`PanelError::WaldTestFailed`
  （FE・RE・FE-2SLSのF検定の`FTestFailed`・`OVERALL_F_TEST`とは別の段階）。推論は正規分布・χ²（`iv::gmm`と同じで、
  FE-2SLSのt・Fとは違う）。`OneStep`と`Classical`重みの2段階・反復は2SLSと同じ係数になり、`Classical`・`Hc1`・
  `Cluster`・`Dk`の共分散も`FeTwoSlsEstimator`と一致する（`Hc2`・`Hc3`は、`X̂`と`Z̃`でレバレッジが違うので
  一致しない）。傾きの共分散が特異な原因がレバレッジ1の行なら、FE-2SLSと同じく
  `UnitLeverageSlopeCovariance`にして名指しする。レバレッジは`Z̃`でなく、残差が直交する列`Z S⁻¹Z'X`（白色化した座標の`Z̃Q`。`GmmSolution::effective_regressors`）に吸収した効果の分を足す:
  残差が0と言えるのはこの列のレバレッジが1の行だけで、操作変数だけのダミーは`Z̃`のレバレッジが1でも過剰識別では残差が0でない（1段階GMMではFE-2SLSの`X̂`と同じ行になる）。
  robust・cluster重みは、1段階目の残差が0の行の方向で`S`がほぼ特異になり、Wald検定より前の点推定が`NearSingularMatrix`で止まる（その方向の分散が0か丸め誤差になるので、`GMM_WEIGHT`と`GMM_BREAD`のどちらになるかは丸めで変わる。この経路は名指ししない）。
- **`Robust`重みの限界**: within変換した誤差`ε̃_it`は個体内で相関し、`E[ε̃_it²]`は`σ_it²`だけでなく同じ個体の
  他の時点の`σ_is²`にも依存する（等分散でも`σ²(1 − 1/T)`に縮む）。`S = Σ ẽ²z̃z̃'`はこれを無視するので小`T`で
  偏る（下の`n/(n−neffects)`倍は等分散のときの尺度を直すだけで、不均一分散の下の偏りは残る）。係数の一致性は
  保たれる。固定効果つきのモデルで個体でのクラスター重みを勧め、`Robust`を小`T`で勧めないのはこのため。
- **Hansen J**: `fit()`時に計算してプロパティ。`S`は点推定に使ったもの。**`Cluster`以外（`OneStep`・`Classical`・`Robust`）は`S`を`n/(n−neffects)`倍する**（`Classical`は`σ̂²`の分母が`n−neffects`になり、
  FE-2SLSのSarganと一致する）。`Robust`の補正はStataの`xtivreg2, fe`に揃えた: ソース（`xtivreg2.ado`・`ivreg2.ado`・`livreg2`の`m_omega`）では群の数を常に`dofminus`に渡し、ロバストの`S`は`1/(N−dofminus)`、
  クラスターの`S`は`1/N`（Stataそのものは実行していない。`ivreg2r`（`ivreg2`の移植）に`dofminus`として吸収した効果の数を渡すと、`Classical`・`Robust`・`Cluster`の重みのHansen JとC統計量が全構造（1-way・2-way・3-way・不均衡）で本実装と一致する: `test_fe_iv_gmm_ivreg2r_crosscheck.py`。2次元以上の数え方は本実装の定義で、`ivreg2r`が確かめるのは数えた値を渡したときの計算）。等分散のバランスパネルではwithin残差の分散が`σ²(n−neffects)/n`なので補正が厳密で、不均一分散の小`T`の偏りは残る。2次元以上は`Classical`と同じく
  吸収した全効果を数える（`xtivreg2`の定義と一致するのは1-way）。`momentfit`・`IVGMM`・numpyのオラクルはこの補正を持たず、参照スクリプト側で倍率を掛ける（互換モードではなく本実装の定義）。`Cluster`は効果がクラスターに入れ子なら
  `Σ_t z̃ẽ = Σ_t z̃ε`で補正が要らない（効果がクラスターを横切るときは近似、個体を横切るクラスター（時点）では成り立たない）。自由度は`k_instruments − k_endog`で、丁度識別・内生変数なしは`None`。
- **`c_stat`**: 行列を受け取る核`gmm_c_statistic(&CStatisticMatrices, &CStatisticTarget, &CStatisticSettings)`を`shared`に置き、IV本体（`IvInput`を渡す薄い層）とFE-GMMが呼ぶ。
  `Z_full = [x̃_exog, x̃_{2B}, z̃]`と`Z_c`（検定する列を外す）で、`Z_full`の2段階GMMの`S_e`・`J_e`、`S_e`の部分行列`S_c`を重みにした`Z_c`の`J_c`、`C = J_e − J_c`を`χ²`で検定する。
  重みは`fit()`の`gmm_type`・`cov_type`に依存せず、`two_step`・`iterated`は`gmm_weight_type`、`one_step`は`Classical`。`S`の尺度の規則はHansen Jと同じ
  （`Classical`・`Robust`は`S_e`を`n/(n−neffects)`倍し、`C`は`(n−neffects)/n`倍になる）。`J_e`は同じ重みの2段階`fit`のHansen Jと一致する（除外操作変数だけを検定するとき）。
  公開の形は事後診断で、呼び出し時に`prepare_within`で変換し直す（設計行列を保持しない）。クラスター数が`Z_full`の列数に足りない（`cue`は列数以下の）と`CStatisticUndefined`（`ComputationError`）。
  `fit()`の`GMM_WEIGHT_CLUSTER_COUNT_TOO_SMALL`（`ValidationError`、過剰識別は`G < l`（`iterated`・`cue`は`G ≤ l`）、丁度識別は`G ≤ l`。理由は`docs/spec/iv-spec.md`3.1節）とはクラスが違う。検査は軽いものから重いものへ並べる
  （設定値・操作変数の数・singleton・生の定数列、`target`の検査、全列のwithin変換とその後の検査、`weight`の検査の順。
  `target`が不正でも重い変換を払わない。`InsufficientInstruments`は`CStatisticNothingToTest`より先で、`fit`と同じ）。
  **コスト**: 診断は`with_estimator`で毎回推定量を作り直す（保持するのは`fit()`時点の`DataFrame`の浅いコピーだけで、キャッシュはしない）が、`c_stat()`は`fit()`より軽い。n=20万・2000グループ・内生1・操作変数3・外生1・1-wayでの実測（中央値、2sls／gmm）は`fit()`が141／182 ms、`c_stat()`が83／72 ms（0.4〜0.6倍）、`cragg_donald()`・`kleibergen_paap()`・`effective_f()`が198〜271 ms（1.1〜1.4倍）、`fixed_effects`が139／150 ms（1.0倍）。`c_stat()`が軽い理由はプロファイルしていない。推測は、`c_stat()`がwithin変換した行列に`gmm_c_statistic`を当てるだけで、`fit()`が持つ第一段階・係数の共分散・Wu-Hausman・R²・固定効果の準備を作らないこと（ここが`fit()`に比べて重い）。公開ドキュメントは「`fit()`を超えない程度」と書き、倍率は約束しない。

  **FE-2SLSの`c_stat()`**: engineに2SLS用の関数は足さず、同じ`fe_gmm_c_statistic`を`bindings`が`FeWeightType::for_cov_type`で決めた重みで呼ぶ（核は重みだけに依存し、点推定にも`cov_type`にも依らない）。
  重みはIVの`weight_type_for_cov_type`と同じ規則: `Classical`→`Classical`、`Hc1`〜`Hc3`→`Robust`（`S`にHCの小標本補正は無い）、`Cluster`→`Cluster`（`cluster`列）。
  **`Dk`は重みを持たない**（DK型の重みは型に無く、ミクロパネルで実用にならない）。近似（時点でのクラスター・`Robust`）を黙って返さず、`C_STATISTIC_COV_TYPE_NOT_SUPPORTED`
  （`ValidationError`。`cov_type`・`allowed`を`params`に持つ）で弾く。引数の誤り（`C_STATISTIC_NOTHING_TO_TEST`等）の後、再推定の前に検査する。2SLSの`c_stat()`は、対応する重みの2段階GMMの`c_stat()`と一致する。

### 3.6 エラー

`PanelError`にバリアントを足し、既存のカタログの`code`を再利用する（同じ`code`は同じ`hint`）。第一段階の失敗は原因の`code`に`stage=FIRST_STAGE`を付ける。新しい`code`は
`rust-style.md`のエラー追加手順に従う。

**定数列のエラーは2分類**: 生データで定数（`REGRESSOR_CONSTANT`・`OUTCOME_CONSTANT`）と、固定効果を除くと一定（`REGRESSOR_NO_WITHIN_VARIATION`・`OUTCOME_CONSTANT_WITHIN_ENTITY`）。
説明変数側の2つに`argument`パラメータ（`x`（FE）・`x_exog`・`x_endog`・`instruments`）を持たせ、文面とhintを`{argument}`で書く。個体内で一定の操作変数（時間不変）が典型的な誤りなので、
hintで指摘する。変換後の分散ゼロ検出は全役割に対しこの2分類で報告する。該当列は役割ごとに全て`columns`で報告し、役割は`x_exog`・`x_endog`・`instruments`の順に最初に該当列がある役割だけを返す（`error-handling.md`5.3章）。

GMMも第一段階を点推定の前に回すので、共線な外生変数・操作変数は2SLSと同じく`DESIGN_MATRIX_SINGULAR`（`stage=FIRST_STAGE`・`endog_name`・`columns`）で返り、内生変数を操作変数が完全に説明する入力も`stage=FIRST_STAGE`つきで返る。内生変数どうしの完全な共線は、点推定の前に構造式の`X̃`のランクを検査して`stage=SECOND_STAGE`・`columns`つきで返す（検査が無いと`Ĝ`のランク落ちで`GMM_BREAD`になり列名が出ない）。この検査は`Columns`（列のランク落ち・条件数`1e12`超）だけを弾き、`MAX_EQUILIBRATED_CONDITION`（`5e7`）を超えるだけの`GramMatrix`は弾かない: GMMの推定量は`X̃`の正規方程式でなく`(X'ZWZ'X)⁻¹`を使うので`X̃`単独の悪条件は推定の妨げにならず、`Ĝ`の悪条件は`GMM_BREAD`が見る（FE-2SLSが検査するのは`X̂`で、`X̃`ではない）。GMMの重み・共分散・Waldのエラーは、これらの後に返る。`c_stat()`は`fit()`が成功した結果からしか呼べず、`fit()`が共線を先に弾く。`c_stat()`が検定する操作変数・内生変数の入れ替えは、`fit()`が通った列の部分集合・移動なので、共線列の報告が`c_stat()`で別に要ることはない。エラーの`model`は`"FEIV"`（推定量によらない。IVの`"IV"`と同じ）。
`C_STATISTIC_UNKNOWN_VARIABLE`・`C_STATISTIC_UNDEFINED`のhintはIV・FEIVで通じる中立な文面にしてある。

`test_validation_order`での検査順（FEIV。`feiv`・`feiv_gmm`）: `effects`の列数 → `x_endog`の空 → 役割の重複 → 内の重複 → `dk_time`の役割。`INSUFFICIENT_INSTRUMENTS`はエンジンの`fit`の中
（列の抽出の後）で報告されるので、順位は固定していない。

## 4. engine_pybind

- `FEIVOptions`・`FEIVResult`、`fit_fe_iv`（`estimator`で2SLSとGMMに振り分ける）。`PanelModel::FeIv`、`validate_fe_iv_roles`、`FeIvColumns`。
  `FEResult`は`Clone`（`LazyFixedEffects`が`FeEstimator`を`Arc`で共有）。`fe_result_fields`（借用で`FEResult`を作る）・`fixed_effects_dict`・`resolve_fe_cov_type`を`panel/fe.rs`から切り出して共有する。
- IVの診断の出力型（`diagnostics.rs`の`from_engine`）・`c_stat`の引数検査と結果の組み立て（`iv::common::diagnostics`の`resolve_c_stat_target`・`CStatisticOutput::from_engine`）はFEIVが再利用する。
- `c_stat`の重みは`estimator="gmm"`なら`fit`の重み（`one_step`は`Classical`、`c_statistic_weight`）、`"2sls"`なら`cov_type`の系統（`c_statistic_weight_for_cov_type`。`Dk`は`None`で、
  `FEIVResult::c_stat`が再推定の前に`C_STATISTIC_COV_TYPE_NOT_SUPPORTED`にする）。検定する変数の名前を`x_endog`・`instruments`の位置に写す。空の`target`の検査はバインディングとengineの両方にある（IVと同じ）。
- 診断・`fixed_effects`の再推定は`fit.rs`の`Estimated`（`TwoSls`・`Gmm`）で両推定量を扱う（メソッドは両アームを書く）。`fit()`の結果は両推定量とも`first_stage`（`FEResult`、固定効果は計算済み）を持つ。

## 5. 公開ドキュメント

`docs/usage`・`docs/api`・`docs/methods`に各1ページ（navはPanel data models配下）。`methods`は差分のみ（FE・IVのDefinitionsへリンクし、固有の式だけ書く）。`api/fe_iv.md`は`CraggDonaldResult`等を
再描画せずIVのページへリンクする（再描画するとautorefsの重複警告が出る）。公開時に書くこと: `Robust`重みの`J`・`C`は小`T`の不均一分散に頑健でないこと、過剰識別のGMMのHC2・HC3は他の実装と比較していないこと（丁度識別はFE-2SLSへの還元でR `ivreg` + `sandwich`と比べる）、
クラスターの`K`が`fixest`流であること、`fit`と`c_stat`のクラスター数不足のクラス差、`n_absorbed`の診断別の違い、DKの`T ≤ d`。

## 6. テスト

### 6.1 構成

`tests/panel/test_fe_iv_{api,binding,reference,dummy_crosscheck,plm_crosscheck,weak_diagnostics_crosscheck,dk_diagnostics_crosscheck,dk_kernel_ivreg2r_crosscheck,validation}.py`、
`test_fe_iv_gmm_{api,binding,reference,crosscheck,ivreg2r_crosscheck,c_statistic,reduction,validation,first_stage,fixed_effects,cue,cue_reference,cue_crosscheck,windmeijer,windmeijer_crosscheck}.py`、`test_fe_iv_c_statistic_2sls.py`、`tests/support/panel/_fe_iv_helpers.py`（`overidentified_panel`: 過剰識別の合成パネル）・`_fe_iv_gmm_helpers.py`、許容誤差は`_tolerances_panel.py`のキー。
過剰識別検定のengineのテストは`two_sls/fit/tests/overid.rs`（`cov_type`ごと）と`sargan.rs`。
`test_*_binding.py`は`_lib`を直接見る（ダミー変数を明示したnumpy実装との照合・配線）、`test_*_validation.py`は入力検証。engineの単体テストは`engine/src/panel/fe_iv/`の`mod tests`
（`fe_iv/two_sls/fit/tests/`の`lsdv`・`overid`・`sargan`・`wu_hausman`・`weak_instruments`、`gmm/`）。

GMMの第一段階・弱操作変数診断・Wu-Hausman・固定効果と2SLSの`c_stat()`の照合: `test_fe_iv_gmm_first_stage.py`はFE-2SLSの全ケース（`reduction_cases()`）で、fixestの参照値（部分F・rk Wald F・Wu-Hausman）とFE-2SLSの結果
（第一段階・CD・rk LM・有効F）に一致することを確かめる。`test_fe_iv_gmm_fixed_effects.py`はFE-2SLSと係数が同じGMMでFE-2SLSの効果と、ロバスト重み（係数が違う）では手計算・正規方程式と照合する。
`test_fe_iv_c_statistic_2sls.py`は2SLSの`c_stat()`が対応する重みの2段階GMMと一致すること（全`cov_type`・検定の対象・1-way/2-way）、`classical`がダミー変数を明示した`IV`の`c_stat()`に`(n − n_absorbed)/n`を掛けた値と一致すること、`dk`の拒否と検査の順。
engineの単体テスト（`gmm/fit/tests/first_stage.rs`・`fixed_effects.rs`）は構造6種×`cov_type`×GMM方式で同じ軸を確かめる（変異: `neffects`を0にする・重みの写像を取り違える、で失敗することを確認済み）。

`fit`を通すproperty-basedテストは`two_sls/fit/tests/proptests.rs`・`gmm/fit/tests/proptests.rs`（固定効果の吸収・行の順序と番号の付け替え・`y`の尺度の不変性、
2SLSはダミー変数を明示した2SLSとの一致、GMMは古典的な重みでのFE-2SLSの係数との一致。生成器は`common/test_support/proptest_case.rs`で共有）。

engineの単体テストの軸（FE-GMM）: FE-2SLSへの還元、ダミー変数を明示した`iv::gmm`との照合（FWL。一致するのは`OneStep`と`Classical`重みの2段階だけで、
ロバスト・クラスター重みの2段階は重みを作る残差がwithin残差と違い、反復は3回目の推定から一致しない。クラスターはダミー込みだと`G`が足りず`iv::gmm`が弾く）、手計算（素朴な平均除去とダミーへの回帰の残差。1-wayと2-way・不均衡・3次元）、検出力。
変異（HC2・HC3のダミーのレバレッジを外す、再スケールを外す・全重みに適用する、`S_c`の行の取り違え等）で失敗することを確認してある。

横断テストへの登録先（足し忘れ注意）: `test_call_signatures`・`test_gil_release`（`FITS`・`ROWS`・`CASES`。メソッドは自動検出されないので明示）・`test_results_repr`・
`test_keyword_only_arguments`・`test_validation_order`・`test_effects_argument`・`test_argument_types`・`test_data_input_types`・`test_numeric_column_values`・`test_key_columns`・
`test_cov_params`・`test_stat_dist`・`test_unit_invariance`・`test_pickle`・`test_option_types`・`test_options_repr`・`test_option_value_echo`・`test_results_docstrings`（「Fields by purpose」）・
`test_doc_examples`・`test_docstring_examples`・`test_public_docs`、`tests/support/common/_errors.py`の`MIGRATED_CODES`。

### 6.2 リファレンス

**FE-2SLS**: 主は`fixest`（`feols`に操作変数。係数・classical/hc1/cluster/dkの標準誤差・Wald F・Wu-Hausman・Sargan・部分F・rk Wald F）。
`hc1`・`cluster`の過剰識別検定（Hansen J）は`fixest`に無いので、主はwithin変換後のデータへの2段階`linearmodels.IVGMM`（`within_gmm_ref.py`の`run_within_overid`）、
独立クロスチェックはダミー変数を明示した2SLSのscore検定（`hc1`は`wooldridge_overid`、クラスターはnumpy。linearmodelsにクラスター版が無い）と、
FE-GMMの`momentfit`のフィクスチャのHansen J（`hc1`と個体クラスター。流用で、新しくは生成しない）。クラスターのscore検定は`K`に依らないので
クラスターの全ケース（`cluster_overid_cases()`、`fe_iv_overid_crosscheck.json`）で比べる。凍結シナリオの過剰識別は全て自由度1なので、`multi_endog`のCSVで
内生変数を1個にした自由度2のケース（`overid_df2_cases()`）を足してある（`fixest_cases()`に入れるとFE-GMM等のケースも増えるので別にする）。独立クロスチェックは
`plm(y ~ x | x2 + z, model = "within")`（1-wayの標準誤差）、`linearmodels.IV2SLS`にダミーを明示した2SLS（LSDV。係数・古典/HC1の標準誤差・Sargan・Wu-Hausman・部分F・CD・KP・R²。
`PanelOLS._rsquared(params)`でR²）、`ivreg2r`（DKのrk LM・rk Wald F。`ivreg2r_dk_cases()`の全ケースで、全水準のダミーを外生変数に入れ、`dkraay`に本実装のバンド幅+1を渡す。実測3e-13。有効Fは返さない。`test_fe_iv_dk_diagnostics_crosscheck.py`。KP統計量の内部は`kernel`によらずBartlett固定なので、この2つはBartlettだけ。DKの共分散・係数・全体のWaldは別に、`ivreg2(dkraay, kernel, small = TRUE)`で3つのカーネル（Bartlett・Parzen・QS）を比べる（`dk_kernel_cases.ivreg2r_cases()`、`test_fe_iv_dk_kernel_ivreg2r_crosscheck.py`、実測2e-13）。`small = TRUE`が本実装の小標本補正と一致するので、スクリプトに補正を書かない。`dkraay`はBartlett・Parzenが本実装のバンド幅+1、QSが同じ値で、`ivreg2r`は`dkraay <= T−1`を要求するのでBartlett・Parzenの`T−1`は比べない。`model_f`はダミーを含む全係数の検定なので、全体のWaldは傾きの係数と共分散行列から`b'V⁻¹b/q`を作る。DKでは`overid_statistic`が`None`なのでHansen Jは対象外。FE-GMMのHansen JとC統計量は別に、within変換後のデータに`dofminus`つきの2段階GMMを当てる: `ivreg2r_hansen_j_cases()`・`ivreg2r_c_stat_cases()`、実測3e-13）、`ivDiag`（1-wayのclassical・hc1・クラスターと2-wayのclassical・hc1・`sector`クラスターのCD・rk Wald F・有効F。2-wayで個体・時点・regionのクラスターを含めない理由は3.3の「ivDiagのクラスターの`K`」）。ダミー変数2SLSの有効Fは
`benchmark/iv/references/mop_oracle.py`にダミーを外生変数として渡す。

**FE-GMM**: 主は`linearmodels.IVGMM`をwithin変換後のデータ（切片なし）に適用（係数・重み・Hansen J・反復回数）。標準誤差は漸近共分散×小標本補正のスカラー（手書き）。
独立クロスチェックは`momentfit`（baseline系の全重み・全`gmm_type`とC統計量）。
連続更新GMMは、主が`linearmodels.IVGMMCUE`（`center=False`）をwithin変換後のデータ（切片なし）に当てたもの（`fe_iv_gmm_cue.json`。`cue_cases()`。実データ`crime4`・`jtrain`を含む）、古典的な重みは閉形式の`IVLIML`の係数（`liml_params`）、
独立クロスチェックは`momentfit`の`gmmFit(type="cue")`（`fe_iv_gmm_cue_crosscheck.json`。`cue_crosscheck_cases()`）。切片なしでは`initW = "tsls"`が2SLSにならないので、明示した2SLSの係数を`theta0`に渡す（`run_momentfit.R`）。
`momentfit`の`iid`の分散は残差を中心化するので古典的な重みは比べない（`IVLIML`で代える）。`momentfit`の`optim`は既定の収束判定と数値勾配の刻みでは最小値の手前で止まる（悪条件の`jtrain`で係数が相対4e-2ずれる）ので締めて呼ぶ（`run_momentfit.R`）。許容誤差は最適化同士の比較なので閉形式の`1e-8`より緩く、目的関数が平坦になりやすいシナリオ・自由度の境界・外れ値と偏ったクラスターは別の項目にする（`_tolerances_panel.py`の`fe_iv_gmm_cue_*`）。自由度の境界（`df1_boundary`系）は、`linearmodels`が参照値を作れる重みだけを照合する: 古典的な重みは`df1_boundary`と2-wayで`IVLIML`が特異、3個体のクラスター重みは目的関数が定数になる。
C統計量のCUE版を返す外部のパッケージは無いので、numpy・scipyのオラクル（`c_statistic_oracle.py`の`cue=True`）をwithin変換後のデータに当てる（`fe_iv_gmm_cue_c_statistic.json`。`cue_c_stat_cases()`と実データ）。オラクルは本実装と同じ手順（2段階GMMの推定値から局所最小化し、`J_c`は`J_e`の最小点での値を上限にする）を別の最適化アルゴリズムで解くので、確かめるのは定義どおりに解けていることで、最小値が大域のものであることではない（`J`は非凸で、別の開始点からは`J_e`がより小さくなるモデルがある）。`J_c`の上限が効くケースは乱数データをテスト内で作る。`fixest`・`plm`・`PanelOLS`にGMMは無い（`plm`には動的パネル用の`pgmm`のみ）。自前の部分は2つで、
(1)within変換（群の平均、または2列以上でダミー変数行列への`numpy.linalg.lstsq`。本体の交互射影とは別の方法）、(2)標準誤差の小標本補正のスカラー倍。(2)は還元で独立に押さえる:
`one_step`と`two_step`の`classical`重みは過剰識別でもFE-2SLSと同じ係数・標準誤差・共分散を返し（サンドイッチは重みの定数倍に依らない）、Hansen JはFE-2SLSのSarganになる。
還元をFE-2SLSの全ケースに広げ、`fixest`・`plm`で小標本補正・`K`・Jの分子と、`n_obs`・`df_model`・`df_resid`・吸収した効果の数を確かめる。過剰識別のrobust・cluster重みとの組合せ（Hansen JとC統計量の再スケールを含む）は、`ivreg2r`（`dofminus`）で確かめる。R²は還元で比べられない（fixestのR²は第2段階の残差で作り、構造残差と定義が違う）ので、`PanelOLS._rsquared`の参照のまま（3-wayは参照なし）。HC2・HC3は丁度識別だけFE-2SLSへ還元でき（`reduction_hc_cases()`、`ivreg` + `sandwich`と比べる）、過剰識別ではFE-2SLSのレバレッジが`X̂`、FE-GMMが`Z̃`のハット行列で標準誤差が約0.2〜0.5%違うので、numpyの手計算だけが参照。

Windmeijer補正は、`plm::pgmm`（階差GMM）にwithin変換後の列を写して照合する
（`fe_iv_gmm_windmeijer_crosscheck.json`。`within_pgmm_r.py`・`run_pgmm_fe.R`。`windmeijer_cases()`）。階差が`x̃`になる擬似パネル（0の行2つと累積和）を
作ると、同じ推定量になる。重みと共分散は擬似個体でクラスターされるので、`cluster`重みは擬似個体=クラスター、`robust`重みは擬似個体=観測にする（両方の
重みが外部の参照を持つ）。小標本補正のスカラーは`pgmm`に無いので生成側で掛ける（手書き）。`pgmm`は、ラグ項の無い式で`lost.ts`を指定しないと
内部の`x[-seq_len(0), ]`が空になって失敗するので、`lost.ts = 2`で0の行の階差を落とす。`summary()`は期の少ないパネルでAR検定が失敗するので、
全体のWaldはスクリプト側で`β'V⁻¹β`を作る。

**`fixest`の落とし穴（参照スクリプトの設定）**:
- `cd`は本実装と一致しない（baselineで206.9対172.7。自由度が違う。3.3の「ivDiagのクラスターの`K`」）。`kpr`はiid、または内生変数と操作変数が同数のときだけ実装され、rk LM・rk Wald Fのどちらにも一致しないので使わない。
- `wr2`は第二段階の残差ベースでR²の定義が違う。係数は内生変数が先頭（`fit_endog1`）なので`x_exog`・`x_endog`の順に直す。
- `wh`はiid前提。classical以外は、第一段階の残差`v̂`を足した補助FE回帰を同じ`vcov`で回し`v̂`のWaldを取る。
- 不均衡パネルでは`fixef.tol`を厳しくする（既定の`1e-6`だと参照値が約5e-9ずれる。下限は`2.2e-12`）。
- `wald()`は自由度1の境界で分母自由度を`max(df2, df1+1)`に切り上げるので、部分Fの分母自由度は第一段階の残差自由度を直接使う（統計量は同じ）。
- 内生変数が1個のとき、rk Wald Fは同じ`vcov`での第一段階の頑健Wald Fに等しい。`fixest`の第一段階（`wald(第一段階, keep=操作変数, vcov=vc)`）を参照にすると、DK・2-way・3-way・不均衡も含めて照合できる。

**`plm`**: `vcovHC(white1, HC0)`×`n/(n−k−G)`がHC1、`vcovHC(arellano, HC0)`×`G/(G−1)·(n−1)/(n−k−1)`が個体クラスター、`vcovSCC(HC0, maxlag)`×`T/(T−1)·(n−1)/(n−k−G)`がDKに一致する
（構造残差と`X̂`のサンドイッチ。第二段階の残差を使うと一致しない）。`plm`のHC2・HC3はレバレッジに固定効果の分を含まず本実装と定義が違うので、参照にしない。
HC2・HC3はダミー変数入りの2SLSに対するR `ivreg` + `sandwich::vcovHC`が参照（定数項なし。レバレッジは第二段階の`X̂`のもので本実装と同じ定義。numpyの手計算との一致は生成時に確かめる）。fixest・plmは使えない。

**`linearmodels.IV2SLS`にダミーを入れた照合**: クラスターはダミーを全て`K`に数えるので、一致するのは**1-wayの個体FE × 時点クラスター**だけ。hc1のrk LMはlinearmodelsがHC0基準なので比べない。
`PanelOLS._rsquared(params)`の返り値の順は`(overall, within, between)`。2-wayのwithinはlinearmodelsが個体のみの別定義なので、ダミー射影の手計算にする。3-wayは`PanelOLS`が扱えずR²の参照なし。

**単一リファレンスの統計量**（`verification-details.md`に載せる）: HC2・HC3、DKのKP・有効F、HC2・HC3のKP・有効F、複数内生変数のKP・有効F、R²・`df_*`、過剰識別のGMMのHC2・HC3（丁度識別はFE-2SLSへの還元で`ivreg` + `sandwich`と比べる。過剰識別はレバレッジが`X̂`と`Z̃`で違い還元できない）。

### 6.3 シナリオ

FEIV: 13シナリオに、小標本・境界・悪条件を足した22シナリオ（凍結CSV。丁度識別・過剰識別、内生変数1〜3個、`x_exog`が空、弱い操作変数、無効な操作変数（Sargan棄却）、内生性なし、時点数、
不均一分散・自己相関、極端な標準偏差、短い・長いパネル、自由度1の境界（4個体×2時点。2-wayは3個体×3時点の`df1_boundary_two_way`）、不均衡、個体と時点が2つの連結成分に分かれる不均衡（`unbalanced_disconnected`）、3列の固定効果、相関0.9・0.995の外生変数、スケール差、多数の外生変数、外れ値のある外生変数）。
DKは時点数が傾き係数の数を超えるケースだけ作る。時点ラベルはゼロ埋め（DKの時点列は文字列のバイト順）。外生変数を複数列にする追加の列・外れ値は別の乱数生成器
（`default_rng([seed, 7])`）から作り、既存シナリオの凍結CSVを変えない。

`estimator="gmm"`: FEIVの22シナリオ（凍結CSVを流用）の`two_step`・`cluster`重みの推定に加え、baseline・多内生変数・不均衡・2-way・不均衡な2-way・連結成分が複数の不均衡な2-way・3-wayの7構造で他の重み・`gmm_type`
（iteratedはrobust・cluster重みだけ。classical重みの反復は2SLSと同じ）。時点が多く個体が少ない`long_panel`（20時点・12個体）も、主リファレンスと`momentfit`に足す（classical・HC1・個体クラスターだけ）。

偏ったクラスター（`region_uneven`。大きさ2・3・5・10・20）は、1-wayのbaselineに加えて2-wayのbaselineと3-wayでも`fixest`と比べる（群の大きさが違うときの`K`の数え方）。連結成分が複数の不均衡2-way（`unbalanced_disconnected`。40個体×6時点を個体・時点の前半どうし・後半どうしの行だけに絞り、疎に間引く）と、`n − neffects`が下限の2-way（`df1_boundary_two_way`）は、
2-wayの全`cov_type`と、GMMの3つの構造リスト（`_FULL_STRUCTURES`・`_SWEEP_STRUCTURES`・`_CROSSCHECK_STRUCTURES`）に足してある（GMMのHC2・HC3、DK、時点・regionクラスターも2-wayで比べる）。

- **`df1_boundary_two_way`（3個体×3時点）**: 構造式の`x_exog`1個・操作変数2本（`l = 3`）で第一段階の残差自由度が1（`n − neffects = 4`）になる、2-wayで最小の均衡パネル。`(N−1)(T−1) = 4`を満たす均衡パネルは
  3×3・2×5・5×2で、2×5は個体クラスターが`G = 2 ≤ q`で退化しGMMのクラスター重みも3クラスター要り、5×2は`T = 2`でDKが退化する。3×3だけがDKを含む全`cov_type`で作れる。
  補正の倍率`(n − n_abs)/n`は4/9（1-wayの`df1_boundary`は4/8）。`x_exog`を空にした2×4は、GMMの行列が特異になり個体クラスターも退化するので使わない。
  GMMのC統計量は、クラスター重みで内生変数を操作変数側に移す検定だけ作れない（モーメント4つがクラスター（個体）3つを超え、重み行列が特異。本実装は`C_STATISTIC_UNDEFINED`、`momentfit`は`solve`の失敗）ので、
  `c_stat_cases()`が外す。1-wayの`_HC_SCENARIOS`に`df1_boundary_two_way`を入れないのは、1-wayは9行で`n − neffects = 6`と余裕があり、HC2・HC3の境界は2-wayの`_FULL_STRUCTURES`で比べているため。
  `ivDiag`は3×3でも一致するので、2-wayでも比べる（`unbalanced_disconnected`だけ除く）。
- **`unbalanced_disconnected`**: 本実装・`fixest`は連結成分を`n_absorbed`から引かない（3.3節）ので、係数・標準誤差・`df_*`が`fixest`と一致する（全`cov_type`での実測は係数3e-15・標準誤差6e-13以内）。ダミー変数の2SLSは
  ダミー行列がランク落ち（成分ごとに1列）してlinearmodels・`ivreg`が受け付けないため、`dummy_matrix`が冗長な列を落とし、小標本補正（`classical`・`hc1`の`n − p`、Wu-Hausman、Cragg-Donald・rk Wald・部分F、
  有効F（`mop_oracle`の`n_absorbed`））を、落とした列の数だけ本実装・`fixest`の数え方に直す（HC2・HC3は小標本補正を持たないので補正しない）。`ivDiag`（`lfe`）は連結成分ごとに基準水準を1つ除いて数える（実測で44対45）ので1ずれ、2-wayでは比べない。
  `fixed_effects`は成分ごとに1つ識別されないのでパッケージの参照が無く、`tests/panel/test_fe_iv_fixed_effects_components.py`が、構造残差のダミー変数（全水準）への射影（行ごとの個体の効果 + 時点の効果）・
  成分ごとの基準化（最小の時点水準が0）・1-wayの個体平均を、連結した3シナリオとの対比つきで照合する（相対誤差1e-8、実測は1e-13）。

**実データ**（`wooldridge`パッケージ。CSVに固定せず、テストのたびにロードする）: `crime4`（90郡×7年、釣り合い、630行。`lcrmrte`を`lprbarr`に、操作変数`ltaxpc`・`lmix`、外生変数`lprbconv`・`lprbpris`・`lavgsen`・`ldensity`と年ダミー）と`jtrain`（`lscrap`が観測される行から単一観測の1社を除いた139行・47社、不釣り合い。`lscrap`を`hrsemp`に、操作変数`grant`・`grant_1`、年ダミー）。どちらも個体の1-way・内生変数1個・操作変数2個（過剰識別、自由度1）。定義は`benchmark/panel/fe_iv_real.py`で、導出した列（`entity`・`time`・`y`と元の列名）を一時ディレクトリのCSVに書き、`Case.csv_path`がそれを返すので、生成スクリプト・Rスクリプト・テストは合成データと同じ経路で読む（フィクスチャは`wooldridge`の下）。DKと時点でのクラスターは、時点数（7・3）が傾き係数の数（10・3）以下で全体の検定の部分行列が特異になるので作らない。範囲: 2SLSのclassical・HC1・個体クラスターを`fixest`・`plm`・`ivDiag`、classical・HC1・HC2・HC3をダミー変数2SLSと比べ、GMMは2段階のclassical・cluster重み（`momentfit`・`ivreg2r`が持つ重み）を`IVGMM`・`momentfit`・`ivreg2r`（Hansen JとC統計量）と比べる。1段階・反復・robust重みと、第一段階のHC2・HC3は合成データだけ。

**許容誤差**: FEIV `1e-8`（絶対`1e-10`）が基本。実測（FE-2SLS）: fixestに係数4e-15・標準誤差1e-12・Sargan 3e-12・rk Wald F 4e-11（`hc1`・`cluster`のHansen Jは`IVGMM`・ダミーのscore検定・`momentfit`に2e-13以下）、ダミー変数2SLSに係数7e-15・有効F（MOP）5e-11、
ivDiagに（2-wayの不均衡パネル以外は3e-14以下、その不均衡パネルが）rk Wald F 2.0e-9・有効F 4.2e-9。`estimator="gmm"`: `IVGMM`に係数8e-14・標準誤差9e-13・共分散2e-12・信頼区間3e-10（悪条件のHC3）・Wald/J 5e-13、momentfitに係数7e-15。
`df1_boundary`（4個体×2時点）のHC3は`1/(1−h)²`が丸め誤差を増幅してWaldが2e-7ずれるので、HC2・HC3の追加シナリオから外す（標準誤差は3e-11）。
fixestの`sargan`と本実装は`(n − n_abs)/n`倍の差があるので、参照値に同じ倍率を掛けて比べる。

新シナリオ（`unbalanced_disconnected`・`df1_boundary_two_way`）の実測の最大（各参照との全比較量の相対誤差。許容誤差は上の1e-8のまま、余裕は3桁以上）:
fixest 9.8e-12（`df1_boundary_two_way`は7.0e-13）、ダミー変数2SLS 4.5e-12（有効F。`unbalanced_disconnected`は1.0e-12）、plm 1.3e-13、ivDiag 3.3e-15、
ivreg2r（DKのrk LM・rk Wald F）3.9e-13・（GMMのHansen J・C統計量）1.9e-13、第一段階のHC2・HC3（fixest）6.3e-14、`kp_oracle`（linearmodels）4.5e-14、
`IVGMM` 6.0e-11（`unbalanced_disconnected`）、momentfit 2.3e-11、GMMからFE-2SLSへの還元 1.2e-12、`fixed_effects`の独立な照合 4.2e-12。
`unbalanced_disconnected`のダミー変数2SLSは、落とした列の分の自由度の補正を掛けた後の値で比べている（補正の誤りは、`df_*`・Wu-Hausman・有効Fの不一致として現れる）。

## 7. 性能

比較パッケージは置かない（engine単独。`PerfAdapter.libraries=("engine",)`）。理由: `linearmodels`にFEIVは無く、pandasのgroupby demean＋`IV2SLS`は計測の大部分をgroupbyが占め、不均衡2-wayや高次元で
参照側に交互射影を手書きする必要も出て恣意的になる。`performance/compare_fe_iv.py`の1本で、GMMはmethod軸（`extra_methods`）と、標準誤差のcov軸で測る（変種の一覧・計測範囲・`n_iter`の読み方は`docs/performance/fe_iv.md`）。

- `k`は傾き係数の総数（`x_exog = k − 内生変数の数`。FEの`k`と揃い、`T=6`固定でcov軸のDKが`T > k`を満たす。IVの`k = x_exog`とは定義が違う）。Tを6に固定してNを掃引。
- 構造と識別の数は`extra_methods`の代表点（`two_way`・`two_way_unbalanced`・`three_way`・`endog3`（内生3・操作変数5）・`inst6`（内生1・操作変数6）、`n=1,000,000`・`k=5`・classical）。
- cov軸はclassical・hc1・hc2・hc3・cluster・dk。within変換は単独で計測せず、列数を変える軸と交互射影が必要な構造の比から間接的に見る（変換だけを取り出す公開APIは足さない）。
- 計測時間には`fit()`が一括計算する診断（Sargan・Wu-Hausman・弱操作変数の部分F）が含まれる。数値は`benchmark_performance.yml`のCI計測値を正とし、リリース準備時に公開ページへ転記する。
- データは`generate_fe_iv_perf_dataset`（規模を指定できる均衡パネル。凍結しない）。
