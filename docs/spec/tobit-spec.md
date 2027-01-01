# Tobit 仕様書

Tobit（打ち切り正規回帰、最尤推定）の確定済み仕様。`engine/src/nonlinear/tobit.rs`（ファサード）と`tobit/`（入力・目的関数・標準化・限界効果と予測・`TobitFitted`・`fit`。共通基盤は
`engine/src/nonlinear/common.rs`）・`engine_pybind/src/nonlinear/tobit/`・
`python_package/econometricsmodels/nonlinear/tobit.py`として実装済み。nonlinear系統共通の設計判断
（ソルバー実行の共通化、`cov_type`共通行列演算、検定分布＝標準正規分布、標準化の基本方針等）は
[`logit-spec.md`](./logit-spec.md)・[`nonlinear-common.md`](./nonlinear-common.md)を参照し、
本ドキュメントにはTobit固有の内容のみを記載する。Tobitは連続の潜在変数 `y* = Xβ + ε`
（`ε ~ N(0, σ²)`）を左/右/両側に打ち切った `y` を観測するモデルで、`y` が二値の
Logit/Probitとは尤度・予測量・内部パラメータ化が異なる。

## 1. API引数

3層構成: `Tobit(data, y, x, options=options).fit() -> TobitResults`（python_package）→
`fit_tobit(data, y, x, options) -> TobitResult`（engine_pybind）→ `TobitEstimator::fit`（engine、
Newton-Raphson/BFGS/L-BFGSによる対数尤度最大化）。

- `y: str`（単一列名、**連続変数**）、`x: list[str]`。`y`の値域検証（`{0.0, 1.0}`）は行わない。
- `TobitOptions`（`#[pyclass]`）は`LogitOptions`の8フィールド（`cov_type` / `include_intercept` /
  `confidence_level` / `cluster` / `solver` / `max_iter` / `tol` / `raise_on_non_convergence`、
  型・デフォルト値とも[`logit-spec.md`](./logit-spec.md)1章の表と同一）に、打ち切り境界の2フィールドを
  追加する:

  | フィールド | 型 | デフォルト | 説明 |
  |---|---|---|---|
  | `lower` | `float \| None` | `0.0` | 下側打ち切り境界。`None`＝下側は打ち切りなし |
  | `upper` | `float \| None` | `None` | 上側打ち切り境界。`None`＝上側は打ち切りなし |

- デフォルト（`lower=0.0, upper=None`）は標準的な左打ち切り0のTobit。右打ち切りのみにしたい場合は
  `lower=None`を明示的に渡す（Pythonのキーワード引数デフォルトと明示的`None`渡しの区別を利用）。
- **打ち切り境界のバリデーション**（engine層 `TobitInput::validate_censoring_bounds`。`from_columns`は次元だけを検証し、`fit()`が`confidence_level` → `max_iter` → `tol`の直後、観測数の前に呼ぶ。設定値の検査をデータに依る検査より先に行う順序を、他の手法と揃えるため）:
  - `lower`/`upper`が両方`None`は`CensoringBoundsMissing`、両方`Some`で`lower >= upper`は`CensoringBoundsNotOrdered`、NaN・無限大は`CensoringBoundNotFinite`
    （「境界設定自体が不正」、`ValidationError`）。
  - `y`の実測値が指定境界と矛盾する場合（`lower`指定時に`y < lower`の行、または`upper`指定時に
    `y > upper`の行がある）は`YOutOfCensoringBounds { column, row, value, lower, upper }`（「境界設定は妥当だがデータと
    矛盾」、`ValidationError`）。`InvalidBinaryY`と同型の「列名＋行番号＋値」パターン（`column`は`y`の列名。`report()`が`argument="y"`・`data_argument="data"`を足す）。
  - 検証は`fit()`冒頭のO(n)スキャン1回（非有限値チェックと同オーダー、Newton反復のO(n·k)に対して
    無視できる）。
- **非識別データの検出**: `y`が`lower`/`upper`いずれの境界にも一致しない観測（厳密に内部の観測）が
  1件も無い場合は`NoUncensoredObservations { lower, upper }`（`ValidationError`）。Tobitのこの退化は
  `β`が発散するのではなく`σ→0`収束として現れ、Logit/Probitの分離検出（`nonlinear::separation`）
  では捕捉できないため、事後検知ではなく決定的な入力バリデーションを採用した（打ち切り判定は
  `y==lower`/`y==upper`の完全一致比較、`censoring_fit_check`と同じ規約）。「非打ち切り観測0件」は
  非識別の十分条件であり必要条件ではない（厳密には「打ち切りカテゴリが`x`の線形結合で完全分離
  可能」であること）が、連続`x`で非分離配置が実データに現れることは考えにくいため保守的に単純化
  している。
- `n<=k`（`InsufficientObservations`。`X`が正方なら`σ→0`で尤度が非有界になる必要条件の違反）。`n==k+1`は推定できる（全観測が非打ち切りなら`σ̂²=RSS/n`が有限）が、`hc1`/`cluster`は`n/(n-k-1)`等が定義できないため`n<=k+1`を弾く。`n>k`でも`σ→0`に退化する入力は、最適化の前に`LikelihoodUnbounded`（`separation/exact_fit.rs`。3.2節）で捕捉する。
  その他の検査として、`k==0`（`NoRegressors`）・`"const"`列衝突・欠損値
  （NaN/無限大）・`x`列のnull・`cluster`のnull検証はLogitと共通（共有インフラ）。`x`に`"sigma"`
  列があると、`TobitResult`が`param_names`末尾に付ける合成名`"sigma"`と衝突するためエラー
  （`"const"`列衝突と同型、engine_pybind境界の`validate_no_sigma_collision`）。

## 2. 結果構造体

`TobitResult`（`#[pyclass]`）が公開する配列＋名前リスト: `params` / `std_errors` / `test_stats`
（**z検定**） / `p_values` / `conf_lower` / `conf_upper` / `param_names` / `dep_var_name` / `sigma` /
`log_likelihood` / `aic` / `bic` / `wald_statistic` / `wald_p_value` / `wald_dist`（常に`"chi2"`） / `wald_df`（`df_model==0`で`None`） / `n_obs` / `df_model` /
`df_resid` / `converged` / `n_iter` / `cov_type` / `solver`（実際に使われたソルバーの小文字文字列）
/ `lower` / `upper`。

- **`σ`を含めた`k+1`長への統一**: engine層の`TobitEstimator`は`params()`が`k`長（`β`のみ）だが
  `std_errors()`等は`(k+1)`長（末尾が`σ`）という非対称設計（`cov_params`が`(β,σ)`空間の
  `(k+1)×(k+1)`行列のため）。engine_pybind層でこの非対称性を解消し、`params`/`param_names`/
  `std_errors`/`test_stats`/`p_values`/`conf_lower`/`conf_upper`を全て`(k+1)`長に統一する
  （`param_names`末尾に`"sigma"`、`params`末尾に`sigma()`の値を追加）。利便のため`sigma: f64`
  フィールド（`params[-1]`と同値）も持つ。`param_names`は`["const", <x...>, "sigma"]`。
- **`log_likelihood_null` / `pseudo_r_squared`は提供しない**（Logit/Probitの`llnull`は
  `link(θ̂)=ȳ`の閉形式解だが、Tobitの切片のみモデルはΦ・φを含む非線形方程式で閉形式が存在しない。
  主リファレンスの`AER::tobit`（`summary.tobit`）自体もpseudo R²を実装していない）。
- **`lr_statistic` / `lr_p_value`は`wald_statistic` / `wald_p_value`に置き換える**
  （`AER::tobit`の`summary.tobit`と同じ方式。切片以外の係数が同時にゼロという帰無仮説を
  `cov_params`から直接計算し、`llnull`のための追加最適化が不要）。
- `df_model = k - k_constant`（OLSと同じ定義。Logit/Probitの`k-1`固定とは異なる）。
  `df_resid = n - (k+1)`（`n<=k`を弾くので非負。順序モデルは符号付きで負になりうる）（`AER::tobit`/`survreg`の`df.residual`と同じく`σ`を含む総パラメータ数を
  差し引く）。`aic`/`bic`も総パラメータ数`k+1`を使う（`σ`は真に推定されたパラメータ）。
- `cov_params`（`β∪{σ}`の`(k+1)×(k+1)`）はPython側に公開する（`ols-spec.md`「結果構造体」参照）。
  `predict()`/`marginal_effects()`/`censoring_fit_check()`が使う状態は、非公開フィールド
  `fitted: TobitFitted`として保持する。
- python_package層（`TobitResults`）: `params`/`std_errors`/`test_stats`/`p_values`/`conf_int`は
  係数名→値の`dict`。`params_table()`は行指向`list[dict]`（`param_name`/`param`/`std_error`/`test_stat`/
  `p_value`/`conf_lower`/`conf_upper`）。`sigma`の行も同じキーで、値のキーが`param`のため係数でなくても正確に表せる。`summary()`は作らない。

## 3. 内部実装の計算仕様

### 3.1 尤度・スコア・Hessian

`z_i = (y_i - x_i'β)/σ`、`Φ`・`φ`を標準正規分布のCDF・PDFとする。観測`i`の対数尤度は打ち切り
状態で分岐する:

- 非打ち切り（`lower < y_i < upper`）: `log( (1/σ)·φ(z_i) ) = -log σ + log φ(z_i)`
- 左打ち切り（`y_i == lower`）: `log Φ((lower - x_i'β)/σ)`
- 右打ち切り（`y_i == upper`）: `log( 1 - Φ((upper - x_i'β)/σ) )`

左のみ・右のみ・両側いずれの打ち切りでも同一の式で評価できる（`lower`/`upper`の`None`の方向は
`Φ(∓∞)=0/1`・`φ(∓∞)=0`相当の定数になる）。

- **内部最適化変数は`(β, log σ)`の`k+1`次元ベクトル**。`σ`ではなく`log σ`を最適化することで
  正値制約を回避する（`AER::tobit`の`summary.tobit`が`Log(scale)`をそのまま報告するのと同じ流儀。
  Olsen(1978)の`(β/σ, 1/σ)`変換による大域凹性の保証は採用しない）。
- 符号規約はLogit/Probitと同じ（`CostFunction::cost = -ℓ(θ)`、`Gradient`/`Hessian`トレイトも
  同じ符号、`scores()`は符号反転しない生のスコアを返す）。
- Tobitの`(β, log σ)`尤度は**Hessianが不定符号になる領域を持つ**（Logit/Probitの大域凹な尤度とは
  異なる）。そこでは生のNewtonステップが降下方向ですらなくなるため、共有`FaerNewton`
  （`nonlinear/common/optimizer/newton.rs`）にLevenberg-Marquardt型の減衰ステップ`regularized_newton_step`を追加した:
  `H + λI`で`cost`が減少する候補が見つかるまで`λ`を段階的に増やす。大域凹な問題では`λ=0`の生の
  ステップが最初の試行で受理される（収束点近傍で予測減少量がコストの分解能以下になった反復は、
  同じ生のステップをコスト比較なしで採る。[`nonlinear-common.md`](./nonlinear-common.md)1.2節）
  ため、Logit/Probitの収束挙動はLM型減衰の有無によらない。

### 3.2 最適化・収束判定・病理ケース

- **初期値はOLS推定値**（打ち切りを無視した単純なOLSの`β`とその残差の標本標準偏差。標準化した設計行列の
  直交座標`Q`での`DesignCoordinates::initial_params`）。ゼロベクトル初期値ではNewtonが`SingularHessian`で
  失敗するケースがあったため。最適化の前に`DesignCoordinates::new`のQR分解とランク判定が`solver`に
  関わらず最初に走るため、完全な多重共線性は最適化前に`SingularDesignMatrix`（`ComputationError`）で
  検出される（`solver`をparametrizeする必要が無い）。
- **`TobitScaling`（`tobit/scaling.rs`の標準化。`x`側は共有の`ColumnScale`、`y`のスケーリングと`logσ`の扱いがTobit固有）**: Logit/Probitが
  使う`common/standardize.rs`の`standardize_columns`は`x`列だけを標準化し`y`をスケーリング
  しないため、`y`のスケールが大きいデータ（例: Wooldridge mroz `hours`、`σ̂≈1122`）で健全なMLE解
  でも標準化係数のノルムが大きくなり、勾配ノルム基準の収束判定や（当時あった標準化パラメータの
  ノルムによる）分離ヒューリスティックが不安定になる。対策として`y`のスケーリングと`x`の平均センタリングを行う`TobitScaling`を新設した
  （`x`側の平均センタリングは後にLogit/Probitにも広げ、`ColumnScale`として共通化した。
  [`nonlinear-common.md`](./nonlinear-common.md)1.3節）:
  - `y`・打ち切り境界を`y_scale = 2^round(log2(母集団std(y)))`（**2の冪に丸める**）で一律
    スケーリング。2の冪での除算は倍精度で仮数部不変＝厳密なので、程よいスケールの`y`
    （`std ∈ [1/√2, √2)`）では`y_scale=1`の完全恒等変換になり、反復軌道がスケーリング前と厳密に
    相似に保たれる（生のstdで割ると丸め誤差だけで打ち切り率の高い悪条件データが`SingularHessian`
    に倒れることを実測確認したため丸める）。
  - `x`列は切片ありのとき`(x-x̄)/std`とセンタリング、切片なしのとき`x/std`のみ（吸収先の切片が
    無いと逆変換が壊れるため）。この部分は`ColumnScale`（`fit`/`standardize`/`param_jacobian`、
    `destandardize_params`）が行い、`y_scale`が2の冪なので`c`を掛けても丸め誤差が出ない。
  - 逆変換: `βⱼ = c·β̃ⱼ/stdⱼ`（`j≥1`）、`β₀ = c·β̃₀ - Σ_{j≥1} x̄ⱼ·βⱼ`、`σ = c·exp(s̃)`。
    `cov_params`は`Cov(β,σ) = J·Cov(β̃,s̃)·Jᵀ`（`J`は上記線形部分の微分に`∂σ/∂s̃=σ`のデルタ法を
    末尾行へ折り込んだもの、`TobitScaling::param_jacobian`）。
- **収束判定`tol`の既定値`1e-6`**はLogit/Probitと同じ結論（通常データでは高精度一致、境界ケース
  のみ`tol`を明示的に締める運用）。
  - **大標本での収束点近傍の扱い**: `terminate`の主判定`l2_norm(gradient) < tol`は**総和勾配に
    対する絶対閾値**で観測数`n`でスケールしない。大 `n`（`moderate_censoring, n=10⁶, seed=42` /
    `n=2·10⁵, seed=1`で再現）では、収束点近傍でNewtonステップによる真のコスト減少量がコストの
    評価誤差を下回り、`regularized_newton_step`のコスト比較が丸め誤差の符号で決まっていた。
    その結果、(i) 最初期の実装ではLMラダーが`MAX_LM_ATTEMPTS`回すべて失敗し、誤って
    `SingularHessian`（`ComputationError`）を返していた。(ii) その対処として後述の停滞収束判定を
    入れた後も、LMラダーがノイズで受理した不完全なステップで勾配が`≈36·tol`（`n=10⁶`）に
    張り付き、反復とcost評価を浪費していた（11反復・約5秒）。当時はこの張り付きを「勾配の
    丸め誤差の床」と解釈していたが誤りで、生のNewtonステップを適用すれば勾配は`≈2e-10`まで下がる。
    現在はコスト（対数尤度の総和）を補償和で計算し、予測減少量がコストの分解能以下なら
    コスト比較を省く（[`nonlinear-common.md`](./nonlinear-common.md)1.2節）ため、`n=10⁶`でも
    6反復・約1.3〜1.5秒で勾配基準により収束する。
  - **停滞収束判定（安全網）**: コスト比較でステップの良否を判定できなかったとき
    （`RegularizedStep::NoProgress` / `BelowCostResolution`）、`common/optimizer/newton.rs`共有の`FaerNewton`は
    次の3条件——(1) 生Newtonステップを1回進めても勾配ノルムが減らない（`≥0.9·前反復`）、
    (2) 勾配ノルムが収束目標近傍（`<10⁴·tol`）、(3) **コスト関数（負の対数尤度）のHessianが
    正定値**（`llt`成功＝内点最大の2階条件。`(β, logσ)`尤度は大域凹でなく鞍点でも可逆な
    Hessianになりうるため必須）——を確認して**収束扱い**にする（`FaerNewton::stalled_at_optimum`。
    現在点をそのまま返し生ステップは適用しない）。3条件が揃わなければ生ステップを適用して
    反復継続し、`max_iter`到達で`NonConvergence`。勾配の評価誤差の床が本当に`tol`を上回る
    ほど大きな標本向けの安全網で、上記の再現データでは現状発火しない。真の特異性（完全な
    多重共線性等、`λ=0`のHessianが可逆でない）は従来どおり`SingularHessian`。
  - **未収束の打ち切り点でのSingularHessian（`raise_on_non_convergence=false`）**: `fit`は
    未収束でも最終（打ち切り）点のHessianから`cov_params`を計算する。`(β, log σ)`尤度は凹でない
    領域を持つため、打ち切り点がそこに着地するとHessianの逆行列を使う`cov_type`
    （classical/hc0/hc1/cluster）は`SingularHessian`（`ComputationError`）を返す。負の分散を
    返さないための設計で、`raise_on_non_convergence`とは独立。Hessianを使わない`opg`は成功する。
    solverによる違い: `newton`はLM減衰で凹な領域に留まり、`bfgs`と`lbfgs`は初期点のHessianが
    正定値ならその厳密な逆行列から出発して1手目が`newton`と一致する。かつて`lbfgs`は初期点の
    Hessianを使わず勾配方向の1手目で凹でない領域に入りえたため（実測: `max_iter=1`、打ち切り率85%・
    n=60の合成データで打ち切り点の費用関数Hessianの最小固有値が約-0.6、`newton`/`bfgs`は全て
    正で最小約76）、この`SingularHessian`は`lbfgs`だけの挙動だった。今は全solverが未収束の結果を
    返す。初期点のHessianが正定値でない場合は`lbfgs`も従来の`γI`初期化に戻るので、そこでは
    凹でない領域に入る可能性が残る。
    Rust（`tobit/fit/tests/convergence.rs`の`fit_returns_unconverged_result_for_every_solver_and_cov_type_at_truncated_point`）
    とPython（`test_tobit_validation.py`の`test_truncated_point_returns_unconverged_result_for_every_solver`）
    で同じ入力に対して固定している。
  - **`bfgs`/`lbfgs`は`tol`を観測数`n`で正規化した基準を使う（実装済み）**:
    `newton`は絶対閾値のまま（既定`tol=1e-6`、Tobitでも反復回数は`n`によらずほぼ一定でこの
    影響をほぼ無償で吸収する）だが、`bfgs`/`lbfgs`は観測あたり平均勾配基準（既定`tol=1e-8`）を
    使う。statsmodelsが`n`で正規化してから最適化するのに倣ったもの。詳細・実測値・小標本での
    精度検証テストへの影響は[`logit-spec.md`](./logit-spec.md)3.2節参照。
  - **`bfgs`/`lbfgs`のline searchの評価回数バジェット（`BudgetedProblem`）**も
    `run_solver`共通で、Tobitも同様に保護される（本件は実際に`nonlinear::tobit::fit::tests::
    proptests`で発覚。devビルドで80分超のCPU時間を消費し続けるケースを実測で確認済み）。
    詳細は[`logit-spec.md`](./logit-spec.md)3.2節参照。
- **Tobitの有限のMLEが存在しない場合は2種類あり、現れ方が違う**:
  - 非打ち切り観測ゼロ（`σ→0`）→ `fit()`冒頭の`NoUncensoredObservations`（`ValidationError`）で
    先に弾く（1章）。非打ち切り観測の当てはまりが完全になるデータ（`σ→0`）も`NonConvergence`
    （`max_iter`到達、`ComputationError`）になる。
  - **打ち切りの有無が説明変数で（準）完全に分離する場合**（例: 下限に打ち切られた行の一部だけで1に
    なるダミー）→ 最適化の前に`CensoringSeparationDetected`（`ComputationError`）で弾く。
    `raise_on_non_convergence=false`なら推定は続行し`converged=false`で返す。以前はこれを検出せず、
    `newton`が有限でない推定値（係数-5.8・標準誤差960等）で`converged=true`と報告し、`bfgs`/`lbfgs`は
    原因の分からない`NonConvergence`になっていた。
    - **判定条件**: 係数の変化方向`θ≠0`で、非打ち切り観測は`xᵢ'θ=0`、下限に打ち切られた観測は`xᵢ'θ≤0`、
      上限に打ち切られた観測は`xᵢ'θ≥0`を全観測で満たし、打ち切られた観測のどれかが厳密な不等号になるものが
      あること。`β+tθ`に沿って非打ち切りの項は変わらず打ち切りの項が増え続けるので有限の最大化点が無い
      （`σ`は条件に現れない）。逆に`θ`が無ければ尤度は`β`の無限遠で下がる。導出は
      `engine/src/nonlinear/separation/censored.rs`のモジュールdoc。
    - **実装**: Logit/Probit・順序モデルと同じLP（制約生成。[`logit-spec.md`](./logit-spec.md)3.2節）を、
      Tobit用の行（`CensoredRows`。非打ち切り観測の等式を`±xᵢ`の2本の不等式にする）で呼ぶ。閾値のない
      厳密な判定で、最大マージン`>1e-6`で判定する点も同じ。
    - **行の座標**: 判定は説明変数の列の線形変換で変わらないので、行を作る列は数値の都合で選ぶ。切片ありは
      平均を引いて標準偏差で割った列（`fit()`の標準化と同じ）。切片なしは平均を引けず、中心化した標準偏差で
      割るだけだと平均の大きい列が大きいまま残って、単位長の行がその列に支配される。分離した観測の
      マージンが`1e-6`を下回り、`converged=true`で意味のない標準誤差を返した（平均÷標準偏差が`4e6`級、
      2列の差が分離を作る形では`1e6`級）。そのため切片なしでは、最適化に使う直交座標`s·Q`の
      行で判定する。ただしHouseholder変換で作る先頭の`k`行は、`x`が全て0の観測でも丸め誤差の値になりうる
      （単位長にそろえると実在しない制約になる）ので、後退代入`x̃ᵢR⁻¹`の値に置き換える
      （`DesignCoordinates::solve_leading_rows`）。判定用の行列を別に作る形は、ピークRSSがn×k分増えた。中心化しない2乗平均平方根で列を割る案は、2列の差が作る分離を拾えず、下の退化の判定も
      悪化したので採らなかった。
    - **最適化の前に呼ぶ理由**: 判定は推定値に依らない。収束後に呼ぶ他の手法と違い、`bfgs`/`lbfgs`で
      最適化が先に`NonConvergence`になって原因が分からなくなるのを避ける。
    - **`raise_on_non_convergence=false`での共分散**: 発散した点では`opg`のOPG行列が特異になり、共分散を
      作れないことがある。分離のときはその失敗を`CENSORING_SEPARATION_DETECTED`に置き換える（原因は行列の
      特異性ではなく分離）。`classical`・`hc0`・`hc1`は`converged=false`の結果を返す。分離・退化を検出せず
      判定が完了しなかった場合の共分散の失敗は`SEPARATION_CHECK_FAILED`にする（分離と断定しない）。
    - **別のエラーコードにした理由**: `SEPARATION_DETECTED`の文言は被説明変数の完全予測で、Tobitでは
      分離する対象が打ち切りの有無なので`CENSORING_SEPARATION_DETECTED`にした。判定が数値的に完了しない
      ときは共通の`SEPARATION_CHECK_FAILED`。

- **`σ→0`の退化（尤度が非有界）は最適化の前にLPで判定する（`LIKELIHOOD_UNBOUNDED`）**:
  非打ち切り観測を厳密に当てはめる`β`（`X_uβ=y_u`）があり、打ち切り観測がその当てはめと矛盾しない
  （左は`x_cβ≤lower`、右は`≥upper`）と、`σ→0`で`-n_u log σ`が発散する。`n_u≤rank(X_u)`なら等式は
  常に解け、ノイズなしのデータは`n_u`が大きくても該当する。以前は`NonConvergence`・`SingularHessian`・
  line search失敗として最適化の後に、`raise_on_non_convergence=false`では原因の分からない
  特異行列エラーとして現れた。
  - **実装**: 尺度`t`を足して同次化した制約（非打ち切りは`±(xᵢ'β-t·yᵢ)≥0`、左は`t·lower-xᵢ'β≥0`、右は
    `xᵢ'β-t·upper≥0`）で`t`を最大化し（箱`[-1,1]`）、`t>1e-4`なら退化。分離と同じ制約生成のLP
    （`ExactFitRows`）。行の座標は分離の判定と同じ。`y`と境界は`fit()`のスケーリング後の値から、列の
    線形結合`xᵢ'γ`を引いて使う（`β`を`β+tγ`に置き換えるだけで、厳密な当てはめの有無は変わらない）。
    これが無いと`y`の平均が標準偏差に比べて桁違いに大きいとき（`1e5`級）、係数が箱`[-1,1]`に収まらず`t`が
    閾値を下回って退化を見逃した（実測）。切片ありは共通の定数（右辺の値の平均）を引き、切片なしは
    非打ち切りの行への最小二乗の当てはめを引く。非打ち切りの行はランクが落ちうる（分離させるダミーが
    どの非打ち切りの行でも0の場合など）ので、正規方程式を固有分解の一般化逆行列で解いて反復改良する。
    `t=0`の解は分離の方向なので`t`だけで判定し、分離は別に判定する。
  - **許容誤差**: LPの右辺の摂動（`1e-11`級）のため、等式は`y`のスケールの`1e-7`程度の残差まで厳密とみなす。
    この境界付近は近似で、拾えない退化は従来どおり最適化の後に`NonConvergence`になる。切片なしで
    当てはめを引いた後の値には`y`の大きさに比例する丸め誤差が残るので、非打ち切りの右辺の絶対値の最大の
    `16ε`以下の値は0にする。残すと、`y`の平均が標準偏差の`1e10`倍級のノイズなしのデータで退化を
    見逃し、`bfgs`が`converged=true`を返すことがあった（`2ε`では`1e11`倍以上で見逃しが残った）。
  - **`raise_on_non_convergence=false`**: 分離と同じく続行して`converged=false`。共分散の失敗は、
    分離なら`CENSORING_SEPARATION_DETECTED`、退化なら`LIKELIHOOD_UNBOUNDED`に置き換える（原因は行列の特異性ではない。
    両方のときは分離）。
  - **別のエラーコードにした理由**: 分離は`β`が発散し、退化は`σ→0`で、利用者の対処（回帰変数を減らす・
    厳密に当てはまらない観測を足す）と文言が違う。

### 3.3 標準誤差

`CovType`（Logit/Probit/Tobit共通、`engine::nonlinear::common`）: `Classical` / `Opg` / `Hc0` /
`Hc1` / `Cluster { groups }`。計算式・エラー型（`SingularHessian` / `SingularOpgMatrix` /
`MissingClusterColumn` / `InsufficientClusters` / `InsufficientClustersForInference`＝クラスター数
`G <= 傾き係数の数q`）は[`logit-spec.md`](./logit-spec.md)3.3節と共通
（`observed_information_cov_params`/`opg_cov_params`/`sandwich_cov_params`/`cluster_cov_params`を
共有インフラとして再利用。`H`＝負の対数尤度のHessian`(k+1)×(k+1)`、`scores`＝`n×(k+1)`を渡すだけ）。
Tobit固有の差分:

- **`(β, log σ)` → `(β, σ)` 空間への変換**: 内部最適化は`(β, log σ)`空間で行うため、`cov_params`
  全体（`(k+1)×(k+1)`）にヤコビアン`diag(1,…,1, σ)`（`dσ/d(log σ) = σ`、`β`部分は恒等写像）を
  両側から適用し、`β`-`σ`間の共分散も含めて`(β, σ)`空間へ変換する（対角成分＝`Var(σ)≈σ²·Var(log σ)`
  だけの変換に留めない。限界効果等での`cov_params`再利用を見据えた設計）。`std_errors()`等は
  `β∪{σ}`の`k+1`長ベクトル（`k`番目が`σ`）として公開する。
- **`Q`の直交座標での最適化・共分散・全体Wald（ほぼ共線な傾き）**: 標準化した設計行列を`X̃ = QR`に分解し、
  `Q`を約`√n`の2の冪倍した座標`b = (R/s)β̃`で最適化する（`tobit/coordinates.rs`の`DesignCoordinates`。
  共通の設計・理由・受け入れ境界は[`orthogonal-coordinates.md`](./orthogonal-coordinates.md)3.2節・4.3節）。
  `TobitProblem`は`x = sQ`を渡すだけで変更が無い。`cov_type`別の共分散は`cov_params_for_type`を
  `Q`の座標の`H`・スコア（条件数が共線性に依らない）に適用し、`R⁻¹V_bR⁻ᵀ`（三角行列の後退代入）で
  標準化空間`(β̃, logσ̃)`に戻して、上の`J·Cov·Jᵀ`で`(β, σ)`空間へ変換する。全体Waldは
  `wald_chi2_test(b, V_b, k_constant, df_model)`で、`R`が上三角（先頭が切片、末尾が傾き）なので末尾の傾きの
  統計量は`b_S'V_b,SS⁻¹b_S`、標準化は傾きを対角行列で変換するだけなので元のスケールの
  `β_S'V_SS⁻¹β_S`と同じ値。`X`の座標で`H`を組んで`-H⁻¹`と`Ψ`をかけ合わせる式は、傾きの相関が
  約`1 - 1e-11`以上で桁を失った（`hc0`で傾きの差`1e-5`の相対誤差が`9e-4`、`1e-6`で
  `COEFFICIENT_COVARIANCE`）。**受け入れ境界**は他の手法と同じ（列を単位ノルムに揃えた設計の条件数
  `5e7`で`DESIGN_GRAM`、`1e12`超・完全共線で列名つきの`DESIGN_MATRIX_SINGULAR`。`cov_type`によらない）。
  **精度**: 再パラメータ化との相対差は傾きの差`1e-5`〜`5e-8`でWald・`σ`・`σ`のSEが`3.5e-10`以下、傾きの
  係数・標準誤差が`2e-9`以下。同じ`H`・`S`の有理数の厳密値との差は`1e-8`未満（`coordinates.rs`の
  単体テスト）。検証は`tests/cross_method/test_near_collinear_tobit.py`。
- **`cov_type="opg"`が特異になるテストケースの構築**: Logit/Probitは`x`の完全な多重共線性でOPG行列を
  特異にできるが、Tobitは`DesignCoordinates::new`のランク判定が最適化前に走るため同じ手法が使えない。
  実際に`SingularOpgMatrix`を踏むのは`n`が総パラメータ数`k+1`ぎりぎりの小標本での収束点の数値配置
  に依存するケースで、多重共線性とは無関係（実測ベースで検証）。

### 3.4 適合度統計量

- `log_likelihood`はTobit固有（打ち切り状態で分岐する`Contribution::log_lik`の総和、元のスケールで
  評価）。`aic = -2·ℓ + 2(k+1)`、`bic = -2·ℓ + log(n)·(k+1)`（`σ`を含む総パラメータ数）。
- **モデル全体の有意性検定はWald検定**（共有の`shared::wald::wald_chi2_test`）。
  OLSの`wald_f_test`と二次形式（`wald_quadratic_form`: `cov_params`の対称化→`ensure_well_conditioned_symmetric_matrix`による悪条件検出→
  Cholesky分解）を共有するが、`F`分布ではなく**標準正規分布に基づくカイ二乗分布**を使う
  （自由度で正規化する`F = W/df_model`の変換を行わない）。帰無仮説は「切片以外の係数が同時にゼロ」、
  自由度は`df_model = k - k_constant`。`df_model == 0`のときのみスキップ。
- **`wald_statistic`は`cov_type`依存**: `fit()`が計算済みの`cov_params`（要求した`cov_type`の
  ロバスト分散）の傾き部分行列`q×q`をそのまま使う（classicalのときのみ`AER:::summary.tobit`の
  `wald`と一致）。
- **Wald検定とクラスターロバストSEの構造的な相互作用**: `cov_type=Cluster`のとき`Ŝ`は
  `rank(Ŝ) ≤ G - 1`（クラスター寄与スコアの総和がゼロ）のため、`G <= q`だと`q×q`部分行列が
  数学的に常に特異になる。`G`・`q`は入力だけから判定できるため`fit()`冒頭の
  `InsufficientClustersForInference`（`ValidationError`）で弾く（OLS/WLS/Logit/Probit/Tobit/IV
  横断で統一）。`G > q`でも傾き係数間の準多重共線性で`q×q`部分行列が単位を揃えても数値的にほぼ特異になる
  ケースは`wald_quadratic_form`内の`ensure_well_conditioned_symmetric_matrix`（相関スケール化した行列に適用。
  `CommonError::NearSingularMatrix`、`MATRIX_NEAR_SINGULAR`）が
  backstop。

### 3.5 限界効果

`marginal_effects(at, target, confidence_level)`は`fit()`とは独立したメソッド。`at`は
`"overall"`（既定、AME）/`"mean"`/`"median"`。`target`は4種:

| `target` | 予測量 | 重み `w`（`dydx_j = w·βⱼ`） |
|---|---|---|
| `expected_latent` | `E[y*\|x] = x'β` | `w = 1`（`s_beta = 0`, `s_sigma = 0`の自明形） |
| `expected_observed`（既定） | `E[y\|x]`（打ち切り考慮の条件付き期待値） | `w = Φ(z_b) - Φ(z_a)`（McDonald-Moffitt 1980） |
| `prob_uncensored` | `P(uncensored\|x) = Φ(z_b) - Φ(z_a)` | `w = (φ(z_a) - φ(z_b))/σ` |
| `expected_uncensored` | `E[y\|lower<y<upper,x] = μ + σ(Pa - Pb)`（非打ち切り領域での条件付き期待値。下限0のみなら`E[y\|y>0,x]`） | `w = 1 - Pa·A - Pb·B + 2·Pa·Pb`（下記） |

（`z_a = (lower - x'β)/σ`、`z_b = (upper - x'β)/σ`。左のみ・右のみ・両側いずれでも`boundary_terms`
経由で同一の式が正しい値を返す。右打ち切りのみの場合`prob_uncensored`の限界効果は符号が反転する。）

**`expected_uncensored`**（`E[y|lower<y<upper,x]`、切断正規分布の平均）は、`E[y|x]`との間に
`E[y|x] = lower·P(下限) + upper·P(上限) + P(uncensored|x)·E[y|lower<y<upper,x]`
という分解の関係を持つ（下限0のみの左打ち切りなら`E[y|x] = P(y>0|x)·E[y|y>0,x]`。McDonald-Moffitt
1980の分解の「打ち切られなかった集団に限定した」側）。左のみ・右のみ・両側すべてを`E[y|lower<y<upper,x]`
として一般化している。「打ち切りを受けなかった世帯に限定すると平均支出額はどう変わるか」のような
解釈に使う。

- 記号: `W = Φ(z_b) - Φ(z_a)`、`Pa = φ(z_a)/W`、`Pb = φ(z_b)/W`（境界が無い方向は0）、`ρ1 = Pa - Pb`、
  `ρ2 = z_a·Pa - z_b·Pb`。`m = μ + σ·ρ1`は`x`に`μ = x'β`を通してしか依存しないので
  `dydx_j = w·βⱼ`、`w = ∂m/∂μ = 1 + ρ2 - ρ1²`（切断正規分布の分散を`σ²`で割った値、`(0,1)`に入る。
  左のみなら`1 + z_a·λ - λ²`、`λ`は逆ミルズ比）。
- 勾配: `∂ρ1/∂z_a = Pa(ρ1 - z_a)`・`∂ρ1/∂z_b = Pb(z_b - ρ1)`・`∂ρ2/∂z_a = Pa(1 - z_a² + ρ2)`・
  `∂ρ2/∂z_b = Pb(z_b² - 1 - ρ2)`から`w_a = ∂ρ2/∂z_a - 2ρ1∂ρ1/∂z_a`、`w_b`も同様に得て、
  `s_beta = -(w_a + w_b)/σ · x`、`s_sigma = -(z_a·w_a + z_b·w_b)/σ`。
- **数値安定性**（実装は`engine/src/nonlinear/tobit/mills.rs`の`truncation_pdf_ratios`・`tobit/target.rs`の`uncensored_w_and_s`）:
  `W`で割るため、`μ`が境界から遠い観測（重い打ち切りの標本や外れた`x`で`z`が数十〜）で`W→0`になる。
  既存の3 targetは`W`で割らないので、この問題は新target固有。(1)`Pa`・`Pb`は`W`を作らずに直接計算する
  （片側は逆ミルズ比`λ(a)=φ(a)/Φ(-a)`、`a>=3`は連分数`a+1/(a+2/(a+3/(a+…)))`、`a<3`は
  `shared::normal`の`φ`と`Φ(-a)`の比で直接。両側は`0<=z_a`の上側の裾と`z_b<=0`の下側の裾を`W/Φ(-z_a)=1-r·p/q`の比
  （`p=λ(z_a)`・`q=λ(z_b)`・`r=φ(z_b)/φ(z_a)`）で、`z_a<0<z_b`は正の項の和で）。
  (2)`A = Pa - z_a`・`B = z_b + Pb`を引き算せず直接計算し、`w = 1 - Pa·A - Pb·B + 2·Pa·Pb`で評価する。
  整理前の式は`z_a²`と`z_a·Pa`の引き算で絶対誤差が`ε·z³`になり、`z=72`の観測を含む実データ（`many_regressors`）で標準誤差が`1e-8`
  ずれた。偏微分は`Pa`・`Pb`が境界の密度なので、切断分布の平均`m`を使った
  `w_a = Pa·(w - (m - z_a)²)`・`w_b = Pb·((z_b - m)² - w)`（`m - z_a = A - Pb`、`z_b - m = B - Pa`）で
  評価する。`|z|`が大きい裾では`w≈1/z²`で、`w`の絶対誤差`ε`に`Pa≈z`が掛かると`z·w_a`（`∂w/∂σ`の項）が
  `ε·z²`で崩れる（`z=1e8`で`2e2`）ので、`z_a>=3`（連分数の領域）では`w`を相対精度で作る。片側は
  連分数の途中の値`t1=a+2/t2`・`t2=a+3/t3`から`g=1/t1`・`E[(Z-a)²]=2/(t1·t2)`・
  `Var=(2·t1-t2)/(t1²·t2)`（`2·t1-t2=a+4/t2-3/t3`は桁落ちしない）、両側は`(Z|Z>za)`から重み
  `ρ=r·p/q`で`(Z|Z>zb)`を引いた分布として、`u=Z-za`の1次・2次モーメントを裾ごとの正の量から組み、
  `w=E[u²]-E[u]²`・`m-za=E[u]`とする（`mills.rs`の`tail_moments`・`upper_tail_pdf_ratios`）。
  `Pa=0`（`Pb=0`）の方向は微分を0とし、`A`・`B`が溢れる遠い境界でも`0·inf`の`NaN`にしない。
  (3)`W`の逆数にかかるこの量は`Φ`の誤差が標準誤差へ増幅される（`statrs`の`Normal::cdf`は絶対誤差が
  約`1.4e-11`で、これが原因で`k=20`の標準誤差が`1e-8`ずれた）ので、`z_a<0<z_b`の`W`は
  `Φ(x)-1/2=erf(x/√2)/2`（`shared::normal::normal_cdf_minus_half`。`libm::erf`は`x`が0に近くても
  相対精度を保つ）の正の項の和で作る。`w`は`[0,1]`にクランプする。
  (4)予測値`E[y|uncensored]`は、`μ`が区間の外にあるとき近い側の境界を基準にした
  `lower+σ(A-Pb)`・`upper-σ(B-Pa)`で評価する（`mills.rs`の`uncensored_mean`）。`μ+σ(Pa-Pb)`は
  `σ·Pa≈lower-μ`との打ち消し合いで誤差が`ε·|μ|`になる。距離の閾値で式を切り替えないのは、
  区間の外では境界基準の式が常に有利で、閾値を決める根拠が要らないため。両側の区間幅は`zb-za`ではなく
  `(upper-lower)/σ`を渡す（遠方では`za`と`zb`が同じ数に丸まり、引き算した幅が0になって`0/0`になる）。
- **限界**: (a)`z_a<3`の一般の式では`w`の絶対誤差が数`ε`だが`z²`が小さいので`z·w_a`の誤差は問題にならない。
  裾専用の式でも、区間が狭いと`m-za`の引き算（`ta.gap - ρ(width + tb.gap)`）の分だけ落ちる
  （80桁以上の参照との実測: 幅`0.01`で`w`の相対誤差が`z=3`で`7e-11`・`z=5`で`9e-12`・`z=25`で`2e-13`、`s_sigma`の絶対誤差は最大`4e-15`。
  一般の式のままだと`z=3`で`7e-8`・`z=25`で`5e-7`・`s_sigma`は`3e-9`だった）。
  `|z|`が`1e154`を超えて境界が効かない（`Pa=0`）場合は`expected_uncensored`の限界効果が
  境界なしと一致する（予測値も計算できる）。(b)非打ち切り区間が`σ̂`に比べて
  狭いと`q-r·p`・`W`が桁落ちする。区間幅`δ=(upper-lower)/σ̂`に対して`w`の絶対誤差は約`ε/δ²`、
  真値は`≈δ²/12`なので相対誤差は約`12ε/δ⁴`で、デルタ法に使う`∂w/∂μ`・`∂w/∂σ`の誤差はさらに
  大きい（`ε/δ³`級）。80桁参照の実測（`za∈[-10,10]`）は、`δ=1e-2`で`w`の相対誤差が最大`6e-7`、
  `δ=1e-3`で`3e-3`〜`2e-4`かつ`s`が`w`の1%超、`δ≲1e-4`で`w`の相対誤差が100%超、`δ`が丸め誤差の
  レベルでは`NaN`。**`δ<MIN_UNCENSORED_WIDTH_RATIO=1e-2`（`σ̂`が区間幅の100倍超、非打ち切りの
  確率が約0.4%未満）のときは`MleError::UncensoredIntervalTooNarrow`（Pythonでは
  `ComputationError`）にする**（`predict`・`predict_new_data`・`augment`・`marginal_effects`の
  `target="expected_uncensored"`のみ。片側打ち切りと他の3 targetは対象外）。`ValidationError`
  にしないのは、入力が不正なのではなく推定した`σ̂`で決まる条件で、`σ̂`が分かるまで判定できない
  から。級数への内部切り替え（近似へ黙って変わる）は採らない。`δ`は観測に依存せずモデルで
  1つに決まるので、呼び出しごとに1回だけ検査する。

- **予測値・限界効果・`censoring_fit_check()`は、尤度用のクランプ（`clamped_pdf_cdf`、
  `|z|<=U_CLAMP≈8.13`）を通さない**。クランプは尤度の`λ=φ/Φ`を`0/0`にしないためのもので、予測に
  通すと0であるべき確率・密度が残り、`μ`・境界の値・`z²`が掛かって増幅される。打ち切り範囲の外の
  予測値、`μ=±inf`での`NaN`、効かない遠い境界（`-1e12`等）で壊れる限界効果の標準誤差になっていた。
  `boundary_terms`は`φ(z)=0`のとき`z`にもダミー値0を返し、`z²·φ`が`inf·0`にならないようにする。
- 4対象とも`dydx_j = w(θ)·βⱼ`という同一の形（Logit/Probitと同じ骨格、`w`の中身のみ異なる）に帰着
  するため、`target_w_and_s`（`w`とその勾配`(s_beta, s_sigma)`を計算）→
  `marginal_effects_from_tobit_w_s`という2段構成で実装する。ただしパラメータ次元が`k`ではなく
  `k+1`（`β∪{σ}`）である点が`common/marginal_effects.rs`の`dydx_and_jacobian`と異なるため**Logit/Probitとは共有
  せず独立実装する**（`w`/`s`の計算式そのものが共有できないため）。
- デルタ法のヤコビアン（4対象共通）: `∂g_j/∂β_m = βⱼ·s_beta[m] + [j==m]·w`、`∂g_j/∂σ = βⱼ·s_sigma`。分散は
  `jac_j·Σ·jac_j'`（`(k+1)`次元の二次形式）、標準誤差はその平方根、検定分布は標準正規分布。
  `fit()`時の共分散を再利用し再最適化しない（座標は標準化したもの。
  [`nonlinear-common.md`](./nonlinear-common.md)6章）。
- 定数項は出力から除外する。

### 3.6 predict() / augment() / censoring_fit_check()

- `predict(target, new_data=None)`は`marginal_effects`と同じ`MarginalEffectsTarget`を再利用し、
  `E[y*|x]=x'β`・`E[y|x]`（既定）・`P(uncensored|x)`・`E[y|lower<y<upper,x]`の4種を返す。値の計算は
  `predicted_value`（左/右/両側いずれでも単一の関数）。区間の外の`μ`では、3対象とも近い側の境界を
  基準にした式を使う: `expected_uncensored`は`uncensored_mean`（3.5節）、`expected_observed`は
  `lower+σ(G(za)-G(zb))`とその鏡像（`G(z)=E[max(Z-z,0)]`）、`prob_uncensored`は下限より下で上側確率の
  差。教科書の閉形式は区間の外で打ち消し合い、下限の`9σ`下で`expected_observed`が真値の約80倍になる。
  `expected_observed`が`uncensored_mean`と`P(uncensored)`の積を使わないのは、`W`で割る式が非常に
  狭い非打ち切り区間で壊れるため（この対象は区間の幅を制限しない）。`new_data`が
  `None`（既定）なら学習データ、指定すれば新規データ（out-of-sample）に対する予測値を返す
  （`x`列名マッチング・`include_intercept`時の定数項自動付加はOLS/Logit/Probitの`predict(new_data)`
  と同じ規約）。戻り値は観測順の`polars.Series`（名前`predicted_<target>`。OLS/WLS/Logit/Probitと同じ形）。engine側の`predict_new_data`は`nonlinear::common::predict_new_data`に
  `predicted_value`（`target`・`sigma`・打ち切り境界を閉じ込めたクロージャ）を`link`として渡す
  だけの薄いラッパー。`censoring_fit_check()`のout-of-sample対応は引き続き未対応（4章）。
- **`augment(target="expected_observed", new_data=None)`は`predict()`と同じ`target`/`new_data`
  意味論**で、ソースデータに予測値の列を1列付加したpolars DataFrameを返す。
  **列名は`predicted_`接頭辞で揃えた`"predicted_{target}"`（Logit/Probitは固定`"predicted_probability"`）**（例:
  `"predicted_expected_observed"`）にした。理由: Tobitは`target`によって`predict()`の意味が
  変わるため、固定名だと同じDataFrameに複数の`target`を積み上げようとした2回目の`augment()`が
  列名衝突で失敗する（`target`ごとに別の列名にすればこれを避けられる、ユーザー確認済み・提案）。
  `TobitResult`も`LogitResult`と同じく、`fit()`に渡された元の`polars.DataFrame`を保持する。
- **`pred_table()`は廃止し`censoring_fit_check()`に置き換える**。単一集約値ではなく`lower` /
  `uncensored` / `upper`の**方向別内訳**（`CensoringFitCheck`、該当方向の打ち切りが無ければその
  カテゴリは出力されない）。各カテゴリは`observed_rate`（`y`がちょうど境界値に一致する観測の割合）と
  `model_implied_rate`（各観測の該当カテゴリ確率の平均、`Φ`の組み合わせ）を持つ。理由: 両側打ち切りで
  どちらの境界に不整合があるか区別できるようにするため。
- **打ち切り判定は`yᵢ==lower`/`yᵢ==upper`の浮動小数点完全一致比較**（`TobitInput::from_columns`が
  `y`を変換せず保持する設計、およびTobitの定義自体と整合）。呼び出し側が渡す`y`と`lower`/`upper`が
  ビット単位で一致する前提（CSV/Parquet経由や`Float32`→`Float64`変換で丸め誤差が生じる経路がある
  場合は要注意、`censoring_fit_check`のdocコメント参照）。許容誤差付き比較は未導入。

### 3.7 engine_pybind: エラー変換

`MleError` → `PyErr`は[`logit-spec.md`](./logit-spec.md)3.7節のマッピング表と同一
（`mle_error_to_pyerr`はLogit/Probit/Tobit共通）。Tobit固有バリアントの追加:

| `MleError` | `code` | Python例外 |
|---|---|---|
| `NoUncensoredObservations` / `CensoringBoundsMissing` / `CensoringBoundsNotOrdered` / `CensoringBoundNotFinite` / `YOutOfCensoringBounds` | `NO_UNCENSORED_OBSERVATIONS` / `CENSORING_BOUNDS_MISSING` / `CENSORING_BOUNDS_NOT_ORDERED` / `CENSORING_BOUND_NOT_FINITE` / `OUTCOME_OUTSIDE_CENSORING_BOUNDS` | `ValidationError` |
| `UncensoredIntervalTooNarrow`（`expected_uncensored`の非打ち切り区間が`σ̂`の1%未満） | `UNCENSORED_INTERVAL_TOO_NARROW` | `ComputationError` |

- `predict()`/`marginal_effects()`の`target`引数のPython文字列は`"expected_latent"` /
  `"expected_observed"` / `"prob_uncensored"` / `"expected_uncensored"`（Rust enum名のsnake_case版。`at`のような単語1つの
  慣習が無いためenum名との対応を優先）。パース関数`parse_marginal_effects_target`はTobit専用
  （`engine_pybind/src/nonlinear/tobit/result.rs`）。

### 3.8 テスト

- **主リファレンス**: R `AER::tobit`（`survival::survreg`エンジン）。`survreg`は内部で`(β, log σ)`を
  独自のNewton-Raphsonで最適化するが、本実装との一致は実測で係数 ~3e-9・標準誤差 ~1e-9・対数尤度
  ~1e-12 と`rtol=1e-8`（`tobit_reference`、`atol=1e-9`）を満たす（Logit/Probitのstatsmodels比較を踏襲）。
- **交差検証**: R `censReg`（`maxLik`エンジン）。`survreg`と`maxLik`は最適化実装が完全に独立。
  `censReg`側の`maxLik`収束を`reltol=1e-14 / gradtol=1e-10`まで詰めた上で、合成シナリオは点推定・
  SE・限界効果とも ~2e-9 で一致し`rtol=1e-8`（`tobit_crosscheck`）。実測乖離に基づき個別に緩めた項目
  （`tests/support/common/_tolerances.py`）:
  - `high_condition_number`（x1,x2 相関 0.999）の hc0/hc1: SE・z・信頼区間・限界効果SEが ~1.9e-8
    まで増幅するため`5e-8`。
  - `mroz`（`hours`生スケール）: `censReg`の`maxLik`が`survreg`ほど収束が詰まらず、SE系・Wald・
    信頼区間・限界効果SEが ~1e-7〜3e-5 乖離するため`1e-4`（点推定・σ・対数尤度・限界効果dydx・
    予測値・打ち切り適合度は ~3e-9 で一致。engineと`survreg`は同データで ~3e-10 一致するため
    `censReg`側の収束限界であって本実装の問題ではない）。
  - `solver="bfgs"/"lbfgs"`: 勾配基準（`‖g‖ < tol·n`）で止まる点が、`newton`の解（リファレンスと
    一致）から停止点の`|H⁻¹g|`だけずれるため、全フィールドに緩めた`rtol_solver`を使う
    （機序は`docs/spec/nonlinear-common.md`1.3節「`bfgs`/`lbfgs`の返却点」）。`tobit_crosscheck`は`1e-7`
    （実測は変わらず）、主リファレンス`tobit_reference`は`2e-7`（`FaerLbfgs`導入後、
    `predict/expected_latent`の1点が実測1.055e-7で`1e-7`を超えたため）。
- **`expected_uncensored`の第三者実装による照合**: `AER::tobit`・`censReg`にこの量のネイティブな
  実装が無く、Rの値は手書きの閉形式（下記の`numDeriv`・数値積分・分解恒等式で検証）。独立な
  第三者実装として`scipy.stats.truncnorm`（切断正規分布の平均・分散。`w`は`var/σ²`）を使い、
  Rの推定した`(β,σ)`から計算した予測値（先頭10行・新規データ）と限界効果`w·β_j`
  （`overall`/`mean`/`median`）を生成時にフィクスチャ（`third_party_expected_uncensored`）へ固定する
  （`scipy`のバージョン更新で値が変わってもテストが意図せず壊れないよう、生成時の値をコミットする。
  `scipy`のバージョンは`_meta.scipy_version`）。標準誤差は`scipy`に対応物が無く対象外。
  実測は`z`が約100の裾（`many_regressors`）でも`3e-11`で一致。
- **`survreg`の収束打ち切りを締める**: `run_tobit_crosscheck.R`は`AER::tobit`に
  `survreg.control(rel.tolerance=1e-13)`を渡す（既定は`1e-9`）。`interval_wide_spread`で既定のままだと
  `survreg`の解が本実装・`censReg`から相対`1.3e-8`ずれ（本実装と`censReg`は`3e-11`で一致）、
  `RTOL=1e-8`を割ったため。締めると本実装と`6e-10`で一致する。`censReg`を`reltol=1e-14`まで締めた
  のと同じ扱いで、既存シナリオの`survreg`の値は最大`6e-10`（相対）しか動かない。
- **手計算箇所のformula非依存検証**（主・交差ともR実装で第三者三角測量が効かないため、
  `.claude/rules/testing-policy.md`「リファレンス実装」2.）: `run_tobit_crosscheck.R`内で
  `stopifnot`により以下を検証する — スコア（`estfun`）↔ Tobit対数尤度の`numDeriv::grad`、
  McDonald-Moffitt閉形式（重み`w = dE[y|x]/dμ`・デルタ法ヤコビアン）↔ `numDeriv::grad`および
  `boundary_terms`を使わない独立実装（`expected_uncensored`は対数空間の`Pa`・`Pb`、整理前の
  教科書形との一致（`|z|<=6`）、素の`φ/W`閉形式、打ち切り領域上の数値積分、`E[y|x]`との分解恒等式）、AIC/BIC ↔ R標準の`AIC()`/`BIC()`ジェネリック、classicalの
  全体Wald ↔ `AER:::summary.tobit(fit)$wald`。ロバスト共分散の meat（`sandwich::estfun`）と bread
  （`sandwich::bread`）は`sandwich`パッケージ由来で本実装から独立だが、`(β,logσ)→(β,σ)`ヤコビアン
  変換と hc1 小標本補正は本スクリプトの手書きで、`clubSandwich`等との三角測量は行っていない
  （`estfun`自体は`numDeriv`検証済みのため共有の手書き部分は変換のみに限定される）。
- **合成データセット**（`benchmark/nonlinear/datasets.py`、
  `generate_censored_regression_dataset`）: 打ち切り比率違い（light/moderate/heavy ≈ 左打ち切り
  15/35/60%）、`right_censoring`、`interval_censoring`、`interval_wide_spread`（両側90%打ち切りで非打ち切り
  区間が線形予測子の散らばりよりずっと狭く、`za>=3`かつ`zb`有限・`zb<=-3`かつ`za`有限の観測を含む。
  `expected_uncensored`の両側の裾を通す）、誤差構造（`high_variance`＝`ε~N(0,10²)`、
  `heteroskedastic`＝`σ_i = exp(0.5·x1)`の乗法的不均一分散で Tobit MLE の等分散仮定に対する誤設定
  → ロバスト共分散 opg/hc0/hc1 と classical が乖離、点推定は擬似真値に一致）、悪条件
  （`small_n`、`moderate_multicollinearity`、`high_condition_number`、`scale_variance_mild`）。
  `boundary_df0`（`n=k+1=3`、非打ち切り2件・左打ち切り1件、残差自由度0）は、`classical`・`hc0`だけで比べる
  （`hc1`・`cluster`は小標本補正、`opg`は`Ψ=Σsᵢsᵢ'`の可逆性が`n>p`を要する。MLEではスコアの和が0で`rank(Ψ)<=n-1`のため。`opg`は`n=k+1`では標準誤差が桁違いに大きくなるので、観測数不足として弾く）。seed 22は、3観測では
  打ち切り観測の位置で`σ→0`に退化するseedが多いので、本実装・`AER::tobit`・`censReg`がそろって
  収束するものを選んだ。`newton`が既定の`tol`でσの最大値の相対`7.6e-8`手前で止まる（尤度が平ら）ため、
  許容誤差は点推定`1e-6`・SE等`5e-6`・信頼区間`1e-5`（`tests/support/common/_tolerances_nonlinear.py`。実測最大の約3倍）。R側は`summary.tobit`が残差自由度0で失敗するので、
  Wald統計量の独立チェックを残差自由度が正のときだけ行う。
  `perfect_multicollinearity`は`ComputationError`パス専用、`scale_variance`（比 1e6）は参照実装との
  数値比較の対象外（Tobit の全体 Wald 検定は相関スケール化した部分行列で判定するため失敗せず、
  単位を揃えたデータと統計量が一致することを`test_tobit_validation.py`で確認する。
  `scale_variance_mild`（比 1e3）を数値リグレッション検知用の成功パスとする。OLS の precedent に従う）。
- **実データ**: Wooldridge `mroz`の`hours`（生スケール、左打ち切り約43%、Example 17.2）。非クラスターの
  4 cov_type で数値照合する。`TOBIT_MROZ_FORMULA`は RHS 7変数で`G=2 <= q=7`のためクラスターケース
  （`city`列）は`InsufficientClustersForInference`（`ValidationError`）になり成功パスを持たない。
- **`solver`の組み合わせ**: リファレンス（`survreg`/`censReg`）は`solver`非依存のため、`bfgs`/`lbfgs`は
  newton用の全シナリオ×`cov_type`フィクスチャをそのまま使い、代表的な組み合わせ（`heavy_censoring`×
  classical/opg/hc0、`interval_censoring`×hc1、cluster・cluster_imbalanced）を全統計量で照合する
  （`rtol_solver_combination=2e-6`、実測最大~5e-7）。主リファレンスのみ`mroz`×classical/hc0も照合する
  （点推定`rtol_mroz_solver_point=3e-6`・実測最大~2e-7、推論`rtol_mroz_solver_inference=3e-4`・実測最大~2e-5）。差の機序は合成シナリオと同じ（勾配基準の停止点の`|H⁻¹g|`。
  `nonlinear-common.md`1.3節）で、許容誤差で受ける（`lbfgs`×hc0のSE系が最大）。
  交差検証は`censReg`が`mroz`で`survreg`と~1e-4乖離するため`mroz`×`solver`を掛け合わせない。
- **フィクスチャ**（`tobit.json` / `tobit_crosscheck.json`）は`run_tobit_crosscheck.R`の`engine`
  引数（`survreg` / `censReg`）違いで構造が完全に同一のため、pytest本体は`_tobit_checks.py`に
  集約している。
- **新規データ（out-of-sample）予測値の数値照合**: `run_tobit_crosscheck.R`が学習
  データの各スロープ列の「平均±1標準偏差」を新規x値とする2行を組み立て（切片列は`model.matrix`の
  規約通り常に1.0）、`predicted_value`（上記のformula非依存検証で既に正しさを確認済みの閉形式）で
  target4種を計算した`predict_new_data`と、その新規x値自体（`new_x`）をフィクスチャに含める。
  `predicted_value`の数式そのものは検証済みのため、この照合が対象とするのは新規データの設計行列
  組み立て（切片自動付加・列の対応付け）がRust側（`predict_new_data`/`design_matrix_element`）と
  Rの`model.matrix`規約とで一致するかであり、`new_mm %*% beta`という単純な行列積で十分（`numDeriv`
  等の追加の独立検証は不要）。
- **property-basedテスト**（`tobit/fit/tests/proptests.rs`・`tobit/target.rs`・`tobit/problem.rs`の
  `mod proptests`）:
  - 打ち切り境界は`censoring_strategy`で左（`lower=0`）・右（`upper=0`）・両側（`[-1,1]`）を
    ランダムに選ぶ。`score_is_near_zero`・列順序の不変性・HC0≤HC1に加え、`y`と境界の符号反転
    （`(l,u)→(-u,-l)`）で係数が符号反転し`σ`とSEは不変という鏡像対称性を検証する。左右の打ち切りは
    別のコードパス（`censored_contribution(direction)`）を通るので、片側だけの符号・スケールの誤りが
    出る。右打ち切りの分岐へのバグ注入（`zeta>1`かつ`direction<0`のときだけ`score_beta_coef`を
    1.05倍）は、固定値のテストでは検出されず、鏡像対称性と`score_is_near_zero`だけが失敗した。
  - `expected_uncensored`は`fit()`を介さない3つのプロパティ（分解恒等式、値域`m∈[lower,upper]`・
    `w∈[0,1]`、`(μ,lower,upper)→(-μ,-upper,-lower)`の鏡像対称性）を持つ。`μ`は`±60`まで振って
    連分数・鏡像変換の分岐を通し、区間幅は`σ`の1/100以上に限る（未満は
    `UncensoredIntervalTooNarrow`）。上側・下側の裾が別の分岐を通るので、`(Pa,Pb)`・`(A,B)`の
    入れ替えの誤りが出る。
  - クランプ領域（`|zeta|>U_CLAMP≈8.13`）のHessianの重みの符号は、`fit()`を通す生成器では収束点の
    `|z|`が届かないため検出できない。Probit（`hessian_weight_is_non_negative_at_extreme_params`）・
    Tobit（`censored_hessian_weight_is_non_negative_at_extreme_params`）は`fit()`を通さず、0行目の
    説明変数を0にして`|β₀|`を大きく取り、クランプ領域の誤分類（打ち切り）観測を毎ケース作って
    Hessianを直接評価する。符号に加えて、クランプ境界での閉形式（0行目の重み・`h_beta_s`/`h_ss`）と
    `hessian()`の組み立て（寄与の和）も照合する（符号だけだと`|w|`で隠す変更や`h_ss`の誤りを
    見逃す）。Tobitの符号の性質は`β`ブロックだけ（`(β,logσ)`全体は大域凹でない）。
  - バグ注入で生成される`engine/proptest-regressions/`のシードはコミットしない。

## 4. 未実装・未対応

- **大標本Newtonの回帰テストは性能計測のガードだけ**: 実際のTobitの経路を大標本で通す自動チェックは
  `performance/compare_tobit.py`の`n_sweep_engine_only`と`max_n_iter`（`docs/performance/tobit.md`）。
  大きい`n`のデータを凍結したフィクスチャでのpytestと`AER::tobit`のクロスチェックは、scipyの数値微分
  MLEとの照合（`n=200,000 seed=1`で対数尤度の相対誤差`2.6e-13`、`n=1,000,000 seed=42`で対数尤度
  `2.6e-13`・`σ`で`6e-9`）で正しさを確認済みのため、追加していない。
- `predict()`のout-of-sample対応は実装済み（3.6参照）。`censoring_fit_check()`の
  out-of-sample対応は引き続き未実装。
- `augment()`は実装済み（3.6参照）。
- `start_params`（ユーザー指定初期値）。
- **尤度比検定（LR statistic/p-value）**: v1では`llnull`のためのintercept-only再最適化を避けて
  Wald検定を採用した。実装コストは`TobitInput`を`k=1`（切片のみ）で構築し既存のNewton/BFGS/L-BFGS
  基盤にそのまま渡せるため軽微で、計量経済学の実務で好まれる場面もあるため将来拡張候補。
- `dist`（誤差分布）は**Gaussian固定**。`survival::survreg`が選べるlogistic/extreme value等は対象外。
- `censoring_fit_check`の許容誤差付き打ち切り判定（現状は浮動小数点完全一致）。実データで丸め誤差に
  よる誤分類が問題になった時点で検討する。
- **「有限だが統計的に無意味なほど巨大な`β̂`」の検知**（打ち切りの有無の分離は
  `CensoringSeparationDetected`で厳密に検出するので、残るのは分離以外の原因。3.2節）:
  標準化ノルムとは別の指標（Hessianの条件数、SEの発散、`σ̂/σ_y`比の下限等）は未着手。実データで
  問題が顕在化した時点で再検討する。
- **`censored_contribution`のHessian項がクランプ済み`λ`と生の`zeta`を混在させるバグは
  対応済み（2026-09-13、Probitのレビュー中に発見した同型のバグ）**: `A(u)=λ(u+λ)`・
  `C(u)=uA(u)-λ(u)`（モジュール冒頭の数式表）の計算で、以前は`λ`（`clamped_pdf_cdf`で
  クランプ済みの引数から計算）と生の（非クランプの）`zeta`を混在させていた。`|zeta|>U_CLAMP`
  かつ打ち切り境界から大きく外れた観測で`A(u)`（`h_beta_coef`）が負になりうる（`A(u)>0`という
  恒等式が数値的に破れる）ことを確認し、`zeta`を`λ`と同じクランプ済み引数から再構成する
  よう修正した（`zeta_for_hessian = zeta.clamp(-U_CLAMP, U_CLAMP)`）。この修正により、
  境界レジーム（軽度の準完全分離＋ごく小さいノイズ、「中間レジーム」）で
  以前は`NonConvergence`になっていたケースが正しく収束するようになったことを実測で確認した
  （`tests/nonlinear/test_tobit_validation.py`の`test_quasi_separation_tiny_noise_converges_to_true_values`
  参照）。`score_s`（勾配）は今回のスコープ外（`U_CLAMP`領域でのcost/gradientの数学的非整合は
  別の既知の課題、[`probit-spec.md`](./probit-spec.md)4章参照）のため変更していない。
- **`wald_chi2_test`とOLSの`wald_f_test`の共有**: 部分行列抽出→対称化→悪条件検出→Cholesky→
  二次形式は`shared::wald::wald_quadratic_form`に一本化し、検定分布（カイ二乗 vs F）だけを分ける。
  以前はTobit・IVが対称化の無い自前版を持っていたが、傾き係数が準共線のとき非対称の丸め誤差が
  条件数倍に増幅されるため共有版へ寄せた（`iv-spec.md`3.1節）。
