# Probit 仕様書

Probit（二項プロビット回帰、最尤推定）の確定済み仕様。`engine/src/nonlinear/probit.rs`（ファサード）と`probit/`（入力・数式・目的関数・`ProbitFitted`・`fit`。共通基盤は
`engine/src/nonlinear/common.rs`）・`engine_pybind/src/nonlinear/probit.rs`・
`python_package/econometricsmodels/nonlinear/probit.py`として実装済み。Logitと共通基盤・API面を
共有する設計のため、共通する式・理由は[`logit-spec.md`](./logit-spec.md)を参照し、本ドキュメントでは
Probit固有の差分のみを記載する。

## 1. API引数

3層構成: `Probit(data, y, x, options=options).fit() -> ProbitResults` → `fit_probit(...) -> ProbitResult` →
`ProbitEstimator::fit`。`ProbitOptions`は`LogitOptions`とフィールド単位で完全に同一（型・デフォルト値
とも[`logit-spec.md`](./logit-spec.md)1章の表を参照）。

- `y`の値域検証（`{0.0, 1.0}`の完全一致）・`n<=k`/`k==0`の検証・`"const"`列衝突検証はLogitと同じ
  （共有インフラ、`nonlinear::common::validate_binary_y`等）。

## 2. 結果構造体

`ProbitResult`はフィールド構成が`LogitResult`と同一（`params`/`std_errors`/`test_stats`/.../`cov_type`/`solver`）。
`df_model=k-1`固定・`log_likelihood_null`の非入れ子性等、[`logit-spec.md`](./logit-spec.md)2章の設計
判断をそのまま踏襲する。

## 3. 内部実装の計算仕様

### 3.1 尤度・スコア・Hessian

`z_i=x_i'θ`、`Φ`・`φ`を標準正規分布のCDF・PDFとする。`q_i=2y_i-1∈{-1,+1}`とおくと対数尤度は
`ℓ_i(θ) = log Φ(q_i z_i)`という同値な形に書ける。一般化残差（逆ミルズ比に相当）
`λ_i = q_i φ(q_i z_i)/Φ(q_i z_i)`を使うと:

- スコア: `∂ℓ/∂θ = X'λ`。Hessian: `∂²ℓ/∂θ∂θ' = -X'WX`（`W=diag(λᵢ(λᵢ+zᵢ))`）。`λᵢ(λᵢ+zᵢ)>0`が
  常に成り立つ（対数尤度が大域的に凹であることの根拠）。

符号規約はLogitと同じ（`CostFunction::cost=-ℓ(θ)`、`scores()`は符号反転しない生のスコア）。

**数値安定化（`U_CLAMP`、Logitとの重要な違い）**: `λ_i=φ(u)/Φ(u)`（`u=q_i z_i`）は`|u|≳39`で`φ`・`Φ`
がともに0にアンダーフローし`0.0/0.0`のNaNになる。Logitの`logistic`/`softplus`にはこのリスクが無い
（有限の`z`ではどれだけ極端でもNaNを産まない）ため、Probit固有の対策が必要になった。R
（`stats::binomial(link="probit")`）の方式を採用し、`u`を`φ`/`Φ`評価前に
`[-U_CLAMP, U_CLAMP]`（`U_CLAMP=8.125_890_664_701_908 = -Φ⁻¹(f64::EPSILON)`、コンパイル時定数）に
クランプする単一の関所`clamped_pdf_cdf`を実装し、`cost`/`gradient`/`hessian`/`scores`すべてに
一貫して適用する（statsmodelsは`score`/`loglike`のみクリップし`hessian`は非対称にクリップしていない
既知の実装ギャップがあるが、本実装はこの非対称性を避ける）。

### 3.2 最適化・収束判定

`LogitEstimator::fit`と同じ設計（標準化空間での最適化、`solver`に関わらず収束点のHessianを解析的に
評価、収束後の完全分離・準完全分離の検出`nonlinear::separation`を共有）。近似解析解
（切片のみモデル、`Φ(θ̂)=ȳ`すなわち`θ̂=Φ⁻¹(ȳ)`）で検証している。

初期値（warm start）・設計行列のランクチェックもLogitと共通（[`logit-spec.md`](./logit-spec.md)
3.2節）。`solver`に依らず最適化前に標準化空間の設計行列を列ピボットQRしてランク落ちを
`SingularDesignMatrix`で弾き、そのLPM最小二乗解にprobitのIRLS 1ステップ相当のスケール補正を施す
（`w = φ(Φ⁻¹(p̄))`、`η₀ = Φ⁻¹(p̄)`）。切片のみモデルではこの初期値がそのまま厳密な近似解析解
`Φ⁻¹(ȳ)`になる。従来のゼロベクトル初期値から変更（収束先・クロスチェック数値は不変）。

収束判定`tol`の既定値`1e-6`は、Logitと同じ結論（通常データでは高精度に一致、`near_separation`
境界ケースのみ`tol=1e-6`だと相対誤差最大4.4e-8とわずかに超過し`tol=1e-8`で解消。既定値は変更しない）
に至った。`near_separation`の較正値はリンク関数ごとに異なる（`Φ`は`Λ`より裾が薄く同じベータ値でも
速く飽和するため、Logitの`beta1=20`ではなく`beta1=10`を採用）。

`tol`の意味論（`newton`は総和勾配に対する絶対閾値、`bfgs`/`lbfgs`は観測数`n`で正規化した
「観測あたり平均勾配」基準、既定値は`newton`が`1e-6`・`bfgs`/`lbfgs`が`1e-8`で
実装済み）は`run_solver`共通の性質で、Probitも同様に該当する。詳細・実測値・小標本での
精度検証テストへの影響は[`logit-spec.md`](./logit-spec.md)3.2節を参照。

`bfgs`/`lbfgs`のline searchの評価回数バジェット（`BudgetedProblem`）も`run_solver`
共通で、Probitも同様に保護される。詳細は[`logit-spec.md`](./logit-spec.md)3.2節を参照。

### 3.3 標準誤差

`CovType`（`Classical`/`Opg`/`Hc0`/`Hc1`/`Cluster`）・計算式・エラー型（`SingularDesignMatrix`
＝最適化前のランクチェック／`SingularHessian`/`SingularOpgMatrix`/`MissingClusterColumn`/
`InsufficientClusters`/`InsufficientClustersForInference`＝クラスター数`G <= 傾き係数の数q`）は
[`logit-spec.md`](./logit-spec.md)
3.3節と共通（`opg_cov_params`/`sandwich_cov_params`/`cluster_cov_params`を共有インフラとしてそのまま
再利用、Probit固有の新規計算は無い）。

**切片のみモデルの閉じた形（Fisher情報量）**: MLEの一階条件`Σᵢλᵢ=0`を使うと、収束点での観測情報行列は
`H(θ̂) = Σᵢλᵢ² = n・φ(θ̂)²/(ȳ(1-ȳ))`に単純化でき、`Var(θ̂) = ȳ(1-ȳ)/(n・φ(θ̂)²)`という解析解を持つ
（テストでこの式を独立に検算している）。

### 3.4 適合度統計量

`log_likelihood`はProbit固有（`Σᵢ log Φ(qᵢzᵢ)`、`clamped_pdf_cdf`経由で数値安定化）だが、
`log_likelihood_null`・`lr_statistic`・`lr_p_value`・`pseudo_r_squared`・`aic`/`bic`は
[`logit-spec.md`](./logit-spec.md)3.4節の共通実装（`goodness_of_fit`）をそのまま使う（切片のみモデルの
MLEが`Φ(θ̂)=ȳ`を満たすため、この計算がリンク関数に依存しないという性質はLogitと共通）。

### 3.5 限界効果

`dy/dx_j = φ(x_i'θ)θ_j`（Logitの`p(1-p)θ_j`とは異なる）。`w`の勾配は`φ'(z)=-zφ(z)`を使い
`s_m=-zφ(z)xₘ`と導出する。`at="overall"`/`"mean"`/`"median"`の代表点方式、デルタ法標準誤差、
`column_means`/`column_medians`/ヤコビアン計算・共通化（`nonlinear/common.rs`）は
[`logit-spec.md`](./logit-spec.md)3.5節と同一。`w=φ(z)`は`Φ`で割らない単独のPDF評価のため、`z`が
極端でも滑らかに0へ収束するのみで`U_CLAMP`によるクランプは不要（`cost`/`gradient`/`hessian`が使う
`λ=φ(u)/Φ(u)`とは異なり0除算のリスクが無い）。

### 3.6 predict() / augment() / pred_table()

`predict(new_data=None)`は`p_i=Φ(x_i'θ)`をそのまま計算する（Logitの`Λ`を`Φ`に置き換えたのみ、
out-of-sample対応も含めて設計は同一）。`pred_table`の計算本体はリンク関数を参照しないため
`common.rs`の共有関数をそのまま使う（[`logit-spec.md`](./logit-spec.md)3.6節参照）。`pred_table`は
in-sample限定のまま。`augment(new_data=None)`もLogitと完全に同一の設計（`"predicted_probability"`列）。予測・分類表の検証（Rクロスチェックとstatsmodels）もLogitと同じ（[`logit-spec.md`](./logit-spec.md)3.6節参照）。

### 3.7 engine_pybind: エラー変換

[`logit-spec.md`](./logit-spec.md)3.7節のマッピング表と同一（`MleError` → `PyErr`はLogit/Probit/Tobit
共通の`mle_error_to_pyerr`を使う）。

### 3.8 テスト

- 許容誤差はLogitと同じ基本方針（statsmodels主リファレンス`RTOL=1e-8`、Rクロスチェック
  `RTOL=2e-7`、`ATOL=1e-12`、実測最大~2.8e-8。切片なし（`baseline.no_intercept`）も同じ許容誤差で通る。クラスター数の境界`G = q + 1`（`baseline.cluster_g4`、q=3でG=4）も同じ許容誤差で通る。非既定の`confidence_level`（0.90、`baseline.confidence_level`）も同じ許容誤差で、係数と限界効果の信頼区間の両方を比べる。
  R側参照値の生成方針もLogitと同じ）。信頼区間（下限/上限が0に近い項目）・p値・`apple`を含め、
  全統計量・全ケースに同じ許容誤差を使う（`tests/support/common/_tolerances_nonlinear.py`の`probit_crosscheck`）。
  Rの`glm(probit)`は収束判定がデビアンスの変化量だけで、非正準リンクのFisher scoringは収束が線形のため
  係数が~1e-7ずれて止まりうる（`apple`で~6e-8、観測情報行列の手計算とロバストSEで~1e-6に増幅）。
  参照値は再fitを繰り返してこのずれを消しており、`apple`の実測最大はp値を除いて~2e-9（p値込みで~2.7e-8）になった。裾のp値（`|ref|`が約5e-6未満）は`ATOL=1e-12`の下限で比較されるため、同じ係数のz値の厳密な比較で担保している。
  Wooldridge実データ（`mroz`）の
  クラスターロバストSE（`cluster="city"`、G=2）は`G<=q`でクラスターロバスト共分散が退化し
  `ValidationError`になるため成功パスのフィクスチャを持たず、許容誤差も設けない
  （`test_probit_validation.py`でエラーを確認）。実データのクラスターロバストSEは、Logitと同じ
  `apple`（州、`G=49`）が担う。`solver`の組み合わせは
  Logitと同じ方針（[`logit-spec.md`](./logit-spec.md)3.8節。`probit_reference.rtol_solver_vs_newton=2e-5`）。
- **`cov_type="hc1"`/`"opg"`の既知の欠落はLogitと同様**（statsmodelsのdiscrete modelでの非対応、
  対処もRを主リファレンスにする点まで同じ、[`logit-spec.md`](./logit-spec.md)3.8節参照）。
- **Rの`glm()`既定共分散が非正準リンクで「期待情報行列」を返す問題（重要）**: Rの`glm()`の
  `vcov()`（および`sandwich::vcovHC`/`vcovCL`が内部で使う`bread.glm()`）はIRLS（Fisher scoring）の
  作業重みに基づく**期待情報行列**を計算する。Logit（binomial族の正準リンク）では期待情報行列と
  観測情報行列（真の対数尤度のHessian）が理論上一致するためこの違いは表面化しないが、Probit
  （非正準リンク）では一致せず、`classical`で最大約2-3%・`hc0`/`hc1`で最大約8%の乖離が生じる。
  本実装・statsmodelsはいずれも観測情報行列を使うため、Rクロスチェックは`glm()`の既定`vcov()`を
  そのまま使わず、本実装と同じ解析式（`W=diag(λᵢ(λᵢ+zᵢ))`）で観測情報行列を明示的に計算し
  （`numDeriv`による数値微分Hessianとの一致で検証済み）、`sandwich(bread.=...)`に渡す方式を採る。
- 合成データセット生成は`generate_binary_choice_dataset(scenario, link)`としてLogitと共有
  （`near_separation`のみリンク関数ごとに`beta1`の較正値が異なる、3.2節参照）。実データは
  Logitと同じ`mroz`。

## 4. 未実装・未対応

- `predict()`のout-of-sample対応は実装済み（Logitと同じ、[`logit-spec.md`](./logit-spec.md)4章）。
  `pred_table()`のout-of-sample対応は引き続き未実装。
- `augment()`は実装済み（Logitと同じ、3.6参照）。
- `start_params`（ユーザー指定初期値）
- **`U_CLAMP`とNewton法（line searchなし）の相互作用は対応済み（2026-09-13）**:
  `ProbitProblem::hessian`が使うHessianの重み`w=λᵢ(λᵢ+zᵢ)`は、
  以前は`λᵢ`（`clamped_pdf_cdf`でクランプ済みの引数から計算）と生の（非クランプの）
  `zᵢ`を混在させていた。この非対称性により、`|z|>U_CLAMP`かつ誤分類（`qᵢzᵢ`が
  大きく負）の観測で`w`が**負**になりうる（`λᵢ(λᵢ+zᵢ)>0`という大域凹性の前提が
  数値的に破れる）ことを調査時（2026-09-12）に数値実験で確認していた。
  修正として、`hessian_weight`が`zᵢ`を`λᵢ`と同じクランプ済み
  引数から`z̃ᵢ = qᵢ·clamp(qᵢzᵢ, -U_CLAMP, U_CLAMP)`として再構成し、`hessian`は
  この`z̃ᵢ`を使うように変更した。修正前は既存の境界値テストのデータ（切片のみ、
  `z=1000`、`y=[1,0]`）で`h[0][0]≈-8177`（負）だったが、修正後は`h[0][0]≈0.986`
  （正）になることを確認し、回帰テスト
  （`hessian_weight_is_non_negative_even_when_misclassified_observation_exceeds_
  u_clamp`）として固定した。通常データ（`|z|`が`U_CLAMP`未満の領域）では`z̃ᵢ=zᵢ`
  のため挙動は不変（既存の数値照合フィクスチャは全て非リグレッションでパス）。
- **`U_CLAMP`領域での`cost()`/`gradient()`の数学的非整合とBFGS/L-BFGSのline searchへの影響は
  実測で検証済み（実害なし、2026-09-13）**: クランプ領域では`cost()`は`θ`に対して定数
  （微分ゼロ）のはずだが、`gradient()`はクランプ後の`λᵢ`（有限だが非ゼロ）を返すため真の
  微分と一致しない。この非整合を解消する「修正」（クランプ領域で`gradient`もゼロにする）は、
  完全分離に近いデータで勾配ノルム基準の収束判定を誤検知させる別のバグを誘発しうるため、
  あえて行わない設計上の判断（意図的に維持）。
  - **実測内容**: (1) ほぼ完全分離のデータ（rare event、初期値の時点で`max|u|≈2868`）
    ではnewton/bfgs/lbfgsいずれもクラッシュ・NaN・不当な`ComputationError`なしで
    `NonConvergence`という妥当な結果に落ち着いた。(2) 真の有限MLEが存在するnear
    separationデータ（`beta1=10`、収束点近傍で`max|u|≈36〜185`）では3手法とも収束し、
    パラメータ推定値が相互に5桁程度で一致した。(3) さらに厳しい設定（`beta1=50`、
    ウォームスタートを使わないコールドスタート`[0,0]`からのbfgs/lbfgs、line search中に
    `max|u|≈566`まで到達）でも3手法は相互に3〜4桁で一致する結果に収束した。line search
    が受理可能なステップを見つけられない・不適切なステップを受理するという理論上の懸念は、
    試した範囲では一度も顕在化しなかった。
  - **回帰テスト**:
    `fit_bfgs_and_lbfgs_match_newton_despite_deep_u_clamp_excursions_in_near_separation_data`
    （near separationデータでbfgs/lbfgsがnewtonと一致し続けることを固定）。
- **分離検出はLogitと同じ仕組み（`nonlinear::separation`、[`logit-spec.md`](./logit-spec.md)3.2節）**:
  収束後に線形計画で完全分離・準完全分離を厳密に判定する。閾値を持たず、リンク関数に依らない
  （`zᵢ=(2yᵢ-1)xᵢ`の符号条件のみ）。旧方式（標準化パラメータのL2ノルムが閾値`100`を超えたら
  収束を取り消す）はProbitでも廃止した。Probitは同じ分離でもノルムが小さく（`n=5`で中央値約9）、
  `n=5`（`n=k+1`）で分離した500件中467件が`converged=True`のまま返り、強い多重共線性では
  有限のMLEが存在する`20`件中`8`件を誤って棄却していた。
  - **回帰テスト**: `fit_returns_separation_detected_error_for_separated_data`
    （`beta1=50`で3手法とも`SeparationDetected`を返すことを固定）・
    `fit_returns_unconverged_result_for_separated_data_without_raising`・
    `fit_converges_normally_for_mild_near_separation_data_across_all_methods`
    （`beta1=20`で3手法とも誤検知なく正常収束することを固定）。Python側は
    `tests/nonlinear/test_probit_validation.py`の`test_separation_*`・
    `test_small_sample_separation_is_not_reported_as_success`・
    `test_strongly_collinear_regressors_are_not_rejected_as_separation`。
