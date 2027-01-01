---
paths:
  - engine/src/shared/gmm*.rs
  - engine/src/iv/gmm.rs
  - engine/src/iv/gmm/**/*
  - engine/src/panel/fe_iv/gmm.rs
  - engine/src/panel/fe_iv/gmm/**/*
  - engine/src/iv/two_sls/overid.rs
  - engine/src/panel/common/moment_cov.rs
  - engine/src/panel/fe_iv/two_sls/overid.rs
---

# GMMの核（IVのGMM・FE-GMM共通）

このファイルは上の`paths`に一致するファイルを読み書きするときだけ自動ロードされる。IVのGMM（`engine/src/iv/gmm`）とFE-GMM（`engine/src/panel/fe_iv/gmm`）、2SLSの過剰識別検定（`iv/two_sls/overid.rs`・`panel/fe_iv/two_sls/overid.rs`。再推定の核は`shared/gmm_overid.rs`）が、`engine/src/shared/`の点推定の反復（`gmm_iteration.rs`）・重み行列（`gmm_weight.rs`）・白色化した座標の解（`gmm.rs`）・C統計量の核（`gmm_c_statistic.rs`）を共有するので、系統のネストCLAUDE.mdではなくここに置く。設計の背景は`docs/spec/iv-spec.md`3.1節・3.3節・3.9節（白色化は`docs/spec/orthogonal-coordinates.md`4.2節、FE-GMMとの違いは`docs/spec/fe-iv-spec.md`3.5節）が正本。

## 点推定・重み・共分散

- **方式は`GmmType`のenum（`OneStep`/`TwoStep{weight}`/`Iterated{weight,max_iter,tol}`/`Cue{weight,max_iter,tol}`）で選び、回数の整数に戻さない。`OneStep`・`TwoStep`・`Iterated`を`gmm_iterate`の1つのループで扱い、方式ごとにアルゴリズムを分岐させない（`Cue`は2段階までをそのループで回し、その解を開始点に`shared/gmm_cue.rs`が最小化する別のアルゴリズム）**: 整数だと「2が2段階GMM」を知らないと読めず、矛盾した組み合わせ（1段階に反復設定・`weight_type`）を型で防げない。`OneStep`は`weight_type`を持たず検証もしない（`TwoStep`の`validate_weight_type`と本体の`match`の二重チェックは意図的）。詳細: `docs/spec/iv-spec.md`3.3節。
- **収束判定は係数ごとの`max(rtol·|前回値|, atol)`で全係数が満たして収束（ベクトルノルムの比にしない）。`atol`は`min(gmm_tol, GMM_CONVERGENCE_ATOL)`（上限`1e-8`。既定の`gmm_tol=1e-6`では`1e-8`）。`Iterated`の`max_iter`は初回推定を含めて数え3以上（`InvalidGmmMaxIter`）。`OneStep`/`TwoStep`は収束判定を持たず常に`converged=true`、`n_iter`は1・2**: 1つでも収束していない係数を見逃さない。未収束は`raise_on_non_convergence`でMLEと同じ意味論。回帰ガード: `gmm/fit/tests/iteration.rs`の`fit_treats_two_step_as_always_converged`。詳細: `docs/spec/iv-spec.md`3.3節。
- **重み行列`S`（`shared/gmm_weight.rs`）にはHC1・クラスターの小標本補正を入れない**: `β̂`は`S`の正のスカラー倍で変わらない。HC2/HC3のレバレッジ補正は成分ごとに違うので、`gmm_weight_type`にHC2/HC3相当は無い。回帰ガード: `gmm/fit/tests/iteration.rs`の`gmm_point_estimate_is_invariant_to_positive_scaling_of_s`。詳細: `docs/spec/iv-spec.md`3.1節。
- **GMMの係数・共分散・全体Wald・Hansen Jは白色化した操作変数の直交座標（`shared/gmm.rs`の`WhitenedInstruments`・`GmmSolution`）で求め、`X'ZS⁻¹Z'X`も`B⁻¹`も作らない。ロバスト・クラスター・BartlettのHACの`S`は条件数が`WEIGHT_CHOLESKY_MAX_CONDITION`を超えたら`S = A'A`の`A`のQRにし、`S`を明示的に作らない。`A`の形に書けないParzen・QSのHACは、`Z`の直交基底`Q`のスコアから`S_q`を作って白色化する（`S_q`の条件数は`Z`の条件数を含まない）。`Ω̂`は`Z`ではなく`Z̃`から組んで`Ω̃`を直接得る**: どれも条件数が2乗になり、近共線な`Z`で精度を失った。ガードは`Ĝ`が`GMM_BREAD`、`Z`と重みが`GMM_WEIGHT`。回帰ガード: `tests/cross_method/test_near_collinear_exact.py`。詳細: `docs/spec/orthogonal-coordinates.md`4.2節。
- **SEのサンドイッチは常に一般形`B⁻¹(X'ZWΩ̂WZ'X)B⁻¹`（`W`は点推定に使った重み）で、効率的GMMの特殊ケースでも`B⁻¹`だけに簡略化しない**: `gmm_weight_type`と`cov_type`は独立な選択。`OneStep`の`S_used`のスケールはサンドイッチ全体のスケール不変性で相殺する。回帰ガード: `gmm/sandwich/tests/reference.rs`の`fit_computes_hc1_std_errors_matching_manual_formula_with_one_step_gmm`。詳細: `docs/spec/iv-spec.md`3.1節。
- **GMMの`cov_type=Classical`は残差を中心化して`σ̂²`を作る（HC0-3・HAC・クラスターの`Ω̂`は中心化しない）。`gmm_weight_type≠Classical`のケースを独立に（実装の式を複製しないオラクルで）検証する**: GMMの一次条件は一般に`ē=0`を保証しない。linearmodelsと同じ。詳細: `docs/spec/iv-spec.md`3.1節。
- **HC1・クラスターの小標本補正の分母は構造パラメータの数`k`で、操作変数の数`l`にしない。2SLSの式を「`X̂`→`Z`、`k`→`l`」と機械的に置き換えない**: レバレッジ`z_i'(Z'Z)⁻¹z_i`は`Z`への置換が妥当だが、補正が表す消費した自由度は`k`次元の`β̂`のもの。新しい手法でも、各除算・各逆行列が実際にどの次元に依存するかを個別に確かめる（`gmm_hc_omega`/`gmm_cluster_omega`のdocコメント）。詳細: `docs/spec/iv-spec.md`3.1節。 これはIVの規則で、FE-GMMの`Ω̂`（`panel/common/moment_cov.rs`）は`panel_cov_params`の補正に従う（HC1は`n/df_resid`、`df_resid = n − k − neffects`。クラスターは`K`）。

## CUE（`shared/gmm_cue.rs`）

- **目的関数`J(β) = m'S(β)⁻¹m`は`β`ごとの白色化した座標`Z̃`で評価し`S⁻¹`を作らない。勾配の`∂S`の項は`moment_covariance_derivative_products`（Windmeijerと共有）を使い、書き直さない。`Classical`は`S = σ̂²(β)Z'Z`の閉形式の勾配（そのヘルパーの対象外）。最適化の変数は`u = R(β − β̂₂)`（`R'R = Ĝ'Ĝ`、2段階GMMの`Ĝ`）にする**: `J`のHessianが`2I`に近くなり、係数の単位・`n`・相関の高い列に左右されず少ない反復で収束する（標準誤差で割るだけの対角のスケーリングでは、`card`の`exper`・`expersq`で100反復では収束しなかった）。回帰ガード: `shared/gmm_cue.rs`の`analytic_gradient_matches_finite_differences_for_every_weight_type`。
- **収束は、Newtonステップの長さ（`‖R⁻ᵀ∇_βJ‖₂/2 ≤ tol`。最適点までの距離を標準誤差の単位で測った値）で判定し、反復の上限で止まった実行と`Err`で終わった実行は収束としない。係数の変化は判定に使わない。目的関数が最適点の近くで平坦なので、ステップ幅の判定は手前で満たされる。argminのL-BFGSは状態の`prev_param`が常に`None`で（`take_param`の後の`param`で入れ替わる）、以前の係数の判定は一度も働いていなかった。反復回数をobserverで数えるときは`get_iter() + 1`（observerは反復番号を進める前に呼ばれる）。勾配を`β`の大きさで重みづけする判定は、`β`の尺度が大きいと`J`の丸め誤差で届かない精度を要求して止まらなくなる**。argminが勾配がまだ大きいうちに止まったときは、最良の点から履歴を捨てて再開する（`MAX_RESTARTS`）。argminの直線探索（`MoreThuenteLineSearch`）は非有限のコストを棄却せず`Err`で失敗する（`nonlinear/common/optimizer/line_search.rs`）が、argminのL-BFGSはこれを`Ok`（`SolverExit`）にして終了する。試行点の`S(β)`の特異もこの経路で、失敗そのものは未収束の理由にせず、評価した中で`J`が最小の点をステップ長で判定する（開始点での失敗だけが通常のエラー）。丁度識別（`l == k`）は最適化せず2段階GMM（2SLS）の解を`n_iter=2`・収束で返す。回帰ガード: `shared/gmm_cue.rs`の`iteration_counter_counts_every_iteration_that_argmin_ran`・`cue_is_not_converged_at_the_iteration_limit_even_if_the_gradient_condition_holds`。
- **FE-GMMの`FeGmmType::Cue`も同じ核を、within変換後の行列で呼ぶ（`to_gmm_type`が`GmmType::Cue`に写すだけで、`fit.rs`に分岐は無い）。吸収した効果の補正`s_scale`は最適化に入れず、Hansen J・C統計量に事後に掛ける**: `S`の正のスカラー倍は`J(β)`を`1/s_scale`倍にするだけで`β̂`を変えず、収束判定（`J`の勾配）は未補正の`J`で行う。C統計量の`J_c`の上限（`β̂_e`での制約付き目的関数の値）にも`s_scale`を掛ける。回帰ガード: `panel/fe_iv/gmm/fit/tests/cue.rs`の`cue_c_statistic_is_non_negative_and_ties_to_the_fit`。詳細: `docs/spec/fe-iv-spec.md`3.5節。
- **C統計量のCUE版（`CStatisticSettings.cue`）は`J_e`・`J_c`を`Z_full`・`Z_c`でのCUEの最小値にする。`S_c(β)`は`S_e(β)`の部分行列（`Z_c`で`S`を作れば同じ）なので全ての`β`で`J_e ≥ J_c`**。最小化が収束しないときは`CStatisticUndefined`（収束しない`J`は上に外れ、差が意味を持たない）。2段階GMMのC統計量とは別の関数ではなく同じ核の分岐。

## Windmeijer補正（`shared/gmm_windmeijer.rs`）

- **`∂S/∂β_j`（l×l）を作らず、`D`に要る`(∂S/∂β_j)m̃`を行列ベクトル積で求める。補正は2段階目の白色化座標`Z̃`で組み、`S⁻¹`を作らない。`V_c`の小標本補正は`V_c`全体に掛ける**: l×lを`j`ごとに作ると`O(lags·n·l²)`。`D`は`S`のスケールに依らず`V₂`・`V₁`は`S`に比例するので、`S`に補正を掛けるのと同じ。適用できるのは`TwoStep`で重みが`Robust`・`Cluster`・`Hac`、`cov_type`が対応するものだけで、不適合はengineでは`INTERNAL_ERROR`（利用者向けの検証は`engine_pybind`）。FE-GMMは同じ核をwithin変換後の行列で呼び、小標本補正は`Ω̂`と同じ係数（`panel_moment_factor`）を使う（`n−k`にすると丸識別で補正なしと食い違う）。回帰ガード: `shared/gmm_windmeijer.rs`の有限差分のオラクルと`gmm/fit/tests/windmeijer.rs`の丁度識別。詳細: `docs/spec/iv-spec.md`3.3.1節。

## C統計量

- **C統計量（核は`shared/gmm_c_statistic.rs`）の`J_c`の重みは`S_e`の部分行列の逆行列`S_c⁻¹`にし、`S_e⁻¹`の部分行列にしない。`J_c`の点推定も`Z_c`で推定し直す**: 共通の`S`から作るので`C = J_e − J_c ≥ 0`になる（`S_e⁻¹`の部分行列だと負になりうる）。`gmm_type`が`cue`でなければ常に2段階で重みの種類だけを引き継ぎ（`cue`のときだけ上の「CUE」の節の最小値）、クラスターは`G < l_full`（CUE版は`G <= l_full`。`J_e`が係数に依らず`G`になる）で未定義、`validate_weight_type`は呼ばない（文面が`gmm_weight_type`のもの）。詳細: `docs/spec/iv-spec.md`3.9節。
