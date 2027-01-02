# engine/src/nonlinear/ 実装ノート（Logit/Probit/Tobit/順序モデル/多項ロジット/Heckman）

このファイルは `engine/src/nonlinear/` 配下のファイルを読み書きするときだけ自動ロードされる。設計の背景・数式・実測は `docs/spec/nonlinear-common.md`（最適化・収束・標準化・メモリ）/ `docs/spec/logit-spec.md`（分離検出）/ `docs/spec/probit-spec.md` / `docs/spec/tobit-spec.md` / `docs/spec/orthogonal-coordinates.md`（順序モデルは`docs/spec/nonlinear-common.md`11章と`ordered-logit-spec.md`・`ordered-probit-spec.md`、Heckmanは`docs/spec/heckman-spec.md`）が正本。ソルバー・Tobitだけに関わる罠はサブディレクトリの`CLAUDE.md`に、分離検出の罠は`.claude/rules/engine-separation.md`に分けてある（下の「サブディレクトリのノート」）。

## ファイル構成

`logit.rs`・`probit.rs`・`tobit.rs`・`ordered_logit.rs`・`ordered_probit.rs`・`multinomial_logit.rs`・`heckman.rs`は外から見える面（構造体・getter・`fit`の契約と委譲・再エクスポート）だけを持つファサードで、ロジックは同名のディレクトリ（`logit/`等）の子モジュールにある（入力・数式・目的関数・`*Fitted`・`fit`の本体）。`separation.rs`は分離検出の入口（`verify_*`とそのテスト）を持つ。共有部品の`common.rs`は再エクスポートだけで、中身は`common/`（`error`・`validation`・`options`・`goodness_of_fit`・`marginal_effects`・`predict`・`normal`・`numerics`・`optimizer`・`initial`・`standardize`・`cov`・`ordered`）に置く。ソルバーと line search は`common/optimizer/`にある。順序ロジット・順序プロビットは、入力・`*Fitted`・`fit`の流れを手法ごとに持ち（Logit/Probitと同じ形）、リンク非依存の数式の核（区間の確率の対数空間の骨格・負の対数尤度・勾配・Hessian・スコア）だけを`common/ordered/`でリンクのトレイト`OrderedLink`に対して共有する。テストはロジックと同じファイルの`mod tests`にあり（`fit`を通すテストと、テストが大きいファイルは`<ファイル名>/tests/`にテーマ別で置く）、複数ファイルのテストが使うフィクスチャは各ディレクトリの`test_support.rs`（`common/test_support.rs`はLogit・Probit・順序モデルのテストも使うので`pub(crate)`）。

## サブディレクトリのノート

次のファイルは、そのディレクトリ配下のファイルを読み書きするときに、このファイルと一緒に自動ロードされる。ファサード（`common.rs`・`common/optimizer.rs`・`tobit.rs`）を読むだけではロードされないので、ファサードだけを変えるときや、トピックをまたぐ変更では該当ファイルを明示的に読む。

- `common/CLAUDE.md`: 標準化（`standardize`・`ordered/scale`）と順序モデルのリンク。
- `common/optimizer/CLAUDE.md`: ソルバー（`solver`・`newton`・`bfgs`・`lbfgs`・`line_search`。初期化・停止・副次収束・返却点・line searchの評価回数）。
- `tobit/CLAUDE.md`: Tobitの`y`のスケーリング・`Q`の座標・裾の数値（`expected_uncensored`・`W`の桁落ち）・property-basedテスト。
- `.claude/rules/engine-separation.md`（`separation.rs`・`separation/`と`engine/src/shared/linear_program.rs`を読むとロードされる）: 分離検出（LPによる判定・`DenseSimplex`の数値の工夫・LPの行の作り方）。

## `*Estimator`と`*Fitted`（予測・限界効果に必要な最小の状態）

- **`predict`・`predict_new_data`・`pred_table`・`marginal_effects`・`censoring_fit_check`の実装は`*Fitted`に置き、`*Estimator`は委譲するだけ。新しいMLE手法で`predict`等を持つときも同じ形にする**: `engine_pybind`の結果は`into_fitted()`だけを持ち、pickleの復元でも`*Fitted`を使う。標準誤差・適合度・収束情報は`*Estimator`だけが持つ。
- **`*Fitted`の構築経路は`fit`と`from_parts`の2つだけ。新しい復元の経路も`from_parts`を通す**: Tobitの打ち切り境界の検査（`TobitInput::validate_censoring_bounds`）は`from_columns`ではなく`fit()`と`from_parts`が行う。最適性と`params`・`cov_params`の有限性は検査しない（壊れたpickleだけが`CommonError::Internal`→`PICKLE_FORMAT_MISMATCH`に到達する）。詳細: `docs/spec/pickle-support.md`。

- **限界効果のデルタ法に元の尺度の`cov_params`を使わない。`*Fitted`の`cov_standardized`で標準化した座標の効果を求め、`per_original_unit`で戻す**: 元の尺度は切片の分散が平均の2乗で大きくなり、平均の大きい列で標準誤差が桁落ちする。回帰ガード: `tests/cross_method/test_large_offset.py`。詳細: `docs/spec/nonlinear-common.md`6章。

## 新しいMLE手法の`fit()`に必ず入れるもの

- **最初に`validate_mle_options`（`confidence_level`→`max_iter`→`tol`）を呼ぶ**
- **順序モデルの入力検査の順（整数→カテゴリ数→欠番→閾値名の衝突→説明変数の有無→観測数→クラスター数→定数列→ランク）を崩さない。分離検出のLPはランク検査を通った入力が前提**
- **順序モデルの`hc1`・`opg`・`cluster`は`n>`総パラメータ数（傾き＋閾値）を要求し（小標本補正の`k`も同じ）、観測数だけの検査は`n<=k`（傾きの数）。`classical`・`hc0`は`n<=k+K-1`でも有限のMLEがあれば推定する。クラスター数の条件の`q`は傾きの数。`df_model`は傾きの数で、AIC・BIC・`df_resid`は総パラメータ数（`goodness_of_fit_with_df_model`・`log_likelihood_null_from_counts`）**: 詳細: `docs/spec/nonlinear-common.md`11.6節。
- **各手法の`fit()`冒頭（`run_solver`ではなく）で`crate::shared::parallelism::ensure_serial()`を呼ぶ**: faerの暗黙の全コア並列は遅く不安定になる。回帰ガード: `logit/fit/tests/basic.rs`の`fit_pins_faer_global_parallelism_to_seq`。詳細: `.claude/rules/rust-style.md`「パフォーマンス」。
- **切片ありの定数の`y`は、`y`の形の検査の後で`validate_outcome_not_constant`により最適化の前に`OutcomeConstant`（`ValidationError`）にする**: 弾かないとLogit/Probitは`SeparationDetected`、Tobitは`σ→0`の`NonConvergence`になり原因が分からない。Logit/Probitは`validate_fit_preconditions`の末尾、Tobitは`validate_has_uncensored_observations`の後（`NoUncensoredObservations`が先）。切片なしは対象外。詳細: `docs/spec/error-handling.md`5.4章。
- **標準化の後・`run_solver`の前に`ols_based_initial_params`（Tobitは`DesignCoordinates::new`、順序モデルは暗黙の切片を加えた`[1 | x̃]`を分解する`validate_full_rank_with_cutpoints`）を通し、ランク落ちを`SingularDesignMatrix`で弾く**: solverごとに検出経路が分かれると、一部のsolverだけ見逃す。**共線な列の特定は標準化前の`x`で行う**（中心化した`x_std`ではダミーの罠や定数列が切片を含まない形に見え、他の手法と報告が食い違う）。QRは`x_std`をその場で壊すので、呼び出し側が元の`x`から標準化し直す。回帰ガード: `logit/fit/tests/validation.rs`・`probit/fit/tests/validation.rs`の`fit_returns_singular_design_matrix_error_for_perfectly_collinear_design_matrix`、`common/initial.rs`の`ols_based_initial_params_reports_the_intercept_for_collinearity_hidden_by_centering`。詳細: `docs/spec/nonlinear-common.md`1.4節。
- **パラメータに実行可能領域がある手法（順序モデルの閾値の順序）は`run_solver_keeping_problem_in_region`に`FeasibleRegion`を渡し、`cost`は領域の外で`+∞`を返す。勾配・Hessian・スコアを領域の外で評価しない（順序モデルは`Err`を返す）**: argminのline searchは`+∞`の試行点で後退せず`Err`になり、試行点で勾配も評価するので、`bfgs`/`lbfgs`はステップ幅の上限で試行点を領域の中に限る。`newton`はLMラダーが`+∞`の候補を棄却し、コスト比較を省く経路では領域の外の候補を採らない。上限を外すと、閾値が開いた初期値から`bfgs`/`lbfgs`が失敗する。回帰ガード: `ordered_logit/fit/tests/convergence.rs`の`quasi_newton_line_search_is_kept_inside_the_feasible_region`、`common/optimizer/newton/tests/step.rs`の`regularized_newton_step_never_returns_a_raw_candidate_outside_the_region`、`common/optimizer/line_search.rs`の`feasible_region_max_step_*`・`bounded_line_search_*`。
- **順序モデルの定数の`y`は`validate_outcome_not_constant`ではなくカテゴリの数（`categories.len() == 1`）で判定する**: 相対閾値は、コードの絶対値が大きいと（例: `n=10^6`で`{1e10, 1e10+1, 1e10+2}`）3カテゴリ以上の`y`も定数とみなす。回帰ガード: `ordered_logit/fit/tests/basic.rs`の`large_codes_are_treated_as_categories`。詳細: `docs/spec/error-handling.md`5.4章。
- **`cost`（対数尤度の総和）は`compensated_sum`で書く（勾配・Hessianの和は素朴な加算でよい）**: Newtonの`BelowCostResolution`判定は評価誤差が約1 ULPであることが前提で、素朴な和（約100 ULP）だとLMラダーの空回りが再発する。回帰ガード: `compensated_sum_*`、`common/optimizer/newton/tests/stall.rs`の`run_solver_newton_skips_cost_comparison_below_cost_resolution`。詳細: `docs/spec/nonlinear-common.md`1.2節「コスト（対数尤度の総和）は補償和で計算する」。
- **スコアを使う`cov_type`は`run_solver_keeping_problem`が返す問題でスコアを評価し、最適化の前に`problem`を複製しない**: 複製は標準化した設計行列を含む`n·k`級。詳細: `docs/spec/nonlinear-common.md`1.5節。
- **分離検出の後で`output.require_near_maximum(converged, raise_on_non_convergence)`を呼び、`converged`を置き換える**: 呼ばないと、緩い`tol`で最尤解から遠い点が`converged=True`になる。分離検出より前に呼ぶと、分離のエラーが`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`に置き換わる。回帰ガード: `tests/cross_method/test_mle_loose_tol.py`（手法の一覧に新手法を足す）。詳細: `docs/spec/nonlinear-common.md`1.3節。
- **2値選択モデルは収束後に`separation::verify_no_separation`を1回呼ぶ（順序モデルは`verify_no_ordered_separation`、多項ロジットは`verify_no_multinomial_separation`。Tobitは最適化の**前**に`check_censoring_separation`）**: Tobitの打ち切りの有無の分離は非打ち切り観測の等式を含む別の錐なので、行は`separation/censored.rs`の`CensoredRows`を使う（エラーは`CensoringSeparationDetected`）。`σ→0`の退化は分離ではない: 非打ち切り観測ゼロは`NoUncensoredObservations`、非打ち切り観測を厳密に当てはめる係数があり打ち切り観測と矛盾しないものは最適化の前に`check_exact_fit_degeneracy`（`separation/exact_fit.rs`の`ExactFitRows`、尺度`t`を足した同次化のLP）で`LikelihoodUnbounded`。`raise_on_non_convergence=false`なら続行して`converged=false`（発散した点で共分散が作れないときは`LikelihoodUnbounded`に置き換える）。分離検出の罠は`.claude/rules/engine-separation.md`。
- **続行した後の失敗を分離・退化に置き換える・やり直しを止めるのは、検出した（`SeparationCheck::Detected`）ときだけ。判定が完了しなかった（`Incomplete`）ときは`converged=false`にし、失敗は`SEPARATION_CHECK_FAILED`にする**: 「分離が無いと確認できた」の`bool`で分岐すると、LPの失敗を分離と報告する。回帰ガード: `heckman/fit_mle/tests/convergence.rs`の`*incomplete_separation_check*`、`tobit/fit/tests/convergence.rs`の`covariance_failure_names_separation_or_degeneracy_only_when_detected`。
- **`φ`・`Φ`・生存関数・z検定のp値は`shared::normal`（`normal_pdf`・`normal_cdf`・`normal_sf`・`StandardNormal`）を通し、`statrs`の`Normal::cdf`・`sf`を使わない**: `statrs`の`erfc`は相対誤差が最大約`1e-10`。`inverse_cdf`は`statrs`のままでよい。テストで独立に再計算する`Φ`も`statrs`を参照にしない（`1e-12`の比較が合わない）。回帰ガード: `shared/normal.rs`のテスト（130桁の参照値）。詳細: `docs/spec/nonlinear-common.md`4章。

## Heckman（two-step）

- **2段目の列順は`[const, λ, xの傾き]`で、公開の係数の並び`[β, γ, β_λ]`と違う。2段目の行列から値を取り出すときは`ParamLayout`を通す**: 全体のWald検定は対象が末尾の列という前提（`shared::orthonormal`）なので、`λ`を傾きの前に置いている。`[X, λ]`に戻すと検定対象が`λ`を含む。回帰ガード: `heckman/fit/tests/reference.rs`の`unequal_numbers_of_regressors_match_the_references`。
- **`hc1`・`cluster`の小標本補正は、行列全体に1つの係数（`n`は全行数、`k`は両方の式の全パラメータ数）を掛ける。選択式のブロックが単独のProbitの`hc1`と違っても直さない**: 1つの推定系として多項ロジット等と揃える設計で、`hc0`は一致する。回帰ガード: `heckman/fit/tests/cov_type.rs`の`selection_block_relates_to_a_standalone_probit`。
- **限界効果などで`γ̂`の共分散が要るときは、`HeckmanFitted`の`cov_standardized`（`γ`を標準化した座標。元の尺度は`cov_params`）の`γ`のブロックを使う。`selection().cov_params()`や`ProbitFitted::marginal_effects`を使わない**: `selection`が持つのは`cov_type`に依らない観測情報行列の逆行列。回帰ガード: `heckman/fitted/tests/marginal_effects.rs`の`prob_selected_effects_match_a_standalone_probit_with_the_same_cov_type`。
- **1段目のProbitと2段目の最小二乗のエラーは、`MleError::in_stage`で`SELECTION_EQUATION`・`OUTCOME_EQUATION`を付ける**: 付けないと、どちらの式の列・観測数の問題か分からない。回帰ガード: `heckman/fit/tests/validation.rs`。
- **2段目と共分散の`Z`・`γ̂`・`V_γ`は、標準化した座標（`ProbitEstimator::into_fitted_and_standardized`）を使う。元の尺度の`selection.cov_params()`で2次形式を作らない**: 平均の大きい列があると桁落ちして、標準誤差がエラーなしで桁違いになる。回帰ガード: `heckman/fit/tests/cov_type.rs`の`a_large_mean_of_a_selection_regressor_does_not_lose_precision`。詳細: `docs/spec/heckman-spec.md`3章。

## Heckman（最尤推定）

- **収束の判定に、停止点のコストHessianの正定値も要る（どのsolverでも）**: 同時尤度は鞍点を持ち、勾配の判定だけだと`cov_type="opg"`が鞍点を推定値として返す。回帰ガード: `tests/nonlinear/test_heckman_validation.py`の`test_a_non_positive_definite_point_is_not_converged`（`test_a_saddle_point_is_not_returned_as_an_estimate`は`newton`のやり直しの分岐の確認で、この判定を外しても通る）。詳細: `docs/spec/heckman-spec.md`5章。
- **`newton`は生のステップを先に使い、内点の極大に着かないときだけ正定値にしたステップ（`run_solver_keeping_problem_avoiding_saddles`）でやり直す。最初から正定値にしたステップを使わない**: 解ける標本がかえって減る。回帰ガード: `heckman/fit_mle/tests/convergence.rs`の`a_fit_that_the_raw_step_does_not_finish_is_retried_with_positive_definite_steps`、`tests/nonlinear/test_heckman_api.py`の`test_newton_finds_the_maximum_that_the_raw_step_misses`、`common/optimizer/newton/tests/solver.rs`の`run_solver_avoiding_saddles_leaves_a_saddle_that_the_raw_step_converges_to`。詳細: 同上。

## Probit/TobitのHessianの重み

- **Probit/TobitのHessianの重みは、`λ`と`z`（`zeta`）を同じクランプ済みの引数から作る。新しい重み（期待情報等）を足すときも同じ**: 混在させると`|z|>U_CLAMP`の誤分類観測で重みが負になり、大域凹性が数値的に破れる。回帰ガード: `probit/problem.rs`の`hessian_weight_is_non_negative_even_when_misclassified_observation_exceeds_u_clamp`・`hessian_weight_is_non_negative_at_extreme_params`、Tobitの`censored_hessian_weight_is_non_negative_at_extreme_params`。詳細: `docs/spec/probit-spec.md`4章、`docs/spec/tobit-spec.md`4章。

## fit中のメモリ（ピークRSS）

- **Python側のピークRSSに効くのは、確保そのものをなくす変更と、mmapされる大きい行列の解放だけ。変更は`resource.getrusage`で前後のピークRSSを測って確かめる（ライブヒープの`engine/examples/memory_probe.rs`は見積りで代わりにならない）**: glibcの動的なmmap閾値のため、8MB級の列を早く解放してもRSSは下がらない。詳細: `docs/spec/nonlinear-common.md`1.5節、`docs/performance/ols.md`「メモリ」。
- **スコアは`n×k`の行列にせず`ScoreRows`で行ブロックごとに供給する（Logit・Probit・Tobit）。classicalは問題を早く手放し、ロバストなら共分散を求めるまで持つ**: 行列で持つ呼び出し（順序モデル・テスト）は`Mat<f64>`の実装が従来と同じ行列積。クラスターはビット一致、OPG・サンドイッチは丸め誤差の範囲。ピークRSSはLogit・Probitのhc0・OPG・クラスターで約40〜45MB下がるが、Tobitは測定の変動に埋もれた。共有の`hc_meat`を同じ方法でブロックにしても効かなかった。詳細: `docs/spec/nonlinear-common.md`1.5節。
- **設計行列の複製を、最適化に使い続ける行列と同時に生かさない**: Logit/Probitの`ols_based_initial_params`はその場でQRし（`col_piv_qr_in_place_lstsq`）、Tobitは`OrthonormalDesign::new_checked_owned`で`x_std`を消費する。スコアを使う`cov_type`は上の`run_solver_keeping_problem`。詳細: `docs/spec/nonlinear-common.md`1.5節。
