# engine/src/nonlinear/tobit/ 実装ノート（Tobit）

このファイルは `engine/src/nonlinear/tobit/` 配下のファイルを読み書きするときだけ自動ロードされる（親の`engine/src/nonlinear/CLAUDE.md`も一緒にロードされる）。ファサードの`tobit.rs`を読むだけではロードされない。設計の背景・数式・実測は`docs/spec/tobit-spec.md`・`docs/spec/orthogonal-coordinates.md`が正本。

## スケーリングと座標

- **Tobitの`y_scale`は2の冪を保つ（`TobitScaling`は`x`側を`ColumnScale`に委ね、`y`のスケーリングと`logσ`だけを持つ）**: `c`を掛ける順序が値を変えないことに依存して、出力を丸めのレベルで安定させている。2の冪以外では`heavy_censoring`等の際どいデータで結果が変わりうる。回帰ガード: `tobit/scaling.rs`の`tobit_scaling_y_scale_is_an_exact_power_of_two`・`tobit_scaling_destandardize_matches_the_closed_form_bit_for_bit`、`common/standardize.rs`の`column_scale_fit_then_standardize_applies_the_fitted_mean_and_std_to_other_rows`。詳細: `docs/spec/tobit-spec.md`3.2節。
- **Tobitの共分散・全体Waldを`X`の座標の`H`で組まない。標準化した設計行列の`Q`の座標`b=Rβ̃`（`tobit/coordinates.rs`の`DesignCoordinates`）で最適化・共分散・Waldを作り、標準化空間へは三角行列の後退代入で戻す（`R⁻¹`を作らない）**: `-H`の条件数は設計行列の2乗で、傾きの相関が約`1-1e-11`以上だと丸めだけで統計量が崩れる。コレスキー因子の座標でも`H`の丸めは残り、受け入れ範囲の判定にも使えない。`Q`は約`√n`の2の冪倍する（そのままだと`tol`が`√n`倍ゆるむ）。受け入れ境界は他の手法と同じ。回帰ガード: `tobit/coordinates.rs`の`overall_wald_in_q_coordinates_matches_exact_rational_values`・`q_is_scaled_by_a_power_of_two_near_the_square_root_of_n`・`a_design_beyond_the_condition_limit_is_near_singular_design_gram`、`tests/cross_method/test_near_collinear_tobit.py`。詳細: `docs/spec/orthogonal-coordinates.md`3.2節・4.3節、`docs/spec/tobit-spec.md`3.3節。
- **切片なしでは分離・退化の判定に`s·Q`の行を使う。先頭の`k`行は`DesignCoordinates::solve_leading_rows`（後退代入`x̃ᵢR⁻¹`）で置き換えてから使い、判定用にn×kの行列を別に作らない**: Householder変換で作る先頭の`k`行は`x`が全て0の観測でも丸め誤差の値になりうる。判定は行を単位長にそろえるので、実在しない制約になる。別の行列はn×k分ピークRSSが増える。回帰ガード: `tobit/coordinates.rs`の`solved_leading_rows_match_the_basis_and_zero_rows_are_exactly_zero`、`tobit/fit/tests/convergence.rs`の`fit_detects_censoring_separation_without_an_intercept_when_leading_rows_are_zero`。詳細: `docs/spec/tobit-spec.md`3.2節「行の座標」。
- **反復の経路に依存するテスト（`max_iter=1`の打ち切り点で`SingularHessian`等）は座標で成否が変わるので、`σ→0`に退化するノイズなしの分離データ`noise_free_separation_input`を使う**: LM型の正則化`λI`と`bfgs`/`lbfgs`の初期逆Hessianは座標に依存する。

## 裾の数値（予測値・限界効果）

- **`expected_uncensored`で`W=Φ(zb)-Φ(za)`で割る量は、`W`を作らずに`Pa=φ(za)/W`・`Pb=φ(zb)/W`を直接計算する（`tobit/mills.rs`の`truncation_pdf_ratios`）**: `μ`が境界から遠い観測（`za=72`）で`W→0`になり、素の`φ/W`は`0/0`。詳細: `docs/spec/tobit-spec.md`3.5節「数値安定性」。
- **`E[y|uncensored]`を区間の外の`μ`で`μ+σ(Pa-Pb)`と計算しない（近い側の境界を基準にした`uncensored_mean`を通す）。両側の区間幅は`zb-za`で作らず`(upper-lower)/σ`を渡す**: 前者は打ち消し合いで誤差が`ε·|μ|`になり、後者は遠方で幅が0に丸まって`0/0`になる。割り算だけ直すと`NaN`が誤った値に変わるので、両方が要る。回帰ガード: `expected_uncensored_is_accurate_however_far_mu_is_from_the_bounds`。詳細: `docs/spec/tobit-spec.md`3.5節「数値安定性」。
- **`w`の偏微分を`1+ρ2-ρ1²`の教科書形のまま書かない。`A=Pa-za`・`B=zb+Pb`を引き算せずに作り、`w=1-Pa·A-Pb·B+2·Pa·Pb`等で評価する**: `z²`と`z·Pa`の引き算で絶対誤差が`ε·z³`になり、`z=72`で限界効果の標準誤差が`1e-8`ずれた。回帰ガード: `uncensored_terms_and_w_match_high_precision_reference_in_extreme_tails`（80桁の参照値）。詳細: 同上。
- **`w_a`・`w_b`は`Pa·(w-(m-za)²)`・`Pb·((zb-m)²-w)`で作り、`za>=3`（連分数の領域）では`w`と`m-za`を`tail_moments`・`upper_tail_pdf_ratios`の正の項だけの式で作る。`Pa==0`・`Pb==0`の方向は微分を評価せず0にする**: 一般の式の`w`の絶対誤差`ε`に`Pa≈z`が掛かり、`z·w_a`が`ε·z²`で崩れた（`z=1e8`で`2e2`）。効かない遠い境界（`-1e200`）では`za·A`が溢れて`0·inf`の`NaN`になった。回帰ガード: `w_and_its_derivatives_are_accurate_far_in_the_tail`（120桁の参照値）・`a_non_binding_bound_beyond_overflow_changes_nothing`。詳細: 同上。
- **`W`の逆数にかかる`a<0<b`の`W=Φ(b)-Φ(a)`は`shared::normal::normal_cdf_minus_half`の正の項の和で作る。`Φ(b)-Φ(a)`の引き算にしない。`W`で割らないtarget（`ExpectedObserved`等）は`normal_cdf`・`normal_sf`でよい**: `Φ`の誤差が標準誤差へ約100倍に増幅される。詳細: 同上。
- **予測値・限界効果・打ち切り適合度に尤度用の`clamped_pdf_cdf`を使わない**: 残った`2.2e-16`の確率に`μ`・境界の値・`z²`が掛かり、打ち切り範囲の外の予測値、`±inf`での`NaN`、遠い境界で壊れる標準誤差になる。区間の外の`E[y|x]`は閉形式ではなく`mills.rs`の`expected_observed`（境界基準の式）を通す。回帰ガード: `expected_observed_and_prob_uncensored_reach_their_limits_far_from_the_bounds`・`a_bound_far_from_mu_changes_nothing`。詳細: `docs/spec/tobit-spec.md`3.5節・3.6節。
- **非打ち切り区間が`σ̂`に比べて極端に狭い（`δ=(upper-lower)/σ̂<1e-2`）ときは`UncensoredIntervalTooNarrow`（`ComputationError`）にする（`ensure_uncensored_interval_resolvable`を`predict`・`predict_new_data`・`marginal_effects`の入口で1回）。級数への内部切り替えはしない。`ValidationError`にもしない**: `W`が桁落ちし`w`の相対誤差が約`12ε/δ⁴`になる。黙って近似に変わるのを避ける。入力が不正なのではなく`σ̂`で決まる条件。閾値の根拠は`MIN_UNCENSORED_WIDTH_RATIO`のdocコメント。詳細: `docs/spec/tobit-spec.md`3.5節。

## property-basedテスト（`fit/tests/proptests.rs`・`target.rs`・`problem.rs`の`mod proptests`）

- **左右の打ち切りは別のコードパスなので、境界は`censoring_strategy`で左・右・両側をランダムに選び、鏡像対称性（`(l,u)→(-u,-l)`で係数が符号反転、`σ`とSEは不変）を検証する**: 右打ち切りだけへのバグ注入は固定値のテストでは出ず、鏡像対称性と`score_is_near_zero`だけが失敗した。`expected_uncensored`も鏡像対称性で`(Pa,Pb)`・`(A,B)`の入れ替えを検出する。詳細: `docs/spec/tobit-spec.md`3.8節「property-basedテスト」。
- **クランプ領域（`|zeta|>U_CLAMP`）のHessianの重みは、`fit()`を通す生成器では検出できない。`fit()`を通さずクランプ領域の誤分類観測を毎ケース作ってHessianを直接評価し、符号に加えて閉形式と`hessian()`の組み立ても照合する**: 収束点の`|z|`は`U_CLAMP`に届かない。符号だけだと`|w|`で隠す変更や`h_ss`の誤りを見逃す。新しい重みを足したときも同じ形で検証する。詳細: 同上。
- **バグ注入で生成される`engine/proptest-regressions/`のシードはコミットしない**。
