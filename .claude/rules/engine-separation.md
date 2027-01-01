---
paths:
  - engine/src/nonlinear/separation.rs
  - engine/src/nonlinear/separation/**/*
  - engine/src/shared/linear_program.rs
---

# 分離検出（Logit/Probit・順序モデル・Tobit・多項ロジットのLP）

このファイルは上の`paths`に一致するファイルを読み書きするときだけ自動ロードされる。判定のLPは`engine/src/nonlinear/separation/`、LPソルバー`DenseSimplex`は`engine/src/shared/linear_program.rs`（多項ロジットの`DualSimplex`は`separation/dual_simplex.rs`）にあり、ディレクトリをまたぐので系統のネストCLAUDE.mdではなくここに置く。新しい手法の`fit()`で分離検出を呼ぶ規則は`engine/src/nonlinear/CLAUDE.md`。設計の背景・実測は`docs/spec/logit-spec.md`3.2節（多項ロジット固有は`docs/spec/multinomial-logit-spec.md`2.3節）が正本。

## 分離検出

- **閾値付きの指標（標準化パラメータのノルム。`n`依存にしたものも含む）に戻さない。判定はLP（`max Σuᵢ'θ s.t. uᵢ'θ≥0, |θⱼ|≤1`）の解の最大マージン（和ではない）`>1e-6`**: ノルムは小さい`n`で分離を見逃し、準完全分離（ダミー型）を全件見逃し、強い共線性で有限のMLEを棄却する。和は`n`に比例して雑音が積もる。行は単位長にそろえ、目的関数を`Σ‖z‖`で正規化しない。詳細: `docs/spec/logit-spec.md`3.2節「完全分離・準完全分離の検出」。
- **事前スクリーニング（`θ̂`や情報行列の最小固有ベクトルの方向でほぼ全観測が正側のときだけLPを走らせる）でLPを省かない**: 分離方向が2次元以上だと最小固有ベクトルが錐の外を向いて取りこぼす。詳細: 同上「常にLP（制約生成）で判定する」。
- **最初の作業集合の標本（`separation/lp.rs`の`seed_rows`）は観測の単位で取り、行の番号で等間隔に取らない。走査で違反行を全て集めない**: 順序モデルは観測ごとに2行あり、行の番号で取ると片側だけになりうる。違反行は全行の半分近くになることがあり、集めると行列の走査より重い。回帰ガード: `separation/lp.rs`の`seed_rows_takes_both_rows_of_each_sampled_observation`（違反行の保持の仕方は性能だけに効き、テストは無い）。詳細: `docs/spec/logit-spec.md`3.2節。
- **`DenseSimplex`（`shared/linear_program.rs`）のDantzig規則・退化30回でのBland規則への切り替え・右辺の`1e-11`級の決定的な摂動の3つを外さない。比検定の同点幅`RATIO_TIE_TOLERANCE`（`1e-15`）は摂動より十分小さく保ち、違反判定の許容幅（`1e-9`）は摂動による解のずれ（`2e-11`）より大きく保つ**: 右辺0の錐制約は原点で強く退化し、どれを外しても`k>=10`で失敗しうる。同点幅`1e-12`は変数が50個前後で終わらず、摂動を`1e-8`に上げると全件失敗する。回帰ガード: 同点幅は`shared/linear_program.rs`の`ratio_test_does_not_merge_ratios_that_differ_at_the_perturbation_scale`、摂動は`separation/lp.rs`の`does_not_fail_on_mixed_scale_data_without_separation`・`handles_many_regressors_without_numerical_failure`、Dantzig規則は`separation/multinomial.rs`の`near_duplicate_columns_do_not_stop_the_check`。同点幅と摂動は`separation/ordered.rs`の`handles_about_fifty_variables_without_numerical_failure`、`separation.rs`の`check_censoring_separation_handles_many_regressors_and_outliers`でも落ちる。解の正しさは`shared/linear_program.rs`の`matches_brute_force_vertex_enumeration_on_random_problems`。詳細: `docs/spec/logit-spec.md`3.2節「LPソルバーの差し替え」。
- **LPが数値的に完了しないとき（ピボット上限・作業集合の肥大・解が自分の制約を破る）は、`raise_on_non_convergence=true`なら`SeparationCheckFailed`（`ComputationError`）、`false`なら`converged=false`で結果を返す**: 分離が無いと確認できていない。詳細: 同上。
- **分離検出の行は、切片ありでは列の平均を引いて標準偏差で割り（順序モデルは常に引くので、`verify_no_ordered_separation`の`means`には列の平均を渡す）、平均を引かない形に戻さない。標準化後の行列は複製せず、元の`x`と`ColumnScale`の平均・標準偏差から都度計算する**: 引かないと、平均の大きい列があるとき行がほぼ平行になり、分離を見逃して`converged=True`を返す（分離と無関係な列でも起きる）。複製すると大標本でメモリが倍になる。平均は要素ごとに引く（和の後に引くと桁落ちする）。回帰ガード: `separation/lp.rs`の`a_large_column_mean_does_not_change_the_verdict`、`separation.rs`の`check_censoring_separation_is_unchanged_by_a_large_column_mean`、`tests/cross_method/test_large_offset.py`の`*separation_is_detected_with_a_large_offset`。順序モデルの行の作り方と前提は`separation/ordered.rs`のモジュールdoc。
- **多項ロジットのLPは`DualSimplex`で解き、失敗したときだけ`DenseSimplex`で解き直す（変数150個まで）。解き直しも変数の上限も外さず、`DualSimplex`を他のモデルに使わない**: 双対は変数が数百でも速いが、ほぼ同じ列があるデータでは失敗が多い。変数が多いと解き直しは十数分かけて失敗する。回帰ガード: `separation/multinomial.rs`の`near_duplicate_columns_do_not_stop_the_check`、`separation/lp.rs`の`the_second_check_runs_only_after_a_failure_with_few_enough_variables`。詳細: `docs/spec/multinomial-logit-spec.md`2.3節。
- **`DualSimplex`の右辺の摂動（`1e-11`級）・目的関数の摂動（`1e-9`級）・最適と判定した基底の`λ`の非負の確認を外さない**: 右辺の摂動はほぼ分離を分離とする境界を決め、目的関数の摂動が無いと最初の基底が退化して終わらず、非負の確認が無いと最適でない解で「分離なし」と判定しうる。回帰ガード: `separation/dual_simplex.rs`の`resolves_constraints_that_differ_at_the_perturbation_scale`・`finishes_when_most_of_the_objective_is_zero`・`maximize_rejects_an_optimal_looking_basis_with_a_negative_multiplier`。
- **Tobitの`σ→0`の退化（`separation/exact_fit.rs`）の閾値`EXACT_FIT_SCALE_THRESHOLD`は、`DenseSimplex`の右辺の摂動（`1e-11`級）と結合している。摂動を変えたら閾値も測り直す。切片ありでは`x`の列の平均と`y`の平均を引いた座標で行を作り、引かない形に戻さない**: ノイズありのデータでは`t`は「摂動÷残差」で決まる。引かないと`y`の平均が標準偏差の`1e5`倍級で切片の係数が箱`[-1,1]`に収まらず、退化を見逃す。回帰ガード: `separation.rs`の`exact_fit_is_invariant_to_a_large_offset_of_y_and_a_nonzero_lower_bound`・`exact_fit_threshold_separates_noise_free_from_noisy_data`、`separation/exact_fit.rs`の`blockwise_margins_keep_precision_with_a_large_column_mean`。詳細: `docs/spec/tobit-spec.md`3.2節。
