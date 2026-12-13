---
paths:
  - engine/src/nonlinear/separation.rs
  - engine/src/nonlinear/separation/**/*
  - engine/src/shared/linear_program.rs
---

# 分離検出（Logit/Probit・順序モデルのLPと`DenseSimplex`）

このファイルは上の`paths`に一致するファイルを読み書きするときだけ自動ロードされる。判定のLPは`engine/src/nonlinear/separation/`、LPソルバー`DenseSimplex`は`engine/src/shared/linear_program.rs`にあり、ディレクトリをまたぐので系統のネストCLAUDE.mdではなくここに置く。新しい手法の`fit()`で分離検出を呼ぶ規則は`engine/src/nonlinear/CLAUDE.md`。設計の背景・実測は`docs/spec/logit-spec.md`3.2節が正本。

## 分離検出

- **閾値付きの指標（標準化パラメータのノルム。`n`依存にしたものも含む）に戻さない。判定はLP（`max Σuᵢ'θ s.t. uᵢ'θ≥0, |θⱼ|≤1`）の解の最大マージン（和ではない）`>1e-6`**: ノルムは小さい`n`で分離を見逃し、準完全分離（ダミー型）を全件見逃し、強い共線性で有限のMLEを棄却する。和は`n`に比例して雑音が積もる。行は単位長にそろえ、目的関数を`Σ‖z‖`で正規化しない。詳細: `docs/spec/logit-spec.md`3.2節「完全分離・準完全分離の検出」。
- **事前スクリーニング（`θ̂`や情報行列の最小固有ベクトルの方向でほぼ全観測が正側のときだけLPを走らせる）でLPを省かない**: 分離方向が2次元以上だと最小固有ベクトルが錐の外を向いて取りこぼす。詳細: 同上「常にLP（制約生成）で判定する」。
- **最初の作業集合の標本（`separation/lp.rs`の`seed_rows`）は観測の単位で取り、行の番号で等間隔に取らない。走査で違反行を全て集めない**: 順序モデルは観測ごとに2行あり、行の番号で取ると片側だけになりうる。違反行は全行の半分近くになることがあり、集めると行列の走査より重い。回帰ガード: `separation/lp.rs`の`seed_rows_takes_both_rows_of_each_sampled_observation`（違反行の保持の仕方は性能だけに効き、テストは無い）。詳細: `docs/spec/logit-spec.md`3.2節。
- **`DenseSimplex`（`shared/linear_program.rs`）のDantzig規則・退化30回でのBland規則への切り替え・右辺の`1e-11`級の決定的な摂動の3つを外さない。比検定の同点幅`RATIO_TIE_TOLERANCE`（`1e-15`）は摂動より十分小さく保ち、違反判定の許容幅（`1e-9`）は摂動による解のずれ（`2e-11`）より大きく保つ**: 右辺0の錐制約は原点で強く退化し、どれを外しても`k>=10`で失敗しうる。同点幅`1e-12`は混合スケールの`k>=14`で終わらず、摂動を`1e-8`に上げると全件失敗する。回帰ガード: `separation/lp.rs`の`handles_many_regressors_without_numerical_failure`・`does_not_fail_on_mixed_scale_data_without_separation`、`shared/linear_program.rs`の`matches_brute_force_vertex_enumeration_on_random_problems`、`separation/ordered.rs`の`handles_about_fifty_variables_without_numerical_failure`、`tests/support/_nonlinear_helpers.py`の`mixed_scale_binary_dataset`。詳細: `docs/spec/logit-spec.md`3.2節「LPソルバーの差し替え」。
- **LPが数値的に完了しないとき（ピボット上限・作業集合の肥大・解が自分の制約を破る）は、`raise_on_non_convergence=true`なら`SeparationCheckFailed`（`ComputationError`）、`false`なら`converged=false`で結果を返す**: 分離が無いと確認できていない。詳細: 同上。
- **2値モデルの分離検出の行は標準偏差で割るだけ（平均を引かない）にし、標準化後の行列を複製せず元の`x`と`ColumnScale::stds()`から都度計算する（`separation/rows.rs`の`SignedRows`）。順序モデルは中心化した行を使い、`verify_no_ordered_separation`の`means`には列の平均を渡す**: 閾値`1e-6`はそれぞれの行で較正してある。複製すると大標本でメモリが倍になる。平均は要素ごとに引く（和の後に引くと平均の大きい列で桁落ちする）。順序モデルの行の作り方と前提は`separation/ordered.rs`のモジュールdoc。
- **Tobitの`σ→0`の退化（`separation/exact_fit.rs`）の閾値`EXACT_FIT_SCALE_THRESHOLD`は、`DenseSimplex`の右辺の摂動（`1e-11`級）と結合している。摂動を変えたら閾値も測り直す。切片ありでは`x`の列の平均と`y`の平均を引いた座標で行を作り、引かない形に戻さない**: ノイズありのデータでは`t`は「摂動÷残差」で決まる。引かないと`y`の平均が標準偏差の`1e5`倍級で切片の係数が箱`[-1,1]`に収まらず、退化を見逃す。回帰ガード: `separation.rs`の`exact_fit_is_invariant_to_a_large_offset_of_y_and_a_nonzero_lower_bound`・`exact_fit_threshold_separates_noise_free_from_noisy_data`。詳細: `docs/spec/tobit-spec.md`3.2節。
