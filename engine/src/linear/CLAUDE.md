# engine/src/linear/ 実装ノート（OLS/WLS）

このファイルは `engine/src/linear/` 配下のファイルを読み書きするときだけ自動ロードされる。設計の背景・数式・実測は`docs/spec/ols-spec.md`・`docs/spec/wls-spec.md`・`docs/spec/orthogonal-coordinates.md`が正本。`engine/src/shared/`の最小二乗の核（直交座標のQR・条件数のガード・全体Wald・共分散・クラスターのコード）の中身の罠は`.claude/rules/engine-least-squares-core.md`（このディレクトリのファイルを読むと一緒にロードされる）に、事後診断（`diagnostics/`）だけに関わる罠はサブディレクトリの`CLAUDE.md`に分けてある（下の「サブディレクトリのノート」）。

## モジュール構成

- `ols.rs`・`wls.rs`・`diagnostics.rs`は外から見える面（構造体・getter・`fit*`の契約と委譲・`wald_test_last_columns`・再エクスポート）だけを持つファサードで、ロジックは`ols/`（`fit`・`auxiliary`・`wald`・`cov_type`・`cov_params`・`input`・`predict`・`predict_interval`）・`wls/`（`fit`・`statistics`）・`diagnostics/`（`aux_regression`・`white`・`breusch_pagan`・`breusch_godfrey`・`jarque_bera`・`reset`・`durbin_watson`）にある。`ols/cov_params.rs`は`shared::covariance`の部品をOLS固有の規則でつなぐ層で、`LeastSquaresError`を返すので`shared/`に置けない。`fit`を通すテストと`mod proptests`は`ols/fit/tests/`、`cov_params.rs`のテストは`ols/cov_params/tests/`にテーマ別。
- 共分散・Wald検定・直交座標のQR・適合度・グループ化の部品は`engine/src/shared/`（`covariance`・`wald`・`orthonormal`・`goodness_of_fit`・`group_codes`。`least_squares`モジュールは、関数`least_squares`がテスト用の独立な参照実装で、`residual_sum_of_squares`は本体でも使う）にあり、`linear`のエラー型に依存しない（`CommonError`・`RankDeficient`を返し、呼び出し側が`map_err`する）。`engine`は列名を知らないので、列名の重複など列名が要る検証は`engine_pybind`の責務（`engine_pybind/src/linear/CLAUDE.md`）。

## サブディレクトリのノート

次のファイルは、そのディレクトリ配下のファイルを読み書きするときに、このファイルと一緒に自動ロードされる。ファサードの`diagnostics.rs`を読むだけではロードされないので、ファサードだけを変えるときや、補助回帰（`ols/auxiliary.rs`）と診断をまたぐ変更では明示的に読む。

- `diagnostics/CLAUDE.md`: 事後診断（White・Breusch-Paganの補助回帰の標準化と項の選び方、`R²`の非有限の判定、Breusch-GodfreyのQRと行列の確保、Jarque-Beraの中心化と尺度、RESETのランク基準の自由度、Durbin-Watsonの固有値とImhof積分）。
- `.claude/rules/engine-least-squares-core.md`（`engine/src/linear/`と`engine/src/shared/`の`orthonormal.rs`・`linear_algebra.rs`・`wald.rs`・`covariance.rs`・`group_codes.rs`を読むとロードされる）: 直交座標のQRと条件数のガード、特異性・悪条件の判定と全体Wald、共分散の演算順序と`Par::Seq`、クラスターの蓄積、`GroupCodes`の順序とキー。

## `fit()`に入れるもの

- **全推定手法の`fit()`冒頭（と`engine_pybind`の`#[pymodule]`初期化）で`ensure_serial()`を呼び、グローバル並列度を引き上げるコードを入れない。並列化は実測で効く箇所だけ`Par::Rayon(_)`を対象APIへ明示的に渡す。`disable_global_parallelism()`は使わない**: tall-skinnyな設計行列の暗黙の全コア並列は、多コア機・負荷下で遅く不安定になる。`disable_global_parallelism()`は`get_global_parallelism()`をpanicさせる。回帰ガード: `ols/fit/tests/basic.rs`の`fit_pins_faer_global_parallelism_to_seq`。詳細: `.claude/rules/rust-style.md`「パフォーマンス」、`docs/performance/ols.md`。
- **全体Waldの失敗は`shared::wald::name_unit_leverage_cause`で原因がレバレッジ1の行かを言い換える（`Q`を手放す前に呼ぶ）**: 新しい手法で漏れると`MATRIX_NEAR_SINGULAR`になり原因が分からない。

## 区間

- **`predict_intervals`の分散`x0'Vx0`を`cov_params`から作らない。`R`と直交座標のミート`M̃`から`z'M̃z`（`R'z = x0`）で求める**: 説明変数の平均が大きいと`V`の2次形式が桁落ちし、エラーなしで幅がずれる。回帰ガード: `tests/cross_method/test_large_offset.py`。詳細: `docs/spec/ols-spec.md`3.5節。

## クラスターの推論

- **`cov_type=Cluster`は`G <= q`（`q = k - k_constant`）を`fit()`冒頭で`InsufficientClustersForInference`（`validate_cluster_count_covers_slopes`）にする。「クラスター数の境界の成功パス」のテストは`G > q`（厳密不等号）を保つ**: `rank(Ŝ) ≤ G - 1`で、`G = q`ちょうども常に特異。`G > q`の準多重共線性は`wald_f_test`の悪条件判定がbackstop。GMMの重み行列の`G < l`は別軸（`docs/spec/iv-spec.md`3.1節）。詳細: `docs/spec/ols-spec.md`3.2節「クラスター」。
- **検定の自由度は`cov_type=Cluster`のときだけ`G-1`。`df_resid`（σ̂²・調整済みR²・AIC/BIC）は常に`n-k`**: 詳細: 同上。
- **全体F（`f_statistic()`/`f_p_value()`/`f_df()`）は定義できないとき3つとも`None`（NaNにしない）。`G <= q`でF検定だけを`None`にする`fit_with_optional_f_test`はIVの第一段階専用で、`fit`のシグネチャは変えない**: `G < 2`・`groups`未指定・数値的なほぼ特異は`None`へ握りつぶさず失敗のまま。単体のOLS等で`G <= q`の拒否を緩めるかは別の設計論点。詳細: `docs/spec/ols-spec.md`2章、`docs/spec/iv-spec.md`3.1節。

## WLS

- **`WlsEstimator`のR²・調整済みR²・log_likelihood（→AIC/BIC）は、変換後データの素のOLS計算を使わず`weighted_fit_statistics`で計算し直す。重み付け系の手法（GLS等）を足すときも同じ見落としに注意する**: 重み付き平均のTSSとヤコビアン補正`+0.5*Σlog(w_i)`が要る。詳細: `docs/spec/wls-spec.md`3.4節。

## 推定量と補助回帰

- **公開の`OlsEstimator::fit`はk=0を`NoRegressors`で拒否する。0列を扱うのは`OrthonormalDesign`を直接使う呼び出し元（FE、部分F統計量の制限モデル）。k=0になりうる新しい呼び出し元では、構造的に防がれているのか`fit`の検査に守られているだけ（WLS・IV）なのかを区別する**: 回帰ガード: `new_checked_accepts_a_design_without_columns`・`checked_col_piv_qr_accepts_matrix_without_columns`、WLSの`fit_propagates_no_regressors_error_when_k_is_zero`。詳細: `docs/spec/ols-spec.md`3.1節。
- **一部の列だけの検定はサンドイッチ計算を複製しない。補助回帰なら`AuxiliaryFit::wald_last_columns`/`wald_f_last_columns`（Wu-Hausman・REのHausman）、推定量があれば`wald_test_last_columns(q)`、外部で計算した共分散・自由度なら`shared::wald::wald_f_test`**: 前2つは`fit`の`cov_type`の自由度（クラスターなら`G-1`）を前提にする。詳細: `docs/spec/ols-spec.md`2章。
- **被説明変数の定数（`OutcomeConstant`）・完全フィット（`PerfectFit`、`SSR <= k·ε·SST`）の判定は`fit`・`fit_with_optional_f_test`・`fit_releasing_design`・`AuxiliaryFit::fit(.., true)`が行う。被説明変数が元のモデルの`y`でない回帰（診断の補助回帰、REの最終回帰）には`fit_auxiliary`か`AuxiliaryFit::fit(.., false)`を使う。新しい呼び出し元は「この回帰の結果を利用者にモデルの結果として見せるか」で選ぶ**: `SST`は`OlsInput`が元の`y`と重みから持つ（`outcome_sst`。WLSの変換後の`y`の平均で中心化した値は別の量）。ノイズなしの`y`をテストに使うと`PerfectFit`になる。詳細: `docs/spec/ols-spec.md`3.3節。
- **`fit_releasing_design`（設計行列をその場で分解して手放す）は`engine_pybind`のOLSとengineのWLSが使う。後で`input().x()`を読む呼び出し元は使わない（REの最終回帰は`fit_auxiliary`、IVの第一段階は`fit_with_optional_f_test`）。事前検査は`preflight`を`fit_ols`と`AuxiliaryFit::fit`で共有し、片方だけ変えない**: 手放した後に`OlsInput::x()`を呼ぶとpanicする。`fit`との違いは`fitted_values()`（`Q·b̃`）だけで、QR以降を変えたら`ols/fit/tests/release_design.rs`と`ols/auxiliary.rs`のテストが落ちる。詳細: `docs/spec/ols-spec.md`3.1節。
- **Python経由のピークRSSは、確保そのものをなくす変更と、mmapされる大きい行列の解放でしか下がらない。効果は`resource.getrusage`で変更前後を測って確かめる**: glibcの動的なmmap閾値のため、8MB級の列を早く`drop`してもRSSは下がらない。詳細: `docs/performance/ols.md`「メモリ」。
