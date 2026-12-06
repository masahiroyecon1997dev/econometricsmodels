# 不均衡パネルの2-way RE 実装計画

2-way RE（`effects`が2要素）を不均衡パネルに対応させる。実装が終わったら、理由を`docs/spec/re-spec.md`に
集約してこのファイルを削除する。

## 1. 決定事項

| 項目 | 内容 |
|---|---|
| 分散成分 | `plm::ercomp`の式。`swamy_arora`・`wallace_hussain`・`amemiya`の3法 |
| 行の変換 | 対称平方根`M = σ_ε Ω^{-1/2}`。楕円関数の変数変換を使う数値積分（行の走査を節点の外に出した版） |
| 係数 | 変換後の列の最小二乗（正規方程式をWoodburyで直接解かない。分散比が極端だと精度が落ちる） |
| 古典的分散 | 1-way・バランスと同じ`s² (X*'X*)⁻¹`。`plm`の不均衡2-wayの`vcov`は`σ_ε²`が掛かっておらず参照にしない |
| ハウスマン検定 | 定数項は未変換の`1`のまま |
| バランスパネル | 現行の3つの重みの閉形式を残す。新しい経路は不均衡だけ |
| 重複行 | 受け付ける（FEの2-wayと同じ）。バランスの判定は`covers_every_combination` |
| 次元の上限 | 不均衡の2-wayは、小さい方の次元が3,000まで |
| `REOptions` | `tol`・`max_iter`を追加（内部の2-way FEの交互射影用。`FEOptions`と同じ意味・既定値・検査） |
| 公開結果 | `theta_entity`・`theta_time`を`dict`にする。`theta`・`theta_total`は削除（1-wayは`theta_time`が`None`） |

## 2. 分散成分の式（`plm` 2.6.7の`ercomp`、不均衡2-way）

記号: `O`観測数、`N`個体数、`T`時点数、`n_ts = N + T - 1`（非連結でも同じ。FEの自由度と一致）、`z`は
`[1, x]`の行、`z̄_i`・`z̄_t`は個体平均・時点平均。

3本の二乗和`(Q_w, Q_id, Q_ts)`と3×3の行列`M`から`M (σ_ε², σ_u², σ_λ²)' = Q`を解き、負の`σ_u²`・`σ_λ²`は
0に切り上げる（解き直さない）。`σ_ε² <= 0`と`M`の特異は1-wayと同じエラー。

- `Q_w`: 1段目の残差の2-way within変換（交互射影）の二乗和。
- `Q_id = Σ_i T_i ē_i²`、`Q_ts = Σ_t N_t ē_t²`。

### swamy_arora

1段目はwithin回帰（`Q_w`、`k_w`は時間変化のある列の数）と、`T_i`重みの個体between回帰・`N_t`重みの時点
between回帰（`Q_id`・`Q_ts`はそれぞれの残差）。between回帰の列は1-wayと同じ規則で選び、自由度には
**残した列の数**`p`を使う（`plm`は全説明変数を数えるが、別名があると`plm`自体が失敗する）。

- `w`行: `(O - n_ts - k_w, 0, 0)`
- `id`行: `(N - p_e, O - tr(B_e⁻¹S_e), N - tr(B_e⁻¹C_e))`
  - `B_e = Σ_i T_i z̄_i z̄_i'`、`S_e = Σ_i T_i² z̄_i z̄_i'`、`C_e = Σ_t (Σ_{行∈t} z̄_i)(Σ_{行∈t} z̄_i)'`
- `ts`行: `(T - p_t, T - tr(B_t⁻¹C_t), O - tr(B_t⁻¹S_t))`（個体と時点を入れ替えたもの）

バランスでは`N - tr(B_e⁻¹C_e) = 0`になり現行の式に一致する。

### wallace_hussain

1段目はプールドOLS（全列）。`A = (Z'Z)⁻¹`、`W = (QZ)'(QZ)`（`Q`は2-way within変換）、
`S_e = Σ_i (T_i z̄_i)(T_i z̄_i)'`、`B_e = Σ_i T_i z̄_i z̄_i'`（時点も同様）、
`G_e = Σ_t (Σ_{行∈t} z̄_i)(Σ_{行∈t} z_行)'`（`G_t`は入れ替え）。

- `w`行: `(O - n_ts - tr(AW), tr(AWAS_e), tr(AWAS_t))`
- `id`行: `(N - tr(AB_e), O - 2tr(AS_e) + tr(AB_eAS_e), N - 2tr(AG_e) + tr(AB_eAS_t))`
- `ts`行: `(T - tr(AB_t), T - 2tr(AG_t) + tr(AB_tAS_e), O - 2tr(AS_t) + tr(AB_tAS_t))`

### amemiya

1段目はwithin推定（切片は`ȳ - x̄'β`）。within変動の無い列は現行どおり拒否する。`C_e`は観測行に展開した
個体平均を全平均で中心化した積和（`C_t`は時点）。

- `w`行: `(O - n_ts - k, 0, 0)`
- `id`行: `(N - 1 + tr((X̃'X̃)⁻¹C_e), O - ΣT_i²/O, N - ΣN_t²/O)`
- `ts`行: `(T - 1 + tr((X̃'X̃)⁻¹C_t), T - ΣT_i²/O, O - ΣN_t²/O)`

どの和もグループごとの集計で書け、`N×N`・`T×T`の行列は要らない。

上の式の`id`行の`σ_λ²`の先頭の`N`と`ts`行の`σ_u²`の先頭の`T`は`plm`の書き方で、同じ組合せが1行ずつの
ときだけ正しい。重複行を受け付けるので、実装は`tr(P_id D_t D_t') = Σ_i Σ_t n_it² / T_i`（と時点側）を使う
（期待値を密行列で直接書いた参照との照合で確認）。

## 3. 対称平方根の計算

- `A = I + ρ_a D_a D_a' + ρ_b D_b D_b'`（`ρ = σ²/σ_ε²`）。`b`は水準数の少ない方の次元。対称平方根は一意なので、
  役割の入れ替えで結果は変わらない。
- スペクトルは`[1, κ]`、`κ = 1 + ρ_a max T_i + ρ_b max N_t`。節点数は`ceil((ln κ + 3)·16 ln10 / 2π²)`。
- `σ_u²`・`σ_λ²`の片方が0なら残る次元の準偏差変換を直接使い、両方0なら恒等変換（積分しない）。
- 本実装は`re/symmetric_root.rs`。節点ごとの`n_b×n_b`行列は合計約100MBまで保持し、1つしか持てない
  大きさ（`n_b`が約2,500以上）では、`τ`ごとの和を使い回さず重み付きの和を直接作る。行列積は下三角だけ。

`fit`に使う7列（定数・説明変数5本・`y`）の変換の計測（逐次、WSL2、負荷のある状態で1回ずつ）:

| `n_a` × `n_b`（行数） | 秒 | 追加のピークメモリ（出力の列を含む） |
|---|---|---|
| 100,000 × 10（76万） | 0.11 | 48MB |
| 10,000 × 100（71万） | 0.10 | 45MB |
| 5,000 × 500（175万） | 0.79 | 111MB |
| 10,000 × 1,000（100万） | 3.5 | 164MB |
| 10,000 × 3,000（10万） | 4.9 | 147MB |
| 5,000 × 3,000（150万） | 20 | 156MB |
| 1,000 × 3,000（200万） | 13 | 162MB |
| 3,000 × 3,000（600万） | 25 | 469MB |

## 4. 段階

各段階で`cargo test -p engine`・`cargo clippy`・pytestを通してから次に進む。

### 段階0: 準備【完了】

- 順序ロジット・プロビットの未コミット変更を先にコミットする（`engine_pybind/src/lib.rs`・
  `_results_utils.py`・cross_methodのテストが重なりうる）。

### 段階1: 公開結果の形の変更（1-way・バランス2-wayのまま）【完了】

- `theta_entity`・`theta_time`の`dict`化、`theta`・`theta_total`の削除。engine・engine_pybind・Python・
  テスト・pickle・docstringを同時に直す。
- `theta_time`のキーの並びは、FEの`fixed_effects()`の時点と同じ規約にする。
- バランスの閉形式の`θ₃`はengine内部に残る（変換に使う）。

### 段階2: 分散成分（engine）【完了】

- 2章の式を`re/`に追加する（ファイルは2-way不均衡用に分ける）。
- 2-way within変換後に分散がある列の判定を交互射影の値で行う（現行の
  `two_way_time_varying_regressor_indices`はバランス専用の閉形式）。
- 確認: `plm::ercomp`と3法で一致、バランスで現行の値に一致、行の順序・`effects`の入れ替えへの対称性。

### 段階3: 対称平方根（engine）【完了】

- `re/`に新しいモジュールを足す。
- 単体テスト: バランスの閉形式との一致、小さいパネルの密な固有値分解との一致、`M(Mv) = A⁻¹v`、
  `M X̃ = X̃`、片方・両方の分散が0、非連結、重複行、`effects`の入れ替え。
- 3章の計測とキャッシュ上限の決定。

### 段階4: `fit`への接続【完了】

- `internal_fe`のバランス検証を外し、上限の検査（新しい`code`、`ValidationError`）を足す。順序は
  singleton → 上限。
- `REOptions.tol`・`max_iter`（末尾に追加）。非収束は`ABSORPTION_NOT_CONVERGED`に分散成分の`Stage`を付ける。
- バランスなら閉形式、不均衡なら対称平方根で`y`・`x`・定数列を変換する。以降の処理は共通。
- ハウスマン検定の識別できない列の判定を確認する（数値積分の誤差が現行の閾値`n·ε·max|x|`を超える場合でも、
  2段目の線形従属の判定で落ちること）。
- `PANEL_NOT_BALANCED_FOR_TWO_WAY`と`validate_balanced_panel`を削除し、エラーカタログを生成し直す。

### 段階5: 参照値とテスト

| 対象 | 参照 |
|---|---|
| 分散成分（3法） | `plm::ercomp` |
| 係数 | `plm`と、密な`Ω`のGLS |
| 古典的な標準誤差・F | statsmodels `GLS`（密な`Ω`） |
| HC1〜HC3・cluster・DK・ハウスマン検定・`theta`・R² | 密な固有値分解の対称平方根で変換した独立実装（**6章の確認事項**） |

- シナリオは他の手法と同じものに加え、欠落率の低・高、観測数の偏り、ほぼ非連結、重複行（`plm`は不可）、
  片方の次元でしか変動しない列、Mundlak型、`wagepan`の不均衡版。
- バリデーション: 上限、`tol`・`max_iter`、非収束、`amemiya`の拒否、分散成分の異常値。
- `testing-completeness-reviewer`・`rust-reviewer`・`python-reviewer`でレビューする。

### 段階6: ドキュメント

- `docs/spec/re-spec.md`（1章・2章・3章・4章・5章）、`panel-common.md`、`engine/src/panel/re/CLAUDE.md`。
- `docs/methods/re.md`・`docs/usage/re.md`・`docs/api/re.md`、docstring（不均衡の`theta_*`は説明用の値で、
  変換を再現できないことを明記）。
- `docs/guide/validation.md`・`verification.md`・`verification-details.md`・`inference-conventions.md`。

### 段階7: 性能比較

- `performance/compare_re.py`に2-wayのバランス・不均衡の軸を足す（比較対象が無いので本パッケージのみ）。
- `performance-reviewer`でレビューする。

## 5. 未確認の点

- Wansbeek and Kapteyn (1989)の推定量との対応。
- 分散比（`σ²/σ_ε²`）が1e14を超え、`TWO_WAY_TRANSFORM_SINGULAR`になる手前の領域の精度（1e14までは2-way FEに
  理論どおり近づくことを確認済み）。
- 不均衡の経路で`WallaceHussain`・`Amemiya`の`σ_ε² <= 0`になる入力のテストは無い。

## 6. 参照値の作り方（決定済み）

密な`Ω`をnumpyの固有値分解で`Ω^{-1/2}`にして`y`・`X`を変換し、HC1〜HC3・cluster（とハウスマン検定のWald）は
statsmodelsのOLS、DKは`plm`のpoolingモデルに`vcovSCC`を当てる。

## 7. 引き継ぎ（段階0〜4まで完了。次は段階5）

ブランチは`release/v0.11.0`。段階ごとにコミット済み（段階4は`feat(re): 不均衡パネルの2-way変量効果を推定できる
ようにする`）。Issueは#527（食い違いと決定はコメントに追記済みで、本文より優先する）。

### 実装の現状

- engine: `re/variance_two_way.rs`（不均衡の分散成分と内部FE、次元の上限3000）、`re/symmetric_root.rs`（変換）、
  `re/fit.rs`（`covers_every_combination`で分岐）、`ReEstimator::fit_with_absorption`。
- engineのテスト: `re/fit/tests/unbalanced_two_way.rs`（`plm`の係数3法、密な固有値分解で変換したOLSとの
  classical・HC1〜HC3の照合など）と、各モジュール内のテスト。
- pytest: `tests/panel/test_re_two_way.py`の「不均衡パネル」節に、密なGLSとの係数の照合・`theta_*`・オプション・
  エラーのテストがある。**参照フィクスチャとの照合はまだ無い**。

### 段階5で触る場所

- `benchmark/panel/re_two_way_cases.py`、`fixtures/generate_re_two_way_fixtures.py`、
  `references/run_plm_re_two_way_benchmark.R`（バランス専用。不均衡では`plm`の`vcov`・F・`phtest`・`ercomp`の
  `theta`が使えない。使えるのは係数と`ercomp`の`sigma2`）。
- `tests/support/_re_oracle.py`の`hand_computed`（2-wayはバランスの3つの重みを前提にしている。不均衡の変換と
  分散成分の経路を足す）、`tests/panel/test_re_two_way_reference.py`、
  `tests/support/_tolerances_panel.py`の`re_two_way`。
- データは`benchmark/panel/datasets.py`と`freeze.py`（`fe_unbalanced*.csv`がある）。フィクスチャの一括再生成は
  `benchmark/regenerate_all.py`。

### 参照で分かっている注意点

- `plm`は重複行を受け付けない（重複行の参照は独立実装だけ）。重複行があると`plm`の式の`N`・`T`は成り立たない
  （2章）。
- 古典的な分散は`s² (X*'X*)⁻¹`（変換後回帰の残差分散）。statsmodelsの`GLS`（密な`Ω`）はこの定義と一致するが、
  HC1〜HC3・clusterは変換の取り方が違うので比べられない。
- ハウスマン検定の定数項は未変換の`1`。
- 非連結なパネルの自由度は`N + T - 1`（ランクより多い。`plm`・FEと同じ）。
- 相関ランダム効果（Mundlak型）の不均衡2-wayは、`plm`が特異で失敗する見込み（未確認）。

### 残りの作業

段階5 → 段階6（`re-spec.md`の1章・3章・4章・5章、`panel-common.md`、`docs/methods/re.md`のGLSの定義、
`usage/`・`guide/verification*.md`。「2-way REはバランスのみ」の残りの記述を直す）→ 段階7（性能比較）。
レビュー用サブエージェント（rust・python・testing-completeness）は、実行してよいかの返事をまだもらっていない。
ビルドは`uv run --no-sync maturin develop`、全体テストは
`uv run --no-sync pytest tests --check-error-coverage --check-cov-coverage --check-no-skips`（約5分）。
