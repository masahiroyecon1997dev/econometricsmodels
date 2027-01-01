# MultinomialLogit 仕様書

多項ロジット（順序のないカテゴリの最尤推定）の確定済み仕様。`engine/src/nonlinear/multinomial_logit.rs`
（ファサード）と`multinomial_logit/`（`input.rs`・`model.rs`・`problem.rs`・`fitted.rs`・
`marginal_effects.rs`・`fit.rs`）・`engine_pybind/src/nonlinear/multinomial_logit.rs`・
`python_package/econometricsmodels/nonlinear/multinomial_logit.py`として実装済み。

非線形モデルの共通基盤（[`nonlinear-common.md`](./nonlinear-common.md)）に乗り、ここに書いていない点は
順序モデル（同11章）とLogitに合わせる。定義式の正本は公開ページ
[`docs/methods/multinomial_logit.md`](../methods/multinomial_logit.md)、引数と結果の意味の正本はdocstring。

## 1. API面の判断

### 1.1 被説明変数

- 連続した整数コードの数値だけを受け付ける（開始の値は任意）。String・Categorical・Enumは受け付けない。
  順序モデルと同じ検査（`validate_categorical_y`・`validate_consecutive_categories`。上下限だけ別の定数）
  で、エラーの`code`も共通にする。
- 欠番は自動で詰めずエラーにする（観測の無いカテゴリを隠さない）。
- カテゴリ数は3〜10。2カテゴリはLogit・Probitを使う。

### 1.2 基準カテゴリ

- 既定はデータ中の最小コード。`base_category`で変える。データに無いコードは
  `BASE_CATEGORY_NOT_IN_OUTCOME`、整数以外の型は`TypeError`（`bool`も拒否）。
- 推定後の変換はせず、カテゴリ番号の割り当てで基準を直接指定して推定する。
- 係数は基準以外の`J-1`組。予測確率・的中表・限界効果は基準を含む`J`カテゴリ。

### 1.3 結果の形

- 係数ごとの結果は、方程式（基準以外のカテゴリ）を外側、係数名を内側にした入れ子。外側のキーは
  `predict()`と同じ`str(code)`で、カテゴリの昇順。`cov_params`は両軸が入れ子（4段）。
  キーがデータで決まる結果は`dict`という規則（[`inference-conventions.md`](./inference-conventions.md)6章）に
  沿う。`"2:x1"`のような合成キーは、利用者の列名と区切りが衝突しうるので使わない。
- `param_names`は1つの方程式の係数名（全方程式で共通）。`params_table()`は（カテゴリ, 係数）の行で、
  `param_name`の直後に`category`（`int`）を足す。
- engineと`_lib`は長さ`(J-1)k`の平坦なベクトル（カテゴリが外側）で持ち、入れ子はPythonで組み立てる。
- `marginal_effects_cov()`だけはキーが平坦（`"name[code]"`）。行と列が係数ではなく効果
  （説明変数×カテゴリ）なので、順序モデルと形を揃える。
- `predict()`・`augment()`・`pred_table()`・`marginal_effects()`の形は順序モデルと同じ。pickleも
  順序モデルと同じ形（`y`・`x`は`source_data`から作り直し、`categories`・`base_category`は状態に持つ）。

## 2. 内部実装

### 2.1 最適化

- パラメータは`(J-1)k`個。確率は対数空間（log-sum-exp）で計算し、スコアは`ScoreRows`で行ブロックごとに
  供給する。
- 標準化はLogitと同じ（切片ありは中心化と尺度、切片なしは尺度だけ）を方程式ごとに適用し、共分散の
  逆変換は同じ変換行列を全ブロックの両側に掛ける。
- 初期値は傾き0、切片は`ln(n_j / n_base)`（切片だけのモデルの厳密解）。切片なしは全て0。
- `tol`のdocstringに書く`bfgs`/`lbfgs`と`newton`の差の目安`4e-6`は、検証シナリオの実測の最大
  （`3.5e-6`）に基づく。

### 2.2 推論と適合度

- 小標本補正の`k`は総パラメータ数`(J-1)k`。`hc1`・`opg`・`cluster`は`n > (J-1)k`を要求し、クラスター数は
  傾きの総数`(J-1)(k - k_constant)`より多いことを要求する。
- `df_model = lr_df = (J-1)(k-1)`、`df_resid = n - (J-1)k`、AIC・BICは総パラメータ数。
  `include_intercept=False`でも同じ式にする（Logitと同じ。`x`で定数が作れない限り帰無モデルは入れ子で
  ない、という注意は公開ページに書く。`(J-1)(k-1) = 0`なら`lr_df`は`None`）。
- 定数の`y`は、切片の有無に依らず、相対閾値ではなくカテゴリの数で判定する（順序モデルと同じ理由）。
- 限界効果は共通骨格`g = w·β_m`の形にならないので、ヤコビアンは`multinomial_logit/marginal_effects.rs`で
  作り、デルタ法と推論統計量の組み立て（`marginal_effects_from_jacobian`）だけを共有する。

### 2.3 分離検出

有限の最尤推定量が無い条件と行の作り方は`separation/multinomial.rs`のモジュールdoc。LPの変数は
`(J-1)k`個で、行は観測ごとに`J-1`本。閾値は他のモデルと同じ`1e-6`（区間で分かれるデータに重なりを
足すと、重なり`1e-3`以上は分離なし、`1e-7`以下は分離あり）。

**多項ロジットだけ双対の形（`separation/dual_simplex.rs`の`DualSimplex`）で解く。** 2値・順序モデル・
Tobitは`DenseSimplex`のまま。

- **理由**: `DenseSimplex`（主問題を毎回解き直す）は、多項の大きさでは遅い。180変数（`J=10`・`k=20`）で
  分離の無い`n=10,000`が約2秒、境界に近いデータは十数秒以上、全観測の完全分離は`n=100,000`で約400秒。
  270変数なら8秒、540変数なら約600秒。制約生成の定数を変えても改善しない。
- **全モデルは置き換えない**: 悪条件（ほぼ同じ列がある）のデータでは、`DenseSimplex`より失敗が多い。
- **双対の形**: `λ ≥ 0`で`Σ τ_r λ_r + ‖c + U'λ‖₁`を最小化する（`U`は単位長の行、`c`は行の和）。単体乗数の
  符号を反転したものが主問題の解`θ`。基底の逆行列（変数の数の正方行列）を持つ改訂単体法で、定期的に
  再分解する。制約の追加は列の追加なので、前の基底から解き続けられる（このため、1つのLPを解く
  `LinearProgramSolver`トレイトには乗せない）。
- **数値の工夫**: `τ_r`は`DenseSimplex`の右辺の摂動と同じ大きさ（付けないと、ほぼ分離を分離とする境界が
  変わる）。`c`の成分に`1e-9`級の摂動を足す（`c`の多くが0だと最初の基底が退化して終わらない）。最適と
  判定した基底の`λ`が非負であることを確かめる（確かめないと、最適でない解で「分離なし」と判定しうる）。
- **作業集合の定数は2値・順序と別**: 最初の作業集合は`max(4p, 256)`行、1ラウンドに足すのは`max(64, p)`本
  （`p`は変数の数）。2値・順序の定数（128行・64本）のままだと遅く、行数の上限も超える。
- **切片ありでは行を中心化する**: 分離の有無は変わらず、平均の大きい列があっても見逃さない
  （理由は[`logit-spec.md`](./logit-spec.md)3.2節）うえに速い（`n=10,000`で2.8秒→0.5秒）。
- **性能（releaseビルド、1スレッド）**: 180変数は`n=1,000〜100,000`で0.5〜1.7秒（完全分離の
  `n=100,000`だけ3.4秒）。分離の無い`n=10,000`は、270・360・540・720変数で3・8・39・108秒。完全分離の
  `n=10,000`は、270・360・540変数で7・18・90秒。
- **判定の確認**: 全制約のLP（scipyのHiGHS）と56件で一致。

**数値的に完了しないときは`DenseSimplex`で解き直す（変数150個まで）。** 失敗したときだけ解き直し、
解き直しも失敗するか、変数が151個以上なら`SEPARATION_CHECK_FAILED`。

- **下の2つの表の`DenseSimplex`の数値の条件**: 比検定に同点の許容幅`1e-15`を置いていた時点の実測で、
  現在の厳密比較（[`logit-spec.md`](./logit-spec.md)3.2節）では測り直していない。
- **失敗の頻度**: `J`と説明変数の数を6通り、`n`は200と2,000、傾きの強さ4通り、種3つ（変数9〜88個、
  各約110件）。表は元の列とほぼ同じ列を足し、その相対差を変えたもの。

  | 相対差 | `DualSimplex`の失敗 | `DenseSimplex`の失敗 | 両方の失敗 |
  |---|---|---|---|
  | 同じ列なし | 0 | 0 | 0 |
  | `1e-5` | 7 | 1 | 0 |
  | `1e-6` | 14 | 0 | 0 |
  | `1e-7` | 17 | 0 | 0 |
  | `1e-8` | 23 | 0 | 0 |

  どちらも失敗しなかったケースの判定は一致した。別の格子（3,456件、変数63個以下）では両方の失敗が9件
  あり、すべてほぼ同じ列があるデータだった。`SEPARATION_CHECK_FAILED`は無くならない。`DualSimplex`の修復策
  （負の`λ`の入れ替え・許容幅の緩和・摂動を変えた解き直し）は、残る失敗があるので採らない。
- **上限の根拠**（`J=10`・`n=2,000`、相対差`1e-8`の解き直し）: 件数が少ないので上限は目安。

  | 変数 | 解き直した件数 | 成功 | 解き直しの時間 |
  |---|---|---|---|
  | 90・108 | 7 | 7 | 0.2〜1.6秒 |
  | 144 | 2 | 2 | 3〜46秒 |
  | 180 | 1 | 0 | 141秒で失敗 |
  | 288 | 1 | 0 | 971秒で失敗 |

## 3. テスト

- 主リファレンスはstatsmodels `MNLogit`、クロスチェックはR `nnet::multinom`＋`sandwich`＋
  `marginaleffects`。参照実装ごとの扱い（基準カテゴリの振り直し、帰無対数尤度の閉形式、`nnet`の
  Newtonの仕上げ等）は`benchmark/nonlinear/references/multinomial.py`と`run_multinom_crosscheck.R`に書く。
  利用者向けの説明は[`docs/guide/verification-details.md`](../guide/verification-details.md)。
- statsmodels（0.15.0）の`hc1`は`hc0`と同じ値なので、`hc1`はRと、`hc0`に`n/(n-p)`を掛けた値で照合する。
- 参照値との照合は絶対誤差の下限を置かない。`scale_variance`の係数は約`1e-7`、限界効果は約`1e-9`で、
  下限があると照合が効かない。
- 既定の`tol`の`newton`は、相関の強い設計や係数の多い設計で最尤点の手前に止まるので、
  `moderate_multicollinearity`・`high_condition_number`・`k_max`・`many_regressors`は`tol=1e-8`で照合する
  （`tests/support/nonlinear/_multinomial_checks.py`の`TIGHT_TOL_SCENARIOS`）。
- 許容誤差は`multinomial_logit_reference`・`multinomial_logit_solver`・`multinomial_logit_crosscheck`・
  `multinomial_logit_api`（実測値と根拠は`tests/support/common/_tolerances_nonlinear.py`）。
- **実データはWooldridge `alcohol`の`status`**（就業状態の3カテゴリ、n=9,822）。順序の無いカテゴリの
  定番である`keane`は、Pythonの`wooldridge`パッケージに無い。個体や州の列が無いので、クラスターは
  年齢（35群）で作る疑似的なグループ。
- 分離検出は、engineの単体テストで制約生成の判定を全行を一度に解いた判定と照合する
  （`separation/multinomial.rs`の`matches_solving_with_all_rows_at_once`）。

性能比較は`docs/performance/multinomial_logit.md`。

## 4. 未実装

- IIA仮定の検定（Hausman-McFadden等）。
- 選択肢ごとに値が違う説明変数（条件付きロジット）。
