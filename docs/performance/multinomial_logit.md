# MultinomialLogit: パフォーマンス比較（statsmodels）

`MultinomialLogit(...).fit()`（Rust engine + PyO3）とリファレンス実装 statsmodels（`MNLogit`）の実行時間・メモリ使用量比較の記録。CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けることが目的。

再実行可能なスクリプトは`performance/compare_multinomial_logit.py`（手法非依存の計測ハーネス`performance/_perf_harness.py` ＋ MultinomialLogit固有アダプタ）。生の計測結果JSONはコミットしない（`.gitignore`の`docs/performance/results/*.json`参照）。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の[Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## 計測方法

`docs/performance/ols.md`「最重要の教訓」「計測方法」と共通（releaseビルド必須・`tracemalloc`不採用・サブプロセス隔離・スレッド数を1に固定・polars→pandas変換は計測区間外・ウォームアップ1回＋`repeats`回の中央値）。軸の取り方・大標本点は`ordered_logit.md`と同じ形。MultinomialLogit固有の点は以下。

- **計測範囲の対称性と`llnull`**: 他の手法と同じく、statsmodels の遅延評価プロパティ（`llf`/`llnull`/`llr`/`llr_pvalue`/`prsquared`/`aic`/`bic`）にアクセスする。`MNLogit`の`llnull`は切片だけのモデルを数値最適化で推定し直すので、statsmodels の時間の大半になる（engine はカテゴリの度数から閉形式で求める）。下記「考察」の内訳を参照。
- **最適化器と収束条件**: engine・statsmodels とも Newton-Raphson で、収束条件は両者の既定値（engine 5反復、statsmodels 6反復。`n=10,000`〜`1,000,000`・`J=4`・`k=5`で対数尤度は小数6桁まで一致）。
- **bfgs/lbfgs**: statsmodels は engine より手前で止まる。`n=100,000`・`k=5`・`J=4`で、engine newton との係数の最大相対差は statsmodels の bfgs が`2.0e-4`・lbfgs が`4.1e-4`、engine の bfgs/lbfgs は`2e-7`以下。method軸の statsmodels の時間は、緩い停止条件の分だけ短く出ている。反復数は engine の bfgs 16・lbfgs 15（newton 5）。

## スイープ軸

軸の定義は`compare_multinomial_logit.py`のdocstringが正本。判断の理由だけを残す。

- **n・k・cov軸は`J=4`で固定する**: 合成データの既定で、ハーネスに`J`の軸は無い。
- **`J=10`の2点をmethod軸に置く**: `J=4`だけでは退行が見えない経路があるため。特に分離検出は、`J=4`・`k=5`・`n=100,000`では時間の約2%で、2倍遅くなっても退行チェックの閾値（1.2倍）に届かない。`J=10`・`k=20`・`n=10,000`（係数189個）では約55%を占める。`J=10`・`k=5`の点は、方程式が9個のときの勾配・Hessianを見る。`J=3`は`J=4`と同じ経路なので置かない。
- **method軸に大きさの違う点を置くための改修**: 係数の多い点は`k`と`n`が代表点と違うので、ハーネスに`PerfAdapter.method_sizes`を足し、結果表は該当する手法だけ`n`・`k`の列を出す。
- **`ten_categories_many_regressors`は engine 単独**: statsmodels はこの大きさで数GBのメモリを使う（開発機で約6GB）。
- **限界効果は計測しない**: どの手法の性能比較も`fit()`だけを測る。

## 考察（結果表の外に残す、機構・経緯の記録）

数値は 2026-12-27 の devcontainer（WSL2、releaseビルド、1スレッド、`baseline`・seed=42）のスポット計測。同じ機械で他の作業が動いていて、同じ点が2倍程度ばらついたので、CI の値ではなく比の目安としてのみ使う。

- **帰無モデルを除いた本体の推定は、`J=4`では engine のほうが遅い**（`fit()`の最小値と、`llnull`にアクセスしない statsmodels の最小値。同じプロセスで`n=10,000`は15回、`100,000`は7回。statsmodels は`sm.MNLogit(y, sm.add_constant(X)).fit(method='newton', disp=0)`。ハーネスの軸には無いスポット計測）:

  | J | n（k=5） | engine | statsmodels（`llnull`なし） |
  |---|---|---|---|
  | 4 | 10,000 | 0.112秒 | 0.023秒 |
  | 4 | 100,000 | 0.886秒 | 0.256秒 |
  | 10 | 10,000 | 0.063秒 | 0.109秒 |
  | 10 | 100,000 | 0.701秒 | 2.481秒 |

- **`llnull`の時間**（別の時点の計測なので、上の表とは値がずれる。`fit`は3回の中央値、`llnull`は`fit`の結果に最初にアクセスした1回）:

  | J | n | k | engine | statsmodels `fit` | statsmodels `llnull` |
  |---|---|---|---|---|---|
  | 4 | 100,000 | 5 | 0.996秒 | 0.435秒 | 2.668秒 |
  | 4 | 1,000,000 | 5 | 15.9秒 | 5.16秒 | 28.5秒 |
  | 4 | 10,000 | 20 | 0.233秒 | 0.070秒 | 0.173秒 |
  | 10 | 100,000 | 5 | 0.688秒 | 2.130秒 | 36.2秒 |
  | 10 | 10,000 | 20 | 0.392秒 | 0.472秒 | 5.87秒 |

  2値の Logit（`n=100,000`・`k=5`）でも engine 0.087秒・statsmodels `fit` 0.045秒・`llnull` 0.090秒で、本体の推定は statsmodels のほうが速い（`logit.md`の「計測範囲の対称化が効く手法」）。多項ロジットは`llnull`の割合がより大きい。
- **engine の時間の内訳**（一時的な計時コード。コミットしていない）: `J=4`では大半がソルバー（コスト・勾配・Hessianの評価）で、分離検出は`n=1,000,000`でも14秒中0.19秒。`n=10,000`ではコスト10回・勾配6回・Hessian6回の評価があり、どれも観測を走査して確率を計算し直す。
- **`J=4`が`J=10`より遅い**: 上の表のとおり、係数が少ない`J=4`のほうが時間がかかる。原因は調べていない。
- **限界効果**（`marginal_effects()`、engine のみ）: `J=4`・`k=5`で`n=10,000`が約0.013秒、`100,000`が約0.2秒、`1,000,000`が約2秒。`J=10`・`n=100,000`は約1秒。

## 既知の限界

- **速度比の読み方**: 公開ページの速度比は、帰無モデルの統計量を含む「同じ出力を得るまでの時間」の比で、推定の計算コアだけの比ではない。
- **反復回数の上限（`max_n_iter`）は7**: n=1,000,000・newton の`n_iter`（実測5）が7を超えると benchmark ジョブが失敗する。先行する非線形の手法が上限の根拠にしている2つ（対数尤度の補償和と`BelowCostResolution`の分岐）を一時的に無効にしても、`n_iter`は5のままだった（時間は、両方を無効にすると約11.4秒→約15.3秒）。この上限が捕まえるのは、二次収束が崩れて反復が増える退行で、そうした退行を実際に起こして超えることまでは確かめていない。
- **退行チェックに現れないもの**: 限界効果、分離検出が数値的に完了せず`DenseSimplex`で解き直す経路（ほぼ同じ列があるデータ）。版の比較は、基準の版に本スクリプトが入った次のリリースから効く。
- **`ten_categories_many_regressors`には比較相手が無い**: statsmodels はこの大きさで約6GBのメモリを使うので測らない（時間は`fit`と`llnull`で約6秒で、理由ではない）。
- **大標本ガードの限界**: 単一 seed（42）・リリース単位で発火・silently-wrong な収束は対象外、の3点は`compare_tobit.py`「## n 軸の大標本点」と同じ。
- **statsmodels との比較は n=100,000 まで**: n=1,000,000 は engine 単独（statsmodels は`llnull`を含めて1回数十秒かかるため）。
- その他は`ols.md`「既知の限界」と共通。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_multinomial_logit --repeats 3 \
    --output docs/performance/results/multinomial_logit.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/multinomial_logit.json
```

## 今後の検討事項

- **engine の本体の推定の高速化**: `J=4`で statsmodels より3〜5倍遅い。反復ごとに観測を1行ずつ走査して確率を計算し直すのが時間の大半なので、確率の計算のまとめ方（指数関数のベクトル化、コスト・勾配・Hessianでの再利用）と、`J=4`が`J=10`より遅い原因を調べる。
