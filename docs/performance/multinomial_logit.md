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
- **`J=10`の2点をmethod軸に置く**: `J=4`だけでは退行が見えない経路があるため。特に分離検出は、`J=4`・`k=5`・`n=100,000`では時間のごく一部で、2倍遅くなっても退行チェックの閾値（1.2倍）に届かない。`J=10`・`k=20`・`n=10,000`（係数189個）では大きな割合を占める（開発機の内訳計測による。CI では未確認）。`J=10`・`k=5`の点は、方程式が9個のときの勾配・Hessianを見る。`J=3`は`J=4`と同じ経路なので置かない。
- **method軸に大きさの違う点を置くための改修**: 係数の多い点は`k`と`n`が代表点と違うので、ハーネスに`PerfAdapter.method_sizes`を足し、結果表は該当する手法だけ`n`・`k`の列を出す。
- **`ten_categories_many_regressors`は engine 単独**: statsmodels はこの大きさで数GBのメモリを使う（開発機で約6GB）。
- **限界効果は計測しない**: どの手法の性能比較も`fit()`だけを測る。

## 考察（結果表の外に残す、機構・経緯の記録）

速度に関する数値は CI（`benchmark_performance.yml`、GitHub Actions の共有ランナー、releaseビルド、1スレッド、`baseline`・seed=42）の計測を使う。開発機（devcontainer）では同じ点が CI の数倍かかり、大小関係まで変わったことがあるので、結論に使わない。

- **Intel の開発機で`J=4`が数倍遅かった原因は、faer のカーネルが`vzeroupper`を呼ばないこと**（対策済み）。faer 0.24.4 の行列積は`M·N·K > 4096`で`private-gemm-x86` 0.1.22 のアセンブリのカーネルを通り、AVX の上位を使用中のまま戻る（上流の[sarah-quinones/gemm-x64-v2 の 3 番](https://github.com/sarah-quinones/gemm-x64-v2/issues/3)、2026-12 時点で未解決）。直後の行ごとのループの`exp`と SSE 命令が遅くなる。推定値は変わらない。CI（AMD EPYC）では再現しないので、この項目だけは開発機（Intel Core 7 150U、releaseビルド、engine のみ）の値を残す。対策の前後の`fit`（21回の最小値）は、`J=4`（`n=10,000`〜`1,000,000`、`k=5`・`20`）で2.2〜3.2倍の差（例: `n=100,000`・`k=5`で0.642秒→0.287秒）、`J=10`は変化なし。倍率は回によって大きく変わり、別の回では約6倍だった（同じ点で1.397秒→0.228秒）。コアの種類が混在する CPU の仮想環境であることが原因とみているが、確かめていない。
  - `J=3`〜`9`が影響を受け、`J=10`は受けなかった。作業用の配列（`J`個の`f64`）の確保が、80バイトでは glibc の`memset`（`vzeroupper`を含む）を通るため。
  - 対策は`shared::avx_state::clear_upper_avx_state`を、多項ロジットの行列積の直後に呼ぶ。依存にパッチを当てて同梱する案は、他の手法（OLS（`hac`を含む）・WLS・IV・GMM・FE・RE・FE-IV・Logit・Tobit、`n=100,000`。`dk`・Probit・順序モデル・Heckman は未計測）の`fit`でパッチの有無の差が出なかったので採らなかった。状態を見るテストは、`XGETBV(1)`で判定できない環境では何も検査せずに通る。faer の版を上げるときは、上流の修正が入ったかを確かめて、入っていればこの呼び出しを外せる。
- **帰無モデルを除いた本体の推定は、`J=4`では engine のほうが遅い**。内訳は通常の軸に無いので、一時ブランチで`sm.MNLogit.fit`を包んで本体と帰無モデルを分けて測った（run 52083615739、AMD EPYC 9V74・4 vCPU。`n=1,000,000`と`J=10`は3回、他は5回の中央値。全ケースを1プロセスで表の順に実行し、statsmodels の`fit`は定数列の追加を計測区間に含めない。スクリプトはリリースブランチに入れていない）:

  | 対象 | J | n | k | cov_type | engine | statsmodels `fit` | statsmodels `llnull` |
  |---|---|---|---|---|---|---|---|
  | MNLogit | 4 | 10,000 | 5 | classical | 0.023秒 | 0.012秒 | 0.073秒 |
  | MNLogit | 4 | 100,000 | 5 | classical | 0.236秒 | 0.135秒 | 1.628秒 |
  | MNLogit | 4 | 100,000 | 5 | hc0 | 0.246秒 | 0.156秒 | 0.859秒 |
  | MNLogit | 4 | 100,000 | 5 | cluster | 0.247秒 | 0.158秒 | 0.861秒 |
  | MNLogit | 4 | 1,000,000 | 5 | classical | 2.404秒 | 1.945秒 | 11.317秒 |
  | MNLogit | 4 | 10,000 | 20 | classical | 0.051秒 | 0.043秒 | 0.088秒 |
  | MNLogit | 10 | 100,000 | 5 | classical | 0.671秒 | 0.654秒 | 14.380秒 |
  | MNLogit | 10 | 10,000 | 20 | classical | 0.331秒 | 0.306秒 | 2.073秒 |
  | Logit | 2 | 100,000 | 5 | classical | 0.060秒 | 0.017秒 | 0.027秒 |
  | Logit | 2 | 1,000,000 | 5 | classical | 0.678秒 | 0.300秒 | 0.332秒 |

  2値の Logit はこの差がより大きい。なお`compare_logit.py`の statsmodels は formula（`smf.logit`）で組み立てて計測区間に含めるので、ここの`sm.Logit`の時間より長く出る。
- **`llnull`は`MNLogit`の時間の大半**: statsmodels は帰無モデルを Nelder-Mead で解き直す（`J=10`では1,000回を超える反復）。
- **statsmodels の時間は classical が hc0・cluster の約2倍**: 点ごとに別プロセスで測る本体の比較（run 52080244324、`n=100,000`）で classical 1.95秒・hc0 0.91秒・cluster 0.94〜1.02秒。上の内訳では差は`llnull`の Nelder-Mead の時間にあり、反復数・関数評価数は同じ（116回・214回）。内訳は実行順を入れ替えていないので、cov_type そのものの影響かプロセスの状態の影響かは分からない。
- **engine の時間の中身**: `J=4`・`n=10,000`ではコスト10回・勾配6回・Hessian6回の評価があり、どれも観測を走査して確率を計算し直す。

## 既知の限界

- **速度比の読み方**: 公開ページの速度比は、帰無モデルの統計量を含む「同じ出力を得るまでの時間」の比で、推定の計算コアだけの比ではない。
- **反復回数の上限（`max_n_iter`）は7**: n=1,000,000・newton の`n_iter`（実測5）が7を超えると benchmark ジョブが失敗する。先行する非線形の手法が上限の根拠にしている2つ（対数尤度の補償和と`BelowCostResolution`の分岐）を一時的に無効にしても、`n_iter`は5のままだった。この上限が捕まえるのは、二次収束が崩れて反復が増える退行で、そうした退行を実際に起こして超えることまでは確かめていない。
- **退行チェックに現れないもの**: 限界効果、分離検出が数値的に完了せず`DenseSimplex`で解き直す経路（ほぼ同じ列があるデータ）。版の比較は、基準の版に本スクリプトが入った次のリリースから効く。
- **`ten_categories_many_regressors`には比較相手が無い**: statsmodels はこの大きさで約6GBのメモリを使うので測らない（時間は CI で`fit`と`llnull`を合わせて約2.4秒で、理由ではない）。
- **大標本ガードの限界**: 単一 seed（42）・リリース単位で発火・silently-wrong な収束は対象外、の3点は`compare_tobit.py`「## n 軸の大標本点」と同じ。
- **statsmodels との比較は n=100,000 まで**: n=1,000,000 は engine 単独（statsmodels は`llnull`を含めて1回10秒以上かかるため）。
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

- **engine の本体の推定の高速化**: 帰無モデルを除くと`J=4`で statsmodels の1.2〜1.9倍の時間がかかる（2値の Logit はさらに差が大きい）。反復ごとに観測を1行ずつ走査して確率を計算し直すので、確率の計算のまとめ方（指数関数のベクトル化、コスト・勾配・Hessianでの再利用）を調べる。
