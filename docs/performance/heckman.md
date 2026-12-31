# Heckman: パフォーマンス比較

`Heckman(...).fit()`（two-step と最尤推定。Rust engine + PyO3）の実行時間・ピークメモリの記録。**engine 単独の計測**で、
リファレンス実装との相対比較は行わない。engine の Heckman が軸ごとに「時間がかかりすぎていないか」
（絶対値・スケーリングの推移）を観察する。正確性の数値照合は`tests/nonlinear/test_heckman_reference.py`
（R `sampleSelection`）・`test_heckman_crosscheck.py`が担う。

再実行可能なスクリプトは`performance/compare_heckman.py`（手法非依存の計測ハーネス
`performance/_perf_harness.py`＋Heckman固有のアダプタ、コミット対象）。生の計測結果JSONはコミットしない
（`.gitignore`の`docs/performance/results/*.json`参照）。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の
> [Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。
> このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## engine 単独にした理由

- 正確性の参照実装は R `sampleSelection`だが、共通ハーネスは同じ Python プロセス内で`fit_once`を繰り返して
  測るので、R は測れない。R を測るには、ハーネスに R プロセスの経路を足し、CI に R と導入済みパッケージを
  加える必要がある。ピーク RSS も R の実行環境込みになり、同じ条件にならない。
- statsmodels 0.15.0 に Heckman は無い。
- statsmodels の Probit と OLS を自分でつなぐ形は採らない。2段階を反映した標準誤差を計算しない分だけ
  参照側の仕事が少なく、処理範囲が揃わない。標準誤差まで自分で書けば、参照実装ではなく自作のコードとの
  比較になる。

## 計測方法

`docs/performance/ols.md`「最重要の教訓」「計測方法」と共通（release ビルド必須・`tracemalloc`不採用・
サブプロセス隔離・スレッド数を1に固定・ウォームアップ1回＋`repeats`回の中央値）。Heckman固有の点は以下。

- **`k`と`n`の意味**: `k`はアウトカム式の説明変数の数。選択式はこれに除外制約の列を1つ足した`k + 1`個。
  `n`は選択されない行を含む全行数で、2段目が使うのは選択された行（約6割）だけ。
- **データ**: `benchmark/nonlinear/datasets.py`の`generate_heckman_scaling_dataset`。傾きを`1/√k`に比例させ、
  `k`を変えても選択率と当てはまりが変わらないようにした。`ρ = 0.6`で、`ρ̂`の丸めは起きない。
- **軸**: n軸は10,000 / 100,000と大標本点200,000 / 1,000,000、k軸は5・20、cov軸は`classical`・`hc0`・
  `hc1`・cluster 2×2と最尤推定の`opg`、method軸は選択式のProbitの`bfgs`・`lbfgs`と最尤推定の
  `mle_newton`（n=100,000の1点）。
- **反復回数の上限は持たない**: 選択式のProbitは`compare_probit.py`と同じソルバーで、そちらの
  `max_n_iter`（n=1,000,000）が同じ経路を検査する。大標本点で`fit()`が例外を投げればジョブは失敗する。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_heckman --repeats 3 \
    --output docs/performance/results/heckman.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/heckman.json
```

## 既知の限界

- 他パッケージとの速度比が無いので、「速い・遅い」はこの計測からは言えない。言えるのは、版の間の変化
  （退行チェック）と、n・k・`cov_type`に対する伸び方だけ。
- 単一のseedで、大標本の健全性は「例外が出ないこと」しか検査しない。
- 選択率は約6割の1通り。選択される行が少ないと2段目の仕事が減るので、時間の内訳は選択率で変わる。
- 最尤推定は、method軸の`classical`とcov軸の`opg`の2点だけで、n軸・k軸・`hc0`・`hc1`・clusterは
  測らない。サンドイッチとクラスターの経路の退行は、この計測では分からない。
- 反復回数の上限は最尤推定にも持たない。反復の増加は、前の版との時間の比でだけ分かる。
- 最尤推定は、生のNewtonステップが内点の極大に着かない標本で最適化をやり直すが、計測の
  データは1回目で着くので、やり直しの時間は測らない。

## 今後の検討

- 頑健な`cov_type`は、全行分の影響関数（`n × (k_w + k_z)`）と、その部品の行列を同時に持つ
  （`engine/src/nonlinear/heckman/cov.rs`の`sandwich_covariance`）。大標本でピーク RSS が問題になれば、
  行ブロックごとに積む形（`engine/src/nonlinear/common/cov.rs`の`ScoreRows`と同じ考え方）を検討する。
- 最尤推定は、選択式の分離の判定（LP）を2回実行する（`fit_mle`の冒頭と、初期値のProbitの中）。
  大標本で効くかは未計測。
