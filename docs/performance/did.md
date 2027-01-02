# DID: パフォーマンス比較（differences・diff-diff）

`DID(...).fit()`（Rust engine + PyO3）と、Callaway–Sant'Anna の推定量を持つ Python パッケージ `differences`・`diff-diff` の実行時間・メモリ使用量比較の記録。目的は、本実装の性能の退行を見つけることと、入力の検査を含めた `fit()` 全体の時間を他のパッケージと並べて示すこと。

再実行可能なスクリプトは `performance/compare_did.py`（共通ハーネス `performance/_perf_harness.py` ＋ DID 固有アダプタ）。生の計測結果 JSON はコミットしない（`.gitignore` の `docs/performance/results/*.json` 参照）。データの形・method 軸の条件・各ライブラリで呼ぶもの・値が一致しない条件は、スクリプトのモジュール docstring が正本。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の[Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## 比較先

- **`differences` と `diff-diff`**: どちらも共通ハーネスのプロセス内で呼べて、テスト依存に版を固定してある。`differences` は共変量の有無によらず本実装と同じ推定量を計算する。`diff-diff` は Rust の拡張を持ち、本実装に近い速さの比較先。
- **`diff-diff` を外さない**: 全体 ATT の定義、暦時間の集約の有無、共変量ありのパネルの式が本実装と違うが、外すと本実装が速くない条件が見えなくなりうる。違いは公開ページの「Known limitations」に書く。
- **R `did` は比較しない**: 正確性検証の主リファレンスだが、R は共通ハーネスのプロセス内計測に乗らず、CI への R と固定版パッケージの導入、R 側で時間を測る仕組みが要る。利用者が Python から選び替える相手でもない。

## 計測方法

`docs/performance/ols.md`「最重要の教訓」「計測方法」と共通（releaseビルド必須・`tracemalloc`不採用・サブプロセス隔離・スレッド数を1に固定・ウォームアップ1回＋`repeats`回の中央値）。DID 固有の点は以下。

- **n は行数、k は共変量の数**。共変量の有無で計算の経路が変わる（k>0 は二重頑健推定）ので、n 軸は k=0 と k=5 の両方で回す（`PerfAdapter.n_sweep_extra_k`）。公開ページのサマリーは、この2条件をそれぞれ参照実装ごとに1行にする。
- **期数は10に固定**（method 軸の `many_periods`・`rcs_many_periods` だけ50）。ハーネスの軸は n と k だけなので、(g,t) の数が変わる条件は method 軸で1点ずつ測る。
- **標準誤差**は `robust` と `cluster`（個体を50個にまとめた列）。cov 軸は共変量なしで測る。
- **cov 軸・method 軸は共変量なし**: 3者が同じ推定をする条件で比べる（共変量のあるパネルは `diff-diff` が別の式になる）。例外は method 軸の `rcs_covariates`（反復クロスセクションの二重頑健推定はパネルと別の計算経路なので、退行を見つけるために1点測る）。
- **`differences` は formula で指定する**: 性能比較は formula を使わない方針だが、`differences` には配列を渡す API が無い。文字列の解釈は計測区間に含まれる。
- **不均衡パネルは各個体の最初と最後の期を残して作る**: そうしないと `differences` が一部の個体を組み替えて、対照群と標本が本実装と違う。
- **`differences` の `as_repeated_cross_section` は常に明示する**: 省略すると、不均衡パネルは反復クロスセクション（セル平均の推定量）として推定され、本実装と別の計算を比べることになる。
- **参照実装の import は `fit_once` の中**: 参照実装が2つあるので、モジュールの先頭で import すると各プロセスのピーク RSS に他方が入る。他の手法のアダプタは参照実装を先頭で import するので、engine のプロセスのピーク RSS は手法間で条件が同じではない。
- **engine の結果の表は計測区間で読む**: 表は参照したときに Python の形へ変換されるので、参照実装が表を組み立てるのと揃える。

## 既知の限界

- **大きいパネルの共変量ありは `diff-diff` より遅い**: CIの計測（共変量5列）で、n=100,000は約1.3倍、n=1,000,000は約2.4倍の時間がかかる。原因は未調査。
- **(g,t) の数と群の数を変えた測定は1点だけ**: 処置される群は3つで固定し、期数を50にした条件で (g,t) が増える場合を見る。群の数が多い場合は測っていない。
- **共変量ありは `robust` だけで、反復クロスセクションは1点**: 不均衡パネル・クラスターと共変量の組み合わせ、`anticipation`、`relative_time="values"`、`pre_trend_test()` は測っていない。
- **`rcs_many_periods` は `differences` を測らない**: 反復クロスセクションは1回が長く、(g,t) が約5倍のこの条件はジョブの時間に見合わない見込み（CIでは未確認。期数10の`rcs`の値が目安になる）。
- その他は`ols.md`「既知の限界」と共通。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_did --repeats 3 \
    --output docs/performance/results/did.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/did.json
```

## 今後の検討事項

- **イベントスタディの共分散の密な行列**: 「抽出の単位 × 相対時点数」の行列を作る。パネルは行数の2倍程度に収まるが、反復クロスセクションは行数×相対時点数になる。CIの `rcs_many_periods`（100万行・50期）は engine が約1.0秒・830MB、`diff-diff` が約2.0秒・1.9GB（期数10の `rcs` の engine は約390MB）。この条件で参照実装より少ないので、作り方は変えない。
