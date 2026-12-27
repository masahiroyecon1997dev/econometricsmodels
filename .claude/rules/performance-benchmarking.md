---
paths:
  - performance/**/*
  - docs/performance/**/*
---

# 性能比較（performance/）

## パフォーマンス比較（ベンチマーク）の方法論

- 実行時間・メモリ使用量を他ライブラリと比較する際は、**計測対象の処理範囲を対称に揃える**。比較対象ライブラリが遅延評価（lazy property）で結果を計算する設計の場合、計測コードでその結果に明示的にアクセスしないと、そのライブラリの計算コストが計測から漏れて不公平な比較になる（例: statsmodelsの`RegressionResults`は`rsquared`/`aic`/`bic`等をアクセス時に初めて計算する`cached_value`として実装している）。
- ベンチマーク作成時は、比較対象の実装がどのタイミングで何を計算するか（即時評価か遅延評価か）を事前に確認し、本実装（常に一括計算）と同じ処理範囲になるよう計測コードを書く。
- **入力形式の変換コストは計測区間の外に置く**。本パッケージの入力はpolarsだが、リファレンス実装（statsmodels/linearmodels）はpandas入力を前提とするため`polars.DataFrame.to_pandas()`が必要になる。これはリファレンス実装本体の処理ではなく変換コストなので、ウォームアップ・計測ループの外で1回だけ実施し、変換済みオブジェクトを各試行で使い回す（`performance/_perf_harness.py`の`_worker()`）。engine側はArrowゼロコピーでpolarsをそのまま渡すため変換は発生しない。
- **線形代数バックエンドのスレッド数を両者で揃える（1に固定する）**。engine（faer/rayon）とリファレンス実装（numpy/BLAS）でスレッドプールの挙動が異なり、多コア機・負荷下では競合で実行時間が単一スレッド時の数十倍に膨れ上がって計測が不安定になることを実測で確認した（OLSのclassical n=1,000,000で約0.15秒→3〜4秒）。ワーカーサブプロセスの環境変数（`RAYON_NUM_THREADS`/`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`等）で両者を1スレッドに固定し、「計算コアの効率」の比較をスレッドプール挙動の環境差から切り離す（`performance/_perf_harness.py`の`_SINGLE_THREAD_ENV`）。
- **性能比較は、既定の標準誤差でn軸・k軸を回し、標準誤差の種類（`cov_type`）はcov軸で全て測る**。正確性検証のようにcov_type×オプションの全組み合わせは網羅しないが、「最も重いcov_type」を実装時の軽い実測で手書き選定する方式は採らない（実装が変わるたびに順位が入れ替わり、選ばなかったcov_typeの劣化がどこにも現れないため）。
  - **n軸・k軸**: 既定の標準誤差（classical）だけ。n軸は10,000 / 100,000 / 1,000,000（リファレンスが大nで計測不能な手法は上限を下げ、engine単独の大標本点を足す）、k軸は5・20。
  - **cov軸**: 手法が対応する標準誤差を全て、固定のn（100,000）・k=5で測る（`PerfAdapter.cov_cases`）。clusterはクラスター数G（50 / n÷10）とクラスターの行の並び（random / sorted）の2×2で測る。パネル（FE/RE）のclusterは個体（`effects`の先頭の列）固定の1ケース。リファレンスに同等の標準誤差が無いもの（linearmodelsのHC2/HC3、statsmodels discrete modelの`opg`・`hc1`）は`CovCase.libraries`でengine単独にする。新しいcov_typeを手法に足したら、cov軸のケースも足す。
  - **method軸**: solver・estimatorの違いは代表点1つ。標準誤差と組になる変種（IVのGMMの重み行列・反復）はcov軸の`CovCase.method`/`variant`で測る。
  - 手法ごとに性能比較を1回は作成することは必須。公開ページ（`docs/guide/performance.md`）のサマリーは、既定の標準誤差の表と、cov軸の速度比マトリクス（手法×標準誤差の種類）を機械的に生成する。


## 退行チェック（前の版との比較）

- 性能の退行は、保存した過去の結果JSONではなく、同じマシンで基準の版（直前のリリースタグ）と現在の版を交互に測って判定する（`performance/_regression.py`。理由は`docs/spec/ci-cd-notes.md`「性能の退行チェック」）。
- ワーカーの引数（`--worker --library --cov-case --n --k --seed --repeats --method`）は、次のリリースの比較で現在のハーネスから旧版のワーカーを呼ぶ契約。名前を変える・必須の引数を足すときは、旧版を呼べるようにする（呼べないと比較できた点が0になりジョブが警告を出す）。
- `cov_case`のラベルとmethodの名前は版をまたいで同じ点を指す。意味を変えるときは名前も変える。
- 警告の仕分けは`perf-regression-triage`スキル。
