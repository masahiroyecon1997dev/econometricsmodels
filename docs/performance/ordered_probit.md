# OrderedProbit: パフォーマンス比較（statsmodels）

`OrderedProbit(...).fit()`（Rust engine + PyO3）とリファレンス実装 statsmodels（`OrderedModel`、`distr="probit"`）の実行時間・メモリ使用量比較の記録。CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けることが目的。

再実行可能なスクリプトは`performance/compare_ordered_probit.py`（手法非依存の計測ハーネス`performance/_perf_harness.py` ＋ OrderedProbit固有アダプタ、コミット対象）。生の計測結果JSONはコミットしない（`.gitignore`の`docs/performance/results/*.json`参照）。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の[Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## 計測方法

リンク（`distr="probit"`・`link="probit"`）以外は`ordered_logit.md`「計測方法」と同じ（リファレンスが数値微分であること、計測範囲の対称性、計測に含めないもの、cov_typeの範囲と`opg`・`hc1`をengine単独で測る理由、スイープ軸）。`compare_ordered_probit.py`は`compare_ordered_logit.py`の複製で、Logit/Probitの性能比較と同じく共通化していない。OrderedProbit固有の点・実測値は以下。

- **最適化器と収束条件**: engine・statsmodels とも Newton-Raphson、収束条件は両者の既定値（OrderedLogitと同じ）。
  - 正確性検証のアダプタ（`benchmark/nonlinear/references/ordered.py`）の `tol=1e-14` は性能比較でも使わない。数値 Hessian のノイズでパラメータ変化が `1e-14` を下回らず、n=10,000・k=5・K=4 でも200反復で収束しない（約16.5秒、`converged=False`）。OrderedLogit は n=10,000 なら67反復で収束し、収束しなかったのは n=100,000 なので、probit の方が厳しい。
  - 既定の `tol` で、収束点が揃っていることを確認した（2026-11-29、devcontainer、`baseline`・k=5・K=4・seed=42）: engine 5反復・statsmodels 6反復で、傾きの最大相対差は n=10,000 で約2.1e-9、n=100,000 で約1.3e-9、対数尤度の差は絶対値で1e-10未満（n=100,000 で約1.5e-11）。k=20 でも同様（engine 6反復、statsmodels 7反復、傾きの差約3.1e-9）。
- **method（オプティマイザ）**: `bfgs`/`lbfgs` は method 軸（classical・k=5・n=100,000）で、statsmodels も同名の method（既定の収束条件）で測る。
  - **statsmodels の bfgs/lbfgs は engine より手前で止まるが、OrderedLogit ほどではない**（2026-11-29、n=100,000・k=5・K=4・seed=42）: engine newton の解に対して、statsmodels は bfgs で傾きの最大相対差約8.2e-7・対数尤度の差約−9.2e-8、lbfgs で約1.1e-5・約−1.2e-6（いずれも `converged=True`）。OrderedLogit の statsmodels（bfgs 約1.8e-4、lbfgs 約1.7e-5）より小さい。engine の bfgs/lbfgs は約2e-9 以内。method 軸の statsmodels の時間は、緩い停止条件の分だけ短く出ている。
- **statsmodels の比較の上限**: statsmodels は n=100,000 で1回の fit が約5.5秒（OrderedLogit は約4秒）で、n=1,000,000 は n に比例するとして約55秒になるため、比較は n=100,000 までにした（OrderedLogit・Probit と同じ形）。

## 設計判断

- **スクリプトは `compare_ordered_logit.py` の複製**: 共有部品（アダプタを作る関数をリンクとクラスで引数化する等）にすると `performance/` に初めて手法間の共有が入る。Logit/Probit の性能比較は複製で、ファイルの大半は手法ごとに実測値が違う docstring のため、複製にした。
- **K（カテゴリ数）の軸は設けない**: OrderedLogit と同じ理由（`ordered_logit.md`「設計判断」）。engine の時間が K にほぼ依らないことは、probit でもスポット計測で確かめた（下記「考察」）。
- **分離のLPの内訳は恒常的には測らない**: OrderedLogit と同じ。一時的な計測コード（コミットしていない）で一度だけ測り、下記「考察」に記録した。
- **反復回数の上限（`max_n_iter`）は7**: OrderedLogit と同じ値。下記「既知の限界」のとおり、OrderedLogit と違い戻し実験から決めた値ではない。

## 考察（結果表の外に残す、機構・経緯の記録）

数値は 2026-11-29 の devcontainer（WSL2）での単発のスポット計測（release ビルド、1スレッド固定、`baseline`・k=5・seed=42）。CI の値ではなく、比の目安としてのみ使う。

- **分離のLPのコスト**: `verify_no_ordered_separation` の前後に計時を入れて測った。n=1,000,000・K=4 で **約0.11秒**（fit 全体の約1.7秒の約6%）、n=100,000 で約0.009秒（約0.16秒の約6%）、n=1,000,000・K=30 で約0.14秒（fit 約1.9秒）。LP はリンクに依らない（行は `x` とカテゴリだけから作る）ので、OrderedLogit（約0.11秒）と同じ大きさになる。ハーネスで測ったピークRSS（ワーカープロセス全体）は n=200,000 で約200〜210MB（単発の計測で約199MB・約212MB）、n=1,000,000 で約390MB。
  - この項の秒数・割合・ピークRSSは分離検査を速くする前の実装の値（変更後の分離検査の時間は`docs/spec/logit-spec.md`3.2節にあり、順序モデルは n=1,000,000・K=4 のみ）。
- **K への依存**: engine は n=10,000 で K=4 / 10 / 30 が約0.014 / 0.020 / 0.020秒、n=100,000 で約0.16 / 0.18 / 0.20秒（いずれも5反復）。statsmodels は n=10,000 で K=4 / 10 が約0.53 / 1.45秒。傾向は OrderedLogit と同じ。
- **n=1,000,000 の engine**: 約1.6〜1.7秒（5反復）。OrderedLogit の記録（約2.2秒、`ordered_logit.md`）より短く、`ln Φ` の評価（`erfc`）が `ln` のロジスティックより重いことは時間の差に現れていない。別セッションの計測なので比較は目安。Probit（2値、約0.9秒）との差は OrderedLogit と同じく未調査（`ordered_logit.md`「今後の検討事項」）。
- **反復回数の上限を決めるための戻し実験**: OrderedLogit と同じく、補償和（`ordered_log_likelihood` の `compensated_sum`）と `BelowCostResolution` の分岐を、一時的なコードで環境変数により個別に無効化して n=1,000,000・newton を測った。現状は5反復・約2.2秒、補償和だけ戻すと5反復・約2.2秒、`BelowCostResolution` だけ戻すと5反復・約2.2秒、両方戻すと **5反復・約2.6秒**。同じビルドで OrderedLogit は両方戻すと5→10反復になり、スイッチが効いていることを確かめた。n=200,000（seed=42）でも両方戻して5反復のまま。seed を変えた n=1,000,000 では、seed=1・3 が5反復のまま、seed=2 だけ6反復・約6.4秒（現状は5反復・約2.1秒）だった。この実験の時間は、上の「n=1,000,000 の engine」と別のビルド・セッションのもの。
- **method軸**: engine は bfgs 12反復・lbfgs 10反復（newton 5反復）で、時間は newton の約1.6〜1.8倍（n=100,000 で newton / bfgs / lbfgs が約0.16 / 0.27 / 0.24秒、n=1,000,000 で約1.7 / 2.8 / 2.5秒）。statsmodels は n=100,000 で newton / bfgs / lbfgs が約5.5 / 2.2 / 1.9秒で、OrderedLogit と同じく quasi-Newton の方が速い（一部は上記「計測方法」の緩い停止条件による）。

## 既知の限界

- **数値微分との比較**: OrderedLogit と同じく、速度比は Rust 化と解析微分の寄与が混ざった値（`ordered_logit.md`「既知の限界」）。
- **反復回数の上限（`max_n_iter`）は、補償和と `BelowCostResolution` の退行を検知しない**: n=1,000,000・newton の `n_iter` が7を超えると benchmark ジョブが失敗する（実測5）が、上記「考察」の戻し実験のとおり、両方戻してもこの点（seed=42）では5反復のままで、時間が約1.2倍になるだけ。時間は共有ランナーで揺れるので上限の対象にしていない。上限は、反復数が倍になるような粗い退行（OrderedLogit の両方戻しの5→10反復に当たるもの）の捕捉と、大標本での収束の確認のために OrderedLogit と同じ実測+2で置いている。この2つの対応の回帰ガードは、engine の単体テスト（`common/optimizer/newton/tests/stall.rs` 等）と、OrderedLogit・Probit・Tobit の `max_n_iter` が担う（コストの総和 `ordered_log_likelihood` と Newton のステップは順序モデルの両リンクで共有しているので、OrderedLogit のガードが共有部分の退行を捕まえる）。ガードの点を seed=2 に替える・足すことはしなかった（6反復は実測+1で、誤検知の余裕が無い）。誤検知したときは、上限を上げる前に CI 上の実測 `n_iter` を確認すること（実測値は devcontainer のもので、CI の ubuntu-latest では未測定）。bfgs/lbfgs は対象外。
- **大標本ガードの限界**: 単一 seed（42）・リリース単位で発火・silently-wrong な収束は対象外、の3点は `compare_tobit.py`「## n 軸の大標本点」と同じ。
- **statsmodels との比較は n=100,000 まで**: n=1,000,000 は engine 単独（上記「計測方法」）。
- その他は `ols.md`「既知の限界」と共通。特に engine・statsmodels とも1スレッドに固定しており、数値は「シングルスレッドでの計算コア効率」である。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_ordered_probit --repeats 3 \
    --output docs/performance/results/ordered_probit.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/ordered_probit.json
```

## 今後の検討事項

- **n=1,000,000 で Probit（2値）より長くかかる理由**: OrderedLogit と共通（`ordered_logit.md`「今後の検討事項」）。核（`common/ordered/`）を共有しているので、調べるときは両リンクで測る。
- **engineのマルチスレッド線形代数の不安定性**: OLSと共通。
