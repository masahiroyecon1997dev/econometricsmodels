# OrderedLogit: パフォーマンス比較（statsmodels）

`OrderedLogit(...).fit()`（Rust engine + PyO3）とリファレンス実装 statsmodels（`OrderedModel`、`distr="logit"`）の実行時間・メモリ使用量比較の記録。CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けることが目的。

再実行可能なスクリプトは`performance/compare_ordered_logit.py`（手法非依存の計測ハーネス`performance/_perf_harness.py` ＋ OrderedLogit固有アダプタ、コミット対象）。生の計測結果JSONはコミットしない（`.gitignore`の`docs/performance/results/*.json`参照）。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の[Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## 計測方法

`docs/performance/ols.md`「最重要の教訓」「計測方法」・`probit.md`と共通（releaseビルド必須・`tracemalloc`不採用・サブプロセス隔離・スレッド数を1に固定・polars→pandas変換は計測区間外・ウォームアップ1回＋`repeats`回の中央値）。軸の取り方・大標本点・method軸は`probit.md`と同じ形。OrderedLogit固有の点は以下。

- **リファレンスは数値微分**: statsmodels の `OrderedModel` は `GenericLikelihoodModel` のサブクラスで、スコアは `approx_fprime`、Hessian は `approx_hess` の数値微分（解析微分の経路は無い）。Hessian はパラメータ数 `p = k + K - 1` の2乗に比例する回数の対数尤度評価で作る。engine は解析的なスコア・Hessian なので、この比較には「Rust か Python か」と「解析微分か数値微分か」の両方が混ざる。前者だけを取り出せる解析微分のリファレンスは無い（R `MASS::polr` は共通ハーネスのインプロセス計測に乗らず、Hessian も数値微分の`optim`）。`k`軸で速度比が大きく開くのは主に後者による。
- **最適化器と収束条件**: engine・statsmodels とも Newton-Raphson（engine は`solver="newton"`、statsmodels は`method="newton"`）で、収束条件は両者の既定値（statsmodels は `tol=1e-8` のパラメータ変化、engine は勾配ノルム）。statsmodels の `OrderedModel.fit` の既定 `nm`（Nelder-Mead）は収束が遅く公平でないので使わない。
  - 正確性検証のアダプタ（`benchmark/nonlinear/references/ordered.py`）は statsmodels の `tol` を `1e-14` に締めているが、性能比較では使わない。数値 Hessian のノイズでパラメータ変化が `1e-14` を下回らず、n=100,000・k=5・K=4 では200反復しても収束しない（約158秒。n=10,000 では67反復・約4.9秒）。収束しない設定で時間を測っても意味が無い。
  - 既定の `tol` で、収束点が揃っていることを確認した（2026-11-29、devcontainer、`baseline`・k=5・K=4・seed=42）: n=10,000・100,000 とも両者5反復で、対数尤度の差は絶対値で1e-10未満（n=100,000 で約1.5e-11）だった。k=20・K=10 でも同様（engine 5〜6反復、statsmodels 5〜6反復）。
- **計測範囲の対称性**: engine は係数・標準誤差と同じ呼び出しで、対数尤度・閾値だけのモデルの対数尤度・尤度比統計量・そのp値・McFadden擬似R²・AIC・BIC まで常に一括計算する。statsmodels はこれらを遅延評価にしているので、`_fit_once_statsmodels` は `.fit()` 直後に `llf`/`llnull`/`llr`/`llr_pvalue`/`prsquared`/`aic`/`bic` へ明示アクセスする。2値モデルと違い、`OrderedModel` の `llnull` は再fitせず、開始値（観測された累積比率から作る閾値、傾きは0。閾値だけのモデルの MLE そのもの）での対数尤度を1回評価するだけなので、このアクセスで増える時間は小さい。engine が一括計算する標準誤差・z・p値・信頼区間に対応する statsmodels の `bse`/`pvalues`/`conf_int` は、共分散行列から O(p) で作るだけで数秒の fit に対して無視できるので、アクセスしない（Probit と同じ）。
- **計測に含めないもの**: statsmodels は閾値を `τ_1` と `log(τ_j - τ_{j-1})` で推定する。正確性検証のアダプタが行う直接の `τ` への変換（デルタ法）は本実装の出力に合わせる後処理で、statsmodels の推定そのものではないので計測に含めない。モデルは formula ではなく `OrderedModel(endog, exog)` で組み立てる（正確性検証のアダプタと同じ）。列の選択は計測区間の外、モデルの生成（カテゴリの検査を含む）は engine の入力検証と対になるので計測区間に含める。
- **cov_type**: n軸・k軸は既定の classical のみ。標準誤差の種類は **cov軸**（n=100,000・k=5、newton）で全て測る: classical・opg・hc0・hc1、cluster の 2×2（G=50 / G=n÷10 × random / sorted）。`OrderedModel` は `cov_type="opg"` を受け付けず（`ValueError`）、`hc1` には小標本補正が無い（実体が `hc0` と同じ）ため、この2つは **engine 単独**で測り、classical・`hc0`・cluster を statsmodels と比較する（Logit/Probit と同じ扱い）。なお `OrderedModel` の結果は OPG の共分散を別属性 `covjac`/`bsejac`（数値微分のスコアから作る `inv(SᵀS)`）として持ち、engine の `cov_type="opg"` と標準誤差が8桁程度一致する（2026-11-29、n=5,000・k=3）。ただし `cov_type` の経路ではなく、既定の共分散に上乗せして計算するものなので、比較の対称が取れず計測しない（Logit/Probit の結果には `covjac` が無い）。
- **method（オプティマイザ）**: n/k スイープは newton で回す。`bfgs`/`lbfgs` は **method 軸**として代表点1つ（classical・k=5・n=100,000）で、statsmodels も同名の method（scipy の BFGS / L-BFGS-B、既定の収束条件）で測る。
  - **statsmodels の bfgs/lbfgs は engine より手前で止まる**（2026-11-29、n=100,000・k=5・K=4・seed=42）: engine newton の解に対して、statsmodels は bfgs で傾きの最大相対差約1.8e-4・対数尤度の差約−8.6e-6、lbfgs で約1.7e-5・約−3.9e-6（いずれも `converged=True`）。statsmodels newton は約1.2e-9、engine の bfgs/lbfgs は約4e-9 以内。statsmodels は `-loglike/nobs` を scipy の既定の勾配の閾値で止めるためと考えられる。method 軸の statsmodels の時間は、緩い停止条件の分だけ短く出ている。収束条件は既定のままにする（Logit/Probit と同じ。締めると数値微分の勾配のノイズで止まらなくなりうる）。
- **スイープ軸**: データは `generate_ordered_choice_dataset("baseline", link="logit")`、カテゴリ数は既定の K=4 で全軸固定。n軸（k=5、n=10,000 / 100,000 を statsmodels と比較）＋`n_sweep_engine_only=(200_000, 1_000_000)`（classical・engine単独）、k軸（n=10,000、k=5・20）、cov軸、method軸。statsmodels は n=1,000,000 で1回の fit が約40秒（n=100,000 の約4秒から n に比例して外挿）かかるため、比較は n=100,000 までにした（Probit と同じ形）。

## 設計判断

- **K（カテゴリ数）の軸は設けない**: ハーネスに K の軸は無く、足すと `_perf_harness.py`・`render_performance_summary.py`・`render_docs_results.py` の改修になる。engine の時間は K にほぼ依らない（下記「考察」）ため、K を回しても engine の退行検知としての情報はほとんど増えない。statsmodels 側は K とともに `p` が増えて数値 Hessian のコストが2乗で増えるが、それは k軸で既に見えている性質と同じ。スポット計測を下記「考察」に残すにとどめる。OrderedProbit も同じ扱い（`ordered_probit.md`）。
- **分離のLPの内訳は恒常的には測らない**: 公開APIの外から分離チェックの時間を切り出す方法は無く、恒常的に測るには engine に計時の仕組みを足す必要がある。2026-11-29 に一時的な計測コード（コミットしていない）で一度だけ測り、下記「考察」に記録した。LP の時間とピークRSSは、n=1,000,000 の大標本点（エンドツーエンド）に含まれて毎回測られる。
- **反復回数の上限（`max_n_iter`）は7**: 下記「既知の限界」参照。

## 考察（結果表の外に残す、機構・経緯の記録）

数値は 2026-11-29 の devcontainer（WSL2）での単発のスポット計測（release ビルド、1スレッド固定、`baseline`・seed=42）。CI の値ではなく、比の目安としてのみ使う。

- **分離のLPのコスト**（当時の実装は1ラウンドに長さ `3n` の一時領域を確保したので、大標本での時間とメモリを確かめた）: `verify_no_ordered_separation` の前後に計時を入れて測った。n=1,000,000・k=5・K=4 で **約0.11秒**（fit 全体の約2.2秒の約5%）、n=100,000 で約0.01秒（約0.23秒の約4%）、n=1,000,000・K=30 でも約0.11秒（fit 約2.5秒）。時間は n に比例し、fit 全体に対して小さい。ハーネスで測ったピークRSS（ワーカープロセス全体、データ生成・polars の DataFrame を含む）は n=200,000 で約211MB、n=1,000,000 で約405MB。当時の一時領域（`3n` 個の `f64`、n=1,000,000 で約24MB）だけのピークは切り出していない。
  - この後、分離検査はラウンドごとの全行分のマージン配列を持たない形に変えて速くした。上の秒数・割合・一時領域・ピークRSSは変更前の実装の値（変更後の分離検査の時間は`docs/spec/logit-spec.md`3.2節にあり、順序モデルは n=1,000,000・K=4 のみ）。
- **K への依存**: n=10,000・k=5・newton で、engine は K=4 / 10 / 30 で約0.022 / 0.025 / 0.030秒（いずれも5反復）、n=100,000 では K=4 / 10 / 30 で約0.22 / 0.26 / 0.25秒。観測ごとの計算は自分のカテゴリの隣り合う2つの閾値しか使わず、K は Hessian の大きさ（`p×p`）にしか効かないため。statsmodels は n=10,000 で K=4 / 10 が約0.44 / 1.3秒（数値 Hessian の評価回数が `p` の2乗で増える）。
- **n=1,000,000 の engine は Probit の倍以上かかる**: OrderedLogit は約2.2秒（5反復）、Probit は約0.9秒（`probit.md`）。LP は変更前の実装でも約0.11秒で、主因ではない。内訳は未調査（下記「今後の検討事項」）。
- **反復回数の上限を決めた戻し実験**: 補償和（`ordered_log_likelihood` の `compensated_sum`）と `BelowCostResolution` の分岐を、一時的なコードで環境変数により個別に無効化して n=1,000,000・newton を測った。現状は5反復・約2.2秒、補償和だけ戻すと5反復・約2.3秒、`BelowCostResolution` だけ戻すと5反復・約4.4秒、両方戻すと **10反復・約11.4秒**（Probit は両方戻しで7反復、Tobit は11反復）。
- **method軸**: engine は bfgs 9反復・lbfgs 8反復（newton 5反復）で、時間は newton の約1.3〜1.5倍。スイープ外の n=1,000,000 では newton / bfgs / lbfgs が約2.1 / 2.8 / 3.2秒。statsmodels は数値 Hessian を反復ごとに作らない quasi-Newton の方が newton より速い（Logit/Probit の statsmodels とは逆の傾向）。ただし、その一部は上記「計測方法」の緩い停止条件による。statsmodels の bfgs/lbfgs も収束後に共分散のため数値 Hessian を1回作る。

## 既知の限界

- **数値微分との比較**: 上記「計測方法」のとおり、速度比は Rust 化と解析微分の寄与が混ざった値で、Rust 化だけの寄与ではない。公開ページで速度比を読むときの前提。
- **反復回数の上限（`max_n_iter`）**: n=1,000,000・newton の `n_iter` が7を超えると benchmark ジョブが失敗する（実測5）。収束はするが反復・cost評価が増えて遅くなる退行は、例外を投げず `check=True` を通るためこの上限で捕捉する。補償和と `BelowCostResolution` の**両方**を戻すと10反復で上限を超える。**片方だけ戻しても `n_iter` は5のままで検知できない**（`BelowCostResolution` だけ戻すと時間は約2倍になるが、時間は共有ランナーで揺れるので上限の対象にしていない）。上限は実測+2で、Probit（実測5・上限6・退行7）と違い、CPU・libm の違いで反復数が1〜2ずれても誤検知しない余裕がある。誤検知したときは、上限を上げる前に CI 上の実測 `n_iter` を確認すること（実測値は devcontainer のもので、CI の ubuntu-latest では未測定）。bfgs/lbfgs は対象外（Probit と同じ）。
- **大標本ガードの限界**: 単一 seed（42）・リリース単位で発火・silently-wrong な収束は対象外、の3点は `compare_tobit.py`「## n 軸の大標本点」と同じ。
- **statsmodels との比較は n=100,000 まで**: n=1,000,000 は engine 単独（statsmodels は外挿で1回約40秒かかるため。上記「計測方法」のスイープ軸）。
- その他は `ols.md`「既知の限界」と共通。特に engine・statsmodels とも1スレッドに固定しており、数値は「シングルスレッドでの計算コア効率」である。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_ordered_logit --repeats 3 \
    --output docs/performance/results/ordered_logit.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/ordered_logit.json
```

## 今後の検討事項

- **n=1,000,000 で Probit の倍以上かかる理由**: LP 以外の内訳（コスト・勾配・Hessian の1回あたりの時間、`ln_interval_prob` の評価回数、cov の計算）を調べる。Hessian の組み立てが観測ごとに `p×p` の外積を足しているなら、傾きのブロックと閾値のブロックを分ける余地がある。
- **engineのマルチスレッド線形代数の不安定性**: OLSと共通。
