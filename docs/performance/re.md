# RE: パフォーマンス比較（linearmodels）

`RE(...).fit()`（Rust engine + PyO3）とPython製リファレンス実装 linearmodels の実行時間・メモリ使用量比較の記録。CLAUDE.md 2章「計算コアはRustで実装し高速化」の狙いを定量的に裏付けることが目的。

再実行可能なスクリプトは`performance/compare_re.py`（手法非依存の計測ハーネス`performance/_perf_harness.py` ＋ RE固有アダプタ、コミット対象）。生の計測結果JSONはコミットしない（`.gitignore`の`docs/performance/results/*.json`参照）。

比較対象は linearmodels 単体（[検証ページ](../guide/verification.md)の primary reference。`benchmark/panel/references/linearmodels_ref.py`と同じ主リファレンス）。`linearmodels.panel.RandomEffects`に対応させる。

> **役割分担**: 計測結果の表と性能特性の解釈は、公開ページ（英語。CIの計測値から生成）の[Performance](../guide/performance.md)・[Performance results](../guide/performance-results.md)に置く。このノートは計測方法論・設計判断・既知の限界・今後の検討を記録する。

## 計測方法

`docs/performance/ols.md`「最重要の教訓」「計測方法」、`docs/performance/fe.md`「N×T分解」「MultiIndex構築は計測区間の外」と共通（T=6固定・Nをスイープ、MultiIndex構築は`PerfAdapter.build_pandas_df`で計測区間の外）。RE固有の点は以下。

- **DGP**: REはFE用の合成データセットをそのまま再利用する既存方針（`benchmark/panel/references/linearmodels_ref.py`のモジュールdocstring「RE専用の合成データセット・凍結コードは追加していない」）に倣い、`generate_fe_dataset`を直接使う。
- **`RandomEffects`の切片**: `linearmodels.RandomEffects`は明示的な定数列が無いと切片を推定しないため、`build_pandas_df`でMultiIndex構築に加え`pdf["const"] = 1.0`を追加する（計測区間の外）。
- **cov_type**: n軸・k軸は既定の classical のみ。標準誤差の種類は **cov軸**（n=100,000・k=5）で全て測る: classical・hc1・hc2・hc3・cluster（entity）・dk（FEと同じ構成、`fe.md`参照）。cluster の行は`cluster`に個体の列を指定するので、binding がその列を抽出・コード化する時間を含む（0.11.0 より前の、engine が`effects`の列を流用していた数値とは、この分の差が出うる）。`hc2`/`hc3` は linearmodels に対応が無いため engine 単独。以前は classical と hac(dk) の2点を実装時の実測で手書き選定していた（hac が最重量: engine 0.4151s、classical の 0.2692s に対し +54%）。
- **`dk_time`**: `REOptions.dk_time`は`cov_type="dk"`のHAC時点列専用（ハウスマン検定は常に1-way比較で影響を受けない）。本スクリプトは`cov_type="dk"`のときのみ`dk_time`を渡す。
- **2-wayのmethod軸（engine単独）**: `fe.md`と同じく`extra_methods`を流用し、代表点1つ（classical・k=5・n=1,000,000）で`two_way`（均衡）・`two_way_unbalanced`（各行を確率0.7で残す）・`two_way_unbalanced_square`（個体数＝時点数＝`√n`）を測る。`linearmodels.RandomEffects`は1-wayしか持たず比較相手が無いので、`PerfAdapter.method_libraries`で engine 単独にした。2-wayは時点平均のbetween回帰が`k + 1`個の係数を推定し`T > k + 1`が要るため、時点数は1-wayの6ではなく12にする（T=6・k=5では`fit()`が拒否する）。`two_way_unbalanced`は小さい方の次元が12水準で対称平方根の変換が軽く、`two_way_unbalanced_square`は約1,000水準で変換（節点ごとの密行列の分解）が主になる。後者は水準数が`√n`なので、次元の上限（3,000）を超える約900万行以上では測れない。2-wayのclusterなどは測らない（変換後のデータへの共分散で、1-wayと同じ計算）。
- **計測範囲の対称性**: engine（`ReEstimator::fit`）は係数・標準誤差と同じ`.fit()`の中でパネル固有R²・F統計量まで常に一括計算する。linearmodelsの`PanelResults`は遅延評価プロパティのため、`.fit()`直後に`params`/`std_errors`/`tstats`/`pvalues`/`rsquared_within`/`rsquared_between`/`rsquared_overall`/`f_statistic.stat`へ明示アクセスして確定させる（`f_statistic`はcov_type非依存のhomoskedastic固定——FEの`f_statistic_robust`とは異なり、engineの`ReEstimator`のF統計量自体がcov_typeに連動しない独自定義のため）。`aic`/`bic`はlinearmodelsが提供しないため対称性を取る対象に含めない。
- **スイープ軸**: n軸（k=5固定、n=10,000 / 100,000 / 1,000,000）、k軸（n=10,000固定、k=5・20）、cov軸（上記）。n軸・k軸は既定の classical のみ。k軸で dk を測らない理由は「既知の限界」参照。

## 考察（結果表の外に残す、機構・経緯の記録）

- **FEより重い理由**: RE自体はFEと異なりSwamy-Arora分散成分推定（内部1-way FE＋between回帰）とハウスマン検定用の内部FE呼び出しを含むため、FE単体（`fe.md`）よりも絶対値は大きい。
- **hacがclassicalより重い理由**: 「内部ハウスマン用FEが1-way→2-wayに変わる」交絡（上記「計測方法」参照）を含むぶん、FE単体のclassical→hac増分（ほぼゼロ）より明確に大きい。
- **devcontainerで観測された、n=1,000,000でlinearmodelsのclassicalがhacより遅いという直感に反する結果**: devcontainerの2回のフルスイープでいずれも同じ傾向だった（classical 8.25s/10.21s、hac 4.95s/5.80s。CIの計測では再現していない）。原因は`linearmodels.RandomEffects`の`cov_type="unadjusted"`（`HomoskedasticCovariance`）と`"kernel"`（`DriscollKraay`)の内部実装の違いに起因すると見られ、本ドキュメントの範囲では特定していない（`linearmodels`側の実装詳細のため、engine側の問題ではない）。

## 既知の限界

- **ハウスマン検定の分だけ engine が余分に計算している（非対称）**: engine の `RE.fit()` は常にハウスマン検定（内部の FE within 推定と補助回帰）まで計算するが、`linearmodels.RandomEffects` には対応する処理が無く、揃えようがない。RE の速度比は engine に不利な方向（過小評価）に偏る。
- **FE/RE の `cluster` と `dk` は linearmodels と数値が一致しない**: engine は fixest/Stata 型の小標本補正と自由度を意図的に使う（cluster は `G/(G-1)·(n-1)/(n-K)` と t(G-1)、dk は `T/(T-1)·(n-1)/(n-K)` と t(T-1)。linearmodels は `df_resid`）。n=3,000 で標準誤差の最大相対差は FE cluster 1e-3、RE cluster 8e-4、dk 約9.5%（`sqrt(6/5)` と一致、T=6）。差は補正のスカラーで計算量は同等なため、cluster と dk の行も linearmodels と比較するが、速度比は「同等の計算量の推定量どうし」の比較であって数値の一致を保証しない。`classical` と `hc1` は機械精度（1e-15）で一致する。
- **dk は k=5 でのみ測る（FEと同じ）**: `fit()`が常に計算するハウスマン検定は`X̃`の`k`個を同時Wald検定するが、Driscoll-Kraay共分散のrankは`T-1`以下（時点ごとのスコアの和が正規方程式でゼロになるため）。n_periods=6に対しk=20では検定の部分行列が構造的に特異になるため、engineは`fit()`冒頭で`ValidationError`（`PanelError::InsufficientDkPeriodsForInference`）を返す。k軸は既定の classical のみで、cov軸の dk は k=5 < T=6 の境界ちょうどに依存する。
- **2-wayのmethod軸は1-wayとデータの形が違い、engine単独で1点だけ**: 2-wayの行は時点数12（個体数`n/12`）、1-wayのn軸は時点数6（個体数`n/6`）で別のDGPなので、行どうしの差を1-wayから2-wayへのコスト差として読まない。2-wayは`linearmodels`に比較相手が無く（`method_libraries`でengine単独）、標準誤差の種類はclassicalだけで、`two_way_unbalanced_square`は水準数が`√n`のため約900万行以上（次元の上限3,000）では測れない。
- **n=1,000,000での run-to-run 分散が大きい**: 2回のフルスイープでlinearmodelsのclassical/hacの大小関係が変わらないことは確認したが、絶対値は±20%程度変動した（classical 8.25s/10.21s）。計測は開発コンテナ上の少数回のスイープ（`repeats=3`の中央値）であり、大標本での環境ノイズ（メモリ確保・GC等）を排除しきれていない。
- その他は`ols.md`「既知の限界」と共通。

## 再現方法

```bash
uv run maturin develop --release
uv run python -m performance.compare_re --repeats 3 \
    --output docs/performance/results/re.json
uv run python -m performance.render_performance_summary \
    docs/performance/results/re.json
```

## 今後の検討事項

- **n=1,000,000でのlinearmodels classical/hacの逆転現象の原因調査**: 上記「考察」参照。`linearmodels`側の内部実装（`HomoskedasticCovariance` vs `DriscollKraay`）の違いを深掘りする価値があるが、engine側の性能には影響しないため優先度は低い。
- **ハウスマン内部FE構造変化の交絡を除いた計測**: `dk_time`のようにDKの時点列を内部FE構造から分離できる構造は既に`REOptions.dk_time`で入っているが、ハウスマン内部FEの構造変化自体を切り離せる変更が将来入れば、cov_type単体の計測に切り替えられる。現状のAPI設計を変更する動機としては優先度が低い。
- **releaseビルドでの再計測が前提**: 改善見込みの見積もりは、debugビルドの数値（誤り）ではなく本ドキュメントのreleaseビルド数値を基準にすること。
