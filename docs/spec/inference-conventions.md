# 検定分布・診断統計量の運用ノート（内部用）

特定の推定手法に限定しない、検定分布・診断統計量の選択に関する手法横断の設計記録。**利用者向けの一覧表（手法別の検定分布・自由度、R/statsmodels/linearmodelsの既定値との違い、診断統計量の読み方）は公開ドキュメント`docs/guide/inference-conventions.md`（mkdocsのnavに掲載）を正本とし、ここには重複させない**。本ファイルは、なぜそう決めたか・ベンチマーク照合上の注意・不採用にした案など、公開ページに載せない内部事情を扱う。各手法の詳細な数式は個別のspec（`ols-spec.md`・`iv-spec.md`・`nonlinear-common.md`・`panel-common.md`等）を正本とする。

新しい推定手法を追加したときは、公開ページの表に1行追加し、検定分布の選択理由が既存と異なる場合のみここに追記する。

## 1. 検定分布の選択理由

**OLS/WLS/2SLS/FE/REがt分布を使う理由**: 古典的仮定（誤差項が正規分布に従う等）の下では、係数の標準化統計量`(β̂-β)/ŝe`が**有限標本で厳密に**t分布に従う（コクランの定理）。この結果はサンプルサイズによらず成り立つ厳密な理論であり、`cov_type`（classical/HC系/cluster/hac）によらず一貫してt分布を採用する（`ols-spec.md`3.2節、`iv-spec.md`3.2節、`panel-common.md`3.3節で同じ判断を踏襲）。`cov_type`によって分布を切り替えない理由は、標準誤差の種類を変えただけで参照分布まで暗黙に変わるのを避けるため。

**GMM/Logit/Probit/Tobitがz分布を使う理由**: GMMの理論的正当化（Hansen 1982）およびMLEの漸近理論は、いずれもサンプルサイズが無限大に近づくときの漸近正規性のみに依拠しており、OLSの`n-k`に相当する自然な自由度・有限標本での厳密な分布の閉形式が存在しない。t分布を使うことは、存在しない有限標本の理論的裏付けを偽って主張することになるため、素直に漸近論が保証するz分布・カイ二乗分布を採用する（`iv-spec.md`3.2節、`nonlinear-common.md`4章）。Tobitも同じMLEベースのため同様に標準正規分布・Wald χ²（`tobit-spec.md`）。

**クラスター時の自由度**: OLS/WLS/2SLSの`cov_type="cluster"`はp値・信頼区間の自由度を`G-1`にする（`ols-spec.md`3.2節）。FE/REも`cov_type="cluster"`では`G-1`（`G`は`cluster`列のクラスター数。`effects`の列でなくても同様）、`cov_type="dk"`では`t_periods-1`、それ以外は`df_resid`（`fe-spec.md`3.2節、`re-spec.md`3.3節）。`fixest::feols(cluster=)`の`ssc()`既定`t.df="min"`と一致する。FE/REのF統計量も同じ`cov_type`別の共分散・自由度のWald検定のため、`f_df_denom`は`stat_df`と一致する（`fe-spec.md`3.2節、`re-spec.md`3.5節）。

**engine側の型**: `engine::shared::inference::StatDist::{T { df }, Normal}`で「t分布なら自由度がある、正規分布ならない」関係を型で保証する。Python側の`stat_dist`/`stat_df`はその写像。`marginal_effects()`は常に正規分布で、返り値が`list[dict]`のため行ごとの`stat_dist`は持たない（docstringに明記）。

**`stat_df`と`df_resid`の関係**: `stat_df`は実際にp値・信頼区間に使った自由度で、`df_resid`と一致するとは限らない（上記のcluster）。統計量がNaN/`None`のときは自由度も`None`。名前から分布が一意に決まらない`wald_*`（IV・Tobit）だけ`*_dist`を持つ。

**t・F・χ²の精度（自由度が大きいとき）**: `statrs`の`StudentsT`・`FisherSnedecor`・`ChiSquared`は、不完全ベータ・ガンマ関数の接頭辞を`lnΓ`の差で作るため、`a = df/2`が大きいと桁を失う（`sf`の相対誤差は`df=1e6`で約`4e-10`、`1e7`で`2e-8`、`1e9`で`1e-6`）。`StudentsT::inverse_cdf`はさらにAS 64のニュートン法が`1e-7`のステップで打ち切られ、`df=2e4`・水準0.9で約`2e-7`、`df=1e7`で`1e-2`超、約`1.5e7`以上では反復が終わらない（`OLS.fit`が止まる）。そこで`engine::shared::large_df`の`StudentT`・`ChiSquare`・`FSnedecor`を使い、自由度が`LARGE_DF`（`1e5`）以上のときだけ、t・Fの上側確率は`x = e^{-τ}`の置換による漸近展開（`Γ(b+k, w0)`の漸化式。接頭辞はStirling級数の差を`ln1p`で組み替える）、χ²はStirling接頭辞つきの連分数・級数で評価する。tの分位点は正規分位点のCornish-Fisher展開を初期値に、この`sf`でニュートン法を解く（`statrs`の`inverse_cdf`は呼ばない）。`LARGE_DF`未満は`statrs`（`sf`は約`2e-10`以内）で、`critical_value`の`UpperQuantile`が`statrs`の値を初期値に`sf`でニュートン法を最大3回仕上げる（通常の`tail`0.005〜0.1で`df ≲ 2e4`は約`5e-12`、`1e5`未満は`2e-10`程度）。精度はscipyとの比較で、tの`sf`・分位点は`df=1e5〜1e12`で`1e-11`・`1e-12`以内、F・χ²の`sf`は`1e-9`以内。Fの漸近展開は`d1/2 ≤ 25`のときだけで、`d1`が大きいFは`statrs`のまま（`d2=1e8`で約`1e-8`）。臨界値は上側確率`tail`から直接求め（`-inverse_cdf(tail)`。`1-tail`を作らない）、`df=1`は閉じた式`cot(π·tail)`にする（`statrs`の`inverse_cdf`は`tail`が約`1e-8`を下回ると崩れる）。`df≥2`は`tail=5.5e-17`（`confidence_level`が1未満の最大値）まで合う。テストは`engine/src/shared/large_df.rs`と`inference.rs`のscipyとの比較。

## 2. ベンチマーク照合上の注意（他パッケージの既定値との違いの内部側）

利用者向けの違いは公開ページを参照。ここでは照合の実務上の扱いのみ記す。

- **statsmodels**: `cov_type`が`"nonrobust"`以外だと既定で`use_t=False`になる。ベンチマーク照合時は`use_t=True`を明示指定する（`ols-spec.md`3.2節）。
- **linearmodels（IV）**: `debiased`で分布が切り替わる（`debiased=False`が既定でz/χ²）。2SLSのベンチマーク生成では`params`/`std_errors`のみ`linearmodels`から借り、`test_stats`/`p_values`/`conf_int`/`f_statistic`は自前でt/F分布（`cov_type="cluster"`は自由度`G-1`）を使って計算し直している（`benchmark/iv/references/linearmodels_ref.py`のモジュールdocstringが正本）。
- **R**: `benchmark/*/references/*.R`が各パッケージの出力をJSON化する。公開ページに書いたR各パッケージの分布は、公開ページ作成時にスクリプトで実測して確認した（sandwich 3.1.3・lmtest 0.9.40・fixest 0.14.2・plm 2.6.7・ivreg 0.6.8・AER 1.2.17、R 4.5.3）。パッケージのメジャー更新時は再確認する。特に`plm`は`summary()`の列名が`t-value`でもp値は正規分布から計算される（`within`/`random`とも実測で確認）ため、列名から分布を推測しない。

## 3. Stock-Yogoの弱操作変数F統計量（v1スコープの判断）

- v1スコープでは内生変数ごとの生の部分F統計量のみを返す。Stock-Yogoの臨界値テーブルは経験的なシミュレーション値でクローズドフォームでなく実装コストが高いため、照合（合否判定）は実装しない（`iv-spec.md`3.4節）。
- 複数内生変数の同時弱操作変数診断（Cragg-Donald統計量）も同様の理由でv1スコープ外。複数内生変数（`k_endog>=2`）シナリオが実際にサポートされた後もこの判断を維持するかは再検討中。
- 部分F統計量が`cov_type`に依存しない理由（Stock-Yogoの臨界値表が等分散前提でキャリブレーションされている、`OlsEstimator`の`cov_params()`は第一段階の`cov_type`の行列で、制限モデルの比較には使えない）は`docs/spec/iv-spec.md`3.4節参照。

## 4. 過剰識別検定（Sargan/Hansen J）の設計判断

- **2SLS（IV・FEIV）の過剰識別検定は`cov_type`に追従する。** Sargan検定は定義自体が等分散前提なので`classical`だけにし、
  それ以外は`cov_type`に対応する重みで再推定したHansen J（ロバストなscore検定と同じ量。`iv-spec.md`3.5節・`fe-iv-spec.md`3.4節）。
  Hansen J検定（GMM）は点推定に使った重み行列`S`をそのまま使うのが定義そのもので、`gmm_weight_type`に連動する。
- 重みを持たない`cov_type`（FEIVの`dk`）は`None`にする。非頑健なSarganを黙って返さない。

## 5. Hausman/Wu-Hausman検定

- RE内蔵のHausman検定は回帰ベース（補助回帰）版で、Wald検定の共分散をRE本体の`cov_type`に連動させる（`cluster`ならrobust Hausman、既定の`classical`なら古典版、比較は常に1-way）。補助回帰の小標本補正は`OlsEstimator`（Stata・R型）でRE本体（linearmodels型）と混在する。`plm::phtest(method = "aux", vcov = ...)`と一致を確認済み（`re-spec.md`3.7節）。
- IVのWu-Hausman検定は`cov_type`に対応させる（`hac`を含む全`cov_type`で`linearmodels`の`wooldridge_regression`（`debiased=False`）・R `ivreg`と機械精度で一致、`iv-spec.md`3.6節）。

## 6. 検定・診断の公開形（プロパティかメソッドか）

新しい検定・診断統計量を足すときの置き場所の規則（ユーザー決定済み）。既存の公開形はこの規則の帰結であり、場当たりに決めたものではない。

- **推定量そのものの妥当性・識別に属する検定は、`fit()`時に計算してプロパティで公開する。** 自由パラメータを持たず（`fit()`のオプションだけで決まり）、推定量を選ぶ・使う時点で必ず目にする検定が対象。例: IVのSargan/Hansen J・Wu-Hausman・弱操作変数の部分F、REのHausman、全体F/Wald/LR。Cragg-Donald・Kleibergen-Paap・有効Fは例外で事後診断のメソッドにする（ユーザー決定済み。臨界値の水準`alpha`・`cov_type`に頑健な版という選択が入り、`fit()`の計算量を増やさず、C統計量と同じ「結果が元のデータを保持して呼び出し時に再計算する」仕組みを共有するため。`iv-spec.md`3.4.4節）。
- **推定後の事後診断は、検定ごとの独立したメソッドとして公開する。** 検定のバリエーション、ラグ次数、時間順の指定、補助回帰の設計など利用者の選択が入るもの。例: White、Breusch-Godfrey、Breusch-Pagan、Jarque-Bera、RESET。
- **事後診断を`fit()`で自動計算しない。** 「検定してから頑健SEを選ぶ」手順を誘発するため。頑健SEは`cov_type`で最初から選ぶ設計と整合しない。
- **検定ごとにメソッドを分ける。** 引数が検定ごとに異なり（例: BGは`time`・`nlags`、BPは`variables`、Whiteは引数なし）、検定ごとのメソッドなら型補完とバリデーションがそのまま効くため（`y`を`str`単独にするのと同じ、呼び出しやすさ優先の理由）。全検定を束ねる`diagnostics()`は**当面作らない**（一覧性が必要になった時点で薄い集約メソッドとして足す余地は残す。確定した不採用ではない）。
- **公開形の揃え方**: プロパティは`<name>_statistic`/`_p_value`/`_df`の三つ組。事後診断メソッドは、同じ意味のフィールド（`statistic`/`p_value`/`distribution`。χ²/F分布の検定は継承型`ChiSquareFResult`で`df`/`df_denom`を足す）を持つ検定共通のfrozen dataclassを返し、`to_dict()`でJSON向けの`dict`にできる。理由: `fit_result.params`のように結果は属性（ドット記法）で読むのが基本で、診断だけ添字アクセスだとAPIが不揃いになる。レポートへの埋め込み（`f"{res.p_value:.3f}"`）でも読みやすい。JSON化は`dataclasses.asdict`相当で足りる。検定固有の追加項目は継承した型に足す。p値を持たない診断（IVのCragg-Donald・有効F）や、2つの統計量を並べて持つ診断（Kleibergen-Paapのrk LMとrk Wald F）は`DiagnosticResult`を継承せず、診断ごとの専用のfrozen dataclass（`CraggDonaldResult`・`KleibergenPaapResult`・`EffectiveFResult`、順序モデルの`cutpoint_identification_check()`の`CutpointIdentificationResult`（検定ではなく、閾値のSEを線形予測子の幅と比べる診断）、同じ`econometricsmodels.diagnostics`）にする（ユーザー決定済み）。型名は`DiagnosticResult`（検定共通）と、検定固有の項目を持つ継承型（例: `WhiteTestResult`、置き場所は`econometricsmodels.diagnostics`、トップレベルにも公開）。`distribution`は`stat_dist`と同じく`Literal`の文字列（`"chi2"`/`"f"`）。LMとF版のように同じ検定の版が複数ある場合は、結果を2つ返さず`statistic`引数（`Literal["lm", "f"]`）で選ばせて型を単純に保つ。一方、キーが利用者の列名で決まる結果（`params`/`std_errors`/`test_stats`/`p_values`/`conf_int`と、行・列とも列名で決まる`cov_params`＝`dict[str, dict[str, float]]`）と、表形式で`pl.DataFrame`/`json.dumps`にそのまま渡す`params_table()`/`marginal_effects()`（`list[dict]`）は`dict`のまま、`predict()`は`polars.Series`（`residuals`と同じ形。名前は`augment()`の列名と同じ）とする。順序モデル（OrderedLogit・OrderedProbit）の`predict()`は観測ごとに`K`個のカテゴリの確率を返すので、カテゴリのコードの文字列（`str(code)`。`categories`の昇順）をキーにした`dict[str, polars.Series]`（値は観測順の確率で、名前は`predicted_probability_<code>`）にする（ユーザー決定済み）。キーがデータで決まる結果は`dict`、値の列は`polars.Series`という同じ規則の適用で、`pl.DataFrame(result.predict())`でカテゴリごとの列の表になる。`target`で返り値の形を切り替える案・`list[list[float]]`・polarsの`DataFrame`は採らない（型が不安定になる・列の取り出しが面倒・他の手法の`predict()`と型の系統が違う）。
- **メソッドが`X`等を必要とするとき**: `OLSResult`は`X`を保持せず、元の`polars.DataFrame`と`param_names`から必要な列だけを都度取り込む（`augment()`は元のDataFrameに列を足す）。IVの`first_stage`が返す`OLSResults`も、`fit()`に渡されたDataFrameへの参照を持つので同じ経路で動く（保持が欠けた状態は到達不能で`INTERNAL_ERROR`）。
- **時間順が必要な検定（Breusch-Godfrey等）は時間列を必須引数とし、行順を時間順とみなす暗黙の既定を置かない**（`hac_time`と同じ理由、`ols-spec.md`の`hac_time`の項）。パッケージは警告を出さない方針のため、横断面データへの誤適用はこの必須引数で防ぐ。

## 7. `cov_params`のランク落ちの知らせ方

`cov_type="cluster"`の`G`・`"dk"`の`T`がパラメータ数`p`以下の`cov_params`は特異だが、受け付ける入力と値は変えず、結果の`cov_params_rank_deficient`と`repr()`の1行で知らせる（利用者向けの説明は`docs/guide/validation.md`）。

- **拒否（`G > p`を要求）・警告・`cov_params`の`None`化はしない**: 個々の標準誤差は使え、順序モデルのようにパラメータの多い手法で`G > p`を要求すると大きく厳しくなる。パッケージはPythonの警告を出さない。
- **条件は群の数と`p`だけで決め、数値的な閾値は使わない**。ランクの上限は、ミートに使うスコアの総和が0なら`G - 1`、そうでなければ`G`で、上限が`p`未満のときだけ立てる。総和が0にならないのは、未収束の最尤推定、`κ ≠ 1`のk-class（推定方程式が`X̂'e = (κ − 1)V'e`）、過剰識別のCUE（一次条件が重みの微分を含む）。一律に`G <= p`とすると、これらで`G = p`のとき、フルランクの行列に「ランクは高々`G - 1`」と事実に反する表示をする。その代わり、`G = p`のLIML・CUEは、ほぼ特異でも`False`になる。
- **最尤推定の判定は`converged`に依る**: `converged`は最尤解の近く（標準誤差の0.01倍以内、`nonlinear-common.md`1.3節）を保証するが厳密な解ではないので、既定より緩い`tol`ではスコアの総和が0から離れ、`True`でもフルランクになりうる（`repr`の上限は実際より1小さい）。総和を数値で調べるには閾値が要るので、判定は変えない。
- **ランクの数値フィールドは持たない**: 分かるのは上限だけで、ランクを名乗るフィールドは実際のランクと読まれる。後から足しても破壊的変更にならない。
- 判定は`engine/src/shared/cov_rank.rs`の1か所。スコアの総和が0になるかは推定量が知っているので、各推定量の`cov_rank_bound()`が渡す。
