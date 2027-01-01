"""Logit・Probit・Tobit・OrderedLogit・OrderedProbitの許容誤差。

共通の定数と全体の方針は`_tolerances_common.py`、全系統を結合した
`TOLERANCES`は`_tolerances.py`を参照。キーはテストファイル名の接頭辞
（例: `test_ols_reference.py` → `"ols_reference"`）。
"""

from __future__ import annotations

from _tolerances_common import (
    ATOL_CROSSCHECK_FLOOR,
    RTOL_MACHINE_PRECISION,
)

ATOL_LOGIT_PROBIT_CROSSCHECK = 1e-12
"""Logit/Probitのクロスチェック専用の絶対誤差フロア。rtol=1e-6まで締めたため、
共通の`ATOL_CROSSCHECK_FLOOR`（1e-8）のままだと`|ref|<1e-2`の項目（mrozの
age/exper、scale_varianceのx1等）が絶対誤差1e-8で判定されrtolが効かなくなる。
純粋な相対誤差で比較するため、丸め誤差程度のフロアに下げる。"""

NONLINEAR_TOLERANCES: dict[str, dict[str, float]] = {
    # --- 主リファレンス（statsmodels/linearmodels/R）との数値比較 ---
    # Logit/Probitは反復最適化（Newton/BFGS/L-BFGS）のため、ゼロ近傍の値
    # （信頼区間の境界等）で閉形式解（OLS/WLS）より1桁大きい浮動小数点誤差が
    # 乗ることを実測確認済み（ATOLのみ1e-9、RTOLは同じ1e-8）。
    # rtol_solver: solver="bfgs"/"lbfgs"がnewtonと異なる最適化経路で収束するため、
    # 収束後の係数・標準誤差が既定のRTOLより1桁以上大きくばらつく（実測最大相対誤差
    # ~7.7e-5）。実測値に対し約13倍のマージンを持たせた。
    # rtol_solver_vs_newton: solver="bfgs"/"lbfgs"の組み合わせ（near_separation・cluster・
    # apple）を、statsmodelsのnewtonで生成した同じシナリオ・cov_typeの全統計量と比べる
    # 許容誤差。statsmodels自身のbfgs/lbfgsは収束許容が緩く、near_separationでは本実装と
    # 最大~7e-3（Logit。Probitは~8e-4）差が出る（statsmodels側の誤差）ため、newtonを参照にして締めた。実測最大相対誤差
    # ~3.6e-6（Probit near_separation/opg/lbfgs、p値。係数・SEは~2e-6以下）。
    # bfgs/lbfgsはline searchで止まる反復解法でOS・BLAS差の揺れがあり得るため、
    # 実測の約5.5倍（2e-5）のマージンを置く。
    "logit_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 1e-9,
        "rtol_solver": 1e-3,
        "rtol_solver_vs_newton": 2e-5,
    },
    "probit_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 1e-9,
        "rtol_solver": 1e-3,
        "rtol_solver_vs_newton": 2e-5,
    },
    # Tobit の主リファレンスは R `AER::tobit`（`survival::survreg` エンジン）。
    # survreg は (β, log σ) を独自の Newton-Raphson で最適化するが、本実装との
    # 一致は実測で係数 ~3e-9・標準誤差 ~1e-9・対数尤度 ~1e-12と
    # RTOL_MACHINE_PRECISION を満たす。ATOL は Logit/Probit と同じ 1e-9
    # （反復最適化由来の 0 近傍ノイズが閉形式解より1桁大きい）。
    # 係数とσの分散共分散行列（`tobit_cov.json`）も同じ`rtol_inference`で比べる。要素ごとの
    # 尺度は`sqrt(V_ii·V_jj)`。実測の最大は4.97e-9（interval_wide_spread/hc1）。
    # bfgs/lbfgsのケースは各solverの許容誤差で比べ、実測の最大は8.5e-8。
    "tobit_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 1e-9,
        # mroz（hours 生スケール、Example 17.2）は説明変数のスケール差が大きく
        # （expersq が 0〜2400 オーダー）、信頼区間の端点が 0 近傍になる係数で
        # 相対誤差が増幅する（実測最大 ~1.4e-8、構成要素の係数・SE は ~3e-10）。
        # 合成シナリオの conf_int は 1e-8（実測 ≤1e-9）を維持し、mroz のみ緩める。
        "rtol_mroz_conf_int": 3e-8,
        # boundary_df0（n=3、残差自由度0）は尤度が平らで、newton が既定の`tol`で停止する点が
        # 厳密な最適解（scipy で `xatol=1e-14` まで詰めた値）から σ で相対 7.6e-8 ずれる
        # （survreg は 3e-9）。そのずれが切片で 3.0e-7、SE 3.7e-7、p値 4.5e-7（実測最大）に広がり、
        # 信頼区間の下端（σ の `σ - 1.96·se` が 0 に近く≈0.03）で 3.2e-6、限界効果で 2.0e-6 まで
        # 増幅される。点推定・検定統計量・信頼区間ごとに、実測最大の約3倍を置く。
        "rtol_boundary_df0_point": 1e-6,
        "rtol_boundary_df0_inference": 5e-6,
        "rtol_boundary_df0_conf_int": 1e-5,
        # solver="bfgs"/"lbfgs" は newton と異なる最適化経路で、リファレンス
        # （survreg、solver 非依存）から僅かにずれた点に収束する。Logit の
        # `rtol_solver`（1e-3）と同じ位置づけだが Tobit は最適化がよく条件付けられて
        # おり桁違いに小さい。solver ケースの全フィールドに適用する。
        #
        # `Method::Lbfgs`は自前実装`FaerLbfgs`。`predict/expected_latent`の1点
        # （lbfgs、予測値`E[y*|x]=x'β`、実測1.055e-7）が`1e-7`をわずかに超えるため`2e-7`とする
        # （他の全フィールドは実測6e-9〜4e-8。bfgs側の同じ点は5.49e-8）。
        #
        # **原因調査**: `FaerLbfgs`の2つの不具合（secant条件ガードによる履歴凍結バグ・
        # `two_loop_recursion`のゼロ除算未ガード）は修正済みで、この1点の乖離量
        # （`diff=3.361856272532382e-09`）は両方の修正の前後で**完全に不変**だった。
        # したがって既知の実装不具合とは無関係と判断した。
        # **機序（計装で確認）**: 既定の`tol`では、bfgs/lbfgsは勾配基準（`‖g‖ < tol·n`）で
        # 止まる。停滞検出は発火しない。newton解（survregと6.9e-12で一致）との差は、停止点の
        # `|H⁻¹g|`そのもの（実測で3桁一致）で、係数の最大相対差はbfgsが1.44e-8、lbfgsが
        # 2.32e-8。`tol`を締めて止まるのは`|Δcost| < ε`の判定で、勾配の床ではない（この判定を
        # 外すと勾配は4e-12まで下がる）。argminの`best_param`はコストが厳密に下がったときしか
        # 更新されないため、返却点は最終反復点のコストが最良点と区別できないとき最終反復点にした
        # （`docs/spec/nonlinear-common.md`1.3節「`bfgs`/`lbfgs`の返却点」）。
        # 既定`tol`の出力は変わらないので、この許容誤差の値も変えていない。
        "rtol_solver": 2e-7,
        # solver="bfgs"/"lbfgs"を打ち切り重い・区間打ち切りシナリオ、opg/hc0/hc1、
        # クラスターと掛け合わせた組み合わせ（`_tobit_checks.SOLVER_COMBINATION_CASES`）。
        # 実測最大相対誤差5e-7（heavy_censoring/lbfgs、値の小さい予測値）。反復解法の
        # OS・BLAS差の揺れに備え約4倍（2e-6）のマージンを置く。
        "rtol_solver_combination": 2e-6,
        # 実データmroz（hours生スケール）× solver="bfgs"/"lbfgs"。上の`rtol_solver`と同じ機序
        # （勾配基準の停止点の`|H⁻¹g|`）で、newtonとの差は残る。点推定（係数・σ・対数尤度・
        # 予測値・限界効果の点推定）は実測最大2e-7、推論（SE・z・p値・信頼区間・Wald・
        # 限界効果のSE系）は実測最大2e-5（いずれも`AER::tobit`との比較で、返却点の改善後の
        # 実測。マージンは点推定で約15倍（3e-6÷2e-7）、推論で約15倍（3e-4÷2e-5。実測は1.5e-5））。newton解との比較では、係数・SE・Waldの最大相対差は約1e-8で、最大の
        # 1.6e-5は限界効果の信頼区間端点（参照値がゼロ近傍で、絶対誤差は2e-11〜4e-8）。
        # 相対誤差の増幅であり、解の精度の限界ではない。
        "rtol_mroz_solver_point": 3e-6,
        "rtol_mroz_solver_inference": 3e-4,
    },
    # --- 独立実装（R等）とのクロスチェック ---
    # Rのglm()は、収束後の係数を`start`にした再fitを係数が動かなくなるまで繰り返して
    # 参照値を生成している（`benchmark/nonlinear/references/run_glm_crosscheck.R`参照）。
    # `glm()`の収束判定はデビアンスの変化量だけで、epsilon=1e-14でも係数が相対~1e-7
    # ずれて止まりうる（非正準リンクのprobitはFisher scoringの収束が線形で、appleで
    # ~6e-8）。このずれは観測情報行列の手計算とロバストSEで~1e-6に増幅される。さらに
    # `sandwich::estfun()`は1反復前の係数で作った作業重みを使うため、k=20では
    # ロバストSEの参照値に~1e-7のノイズが乗る。繰り返しの再fitでどちらも消える。
    # 限界効果もmarginaleffectsの有限差分の刻み幅を変数ごとに標準偏差の1e-5倍にして
    # 解析解に合わせてある。
    # atolは`ATOL_LOGIT_PROBIT_CROSSCHECK`（1e-12）。専用の許容誤差は置かず、信頼区間
    # （限界効果を含む、下限が0に近い項目を含む）・p値・appleも同じrtolで比べる。
    # 実測最大相対誤差（係数・SE・z・信頼区間・対数尤度・情報量規準・LR統計量・限界効果の
    # 全統計量。many_regressors・outlier_regressorを含む全シナリオ、cluster（均等・
    # 不均衡）、切片なし、mroz、apple）:
    #   Logit  ~3.5e-8（small_n/opg/conf_lower/x2、下限が0に近く増幅される）
    #   Probit ~2.8e-8（mroz/hc1/conf_upper/nwifeinc）。appleは~2e-9
    # p値は、`|ref|`が大きい項目の相対誤差がLogit~4.1e-8・Probit~6.5e-8。絶対誤差は
    # Logit~3.2e-10・Probit~2.9e-9で、`|ref|`が約1e-2以上の項目は`rtol*|ref|`で通る。
    # 一方、`|ref|`が約5e-6未満の裾のp値は`atol`=1e-12の下限で通るため、相対誤差が
    # rtolを超えていても検知できない（同じ係数のz値を厳密に比べて担保している）。
    # 基本rtol=2e-7は、信頼区間などの最大値に約5.7倍、p値を含む最大値（Probit）に
    # 約3倍のマージン（固定フィクスチャとの比較で、OS・BLAS差の揺れに備える）。
    # 係数の分散共分散行列（`<手法>_cov_crosscheck.json`）も同じrtolで比べる。要素ごとの尺度は
    # `sqrt(V_ii·V_jj)`（`assert_cov_params_close`）。実測の最大はこの尺度で
    # Logit 5.3e-10・Probit 6.8e-9（どちらも主リファレンスのstatsmodelsとRの両方、bfgs/lbfgsを除く）。
    # statsmodels自身のbfgs/lbfgsとの比較（`rtol_solver`）はLogit 1.6e-5・Probit 1.3e-5。
    "logit_crosscheck": {
        "rtol": 2e-7,
        "atol": ATOL_LOGIT_PROBIT_CROSSCHECK,
    },
    "probit_crosscheck": {
        "rtol": 2e-7,
        "atol": ATOL_LOGIT_PROBIT_CROSSCHECK,
    },
    # Tobit の交差検証は R `censReg`（`maxLik` エンジン）。survreg とは最適化実装が
    # 完全に独立（`nonlinear-common.md` 8章）。censReg 側の maxLik 収束を
    # reltol=1e-14 まで詰めた上で、合成シナリオは点推定・SE・限界効果とも
    # 相対 ~2e-9 で一致するため RTOL_MACHINE_PRECISION を適用する。
    # 行列（`tobit_cov_crosscheck.json`）も同じ許容誤差で比べる。実測の最大は
    # mroz/hc1の2.7e-7（`rtol_mroz`以内。censRegの収束限界による）。mroz以外の合成
    # シナリオは1e-8以内。
    "tobit_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        # high_condition_number（x1,x2 相関 0.999）の hc0/hc1 で、SE・z・信頼区間・
        # 限界効果 SE の相対誤差が実測 ~1.9e-8（点推定は ~1e-9 で一致）。悪条件下で
        # 2つの独立最適化器の解のごく僅かな差が分散系で増幅されるため。
        "rtol_high_condition_number": 5e-8,
        # mroz（hours 生スケール）は censReg の maxLik が survreg ほど収束が詰まらず、
        # SE・z・Wald 統計量・信頼区間・限界効果の SE/z/信頼区間が実測 ~1e-7〜3e-5
        # 乖離する（限界効果の信頼区間端点が 0 近傍の係数で相対誤差が最も増幅し hc0 で
        # ~3e-5）。係数・σ・対数尤度・限界効果・予測値・打ち切り適合度は ~3e-9 で
        # 一致。engine と主リファレンス survreg は同データで ~3e-10 一致するため、これは
        # censReg 側の収束限界であって本実装の問題ではない（mroz の厳密照合は
        # `test_tobit_reference.py` が担う）。
        "rtol_mroz": 1e-4,
        # boundary_df0（`tobit_reference`の同名エントリ参照。実測は主リファレンスと同じ）。
        "rtol_boundary_df0_point": 1e-6,
        "rtol_boundary_df0_inference": 5e-6,
        "rtol_boundary_df0_conf_int": 1e-5,
        # solver="bfgs"/"lbfgs" ケース（`tobit_reference` の同名エントリ参照。ただし
        # crosscheckの実測は変わっていないため1e-7のまま、tobit_referenceのみ
        # 2e-7に緩めた）。
        "rtol_solver": 1e-7,
        # solver×打ち切り重い・区間打ち切り・opg/hc0/hc1・クラスターの組み合わせ
        # （`tobit_reference`の同名エントリ参照）。実測最大相対誤差5e-7の約4倍。
        # mroz×solverはcensRegがmrozでsurvregと~1e-4乖離し見分けられないため
        # 掛け合わせない。
        "rtol_solver_combination": 2e-6,
    },
    # --- 本実装内の不変条件（リファレンス実装との比較ではない） ---
    # 同じ入力に対して計算経路が異なる出力どうしの一致の確認（`ols_api`と同じ方針、
    # 根拠は`_tolerances_linear.py`の`ols_api`のコメント参照）。
    # `aic`/`bic`/`df_resid`と、`log_likelihood`・パラメータ数から組み立て直した値の
    # 一致（`σ`を含む総パラメータ数`k+1`を使う代数的な恒等式）。同じ式なので実測の
    # 相対差は0。浮動小数点の評価順の違いだけを吸収する幅を置く。
    "tobit_api": {
        "rtol_information_criterion": 1e-12,
        # `predict()`を、同じ推定結果の係数・`sigma`から閉形式（`scipy.stats.norm`の
        # `cdf`/`pdf`）で組み立てた値と比べる。`expected_latent`は同じ線形結合で相対差0、
        # `prob_uncensored`・`expected_observed`は正規分布の関数の実装差が出て、実測最大
        # 相対差は2.4e-11。約40倍のマージンを置く。
        "rtol_predict_closed_form": 1e-9,
        # 下限よりずっと下の`x'β`で、`expected_uncensored`を漸近形`σ²/(-x'β)`と比べる
        # （打ち切った項は相対`2σ²/x'β²`で、`|x'β|>=1e8`では丸め以下）。
        # 実測最大相対差は3.1e-16（`|x'β|`が1e8〜1e30の400点）。
        "rtol_predict_far_tail": 1e-13,
        # 効かない境界（右打ち切りの下限`-1e200`・左打ち切りの上限`1e200`）の有無で、同じ
        # データの予測値・限界効果（`expected_uncensored`を含む4 target）を比べる。
        # 実測の相対差は0。
        "rtol_non_binding_bound": 1e-10,
        # `z`が数百〜数千の観測を含むデータで、`expected_uncensored`の平均限界効果とその
        # 標準誤差を、漸近級数・`scipy.stats.truncnorm`によるデルタ法の再計算と比べる
        # （`test_marginal_effects_expected_uncensored_far_in_the_tail_*`）。
        # 実測の最大相対差は効果が`1e-14`台、標準誤差が`4e-12`（左・右・両側の3構成）。
        "rtol_far_tail_effect": 1e-9,
        "rtol_far_tail_std_error": 1e-8,
        # `expected_observed = prob_uncensored * expected_uncensored`の恒等式。実測の最大は
        # 相対1.0e-14。約10倍のマージン。
        "rtol_predict_identity": 1e-13,
        # `censoring_fit_check()`の率の合計が1、観測した率が標本の割合と一致する。実測の最大は
        # 1.1e-16。下限の1e-12を置く。
        "rtol_rate": 1e-12,
    },
    # `predict(new_data=...)`を、同じ推定結果の係数からリンク関数（Logitは`1/(1+e^-z)`、
    # Probitは`scipy.stats.norm.cdf`）で組み立てた値と比べる
    # （`check_predict_with_include_intercept_false_and_x_named_const`）。
    # 確率が極小（実測で1e-3〜1e-16）なので、絶対誤差では裾の誤りを見逃す。
    # 相対誤差だけで比べる（`atol`は0）。
    # Logitは同じ式で、実測最大相対差は2.0e-16（丸め誤差）。
    "logit_api": {
        "rtol_predict_closed_form": 1e-12,
    },
    # Probitは正規分布の累積分布関数の実装差（本実装と`scipy.stats.norm.cdf`）が出て、
    # 実測最大相対差は8.0e-11。約12倍のマージンを置く。
    # 基準に`statistics.NormalDist().cdf`は使わない。Python 3.12・3.13では
    # `0.5 * (1 + erf(x))`で実装されていて、確率が1e-16近くまで小さいと桁落ちで
    # `2**-53`に丸まり、3.14（`erfc`）と値が変わる。
    "probit_api": {
        "rtol_predict_closed_form": 1e-9,
    },
    # Heckman の`_api.py`。
    # rtol_identity: 本実装内の恒等式（`rho * sigma`、`hc1`の補正係数、限界効果の共分散の対角と
    #   標準誤差）。丸め誤差だけなので下限の1e-12を置く。
    # rtol_predict_closed_form: `predict()`を、公開している係数から`scipy.stats.norm`で
    #   組んだ値と比べる。実測の最大相対差は8.4e-15で、基本方針の1e-8を使う。
    # min_rel_cluster: クラスター列を変えたときの、アウトカム式の標準誤差の相対差の下限。
    # rtol_mean_shift: 選択式の説明変数に`2^30`を足したときの、切片以外の係数と標準誤差の差。
    #   実測の最大相対差はtwo-stepが`9e-16`、最尤推定が`5e-14`で、下限の`1e-12`を置く。
    "heckman_api": {
        "rtol_identity": 1e-12,
        "rtol_predict_closed_form": 1e-8,
        "min_rel_cluster": 1e-3,
        "rtol_mean_shift": 1e-12,
    },
    # Heckman の主リファレンス R `sampleSelection`（`_reference.py`）。`sampleSelection`の
    # 最尤推定（rtol_mle）は基本方針の`1e-8`（実測の最大: 係数`3e-12`・分散共分散行列`2.4e-11`）。
    # two-step は内部の Probit に収束条件を渡せず、既定の条件で止まる（`glm`を`epsilon=1e-15`で
    # 解いた値との差が mroz で`1e-8`）。実測の最大相対差は係数`1.0e-8`・分散共分散行列`1.4e-8`・
    # 予測値`1.5e-8`で、約7倍のマージンを置く。
    "heckman_reference": {
        "rtol": 1e-7,
        "rtol_mle": 1e-8,
    },
    # Heckman の独立な R の計算と`momentfit`（`_crosscheck.py`）。独立な計算は基本方針の`1e-8`
    # （実測の最大: 係数`4e-12`・標準誤差`2e-9`・分散共分散行列`4e-9`）。
    # rtol_conf_int: 係数の区間の端点が0に近いと相対誤差が大きくなる（実測の最大は mroz の
    #   クラスターの`expersq`で`2.1e-7`、約10倍）。限界効果の区間は標準誤差を尺度にした下限を置く。
    # rtol_p_value: 裾のp値は統計量の誤差が`z²`倍になる（実測`5e-8`、約20倍）。
    # rtol_default_tol: 既定の`tol`（1段目が`7e-9`ずれて止まる）での`solver`ごとの照合。
    # 最尤推定と独立な計算の比較は、信頼区間も`rtol`で比べる（実測の最大: 係数`4e-13`・
    #   分散共分散行列`5e-10`・信頼区間`6e-10`・p値`1e-8`）。
    # rtol_momentfit*: `momentfit`は微分と推定が数値計算。実測の最大は係数`4e-8`・
    #   標準誤差`1.3e-7`・分散共分散行列`2.6e-7`で、約10倍のマージンを置く。
    "heckman_crosscheck": {
        "rtol": 1e-8,
        "rtol_conf_int": 2e-6,
        "rtol_p_value": 1e-6,
        "rtol_default_tol": 1e-7,
        "rtol_momentfit_params": 4e-7,
        "rtol_momentfit": 2e-6,
    },
    # OrderedLogit の主リファレンス statsmodels `OrderedModel`（newton、tol=1e-14）。
    # statsmodels は Hessian もスコアも数値微分なので、区分ごとに実測から決める
    # （区分は`tests/support/nonlinear/_ordered_choice_checks.py`のモジュール docstring）。
    # rtol_params: 点推定・適合度・確率。合成データの実測最大 1.6e-8（many_regressors の
    #   点推定。適合度は 2e-13、確率は 1.5e-9）に約3倍のマージン。
    # rtol_params_real_data: 実データ（happiness・beauty）の点推定（同じ区分の適合度もこの値で
    #   比べる。適合度の実測は 2e-13）。実測最大 2.8e-7
    #   （0 に近い係数、happiness の female ≈ -0.0089 の絶対誤差 2.5e-9。statsmodels の
    #   数値勾配が 0 になる点で止まるため。本実装は tol=1e-12 でも 1e-14 しか動かず、
    #   statsmodels と R も互いに 1e-7 級ずれる）に約1.8倍のマージン。
    # rtol_se: SE と共分散。実測最大 1.2e-5（beauty/hc0 の共分散。SE は 5.3e-6）。
    # rtol_inference: z・p 値・信頼区間。実測最大 4.1e-5（happiness/cluster の p 値。
    #   z が大きいと p 値の相対誤差は z の相対誤差の約 z² 倍になる）。
    # rtol_se_large_means: large_means の SE 系（平均の大きい列で statsmodels の数値
    #   Hessian が悪条件になる）。実測最大 4.0e-5（共分散、hc0）。z・p 値・信頼区間も
    #   この値で比べる（実測最大 2.0e-5）。
    # rtol_solver: bfgs/lbfgs の点推定を statsmodels の newton の葉と比べる値。実測最大
    #   4.3e-7（happiness/cluster、lbfgs。本実装の newton との差は最大 4.5e-7 で、
    #   `OrderedLogitOptions.tol`の doc の目安）。同じ区分の適合度・確率もこの値で比べる（実測は
    #   適合度 2e-13、確率 2.8e-8）。SE 系は newton と同じ区分の値で比べる。
    # atol: Logit/Probit の主リファレンスと同じ 1e-9（反復最適化で 0 近傍に乗る誤差の下限）。
    "ordered_logit_reference": {
        "rtol_params": 5e-8,
        "rtol_params_real_data": 5e-7,
        "rtol_se": 3e-5,
        "rtol_inference": 1e-4,
        "rtol_se_large_means": 1e-4,
        "rtol_solver": 1e-6,
        "atol": 1e-9,
    },
    # OrderedLogit の R `MASS::polr` + `sandwich`（hc1・opg は主リファレンス）。
    # polr は BFGS 固定で、再 fit を繰り返しても点推定が締まらない（最後の再 fit の
    # 係数の最大相対変化は 8e-7 程度で止まる）。SE は polr の解析勾配の差分（ndeps=1e-5）と
    # estfun.polr の解析スコアから作るので点推定より精度が良い。
    # rtol_params: 点推定・適合度・確率。実測最大 1.3e-6（high_condition_number の点推定。
    #   確率は 3.7e-7、適合度は 1.2e-13）に約2倍のマージン。
    # rtol_se: SE と共分散。実測最大 4.1e-7（large_means/hc0 の共分散）。
    # rtol_inference: z・p 値・信頼区間。実測最大 1.3e-5（high_condition_number/hc1 の
    #   信頼区間の端点。0 に近い端点に点推定の誤差が乗る。p 値は 9.6e-6、z は 1.3e-6）。
    # atol は Logit/Probit のクロスチェックと同じく丸め誤差程度に下げ、相対誤差で比べる。
    # atol_r_probability: R のカテゴリ別確率との比較の絶対誤差の下限。logit は裾が重く、
    # 確率が桁落ちするほど小さくならないので 0（相対誤差だけで比べる）。
    # 限界効果（R`marginaleffects`の全 at と`erer::ocME`の平均点。区分は`_ordered_choice_checks.py`
    # の`check_r_margeff`）。marginaleffects は効果も SE も数値微分なので、点推定より緩い。
    # rtol_margeff_effect: 効果。実測最大 1.4e-6（合成データ。実データは 3.7e-7）に約2倍のマージン。
    # rtol_margeff_effect_real_data: 実データの効果。合成データと同じ値（実測は上記）。
    # rtol_margeff_se: SE と z。実測最大 1.6e-5（beauty。合成データは 5.3e-6）。
    # rtol_margeff_inference: p 値と信頼区間（端点は SE を尺度にした絶対誤差でも許す）。
    #   実測最大 4.7e-5（sparse_category/opg の median の p 値）。
    # rtol_margeff_se_unstable / rtol_margeff_inference_unstable: `MARGEFF_UNSTABLE`の（シナリオ, at）。
    #   実測最大 SE 2.5e-4・p 値 5.9e-3（large_means/opg の mean）。
    # rtol_erer_effect / rtol_erer_se: erer（解析的なデルタ法）との比較。実測最大 効果 1.4e-6・
    #   SE 2.5e-7（high_condition_number）。効果は polr の点推定の誤差が乗る。
    "ordered_logit_crosscheck": {
        "rtol_params": 3e-6,
        "rtol_se": 1e-6,
        "rtol_inference": 3e-5,
        "atol": ATOL_LOGIT_PROBIT_CROSSCHECK,
        "atol_r_probability": 0.0,
        "rtol_margeff_effect": 3e-6,
        "rtol_margeff_effect_real_data": 3e-6,
        "rtol_margeff_se": 4e-5,
        "rtol_margeff_inference": 1e-4,
        "rtol_margeff_se_unstable": 3e-3,
        "rtol_margeff_inference_unstable": 3e-2,
        "rtol_erer_effect": 1e-5,
        "rtol_erer_se": 1e-6,
    },
    # OrderedLogit の`predict()`の各行の確率の和と 1 の差（本実装内の不変条件）。
    # 実測最大 2.2e-16（丸め誤差）。
    # atol_marginal_effect_sum: `marginal_effects()`の効果の、各列のカテゴリ方向の和と 0 の差
    #   （確率の和が1であることからの不変条件）。実測最大 1.2e-14（丸め誤差）。
    "ordered_logit_api": {
        "atol_probability_sum": 1e-12,
        "atol_marginal_effect_sum": 1e-12,
    },
    # MultinomialLogit の`_api.py`（本実装内の不変条件と、係数から手で作る確率との照合）。
    # atol_probability_sum: 予測確率の各行の和と 1 の差（丸め誤差）。実測最大 2.2e-16。
    # rtol_probability: `params`からsoftmaxで作り直した確率と`predict()`の差（別の演算順での再計算）。
    #   実測最大 6.7e-16。
    # rtol_identity: 結果の欄どうしの恒等式（z値・信頼区間の中心・LR・疑似決定係数・共分散の対角・
    #   帰無モデルの対数尤度の閉形式）。実測最大 2.5e-16 級。
    # rtol_base_category: 基準カテゴリを変えて推定し直した係数・標準誤差・対数尤度の差（同じ尤度の
    #   別の最適化）。実測最大 2.2e-15。
    # MultinomialLogit の主リファレンス statsmodels `MNLogit`（newton、tol=1e-12）。`rtol`は係数の
    # 推論と適合度、`rtol_margeff`は限界効果の値、`rtol_margeff_se`は限界効果の標準誤差・z値・p値
    # （区間の端は参照値の標準誤差を掛けた絶対差の上限にする）。いずれも基本の1e-8で、合成データの
    # 一部は本実装の`tol`を1e-8に締めて比べる（`_multinomial_checks.TIGHT_TOL_SCENARIOS`）。
    # 絶対誤差の下限は置かない。実測の最大は、合成データ2.2e-9（限界効果のp値だけ1.2e-8）、実データ
    # （alcohol）9e-13。
    "multinomial_logit_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_margeff": RTOL_MACHINE_PRECISION,
        "rtol_margeff_se": RTOL_MACHINE_PRECISION,
        # 限界効果のp値の相対誤差は、z値の誤差が約z²倍になる（p値が5e-19の葉で実測1.2e-8）。
        "rtol_margeff_p": 1e-7,
    },
    # `bfgs`・`lbfgs`をstatsmodelsの`newton`の値と比べる（上の表に重ねる）。停止点の差が残る。
    # 実測の最大は5.7e-7（baselineの限界効果のz値）で、約5倍のマージン。
    "multinomial_logit_solver": {
        "rtol": 3e-6,
        "rtol_margeff": 3e-6,
        "rtol_margeff_se": 3e-6,
        "rtol_margeff_p": 3e-6,
    },
    # MultinomialLogit のクロスチェック（hc1・opg は主リファレンス）R `nnet::multinom` + `sandwich`。
    # 係数の推論と適合度は基本の1e-8（BFGSの点推定にNewtonの仕上げをした参照値）。限界効果は
    # `marginaleffects`のデルタ法のヤコビアンと微分が数値微分なので緩める: 効果（実測4.6e-8）、
    # 標準誤差とz値（実測1.8e-6）、p値（実測6.2e-5）のそれぞれに約10倍のマージン。係数側の実測の
    # 最大は4.9e-9。
    "multinomial_logit_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_margeff": 5e-7,
        "rtol_margeff_se": 2e-5,
        "rtol_margeff_p": 5e-4,
    },
    "multinomial_logit_api": {
        "atol_probability_sum": 1e-12,
        "rtol_probability": 1e-8,
        "rtol_identity": 1e-8,
        "rtol_base_category": 1e-8,
        # 列ごとの限界効果のカテゴリ方向の和（0）。実測の最大は6.6e-16。
        "atol_marginal_effect_sum": 1e-12,
        # `predict()`の中心差分（刻み1e-5）と限界効果の相対差。打ち切りと丸めの誤差が残るので、
        # 参照実装との照合（1e-8）より緩くする。実測の最大は2.5e-10（カテゴリ数3・4・10）。
        "rtol_derivative": 1e-6,
        # 限界効果の共分散の階数の判定（最大固有値に対する比）。階数に入る最小の固有値と、
        # 入らない固有値の間のどこでも判定できる。
        "rtol_rank": 1e-9,
    },
    # OrderedProbit の主リファレンス statsmodels `OrderedModel`（distr="probit"、newton、
    # tol=1e-14）。区分は OrderedLogit と同じ（`_ordered_choice_checks.py`）。
    # rtol_params: 点推定・適合度・確率。合成データの実測最大 1.3e-7（boundary_df1 の閾値。
    #   n=4 で尤度が平らなので、本実装の newton が既定の tol（勾配ノルムの絶対値 1e-6）で
    #   最大値の 1.3e-7 手前で止まる（statsmodels は 8e-11。対数尤度の差は 1e-14）。
    #   large_means 1.2e-7・many_regressors 6.9e-8 は statsmodels 側が手前で止まる。
    #   適合度は 2e-13、確率は 3.1e-9）に約2.3倍のマージン。
    # rtol_params_real_data: 実データの点推定。実測最大 4.4e-7（happiness の teens。
    #   statsmodels 側が手前で止まる）。
    # rtol_se: SE と共分散。実測最大 2.1e-5（many_regressors/hc0 の共分散。SE は 1.0e-5）。
    # rtol_inference: z・p 値・信頼区間。実測最大 6.0e-5（heteroskedastic/hc0 の信頼区間の
    #   端点。p 値は 1.7e-5）。
    # rtol_se_large_means: large_means の SE 系。実測最大 3.7e-5（hc0 の共分散）。z・p 値・
    #   信頼区間もこの値で比べる（実測最大 1.4e-5）。
    # rtol_solver: bfgs/lbfgs の点推定を statsmodels の newton の葉と比べる値。実測最大
    #   4.4e-7（happiness/cluster、lbfgs）。本実装の newton との差は最大 2.4e-7
    #   （many_regressors、bfgs）で、`OrderedProbitOptions.tol`の doc の目安。
    # atol: OrderedLogit と同じ 1e-9。
    "ordered_probit_reference": {
        "rtol_params": 3e-7,
        "rtol_params_real_data": 1e-6,
        "rtol_se": 5e-5,
        "rtol_inference": 2e-4,
        "rtol_se_large_means": 1e-4,
        "rtol_solver": 1e-6,
        "atol": 1e-9,
    },
    # OrderedProbit の R `MASS::polr(method="probit")` + `sandwich`（hc1・opg は主リファレンス）。
    # rtol_params: 点推定・適合度・確率。実測最大 3.8e-6（beauty の female。係数が 0.0099 と
    #   0 に近く、絶対差 3.7e-8 は SE の 5e-7 倍。polr は再 fit を 100 回しても止まりきらず、
    #   本実装の対数尤度の方が 6.8e-12 高い。合成データは 2.2e-7、適合度は 1.6e-13）に
    #   約2.6倍のマージン。
    # rtol_se: SE と共分散。実測最大 2.0e-6（boundary_df1/opg の共分散）。
    # rtol_inference: z・p 値・信頼区間。実測最大 7.1e-6（boundary_df1/hc1 の p 値）。
    # atol_r_probability: polr の`predict()`は確率を累積分布関数の差で計算するので、正規分布の
    #   薄い裾（near_separation）でごく小さい確率が桁落ちし、0 や相対 1e-4 ずれた値になる
    #   （[0, 1] の2つの値の差なので絶対誤差は数 eps）。本実装との差の実測最大 4.2e-17 に
    #   約24倍のマージン。裾の確率の精度は engine の`ln_normal_cdf`のテストが多倍長の参照値で
    #   確かめている。statsmodels との確率の比較（baseline の学習データと新規データ3行。
    #   ごく小さい確率は含まない）は相対誤差だけ（atol=0）のまま。
    # 限界効果は OrderedLogit と同じ区分。
    # rtol_margeff_effect: 効果。合成データの実測最大 7.8e-7。
    # rtol_margeff_effect_real_data: 実データの効果。実測最大 3.9e-6（beauty。点推定の
    #   rtol_params と同じく polr が止まりきらない葉）なので rtol_params と同じ 1e-5。
    # rtol_margeff_se: SE と z。実測最大 1.8e-5（合成データ。実データは 4.8e-6）。
    # rtol_margeff_inference: p 値と信頼区間。実測最大 3.5e-5（sparse_category/hc0 の median の
    #   信頼区間の上端。SE を尺度にした誤差）。
    # rtol_margeff_se_unstable / rtol_margeff_inference_unstable: 実測最大 SE 1.5e-3
    #   （near_separation/hc0 の median）・p 値 1.4e-2（large_means/opg の median）。
    # rtol_erer_effect / rtol_erer_se: 実測最大 効果 3.9e-6・SE 2.6e-7（beauty）。
    "ordered_probit_crosscheck": {
        "rtol_params": 1e-5,
        "rtol_se": 5e-6,
        "rtol_inference": 2e-5,
        "atol": ATOL_LOGIT_PROBIT_CROSSCHECK,
        "atol_r_probability": 1e-15,
        "rtol_margeff_effect": 3e-6,
        "rtol_margeff_effect_real_data": 1e-5,
        "rtol_margeff_se": 4e-5,
        "rtol_margeff_inference": 1e-4,
        "rtol_margeff_se_unstable": 3e-3,
        "rtol_margeff_inference_unstable": 3e-2,
        "rtol_erer_effect": 1e-5,
        "rtol_erer_se": 1e-6,
    },
    # OrderedProbit の`predict()`の各行の確率の和と 1 の差（本実装内の不変条件）。
    # 実測最大 2.2e-16（丸め誤差）。
    # atol_marginal_effect_sum: `marginal_effects()`の効果の、各列のカテゴリ方向の和と 0 の差
    #   （確率の和が1であることからの不変条件）。実測最大 1.2e-14（丸め誤差）。
    "ordered_probit_api": {
        "atol_probability_sum": 1e-12,
        "atol_marginal_effect_sum": 1e-12,
    },
}
