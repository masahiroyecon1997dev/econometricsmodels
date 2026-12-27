"""OLS・WLS（White・Breusch-Pagan・Breusch-Godfrey検定を含む）の許容誤差。

共通の定数と全体の方針は`_tolerances_common.py`、全系統を結合した
`TOLERANCES`は`_tolerances.py`を参照。キーはテストファイル名の接頭辞
（例: `test_ols_reference.py` → `"ols_reference"`）。
"""

from __future__ import annotations

from _tolerances_common import (
    ATOL_CROSSCHECK_FLOOR,
    ATOL_REFERENCE_FLOOR,
    RTOL_MACHINE_PRECISION,
)

LINEAR_TOLERANCES: dict[str, dict[str, float]] = {
    # HAC（Parzen・QS）のlinearmodels（主）・sandwich（クロスチェック）との比較
    # （`tests/linear/test_linear_hac_kernel_*.py`、ケースは`benchmark/linear/hac_kernel_cases.py`）。
    # 1ケースを除く実測最大相対誤差: 係数 2.5e-11、標準誤差 4.7e-11、係数の共分散行列 9.3e-11（尺度は
    # `assert_cov_params_close`の`sqrt(V_ii·V_jj)`）、係数のp値 1.3e-9、F統計量 1.9e-9、F p値 3.4e-9。
    # `rtol_ill_conditioned_*`は`prminwge`の`qs`・`bandwidth = n-1`だけ。この共分散は丸め誤差が
    # 増幅され、有理数で厳密に解いた値との差は参照側が大きい（F統計量はlinearmodelsが4.4e-8、
    # sandwichが2.6e-8、本実装が9e-13）。参照との実測最大相対誤差: F統計量 4.4e-8、F p値 7.6e-7、
    # 係数のp値 9.5e-9。約4倍のマージンを置く。
    "linear_hac_kernel": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_ill_conditioned_p_values": 4e-8,
        "rtol_ill_conditioned_f": 2e-7,
        "rtol_ill_conditioned_p": 3e-6,
    },
    # --- 主リファレンス（statsmodels/linearmodels/R）との数値比較 ---
    # 係数の分散共分散行列（`<手法>_cov.json`）も同じ`rtol`で比べる。要素ごとの尺度は
    # `sqrt(V_ii·V_jj)`で、絶対誤差のフロアは使わない（`assert_cov_params_close`）。
    # 実測の最大の差はこの尺度で1.1e-11（OLS・WLSの主リファレンスとRクロスチェックの全ケース。
    # 最大はOLSのRクロスチェックprminwge/hac）。
    "ols_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # White検定（`OLSResults.white_test()`）。statsmodelsの`het_white`との比較。
    # 補助回帰の`R²`から決まる閉形式のため機械精度一致（実測最大相対誤差は、既存のケースで1.5e-12、
    # 近従属の項を除く`401ksubs_polynomial`のp値で2.7e-11。このケースは`het_white`ではなく、
    # Rの`lm`と同じ項（許容誤差1e-7）を除いた補助回帰を`OLS`で当てて照合する）。p値は絶対誤差フロアを使わず相対誤差だけで比較する（`atol_p_value=0`）:
    # フィクスチャには1e-20〜1e-39の裾のp値（heteroskedastic・gpa2）があり、
    # フロアがあると`sf`を`1 - cdf`に変えて裾が0に潰れても通ってしまうため。
    # 統計量（LM・F）は絶対誤差フロアを併用する。
    "ols_white_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
    },
    # Breusch-Pagan検定（`OLSResults.breusch_pagan_test()`）。statsmodelsの
    # `het_breuschpagan(robust=True)`との比較。補助回帰の`R²`から決まる閉形式のため機械精度
    # 一致（本実装とフィクスチャの実測最大相対誤差1.5e-12、p値。近従属の列を含む
    # `baseline_near_dependent`は、`het_breuschpagan`に除いた後の列を渡して照合する）。p値は絶対誤差フロアを使わず
    # 相対誤差のみで比較する（White検定と同じ理由）。
    "ols_breusch_pagan_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
    },
    # Breusch-Godfrey検定（`OLSResults.breusch_godfrey_test()`）。statsmodelsの
    # `acorr_breusch_godfrey`（切片あり）との比較。補助回帰の残差二乗和から決まる閉形式の
    # ため機械精度一致（実測最大相対誤差4.5e-12、p値を含む）。p値は絶対誤差フロアを使わず
    # 相対誤差のみで比較する（フィクスチャには1e-108級の裾のp値があり、フロアがあると
    # `sf`を`1 - cdf`に変えて裾が0に潰れても通ってしまうため。White検定と同じ理由）。
    "ols_breusch_godfrey_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
    },
    # Jarque-Bera検定（`OLSResults.jarque_bera_test()`）。statsmodelsの`jarque_bera`との比較。
    # 残差の歪度・尖度から決まる閉形式のため機械精度一致（実測最大相対誤差は統計量1.7e-12、
    # 歪度1.7e-12。p値は`exp(-JB/2)`の閉形式で、裾の1e-152級も相対誤差で一致する）。p値は
    # 絶対誤差フロアを使わず相対誤差のみで比較する（White検定と同じ理由）。
    "ols_jarque_bera_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
    },
    # RESET検定（`OLSResults.reset_test()`）。F版はstatsmodelsの`linear_reset`、LM版は
    # `n * (SSR_r - SSR_u) / SSR_r`をstatsmodelsの`OLS`の残差二乗和から独立に計算した値との
    # 比較。残差二乗和から決まる閉形式のため機械精度一致（実測最大相対誤差は、`many_regressors`を
    # 除いて統計量・p値とも3e-12以下）。p値は絶対誤差フロアを使わず相対誤差のみで比較する。
    # `many_regressors`（説明変数が多く、`ŷ`の冪の列がほぼ共線）のF版だけは、`linear_reset`が
    # Wald検定を係数の推定値から作るため桁落ちし、残差二乗和から作る本実装・Rの`anova`と
    # 1.7e-6（F）・3.4e-6（p値）ずれる（LM版は1e-10で一致）。この2つだけ`rtol_ill_conditioned`
    # （実測の約3倍）で比べる。
    "ols_reset_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_ill_conditioned": 1e-5,
    },
    # Durbin-Watson検定（`OLSResults.durbin_watson_test()`）。statsmodelsの`durbin_watson`は
    # 統計量のみ。残差の差分の二乗和の比という閉形式のため機械精度一致。
    "ols_durbin_watson_reference": {"rtol": RTOL_MACHINE_PRECISION},
    # WLSの事後診断（`WLSResults`）の本実装内の不変条件（変換後データへのOLSの診断との一致、重みが全て1の
    # ときのOLSとの一致、重みの定数倍に対する不変性）。同じ計算を別の入口で通すだけなので機械精度で
    # 一致する。`rtol`は演算順の違いの余裕（実測の最大相対誤差は`wls_diagnostics_api`の測定値を参照）。
    # `min_rel_weighted_vs_ols`は、重みを使う診断がOLSの診断と異なること（効果）の検出の下限。
    # `atol_p_value`は、厳密なDurbin-Watson p値の数値積分の絶対誤差（約1e-16。`1e-15`未満のp値は
    # 解像しない）の余裕。`atol_statistic`は、RESETのLM統計量が小さいとき（`n·(SSR_r - SSR_u)/SSR_r`が
    # 2つの残差二乗和の差で桁落ちする）の絶対誤差（実測の最大は4.3e-13）の余裕。
    "wls_diagnostics_api": {
        "rtol": 1e-10,
        "atol_statistic": 1e-11,
        "atol_p_value": 1e-14,
        "min_rel_weighted_vs_ols": 1e-3,
    },
    # WLSの事後診断（`WLSResults.white_test()`等）と主リファレンス（statsmodels。重み付き残差
    # `WLS.wresid`で検定する）の比較。White・Breusch-Pagan・Jarque-Bera・Durbin-Watsonの統計量は閉形式で、
    # 機械精度一致（実測最大相対誤差は4.7e-13以下）。RESETは、`many_regressors`（説明変数が多く`ŷ`の冪の
    # 列がほぼ共線）のF版だけ、`linear_reset`がWaldを係数の推定値から作るため桁落ちし、残差二乗和から
    # 作る本実装と1.6e-6（F）・3.2e-6（p値）ずれる（OLSの`ols_reset_reference`と同じ。LM版は
    # 1.4e-10で一致）。この1ケースだけ`rtol_ill_conditioned`（実測の約3倍）で比べる。p値は絶対誤差の
    # フロアを使わず相対誤差のみで比べる。
    # 非既定の冪（`(2,)`・`(2, 4)`・`(2, 3, 4)`）のRESET（`reset_extra_powers`）も同じ桁落ちを受ける。
    # F統計量・F版のp値だけが少しずれるケースは、その項目だけ緩める。`rtol_reset_extra_powers_f`（5e-8）は
    # `scale_variance_mild`の`(2, 3, 4)`（F統計量1.4e-8、p値2.3e-9）と`baseline_extreme_weight`の`(2, 4)`
    # （F統計量4.3e-9、p値1.5e-8）、実測の約3倍。`many_regressors`の`(2,)`は`rtol_reset_many_regressors_f`
    # （2.5e-6。F統計量4.3e-7、p値7.4e-7、実測の約3倍。LM版は1e-12で一致）。`many_regressors`の`(2, 4)`・`(2, 3, 4)`は`linear_reset`の
    # F版が1.456（本実装・Rは1.372、約6%）・1.075（同0.973、約10%）、残差二乗和から作ったLM版が
    # 2.855（同2.859、約0.14%）・3.033（同3.047、約0.5%）と、生の冪の回帰（ほぼ共線）が桁落ちするので
    # statsmodelsとは照合しない（Rのクロスチェックで機械精度一致）。
    "wls_diagnostics_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_ill_conditioned": 1e-5,
        "rtol_reset_extra_powers_f": 5e-8,
        "rtol_reset_many_regressors_f": 2.5e-6,
    },
    # WLSの事後診断と独立実装（R。変換後データの重みなし`lm`に`lmtest`・`tseries`を当てる）の比較。
    # 閉形式のため機械精度一致（実測最大相対誤差は4.4e-12以下）。厳密なDurbin-Watson p値は、Rが実装する
    # Panのアルゴリズムの誤差で決まるため絶対誤差で比べる。説明変数が多く重みの範囲が広い
    # `baseline_wide_regressor_weight`（n=100）で片側2.6e-3・両側5.2e-3ずれる（OLSの最大4.4e-4より
    # 大きい）。本実装は独立な数値積分（`wls_diagnostics_independent`）と一致するので、ずれはR側にある。
    # `1e-2`は実測の最大（両側）の約2倍。
    "wls_diagnostics_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
        "atol_dw_exact": 1e-2,
        # `tseries::jarque.bera.test`自身のp値（`1 - pchisq`）は裾で桁落ちするので、これ以上の
        # p値だけ照合する（`ols_jarque_bera_crosscheck`と同じ）。
        "min_p_tseries": 1e-3,
    },
    # 厳密なDurbin-Watson p値と、独立なnumpy/scipy計算（`MAM`の固有値＋Imhofの反転式の`quad`。
    # 変換後の設計行列`sqrt(w)·[1, X]`）との比較。
    "wls_diagnostics_independent": {"atol_exact": 1e-8},
    "wls_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # 実データのクラスターロバスト推定（`card`・`card_poly`・`wage1`、OLS・WLS）と、
    # 有理数の厳密値（`_exact_cluster.py`）との比較。係数・標準誤差・全体Fを同じ`rtol`で
    # 比べる（絶対誤差のフロアは使わない。値は全て0から離れている）。実測の最大相対差は、
    # 係数2.1e-12・標準誤差1.0e-13・全体F 2.9e-12（いずれも経験年数の4次多項式で
    # `cond(X) = 4.7e5`の`card_poly`。他のケースは係数3.3e-14・標準誤差3.2e-14・全体F 5.2e-14
    # 以下）。`1e-10`は実測の最大の約35倍。`X'X`を明示的に反転してサンドイッチを組む経路は、
    # 同じ式を倍精度のnumpyで組んだ実測で、`card_poly`の全体Fが相対3e-8（OLS）・1e-9（WLS）、
    # 係数・標準誤差が1.5e-10ずれる。WLSの全体Fではこの許容誤差の10倍で、検出の余裕は小さい。
    # 他の2ケースはその経路でも2e-12以下で、精度の確認にとどまる。
    "ols_exact_cluster": {"rtol": 1e-10},
    "wls_exact_cluster": {"rtol": 1e-10},
    # --- 独立実装（R等）とのクロスチェック ---
    # 独立実装（R `lmtest::bptest`＋同じ補助回帰のlm）。同じく閉形式で機械精度一致
    # （実測最大相対誤差は1.1e-12、近従属の項を除く`401ksubs_polynomial`のp値で1.2e-11）。
    # p値は上と同じ理由で相対誤差のみ（`atol_p_value=0`）。
    "ols_white_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
    },
    # 独立実装（R `tseries::jarque.bera.test`）。統計量・歪度・尖度は機械精度一致（実測最大
    # 相対誤差1.7e-12）。p値はRの統計量からの`pchisq(lower.tail = FALSE)`と相対誤差のみで比べる。
    # `tseries`自身のp値（`1 - pchisq`）は裾で桁落ちする（`heteroskedastic`・`gpa2`で0、
    # `mroz`で相対差2.4e-9）ので、`p_value_tseries`が`min_p_tseries`以上のケースだけ照合する。
    "ols_jarque_bera_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
        "min_p_tseries": 1e-3,
    },
    # 独立実装（R `lm`に当てはめ値の冪を足して`anova`、`lmtest::resettest`は冪`2:3`の参考値）。
    # 残差二乗和から決まる閉形式のため機械精度一致（実測最大相対誤差は統計量・p値とも
    # 本実装との比較で3e-12以下、`many_regressors`も同じ）。p値は相対誤差のみで比べる。
    "ols_reset_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
    },
    # 独立実装（R `lmtest::bptest`＋同じ補助回帰のlm）。定数列・重複列を含む`Z`もここで
    # （Rに落とさせて）照合する。
    "ols_breusch_pagan_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
    },
    # 独立実装（R `lmtest::bgtest`、`fill = 0`）。切片なしのモデル（statsmodelsと定義が
    # 異なる）もここで照合する。実測最大相対誤差6.2e-12。
    "ols_breusch_godfrey_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
    },
    # 独立実装（R `lmtest::dwtest`）。統計量は閉形式で機械精度一致。正規近似のp値も閉形式の
    # モーメントなので機械精度一致。厳密なp値は、Rが実装するPanのアルゴリズム（誤差を
    # 打ち切りで制御する数値積分）の誤差で決まるため、絶対誤差で比べる。Panのアルゴリズムは
    # 観測数が増えると誤差が大きくなり、n=500の合成データで最大4.4e-4（`outlier_regressor`の
    # 両側検定。片側は2.2e-4）ずれる。本実装は独立なnumpy/scipyの数値積分（下の
    # `ols_durbin_watson_independent`）と1e-14台で一致するので、ずれはR側にある。n=20の
    # `small_n`は2e-15で一致する（`phillips`はn=56）。`1e-3`は実測の最大の約2倍。
    "ols_durbin_watson_crosscheck": {
        "rtol_statistic": RTOL_MACHINE_PRECISION,
        "rtol_normal": RTOL_MACHINE_PRECISION,
        "atol_exact": 1e-3,
    },
    # 厳密なp値と、独立なnumpy/scipy計算（`MAM`の固有値＋Imhofの反転式の`quad`）との比較。
    "ols_durbin_watson_independent": {"atol_exact": 1e-8},
    # classical/HC0-3/cluster/HACは機械精度一致（実測1e-14程度）のためRTOL_STRICTを
    # 適用する。HACのR側は`NeweyWest(adjust = FALSE)`: `adjust = TRUE`（`kernHAC`の既定。`NeweyWest`の既定は`FALSE`）は共分散全体に
    # `n/(n-k)`（IVのWu-Hausmanの補助回帰は`n/(n-k_aug)`）を掛けるが、本実装・statsmodels・
    # linearmodelsは掛けず、このスカラー倍だけが差の全てだった（標準誤差で
    # `sqrt(n/(n-k))-1`、F統計量で`n/(n-k)-1`。n=500・k=4で0.4%・0.8%、n=40で4%・11%）。
    # ATOLは絶対誤差フロア（ref値が0近傍のとき、相対誤差比較が意味を持たなくなるのを防ぐ）。
    "ols_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    "wls_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    # --- 本実装内の不変条件（リファレンス実装との比較ではない） ---
    # 同じ入力に対して計算経路が異なる出力どうしが、丸め誤差の範囲で一致することの
    # 確認。相対誤差は意味を持たない（参照値が0のものを含む）ため絶対誤差のみで比較する。
    # 実測は固定データ（n=100、`tests/conftest.py`の`dataset`等）での最大絶対差。
    # 実測の約30〜1000倍（別環境の丸め差を吸収できる幅）のマージンを置く。
    # 定数項ありOLSの残差和（理論上0）。実測最大3.0e-14。
    "ols_api": {
        "atol_residual_sum": 1e-12,
        # `hac_time`の行順入れ替え不変性（行を並べ替えて時間列を渡した推定と、
        # 時間順の入力の標準誤差の一致）。実測最大5.0e-16。
        "atol_hac_time_reorder": 1e-12,
        # 並べ替えが効いていることの確認（`hac_time`に行番号を渡して行順を
        # そのまま時間順とみなした推定との、標準誤差の相対差が超えるべき下限）。
        # 実測最小2.6e-2（約26倍のマージン）。
        "min_rel_hac_time_row_order_effect": 1e-3,
    },
    # 重み=1（または定数重み）のWLSとOLSの一致（r_squared・aic/bic・対数尤度・残差・
    # 予測値）。WLSは元スケールのy・重みから統計量を計算し直す経路
    # （`engine/src/linear/wls/statistics.rs`）、OLSはfaerの行列演算の経路を通るため加算順序に
    # 由来する差が出る。実測最大8.9e-16。
    "wls_api": {
        "atol_ols_invariant": 1e-12,
        # `hac_time`の行順入れ替え不変性と、並べ替えが効いていることの下限
        # （`ols_api`と同じ定義・同じ実測。重み=1のため値はOLSと一致する）。
        "atol_hac_time_reorder": 1e-12,
        "min_rel_hac_time_row_order_effect": 1e-3,
    },
    # 事後診断の、変数の尺度・位置の変換に対する不変性のp値（`tests/linear/test_ols_*.py`）。
    # 残差自体が丸め誤差の分だけ変わり、p値の裾で拡大される。実測の最大はWhite 9.9e-11、
    # Breusch-Pagan 1.1e-12、Breusch-Godfrey 1.1e-14。約10倍のマージン（下限1e-12）。
    "ols_white": {"rtol_invariance_p_value": 1e-9},
    "ols_breusch_pagan": {
        "rtol_invariance_p_value": 2e-11,
        # 教科書の公表値（小数2桁）。表示桁の丸めの半分。実測の最大は3.3e-3。
        "atol_textbook": 0.005,
    },
    "ols_breusch_godfrey": {"rtol_invariance_p_value": 1e-12},
}
