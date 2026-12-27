"""パネル（FE・RE）の許容誤差。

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

PANEL_TOLERANCES: dict[str, dict[str, float]] = {
    # --- 主リファレンス（statsmodels/linearmodels/R）との数値比較 ---
    # FEの主リファレンスはlinearmodels.PanelOLS。within変換後の閉形式解の
    # ためOLS/WLS/IVと同じ機械精度一致（実測相対誤差1e-14程度、classical/
    # hc1・1-way/2-way全て。cluster/dkは小標本補正がfixest型でlinearmodelsと
    # 一致しないためfixestクロスチェックのみ）。ただし2-way FEの`r_squared_within`
    # のみ、linearmodels自身がentityのみdemeanの別定義を使うため対象外
    # （テストコード側でこのフィールドの比較自体をスキップすること、
    # `benchmark/panel/references/linearmodels_ref.py`モジュールdoc参照）。
    # 係数の分散共分散行列（`fe_cov.json`・`re_cov.json`と、`fe_cov_crosscheck.json`・
    # `fe_plm_cov_crosscheck.json`・`re_cov_crosscheck.json`・`re_statsmodels_cluster_cov.json`・
    # `re_time_invariant_cov.json`・`re_two_way_cov.json`・`re_variance_method_cov.json`）も、各テストの
    # `rtol`で比べる。要素ごとの尺度は`sqrt(V_ii·V_jj)`（`assert_cov_params_close`）。実測の最大は
    # この尺度で、FE・REの主リファレンスとクロスチェックは2e-12以下。`re_time_invariant`・
    # `re_two_way`・`re_variance_method`は絶対年の列を含む入力で2e-8（time_invariant）・1e-8
    # （two_way）・1.2e-7（variance_method）まで大きくなる。標準誤差と同じく
    # `CONDITIONING_SENSITIVE_KEYS`に入れ、そこだけ`rtol_absolute_year`で比べる。
    "fe_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # FEIV（固定効果つきの2SLS）の`_lib.fit_fe_iv`の照合（`fe_iv_binding`）。参照は、ダミー変数を明示した
    # 2SLSのnumpy実装（Frisch-Waugh-Lovell。classical・hc1・hc2・hc3の共分散、過剰識別検定（Sargan・
    # ロバストなscore検定）、部分F、固定効果）。
    # within変換後の閉形式・交互射影の解で、実測の最大相対誤差は1e-10未満。
    "fe_iv_binding": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        # 頑健な`cov_type`のKleibergen-Paap rk Wald Fが、classicalの部分Fと違う値になること
        # （`cov_type`が使われていること）の検出の下限。実測の最小の相対差は0.52（hc1）。
        # その約1/10。
        "min_rel_robust_effect": 0.05,
    },
    # FEIV（固定効果つきのGMM）の`_lib.fit_fe_iv`の照合（`fe_iv_gmm_binding`）。参照は、ダミー変数への回帰の
    # 残差で固定効果を除いた列から、点推定・重み行列（classical・robust・cluster）・サンドイッチ共分散
    # （classical・hc1・hc2・hc3）・Hansen J・C統計量をLU分解のnumpyで組んだ実装（本実装の定義に沿った手計算
    # で、独立な第三者実装ではない。engineの単体テストがダミー変数を明示した`iv::gmm`との照合を持つ）。
    # within変換後の閉形式・交互射影の解で、実測の最大相対誤差は係数 1e-15、標準誤差 1e-14、共分散 4e-14、
    # Wald 2e-14、Hansen J 4e-15、within R² 3e-16、C統計量 3e-14（`J_e`・`J_c`は1e-15）。
    "fe_iv_gmm_binding": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # FE-GMM（`FEIV`）の主リファレンスは、within変換後のデータに当てたlinearmodels `IVGMM`
    # （`fe_iv_gmm.json`・`fe_iv_gmm_cov.json`。1-way・2-way・3-way、`fe_iv_datasets.SCENARIOS`の全シナリオ、one_step・
    # two_step（classical・robust・cluster重み）・iterated、classical・hc1・cluster・時点・region・sectorの
    # クラスター・dk・hc2・hc3）。
    # 固定効果を除く計算は、本実装の閉形式・交互射影とは別（群の平均・ダミー変数行列への`lstsq`）。係数・
    # Hansen J・反復回数は`IVGMM`のまま、標準誤差は漸近共分散に小標本補正のスカラー（手書き）を掛ける。
    # 実測の最大: 係数 8e-14（相対）、標準誤差 9e-13、共分散行列 2e-12（`sqrt(V_ii·V_jj)`尺度）、信頼区間 3e-10
    # （悪条件のHC3）、Wald 5e-13、Hansen J 2e-13、R² 7e-16、p値 9e-11（Wald・Hansen Jのp値は1e-13）、
    # 反復回数は完全一致（悪条件のシナリオ`high_condition_number`が最大）。p値は裾が丸め誤差を増幅するため、相対誤差1e-6を
    # 絶対誤差の下限なしで使う（`fe_iv_reference`と同じ）。
    "fe_iv_gmm_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-GMMのR momentfitによる独立クロスチェック（`fe_iv_gmm_crosscheck.json`・`fe_iv_gmm_cov_crosscheck.json`。
    # 1-way・不均衡・2-way・不均衡な2-way・3-way、one_step・two_step（3つの重み）・iterated × classical・hc1・
    # cluster）。実測の最大: 係数 7e-15（相対）、標準誤差 5e-14、共分散行列 1e-13、信頼区間 9e-15、Wald 1e-13、
    # Hansen J 1e-13。FE-2SLSの`hc1`・個体クラスターの`overid_statistic`を同じJと比べるテストも使う
    # （実測の最大 1e-13）。
    "fe_iv_gmm_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-GMMの連続更新GMM（`gmm_type="cue"`）の主リファレンス（`fe_iv_gmm_cue.json`・`fe_iv_gmm_cue_cov.json`。
    # within変換後のデータへの`IVGMMCUE`（`center=False`）。ケースは`cue_cases()`）。目的関数が最適点の
    # 近くで平坦で、参照も本実装も数値最適化なので、閉形式の許容誤差は使わない。実測の最大（相対）:
    # - `rtol`（均衡・不均衡・2-way・3-way・多内生変数・時点が多い・不均一分散・自己相関）: 3.5e-8
    #   （Wald。係数は1.4e-8）。
    # - `rtol_moderate`（外れ値と偏ったクラスター）: 1.6e-7（3-wayの偏ったクラスターの係数の分散共分散行列）。
    # - `rtol_flat`（目的関数が平坦になりやすいシナリオ: 小標本・弱操作変数・悪条件・高次元・尺度の差）:
    #   2.7e-6（`small_n`のp値。`weak_instruments`の信頼区間の端点1.9e-6、`many_regressors`の
    #   係数の分散共分散行列1.4e-6、係数は9.5e-7）。
    # - `rtol_boundary`（自由度の境界）: 7.4e-6（2-wayの`df1_boundary_two_way`のrobust重み）。
    # - `rtol_real`（実データ）: 係数7.8e-6・標準誤差5.3e-7・z値7.9e-6。p値と信頼区間の端点は係数の差が
    #   増幅されるので`rtol_real_tail`（実測2.4e-5・3.2e-5。`jtrain`・`crime4`の`cluster`重み）。
    # 古典的な重みの`IVLIML`（閉形式のオラクル）との照合`rtol_liml`は実測の最大5.9e-8（`jtrain`）の約17倍。
    # p値は他の統計量と同じ許容誤差で比べる（裾の1e-100級のp値は、係数の相対差が指数的に増幅されて
    # 相対誤差1e-4になるので、相対誤差だけでは比べない。z値を同じ許容誤差で比べている）。
    "fe_iv_gmm_cue_reference": {
        "rtol": 1e-7,
        "rtol_moderate": 1e-6,
        "rtol_flat": 2e-5,
        "rtol_boundary": 5e-5,
        "rtol_real": 5e-5,
        "rtol_real_tail": 2e-4,
        "rtol_liml": 1e-6,
        # Hansen Jは`S(β̂)`で作った`J(β̂)`で、係数の差の2乗のオーダーでしか動かない（`β̂`が最小点なので）。
        # 実測の最大は5.7e-10（`many_regressors`）なので、約9倍。
        "rtol_j": 5e-9,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # FE-GMMの連続更新GMMのR momentfitによる独立クロスチェック（`fe_iv_gmm_cue_crosscheck.json`・
    # `fe_iv_gmm_cue_cov_crosscheck.json`。robust・cluster重み。古典的な重みは比べない）。`momentfit`は
    # `optim`の収束判定と数値勾配の刻みを締めて呼ぶ（`run_momentfit.R`）。実測の最大（相対）: 合成データは
    # 信頼区間の端点が2.7e-7（`high_condition_number`。他は4.5e-8以下）、実データ（`crime4`・`jtrain`）は
    # 2.1e-7（信頼区間の端点）。`rtol`は約7倍。Hansen Jは絶対誤差の下限内。
    "fe_iv_gmm_cue_crosscheck": {
        "rtol": 2e-6,
        "rtol_j": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # FE-GMMのWindmeijer補正のR plm::pgmmによる独立クロスチェック（`fe_iv_gmm_windmeijer_crosscheck.json`・
    # `fe_iv_gmm_windmeijer_cov_crosscheck.json`。within変換後の列を階差に持つ擬似パネル）。実測の最大（相対）:
    # 係数1.1e-12・標準誤差3.6e-13・共分散（要素の尺度`sqrt(V_ii·V_jj)`）7.3e-13・Wald 1.9e-13・
    # Hansen J 1.5e-13・信頼区間の端点1.9e-11・p値1.2e-10（係数・Wald・Jのp値の最大）。基本の1e-8を使う。p値は裾の小さい値に
    # なりうるので絶対誤差の下限を置かない。
    "fe_iv_gmm_windmeijer_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": RTOL_MACHINE_PRECISION,
        "atol_p_value": 0.0,
    },
    # FE-GMMのWindmeijer補正（`test_fe_iv_gmm_windmeijer.py`）。`rtol_oracle`は独立のnumpyオラクル
    # （within変換した列に`D`の中心差分で組む）との比較で、数値微分の誤差が支配する。実測の最大は要素の尺度
    # `sqrt(V_ii·V_jj)`で4.0e-11。補正が標準誤差を変えている大きさは実測の最小が2.5e-2で、`min_rel`は
    # その約1/10（補正が効かなくなったら気づけるように）。
    "fe_iv_gmm_windmeijer": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_oracle": 1e-8,
        "atol": ATOL_REFERENCE_FLOOR,
        "min_rel_windmeijer_effect": 2.5e-3,
    },
    # FE-GMMのC統計量の参照（`fe_iv_gmm_c_statistic.json`はnumpyのオラクル、`fe_iv_gmm_c_statistic_crosscheck.json`は
    # R momentfit。どちらもwithin変換後のデータ）。実測の最大: 統計量・`J_e`・`J_c`とも1e-13（相対）。
    # p値は統計量から求めるχ²の裾なので、相対誤差1e-6を絶対誤差の下限なしで使う。
    "fe_iv_gmm_c_statistic": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-GMMの連続更新GMMのC統計量（`fe_iv_gmm_cue_c_statistic.json`。within変換後のデータへの
    # numpy・scipyのオラクル）。本実装（L-BFGS）もオラクル（Levenberg-Marquardt）も数値最適化だが、
    # 最小点の`J`は係数の誤差の2乗のオーダーでしか動かない。実測の最大（相対）は統計量・`J_e`・`J_c`が1.4e-13、
    # p値が3.7e-13。
    # p値は絶対誤差の下限なしの相対誤差で比べる。
    # `rtol_cap`は上限が効くケース: 上限の値は最小点でない`J_c`なので係数の誤差の1次で動く
    # （実測4e-11）。
    "fe_iv_gmm_cue_c_statistic": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_cap": 1e-7,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": RTOL_MACHINE_PRECISION,
    },
    # FE-GMMのHansen JとC統計量のivreg2rによるクロスチェック（`fe_iv_gmm_ivreg2r_crosscheck.json`。
    # within変換後のデータに2段階GMMを当て、`dofminus`に吸収した効果の数を渡す）。実測の最大（相対）: Hansen J
    # 9.6e-14、C統計量 9.7e-14、p値 3.2e-13。許容誤差は基本の1e-8（ivreg2rの値は全桁で取り出している。
    # `run_ivreg2r_gmm.R`参照）。p値は統計量から求めるχ²の裾なので、絶対誤差の下限を置かない。
    "fe_iv_gmm_ivreg2r_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 0.0,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-8,
    },
    # FE-GMMからFE-2SLSへの還元（`reduction_cases()`: 重みが`(Z'Z)⁻¹`の定数倍の`one_step`・`two_step`の
    # `classical`重みは過剰識別でも全ケース、丁度識別は`just_identified`の1-wayでどの重みでも）。
    # この場合のGMMの共分散はFE-2SLSと同じなので、FE-2SLSの参照（fixest・plm。`fe_iv.json`・`fe_iv_plm_crosscheck.json`）の
    # 係数・標準誤差・共分散行列と比べる。許容誤差は`fe_iv_reference`・`fe_iv_plm_crosscheck`と同じ。
    # 実測の最大: fixestに対して係数 1e-13（相対）、標準誤差 1e-12、共分散行列 2e-12、Sargan 3e-12、plmに対して
    # 係数 5e-14、標準誤差 3e-13、共分散行列 6e-13。
    # 同じキーを、GMMの第一段階・弱操作変数診断・Wu-Hausman・固定効果の整合性テスト
    # （`test_fe_iv_gmm_first_stage.py`・`test_fe_iv_gmm_fixed_effects.py`。同じ共有実装をFE-2SLSと
    # GMMから呼んだ結果の比較）と、2SLSの`c_stat()`のテスト（`test_fe_iv_c_statistic_2sls.py`）が使う。
    # 実測の最大（`reduction_cases()`の全ケース）: 第一段階の係数・標準誤差・t値、部分F、Cragg-Donald、rk LM、
    # rk Wald F、有効F、Wu-Hausmanの統計量とp値はFE-2SLSとビット一致（相対誤差 0）、固定効果は絶対誤差 3e-15。
    # fixestに対する部分F・rk Wald F・Wu-Hausmanは上のFE-2SLSの実測（4e-11以下）と同じ。
    # 丁度識別のHC2・HC3（R `ivreg` + `sandwich`、全推定方式・重み）は係数 4e-15、標準誤差 2e-15（相対）。
    # `fixed_effects()`の独立な照合（`test_fe_iv_fixed_effects_components.py`）。本実装と別の計算
    # （構造残差のダミー変数への射影、グループ平均）で作り直した値との比較。基本方針の相対誤差1e-8。
    "fe_iv_fixed_effects": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    "fe_iv_gmm_reduction": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
        # 2SLSの`c_stat()`が`cluster`の列を使うこと（地域と個体のクラスターで値が違うこと）の
        # 検出の下限。実測の最小の相対差は0.92。その約1/10。
        "min_rel_cluster_effect": 0.1,
    },
    # FE-2SLS（`FEIV`）の主リファレンスはR fixest（`fe_iv.json`・`fe_iv_cov.json`。1-way・2-way・3-way、
    # classical・hc1・cluster・dk、悪条件・外れ値・多列・自由度の境界を含む）。within変換後の閉形式・
    # 交互射影の解で、fixestの`ssc()`既定に本実装の小標本補正と自由度が合っているため機械精度で一致する。
    # 実測の最大: 係数 6e-14（相対）、標準誤差 1e-12、共分散行列 2e-12（`sqrt(V_ii·V_jj)`尺度）、信頼区間 1e-11、
    # 係数のp値 9e-12、全係数のWald F 2e-12（p値 2e-11）、Wu-Hausman 1e-12、部分F 2e-14、
    # Sargan（`e'e/n`の尺度を`(n-n_absorbed)/n`倍）3e-12、hc1・clusterのHansen J（IVGMM）2e-13、
    # rk Wald F 4e-11。p値は裾が丸め誤差を増幅するため、
    # 相対誤差1e-6を絶対誤差の下限なしで使う（`fe_multi_way_reference`と同じ）。
    "fe_iv_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-2SLSのダミー変数を明示した2SLS（linearmodels IV2SLS、HC2・HC3はR ivreg + sandwich）によるクロスチェック
    # （`fe_iv_dummy_crosscheck.json`・`fe_iv_dummy_cov_crosscheck.json`）。Frisch-Waugh-Lovellで本実装と
    # 同じ量を、within変換を使わずに計算する。実測の最大: 係数 3e-13、標準誤差 4e-13、共分散行列 7e-13、
    # Wu-Hausman 8e-14、Cragg-Donald 3e-15、rk LM 3e-15、rk Wald F 4e-13、Sargan 1e-12、Hansen J（score検定）
    # 2e-13、R² 1e-14、有効F（MOPの
    # 独立実装）5e-11（悪条件・外れ値のシナリオを含む）。絶対誤差の下限は主リファレンスと同じ1e-10にする
    # （標準誤差は0.03〜0.1程度で、下限が1e-8だと実効の相対許容が1e-7を超えてしまう）。
    # HC2・HC3のrk LM・rk Wald F（手計算のoracleの値。`test_fe_iv_dummy_crosscheck.py`）は同じキーを使う。
    # 実測の最大（本実装との相対誤差）: rk Wald F 1.4e-12、rk LM 6.6e-12、rk LMのp値 3e-13。
    "fe_iv_dummy_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-2SLSのplm（`model = "within"`）によるクロスチェック（`fe_iv_plm_crosscheck.json`・
    # `fe_iv_plm_cov_crosscheck.json`。1-way、classical・hc1・cluster・dk）。サンドイッチの中身はplm、
    # 小標本補正はスカラー倍の手計算。実測の最大: 係数 4e-15、標準誤差 7e-14、共分散行列 1e-13、
    # p値 1e-12、信頼区間 1e-11。絶対誤差の下限は主リファレンスと同じ1e-10（実測が機械精度に近いため）。
    "fe_iv_plm_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # FE-2SLSの弱操作変数診断のivDiagによるクロスチェック（`fe_iv_weak_diagnostics_crosscheck.json`）。
    # 実測の最大（相対）: 2-wayの不均衡パネル以外は3e-14（Cragg-Donald・rk Wald F・有効F）、その2-wayの
    # 不均衡パネルはhc1が1.1e-9、sectorクラスターが4.2e-9（rk Wald F 2.0e-9・有効F 4.2e-9）。許容誤差は
    # 基本の1e-8（ivDiagの値は小数14桁で指定して取り出している。`run_ivdiag.R`参照）。
    "fe_iv_weak_diagnostics_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 0.0,
    },
    # FE-2SLSのDriscoll-Kraayの弱操作変数診断（rk LMとrk Wald F）のivreg2rによるクロスチェック
    # （`fe_iv_dk_diagnostics_crosscheck.json`。`ivreg2r`は全水準のダミー変数入りの2SLSとして渡す）。
    # 実測の最大（相対。DKの全ケース）: rk LM 1.3e-14、rk Wald F 2.9e-13、rk LMのp値 1.7e-14。許容誤差は
    # 基本の1e-8（ivreg2rの値は全桁で取り出している。`run_ivreg2r_dk.R`参照）。
    "fe_iv_dk_diagnostics_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 0.0,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-8,
    },
    # FE-2SLSのHC2・HC3のrk Wald Fの、R fixestの第一段階（通常の`feols`）のWald Fとの照合
    # （`fe_iv_first_stage_hc_crosscheck.json`。fixestはIVのHC2・HC3を提供しない）。実測の最大:
    # rk Wald F 1.5e-12（相対。自由度の境界`df1_boundary`のHC3、それ以外は4e-14以下）。
    "fe_iv_first_stage_hc_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 0.0,
    },
    # 3次元以上の固定効果（`effects`が3〜4列）の主リファレンスはR fixest（`fe_multi_way.json`・
    # `fe_multi_way_cov.json`）。classical/hc1/hc2/hc3/cluster/dkとも、fixestの`ssc()`既定に本実装の
    # 小標本補正と自由度が合っているため機械精度で一致する。実測の最大（9シナリオ×全ケース）:
    # 係数 3e-15（相対）、標準誤差 4e-11（相対）、信頼区間 3e-10、p値 7e-11、F統計量のp値 4e-11、
    # AIC/BIC/対数尤度/Within R² 2e-15、行ごとの残差 6e-12（絶対）。p値は裾が`exp(-F)`型に丸め誤差を
    # 増幅するため、他の統計量より緩い相対誤差1e-6を、絶対誤差の下限なしで使う（`fe_crosscheck`と同じ）。
    # fixestは`fixef.tol=1e-11`で固定効果を除く（`run_fixest_benchmark.R`参照）。
    "fe_multi_way_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # 3次元以上のクロスチェックはlinearmodels.AbsorbingLS（classical/hc1、`debiased=True`）。
    # 固定効果をlsmrで反復して除くため、打ち切りを厳しく（atol・btol=1e-14）して機械精度に揃えてある
    # （既定の1e-8だと残差・標準誤差が1e-9〜1e-8ずれる）。実測の最大: 係数 8e-16（相対）、
    # 標準誤差 6e-13（相対）、p値 2e-11、信頼区間 7e-12、行ごとの残差 6e-13（絶対）。
    "fe_multi_way_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # REの主リファレンスはlinearmodels.RandomEffects。閉形式のGLS変換のため
    # OLS/WLS/IV/FEと同じ機械精度一致（実測相対誤差1e-9〜1e-14程度、
    # classical/hc1、engineの実出力と直接突き合わせて確認済み。cluster/dkは
    # 小標本補正がStata・R型でlinearmodelsと一致しないためplmクロスチェックのみ）。
    # 不均衡パネル（linearmodelsは`fit(small_sample=True)`）も同じ水準: unbalanced・
    # time_invariant_unbalanced・time_invariant_multi_unbalanced・wagepan_unbalancedで
    # params 1e-14・std_errors 4e-15・p値 1e-12・conf_int 2e-12・F 6e-15・σ_u² 8e-15・
    # θ 4e-15。時間不変の列を含むバランスパネル（zero_variance_regressor・
    # wagepan_time_invariant）も params 3e-14・std_errors 3e-13・p値 1e-10（hc1）・σ 3e-15。
    "re_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # --- 独立実装（R等）とのクロスチェック ---
    # FEのRクロスチェックはfixest。classical/hc1/hc2/hc3/cluster/dkとも、fixestの
    # `ssc()`既定に本実装の小標本補正・推論の自由度を合わせてあるため、1-way/
    # 2-way双方で機械精度一致（実測相対誤差1e-14程度、p値・信頼区間を含む）。
    # cov_typeによる緩和は不要（`benchmark/panel/references/run_fixest_benchmark.R`
    # 参照）。
    "fe_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        # p値（係数・F統計量）は絶対誤差の下限なしの相対誤差のみで比較する。
        # 裾のp値（1e-40等）が0.0に潰れる実装を検出するため。
        "atol_p_value": 0.0,
        # 裾のp値は統計量の丸め誤差（1e-13程度）が`exp(-F)`型に増幅されるため、
        # 統計量より緩い（実測最大相対誤差2.6e-8、many_regressors/two_way/cluster/
        # f_p_value、p=2e-138）。
        "rtol_p_value": 1e-6,
    },
    # FEのcluster/dkの第2リファレンス（plmのwithin＋sandwich、
    # `benchmark/panel/references/run_plm_fe_benchmark.R`・
    # `benchmark/panel/fixtures/generate_fe_plm_crosscheck_fixtures.py`参照）。
    # fixestと同じ小標本補正・自由度を別実装から再現するため、バランス・不均衡
    # パネルとも機械精度で一致する。実測最大相対誤差: params 7.5e-13・std_errors 3.8e-13・
    # p値 1.5e-11・F統計量 5.3e-11（high_condition_number/cluster）・F p値 9.2e-10
    # （many_regressors/cluster、p値が裾のため統計量の丸め誤差が増幅される）。
    # `rtol_p_value`はF p値の実測に余裕を載せた値（`fe_crosscheck`と同じ値）。
    "fe_plm_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # REのcluster（t検定の自由度`G-1`）のstatsmodelsクロスチェック。plmの準偏差変換
    # 済みデータにstatsmodelsのOLS（cluster、use_t=True）を当てるため、バランス・
    # 不均衡パネルとも本実装と機械精度で一致する（`benchmark/panel/references/
    # statsmodels_ref.py`参照）。実測最大相対誤差: params 2.4e-13・std_errors 4.1e-13・
    # p値 6.0e-12（不均衡パネルはそれぞれ6e-15・3e-15・3e-13）。p値は絶対誤差の下限なしの相対誤差のみで比較する。
    # `rtol_p_value`はF p値の裾での増幅に備え`fe_crosscheck`と揃えた値。
    "re_statsmodels_cluster": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": 1e-6,
    },
    # 不均衡パネルの1-way REの、plmの分散成分を与えた密な`Ω`のstatsmodels `GLS`との
    # クロスチェック（`tests/panel/test_re_gls.py`、`generate_re_gls_fixtures.py`）。
    # 白色化の違い（Cholesky分解と準偏差変換）は個体ごとの直交変換だけで、係数・classical・
    # 個体クラスターの共分散は数学的に同じ。実測最大相対誤差: params 4e-14・
    # std_errors 1e-14・t統計量 5e-14・p値 1e-12・conf_int 1e-11（0に近い端点）・
    # F統計量 8e-15・F p値 3e-13・σ_u² 2e-15。p値は絶対誤差の下限なしの相対誤差のみで比較する。
    "re_gls": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "rtol_p_value": 1e-6,
    },
    # REの`residuals`（準偏差変換後の回帰の残差）の、plmとlinearmodelsとの照合
    # （`tests/panel/test_re_residuals.py`、`generate_re_residuals_fixtures.py`）。
    "re_residuals": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    # REのRクロスチェックはplm（全cov_type、hc2/hc3・cluster/dkとハウスマン検定は
    # 単一参照実装の例外、`benchmark/panel/run_plm_benchmark.R`・
    # `benchmark/panel/fixtures/generate_re_crosscheck_fixtures.py`参照）。
    "re_crosscheck": {
        # 標準誤差・推論統計量・F統計量は全シナリオ機械精度で比較する。cluster/dkの
        # `G/(G-1)`・`T/(T-1)`補正は標準誤差に1%前後しか効かず、緩い許容誤差では
        # 補正式の取り違えを検出できない。unbalancedも、本実装の1-wayのSwamy-Aroraが
        # plmの`swar`のトレース形と同じ式なので、plm自身のREと比べる。unbalancedの
        # 実測最大相対誤差（全cov_type・dkのバンド幅0/2/3）: params 4e-15・
        # std_errors 6e-15・p値 5e-13・conf_int 8e-13・F統計量 2e-14・F p値 2e-13・
        # 分散成分（`test_variance_components_match_plm`）3e-15。不均衡の実データ
        # `wagepan_unbalanced`（全cov_type）: params 1e-14・std_errors 2e-14・p値 2e-12・
        # F統計量 5e-14・ハウスマン統計量 5e-14・σ_u² 2e-15。
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        # p値（係数・F統計量）は絶対誤差の下限なし。
        "rtol_p_value": 1e-6,
        # ハウスマン検定: 回帰ベース（補助回帰）版の
        # `plm::phtest(method = "aux", effect = "individual")`と比較する
        # （`generate_re_crosscheck_fixtures.py`モジュールdoc参照）。
        # バランスパネルでは機械精度一致。
        "rtol_hausman": RTOL_MACHINE_PRECISION,
        "atol_hausman": ATOL_REFERENCE_FLOOR,
        # unbalancedシナリオもplm自身の`phtest`と機械精度で比較する。実測最大相対誤差
        # （全cov_type・dkのバンド幅0/2/3）: 統計量 9e-15・p値 4e-13。
        #
        # high_condition_numberシナリオ（x1,x2の相関0.999）のみ。検定対象の2係数が準共線で
        # 共分散部分行列がほぼ特異（det/(V00*V11)=6e-5）なため、入力の丸め誤差が条件数倍に
        # 増幅され、機械精度から外れる。実測最大相対誤差: dkの統計量7.6e-9・p値9.8e-9
        # （60桁演算の真値に対しplmは-3.8e-9。1ulpの入力摂動で3e-9程度動く丸め誤差の床）、
        # classical/hc1/hc2/hc3/clusterは1e-10以下。約5倍のマージンを置く。
        # Wald検定は共分散の両側の平均を取ってから逆行列を求める（`wald_f_test`）。下三角だけ
        # を読むと、行列積の丸めで非対称になった共分散の片側の誤差がそのまま出て、dkで
        # 1.2e-7に達する。
        "rtol_hausman_ill_conditioned": 5e-8,
        # ハウスマン検定のp値は絶対誤差の下限なし（下限があると、裾のp値が0.0に
        # 潰れる実装を見逃す）。全シナリオ、unbalancedも相対誤差のみで一致する。
        "atol_hausman_p_value": 0.0,
        # `cluster`に`entity`の複製列を渡したハウスマン統計量が、`entity`と一致すること（同じ
        # グループ分け）。実測の差は0。演算順の違いで出る差の余裕として1e-12を置く。
        "rtol_invariant": 1e-12,
    },
    # 時間不変の説明変数を含むREの検証（`tests/panel/test_re_time_invariant.py`）。
    # 本実装と、仕様どおりに書いた独立な手計算（statsmodels・numpy）の比較、
    # plmが推定した分散成分を与えた手計算とplmの比較、バランス（合成データ・
    # wagepan）・不均衡パネルの本実装とplmの比較は、いずれも閉形式の推定量で機械精度で
    # 一致する（実測1e-12程度）。p値は相対誤差のみ。
    # `rtol_absolute_year`: 絶対年（1980〜1990年代の値）の列を含む入力（合成データの
    # `absolute_year_regressor`と、時点トレンド`yr`を加えたwagepan）の、丸め誤差が拡大する統計量だけ。他の列とスケールが
    # 3桁異なり丸め誤差が拡大する（`re_two_way`と同じ理由。実測最大 ~8e-8、wagepanの
    # ハウスマン統計量。約10倍のマージンを置く）。
    "re_time_invariant": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": 1e-6,
        "rtol_absolute_year": 1e-6,
    },
    # 2-way RE（`tests/panel/test_re_two_way_reference.py`）の本実装とplmの比較、
    # および仕様どおりの独立な手計算（numpy・statsmodels・scipy）との比較。
    # 閉形式のGLSで、絶対年の列を含まない入力は全統計量が機械精度で一致する
    # （実測最大 ~4e-12。許容誤差を 1e-11 まで締めても通る）。p値は相対誤差のみで、
    # `rtol_p_value`は裾の値で統計量の丸め誤差が（`ln p ≈ -統計量/2`のため統計量の大きさ倍に）
    # 増幅されることへの余裕を除いた基準値（`_re_oracle.py`の`assert_p_value_close`が
    # `max(1, |ln p|)`倍に広げて比べる）。
    # `rtol_absolute_year`: 絶対年（1980〜1990年代の値）の列を含む入力（合成データと
    # wagepan）で、丸め誤差が拡大する統計量（標準誤差とそれに由来する値・F統計量・ハウスマン検定、
    # `_re_oracle.py`の`CONDITIONING_SENSITIVE_KEYS`）だけに適用する（他は`rtol`のまま）。他の列とスケールが3桁異なり、本実装もplmも丸め誤差を ~1e-9〜1e-7 失う
    # （年を中心化した同じ回帰では本実装とplmは ~1e-12で一致し、本実装自身も中心化の
    # 有無で ~1e-9動く。年を中心化した合成データのケースは通常の`rtol`で通る）。実測最大は ~1.8e-7（wagepan、ハウスマン検定のp値）のため、
    # 約5倍のマージンを置いて1e-6とする。
    "re_two_way": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": 1e-8,
        "rtol_absolute_year": 1e-6,
    },
    # 不均衡パネルの2-way RE（`tests/panel/test_re_two_way_unbalanced_reference.py`）の本実装と、
    # plm（係数・分散成分・重み・Driscoll-Kraay）、密な行列の固有値分解で書いた独立な手計算、
    # statsmodels（密な`Ω`のGLS）の比較。本実装は対称平方根を数値積分で計算する。
    # 実測最大（下の2つを除く）は1.3e-9（不均衡版wagepanのDriscoll-Kraayのハウスマン統計量。
    # そのp値は5.8e-8で、`max(1, |ln p|)`倍の拡大の範囲内）。p値は相対誤差のみ。
    # `rtol_small_component`: 不均衡版wagepanの`plm`との照合の`theta_time`だけ。`σ_λ²`が`σ_ε²`の
    # 1e-4倍と小さく、`plm`の`σ_λ²`の相対誤差がそのまま重みに出る（実測最大 7.4e-9。約13倍の
    # マージンを置く）。
    # `rtol_absolute_year`: 絶対年の列を含む入力の、丸め誤差が拡大する統計量だけ。`plm`との
    # 照合では係数・`σ_λ²`・`theta_time`も緩める（実測最大 1.5e-8、`plm`の`σ_λ²`。
    # 年を中心化した`absolute_year_centred`は`rtol`で一致する。約6倍のマージンを置く）。
    "re_two_way_unbalanced": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": 1e-8,
        "rtol_small_component": 1e-7,
        "rtol_absolute_year": 1e-7,
    },
    # 説明変数の無いRE（`tests/panel/test_re_null_model*.py`）。plm（walhus）・linearmodels
    # （Swamy-Arora、1-way）・手計算との比較。実測最大相対誤差: plmと2e-11、手計算と5e-12
    # （いずれもwagepanの2-wayのp値）。`rtol_invariant`は本実装内の恒等式（icc）。
    "re_null_model": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": 1e-8,
        "rtol_invariant": 1e-12,
        # statsmodels `MixedLM`のREML（反復最適化）との比較。実測最大3e-5。
        "rtol_reml": 5e-4,
    },
    # `variance_method`（Wallace-Hussain・Amemiya）のplm照合
    # （`tests/panel/test_re_variance_method.py`）。閉形式（バランス）・トレース項の式
    # （不均衡の1-way）・相関ランダム効果（Mundlak型）とも、plmと機械精度で一致する（実測最大
    # ~1e-10（ハウスマン検定のp値）、絶対年の列を含む入力を除く）。
    # p値の裾の扱いと
    # `rtol_absolute_year`（絶対年の列、または個体平均に相対1e-3まで近い列（ほぼ別名）を含む入力で
    # 丸め誤差が拡大する統計量だけ緩める。実測最大 ~6e-8、係数の分散共分散行列は1.2e-7）の理由は`re_two_way`と同じ。
    "re_variance_method": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_p_value": 1e-8,
        "rtol_absolute_year": 1e-6,
    },
    # Driscoll-Kraay（Parzen・QS）のlinearmodels（主）・plm＋sandwich（クロスチェック）との
    # 比較（`tests/panel/test_panel_dk_kernel_reference.py`・`..._crosscheck.py`、ケースは
    # `benchmark/panel/dk_kernel_cases.py`）。1ケースを除き機械精度で一致する。実測最大相対誤差:
    # std_errors 6e-13・p値 3e-12・F p値 1.1e-11・係数の共分散行列 1.1e-12（不均衡な2-way FE。尺度は
    # `assert_cov_params_close`の`sqrt(V_ii·V_jj)`）・ハウスマン統計量とそのp値 1.1e-10。
    # `rtol_ill_conditioned`はwagepanのREの`qs`・`bandwidth = T-1`のF統計量とそのp値だけ。
    # この共分散は傾きの相関行列の条件数が3e7で、丸め誤差が増幅される（参照同士の
    # linearmodelsとplmも4e-9ずれ、本実装の値は本実装の共分散を有理数で厳密に解いた値と
    # 2e-9ずれる）。実測最大相対誤差: F統計量 1.4e-8・F p値 4.7e-8。約4倍のマージンを置く。
    "panel_dk_kernel": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "rtol_ill_conditioned": 2e-7,
    },
    # FE-2SLSのDriscoll-Kraay（Bartlett・Parzen・QS）のR ivreg2rとの比較（`tests/panel/
    # test_fe_iv_dk_kernel_ivreg2r_crosscheck.py`、ケースは`benchmark/panel/dk_kernel_cases.py`の
    # `ivreg2r_cases()`）。係数・標準誤差・共分散行列・全体のWald統計量。実測最大相対誤差: 係数 4e-15、
    # 標準誤差 4e-14、共分散行列 9e-14（尺度は`assert_cov_params_close`の`sqrt(V_ii·V_jj)`）、Wald 6e-14。
    "fe_iv_dk_kernel_ivreg2r_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # 本実装内の不変条件: `cov_type="dk"`のFEIVの第一段階とWu-Hausman検定が、同じ列の
    # `FE`で組み直した値と一致すること（`tests/panel/test_fe_iv_api.py`）。同じ共分散の
    # 計算を通るので差は丸め誤差だけ。2SLSの`overid_statistic`と、同じ重みの2段階GMMのHansen Jの一致
    # （同じ再推定の核）も使う。内生変数が1つのときのCragg-Donaldと部分F、classicalのrk Wald Fと
    # Cragg-Donaldの一致（実測の最大1.9e-15）も同じキーで比べる。
    "fe_iv_api": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # --- 本実装内の不変条件・手計算との比較（APIテスト） ---
    # 差が0か機械イプシロン程度になる比較は、演算順の違い（プラットフォーム・BLASの差）で出る差の
    # 余裕として`1e-12`を下限にする。それより大きい実測には約10倍のマージンを置く。
    # `min_rel_*`は一致の許容誤差ではなく、オプション・データの違いが結果を変えていることの
    # 検出の下限（`assert_differs`）。実測の最小の相対差の約1/10にし、効果が弱まったら気づけるようにする。
    # 2-way RE（`tests/panel/test_re_two_way.py`）。`re_two_way`は`test_re_two_way_reference.py`が使う。
    "re_two_way_api": {
        # 仕様どおりの手計算（`_re_oracle.py`のハウスマン検定・between回帰・残差と、密な`Ω`の
        # 厳密なGLS。numpyで本実装と別のアルゴリズムで計算する）との比較。p値も同じ値で比べる。
        # 独立な実装との比較なので基本方針の1e-8で比べる（実測の最大は9.3e-13、clusterの
        # ハウスマン統計量）。
        "rtol_hand": RTOL_MACHINE_PRECISION,
        # 手計算の残差（0に近い行がある）の絶対誤差。実測の最大は1.6e-15。
        "atol_hand_residual": ATOL_REFERENCE_FLOOR,
        # 重み`θ`を、公開した分散成分から式どおりに組み立てた値と比べる。実測の差は0。
        "rtol_identity": 1e-12,
        # 列の順・行の順・`dk_bandwidth=0`のDKと時点クラスターの一致。実測の最大は8.1e-14
        # （行の並べ替えのハウスマン統計量）。下限の1e-12を置く。
        "rtol_invariant": 1e-12,
        # 行の順を変えたときの残差（0に近い行がある）の絶対誤差。実測の最大は8.9e-16。
        "atol_invariant_residual": 1e-12,
        # plm（`re_time_invariant.json`）・statsmodels（plmの重みで準偏差変換した回帰、pooled OLS）
        # との比較。リファレンスとの比較なので基本方針の1e-8で比べる（実測の最大は2.3e-13）。
        "rtol_plm": RTOL_MACHINE_PRECISION,
        "rtol_statsmodels": RTOL_MACHINE_PRECISION,
        # `cluster`・`dk_time`の列を変えるとハウスマン統計量が変わること。実測の最小の相対差は0.19。
        "min_rel_effect": 0.02,
    },
    # REの分散成分と重み（`tests/panel/test_re_variance_components.py`）。
    "re_variance_components": {
        # `θ`・`σ_ε²`を式どおりに組み立てた値と比べる。実測の差は0。
        "rtol_identity": 1e-12,
        # 手で準偏差変換した回帰（`numpy.linalg.lstsq`）の係数。独立な実装との比較なので
        # 基本方針の1e-8で比べる（実測の最大は2.0e-15）。
        "rtol_gls": RTOL_MACHINE_PRECISION,
        # `θ`が1に近いときのREの傾きとFEの傾き。実測の最大は2.2e-16。
        "rtol_fe_limit": 1e-12,
    },
    # 時点列の型・書き方・行順によらないこと（`tests/panel/test_time_order.py`）。
    # 実測の最大は相対4.8e-16、固定効果の絶対誤差は0。
    "time_order": {"rtol_invariant": 1e-12, "atol_invariant": 1e-12},
    # 3つ以上の効果のFE（`tests/panel/test_fe_multi_way.py`）。
    "fe_multi_way": {
        # ダミー変数を明示した回帰（numpyのLSDV）の係数・標準誤差。独立な実装との比較なので
        # 基本方針の1e-8で比べる（実測の最大は3.9e-14、hc3の標準誤差）。
        "rtol_lsdv": RTOL_MACHINE_PRECISION,
        # 固定効果と係数から組み立て直した残差（0に近い行がある）の絶対誤差。実測の最大は5.9e-15。
        "atol_residual": 1e-12,
        # 効果の列の順・列の型・入れ子の効果。実測の最大は7.4e-16。
        "rtol_invariant": 1e-12,
    },
    # `dk_time`を渡しても係数は変わらない（`tests/panel/test_re_api.py`）。実測の差は0。
    "re_api": {"rtol_invariant": 1e-12},
    # QSカーネルの小数のバンド幅（2.5）が、隣の整数（2・3）と違う標準誤差になること
    # （`tests/panel/test_panel_dk_bandwidth.py`）。実測の最小の相対差は0.006。
    "panel_dk_bandwidth": {"min_rel_effect": 1e-3},
    # `c_stat()`の統計量が`j_with_tested - j_without_tested`と一致する
    # （`tests/panel/test_fe_iv_gmm_api.py`）。実測の差は0。
    "fe_iv_gmm_api": {"rtol_identity": 1e-12},
    # 固定効果と係数から組み立て直した残差の絶対誤差（`tests/panel/test_fe_api.py`）。
    # 実測の最大は7.1e-15。下限の1e-12を置く。
    "fe_api": {"atol_residual": 1e-12},
}
