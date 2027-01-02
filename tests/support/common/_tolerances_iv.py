"""IV（2SLS・GMM）の許容誤差。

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

IV_TOLERANCES: dict[str, dict[str, float]] = {
    # IVのHAC（Parzen・QS）とlinearmodels（主）・ivreg2r・momentfit（クロスチェック）の比較
    # （`tests/iv/test_iv_hac_kernel_{reference,crosscheck}.py`、ケースは
    # `benchmark/iv/hac_kernel_cases.py`）。CUE以外の実測最大相対誤差: 係数 6.3e-11、標準誤差
    # 4.2e-10、係数の共分散行列 8.4e-10（尺度は`assert_cov_params_close`の
    # `sqrt(V_ii·V_jj)`）、Hansen J 4.9e-11、Wu-Hausman 1.1e-12、κ 2.9e-15（ここまでの
    # 最大はmomentfit。linearmodels・ivreg2rはいずれも3e-11以下）。p値は裾の非常に小さい値で
    # zの相対誤差が約z²倍になる: linearmodels 3.2e-11、momentfit 2.4e-8。
    # CUEは本実装も参照も数値最適化（目的関数が最適点の近くで平坦）。実測最大は係数・z値
    # 1.1e-7、信頼区間の端点 5.0e-7、共分散行列 6.6e-9、Hansen J 3.2e-13、p値（1e-140の裾）
    # 7.0e-6。
    "iv_hac_kernel": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_momentfit_p_values": 1e-7,
        "rtol_cue": 2e-6,
        "rtol_cue_p_values": 3e-5,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_just_identified": 1e-12,
    },
    # HACのカーネル（Bartlett・Parzen・QS）でのKleibergen-Paap・有効Fと、numpyのオラクル
    # （`tests/iv/test_iv_hac_kernel_diagnostics.py`）。本実装と別のアルゴリズムで計算し直した値
    # なので基本方針の1e-8で比べる。
    "iv_hac_kernel_diagnostics": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_b_tsls": RTOL_MACHINE_PRECISION,
    },
    # --- 主リファレンス（statsmodels/linearmodels/R）との数値比較 ---
    # 2SLSのlinearmodelsとの比較（実測は新旧シナリオ・実データ全体）。係数・SE・t値・
    # R²・Wu-Hausman統計量・弱操作変数Fは相対差1e-10以下（最大: 係数・SEは5e-11、
    # Wu-Hausman統計量3.4e-11、R²2.9e-11）。p値は相対差1.9e-10（裾のSargan・
    # Wu-Hausman p値は絶対誤差の下限なしの相対比較、最大6e-10）。信頼区間の端点は
    # 0付近の値で相対差が膨らみ（最大1.9e-8）、絶対差は下限の1/10以下に収まる。
    # card×クラスターのWald/Fも同じ許容誤差（実測の相対差8.5e-10）。
    # 係数の分散共分散行列（`iv_cov.json`・`iv_gmm_cov.json`と、そのクロスチェック）も、各テストの
    # `rtol`で比べる。要素ごとの尺度は`sqrt(V_ii·V_jj)`（`assert_cov_params_close`）。実測の最大は
    # この尺度で、2SLSが主1.0e-10・R 3.7e-11、GMMが主2.5e-10・R 1.7e-10。
    # Windmeijer補正（`windmeijer=True`）の構造テスト。丁度識別では補正が0で、補正済みと補正なしの
    # 分散は演算順の違いだけの差（実測の相対差は標準誤差で1e-14以下）。過剰識別（n=500、操作変数2つ）で補正が
    # 標準誤差を変えている大きさは、実測の最小が6.6e-4（robust・`x1`）なので、検出の下限`min_rel`は
    # その約1/10にする（補正が効かなくなったら気づけるように）。
    # Windmeijer補正のR plm::pgmmとのクロスチェック（`iv_windmeijer_crosscheck.json`）。係数・標準誤差・
    # 分散共分散行列・Hansen Jは機械精度で一致する（実測の最大は相対差3e-15。`pgmm`は小標本補正を
    # 掛けないので、本実装の分散を`(G/(G-1))((n-1)/(n-k))`で割って比べる）。補正なしの分散との差
    # （補正が効いていることの確認）は、実測の最小が標準誤差で約6e-4なので、`min_rel`はその約1/10。
    "iv_windmeijer_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
        "min_rel_windmeijer_effect": 5e-5,
    },
    # `atol`は他のIVの照合と同じ`ATOL_REFERENCE_FLOOR`（比べる分散・信頼区間は0から離れた値で、
    # 床は効かない）。`rtol_oracle`は独立のnumpyオラクル（`D`の中心差分）との比較で、`D`の数値微分の
    # 誤差が支配する。実測の最大は分散共分散行列の要素の尺度`sqrt(V_ii·V_jj)`で6e-11（ロバスト・クラスター・
    # HACのラグ指定・自動のラグ・時系列順が逆）で、マージンを置いて1e-8にする。
    "iv_windmeijer": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_oracle": 1e-8,
        "atol": ATOL_REFERENCE_FLOOR,
        "min_rel_windmeijer_effect": 5e-5,
    },
    # LIML・Fuller・k-class。`iv_k_class`は本実装内の不変条件（2SLS・OLS・CUEとの一致、重みの尺度）と
    # numpyの独立計算との照合で、`min_rel_robust_vs_ols`は`kappa=0`のhc1の標準誤差がOLSと違うことの
    # 検出の下限。
    "iv_k_class": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
        "min_rel_robust_vs_ols": 1e-2,
        # `y`に1e8を足した推定との比較。丸め誤差は`ε·1e8`の大きさ。
        "rtol_shifted": 1e-6,
    },
    # linearmodels `IVLIML`との照合（`iv_k_class.json`）。実測の最大は、`card`×クラスターのWald/Fの
    # 相対差2.3e-9（9地域のクラスター。2SLSの同じケースは8.5e-10）で、他は7e-10以下。
    "iv_k_class_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # R `ivreg2r`との照合（`iv_k_class_crosscheck.json`）。実測の最大は、`card`×クラスターのWald/Fの
    # 相対差1.7e-9で、他は7e-10以下。
    "iv_k_class_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    "iv_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # GMMのlinearmodelsとの比較。係数・SE・z値・Wald・弱操作変数Fは相対差1.5e-10以下
    # （最大: 係数・z値1.5e-10、SE8.8e-11、Wald8.2e-11）。p値は1.2e-9、信頼区間端点は
    # 0付近の値で相対差が膨らみ最大3.6e-7（絶対差は下限の1/8以下）。Hansen Jのp値は
    # 絶対誤差の下限なしの相対比較（最大6e-10）。
    "iv_gmm_reference": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # 連続更新GMM（`IVGMMCUE`、`center=False`）との照合。目的関数が最適点の近くで平坦で、
    # linearmodelsも本実装も数値最適化なので、基本方針の1e-8より緩める。合成データの実測の
    # 最大相対差は、係数5.0e-6・標準誤差1.5e-6・t値4.3e-6・p値1.0e-5（いずれも内生変数2つの
    # multi_endog）、Hansen J 2.5e-10。0付近の値（信頼区間の端点・裾のp値）は絶対誤差の下限`atol`
    # （1e-5。係数の絶対差の実測の最大は4.0e-6、最適化の精度）で比べる。`rtol`は最大の約5倍のマージン。
    # 悪条件・高次元・外れ値・不均衡クラスターの追加シナリオは、係数2.0e-6・p値3.5e-6以下で収束した。
    "iv_cue_reference": {
        "rtol": 5e-5,
        "atol": 1e-5,
        # 実データ（Wooldridge card）: 説明変数の相関（exper・expersq）と尺度の差で`J`が最適点の
        # 近くでさらに平坦になり、linearmodelsの最適化の`J`は本実装より相対8.1e-7大きい。この差で
        # 統計量ごとに差の大きさが違うので、実測の最大相対差（classical・robustの2ケース）に約4倍の
        # マージンを置いて分ける:
        #   係数7.9e-4 → 3e-3、標準誤差1.5e-4・t値9.4e-4 → 4e-3、信頼区間の端点6.7e-3 → 2.5e-2、
        #   p値9.6e-3（2e-4前後の小さい値で相対差が大きく出る） → 4e-2、Hansen J 8.1e-7 → 1e-5。
        # 係数・標準誤差の厳密な照合は、古典的な重みの`liml_params`（`rtol_liml`）と、
        # 本実装の`J`が参照より大きくないこと（テスト本体）で行う。
        "rtol_card": 4e-3,
        "rtol_card_params": 3e-3,
        "rtol_card_conf_int": 2.5e-2,
        "rtol_card_p": 4e-2,
        "rtol_card_j": 1e-5,
        # LIML（`IVLIML`、古典的な重みのCUE）との照合。閉形式の厳密なオラクルで、本実装の最適化は
        # この精度まで収束する。
        "rtol_liml": 1e-8,
    },
    # --- 独立実装（R等）とのクロスチェック ---
    # 連続更新GMMのR momentfitとのクロスチェック。`momentfit`は`optim`の収束判定と数値勾配の刻みを締めて
    # 呼ぶ（`run_momentfit.R`）。実測の最大（相対）: 合成データは信頼区間の端点9.6e-8・係数2.1e-8、
    # 他は2.0e-8以下。実データcardはp値7.4e-6・信頼区間の端点6.3e-6・係数9.1e-7（列の尺度が違い平坦）。
    # `rtol`・`rtol_card`はそれぞれ最大の約5倍・約7倍。
    "iv_cue_crosscheck": {
        "rtol": 5e-7,
        "rtol_card": 5e-5,
        "atol": ATOL_REFERENCE_FLOOR,
    },
    # 2SLSのR ivregとの比較。係数・SE・t値・Wu-Hausman統計量・Wald・弱操作変数Fは
    # 相対差1e-10以下（最大: Wu-Hausman統計量9.0e-11、SE・t値1.9e-11）。p値は3.0e-10、
    # Wu-Hausman p値は2.1e-10（裾のSargan・Wu-Hausman p値は相対比較）。信頼区間の端点は
    # 0付近の値で相対差が膨らみ最大1.6e-8（絶対差は下限1e-8の1/500以下）。下限1e-8は、
    # 0付近の信頼区間端点とp値を吸収するためのもので、凍結フィクスチャ間の比較
    # （linearmodelsとivreg）でも同程度の差が出る。card×クラスターのWald/Fも同じ許容誤差
    # （実測の相対差6.8e-11）。
    "iv_crosscheck": {
        "rtol_strict": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    # GMMのRクロスチェック（momentfit）。全ケースで閉形式解の機械精度一致
    # （実測最大相対誤差: 係数2.1e-12、SE8.2e-11、z値8.3e-11、ロバストWald
    # 2.5e-11、Hansen J1.3e-12。いずれも最大はWooldridge cardで、合成データはより
    # 小さい。信頼区間・p値は0付近の値で相対誤差が膨らむ（信頼区間の実測最大絶対
    # 誤差1.4e-10）ため、他のクロスチェックと共通の絶対誤差フロアを使う）。
    # card×クラスターのWald/Fは直交座標の経路（`V = R⁻¹M̃R⁻ᵀ`）で求めるため特例の許容誤差は無い
    # （実測最大: momentfitとの相対差2.1e-9、linearmodelsとは7.3e-11）。Waldは最大7.9e-11、
    # Hansen Jは1.9e-12、z値8.3e-11、SE8.2e-11、係数2.0e-11（新シナリオ追加後の再実測、
    # 合成データの方が実データより小さい）。信頼区間端点は0付近の値で
    # 相対差が最大4.3e-7に膨らむが、絶対差は下限の1/100以下。
    # momentfitを揃えるための設定と原因は`benchmark/iv/references/run_momentfit.R`の
    # ヘッダコメント参照。
    "iv_gmm_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": ATOL_CROSSCHECK_FLOOR,
    },
    # --- MOP有効F統計量のオラクル（`benchmark/iv/references/mop_oracle.py`）の自己検証 ---
    # `rtol_effective`: 有効F・臨界値（オラクルが保証する精度。浮動小数点の範囲で
    # 1e-10）。linearmodelsの`cragg_donald_f`・statsmodelsの誘導形OLSの共分散・
    # 変換に対する不変性が対象で、実測の最大相対差は一般化版臨界値の不変性の5.6e-14
    # （`B_TSLS`の最大化が1e-15ずれた分が増幅される）、他は1e-14以下
    # （Cragg-Donald 3.6e-15、共分散 7.1e-15、有効F・単純版臨界値の不変性 1.6e-15以下）。
    # `rtol_b_tsls`: `B_TSLS`を2つの方法（`beta`軸・角度）で最大化した結果どうしと、
    # 論文の式をそのまま評価した上限・下限との比較（保証は1e-8）。2つの方法の実測の
    # 最大相対差は、D1・D2の全ケースで9.8e-16、誤差がほぼ比例するケース（`min tr(S1)/
    # tr(W1)` が約1e-13まで）で2.1e-14。
    # `atol_table1`: 論文Table 1は小数第2位に丸めてあるため、丸めの半分（0.005）。
    # `atol_published_critical_value`: 2.2.3節の一般化TSLS臨界値（K=3で8.53、K=30で12.27）。
    # Table 1と同じく小数第2位に丸めた公表値なので、丸めの半分（0.005）。
    # `atol_rounding_slack`: 公表値の丸めの半分ちょうど（0.005）の差が浮動小数点の
    # 誤差で超過しないための上乗せ。上の2つの`atol`に足して使う。
    # `rtol_published_b`: 同次分散での`B_TSLS = |1 - 2/K|`は閉じた式との比較で、
    # 最大化の格子の打ち切り（`|beta| <= 1e8`）が効く`beta`軸の方法でも1e-8に収まる。
    "mop_oracle": {
        "rtol_effective": 1e-10,
        "rtol_b_tsls": 1e-8,
        "atol_table1": 0.005,
        "atol_published_critical_value": 0.005,
        "atol_rounding_slack": 1e-9,
        "rtol_published_b": 1e-8,
    },
    # --- 弱操作変数診断（`IVResults.cragg_donald()`等）。リファレンスはlinearmodelsの
    # Cragg-Donald・Kleibergen-Paapと、MOPのオラクル（`mop_oracle.py`）。 ---
    # `rtol`: 統計量・p値・臨界値。実測の最大相対差は機械精度（Cragg-Donald 4.4e-14、
    # Kleibergen-Paap 8.7e-14（p値）、有効Fとその臨界値 1.3e-14）で、マージンは3桁。
    # `rtol_b_tsls`: `B_TSLS`とそれを使う一般化版の臨界値（実測 4.2e-15）。
    "iv_weak_diagnostics": {
        "rtol": 1e-10,
        "rtol_b_tsls": 1e-10,
        # Stock-Yogo (2005)の表の値（小数2桁）。表示桁の丸めの半分。実測の差は0。
        "atol_published_table": 0.005,
        # Kleibergen-Paapのrk Wald Fが`cov_type`で変わること（検出の下限）。実測の最小の相対差は
        # 0.10（hc1）。その約1/10。
        "min_rel_cov_type_effect": 0.01,
    },
    # --- 弱操作変数診断の独立クロスチェック（R ivDiag）。 ---
    # `rtol`: Cragg-Donaldの`F`・rk Wald `F`・有効F。実測の最大相対差はCragg-Donald
    # 2.1e-14、rk Wald F 2.3e-14、有効F 1.7e-12（実データcard。合成データは1e-13以下）で、
    # マージンは2桁以上。
    "iv_weak_diagnostics_crosscheck": {
        "rtol": 1e-10,
    },
    # --- Stock-Yogoの臨界値表の独立クロスチェック（R ivreg2r）。 ---
    # 臨界値は小数2桁の表の値で、本実装の表（Stock-Yogoの章の転記）とivreg2r（Stataのivreg2由来の表）
    # は同じ値を持つ。実測の差は、内生変数の数以上30までの`K2`の全87セルで0。許容誤差は基本の相対`RTOL_MACHINE_PRECISION`（1e-8）。
    "iv_stock_yogo_ivreg2r_crosscheck": {
        "rtol": RTOL_MACHINE_PRECISION,
        "atol": 0.0,
    },
    # --- C統計量（`IVResults.c_stat()`）。リファレンスはlinearmodelsの`c_stat`（内生変数の
    # 外生性）と、`IVGMM`の部品を使った別計算（除外操作変数の直交性）、それらと一致を確認した
    # numpy版のオラクル（`c_statistic_oracle.py`）。 ---
    # `rtol`: 統計量・p値・J統計量。実測の最大相対差は合成データで約1e-12以下、実データcard
    # （列のスケールが大きく違う）で8.2e-12で、マージンは1桁以上。
    # `rtol_boundary_cluster`: クラスター数が検定するモーメント条件を含むモデルの操作変数の数
    # ちょうど（`S_e`がほぼ階数落ちの境界）の実データcard（地域9グループ）。統計量の実測は
    # 7.4e-11、p値は1.4e-10で、基本の1e-10を超える。`S_e`の条件数が大きく誤差が増幅される
    # ためなので、このケースだけ方針の基本の1e-8にする。合成データの境界（7クラスター、
    # クラスター数と列数が同数）の統計量（約0.0016）も同じで、実測の相対差は開発環境で
    # 8.3e-11、CIの実行環境で1.0e-10（本実装の値は同一で、linearmodels側の値が環境で変わる）。
    # `atol_just_identified`: 検定しない側が丁度識別のとき、本実装のJ_cは厳密に0で、参照
    # （`IVGMM`の部品）は丸め誤差を持つ。実測の最大は4.4e-18。
    "iv_c_statistic": {
        "rtol": 1e-10,
        "rtol_boundary_cluster": 1e-8,
        "atol_just_identified": 1e-12,
    },
    # --- C統計量の独立クロスチェック（R momentfit）。 ---
    # `rtol`: 統計量・p値・J統計量。実測の最大相対差は実データcard（列のスケールが大きく違う）の
    # 1.0e-11、合成データは1e-12以下で、マージンは1桁以上。検定しない側が丁度識別のときのJ_cは
    # 本実装もRも厳密に0なので、絶対誤差のフロアは置かない。クラスター数が検定前のモーメント条件の
    # 数と同数のcard（地域9グループ）でも、実測は1.5e-12で基本の許容に収まる。
    "iv_c_statistic_crosscheck": {
        "rtol": 1e-10,
    },
    # --- 連続更新GMMのC統計量（numpy・scipyのオラクル）。 ---
    # 本実装（L-BFGS）もオラクル（Levenberg-Marquardt）も数値最適化だが、最小点の`J`は係数の誤差の
    # 2乗のオーダーでしか動かない。実測の最大（相対）は統計量・`J_e`・`J_c`が4.8e-13、p値が2.2e-12
    # （実データcardは1.2e-14）。`rtol_cap`は上限が効くケース: 上限の値は最小点でない`J_c`なので
    # 係数の誤差の1次で動く（実測1e-9）。
    "iv_cue_c_statistic": {
        "rtol": RTOL_MACHINE_PRECISION,
        "rtol_cap": 1e-7,
        "atol": ATOL_REFERENCE_FLOOR,
        "atol_p_value": 0.0,
        "rtol_p_value": RTOL_MACHINE_PRECISION,
    },
    # --- 本実装内の不変条件（リファレンス実装との比較ではない） ---
    # 同じ入力に対して計算経路が異なる出力どうしの一致の確認（`ols_api`と同じ方針、
    # 根拠は`_tolerances_linear.py`の`ols_api`のコメント参照）。
    # `hac_time`の行順入れ替え不変性と、並べ替えが効いていることの下限
    # （`ols_api`と同じ定義）。実測は不変性の最大差2.1e-17、効果（相対差）の最小9.7e-2
    # （約97倍のマージン）。
    # 連続更新GMM（`test_iv_cue.py`）の本実装内の一致: 丁度識別のCUEと2SLS（別のアルゴリズム）、
    # `c_stat()`の`J_e`と`fit()`のHansen J（同じ開始点・同じ最適化の経路）。基本方針の相対`1e-8`。
    "iv_cue": {"rtol": 1e-8, "atol": 1e-10},
    "iv_api": {
        "atol_hac_time_reorder": 1e-12,
        "min_rel_hac_time_row_order_effect": 1e-3,
        # 過剰識別検定が棄却しないデータ（`iv_baseline`、実測p値は2SLS・GMM各重みで
        # 0.57〜0.60）と、明確に棄却するデータ（`invalid_instrument`、実測p値は
        # 5.7e-8〜1.4e-5）を分ける閾値。比較許容誤差ではなく、棄却の有無の境界。
        "overid_valid_min_p_value": 0.05,
        "overid_rejection_max_p_value": 1e-4,
        # 2SLSのロバストな過剰識別検定（`cov_type`が`hc0`・`cluster`・`hac`）と、同じ重みの種類の
        # GMM（2段階）のHansen J（`estimator="gmm"`）の一致。同じ`S`・同じ再推定を通る別の
        # 入口どうしの比較で、実測の最大相対差は4.1e-15。
        "rtol_overid_same_weight": 1e-10,
        # Wu-Hausman検定（`cov_type`に従い、第二段階の推定量・GMMの重みに依らない補助回帰）の
        # 2SLSとGMMの一致。同じ補助回帰を通る別の入口どうしの比較で、実測の最大相対差は0
        # （同じ入力・同じ計算）。
        "rtol_wu_hausman_across_estimators": 1e-10,
    },
    # 第一段階のR²を、仕様書（`docs/spec/iv-spec.md`）に載せた小数3桁の値と比べる
    # （`tests/iv/test_iv_first_stage.py`）。表示桁の丸めの半分。実測の差は3.5e-4。
    "iv_first_stage": {"atol_published_r_squared": 5e-4},
    # 第一段階の結果に対する事後診断と、同じ列を`OLS`に直接渡した結果の診断の一致
    # （`tests/iv/test_iv_first_stage.py`）。同じ列・同じ手順なので機械精度で一致する
    # （実測の差は0）。演算順の違いの余裕として`1e-12`（本実装内の不変条件の下限）。
    "iv_first_stage_diagnostics": {"rtol": 1e-12, "atol": 0.0},
    # 重み付き2SLSの本実装内の不変条件（`tests/iv/test_iv_weighted_api.py`: 重みが全て1・
    # 重みの定数倍・`sqrt(w)`倍したデータ・第一段階と直接の`WLS`の一致）。実測の最大相対差は
    # 1.0e-13（第一段階と`WLS`の残差）で、演算順の違いの余裕を含めて`rtol`は`1e-12`。
    # `atol`は0に近い残差・予測値の下限（p値の比較には使わない）。`rtol_hand`は推定した
    # 係数から手で組み直した残差・R²・予測値との比較（基本方針の相対誤差。実測6.3e-15）。
    "iv_weighted_api": {
        "rtol": 1e-12,
        "atol": 1e-12,
        "rtol_hand": RTOL_MACHINE_PRECISION,
    },
}
