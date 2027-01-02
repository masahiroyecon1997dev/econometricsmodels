"""全手法を横断するテスト（`tests/cross_method/`）の許容誤差。

共通の定数と全体の方針は`_tolerances_common.py`、全系統を結合した
`TOLERANCES`は`_tolerances.py`を参照。キーはテストファイル名の接頭辞
（例: `test_results_repr.py` → `"results_repr"`）。
"""

from __future__ import annotations

from _tolerances_common import RTOL_MACHINE_PRECISION

CROSS_METHOD_TOLERANCES: dict[str, dict[str, float]] = {
    # `cov_params`の数値ランク（相関行列の固有値が、最大の固有値のこの比を超える数）。このテストの
    # データでの実測は、0でない固有値の最小が比4.7e-6、0の固有値の最大が比9.2e-16。
    "cov_rank_deficient": {"rtol_rank": 1e-10},
    # 数値列の大きさの窓の端（最大絶対値が`1e70`・`1e-70`の1%内側）まで尺度を変えた`fit()`の
    # t統計量を、尺度1のときの値と比べる（t統計量は列の単位に依らない）。全手法・
    # `y`・`x`・操作変数・重みの実測の最大は2.1e-15（Tobit）。本実装内の不変条件なので
    # `1e-12`を下限にする。0近傍の値は無いので絶対誤差のフロアは置かない。
    "numeric_column_values": {"rtol": 1e-12, "atol": 0.0},
    # `x_j β_j`がオーバーフローする新しいデータの予測値を、有理数で求めた`x'β`と比べる。
    # 2項の打ち消し合いで相対誤差は機械イプシロンの`|β| / |β_a - β_c|`倍になる。実測の最大は
    # 2.7e-15。値は約`1e307`の大きさなので絶対誤差のフロアは置かない。
    "predict_overflow": {"rtol": 1e-12, "atol": 0.0},
    # 緩い`tol`の停止点の`distance`を、返る係数からnumpyで計算し直したNewton減少量と比べる。
    # 実測は5e-15。本実装と別の計算との比較なので基本方針の許容誤差にする。
    "mle_loose_tol": {"rtol": RTOL_MACHINE_PRECISION, "atol": 0.0},
    # `repr()`は係数と標準誤差を`%.6g`（有効数字6桁）で整形する。整形後の文字列を
    # 読み戻した値と推定値との相対誤差の上限は、先頭の桁が1のときの半桁分の
    # 5e-6（理論値）。実測もこの範囲に収まる。理論値に約10%のマージンを置く。
    # 有効数字が5桁以下に劣化すると上限が5e-5以上になり、検出できる。
    # 整形は値を丸めるだけで0近傍の扱いは変わらないため、絶対誤差のフロアは置かない。
    "results_repr": {"rtol": 5.5e-6, "atol": 0.0},
    # z検定の両側p値（Logit・Probit・Tobit・IV/FE-IVのGMM）を、`scipy.stats.norm.sf`から
    # 再計算した値と比べる。標準正規分布の生存関数は`libm::erfc`で、相対誤差は約1e-14
    # （`statrs`の`Normal::sf`は約1e-10で、この許容誤差では検出される）。実測の最大は3e-15。
    # 裾のp値も相対比較にするため絶対誤差のフロアは置かない。
    "stat_dist_normal_p_value": {"rtol": 1e-12, "atol": 0.0},
    # ほぼ共線な傾き（`eps = 1e-5, 1e-6, 1e-7`。列を揃えた条件数は約2.8e5〜2.8e7で、受け入れる
    # 上限5e7の内側）の全体Wald統計量を、有理数の厳密値と比べる。OLS・WLS・IV・FE・FE-IVの
    # 全`cov_type`（classical・hc0〜hc3・cluster）の実測の最大相対差は2.6e-9（IVの`eps = 1e-7`）。
    # IV・FE-IVのGMM（1段階、2段階のclassical・robust・cluster・HAC重み。`cov_type`は
    # classical・hc0〜hc3・cluster）も同じ許容誤差で、実測の最大は1.6e-9（IV GMMの`eps = 1e-7`）。
    # Hansen Jの絶対値（`S`を有理数で組んだ`(Z'ê)'S⁻¹(Z'ê)`）も同じ許容誤差で比べる。
    # 差は`eps`が小さいほど大きく、条件数×機械イプシロン（2.8e7×1.1e-16 ≈ 3e-9）の程度。実測の約10倍。
    "near_collinear_wald": {"rtol": 3e-8, "atol": 0.0},
    # 同じ設計での係数の誤差。標準誤差を単位にして測り、0との比較なので`atol`だけを置く
    # （OLS・WLS・IV・FE・FE-IVの全`cov_type`の実測の最大は5.8e-9、WLSのclusterの`eps = 1e-7`。
    # GMMは2.5e-9）。実測の約10倍。
    "near_collinear_coefficient": {"rtol": 0.0, "atol": 6e-8},
    # 標準誤差の厳密値との比（1との比較なので`rtol`だけ）。サンドイッチ共分散`V = R⁻¹M̃R⁻ᵀ`の
    # 再構成の精度で、全`cov_type`の実測の最大は2.4e-9（IVのcluster。GMMは1.4e-9）。実測の約12倍。
    "near_collinear_standard_error": {"rtol": 3e-8, "atol": 0.0},
    # 傾き2列を`(x1, (x2 - x1)/2^k)`に厳密に置き換えた設計との、全体Wald/F・Hausman・
    # Wu-Hausman・過剰識別検定（IV・FE-IVのSarganとHansen J）の相対差（OLS・IV・FE・FE-IV・REの全
    # `cov_type`、`eps = 1e-5, 1e-6, 1e-7`。IVのクラスターの過剰識別検定は`eps = 1e-5, 1e-6`だけ）。
    # 過剰識別検定の実測の最大は2.9e-9（IVの`classical`のSargan、`eps = 1e-7`）。2SLSの`hac`の過剰識別検定
    # （HAC重みのHansen J）は全ての`eps`で比べ、実測の最大は1.2e-9（`eps = 1e-7`）。
    # 実測の最大は7.3e-9（FE-IVのWu-Hausman）。変更前の実装は同じ設計で最大39%ずれ、一部は
    # 止まった。実測の約10倍。IV・FE-IVのGMM（Wald・Hansen J）も同じ許容誤差だが、HAC重み
    # （入力の丸めに敏感）は`eps = 1e-5`、クラスター重み（重みの因子の限界）は`eps = 1e-5, 1e-6`だけ。
    "near_collinear_reparametrization": {"rtol": 1e-7, "atol": 0.0},
    # Tobitの全体Wald統計量・`σ`・`σ`の標準誤差。傾き2列がほぼ共線（`eps = 1e-5`〜`5e-8`。受け入れる
    # 上限の列を揃えた条件数`5e7`の内側）なとき、`(x1, (x2 - x1)/2^k)`に置き換えた設計との相対差
    # （classical・opg・hc0・hc1・cluster、切片あり・なし、newton・bfgs・lbfgs）。実測の最大は
    # 3.5e-10（opg、`eps = 5e-8`）。実測の約9倍。
    "near_collinear_tobit_reparametrization": {"rtol": 3e-9, "atol": 0.0},
    # 同じ比較での第2の傾き（`x2`）の係数と標準誤差（置き換えた設計の係数・標準誤差を`2^k`で割って
    # 戻す）。実測の最大は係数2e-9・標準誤差1e-9（`eps = 5e-8`〜`1e-7`。収束点のずれ`tol`が支配する）。
    # 実測の約10倍。
    "near_collinear_tobit_slope": {"rtol": 2e-8, "atol": 0.0},
    # 列の単位（2の冪でない倍率`1e±6`・`1e12`）を変えたときの全体Wald統計量の相対差
    # （`eps = 1e-5`・`1e-7`）。実測の最大は4.0e-10。実測の約12倍。
    "near_collinear_tobit_unit": {"rtol": 5e-9, "atol": 0.0},
    # --- 本実装内の不変条件・独立な再計算との比較（横断テスト） ---
    # 同じ計算を通る比較（行・列の順、入力の型、恒等式）で差が0か機械イプシロン程度のときは、
    # 演算順の違いで出る差の余裕として`1e-12`を下限にし、それより大きい実測には約10倍のマージンを
    # 置く。`scipy`等の独立な実装で計算し直した値との比較は、基本方針の1e-8で比べる。`min_rel_*`は一致の許容誤差ではなく、
    # オプション・データの違いが結果を変えていることの検出の下限（`assert_differs`）。実測の最小の
    # 相対差の約1/10。
    "test_dfs": {
        # 公開したp値を、統計量と自由度から`scipy`のF分布・χ²分布で計算し直した値と比べる
        # （自由度が実際にp値の計算に使われていることの確認。自由度が1違えば差は1e-8よりずっと
        # 大きい）。独立な実装との比較なので基本方針の1e-8（実測の最大は6.1e-13、IV GMMのWu-Hausman）。
        "rtol_p_value": RTOL_MACHINE_PRECISION,
        # REのF統計量が`cov_type`で変わること。実測の最小の相対差は0.062（hc1）。
        "min_rel_cov_type_effect": 0.005,
    },
    "effects_argument": {
        # `effects`の並び（FE・FE-IV・GMM）、REでは成分の入れ替わり。実測の最大は1.7e-15。
        "rtol_invariant": 1e-12,
        # 効果の列でクラスタリングすると、名指しした列で標準誤差が変わること。
        # 実測の最小の相対差は0.041（REの`x2`）。
        "min_rel_cluster_effect": 0.004,
    },
    "input_dtypes": {
        # 数値型（整数・Decimal・Float32等）の違いだけの推定の係数。実測の差は0。
        "rtol_dtype": 1e-12,
        # `hac_time`で並べ替えた推定と、事前に並べ替えたデータの推定（HACの全統計量・第一段階）。
        # 実測の最大は8.9e-13（IV GMMの信頼区間）。
        "rtol_hac_time": 1e-11,
    },
    "stat_dist": {
        # p値を`stat_df`のt分布・正規分布・χ²分布から`scipy`で計算し直した値と比べる。
        # 独立な実装との比較なので基本方針の1e-8（実測の最大は2.4e-13）。
        "rtol_p_value": RTOL_MACHINE_PRECISION,
        # 信頼区間の端点を`param ± t_crit·se`（`t_crit`は`scipy`）から組み立てた値と比べる。
        # 実測の最大は1.7e-13。
        "rtol_conf_int": RTOL_MACHINE_PRECISION,
    },
    # 入力の型（pandas以外の列の型）だけが違う`predict()`・`augment()`の値。実測の差は0。
    "data_input_types": {"rtol": 1e-12},
    # DKの時点列の型（日付・日時・小数の秒）と行順によらない標準誤差。実測の差は0。
    "key_columns": {"rtol_invariant": 1e-12},
    "cov_params": {
        # 分散共分散行列の対称性。`sqrt(V_aa·V_bb)`に対する相対誤差（`assert_cov_params_close`と
        # 同じ尺度）。実測の最大は成分自身に対する相対誤差で5.6e-15。
        "rtol_symmetry": 1e-12,
        # 対角成分の平方根が`std_errors`と一致する。実測の差は0。
        "rtol_identity": 1e-12,
        # 列を組み替えた回帰の係数・標準誤差（線形結合の分散）。実測の最大は3.1e-16。
        "rtol_reparametrization": 1e-12,
    },
    "marginal_effects_cov": {
        # statsmodels `get_margeff().margeff_cov`（Logit・Probit、classical・HC0・cluster、`at`3種）との
        # 照合。リファレンスとの照合の基本の1e-8。実測の最大は2.3e-11（Logit。両者の収束の許容による差）。
        # 多項ロジット（`MNLogit`。`effect`・`std_error`も比べる）の実測の最大は、効果8.2e-10・
        # 共分散3.0e-11。
        "rtol_statsmodels": 1e-8,
        # 対称性。`sqrt(V_aa·V_bb)`に対する相対誤差（`cov_params`と同じ尺度）。実測の最大は1.6e-16。
        "rtol_symmetry": 1e-12,
        # 対角成分の平方根が`marginal_effects()`の`std_error`と一致する（同じ行列から出す）。実測の差は0。
        "rtol_identity": 1e-12,
        # リンク関数から組み直した限界効果の数値微分（中心差分、刻み1e-6）によるデルタ法の共分散と、
        # 限界効果そのもの。1e-8（リファレンスとの照合の基本）より緩いのは、数値微分で組んだ値が
        # 解析的なヤコビアンと完全には一致せず（刻み1e-6の中心差分の誤差は、打ち切りが約1e-12、
        # 丸めが約1e-10だが、共分散の要素で相殺が起きると相対誤差が大きくなる）、ヤコビアンが
        # 正しいことを確かめる独立計算には1e-6程度が現実的なため。実測の最大は、Logit・Probit・Tobit（4 target・`at`3種・切片の
        # 有無・`cov_type`5種）で1.9e-7、順序モデルで1.1e-7。実測の約5倍を上限にしてある。多項ロジットは
        # 0に近い要素の相対差が1.6e-6になるが、絶対差は2.8e-12で下の下限に収まる。
        # Heckmanは数値微分の刻みを1e-5にしてあり、実測の最大は3.6e-8。
        "rtol_numerical_delta_method": 1e-6,
        # 順序モデル・多項ロジットは行列の多くの要素が0に近い（カテゴリで足すと0）ので、絶対誤差の下限を
        # 置く。実測の最大の絶対差は、順序モデル1.9e-12・多項ロジット2.8e-12。
        "atol_numerical_delta_method": 1e-10,
        # 順序モデル・多項ロジット: カテゴリで足した共分散が0。`sqrt(V_aa·V_bb)`の尺度で、実測の最大は
        # 7.0e-16。
        "rtol_category_sum": 1e-9,
        # 順序モデル・多項ロジット: 半正定値性（最大固有値に対する最小固有値の負の側の大きさ。実測の
        # 最大は3.2e-16）。
        "rtol_psd": 1e-9,
        # 順序モデル・多項ロジット: 階数の判定。最大固有値に対する、階数に入る最小の固有値は実測で
        # 0.023以上、階数に入らない固有値の最大は2.5e-16。この間のどこでも判定できる。
        "rtol_rank": 1e-9,
    },
    # AIC・BICを対数尤度とパラメータ数から組み立て直した値。実測の差は0。
    "mle_result_consistency": {"rtol_information_criterion": 1e-12},
    # 説明変数に`2**20`・`2**30`を足したモデルの限界効果・標準誤差・z値・信頼区間・共分散と、
    # Heckmanの係数の標準誤差・Wald統計量を、足さないモデルと比べる。差は線形予測子`x'θ`の打ち消し合い
    # （相対誤差は機械イプシロン×平均/標準偏差）から来るので、足す定数ごとに分ける。実測の最大は、
    # `2**20`で5.9e-10、`2**30`で4.5e-7（いずれも多項ロジット）。それぞれ実測の約10倍。
    # 元の尺度の共分散でデルタ法を作ると、`2**20`でもLogitは3.3e-7、Probitは4.0e-6ずれる。
    # OLS・WLSの`augment(interval=...)`の区間の幅は`2**20`・`2**24`を足して比べる（`2**30`は`fit()`が
    # 拒否する）。実測の最大は`2**20`で1.2e-10、`2**24`で1.5e-9。
    "large_offset": {"rtol_2_20": 1e-8, "rtol_2_24": 2e-8, "rtol_2_30": 5e-6},
    # `np.float32(1e-3)`を受け取った値と`1e-3`の差は単精度の丸め誤差（実測4.75e-8）。上限は
    # 単精度の丸めの相対誤差`2^-24 ≈ 5.96e-8`。
    "option_types": {"rtol_float32": 6e-8},
    # `predicted + residuals`が`y`に戻る（OLS・WLS）。実測の最大は相対2.4e-16・絶対2.2e-16。
    # `y`が0に近い行のために、`y`の大きさ（1程度）に対する下限1e-12も置く。
    "augment_residuals": {"rtol": 1e-12, "atol": 1e-12},
    # 固定効果の表を元のデータに結合して作った残差と`residuals`の差（同じ計算を別の順で行う不変条件）。
    # 実測の最大は絶対8.9e-16。下限の1e-12を置く。
    "level_tables": {"atol_residual": 1e-12},
}
