"""panel系統（FE/RE）の R（fixest/plm）クロスチェック呼び出し。

`run_fixest_benchmark.R`（FE）・`run_plm_fe_benchmark.R`（FEの第2リファレンス、
plm）・`run_plm_benchmark.R`（RE）それぞれの位置引数の契約をここで組み立て、
共通の`benchmark.common.reference.r`に渡す。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from benchmark.common import hac_auto_lag
from benchmark.common.reference.normalize import (
    normalize_cov_params,
    normalize_names,
)
from benchmark.common.reference.r import run_r

_R_SCRIPT = Path(__file__).resolve().parent / "run_fixest_benchmark.R"

# 名前正規化不要でそのまま通すスカラー統計量。
_FIXEST_SCALAR_KEYS = (
    "aic",
    "bic",
    "log_likelihood",
    "r_squared_within",
    "f_statistic",
    "f_p_value",
)

_PLM_SCALAR_KEYS = ("f_statistic", "f_p_value")

# 本実装の`variance_method`と、plmの`random.method`の名前。
_PLM_RANDOM_METHODS = {
    "swamy_arora": "swar",
    "wallace_hussain": "walhus",
    "amemiya": "amemiya",
}

# 2-way RE（plm）で名前正規化せず通すスカラー統計量。
_PLM_RE_TWO_WAY_SCALAR_KEYS = (
    *_PLM_SCALAR_KEYS,
    "f_df_num",
    "f_df_denom",
    "df_resid",
    "log_likelihood",
    "aic",
    "bic",
    "r_squared_within",
    "r_squared_between",
    "r_squared_overall",
    "sigma2_eps",
    "sigma2_u",
    "sigma2_lambda",
    "theta_entity",
    "theta_time",
    "theta_total",
    "hausman_statistic",
    "hausman_df",
    "hausman_p_value",
)

# FEの第2リファレンス（plm within）はwithin R²も持つ。
_PLM_FE_SCALAR_KEYS = (*_PLM_SCALAR_KEYS, "r_squared_within")

# FEのcluster/dkの第2リファレンス（plmのwithin）。fixest用スクリプトと同じ
# `references/`直下に置く。
_PLM_FE_R_SCRIPT = Path(__file__).resolve().parent / "run_plm_fe_benchmark.R"

# `benchmark/panel/run_plm_benchmark.R`は`references/`直下ではなく
# `benchmark/panel/`直下に置いたまま（既存スタブのパスを踏襲。
# 中身のみRE専用に更新済みで、ファイルの移動は行っていない）。
_PLM_R_SCRIPT = Path(__file__).resolve().parents[1] / "run_plm_benchmark.R"

# plmのRE準偏差変換済みデータの書き出し（statsmodelsクロスチェック用）。
_PLM_RE_EXPORT_R_SCRIPT = (
    Path(__file__).resolve().parent / "export_plm_re_transformed.R"
)

# ハウスマン検定はRE本体のcov_typeに連動するため専用スクリプトで計算する。
_PLM_HAUSMAN_R_SCRIPT = (
    Path(__file__).resolve().parents[1] / "run_plm_hausman_benchmark.R"
)

# 時間不変の説明変数を含むREのハウスマン検定（`phtest`は検定する係数を位置で選ぶため
# 使えない）。
_PLM_HAUSMAN_TILDE_R_SCRIPT = (
    Path(__file__).resolve().parents[1] / "run_plm_hausman_tilde_benchmark.R"
)


def default_dk_bandwidth(csv_path: Path, time_col: str = "time") -> int:
    """`bandwidth=None`時の本実装の自動選択`floor(4*(T/100)^(2/9))`（Tは
    ユニークな時点数、`hac_auto_lag`と同じ式で`n`の代わりに`T`を渡す）。

    fixest（`DK(lag)`）・plm（`vcovSCC(maxlag=)`）とも既定バンド幅が本実装と
    異なるため、同じ値を明示的に渡して既定式自体の実装差を比較から除く。
    """
    return hac_auto_lag(pl.read_csv(csv_path)[time_col].n_unique())


# RE（plm）の行ごとの`residuals`。`cov_type`に依らないので、`run_r`の3番目の
# 引数（`cov_type`の位置）に`oneway`か`twoways`を渡す。
_PLM_RE_RESIDUALS_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_plm_re_residuals.R"
)

# 2-way RE（plm、`model = "random"`・`effect = "twoways"`）。係数・標準誤差・
# 分散成分・重み・ハウスマン検定・手計算のR²・AIC/BICを1回で返す。
_PLM_RE_TWO_WAY_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_plm_re_two_way_benchmark.R"
)


# 説明変数の無いRE（plm、`random.method = "walhus"`）。
_PLM_RE_NULL_MODEL_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_plm_re_null_model.R"
)


def _random_method_env(random_method: str | None) -> dict[str, str] | None:
    """plmの`random.method`を選ぶ環境変数（R側は`PLM_RANDOM_METHOD`、既定`swar`）。"""
    return (
        None if random_method is None else {"PLM_RANDOM_METHOD": random_method}
    )


def run_fixest_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    cluster: str | None = None,
    dk_lag: int | None = None,
    dk_time: str = "time",
    with_degrees_and_residuals: bool = False,
) -> dict:
    """`run_fixest_benchmark.R`を呼び、係数・標準誤差・AIC/BIC・Within R2を得る。

    Args:
        csv_path: データCSV。
        formula: `feols`の固定効果構文込みの回帰式（例: "y ~ x1 + x2 | entity"、
            2-wayは"y ~ x1 + x2 | entity + time"）。
        cov_type: classical / hc1 / hc2 / hc3 / cluster / dk。
        cluster: `cov_type="cluster"`のときのクラスター列名。
        dk_lag: `cov_type="dk"`のバンド幅（`DK(lag)`のlag。fixestの既定とは
            異なる本実装の既定値を呼び出し側が明示的に渡す）。
        dk_time: `cov_type="dk"`の時点列名。
        with_degrees_and_residuals: `True`なら`df_model`・`df_resid`（fixestの
            `degrees_freedom(model, "k"/"resid")`）と行ごとの`residuals`（CSVの行の順）も返す。
            3次元以上の固定効果の照合用で、1-way・2-wayのフィクスチャには入れない。
    """
    extra: list[str] = []
    if cov_type == "cluster":
        extra.append(cluster or "")
    elif cov_type == "dk":
        if dk_lag is None:
            raise ValueError("dk_lag is required for cov_type='dk'")
        extra.extend([str(dk_lag), dk_time])

    raw = run_r(_R_SCRIPT, csv_path, formula, cov_type, extra_args=extra)
    result = normalize_names(
        raw,
        stat_key="test_stats",
        scalar_keys=_FIXEST_SCALAR_KEYS,
        # FEに切片("(Intercept)"/"Intercept")は無いため、畳む対象名を空にする
        # （normalize_namesの既定はOLS/WLS向けの切片名エイリアス）。
        intercept_aliases=(),
    )
    result["cov_params"] = normalize_cov_params(
        raw["cov_params"], intercept_aliases=()
    )
    if with_degrees_and_residuals:
        result["df_model"] = int(raw["df_model"])
        result["df_resid"] = int(raw["df_resid"])
        result["residuals"] = [float(v) for v in raw["residuals"]]
    return result


_FIXEST_IV_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_fixest_iv_benchmark.R"
)


_FIXEST_FIRST_STAGE_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_fixest_first_stage_benchmark.R"
)


def run_fixest_iv_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    cluster: str | None = None,
    dk_lag: int | None = None,
    dk_time: str = "time",
    confidence_level: float = 0.95,
) -> dict:
    """`run_fixest_iv_benchmark.R`を呼び、FE-2SLSの係数・標準誤差・診断を得る。

    Args:
        csv_path: データCSV。
        formula: `feols`の固定効果・操作変数構文込みの式
            （例: "y ~ x1 | entity | endog1 ~ z1 + z2"）。
        cov_type: classical / hc1 / cluster / dk（fixestはIVのHC2・HC3を提供しない）。
        cluster: `cov_type="cluster"`のときのクラスター列名。
        dk_lag: `cov_type="dk"`のバンド幅（`DK(lag)`のlag）。
        dk_time: `cov_type="dk"`の時点列名。
        confidence_level: 信頼水準（`confint()`の`level`）。

    Returns:
        Rスクリプトの出力そのまま（係数名は`fit_`接頭辞を外した列名）。
    """
    extra: list[str] = []
    if cov_type == "cluster":
        extra.append(cluster or "")
    elif cov_type == "dk":
        if dk_lag is None:
            raise ValueError("dk_lag is required for cov_type='dk'")
        extra.extend([str(dk_lag), dk_time])
    return run_r(
        _FIXEST_IV_R_SCRIPT,
        csv_path,
        formula,
        cov_type,
        extra_args=extra,
        env={"FE_IV_LEVEL": str(confidence_level)},
    )


def run_fixest_first_stage_r(
    csv_path: Path,
    first_stage_formula: str,
    cov_type: str,
    instruments: list[str],
) -> dict:
    """`run_fixest_first_stage_benchmark.R`を呼び、第一段階の頑健Wald Fを得る。

    Args:
        csv_path: データCSV。
        first_stage_formula: 通常の`feols`の式（例: "endog1 ~ x1 + z1 + z2 | entity"）。
        cov_type: hc2 / hc3（IVではないので、fixestが提供する）。
        instruments: Wald Fで同時にゼロと検定する除外操作変数の列名。

    Returns:
        Rスクリプトの出力そのまま（`rk_wald_f`・`df_num`・`df_resid`）。
    """
    return run_r(
        _FIXEST_FIRST_STAGE_R_SCRIPT,
        csv_path,
        first_stage_formula,
        cov_type,
        extra_args=[",".join(instruments)],
    )


def run_fe_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
) -> dict:
    """`run_plm_fe_benchmark.R`を呼び、FE（1-way within）のcluster/dkを
    plm＋sandwichで計算する（fixestとは別実装の第2リファレンス）。

    対象は1-way FEの`cluster`（entityクラスター）と`dk`のみ（スクリプト
    モジュールコメント参照）。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（固定効果構文なし、例: "y ~ x1 + x2"）。
        cov_type: "cluster" / "dk"。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`、`DK(lag)`の
            lagと同じ意味）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    raw = run_r(
        _PLM_FE_R_SCRIPT, csv_path, formula, cov_type, extra_args=extra
    )
    result = normalize_names(
        raw,
        stat_key="test_stats",
        scalar_keys=_PLM_FE_SCALAR_KEYS,
        # FEに切片は無い（run_fixest_rと同じ）。
        intercept_aliases=(),
    )
    result["cov_params"] = normalize_cov_params(
        raw["cov_params"], intercept_aliases=()
    )
    return result


_PLM_FE_IV_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_plm_fe_iv_benchmark.R"
)


def run_fe_iv_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
) -> dict:
    """`run_plm_fe_iv_benchmark.R`を呼び、FE-2SLS（1-wayの個体FE）の係数・標準誤差を
    plm＋sandwichで計算する（fixestとは別実装の第2リファレンス）。

    Args:
        csv_path: データCSV。
        formula: `plm`の操作変数構文の式（例: "y ~ x1 + endog1 | x1 + z1 + z2"）。
        cov_type: classical / hc1 / cluster / dk。
        entity_col: 個体識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    return run_r(
        _PLM_FE_IV_R_SCRIPT, csv_path, formula, cov_type, extra_args=extra
    )


def run_re_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
    cluster_col: str | None = None,
    random_method: str | None = None,
) -> dict:
    """`run_plm_benchmark.R`を呼び、係数・標準誤差・ハウスマン検定を得る（RE専用）。

    対象は`hc2`/`hc3`/`cluster`/`dk`（`run_plm_benchmark.R`モジュール
    コメント参照）。`intercept_aliases`は`normalize_names`の既定（`"(Intercept)"`→`"const"`）をそのまま
    使う——REは切片を持つため（FEと異なりここを空にしない）。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（固定効果構文なし、例: "y ~ x1 + x2"）。
        cov_type: "hc2" / "hc3" / "cluster" / "dk"。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
        cluster_col: `cov_type="cluster"`でentity以外の列をクラスターに
            使う場合の列名（省略時はentityクラスター）。
        random_method: plmの`random.method`（"swar"・"walhus"・"amemiya"、
            省略時は"swar"）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    elif cov_type == "cluster" and cluster_col is not None:
        extra.append(cluster_col)
    raw = run_r(
        _PLM_R_SCRIPT,
        csv_path,
        formula,
        cov_type,
        extra_args=extra,
        env=_random_method_env(random_method),
    )
    result = normalize_names(
        raw,
        stat_key="test_stats",
        scalar_keys=(*_PLM_SCALAR_KEYS, "sigma2_eps", "sigma2_u"),
    )
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    return result


def run_re_hausman_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
) -> dict:
    """`run_plm_hausman_benchmark.R`を呼び、`cov_type`に連動した
    ハウスマン検定（`plm::phtest(method="aux", vcov=...)`）を得る。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（例: "y ~ x1 + x2"）。
        cov_type: classical / hc1 / hc2 / hc3 / cluster / dk。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    return run_r(
        _PLM_HAUSMAN_R_SCRIPT,
        csv_path,
        formula,
        cov_type,
        extra_args=extra,
    )


def run_re_hausman_tilde_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
    random_method: str | None = None,
) -> dict:
    """`run_plm_hausman_tilde_benchmark.R`を呼び、時間不変の説明変数を含む
    RE用のハウスマン検定（`plm::phtest(method="aux")`の補助回帰を、検定する
    係数を位置ではなく名前で選んで再現した値）を得る。

    `phtest`は時間不変変数があると`X̃`ではなく別の係数を検定してしまうため
    （`run_plm_hausman_tilde_benchmark.R`モジュールコメント参照）、
    `run_re_hausman_plm_r`の代わりにこちらを使う。引数は同じ（`random_method`は
    `run_re_plm_r`と同じ）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    return run_r(
        _PLM_HAUSMAN_TILDE_R_SCRIPT,
        csv_path,
        formula,
        cov_type,
        extra_args=extra,
        env=_random_method_env(random_method),
    )


def export_re_transformed_r(
    csv_path: Path,
    formula: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
) -> dict:
    """`export_plm_re_transformed.R`を呼び、plmの変量効果モデルが使う
    準偏差変換済みの応答`y`・設計行列`x`（列名→値、切片は`"(Intercept)"`）・
    エンティティ列`entity`・各行に対応する元データの行番号`source_row`
    （1始まり）を得る。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（例: "y ~ x1 + x2"）。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
    """
    return run_r(
        _PLM_RE_EXPORT_R_SCRIPT,
        csv_path,
        formula,
        "export",
        extra_args=[entity_col, time_col],
    )


def run_re_two_way_plm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
    random_method: str | None = None,
) -> dict:
    """`run_plm_re_two_way_benchmark.R`を呼び、2-way RE（バランスパネル、
    Swamy-Arora）の統計量一式を得る。

    係数・標準誤差・t値・p値・信頼区間・F統計量はplmの`cov_type`連動の共分散から、
    分散成分（`sigma2_eps`・`sigma2_u`・`sigma2_lambda`）と重み（`theta_entity`・
    `theta_time`・`theta_total`）は`ercomp`から、ハウスマン検定は`phtest`の補助回帰を
    名前で選んで再現した値、R²・対数尤度・AIC・BICはplmの係数からの手計算
    （モジュールコメント参照）。時間変化のある列が無ければ`hausman_*`は`None`。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（例: "y ~ x1 + xi + xt"）。
        cov_type: classical / hc1 / hc2 / hc3 / cluster / dk。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
        random_method: plmの`random.method`（"swar"・"walhus"・"amemiya"、
            省略時は"swar"）。
    """
    extra = [entity_col, time_col]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    raw = run_r(
        _PLM_RE_TWO_WAY_R_SCRIPT,
        csv_path,
        formula,
        cov_type,
        extra_args=extra,
        env=_random_method_env(random_method),
    )
    result = normalize_names(
        raw,
        stat_key="test_stats",
        scalar_keys=(*_PLM_RE_TWO_WAY_SCALAR_KEYS,),
    )
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    return result


_PLM_RE_TWO_WAY_UNBALANCED_R_SCRIPT = (
    Path(__file__).resolve().parent
    / "run_plm_re_two_way_unbalanced_benchmark.R"
)


def run_re_two_way_unbalanced_plm_r(
    csv_path: Path,
    formula: str,
    mode: str,
    *,
    entity_col: str = "entity",
    time_col: str = "time",
    maxlag: int | None = None,
    variance_method: str | None = None,
) -> dict:
    """`run_plm_re_two_way_unbalanced_benchmark.R`を呼ぶ（不均衡パネルの2-way RE）。

    Args:
        csv_path: データCSV（`mode="dk"`では変換後の列を持つCSV）。
        formula: `plm`の回帰式（`mode="dk"`では使わない）。
        mode: "estimate"（係数と分散成分）または"dk"（変換後の列のDriscoll-Kraay）。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        maxlag: `mode="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
        variance_method: 本実装の`variance_method`の名前（"swamy_arora"・
            "wallace_hussain"・"amemiya"、`mode="estimate"`用）。
    """
    extra = [entity_col, time_col]
    if mode == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for mode='dk'")
        extra.append(str(maxlag))
    random_method = (
        None
        if variance_method is None
        else _PLM_RANDOM_METHODS[variance_method]
    )
    return run_r(
        _PLM_RE_TWO_WAY_UNBALANCED_R_SCRIPT,
        csv_path,
        formula,
        mode,
        extra_args=extra,
        env=_random_method_env(random_method),
    )


_PLM_DK_KERNEL_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_plm_dk_kernel.R"
)


def run_dk_kernel_plm_r(
    csv_path: Path,
    formula: str,
    model: str,
    kernel: str,
    *,
    entity_col: str,
    time_col: str,
    bandwidth: float,
) -> dict:
    """`run_plm_dk_kernel.R`を呼び、Parzen・QSカーネルのDriscoll-Kraayを
    plm＋sandwichで計算する。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（`fe_iv`は操作変数構文）。
        model: "fe" / "re" / "fe_iv" / "hausman"。
        kernel: "parzen" / "qs"。
        entity_col: 個体識別子の列名。
        time_col: 時点識別子の列名。
        bandwidth: 実際に使うバンド幅。
    """
    raw = run_r(
        _PLM_DK_KERNEL_R_SCRIPT,
        csv_path,
        formula,
        model,
        extra_args=[kernel, entity_col, time_col, str(bandwidth)],
    )
    if model == "hausman":
        return raw
    # `fe`・`fe_iv`は切片が無く、`re`の切片は`"const"`に揃える。
    scalar_keys = ["stat_df"]
    if model != "fe_iv":
        scalar_keys += _PLM_SCALAR_KEYS
    result = normalize_names(raw, scalar_keys=scalar_keys)
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    return result


def run_re_residuals_plm_r(
    csv_path: Path,
    formula: str,
    *,
    two_way: bool,
    entity_col: str = "entity",
    time_col: str = "time",
) -> list[float]:
    """`run_plm_re_residuals.R`を呼び、plmのREの行ごとの`residuals`
    （準偏差変換後の回帰の残差、CSVの行の順）を得る。

    Args:
        csv_path: データCSV。
        formula: `plm`の回帰式（例: "y ~ x1 + x2"）。
        two_way: `True`なら個体＋時点の2-way（バランスパネル）、`False`なら1-way。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
    """
    raw = run_r(
        _PLM_RE_RESIDUALS_R_SCRIPT,
        csv_path,
        formula,
        "twoways" if two_way else "oneway",
        extra_args=[entity_col, time_col],
    )
    return [float(v) for v in raw["residuals"]]


def run_re_null_model_plm_r(
    csv_path: Path,
    y_col: str,
    cov_type: str,
    *,
    entity_col: str,
    time_col: str,
    two_way: bool,
    maxlag: int | None = None,
) -> dict:
    """`run_plm_re_null_model.R`を呼び、説明変数の無いRE（`walhus`）の統計量を得る。

    Args:
        csv_path: データCSV。
        y_col: 被説明変数の列名。
        cov_type: classical / hc1 / hc2 / hc3 / cluster / dk。
        entity_col: エンティティ識別子の列名。
        time_col: 時点識別子の列名。
        two_way: 時点効果を加える（`effect = "twoways"`）。
        maxlag: `cov_type="dk"`のバンド幅（`vcovSCC`の`maxlag`）。
    """
    extra = [entity_col, time_col, "twoways" if two_way else "individual"]
    if cov_type == "dk":
        if maxlag is None:
            raise ValueError("maxlag is required for cov_type='dk'")
        extra.append(str(maxlag))
    raw = run_r(
        _PLM_RE_NULL_MODEL_R_SCRIPT,
        csv_path,
        f"{y_col} ~ 1",
        cov_type,
        extra_args=extra,
    )
    scalar_keys = ["sigma2_eps", "sigma2_u"]
    if two_way:
        scalar_keys.append("sigma2_lambda")
    result = normalize_names(
        raw, stat_key="test_stats", scalar_keys=tuple(scalar_keys)
    )
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    return result
