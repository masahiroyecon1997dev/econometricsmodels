"""iv系統（2SLS・GMM）の R クロスチェック呼び出し。

2SLSは `run_ivreg.R`（ivreg）、GMMは `run_momentfit.R`（momentfit。ivregはGMM非対応）。
それぞれの位置引数の契約をここで組み立て、共通の `benchmark.common.reference.r` に
渡す。
"""

from __future__ import annotations

from pathlib import Path

from benchmark.common.reference.normalize import (
    normalize_cov_params,
    normalize_names,
)
from benchmark.common.reference.r import resolve_hac_lag, run_r
from benchmark.iv.constants import (
    PGMM_COEFFICIENT_NAMES,
    PGMM_FORMULA,
    PGMM_PARAM_ORDER,
)

_R_SCRIPT = Path(__file__).resolve().parent / "run_ivreg.R"
_GMM_R_SCRIPT = Path(__file__).resolve().parent / "run_momentfit.R"

# 名前正規化不要でそのまま通すスカラー統計量（出力順を既存フィクスチャに合わせる）。
_IV_SCALAR_KEYS = (
    "nobs",
    "df_resid",
    "r_squared",
    "adj_r_squared",
    "f_statistic",
    "f_p_value",
    "weak_instrument_f",
    "sargan_statistic",
    "sargan_p_value",
    "wu_hausman_statistic",
    "wu_hausman_p_value",
)


def run_ivreg_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    cluster: str | None = None,
    hac_lag: int | None = None,
) -> dict:
    """`run_ivreg.R` を呼び、係数・標準誤差・診断統計量を得る。

    Args:
        csv_path: データ CSV。
        formula: `ivreg` の回帰式
            （`y ~ x_exog + x_endog | x_exog + instruments`）。
        cov_type: classical / hc0 / hc1 / cluster / hac。
        cluster: `cov_type="cluster"` のときのグループ列名。
        hac_lag: `cov_type="hac"` のときのラグ数。未指定なら本実装の自動選択式
            （`hac_auto_lag(n)`、`n`はCSVの行数）。使ったラグは結果の`hac_lag`に
            残る。
    """
    extra: list[str] = []
    lag = None
    if cov_type == "cluster":
        extra.append(cluster or "")
    elif cov_type == "hac":
        lag = resolve_hac_lag(csv_path, hac_lag)
        extra.append(str(lag))

    raw = run_r(_R_SCRIPT, csv_path, formula, cov_type, extra_args=extra)
    result = normalize_names(
        raw, stat_key="test_stats", scalar_keys=_IV_SCALAR_KEYS
    )
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    if lag is not None:
        result["hac_lag"] = lag
    return result


# GMMで名前正規化不要でそのまま通すスカラー統計量。弱操作変数F・R²・Wu-Hausmanは
# 比較対象外（`run_momentfit.R`のヘッダコメント7.参照）。
_GMM_SCALAR_KEYS = (
    "nobs",
    "df_resid",
    "f_statistic",
    "f_p_value",
    "hansen_j_statistic",
    "hansen_j_p_value",
)


def run_momentfit_r(
    csv_path: Path,
    formula: str,
    weight_type: str,
    cov_type: str,
    *,
    cluster: str | None = None,
    hac_lag: float | None = None,
    gmm_type: str | None = None,
    hac_kernel: str | None = None,
) -> dict:
    """`run_momentfit.R` を呼び、GMMの係数・標準誤差・Hansen Jを得る。

    Args:
        csv_path: データ CSV。
        formula: `y ~ x_exog + x_endog | x_exog + instruments`
            （`run_ivreg.R`と同じ書式）。
        weight_type: classical / robust / cluster / hac（点推定の重み行列）。
        cov_type: classical / hc0 / hc1 / cluster / hac（標準誤差）。
        cluster: `weight_type` または `cov_type` が cluster のときのグループ列名。
        hac_lag: `weight_type` または `cov_type` が hac のときのラグ数
            （重みと共分散で共用）。未指定なら本実装の自動選択式
            （`hac_auto_lag(n)`、`n`はCSVの行数）。使ったラグは結果の`hac_lag`に
            残る。どちらもhacでないときは無視され、結果に`hac_lag`は入らない。
        gmm_type: 推定方式。`None`（2段階）・`"onestep"`・`"iterated:<回数>"`
            （初期推定を数えた推定の回数）・`"cue"`。
        hac_kernel: HACのカーネル（`"bartlett"`・`"parzen"`・`"qs"`）。`None`はBartlett。
            指定するときは`gmm_type`も要る（Rスクリプトの位置引数のため）。
    """
    if hac_kernel is not None and gmm_type is None:
        raise ValueError("hac_kernel requires gmm_type")
    lag = (
        resolve_hac_lag(csv_path, hac_lag)
        if "hac" in (weight_type, cov_type)
        else None
    )
    extra = [
        cluster if cluster is not None else "NA",
        str(lag) if lag is not None else "NA",
    ]
    if gmm_type is not None:
        extra.append(gmm_type)
    if hac_kernel is not None:
        extra.append(hac_kernel)
    raw = run_r(
        _GMM_R_SCRIPT,
        csv_path,
        formula,
        weight_type,
        extra_args=[cov_type, *extra],
    )
    result = normalize_names(
        raw, stat_key="test_stats", scalar_keys=_GMM_SCALAR_KEYS
    )
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    if lag is not None:
        result["hac_lag"] = lag
    return result


_PGMM_R_SCRIPT = Path(__file__).resolve().parent / "run_pgmm.R"


def run_pgmm_r(csv_path: Path, model: str) -> dict:
    """`run_pgmm.R`を呼び、`plm::pgmm`（階差GMM、第1段階の重みは単位行列）の係数・標準誤差・
    分散共分散行列・全体のWald統計量・Sargan統計量（2段階はHansen Jと同じ定義）を得る。

    2段階（`model="twosteps"`）の分散はWindmeijer補正済みで、1段階（`"onestep"`）は個体でクラスターした
    ロバストな分散。係数名は本実装に写した階差式の列名（`PGMM_COEFFICIENT_NAMES`）に直し、
    本実装の`param_names`の並び（`PGMM_PARAM_ORDER`）に揃える。

    Args:
        csv_path: 列`id`・`t`・`y`・`x`の動的パネルのCSV。
        model: `"onestep"`または`"twosteps"`。
    """
    raw = run_r(_PGMM_R_SCRIPT, csv_path, PGMM_FORMULA, model)
    pgmm_name = {v: k for k, v in PGMM_COEFFICIENT_NAMES.items()}

    def ordered(values: dict) -> dict:
        return {name: values[pgmm_name[name]] for name in PGMM_PARAM_ORDER}

    return {
        "params": ordered(raw["params"]),
        "std_errors": ordered(raw["std_errors"]),
        "cov_params": {
            row: {
                col: raw["cov_params"][pgmm_name[row]][pgmm_name[col]]
                for col in PGMM_PARAM_ORDER
            }
            for row in PGMM_PARAM_ORDER
        },
        "nobs": raw["nobs"],
        "hansen_j_statistic": raw["hansen_j_statistic"],
        "hansen_j_df": raw["hansen_j_df"],
        "wald_statistic": raw["wald_statistic"],
        "wald_df": raw["wald_df"],
    }


_C_STAT_R_SCRIPT = Path(__file__).resolve().parent / "run_momentfit_c_stat.R"


def run_momentfit_c_stat_r(
    csv_path: Path,
    formula: str,
    weight_type: str,
    tested: list[str],
    *,
    cluster: str | None = None,
    hac_lag: float | None = None,
    hac_kernel: str | None = None,
) -> dict:
    """`run_momentfit_c_stat.R` を呼び、C統計量（difference-in-Hansen）を得る。

    Args:
        csv_path: データ CSV。
        formula: `y ~ x_exog + x_endog | x_exog + 検定する内生変数 + instruments`
            （`|`の右が検定前の全モーメント条件）。
        weight_type: classical / robust / cluster / hac。
        tested: 外すモーメント条件の列名（`|`の右の列名。検定する内生変数と
            除外操作変数）。
        cluster: `weight_type="cluster"` のときのグループ列名。
        hac_lag: `weight_type="hac"` のときのラグ数。
        hac_kernel: HACのカーネル。`None`はBartlett。

    Returns:
        `statistic`・`p_value`・`df`・`j_with_tested`・`j_without_tested`。
    """
    extra = [
        ",".join(tested),
        cluster if cluster is not None else "NA",
        str(hac_lag) if hac_lag is not None else "NA",
    ]
    if hac_kernel is not None:
        extra.append(hac_kernel)
    return run_r(
        _C_STAT_R_SCRIPT, csv_path, formula, weight_type, extra_args=extra
    )
