"""LIML・Fuller・k-classの R `ivreg2r` 呼び出し（`run_ivreg2r_k_class.R`）。"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from benchmark.common.reference.normalize import (
    fix_intercept_name,
    normalize_cov_params,
)

_R_SCRIPT = Path(__file__).resolve().parent / "run_ivreg2r_k_class.R"


def _normalize(result: dict, names: list[str]) -> dict:
    """Rの係数名を本パッケージの名前にし、キーを公開APIの名前に揃える。

    `names`は本パッケージの係数の並び（`const`・`x_exog`・`x_endog`）。`ivreg2r`は内生変数を
    先に並べるので、並べ直す。
    """

    def renamed(values: dict) -> dict:
        by_name = {fix_intercept_name(k): v for k, v in values.items()}
        return {k: by_name[k] for k in names}

    coef = {fix_intercept_name(k): v for k, v in result["coef"].items()}
    cov = normalize_cov_params(result["vcov"])
    if set(coef) != set(names):
        raise ValueError(f"unexpected coefficients from ivreg2r: {list(coef)}")
    normalized = {
        "params": {k: coef[k] for k in names},
        "std_errors": {k: cov[k][k] ** 0.5 for k in names},
        "cov_params": {r: {c: cov[r][c] for c in names} for r in names},
        "kappa": result["kappa"],
        "r_squared": result["r_squared"],
        "overid_statistic": result.get("overid"),
        "overid_p_value": result.get("overid_p"),
        "adj_r_squared": result["adj_r_squared"],
        "nobs": result["nobs"],
    }
    inference = result.get("inference")
    if inference is not None:
        lower = renamed(inference["conf_lower"])
        upper = renamed(inference["conf_upper"])
        normalized.update(
            test_stats=renamed(inference["test_stats"]),
            p_values=renamed(inference["p_values"]),
            conf_int={k: [lower[k], upper[k]] for k in names},
            f_statistic=inference["f_statistic"],
            f_p_value=inference["f_p_value"],
            stat_df=inference["stat_df"],
        )
    return normalized


def run_ivreg2r_k_class(
    csv_path: Path,
    y: str,
    x_exog: list[str],
    x_endog: list[str],
    instruments: list[str],
    configs: dict[str, dict],
) -> dict:
    """`ivreg2r::ivreg2`のLIML・Fuller・k-classの値を得る。

    Args:
        csv_path: データCSV。
        y: 被説明変数の列名。
        x_exog: 外生変数の列名（切片は`ivreg2`が自動で足す）。
        x_endog: 内生変数の列名。
        instruments: 除外操作変数の列名。
        configs: 名前をキーにした設定の辞書（キーは`run_ivreg2r_k_class.R`のヘッダ参照）。

    Returns:
        設定の名前をキーにした辞書。値は`params`・`std_errors`・`cov_params`・`kappa`・
        `r_squared`・`overid_statistic`・`overid_p_value`。

    Raises:
        RuntimeError: Rスクリプトが非ゼロ終了した場合（stderrを添えて送出）。
    """
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "configs.json"
        config_path.write_text(json.dumps(configs))
        cmd = [
            "Rscript",
            str(_R_SCRIPT),
            str(csv_path),
            y,
            ",".join(x_exog),
            ",".join(x_endog),
            ",".join(instruments),
            str(config_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rscript failed (exit {proc.returncode}): {proc.stderr}"
        )
    results = {}
    for name, result in json.loads(proc.stdout).items():
        intercept = [] if configs[name].get("noconstant") else ["const"]
        results[name] = _normalize(result, [*intercept, *x_exog, *x_endog])
    return results
