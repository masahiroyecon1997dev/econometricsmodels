"""linear系統（OLS/WLS）の R クロスチェック呼び出し。

`run_lm_crosscheck.R` の位置引数の契約（`weight_col` は cov_type 固有引数の後ろ、
classical/hc0-3 は arg4、cluster/hac は arg5）をここで組み立て、共通の
`benchmark.common.reference.r` に渡す。OLS は `weight_col=None`（重み引数なし）、
WLS は `weight_col="weight"` で呼ぶ。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from benchmark.common.reference.normalize import (
    normalize_cov_params,
    normalize_names,
)
from benchmark.common.reference.r import resolve_hac_lag, run_r

_R_SCRIPT = Path(__file__).resolve().parent / "run_lm_crosscheck.R"
_PREDICT_R_SCRIPT = (
    Path(__file__).resolve().parent / "run_lm_predict_crosscheck.R"
)

# 名前正規化不要でそのまま通すスカラー統計量（出力順を既存フィクスチャに合わせる）。
_LM_SCALAR_KEYS = (
    "aic",
    "bic",
    "log_likelihood",
    "f_statistic",
    "f_p_value",
    "r_squared",
    "adj_r_squared",
)


def run_lm_r(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    cluster: str | None = None,
    hac_lag: int | None = None,
    weight_col: str | None = None,
    confidence_level: float = 0.95,
) -> dict:
    """`run_lm_crosscheck.R` を呼び、係数・標準誤差・適合度統計量を得る。

    Args:
        csv_path: データ CSV。
        formula: 回帰式。`include_intercept=False`相当は呼び出し側で
            formula自体に`"- 1"`を付けて表現する（Rのformula構文がそのまま
            対応するため、スクリプト側の引数追加は不要）。
        cov_type: classical / hc0-3 / cluster / hac。
        cluster: `cov_type="cluster"` のときのグループ列名。
        hac_lag: `cov_type="hac"` のときのラグ数。未指定なら本実装の自動選択式
            （`hac_auto_lag(n)`、`n`はCSVの行数）。使ったラグは結果の`hac_lag`に
            残る。
        weight_col: 指定すると WLS（`lm(weights=)`）。None なら OLS。
        confidence_level: 信頼区間の信頼水準。既定0.95以外を指定すると
            `--confidence-level=`フラグとして渡す（cov_type依存の位置引数
            〔cluster/hac_lag/weight_col〕とは独立にRスクリプト側で
            抜き出すため、位置には依存しない）。
    """
    extra: list[str] = []
    lag = None
    if cov_type == "cluster":
        extra.append(cluster or "")
    elif cov_type == "hac":
        lag = resolve_hac_lag(csv_path, hac_lag)
        extra.append(str(lag))
    if weight_col is not None:
        extra.append(weight_col or "")
    if confidence_level != 0.95:
        extra.append(f"--confidence-level={confidence_level}")

    raw = run_r(_R_SCRIPT, csv_path, formula, cov_type, extra_args=extra)
    result = normalize_names(
        raw, stat_key="test_stats", scalar_keys=_LM_SCALAR_KEYS
    )
    # 係数の分散共分散行列。統計量のフィクスチャには含めず、`cov_fixtures`が
    # 別のJSONに分ける（`benchmark/common/cov_fixtures.py`）。
    result["cov_params"] = normalize_cov_params(raw["cov_params"])
    if lag is not None:
        result["hac_lag"] = lag
    return result


def run_lm_predict_r(
    csv_path: Path,
    formula: str,
    *,
    new_data_csv_path: Path | None = None,
    weight_col: str | None = None,
    levels: tuple[float, ...] = (0.95,),
) -> dict:
    """`run_lm_predict_crosscheck.R` を呼び、予測値と`predict.lm(interval=)`の区間を得る。

    Args:
        csv_path: 学習データ CSV。
        formula: 回帰式。
        new_data_csv_path: 新規データ CSV。指定すると新規データの予測値と区間も得る。
        weight_col: 指定すると WLS（`lm(weights=)`）。新規データの予測区間には、
            新規データ CSV の同名の列を新規観測の重みとして使う。
        levels: 区間の信頼水準。

    Returns:
        `fitted`（学習データの予測値）、新規データがあれば`predicted`、
        `intervals`（`<水準>` -> `training`/`new` -> `confidence`/`prediction` ->
        `lower`/`upper`）。classical の共分散だけ（`predict.lm`が持つ区間）。
    """
    cmd = [
        "Rscript",
        str(_PREDICT_R_SCRIPT),
        str(csv_path),
        formula,
        str(new_data_csv_path) if new_data_csv_path is not None else "-",
        weight_col if weight_col is not None else "-",
        ",".join(str(level) for level in levels),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)
