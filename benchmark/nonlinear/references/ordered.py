"""順序モデル（OrderedLogit・OrderedProbit）の参照実装アダプタ。

どちらの関数も`link`（`"logit"`・`"probit"`）で潜在誤差の分布を選ぶ（statsmodels の
`distr`、`polr`の`method`の`"logistic"`・`"probit"`）。

- `run_statsmodels_ordered`: 主リファレンス statsmodels `OrderedModel`（`method="newton"`）。
- `run_polr_r`: クロスチェック R `MASS::polr` + `sandwich`（`run_polr_crosscheck.R`）。
  statsmodels の `cov_type` で選べない・補正が合わない `opg`・`hc1` はこちらが主リファレンス
  （statsmodels の OPG は結果の別属性 `covjac` で、スコアが数値微分なので参照に使わない）。

どちらも polars の DataFrame（列 `y` と説明変数）を受け取り、本実装の公開APIと同じ名前
（`params`・`std_errors`・`test_stats`・`p_values`・`conf_int`・`cov_params`・適合度・
`pred_table`）の辞書を返す。パラメータの名前は説明変数の列名と、閾値の
`"<下のコード>|<上のコード>"`（本実装・`polr` と同じ）。

**statsmodels の閾値の変換**: `OrderedModel` は閾値を `τ_1` と `log(τ_j - τ_{j-1})` で
パラメータ化する。直接の `τ` へは累積和で戻し、共分散はヤコビアン `J`（`∂τ/∂θ`）で
`J V J'` に変換する。閾値の z・p 値・信頼区間は変換後の SE から作る（傾きの値は
statsmodels の値と同じになる）。statsmodels の Hessian・スコアは数値微分なので、SE には
`1e-7`〜`1e-5` 程度の数値微分の誤差が乗る（許容誤差は `tests/support/common/_tolerances_nonlinear.py`）。

**尺度を戻した推定（`x_scales`）**: `scale_variance` は列の尺度が `1e6`・`1e-3` 倍で、
statsmodels・`polr` とも数値 Hessian が壊れる。`x_scales={"x1": 1e6, "x2": 1e-3}` を渡すと、
列をその倍率で割って戻したデータで参照実装を回し、`β` と共分散を `diag(1/s)` で元の尺度へ
戻す。列の尺度に対する MLE の変換不変性（`x·β` が不変）で厳密に成り立ち、閾値・対数尤度・
確率・z・p 値は変わらない。
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import warnings
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm
from statsmodels.miscmodels.ordinal_model import OrderedModel

_R_SCRIPT = Path(__file__).resolve().parent / "run_polr_crosscheck.R"

_LINKS = ("logit", "probit")

# statsmodels の newton の収束判定（パラメータの変化の上限）。既定 1e-8 では点推定が
# 本実装と 1e-7 程度ずれるので締める。
_STATSMODELS_NEWTON_TOL = 1e-14
_STATSMODELS_NEWTON_MAXITER = 200

# `run_polr_crosscheck.R` が `library()` で読み込むパッケージ。
_POLR_R_PACKAGES = ("MASS", "sandwich", "jsonlite", "marginaleffects", "erer")


def _check_link(link: str) -> str:
    if link not in _LINKS:
        raise ValueError(f"link must be one of {_LINKS}, got {link!r}")
    return link


def _cutpoint_names(codes: list[int]) -> list[str]:
    return [f"{lo}|{hi}" for lo, hi in pairwise(codes)]


def _inference(
    names: list[str],
    est: np.ndarray,
    cov: np.ndarray,
    confidence_level: float,
) -> dict:
    """推定値と共分散から SE・z・p 値・信頼区間（正規分布）を作る。"""
    se = np.sqrt(np.diag(cov))
    z = est / se
    crit = norm.ppf(1.0 - (1.0 - confidence_level) / 2.0)
    return {
        "params": dict(zip(names, est.tolist(), strict=True)),
        "std_errors": dict(zip(names, se.tolist(), strict=True)),
        "test_stats": dict(zip(names, z.tolist(), strict=True)),
        "p_values": dict(
            zip(names, (2.0 * norm.sf(np.abs(z))).tolist(), strict=True)
        ),
        "conf_int": {
            name: [float(e - crit * s), float(e + crit * s)]
            for name, e, s in zip(names, est, se, strict=True)
        },
        "cov_params": {
            row: dict(zip(names, cov[i].tolist(), strict=True))
            for i, row in enumerate(names)
        },
    }


def _pred_table_by_code(table: pd.DataFrame, codes: list[int]) -> list[dict]:
    """statsmodels の `pred_table()`（位置のラベル、`All` の合計付き）を本実装の形に直す。

    `All` の行・列を落とし、0 始まりの位置 `j` を `codes[j]` に読み替える。
    """
    body = table.drop(index="All", columns="All")
    rows = []
    for i, code in enumerate(codes):
        row: dict = {"actual": code}
        for j, pred_code in enumerate(codes):
            row[f"predicted_{pred_code}"] = int(body.iloc[i, j])
        rows.append(row)
    return rows


def _unscale(result: dict, x_scales: dict[str, float]) -> dict:
    """尺度を戻したデータでの結果を、元の尺度（列を `s` 倍したデータ）に変換する。

    元の列 `x = s·x_raw` なので `β = β_raw / s`、共分散は `diag(1/s)` を両側から掛ける。
    z・p 値・閾値・適合度・確率は変わらない。
    """
    names = list(result["params"])
    factors = np.array([1.0 / x_scales.get(name, 1.0) for name in names])
    est = np.array([result["params"][n] for n in names]) * factors
    cov = np.array(
        [[result["cov_params"][r][c] for c in names] for r in names]
    ) * np.outer(factors, factors)
    out = dict(result)
    out["params"] = dict(zip(names, est.tolist(), strict=True))
    out["std_errors"] = dict(
        zip(names, np.sqrt(np.diag(cov)).tolist(), strict=True)
    )
    out["conf_int"] = {
        name: sorted(v * f for v in result["conf_int"][name])
        for name, f in zip(names, factors, strict=True)
    }
    out["cov_params"] = {
        row: dict(zip(names, cov[i].tolist(), strict=True))
        for i, row in enumerate(names)
    }
    # 限界効果 `∂P/∂x = ∂P/∂x_raw / s`: 効果・SE・信頼区間は `1/s` 倍、z・p 値は不変。
    if result.get("margeff") is not None:
        out["margeff"] = {
            at: _unscale_margeff(by_var, x_scales)
            for at, by_var in result["margeff"].items()
        }
    if result.get("margeff_erer") is not None:
        out["margeff_erer"] = _unscale_margeff(
            result["margeff_erer"], x_scales
        )
    return out


def _unscale_margeff(by_var: dict, x_scales: dict[str, float]) -> dict:
    """`{変数: {コード: {effect, std_error, ...}}}` を元の尺度に変換する。"""
    scaled = ("effect", "std_error", "conf_lower", "conf_upper")
    out = {}
    for name, by_code in by_var.items():
        f = 1.0 / x_scales.get(name, 1.0)
        out[name] = {}
        for code, row in by_code.items():
            new = {
                key: value * f if key in scaled else value
                for key, value in row.items()
            }
            if "conf_lower" in row and f < 0:
                new["conf_lower"], new["conf_upper"] = (
                    new["conf_upper"],
                    new["conf_lower"],
                )
            out[name][code] = new
    return out


def _scaled_back(
    df: pl.DataFrame, x_scales: dict[str, float] | None
) -> pl.DataFrame:
    if not x_scales:
        return df
    return df.with_columns(
        (pl.col(name) / scale).alias(name) for name, scale in x_scales.items()
    )


def _threshold_jacobian(theta: np.ndarray) -> np.ndarray:
    """`τ = cumsum([θ_1, exp(θ_2), …])` の `∂τ/∂θ`（下三角）。"""
    q = len(theta)
    jac = np.zeros((q, q))
    jac[:, 0] = 1.0
    for j in range(1, q):
        jac[j:, j] = np.exp(theta[j])
    return jac


def run_statsmodels_ordered(
    df: pl.DataFrame,
    x_cols: list[str],
    cov_type: str,
    *,
    groups: list | None = None,
    confidence_level: float = 0.95,
    x_scales: dict[str, float] | None = None,
    with_predict: bool = False,
    link: str = "logit",
) -> dict:
    """statsmodels `OrderedModel`（`newton`）で推定し、直接の `τ` の尺度で返す。

    Args:
        df: 列 `y`（コード）と `x_cols` を持つデータ。
        x_cols: 説明変数の列名。
        cov_type: `classical`・`hc0`・`cluster`（statsmodels の `hc1` は補正が無く、
            `cov_type="opg"` は選べないので受け付けない）。
        groups: `cov_type="cluster"` のときのクラスターの値（行と同じ長さ）。
        confidence_level: 信頼区間の水準。
        x_scales: 列の尺度を戻して推定するときの倍率（モジュール docstring 参照）。
        with_predict: 学習データのカテゴリ別確率（`predict`）を結果に含めるか。
        link: `"logit"`または`"probit"`（`OrderedModel`の`distr`）。

    Returns:
        本実装の公開APIの名前の辞書。
    """
    if cov_type not in ("classical", "hc0", "cluster"):
        raise ValueError(f"statsmodels does not provide cov_type={cov_type}")
    data = _scaled_back(df, x_scales).to_pandas()
    codes = sorted(int(c) for c in df["y"].unique())
    model = OrderedModel(data["y"], data[x_cols], distr=_check_link(link))
    fit_kwargs: dict = {
        "method": "newton",
        "disp": False,
        "maxiter": _STATSMODELS_NEWTON_MAXITER,
        "tol": _STATSMODELS_NEWTON_TOL,
    }
    if cov_type == "hc0":
        fit_kwargs["cov_type"] = "HC0"
    elif cov_type == "cluster":
        fit_kwargs["cov_type"] = "cluster"
        fit_kwargs["cov_kwds"] = {"groups": np.asarray(groups)}
    with warnings.catch_warnings():
        # newton の数値 Hessian で出る収束の警告は `converged` で記録する。
        warnings.simplefilter("ignore")
        fitted = model.fit(**fit_kwargs)

    k = len(x_cols)
    raw = np.asarray(fitted.params, dtype=float)
    raw_cov = np.asarray(fitted.cov_params(), dtype=float)
    jac = np.eye(len(raw))
    jac[k:, k:] = _threshold_jacobian(raw[k:])
    tau = model.transform_threshold_params(raw)[1:-1]
    est = np.concatenate([raw[:k], tau])
    cov = jac @ raw_cov @ jac.T

    names = [*x_cols, *_cutpoint_names(codes)]
    result = _inference(names, est, cov, confidence_level)
    result.update(
        {
            "log_likelihood": float(fitted.llf),
            "log_likelihood_null": float(fitted.llnull),
            "lr_statistic": float(fitted.llr),
            "lr_p_value": float(fitted.llr_pvalue),
            "pseudo_r_squared": float(fitted.prsquared),
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
            "n_obs": int(fitted.nobs),
            "df_model": int(fitted.df_model),
            "df_resid": int(fitted.df_resid),
            "converged": bool(fitted.mle_retvals["converged"]),
            "pred_table": _pred_table_by_code(fitted.pred_table(), codes),
        }
    )
    if with_predict:
        probs = np.asarray(fitted.predict())
        result["predict"] = {
            str(code): probs[:, j].tolist() for j, code in enumerate(codes)
        }
    if x_scales:
        result = _unscale(result, x_scales)
    return result


def run_polr_r(
    df: pl.DataFrame,
    cov_type: str,
    *,
    groups: list | None = None,
    confidence_level: float = 0.95,
    x_scales: dict[str, float] | None = None,
    link: str = "logit",
) -> dict:
    """`run_polr_crosscheck.R`（`MASS::polr` + `sandwich`）で推定する。

    Args:
        df: 列 `y`（コード）と説明変数の列だけを持つデータ（全列が説明変数になる）。
        cov_type: `classical`・`opg`・`hc0`・`hc1`・`cluster`。
        groups: `cov_type="cluster"` のときのクラスターの値。
        confidence_level: 信頼区間の水準。
        x_scales: 列の尺度を戻して推定するときの倍率（モジュール docstring 参照）。
        link: `"logit"`または`"probit"`（`polr`の`method`の`"logistic"`・`"probit"`）。

    Returns:
        本実装の公開APIの名前の辞書（`predict_head`・`predict_sum`・
        `predict_new_data`・`new_x`、限界効果の `margeff`（marginaleffects。
        `{at: {変数: {コード: 行}}}`）と `margeff_erer`（erer::ocME の平均点。
        `{変数: {コード: {effect, std_error}}}`、classical で説明変数が2つ以上の
        ときだけで、それ以外は None）と、再fitの記録を含む）。

    Raises:
        RuntimeError: Rscript が非ゼロ終了した場合。
    """
    data = _scaled_back(df, x_scales)
    args: list[str] = [f"--link={_check_link(link)}"]
    if cov_type == "cluster":
        data = data.with_columns(pl.Series("cluster_group", groups))
        args.append("cluster_group")
    if confidence_level != 0.95:
        args.append(f"--confidence-level={confidence_level}")
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "data.csv"
        data.write_csv(csv_path)
        cmd = ["Rscript", str(_R_SCRIPT), str(csv_path), cov_type, *args]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({' '.join(cmd)}):\n{proc.stderr}")
    raw = json.loads(proc.stdout)
    result = {
        key: raw[key]
        for key in (
            "params",
            "std_errors",
            "test_stats",
            "p_values",
            "cov_params",
        )
    }
    result["conf_int"] = {
        name: [raw["conf_low"][name], raw["conf_high"][name]]
        for name in raw["params"]
    }
    for key in (
        "log_likelihood",
        "log_likelihood_null",
        "lr_statistic",
        "lr_p_value",
        "pseudo_r_squared",
        "aic",
        "bic",
        "n_obs",
        "converged",
        "refit_count",
        "refit_max_rel_change",
        "pred_table",
        "predict_head",
        "predict_sum",
        "predict_new_data",
        "new_x",
        "margeff",
        "margeff_erer",
    ):
        result[key] = raw[key]
    if x_scales:
        result = _unscale(result, x_scales)
        # new_x は尺度を戻したデータの値なので、元の尺度（s 倍）に揃える。
        result["new_x"] = {
            name: [v * x_scales.get(name, 1.0) for v in values]
            for name, values in raw["new_x"].items()
        }
    return result


def polr_reference_settings() -> dict:
    """`run_polr_crosscheck.R` の `polr_settings`（`--settings`）を返す。"""
    cmd = ["Rscript", str(_R_SCRIPT), "--settings"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({' '.join(cmd)}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def polr_reference_versions() -> dict[str, str]:
    """R と `run_polr_crosscheck.R` が使うパッケージの版を `_meta` のキー名で返す。"""
    pkgs = ", ".join(f'"{p}"' for p in _POLR_R_PACKAGES)
    expr = (
        "library(jsonlite); "
        f"p <- c({pkgs}); "
        "v <- setNames(lapply(p, function(x) as.character(packageVersion(x))), "
        'paste0(p, "_version")); '
        'v$r_version <- paste(R.version$major, R.version$minor, sep = "."); '
        "cat(toJSON(v, auto_unbox = TRUE))"
    )
    proc = subprocess.run(
        ["Rscript", "-e", expr], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed:\n{proc.stderr}")
    return json.loads(proc.stdout)
