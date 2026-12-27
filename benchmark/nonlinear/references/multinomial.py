"""MultinomialLogit の参照実装アダプタ（statsmodels `MNLogit` と R `nnet::multinom`）。

どちらも本実装の公開APIと照合する形の辞書を返す。パラメータの名前は`"<コード>:<列>"`
（切片は`"<コード>:const"`）で、基準以外のコードの昇順を外側に並べる。限界効果の名前は
`"<列>[<コード>]"`（基準カテゴリを含む）。

statsmodels の扱い:

- 基準カテゴリは常に最小のコードなので、`base_category`を指定するときは、そのコードが最小に
  なるように`y`を番号に振り直して推定し、結果を元のコードに戻す。
- `llnull`は切片だけのモデルを数値最適化した値で、閉形式`Σ n_j ln(n_j / n)`と約`8e-8`ずれる。
  帰無対数尤度と、そこから作るLR検定・McFaddenの疑似決定係数は閉形式で作る。
- `hc1`はHC0と同じ値を返し、`opg`は実装が無いので、この2つはRが主リファレンス。
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from benchmark.nonlinear.constants import MARGEFF_AT

_R_SCRIPT = Path(__file__).resolve().parent / "run_multinom_crosscheck.R"
_R_PACKAGES = ("nnet", "sandwich", "marginaleffects", "jsonlite")

# `newton`の収束許容。既定（1e-8）より締めて、参照値の残差を本実装との比較の許容より
# 十分小さくする。
_NEWTON_TOL = 1e-12


def run_statsmodels_multinomial(
    df: pl.DataFrame,
    x_cols: list[str],
    cov_type: str,
    *,
    groups: list | None = None,
    confidence_level: float = 0.95,
    base_category: int | None = None,
    include_intercept: bool = True,
    method: str = "newton",
    with_predict: bool = False,
) -> dict:
    """statsmodels `MNLogit`で推定し、本実装の公開APIの名前の辞書を返す。

    Args:
        df: 列`y`（コード）と`x_cols`を持つデータ。
        x_cols: 説明変数の列名（順序を保つ）。
        cov_type: `classical`・`hc0`・`cluster`。
        groups: `cov_type="cluster"`のときのクラスターの値。
        confidence_level: 信頼区間の水準。
        base_category: 基準カテゴリのコード（`None`は最小のコード）。
        include_intercept: 切片を足すか。
        method: statsmodelsの最適化の手法。
        with_predict: 予測確率（`predict_head`・`predict_sum`・`predict_new_data`・`new_x`）も
            返すか。
    """
    import statsmodels.api as sm
    from scipy.stats import chi2, norm

    y = df["y"].to_numpy()
    codes = np.unique(y)
    base = codes[0] if base_category is None else base_category
    equations = [c for c in codes if c != base]
    # 番号の順は（基準, 基準以外の昇順）。
    order = [base, *equations]
    labels = np.array([order.index(v) for v in y])
    design = np.column_stack([df[c].to_numpy() for c in x_cols])
    names = list(x_cols)
    if include_intercept:
        design = np.column_stack([np.ones(df.height), design])
        names = ["const", *names]

    fit_kwargs: dict = {
        "disp": 0,
        "method": method,
        "maxiter": 200,
        "cov_type": {"classical": "nonrobust", "hc0": "HC0"}.get(
            cov_type, cov_type
        ),
    }
    if method == "newton":
        fit_kwargs["tol"] = _NEWTON_TOL
    if cov_type == "cluster":
        fit_kwargs["cov_kwds"] = {"groups": np.asarray(groups)}
    res = sm.MNLogit(labels, design).fit(**fit_kwargs)

    alpha = 1.0 - confidence_level
    keys = [f"{code}:{name}" for code in equations for name in names]

    def flat(values: np.ndarray) -> dict[str, float]:
        # statsmodelsの行列は（列, 方程式）なので、方程式を外側に並べ直す。
        return dict(zip(keys, np.asarray(values).T.ravel().tolist()))

    # `conf_int`の形は（方程式, 列, 2）。
    interval = np.asarray(res.conf_int(alpha=alpha)).reshape(-1, 2)
    cov = np.asarray(res.cov_params())
    result: dict = {
        "params": flat(res.params),
        "std_errors": flat(res.bse),
        "test_stats": flat(res.tvalues),
        "p_values": flat(res.pvalues),
        "conf_int": dict(zip(keys, interval.tolist())),
        "cov_params": {
            row: dict(zip(keys, values))
            for row, values in zip(keys, cov.tolist())
        },
        "margeff": {},
    }

    z_crit = norm.ppf(1.0 - alpha / 2.0)
    for at in MARGEFF_AT:
        margeff = res.get_margeff(at=at, method="dydx")
        effect, se = margeff.margeff, margeff.margeff_se
        rows = {}
        for i, name in enumerate(x_cols):
            for code in codes:
                j = order.index(code)
                stat = effect[i, j] / se[i, j]
                rows[f"{name}[{code}]"] = {
                    "effect": float(effect[i, j]),
                    "std_error": float(se[i, j]),
                    "test_stat": float(stat),
                    "p_value": float(2.0 * norm.sf(abs(stat))),
                    "conf_lower": float(effect[i, j] - z_crit * se[i, j]),
                    "conf_upper": float(effect[i, j] + z_crit * se[i, j]),
                }
        result["margeff"][at] = rows

    counts = np.array([np.sum(y == c) for c in codes])
    llnull = float(np.sum(counts * np.log(counts / counts.sum())))
    llf = float(res.llf)
    lr = 2.0 * (llf - llnull)
    result |= {
        "log_likelihood": llf,
        "log_likelihood_null": llnull,
        "lr_statistic": lr,
        "lr_p_value": float(chi2.sf(lr, res.df_model)),
        "pseudo_r_squared": 1.0 - llf / llnull,
        "aic": float(res.aic),
        "bic": float(res.bic),
        "n_obs": int(res.nobs),
        "df_model": int(res.df_model),
        "df_resid": int(res.df_resid),
        "converged": bool(res.mle_retvals["converged"]),
        "n_iter": res.mle_retvals.get("iterations"),
    }

    # 的中表は、番号の順の表を、コードの昇順に並べ直す。
    table = np.asarray(res.pred_table())
    result["pred_table"] = [
        {"actual": int(actual)}
        | {
            f"predicted_{code}": float(
                table[order.index(actual), order.index(code)]
            )
            for code in codes
        }
        for actual in codes
    ]
    if with_predict:
        x = design[:, int(include_intercept) :]
        means, sds = x.mean(axis=0), x.std(axis=0, ddof=1)
        new_x = np.vstack([means - sds, means, means + sds])
        new_design = (
            np.column_stack([np.ones(3), new_x])
            if include_intercept
            else new_x
        )

        def by_code(probabilities: np.ndarray) -> dict[str, list[float]]:
            return {
                str(code): probabilities[:, order.index(code)].tolist()
                for code in codes
            }

        fitted = res.predict()
        result["predict_head"] = by_code(fitted[:10])
        result["predict_sum"] = {
            str(code): float(fitted[:, order.index(code)].sum())
            for code in codes
        }
        result["predict_new_data"] = by_code(res.predict(new_design))
        result["new_x"] = dict(zip(x_cols, new_x.T.tolist()))
    return result


def run_multinom_r(
    df: pl.DataFrame,
    cov_type: str,
    *,
    groups: list | None = None,
    confidence_level: float = 0.95,
    base_category: int | None = None,
    include_intercept: bool = True,
    x_scales: dict[str, float] | None = None,
) -> dict:
    """`run_multinom_crosscheck.R`（`nnet::multinom` + `sandwich`）で推定する。

    Args:
        df: 列`y`（コード）と説明変数の列だけを持つデータ（全列が説明変数になる）。
        cov_type: `classical`・`opg`・`hc0`・`hc1`・`cluster`。
        groups: `cov_type="cluster"`のときのクラスターの値。
        confidence_level: 信頼区間の水準。
        base_category: 基準カテゴリのコード（`None`は最小のコード）。
        include_intercept: 切片を足すか。
        x_scales: 列の尺度を戻して推定するときの倍率（`data`の列は倍率が掛かった値）。
            `nnet`の最適化とHessianは、列の尺度が大きく違うと精度が出ない。係数・共分散・
            標準誤差・信頼区間・限界効果は`diag(1/s)`で元の尺度に戻す（z値・p値・適合度・
            確率は尺度に依らない）。

    Raises:
        RuntimeError: Rscriptが非ゼロ終了した場合。
    """
    scales = x_scales or {}
    data = df.with_columns(pl.col(c) / s for c, s in scales.items())
    args: list[str] = []
    if cov_type == "cluster":
        data = data.with_columns(pl.Series("cluster_group", groups))
        args.append("cluster_group")
    if confidence_level != 0.95:
        args.append(f"--confidence-level={confidence_level}")
    if base_category is not None:
        args.append(f"--base={base_category}")
    if not include_intercept:
        args.append("--no-intercept")
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "data.csv"
        data.write_csv(csv_path)
        cmd = ["Rscript", str(_R_SCRIPT), str(csv_path), cov_type, *args]
        result = json.loads(_run(cmd))
    lower, upper = result.pop("conf_low"), result.pop("conf_high")
    result["conf_int"] = {k: [lower[k], upper[k]] for k in lower}
    return _to_original_scale(result, scales) if scales else result


def _to_original_scale(result: dict, scales: dict[str, float]) -> dict:
    """尺度を戻して推定した結果を、凍結CSVの尺度にする（列`c`の係数は`1/s_c`倍）。"""

    def inverse(key: str) -> float:
        # パラメータは`"<コード>:<列>"`、限界効果は`"<列>[<コード>]"`。
        name = key.split(":", 1)[1] if ":" in key else key.rsplit("[", 1)[0]
        return 1.0 / scales.get(name, 1.0)

    for field in ("params", "std_errors"):
        result[field] = {k: v * inverse(k) for k, v in result[field].items()}
    result["conf_int"] = {
        k: [lo * inverse(k), hi * inverse(k)]
        for k, (lo, hi) in result["conf_int"].items()
    }
    result["cov_params"] = {
        a: {b: v * inverse(a) * inverse(b) for b, v in row.items()}
        for a, row in result["cov_params"].items()
    }
    for rows in result["margeff"].values():
        for key, row in rows.items():
            for field in ("effect", "std_error", "conf_lower", "conf_upper"):
                row[field] *= inverse(key)
    result["new_x"] = {
        c: [v * scales.get(c, 1.0) for v in values]
        for c, values in result["new_x"].items()
    }
    return result


def multinom_reference_settings() -> dict:
    """`run_multinom_crosscheck.R`の`multinom_settings`（`--settings`）を返す。"""
    return json.loads(_run(["Rscript", str(_R_SCRIPT), "--settings"]))


def multinom_reference_versions() -> dict[str, str]:
    """Rと`run_multinom_crosscheck.R`が使うパッケージの版を`_meta`のキー名で返す。"""
    pkgs = ", ".join(f'"{p}"' for p in _R_PACKAGES)
    expr = (
        "library(jsonlite); "
        f"p <- c({pkgs}); "
        "v <- setNames(lapply(p, function(x) as.character(packageVersion(x))), "
        'paste0(p, "_version")); '
        'v$r_version <- paste(R.version$major, R.version$minor, sep = "."); '
        "cat(toJSON(v, auto_unbox = TRUE))"
    )
    return json.loads(_run(["Rscript", "-e", expr]))


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({' '.join(cmd)}):\n{proc.stderr}")
    return proc.stdout
