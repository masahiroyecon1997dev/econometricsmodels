"""重み付き2SLS（`IVOptions.weight`）のリファレンス値のフィクスチャ（tests/fixtures/
benchmarks/iv_weighted_crosscheck.json）を生成するスクリプト。

重み付き2SLSは、`y`・外生変数（切片を含む）・内生変数・操作変数に`sqrt(重み)`を掛けた
データへの通常の2SLSと同じで、analytic weight（誤差分散が重みに反比例）として扱う
（`docs/spec/wls-spec.md`と同じ）。重みを直接受け取る2つの実装の値を固定する。

- **linearmodels `IV2SLS(weights=...)`**（主リファレンス）: 係数・標準誤差・共分散行列・
  t値・p値・信頼区間・R²・調整済みR²・全体F・自由度、Sargan・Wooldridgeの過剰識別検定（hc0）・
  Wu-Hausman（classical、Wooldridgeの回帰ベース検定はhc0）・第一段階の部分F・
  Cragg-Donald・Kleibergen-Paapのrk LM（robustはhc0に対応）とrk Wald F（robustはhc1に対応）。
- **R `ivreg2r::ivreg2(weights=)`**（独立実装）: 係数・標準誤差・R²・過剰識別検定
  （classicalはSargan、それ以外はHansen J）・Cragg-Donald Wald F・識別不足の検定
  （classicalはAnderson LM、robust・cluster・HACはKleibergen-Paap rk LM）。

## 設定（`CASES`）

`cov_type`はclassical・hc0・hc1・cluster（重みがクラスター内で変動する場合と、クラスターで
一定の場合）・hac（Bartlett、ラグ3）。切片なし（`include_intercept=False`）はclassical・hc0・hc1。

## データセット

- `wide`: 重みが`exp(N(0,1))`で広い範囲に散らばる（n=300）。
- `integer`: 重みが1〜39の整数（群の大きさ、n=300）。
- `grouped`: 集計データ。群ごとの平均を、群の大きさを重みにして回帰する動機の
  ケース（60群。操作変数は群の水準で決まり、微小な個票の誤差は群の平均で薄まる）。

内生変数1個（過剰識別の自由度2）と2個（自由度2）の2通りで、外生変数は`x1`・`x2`。
データはJSONに列として埋め込む（テストはCSVを読まずに再現できる）。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_weighted_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from linearmodels.iv import IV2SLS

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.iv.references.ivreg2r_weighted_ref import run_ivreg2r_weighted

X_EXOG = ["x1", "x2"]
SPECS = {
    "one_endog": {
        "x_endog": ["q1"],
        "instruments": ["z1", "z2", "z3"],
    },
    "two_endog": {
        "x_endog": ["q1", "q2"],
        "instruments": ["z1", "z2", "z3", "z4"],
    },
}
_COLUMNS = [
    "y",
    "x1",
    "x2",
    "q1",
    "q2",
    "z1",
    "z2",
    "z3",
    "z4",
    "w",
    "g",
    "t",
    "w_g",
]
HAC_LAGS = 3


def _micro(rng: np.random.Generator, n: int) -> pl.DataFrame:
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    z = rng.normal(size=(n, 4))
    u = rng.normal(size=n) * (0.5 + np.abs(x1))  # 不均一分散
    q1 = (
        0.7 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * x1 + 0.5 * u + rng.normal(size=n)
    )
    q2 = (
        0.6 * z[:, 2] + 0.5 * z[:, 3] - 0.2 * x2 + 0.4 * u + rng.normal(size=n)
    )
    y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + 0.4 * q2 + u
    return pl.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "q1": q1,
            "q2": q2,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "z4": z[:, 3],
        }
    )


def _with_group_columns(
    df: pl.DataFrame, rng: np.random.Generator, n_clusters: int
) -> pl.DataFrame:
    """クラスター`g`・時間`t`・クラスターで一定の重み`w_g`を足す。"""
    n = df.height
    g = np.arange(n) % n_clusters
    group_weight = np.exp(rng.normal(size=n_clusters))
    return df.with_columns(
        pl.Series("g", g),
        pl.Series("t", np.arange(n)),
        pl.Series("w_g", group_weight[g]),
    )


def _wide() -> pl.DataFrame:
    rng = np.random.default_rng(521)
    df = _micro(rng, 300)
    df = df.with_columns(pl.Series("w", np.exp(rng.normal(size=300))))
    return _with_group_columns(df, rng, 10)


def _integer() -> pl.DataFrame:
    rng = np.random.default_rng(522)
    df = _micro(rng, 300)
    df = df.with_columns(
        pl.Series("w", rng.integers(1, 40, 300).astype(float))
    )
    return _with_group_columns(df, rng, 10)


def _grouped() -> pl.DataFrame:
    """60群の集計データ。操作変数と外生変数の一部は群の水準で決まる。"""
    rng = np.random.default_rng(523)
    n_groups = 60
    sizes = rng.integers(20, 200, n_groups)
    rows = []
    for size in sizes:
        z = rng.normal(size=4)  # 群の水準の操作変数
        x1_level, x2_level = rng.normal(), rng.normal()
        group_u = rng.normal() * 0.5
        x1 = x1_level + rng.normal(size=size)
        x2 = x2_level + rng.normal(size=size)
        u = group_u + rng.normal(size=size) * (0.5 + np.abs(x1) * 0.3)
        q1 = (
            0.9 * z[0]
            + 0.6 * z[1]
            + 0.3 * x1
            + 0.5 * u
            + rng.normal(size=size)
        )
        q2 = (
            0.8 * z[2]
            + 0.6 * z[3]
            - 0.2 * x2
            + 0.4 * u
            + rng.normal(size=size)
        )
        y = 1 + 0.5 * x1 - 0.3 * x2 + 0.8 * q1 + 0.4 * q2 + u
        rows.append(
            [
                y.mean(),
                x1.mean(),
                x2.mean(),
                q1.mean(),
                q2.mean(),
                *z,
                float(size),
            ]
        )
    df = pl.DataFrame(
        rows,
        schema=[c for c in _COLUMNS if c not in ("g", "t", "w_g")],
        orient="row",
    )
    return _with_group_columns(df, rng, 6)


DATASETS = {"wide": _wide, "integer": _integer, "grouped": _grouped}


# 設定ごとの本パッケージのオプション（`options`）、linearmodelsの`cov_type`・`debiased`（`lm`）、
# ivreg2rの設定名（`r`）。`r_se`は、ivreg2rの標準誤差が本パッケージの`cov_type`と同じ有限標本補正の
# ときだけ真（`small=TRUE`のrobustはhc1、classical・cluster・HACは同じ）。`overid`・`kp`は
# 過剰識別検定と識別不足の検定をivreg2rと比べるか（Wooldridgeの検定`wooldridge`はhc0のみ）。
CASES: dict[str, dict] = {
    "classical": {
        "options": {"cov_type": "classical"},
        "lm": ("unadjusted", True),
        "r": "classical",
        "r_se": True,
    },
    "hc0": {
        "options": {"cov_type": "hc0"},
        "lm": ("robust", False),
        "r": "robust",
        "r_se": False,
        "wooldridge": True,
    },
    "hc1": {
        "options": {"cov_type": "hc1"},
        "lm": ("robust", True),
        "r": "robust",
        "r_se": True,
    },
    "cluster": {
        "options": {"cov_type": "cluster", "cluster": "g"},
        "lm": ("clustered", True),
        "r": "cluster",
        "r_se": True,
    },
    "cluster_constant_weight": {
        "options": {"cov_type": "cluster", "cluster": "g"},
        "weight": "w_g",
        "lm": ("clustered", True),
        "r": "cluster_constant_weight",
        "r_se": True,
    },
    "hac": {
        "options": {
            "cov_type": "hac",
            "hac_time": "t",
            "hac_bandwidth": HAC_LAGS,
        },
        "lm": ("kernel", False),
        "r": "hac",
        "r_se": True,
    },
    "classical_no_intercept": {
        "options": {"cov_type": "classical", "include_intercept": False},
        "lm": ("unadjusted", True),
        "r": "classical_no_intercept",
        "r_se": True,
    },
    "hc0_no_intercept": {
        "options": {"cov_type": "hc0", "include_intercept": False},
        "lm": ("robust", False),
        "r": "robust_no_intercept",
        "r_se": False,
        "wooldridge": True,
    },
    "hc1_no_intercept": {
        "options": {"cov_type": "hc1", "include_intercept": False},
        "lm": ("robust", True),
        "r": "robust_no_intercept",
        "r_se": True,
    },
}

# ivreg2rの設定（`run_ivreg2r_weighted.R`のヘッダ参照）。
R_CONFIGS: dict[str, dict] = {
    "classical": {"weight": "w", "vcov": "classical"},
    "robust": {"weight": "w", "vcov": "robust"},
    "cluster": {"weight": "w", "vcov": "cluster", "cluster": "g"},
    "cluster_constant_weight": {
        "weight": "w_g",
        "vcov": "cluster",
        "cluster": "g",
    },
    "hac": {"weight": "w", "vcov": "HAC", "bw": HAC_LAGS + 1, "tvar": "t"},
    "classical_no_intercept": {
        "weight": "w",
        "vcov": "classical",
        "noconstant": True,
    },
    "robust_no_intercept": {
        "weight": "w",
        "vcov": "robust",
        "noconstant": True,
    },
}


def _linearmodels_case(df: pl.DataFrame, spec: dict, case: dict) -> dict:
    """1つの設定のlinearmodelsの値。

    t値・p値・信頼区間・全体Fは、linearmodelsの係数と標準誤差から本パッケージと同じ規則
    （t分布・F分布、自由度は`df_resid`、クラスターは`G - 1`）で計算し直す
    （`debiased`によらず、linearmodelsの`pvalues`は正規分布のため。
    `benchmark/iv/references/linearmodels_ref.py`の`run`と同じ）。
    """
    from scipy import stats

    pdf = df.to_pandas()
    options = case["options"]
    include_intercept = options.get("include_intercept", True)
    weight = case.get("weight", "w")
    lm_cov_type, debiased = case["lm"]
    exog = pdf[X_EXOG]
    if include_intercept:
        exog = exog.assign(const=1.0)
    cov_config: dict = {"debiased": debiased}
    if lm_cov_type == "clustered":
        cov_config["clusters"] = pdf[options["cluster"]]
    if lm_cov_type == "kernel":
        cov_config["kernel"] = "bartlett"
        cov_config["bandwidth"] = options["hac_bandwidth"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = IV2SLS(
            pdf["y"],
            exog,
            pdf[spec["x_endog"]],
            pdf[spec["instruments"]],
            weights=pdf[weight],
        ).fit(cov_type=lm_cov_type, **cov_config)

    # 本パッケージの係数の並び（`const`・`x_exog`・`x_endog`）に揃える。
    order = (["const"] if include_intercept else []) + X_EXOG + spec["x_endog"]
    params = {k: float(res.params[k]) for k in order}
    std_errors = {k: float(res.std_errors[k]) for k in order}
    df_resid = int(res.df_resid)
    df_inference = (
        int(pdf[options["cluster"]].nunique()) - 1
        if lm_cov_type == "clustered"
        else df_resid
    )
    t_crit = float(stats.t.ppf(0.975, df_inference))
    test_stats = {k: params[k] / std_errors[k] for k in params}
    q = len(params) - (1 if include_intercept else 0)
    raw_f = float(res.f_statistic.stat)
    f_statistic = raw_f if debiased else raw_f / q
    out = {
        "params": params,
        "std_errors": std_errors,
        "cov_params": {
            r: {c: float(res.cov.loc[r, c]) for c in order} for r in order
        },
        "test_stats": test_stats,
        "p_values": {
            k: float(2 * stats.t.sf(abs(v), df_inference))
            for k, v in test_stats.items()
        },
        "conf_int": {
            k: [
                params[k] - t_crit * std_errors[k],
                params[k] + t_crit * std_errors[k],
            ]
            for k in params
        },
        "r_squared": float(res.rsquared),
        "adj_r_squared": float(res.rsquared_adj),
        "f_statistic": f_statistic,
        "f_p_value": float(stats.f.sf(f_statistic, q, df_inference)),
        "df_resid": df_resid,
    }
    # 弱操作変数の診断（linearmodelsの`first_stage`）。rk LMはrobustがhc0、rk Wald Fはrobustがhc1に
    # 対応する（`debiased`で自由度の補正が変わる）。Cragg-Donaldの統計量は`cov_type`に依らない。
    first_stage = res.first_stage
    out["kp_lm"] = float(first_stage.kleibergen_paap.stat)
    out["kp_f"] = float(first_stage.kleibergen_paap_f)
    out["cd_f"] = float(first_stage.cragg_donald_f)
    if lm_cov_type == "unadjusted":
        partial_f = res.first_stage.diagnostics["f.stat"]
        out["sargan"] = float(res.sargan.stat)
        out["wu_hausman_f"] = float(res.wu_hausman().stat)
        out["partial_f"] = {e: float(partial_f[e]) for e in spec["x_endog"]}
    if case.get("wooldridge"):
        out["wooldridge_overid"] = float(res.wooldridge_overid.stat)
        out["wooldridge_regression"] = float(res.wooldridge_regression.stat)
    return out


def build_fixtures() -> dict:
    cases: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, make in DATASETS.items():
            df = make()
            csv_path = Path(tmp) / f"{name}.csv"
            df.write_csv(csv_path)
            case = {
                "data": {c: df[c].to_list() for c in _COLUMNS},
                "specs": {},
            }
            for spec_name, spec in SPECS.items():
                r_results = run_ivreg2r_weighted(
                    csv_path,
                    "y",
                    X_EXOG,
                    spec["x_endog"],
                    spec["instruments"],
                    R_CONFIGS,
                )
                case["specs"][spec_name] = {
                    **spec,
                    "cases": {
                        name: {
                            **{k: v for k, v in c.items() if k != "lm"},
                            "linearmodels": _linearmodels_case(df, spec, c),
                            "ivreg2r": r_results[c["r"]],
                        }
                        for name, c in CASES.items()
                    },
                }
            cases[name] = case
    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    ivreg2r_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("ivreg2r")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    import linearmodels

    return {
        "cases": cases,
        "_meta": {
            "method": "iv_weighted",
            "purpose": (
                "重み付き2SLS（analytic weight）のlinearmodels（主）と"
                "R ivreg2r（独立実装）による値"
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "r_version": r_version,
            "ivreg2r_version": ivreg2r_version,
            "linearmodels_version": linearmodels.__version__,
            "note": (
                "x_exog=[x1, x2]（切片は設定による）。linearmodelsは重みを平均1に"
                "正規化するが、係数・標準誤差・検定統計量は重みの尺度に依らない。"
                "classical・hc1・clusterはdebiased=True、hc0・hacはdebiased=False"
                "（本実装の有限標本補正に合わせる）。HACはBartlett、ラグ3"
                "（linearmodelsのbandwidth=3、ivreg2rのbw=4）。ivreg2rの標準誤差は"
                "small=TRUE（HACだけ補正なし）。Wooldridgeの検定はhc0。"
                "t値・p値・信頼区間・全体Fはlinearmodelsの係数・標準誤差から"
                "本実装と同じ規則で計算し直した値。"
            ),
        },
    }


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_weighted_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_weighted_cov_crosscheck.json",
        cov_purpose=(
            "linearmodels IV2SLS(weights=)による、重み付き2SLSの係数の分散共分散行列"
            "（設定ごと）。標準誤差のフィクスチャiv_weighted_crosscheck.jsonと同じケース。"
        ),
    )
