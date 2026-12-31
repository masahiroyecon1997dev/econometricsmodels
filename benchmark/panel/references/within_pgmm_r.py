"""FE-GMM（`FEIV`）のWindmeijer補正の独立クロスチェック: within変換後のデータにR `plm::pgmm`を当てる。

`FEIV`は固定効果を除いた列に定数項なしの線形GMMを当てるので、除いた後の列`x̃`に対して、階差が`x̃`になる
擬似パネル（先頭の0の行2つと、累積和）を作ると、`pgmm`の階差GMM（`run_pgmm_fe.R`）が同じ推定量になる。
`pgmm`の重みと共分散は擬似パネルの個体でクラスターしたもの（小標本補正なし）なので、擬似個体を
次のように選ぶ:

- `gmm_weight_type="cluster"`（`cov_type="cluster"`）: 擬似個体 = クラスター。
- `gmm_weight_type="robust"`（`cov_type="hc1"`）: 擬似個体 = 観測（クラスターが1観測なので、ロバストの重みと
  HC0の共分散になる）。

固定効果の構造には依らない（`pgmm`が見るのは除いた後の列だけ）。within変換は主リファレンスと同じ
`within_columns`（群の平均・ダミー変数行列への射影。本実装の交互射影・閉形式とは独立）。

本実装の小標本補正（`hc1`は`n/(n − k − n_absorbed)`、`cluster`は`G/(G−1) · (n−1)/(n−K)`）は`pgmm`に無いので、
ここで掛ける。このスカラーは手書きで、`pgmm`が独立に検証するのは係数・重み行列・Windmeijer補正の本体・
Hansen J。Hansen Jは、`robust`重みのとき`(n − n_absorbed)/n`を掛けた本実装の尺度にする。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from benchmark.common.reference.r import run_r
from benchmark.panel.fe_iv_gmm_cases import GmmCase
from benchmark.panel.references.within_gmm_ref import (
    _inference,
    cluster_k,
    within_columns,
)

_R_SCRIPT = Path(__file__).resolve().parent / "run_pgmm_fe.R"


def _pseudo_panel(
    columns: np.ndarray, level: np.ndarray, units: np.ndarray
) -> np.ndarray:
    """`[id, t, 累積和の列..., q]`の行列。`pgmm`の階差が`columns`に戻る（`q`は水準のまま）。"""
    blocks = []
    for unit, code in enumerate(np.unique(units), start=1):
        rows = units == code
        size = int(rows.sum()) + 2
        cumulated = np.zeros((size, columns.shape[1]))
        cumulated[2:] = np.cumsum(columns[rows], axis=0)
        q = np.zeros(size)
        q[2:] = level[rows]
        blocks.append(
            np.column_stack(
                [np.full(size, unit), np.arange(1, size + 1), cumulated, q]
            )
        )
    return np.vstack(blocks)


def read_case_data(gcase: GmmCase) -> pd.DataFrame:
    """ケースのデータを読む。"""
    return pd.read_csv(gcase.base.csv_path)


def run_within_pgmm(df: pd.DataFrame, gcase: GmmCase) -> dict:
    """within変換後のデータへの`pgmm`で、Windmeijer補正済みの係数・共分散・Hansen Jを返す。

    Args:
        df: データ（`entity`・`time`・`y`と、`gcase`の列）。
        gcase: ケース。`(重み, cov_type)`は`("robust", "hc1")`か`("cluster", "cluster")`。

    Returns:
        `params`・`std_errors`・`test_stats`・`p_values`・`conf_int`・`cov_params`・`wald_*`・
        `overid_*`。
    """
    base, spec, cov = gcase.base, gcase.spec, gcase.base.cov
    if (spec.weight, cov.cov_type) not in (
        ("robust", "hc1"),
        ("cluster", "cluster"),
    ):
        raise ValueError(
            f"pgmm cross-check does not cover {spec.key}/{cov.key}"
        )
    n = len(df)
    slopes = [*base.x_exog, *base.x_endog]
    k = len(slopes)
    n_absorbed = sum(df[e].nunique() for e in base.effects) - (
        len(base.effects) - 1
    )

    within = within_columns(df, gcase)
    first, *others = base.instruments
    normal = [*base.x_exog, *others]
    if not normal:
        raise ValueError("pgmm needs a differenced instrument besides q")
    names = ["y", *slopes, *others]
    # Rの式に列名をそのまま使わないように、`y`・`s<i>`（説明変数）・`i<j>`（2本目以降の操作変数）にする。
    r_slopes = [f"s{i}" for i in range(k)]
    r_others = [f"i{j}" for j in range(len(others))]
    r_names = dict(
        zip(names, ["y", *r_slopes, *r_others], strict=True),
    )
    formula = (
        f"y ~ {' + '.join(r_slopes)} | lag(q, 0) | "
        f"{' + '.join(r_names[c] for c in normal)}"
    )

    if spec.weight == "cluster":
        units = pd.factorize(df[gcase.cluster])[0]
    else:
        units = np.arange(n)
    pseudo = _pseudo_panel(
        within[names].to_numpy(), within[first].to_numpy(), units
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pseudo.csv"
        pd.DataFrame(
            pseudo, columns=["id", "t", *(r_names[c] for c in names), "q"]
        ).to_csv(path, index=False, float_format="%.17g")
        raw = run_r(_R_SCRIPT, path, formula, "twosteps")

    if raw["nobs"] != n:
        raise RuntimeError(f"pgmm used {raw['nobs']} observations, not {n}")
    params = pd.Series([raw["params"][s] for s in r_slopes], index=slopes)
    raw_cov = np.array(
        [[raw["cov_params"][a][b] for b in r_slopes] for a in r_slopes]
    )
    if spec.weight == "cluster":
        n_groups = int(df[gcase.cluster].nunique())
        big_k = cluster_k(df, gcase, k, cov.cluster)
        factor = n_groups / (n_groups - 1) * (n - 1) / (n - big_k)
    else:
        factor = n / (n - k - n_absorbed)
    cov_mat = raw_cov * factor

    wald = float(raw["wald_statistic"]) / factor
    result: dict = {
        "params": {name: float(params[name]) for name in slopes},
        **_inference(params, cov_mat, base.confidence_level),
        "cov_params": {
            a: {b: float(cov_mat[i, j]) for j, b in enumerate(slopes)}
            for i, a in enumerate(slopes)
        },
        "wald_statistic": wald,
        "wald_p_value": float(stats.chi2.sf(wald, k)),
        "wald_df_num": k,
    }
    overid = len(base.instruments) - len(base.x_endog)
    if overid > 0:
        stat = float(raw["hansen_j_statistic"])
        if spec.weight == "robust":
            stat *= (n - n_absorbed) / n
        result["overid_statistic"] = stat
        result["overid_p_value"] = float(stats.chi2.sf(stat, overid))
        result["overid_df"] = overid
    else:
        result["overid_statistic"] = None
        result["overid_p_value"] = None
        result["overid_df"] = None
    return result
