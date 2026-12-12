"""statsmodelsでJarque-Bera検定（`jarque_bera`）のベンチマーク値を生成する。

`OLSResults.jarque_bera_test()`の主リファレンス。`statsmodels.stats.stattools.jarque_bera`は
残差を平均で中心化して歪度・尖度（尖度は超過でなく`K`が3の定義）を求め、
`JB = n / 6 * (S^2 + (K - 3)^2 / 4)`、p値は`chi2(2)`の上側確率。回帰係数の数による補正は
しない（本実装と同じ）。

使用例（リポジトリルートから）:
    python -m benchmark.linear.references.statsmodels_jarque_bera_ref \\
        --dataset-source synthetic --dataset baseline
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import jarque_bera

from benchmark.common import build_formula, load_frozen_dataset
from benchmark.common.load_wooldridge import load as load_wooldridge


def run_jarque_bera(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    include_intercept: bool = True,
) -> dict:
    """OLSの残差に対する`jarque_bera`の結果を返す。

    Args:
        dataset_source: `"synthetic"`または`"wooldridge"`。
        dataset: データセット名。
        formula: 回帰式。`synthetic`でNoneなら`y ~ x1 + ...`を自動生成する。
        include_intercept: Falseなら切片なしのモデルの残差を使う。
    """
    if dataset_source == "synthetic":
        df, _ = load_frozen_dataset("synthetic", dataset)
        if formula is None:
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            formula = build_formula("y", x_cols)
    elif dataset_source == "wooldridge":
        df = load_wooldridge(dataset)
        if formula is None:
            raise ValueError("wooldridgeデータセットの場合はformulaが必須です")
    else:
        raise ValueError(f"unknown dataset_source: {dataset_source!r}")

    fit_formula = formula if include_intercept else f"{formula} - 1"
    model = smf.ols(formula=fit_formula, data=df.to_pandas()).fit()
    jb, jb_p, skew, kurtosis = jarque_bera(model.resid)

    return {
        "jb": float(jb),
        "p_value": float(jb_p),
        "skewness": float(skew),
        "kurtosis": float(kurtosis),
        "n_obs": int(model.nobs),
        "_meta": {
            "reference": "statsmodels",
            "function": "statsmodels.stats.stattools.jarque_bera",
            "statsmodels_version": statsmodels.__version__,
            "generated_at": datetime.now(UTC).isoformat(),
            "formula": formula,
            "include_intercept": include_intercept,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-source", choices=["synthetic", "wooldridge"], required=True
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--formula", default=None)
    parser.add_argument("--no-intercept", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_jarque_bera(
                args.dataset_source,
                args.dataset,
                args.formula,
                include_intercept=not args.no_intercept,
            ),
            indent=2,
        )
    )
