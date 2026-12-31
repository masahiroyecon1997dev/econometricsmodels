"""statsmodelsでDurbin-Watson統計量（`durbin_watson`）のベンチマーク値を生成する。

`OLSResults.durbin_watson_test()`の主リファレンス。statsmodelsは統計量だけを返し、
p値は無い（p値はR `lmtest::dwtest`と独立なnumpy/scipyの計算で照合する）。
行の並びが時間順であることを前提にする（時間列があれば昇順に並べてから推定する）。

使用例（リポジトリルートから）:
    python -m benchmark.linear.references.statsmodels_durbin_watson_ref \\
        --dataset-source synthetic --dataset autocorrelated
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson

from benchmark.common import build_formula, load_frozen_dataset
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.linear.references.statsmodels_breusch_godfrey_ref import (
    _quoted,
)


def run_durbin_watson(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    time_column: str | None = None,
    include_intercept: bool = True,
) -> dict:
    """OLS残差に対する`durbin_watson`の統計量を返す。

    Args:
        dataset_source: `"synthetic"`または`"wooldridge"`。
        dataset: データセット名。
        formula: 回帰式。`synthetic`でNoneなら`y ~ x1 + ...`を自動生成する。
        time_column: 指定すればその列の昇順に並べてから推定する。
        include_intercept: Falseなら切片なしのモデル。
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
    if time_column is not None:
        df = df.sort(time_column)

    quoted = _quoted(formula) + ("" if include_intercept else " - 1")
    model = smf.ols(formula=quoted, data=df.to_pandas()).fit()
    return {
        "n_obs": int(model.nobs),
        "statistic": float(durbin_watson(model.resid)),
        "_meta": {
            "reference": "statsmodels",
            "function": "statsmodels.stats.stattools.durbin_watson",
            "statsmodels_version": statsmodels.__version__,
            "generated_at": datetime.now(UTC).isoformat(),
            "formula": formula,
            "include_intercept": include_intercept,
            "time_column": time_column,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-source", choices=["synthetic", "wooldridge"], required=True
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--formula", default=None)
    parser.add_argument("--time-column", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run_durbin_watson(
                args.dataset_source,
                args.dataset,
                args.formula,
                args.time_column,
            ),
            indent=2,
        )
    )
