"""statsmodelsでRESET検定（`linear_reset`）のベンチマーク値を生成する。

`OLSResults.reset_test()`の主リファレンス。F版は`linear_reset(test_type="fitted",
use_f=True)`（当てはめ値の冪を足したモデルのF検定。自由度は足した列の本数で数える。足した列が
元の列に従属しない通常のケースでは、本実装のランク基準の自由度と一致する）。LM版は
statsmodelsに無いため、`LM = n * (SSR_r - SSR_u) / SSR_r`を、元のモデルと当てはめ値の冪を足した
モデルの残差二乗和から独立に計算する（`SSR_u`はstatsmodelsの`OLS`）。

使用例（リポジトリルートから）:
    python -m benchmark.linear.references.statsmodels_reset_ref \\
        --dataset-source synthetic --dataset baseline --powers 2 3
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import linear_reset

from benchmark.common import build_formula, load_frozen_dataset
from benchmark.common.load_wooldridge import load as load_wooldridge


def run_reset(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    powers: tuple[int, ...] = (2, 3),
    include_intercept: bool = True,
) -> dict:
    """OLSの結果に対する`linear_reset`（F版）と、独立に計算したLM版を返す。

    Args:
        dataset_source: `"synthetic"`または`"wooldridge"`。
        dataset: データセット名。
        formula: 回帰式。`synthetic`でNoneなら`y ~ x1 + ...`を自動生成する。
        powers: 足す当てはめ値の冪。
        include_intercept: Falseなら切片なしのモデルで検定する。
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
    f_result = linear_reset(
        model, power=list(powers), test_type="fitted", use_f=True
    )

    # LM版: n * (SSR_r - SSR_u) / SSR_r（statsmodelsに無いので独立に計算）。
    n = int(model.nobs)
    exog = np.asarray(model.model.exog)
    fitted = np.asarray(model.fittedvalues)
    aug = np.column_stack([exog] + [fitted**p for p in powers])
    ssr_r = float(model.ssr)
    ssr_u = float(sm.OLS(np.asarray(model.model.endog), aug).fit().ssr)
    lm = n * (ssr_r - ssr_u) / ssr_r
    q = len(powers)

    return {
        "f": float(f_result.fvalue),
        "f_p_value": float(f_result.pvalue),
        "lm": float(lm),
        "lm_p_value": float(stats.chi2.sf(lm, q)),
        "df": q,
        "f_df_denom": n - exog.shape[1] - q,
        "n_obs": n,
        "_meta": {
            "reference": "statsmodels",
            "function": "statsmodels.stats.diagnostic.linear_reset",
            "lm": "n * (SSR_r - SSR_u) / SSR_r computed from statsmodels OLS",
            "statsmodels_version": statsmodels.__version__,
            "generated_at": datetime.now(UTC).isoformat(),
            "formula": formula,
            "powers": list(powers),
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
    parser.add_argument("--powers", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--no-intercept", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_reset(
                args.dataset_source,
                args.dataset,
                args.formula,
                powers=tuple(args.powers),
                include_intercept=not args.no_intercept,
            ),
            indent=2,
        )
    )
