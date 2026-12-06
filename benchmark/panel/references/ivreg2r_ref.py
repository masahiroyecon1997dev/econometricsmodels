"""FE-2SLS（`FEIV`）のDriscoll-Kraayの弱操作変数診断の独立クロスチェック: R `ivreg2r`。

`ivreg2r`は固定効果の吸収を持たないので、`dummy_2sls_ref.dummy_matrix`のダミー変数（1つ目の効果は
全水準、2つ目以降は最初の水準を落とす）を外生変数に入れた2SLSとして渡す（Frisch-Waugh-Lovell）。
比べる量は`kleibergen_paap()`のrk LM（統計量・自由度・p値）とrk Wald Fで、`ivreg2r`は有効Fを
出さない。式・バンド幅の対応・数値の列の要件は`run_ivreg2r_dk.R`のヘッダ。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from benchmark.common import hac_auto_lag
from benchmark.common.reference.r import run_r
from benchmark.panel.fe_iv_cases import Case
from benchmark.panel.references.dummy_2sls_ref import dummy_matrix

_R_SCRIPT = Path(__file__).resolve().parent / "run_ivreg2r_dk.R"


def dk_bandwidth(case: Case, df: pd.DataFrame) -> int:
    """本実装のDKバンド幅（明示値、`None`なら既定式`floor(4 (T/100)^(2/9))`）。"""
    if case.cov.dk_bandwidth is not None:
        return case.cov.dk_bandwidth
    return hac_auto_lag(df["time"].nunique())


def run_ivreg2r_dk(case: Case) -> dict:
    """ケースのDKのrk LM・rk Wald Fを`ivreg2r`で求める。

    Args:
        case: ケース（`cov_type="dk"`）。バンド幅は`dk_bandwidth`で決め、`ivreg2r`には`+ 1`で渡す。

    Returns:
        `rk_lm_statistic`・`rk_lm_df`・`rk_lm_p_value`・`rk_wald_f`。
    """
    df = pd.read_csv(case.csv_path)
    dummies = dummy_matrix(df, case.effects)
    dummies.columns = [f"fe_dummy_{i}" for i in range(dummies.shape[1])]
    exog = " + ".join([*case.x_exog, *dummies.columns])
    formula = (
        f"y ~ {exog} - 1 | {' + '.join(case.x_endog)}"
        f" | {' + '.join(case.instruments)}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.csv"
        pd.concat([df, dummies], axis=1).to_csv(path, index=False)
        return run_r(
            _R_SCRIPT,
            path,
            formula,
            "dk",
            extra_args=[str(dk_bandwidth(case, df) + 1)],
        )
