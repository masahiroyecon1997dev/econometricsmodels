"""FE-2SLS・FE-GMM（`FEIV`）の独立クロスチェック: R `ivreg2r`。

## Driscoll-Kraayの弱操作変数診断（FE-2SLS）

`ivreg2r`は固定効果の吸収を持たないので、`dummy_2sls_ref.dummy_matrix`のダミー変数（1つ目の効果は
全水準、2つ目以降は最初の水準を落とす）を外生変数に入れた2SLSとして渡す（Frisch-Waugh-Lovell）。
比べる量は`kleibergen_paap()`のrk LM（統計量・自由度・p値）とrk Wald Fで、`ivreg2r`は有効Fを
出さない。式・バンド幅の対応・数値の列の要件は`run_ivreg2r_dk.R`のヘッダ。

## Hansen JとC統計量（FE-GMM）

固定効果を除いた（within変換した）列に、定数項なしの2段階GMMを当てる（`within_gmm_ref.within_columns`）。
`dofminus`に吸収した効果の数を渡すと、`classical`・`robust`重みの`S`が`n/(n − n_absorbed)`倍になり、
本実装の尺度と同じになる（Stataの`xtivreg2, fe`の規則。`cluster`重みは補正しない）。式・C統計量の
組み立ては`run_ivreg2r_gmm.R`のヘッダ。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from benchmark.common import hac_auto_lag
from benchmark.common.reference.r import run_r
from benchmark.panel.dk_kernel_cases import (
    Case as DkKernelCase,
)
from benchmark.panel.dk_kernel_cases import (
    csv_path,
    ivreg2r_bandwidth,
    resolved_bandwidth,
    spec,
)
from benchmark.panel.fe_iv_cases import Case
from benchmark.panel.fe_iv_gmm_cases import CStatCase, GmmCase
from benchmark.panel.references.dummy_2sls_ref import (
    dummy_matrix,
    n_dropped_dummies,
)
from benchmark.panel.references.within_gmm_ref import within_columns

_R_SCRIPT = Path(__file__).resolve().parent / "run_ivreg2r_dk.R"
_R_GMM_SCRIPT = Path(__file__).resolve().parent / "run_ivreg2r_gmm.R"
_R_DK_KERNEL_SCRIPT = (
    Path(__file__).resolve().parent / "run_ivreg2r_dk_kernel.R"
)


def dk_bandwidth(case: Case, df: pd.DataFrame) -> int:
    """本実装のDKバンド幅（明示値、`None`なら既定式`floor(4 (T/100)^(2/9))`）。"""
    if case.cov.dk_bandwidth is not None:
        return case.cov.dk_bandwidth
    return hac_auto_lag(df["time"].nunique())


def run_ivreg2r_dk_kernel(case: DkKernelCase) -> dict:
    """FE-2SLSのDriscoll-Kraay（Bartlett・Parzen・QS）の係数・共分散行列・全体のWaldを`ivreg2r`で求める。

    固定効果はダミー変数で表す（`run_ivreg2r_dk`と同じ）。`small = TRUE`で本実装の小標本補正と一致するので、
    スクリプトは補正を書かない。バンド幅は`ivreg2r_bandwidth`で`ivreg2r`の値にする。

    Args:
        case: ケース（`model="fe_iv"`）。

    Returns:
        `params`・`std_errors`・`cov_params`（傾きの係数）・`wald_statistic`・`wald_df_num`・`bandwidth`
        （本実装のバンド幅）。
    """
    columns = spec(case.model, case.dataset)
    path = csv_path(case.model, case.dataset)
    df = pd.read_csv(path)
    t_periods = df[columns.time].nunique()
    bandwidth = resolved_bandwidth(case.bandwidth_key, t_periods)
    dummies = dummy_matrix(df, (columns.entity,))
    dummies.columns = [f"fe_dummy_{i}" for i in range(dummies.shape[1])]
    exog = " + ".join([*columns.x, *dummies.columns])
    formula = (
        f"y ~ {exog} - 1 | {' + '.join(columns.x_endog)}"
        f" | {' + '.join(columns.instruments)}"
    )
    slopes = [*columns.x, *columns.x_endog]
    with tempfile.TemporaryDirectory() as tmp:
        data_path = Path(tmp) / "data.csv"
        pd.concat([df, dummies], axis=1).to_csv(data_path, index=False)
        result = run_r(
            _R_DK_KERNEL_SCRIPT,
            data_path,
            formula,
            case.kernel,
            extra_args=[
                str(ivreg2r_bandwidth(case.kernel, bandwidth)),
                ",".join(slopes),
            ],
        )
    return {**result, "bandwidth": bandwidth}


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
        result = run_r(
            _R_SCRIPT,
            path,
            formula,
            "dk",
            extra_args=[str(dk_bandwidth(case, df) + 1)],
        )
    extra = n_dropped_dummies(df, case.effects)
    if extra:
        # 連結成分が複数あると冗長なダミーを落とす。`ivreg2r`のrk Wald Fは第一段階の残差自由度
        # `n − 外生変数の列 − 除外操作変数`を使うので、本実装・fixestの数え方（`extra`少ない）に直す。
        d_first = (
            len(df)
            - len(case.x_exog)
            - dummies.shape[1]
            - len(case.instruments)
        )
        result["rk_wald_f"] *= (d_first - extra) / d_first
    return result


def _n_absorbed(df: pd.DataFrame, effects: tuple[str, ...]) -> int:
    """吸収した効果の数（水準数の合計から、2つ目以降の効果の定数項の重複を引く）。

    この数え方は本実装の定義で、`ivreg2r`は検証しない（渡した値での計算だけを確かめる）。
    """
    return sum(df[e].nunique() for e in effects) - (len(effects) - 1)


def _formula(exog: list[str], endog: list[str], instruments: list[str]) -> str:
    """3部式（定数項なし）。内生変数が無ければ2部式（`ivreg2`は内生変数が無いと2部式しか受けない）。"""
    left = f"y ~ 0 + {' + '.join(exog)}"
    right = f"0 + {' + '.join(instruments)}"
    if not endog:
        return f"{left} | {right}"
    return f"{left} | 0 + {' + '.join(endog)} | {right}"


def _run_gmm(
    case: GmmCase | CStatCase,
    weight: str,
    cluster: str | None,
    *,
    exog: list[str],
    endog: list[str],
    endog_tests: list[str],
    orthog_tests: list[str],
) -> dict:
    if (weight == "cluster") != (cluster is not None):
        raise ValueError(
            f"a cluster column is needed exactly for the cluster weight, "
            f"got weight={weight!r}, cluster={cluster!r}"
        )
    df = pd.read_csv(case.base.csv_path)
    within = within_columns(df, case)
    if cluster is not None:
        within[cluster] = df[cluster].to_numpy()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "within.csv"
        within.to_csv(path, index=False)
        return run_r(
            _R_GMM_SCRIPT,
            path,
            _formula(exog, endog, list(case.base.instruments)),
            weight,
            extra_args=[
                str(_n_absorbed(df, case.base.effects)),
                cluster or "-",
                ",".join(endog_tests) or "-",
                ",".join(orthog_tests) or "-",
            ],
        )


def run_ivreg2r_hansen_j(case: GmmCase) -> dict:
    """ケースの2段階GMMのHansen Jを`ivreg2r`で求める。

    Args:
        case: ケース（`gmm_type="two_step"`。重みは`classical`・`robust`・`cluster`）。

    Returns:
        `overid`（`statistic`・`df`・`p_value`）。

    Raises:
        ValueError: `two_step`でないケース（`ivreg2r`に1段階・反復GMMは無い）。
    """
    base = case.base
    if case.spec.gmm_type != "two_step" or case.spec.weight is None:
        raise ValueError(f"ivreg2r has only two-step GMM, got {case.label}")
    return _run_gmm(
        case,
        case.spec.weight,
        case.cluster,
        exog=list(base.x_exog),
        endog=list(base.x_endog),
        endog_tests=[],
        orthog_tests=[],
    )["overid"]


def run_ivreg2r_c_stat(case: CStatCase) -> dict:
    """ケースのC統計量を`ivreg2r`で求める。

    内生変数だけの検定は`endog =`（`endogeneity`）、除外操作変数だけの検定は`orthog =`、両方の検定は
    検定する内生変数を外生変数側に移した式への`orthog =`（`orthog`）。

    Args:
        case: ケース（`ivreg2r_c_stat_cases()`のもの。両方の検定は他の内生変数が残る）。

    Returns:
        `statistic`・`df`・`p_value`。
    """
    base = case.base
    variables, instruments = list(case.variables), list(case.instruments)
    exog, endog = list(base.x_exog), list(base.x_endog)
    if variables and instruments:
        exog = [*exog, *variables]
        endog = [v for v in endog if v not in variables]
        row, endog_tests, orthog_tests = (
            "orthog",
            [],
            [*variables, *instruments],
        )
    elif variables:
        row, endog_tests, orthog_tests = "endogeneity", variables, []
    else:
        row, endog_tests, orthog_tests = "orthog", [], instruments
    return _run_gmm(
        case,
        case.weight,
        case.cluster,
        exog=exog,
        endog=endog,
        endog_tests=endog_tests,
        orthog_tests=orthog_tests,
    )[row]
