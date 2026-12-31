"""Heckman の参照値テストが共有する、推定と比較の部品。

本実装の結果は方程式と係数名の入れ子で、参照値のフィクスチャは`"<方程式>:<名前>"`の平坦な
キーなので、`flat_result`で同じ形にしてから比べる。
"""

from __future__ import annotations

from types import SimpleNamespace

from _constants import BENCHMARKS_DIR
from _fixture_cov import load_fixtures_with_cov
from econometricsmodels import Heckman, HeckmanOptions, HeckmanResults

from benchmark.nonlinear.heckman_cases import HeckmanCase, case_data

REFERENCE_PATH = BENCHMARKS_DIR / "heckman.json"
CROSSCHECK_PATH = BENCHMARKS_DIR / "heckman_crosscheck.json"
MOMENTFIT_PATH = BENCHMARKS_DIR / "heckman_momentfit.json"
MLE_REFERENCE_PATH = BENCHMARKS_DIR / "heckman_mle.json"
MLE_CROSSCHECK_PATH = BENCHMARKS_DIR / "heckman_mle_crosscheck.json"


def load(path) -> dict:
    return load_fixtures_with_cov(path)


def leaf(fixtures: dict, case: HeckmanCase) -> dict:
    section = "wooldridge" if case.group == "mroz" else "synthetic"
    return fixtures[section][case.group][case.key]


# 参照値の R は Probit（two-step）も同時尤度（最尤推定）も収束の限界まで反復するので、本実装の
# 収束条件も厳しくして解の精度をそろえる（two-stepは既定の`tol`だと係数に最大`7e-9`の差が残る）。
TIGHT_TOL = 1e-10


def fit(case: HeckmanCase, **extra_options) -> HeckmanResults:
    """`case`を推定する（`extra_options`は`HeckmanOptions`へそのまま足す。`tol`の既定は
    `TIGHT_TOL`で、`tol=None`を渡すと本実装の既定になる）。"""
    options = HeckmanOptions(
        estimator=case.estimator,
        cov_type=case.cov_type,
        cluster=case.cluster,
        include_intercept=case.include_intercept,
        confidence_level=case.confidence_level,
        **{"tol": TIGHT_TOL, **extra_options},
    )
    return Heckman(
        case_data(case),
        case.y,
        case.x,
        case.selected,
        case.x_select,
        options=options,
    ).fit()


def flat(nested: dict) -> dict:
    return {
        f"{equation}:{name}": value
        for equation, block in nested.items()
        for name, value in block.items()
    }


def flat_result(res: HeckmanResults) -> SimpleNamespace:
    """推論の5ブロックと`cov_params`を平坦なキーにした結果。"""
    cov = res.cov_params
    keys = [
        (equation, name)
        for equation, names in res.param_names.items()
        for name in names
    ]
    return SimpleNamespace(
        params=flat(res.params),
        std_errors=flat(res.std_errors),
        test_stats=flat(res.test_stats),
        p_values=flat(res.p_values),
        conf_int=flat(res.conf_int),
        cov_params={
            f"{a}:{i}": {f"{b}:{j}": cov[a][i][b][j] for b, j in keys}
            for a, i in keys
        },
    )
