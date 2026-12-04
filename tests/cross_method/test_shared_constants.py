"""フィクスチャ生成とテストが共有する定数のテスト。

生成スクリプトとテストは同じ定数でパラメータ化するため、要素を誤って消すとフィクスチャと
テストが一緒に減り、どのテストも失敗しない。ここでは各定数を、定数とは別の正（パッケージが
受け付ける値、データセットのシナリオの一覧）と突き合わせる。

- `cov_type`・`solver`・`at`: 未知の値を渡したときのエラーが持つ`allowed`と一致する。
- シナリオ: データセットの全シナリオから、エラーパス確認用を除いたものと一致する
  （Tobit・IVの一覧はこの形で導出しているので対象にしない）。
- Driscoll-Kraayのカーネルの照合ケース: カーネルはパッケージが受け付ける値、手法・
  データ・バンド幅は`docs/guide/verification-details.md`に載せた範囲（ここに書き写した
  一覧）と一致する。
- テストはフィクスチャ生成スクリプト（`generate_*`）をimportしない（共有する定義は
  `benchmark/`の定数・ケース定義のモジュールに置く）。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _constants import MARGEFF_AT
from _dtype_helpers import make_frame
from econometricsmodels import (
    FE,
    IV,
    OLS,
    WLS,
    FEOptions,
    IVOptions,
    Logit,
    LogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    Tobit,
    TobitOptions,
    ValidationError,
    WLSOptions,
)

from benchmark.iv.constants import IV_COV_TYPES
from benchmark.linear import constants as linear_constants
from benchmark.linear import datasets as linear_datasets
from benchmark.nonlinear import datasets as nonlinear_datasets
from benchmark.nonlinear.constants import MLE_COV_TYPES, MLE_SOLVERS
from benchmark.nonlinear.fixtures import _ordered_fixtures
from benchmark.panel import dk_kernel_cases

X = ["x1", "x2"]
UNKNOWN = "not-a-value"
TESTS_DIR = Path(__file__).resolve().parents[1]


def _ols(df, **options):
    return OLS(df, y="y", x=X, options=OLSOptions(**options)).fit()


def _wls(df, **options):
    return WLS(df, y="y", x=X, weight="w", options=WLSOptions(**options)).fit()


def _iv(df, **options):
    return IV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        options=IVOptions(**options),
    ).fit()


def _fe_dk(df, **options):
    return FE(
        df,
        y="y",
        x=X,
        effects=["entity"],
        options=FEOptions(cov_type="dk", dk_time="t", **options),
    ).fit()


def _logit(df, **options):
    return Logit(df, y="y01", x=X, options=LogitOptions(**options)).fit()


def _probit(df, **options):
    return Probit(df, y="y01", x=X, options=ProbitOptions(**options)).fit()


def _tobit(df, **options):
    return Tobit(df, y="yc", x=X, options=TobitOptions(**options)).fit()


def _ordered_logit(df, **options):
    return OrderedLogit(
        df, y="yo", x=X, options=OrderedLogitOptions(**options)
    ).fit()


def _ordered_probit(df, **options):
    return OrderedProbit(
        df, y="yo", x=X, options=OrderedProbitOptions(**options)
    ).fit()


MLE_FITS = {
    "logit": _logit,
    "probit": _probit,
    "tobit": _tobit,
    "ordered-logit": _ordered_logit,
    "ordered-probit": _ordered_probit,
}


def _allowed(call) -> list[str]:
    """未知の値を渡す`call`のエラーが持つ、受け付ける値の一覧。"""
    with pytest.raises(ValidationError) as caught:
        call()
    return sorted(caught.value.params["allowed"])


# ── 受け付ける値の一覧 ────────────────────────────────────────────────


@pytest.mark.parametrize("fit", [_ols, _wls], ids=["ols", "wls"])
def test_linear_cov_types_are_every_accepted_value_except_cluster(fit):
    df = make_frame()
    allowed = _allowed(lambda: fit(df, cov_type=UNKNOWN))
    assert sorted([*linear_constants.COV_TYPES, "cluster"]) == allowed


def test_iv_cov_types_are_every_accepted_value():
    df = make_frame()
    assert sorted(IV_COV_TYPES) == _allowed(lambda: _iv(df, cov_type=UNKNOWN))


@pytest.mark.parametrize("method", list(MLE_FITS))
def test_mle_cov_types_are_every_accepted_value(method):
    df = make_frame()
    fit = MLE_FITS[method]
    assert sorted(MLE_COV_TYPES) == _allowed(lambda: fit(df, cov_type=UNKNOWN))


@pytest.mark.parametrize("method", list(MLE_FITS))
def test_mle_solvers_are_every_accepted_value(method):
    df = make_frame()
    fit = MLE_FITS[method]
    assert sorted(MLE_SOLVERS) == _allowed(lambda: fit(df, solver=UNKNOWN))


@pytest.mark.parametrize("method", ["logit", "probit", "tobit"])
def test_marginal_effects_at_values_are_every_accepted_value(method):
    res = MLE_FITS[method](make_frame())
    assert sorted(MARGEFF_AT) == _allowed(
        lambda: res.marginal_effects(at=UNKNOWN)
    )


def test_dk_kernel_cases_cover_every_accepted_kernel_except_bartlett():
    # Bartlettは各手法のfixest・plmの照合が持つ。
    df = make_frame()
    allowed = _allowed(lambda: _fe_dk(df, dk_kernel=UNKNOWN))
    assert sorted(["bartlett", *dk_kernel_cases.KERNELS]) == allowed


def test_dk_kernel_cases_cover_the_documented_models_and_bandwidths():
    panel = [
        "baseline",
        "unbalanced",
        "cross_sectionally_correlated",
        "wagepan",
    ]
    datasets = {
        model: list(names)
        for model, names in dk_kernel_cases.MODEL_DATASETS.items()
    }
    assert datasets == {
        "fe_one_way": panel,
        "fe_two_way": panel,
        "re": panel,
        "fe_iv": ["baseline", "unbalanced", "long_panel"],
        "hausman": panel,
    }
    assert dk_kernel_cases.PRIMARY_MODELS == (
        "fe_one_way",
        "fe_two_way",
        "re",
        "fe_iv",
    )
    assert dk_kernel_cases.CROSSCHECK_MODELS == (
        "fe_one_way",
        "re",
        "fe_iv",
        "hausman",
    )
    # 時点数10のときの`dk_bandwidth`（既定・1・3・`T-1`）。
    assert [
        dk_kernel_cases.bandwidth_option(key, 10)
        for key in dk_kernel_cases.BANDWIDTH_KEYS
    ] == [None, 1, 3, 9]


# ── シナリオの一覧 ────────────────────────────────────────────────────


def _without(scenarios: list[str], excluded: list[str]) -> list[str]:
    return [s for s in scenarios if s not in excluded]


def test_linear_numeric_scenarios_cover_every_dataset_scenario():
    # `baseline_df1`はデータセットのシナリオではなく、`freeze.py`がbaselineを
    # 観測数だけ変えて固定するCSV。
    expected = [
        *_without(
            linear_datasets.SCENARIOS, linear_datasets.ERROR_PATH_SCENARIOS
        ),
        "baseline_df1",
    ]
    assert sorted(linear_constants.NUMERIC_SCENARIOS) == sorted(expected)


def test_binary_choice_numeric_scenarios_cover_every_dataset_scenario():
    expected = _without(
        nonlinear_datasets.SCENARIOS,
        nonlinear_datasets.BINARY_ERROR_PATH_SCENARIOS,
    )
    assert sorted(nonlinear_datasets.BINARY_NUMERIC_SCENARIOS) == sorted(
        expected
    )


def test_ordered_numeric_scenarios_cover_every_dataset_scenario():
    expected = _without(
        nonlinear_datasets.ORDERED_SCENARIOS,
        nonlinear_datasets.ORDERED_ERROR_PATH_SCENARIOS,
    )
    assert sorted(_ordered_fixtures.NUMERIC_SCENARIOS) == sorted(expected)


# ── テストのimport ────────────────────────────────────────────────────


def _imported_modules(path: Path) -> list[str]:
    modules = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules += [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            modules += [a.name for a in node.names]
    return modules


def test_tests_do_not_import_fixture_generator_scripts():
    offenders = sorted(
        f"{path.relative_to(TESTS_DIR)}: {module}"
        for path in TESTS_DIR.rglob("*.py")
        for module in _imported_modules(path)
        if module.startswith("benchmark.") and ".fixtures.generate_" in module
    )
    assert offenders == []
