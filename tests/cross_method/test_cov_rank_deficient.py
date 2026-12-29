"""`cov_params_rank_deficient`が、クラスター・時点の数が足りない結果にだけ立つこと。

条件は群の数とパラメータ数`p`だけで決まる。ランクの上限は群の数`G`より1つ下（スコアの総和が
0になるため）で、総和が0にならない推定（`κ ≠ 1`のk-class、過剰識別のCUE、未収束の最尤推定）では
`G`になる。上限が`p`未満のときだけ`True`で、`repr()`の最後の行に上限を出す。

`True`の結果は`cov_params`の数値ランクが`p`未満で上限以下であること、上限が`p`に届く結果は
`False`でランクが落ちていないことを、実際の行列で確かめる。
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import polars as pl
import pytest
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    FEIVOptions,
    FEOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    LogitOptions,
    MultinomialLogit,
    MultinomialLogitOptions,
    OLSOptions,
    OrderedLogit,
    OrderedLogitOptions,
    OrderedProbit,
    OrderedProbitOptions,
    Probit,
    ProbitOptions,
    REOptions,
    Tobit,
    TobitOptions,
    WLSOptions,
)

REL_EIGENVALUE = TOLERANCES["cov_rank_deficient"]["rtol_rank"]

N = 600
X = ["x1", "x2"]
IV_ROLES: dict[str, Any] = {
    "x_exog": ["x1"],
    "x_endog": ["endog"],
    "instruments": ["z1", "z2", "z3"],
}


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    """`g<G>`はクラスター数`G`の列、`t<T>`は時点数`T`の列。"""
    rng = np.random.default_rng(717)
    x1, x2, z1, z2, z3, v = (rng.normal(size=N) for _ in range(6))
    u = 0.8 * v + rng.normal(size=N)
    endog = 0.5 * z1 + 0.4 * z2 + 0.3 * z3 + 0.2 * x1 + v
    y = 1.0 + x1 - 0.5 * x2 + endog + u
    latent = x1 - 0.5 * x2 + rng.logistic(size=N)
    selected = (0.5 + x1 + z1 + rng.normal(size=N) > 0).astype(int)
    entity = np.arange(N) // 10
    columns: dict[str, Any] = {
        "x1": x1,
        "x2": x2,
        "z1": z1,
        "z2": z2,
        "z3": z3,
        "endog": endog,
        "y": y,
        "y_bin": (latent > 0).astype(int),
        "y_cat": np.digitize(latent, [-1.0, 0.0, 1.0]),
        "y_cens": np.maximum(y, 0.0),
        "s": selected,
        "ys": np.where(selected == 1, y, np.nan),
        "w": rng.uniform(0.5, 2.0, size=N),
        "between": rng.normal(size=N // 10)[entity],
        "entity": entity,
    }
    for g in range(2, 12):
        columns[f"g{g}"] = np.arange(N) % g
        columns[f"t{g}"] = np.arange(N) % g
    columns["row"] = np.arange(N)
    return pl.DataFrame(columns).with_columns(pl.col("ys").fill_nan(None))


def _cluster(options_class: type, groups: int, **options: Any) -> Any:
    return options_class(cov_type="cluster", cluster=f"g{groups}", **options)


def _ols(df: pl.DataFrame, g: int, **options: Any) -> Any:
    return OLS(df, "y", X, options=_cluster(OLSOptions, g, **options)).fit()


def _wls(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(WLSOptions, g, **options)
    return WLS(df, "y", X, "w", options=opts).fit()


def _logit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(LogitOptions, g, **options)
    return Logit(df, "y_bin", X, options=opts).fit()


def _probit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(ProbitOptions, g, **options)
    return Probit(df, "y_bin", X, options=opts).fit()


def _tobit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(TobitOptions, g, lower=0.0, **options)
    return Tobit(df, "y_cens", X, options=opts).fit()


def _ordered_logit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(OrderedLogitOptions, g, **options)
    return OrderedLogit(df, "y_cat", X, options=opts).fit()


def _ordered_probit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(OrderedProbitOptions, g, **options)
    return OrderedProbit(df, "y_cat", X, options=opts).fit()


def _multinomial_logit(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(MultinomialLogitOptions, g, **options)
    return MultinomialLogit(df, "y_cat", X, options=opts).fit()


def _heckman(df: pl.DataFrame, g: int, **options: Any) -> Any:
    return Heckman(
        df,
        "ys",
        X,
        "s",
        ["x1", "z1"],
        options=_cluster(HeckmanOptions, g, **options),
    ).fit()


def _iv(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(IVOptions, g, **options)
    return IV(df, "y", **IV_ROLES, options=opts).fit()


def _fe(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(FEOptions, g, **options)
    return FE(df, "y", X, ["entity"], options=opts).fit()


def _fe_iv(df: pl.DataFrame, g: int, **options: Any) -> Any:
    opts = _cluster(FEIVOptions, g, **options)
    return FEIV(df, "y", **IV_ROLES, effects=["entity"], options=opts).fit()


def _re_between(df: pl.DataFrame, g: int, **options: Any) -> Any:
    """説明変数が個体内で一定で、ハウスマン検定の対象が無いRE（`p=2`）。"""
    opts = _cluster(REOptions, g, **options)
    return RE(df, "y", ["between"], ["entity"], options=opts).fit()


# 手法 → (fit, パラメータ数p, 成功する最小のG)。順は linear → nonlinear → iv → panel。
METHODS: dict[str, tuple[Callable[..., Any], int, int]] = {
    "ols": (_ols, 3, 3),
    "wls": (_wls, 3, 3),
    "logit": (_logit, 3, 3),
    "probit": (_probit, 3, 3),
    "tobit": (_tobit, 4, 3),
    "ordered_logit": (_ordered_logit, 5, 3),
    "ordered_probit": (_ordered_probit, 5, 3),
    "multinomial_logit": (_multinomial_logit, 9, 7),
    "heckman": (_heckman, 7, 3),
    "iv": (_iv, 3, 3),
    "re": (_re_between, 2, 2),
}
NONLINEAR = [
    "logit",
    "probit",
    "tobit",
    "ordered_logit",
    "ordered_probit",
    "multinomial_logit",
    "heckman",
]


def _leaves(
    nested: dict, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], float]]:
    for key, value in nested.items():
        if isinstance(value, dict):
            yield from _leaves(value, (*path, key))
        else:
            yield (*path, key), value


def _matrix(result: Any) -> np.ndarray:
    """平坦・入れ子（方程式・カテゴリ）のどちらの`cov_params`も行列にする。"""
    flat = dict(_leaves(result.cov_params))
    depth = len(next(iter(flat)))
    keys = list(dict.fromkeys(path[: depth // 2] for path in flat))
    return np.array([[flat[a + b] for b in keys] for a in keys])


def _numeric_rank(result: Any) -> tuple[int, int]:
    """`(数値ランク, p)`。係数の尺度の影響を除くため相関行列にする。"""
    cov = _matrix(result)
    scale = np.sqrt(np.diag(cov))
    eigenvalues = np.abs(np.linalg.eigvalsh(cov / np.outer(scale, scale)))
    rank = int((eigenvalues > REL_EIGENVALUE * eigenvalues.max()).sum())
    return rank, len(scale)


def _note(bound: int, params: int, groups: int, unit: str = "clusters") -> str:
    return (
        f"cov_params is rank-deficient: rank at most {bound} for "
        f"{params} parameters ({groups} {unit})"
    )


def _assert_deficient(
    result: Any, bound: int, groups: int, unit: str = "clusters"
) -> None:
    rank, params = _numeric_rank(result)
    assert result.cov_params_rank_deficient is True
    assert rank <= bound < params
    assert repr(result).splitlines()[-1] == _note(bound, params, groups, unit)


def _assert_full_rank(result: Any) -> None:
    rank, params = _numeric_rank(result)
    assert result.cov_params_rank_deficient is False
    assert rank == params
    assert "rank-deficient" not in repr(result)


# ── クラスター数とパラメータ数の境界 ──────────────────────────────────


@pytest.mark.parametrize("name", METHODS)
def test_flag_is_set_at_the_fewest_accepted_clusters(name, frame):
    fit, params, g = METHODS[name]

    result = fit(frame, g)

    assert _numeric_rank(result)[1] == params
    _assert_deficient(result, g - 1, g)


@pytest.mark.parametrize("name", METHODS)
def test_flag_is_set_up_to_as_many_clusters_as_parameters(name, frame):
    """`G = p`が境界。`G = p + 1`は上限が`p`に届くので`False`。"""
    fit, params, _ = METHODS[name]

    _assert_deficient(fit(frame, params), params - 1, params)
    _assert_full_rank(fit(frame, params + 1))


@pytest.mark.parametrize("name", METHODS)
def test_flag_is_false_without_clustering(name, frame):
    result = _with_classical(name, frame)

    assert result.cov_type == "classical"
    _assert_full_rank(result)


def _with_classical(name: str, df: pl.DataFrame) -> Any:
    builders: dict[str, Callable[[], Any]] = {
        "ols": lambda: OLS(df, "y", X).fit(),
        "wls": lambda: WLS(df, "y", X, "w").fit(),
        "logit": lambda: Logit(df, "y_bin", X).fit(),
        "probit": lambda: Probit(df, "y_bin", X).fit(),
        "tobit": lambda: Tobit(
            df, "y_cens", X, options=TobitOptions(lower=0.0)
        ).fit(),
        "ordered_logit": lambda: OrderedLogit(df, "y_cat", X).fit(),
        "ordered_probit": lambda: OrderedProbit(df, "y_cat", X).fit(),
        "multinomial_logit": lambda: MultinomialLogit(df, "y_cat", X).fit(),
        "heckman": lambda: Heckman(df, "ys", X, "s", ["x1", "z1"]).fit(),
        "iv": lambda: IV(df, "y", **IV_ROLES).fit(),
        "re": lambda: RE(df, "y", ["between"], ["entity"]).fit(),
    }
    return builders[name]()


# `cov_type="cluster"`以外は、どの値でもフラグを立てない。
OTHER_COV_TYPES = {
    "ols": ["hc0", "hc1", "hc2", "hc3", "hac"],
    "logit": ["opg", "hc0", "hc1"],
    "tobit": ["opg", "hc0", "hc1"],
    "heckman": ["hc0", "hc1"],
    "iv": ["hc0", "hc1", "hac"],
}


@pytest.mark.parametrize(
    ("name", "cov_type"),
    [(name, c) for name, values in OTHER_COV_TYPES.items() for c in values],
)
def test_flag_is_false_for_other_cov_types(name, cov_type, frame):
    builders: dict[str, Callable[..., Any]] = {
        "ols": lambda **o: OLS(frame, "y", X, options=OLSOptions(**o)).fit(),
        "logit": lambda **o: Logit(
            frame, "y_bin", X, options=LogitOptions(**o)
        ).fit(),
        "tobit": lambda **o: Tobit(
            frame, "y_cens", X, options=TobitOptions(lower=0.0, **o)
        ).fit(),
        "heckman": lambda **o: Heckman(
            frame, "ys", X, "s", ["x1", "z1"], options=HeckmanOptions(**o)
        ).fit(),
        "iv": lambda **o: IV(
            frame, "y", **IV_ROLES, options=IVOptions(**o)
        ).fit(),
    }
    options: dict[str, Any] = {"cov_type": cov_type}
    if cov_type == "hac":
        options["hac_time"] = "row"

    result = builders[name](**options)

    assert result.cov_params_rank_deficient is False
    assert "rank-deficient" not in repr(result)


@pytest.mark.parametrize("solver", ["bfgs", "lbfgs"])
@pytest.mark.parametrize("name", [n for n in NONLINEAR if n != "heckman"])
def test_flag_is_set_with_every_solver(name, solver, frame):
    fit, params, _ = METHODS[name]

    result = fit(frame, params, solver=solver, max_iter=200)

    assert result.converged is True
    _assert_deficient(result, params - 1, params)


@pytest.mark.parametrize("fit", [_fe, _fe_iv], ids=["fe", "feiv"])
def test_flag_is_false_for_the_structural_equation_of_fe(fit, frame):
    """FE・FEIVの本体は傾きより多いクラスターが要るので、上限が`p`を下回らない。"""
    result = fit(frame, 3)

    _assert_full_rank(result)


# ── Driscoll-Kraay ────────────────────────────────────────────────────


def _re_dk(df: pl.DataFrame, t: int) -> Any:
    opts = REOptions(cov_type="dk", dk_time=f"t{t}")
    return RE(df, "y", X, ["entity"], options=opts).fit()


def test_dk_flag_counts_the_periods(frame):
    _assert_deficient(_re_dk(frame, 3), 2, 3, "periods")
    _assert_full_rank(_re_dk(frame, 4))


@pytest.mark.parametrize(("kernel", "bandwidth"), [("parzen", 1), ("qs", 0.8)])
def test_dk_flag_does_not_depend_on_the_kernel(kernel, bandwidth, frame):
    # QSはREのハウスマン検定の補助回帰（傾き4本）で`1.2·3/4 = 0.9`未満だけ受ける。
    opts = REOptions(
        cov_type="dk", dk_time="t3", dk_kernel=kernel, dk_bandwidth=bandwidth
    )

    result = RE(frame, "y", X, ["entity"], options=opts).fit()

    _assert_deficient(result, 2, 3, "periods")


@pytest.mark.parametrize("cls", ["fe", "feiv"])
def test_dk_flag_is_false_for_the_structural_equation_of_fe(cls, frame):
    if cls == "fe":
        opts = FEOptions(cov_type="dk", dk_time="t3")
        result = FE(frame, "y", X, ["entity"], options=opts).fit()
    else:
        fe_iv_opts = FEIVOptions(cov_type="dk", dk_time="t3")
        result = FEIV(
            frame, "y", **IV_ROLES, effects=["entity"], options=fe_iv_opts
        ).fit()

    _assert_full_rank(result)


# ── スコアの総和が0にならない推定 ─────────────────────────────────────

# `G = p`で上限が`p`に届くので、ランクは落ちない。
NONZERO_SCORE_SUM_IV = {
    "liml": {"estimator": "liml"},
    "fuller": {"estimator": "liml", "fuller_alpha": 1.0},
    "kclass": {"estimator": "kclass", "kappa": 0.5},
    "cue": {"estimator": "gmm", "gmm_type": "cue"},
}


@pytest.mark.parametrize("case", NONZERO_SCORE_SUM_IV)
def test_iv_bound_is_the_cluster_count_when_scores_do_not_sum_to_zero(
    case, frame
):
    _assert_full_rank(_iv(frame, 3, **NONZERO_SCORE_SUM_IV[case]))


# 総和が0になる推定（`G = p`で上限が`p - 1`）。
ZERO_SCORE_SUM_IV = {
    "kclass-kappa-1": {"estimator": "kclass", "kappa": 1.0},
    "one_step": {"estimator": "gmm", "gmm_type": "one_step"},
    "two_step": {"estimator": "gmm", "gmm_type": "two_step"},
    "iterated": {"estimator": "gmm", "gmm_type": "iterated"},
}


@pytest.mark.parametrize("case", ZERO_SCORE_SUM_IV)
def test_iv_flag_is_set_when_scores_sum_to_zero(case, frame):
    _assert_deficient(_iv(frame, 3, **ZERO_SCORE_SUM_IV[case]), 2, 3)


@pytest.mark.parametrize("estimator", ["liml", "gmm"])
def test_just_identified_liml_and_cue_scores_sum_to_zero(estimator, frame):
    options: dict[str, Any] = {"estimator": estimator}
    if estimator == "gmm":
        options["gmm_type"] = "cue"
    result = IV(
        frame,
        "y",
        x_exog=["x1"],
        x_endog=["endog"],
        instruments=["z1"],
        options=_cluster(IVOptions, 3, **options),
    ).fit()

    _assert_deficient(result, 2, 3)


@pytest.mark.parametrize("gmm_type", ["two_step", "iterated", "cue"])
def test_iv_gmm_robust_weight_follows_the_same_rule(gmm_type, frame):
    result = _iv(
        frame,
        3,
        estimator="gmm",
        gmm_type=gmm_type,
        gmm_weight_type="robust",
    )

    if gmm_type == "cue":
        _assert_full_rank(result)
    else:
        _assert_deficient(result, 2, 3)


def test_just_identified_fuller_is_decided_by_kappa(frame):
    """丁度識別でもFullerは`κ < 1`なので、総和は0にならない。"""
    result = IV(
        frame,
        "y",
        x_exog=["x1"],
        x_endog=["endog"],
        instruments=["z1"],
        options=_cluster(IVOptions, 3, estimator="liml", fuller_alpha=1.0),
    ).fit()

    assert result.kappa < 1.0
    _assert_full_rank(result)


def test_weighted_iv_structural_equation_follows_the_same_rule(frame):
    _assert_deficient(_iv(frame, 3, weight="w"), 2, 3)
    _assert_full_rank(_iv(frame, 3, weight="w", estimator="liml"))


@pytest.mark.parametrize("gmm_type", ["two_step", "cue"])
def test_feiv_gmm_flags_only_the_first_stage(gmm_type, frame):
    result = _fe_iv(frame, 3, estimator="gmm", gmm_type=gmm_type)

    assert result.cov_params_rank_deficient is False
    _assert_deficient(result.first_stage()["endog"], 2, 3)


def test_tobit_without_intercept_counts_sigma(frame):
    """`p`は傾き2つと`sigma`の3。"""
    _assert_deficient(_tobit(frame, 3, include_intercept=False), 2, 3)
    _assert_full_rank(_tobit(frame, 4, include_intercept=False))


UNCONVERGED = {"max_iter": 1, "raise_on_non_convergence": False}


@pytest.mark.parametrize("name", NONLINEAR)
def test_unconverged_mle_bound_is_the_cluster_count(name, frame):
    fit, params, _ = METHODS[name]

    at_params = fit(frame, params, **UNCONVERGED)

    assert at_params.converged is False
    _assert_full_rank(at_params)


@pytest.mark.parametrize(
    "name", [n for n in NONLINEAR if METHODS[n][2] < METHODS[n][1]]
)
def test_unconverged_mle_is_deficient_below_the_parameter_count(name, frame):
    fit, params, _ = METHODS[name]

    result = fit(frame, params - 1, **UNCONVERGED)

    assert result.converged is False
    _assert_deficient(result, params - 1, params - 1)


# ── 第1段階 ───────────────────────────────────────────────────────────


def test_iv_first_stage_has_its_own_flag(frame):
    """第1段階は`p=5`で、本体が通る`G=3`でも上限が下回る。"""
    result = _iv(frame, 3)

    _assert_deficient(result.first_stage()["endog"], 2, 3)
    _assert_full_rank(_iv(frame, 6).first_stage()["endog"])


def test_weighted_iv_first_stage_has_its_own_flag(frame):
    result = _iv(frame, 3, weight="w")

    _assert_deficient(result.first_stage()["endog"], 2, 3)


def test_feiv_first_stage_has_its_own_flag(frame):
    """第1段階は`p=4`（定数項なし）。"""
    result = _fe_iv(frame, 3)

    assert result.cov_params_rank_deficient is False
    _assert_deficient(result.first_stage()["endog"], 2, 3)
    _assert_full_rank(_fe_iv(frame, 5).first_stage()["endog"])


def test_feiv_first_stage_dk_flag_counts_the_periods(frame):
    opts = FEIVOptions(cov_type="dk", dk_time="t3")
    result = FEIV(
        frame, "y", **IV_ROLES, effects=["entity"], options=opts
    ).fit()

    _assert_deficient(result.first_stage()["endog"], 2, 3, "periods")


# ── n_clusters・pickle ────────────────────────────────────────────────


@pytest.mark.parametrize("name", NONLINEAR)
def test_nonlinear_results_report_the_cluster_count(name, frame):
    fit, params, _ = METHODS[name]

    assert fit(frame, params + 1).n_clusters == params + 1
    assert _with_classical(name, frame).n_clusters is None


@pytest.mark.parametrize("name", METHODS)
def test_flag_and_note_survive_pickle(name, frame):
    fit, _, g = METHODS[name]
    result = fit(frame, g)

    restored = pickle.loads(pickle.dumps(result))

    assert restored.cov_params_rank_deficient is True
    assert repr(restored) == repr(result)


@pytest.mark.parametrize(
    ("fit", "options"),
    [(_iv, {}), (_iv, {"weight": "w"}), (_fe_iv, {})],
    ids=["iv", "weighted-iv", "feiv"],
)
def test_first_stage_flag_survives_pickle(fit, options, frame):
    result = fit(frame, 3, **options)
    stage = result.first_stage()["endog"]

    restored = pickle.loads(pickle.dumps(result)).first_stage()["endog"]

    assert restored.cov_params_rank_deficient is True
    assert repr(restored) == repr(stage)


# ── Heckmanの最尤推定 ─────────────────────────────────────────────────

# `[β（3）, γ（3）, ρ, σ]`で`p = 8`。
HECKMAN_MLE_PARAMS = 8


def test_heckman_mle_flag_follows_the_same_rule(frame):
    p = HECKMAN_MLE_PARAMS
    few = _heckman(frame, p, estimator="mle")

    assert few.converged is True
    assert few.n_clusters == p
    _assert_deficient(few, p - 1, p)
    _assert_full_rank(_heckman(frame, p + 1, estimator="mle"))


def test_unconverged_heckman_mle_bound_is_the_cluster_count(frame):
    p = HECKMAN_MLE_PARAMS

    at_params = _heckman(frame, p, estimator="mle", **UNCONVERGED)
    below = _heckman(frame, p - 1, estimator="mle", **UNCONVERGED)

    assert at_params.converged is False
    _assert_full_rank(at_params)
    _assert_deficient(below, p - 1, p - 1)
