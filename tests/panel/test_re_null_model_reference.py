"""`RE`の説明変数の無いモデル（`null_model=True`）の数値照合。

1. **plm**（`re_null_model.json`、
   `benchmark/panel/fixtures/generate_re_null_model_fixtures.py`）: `variance_method=
   "wallace_hussain"`の1-way・2-way。plmの`swar`・`amemiya`は説明変数の無いモデルで失敗する。
2. **linearmodels**（ライブ）: 1-wayのSwamy-Arora（既定）。不均衡パネルは`small_sample=True`で
   本実装（`plm`の式）と一致する。
3. **仕様どおりの独立な手計算**（`_re_oracle.py`）: 全ケース×3つの推定法×1-way・2-way×全
   `cov_type`と、`cov_type`以外のオプション（クラスター列・DKの時点列・カーネル・バンド幅・
   信頼水準）。Swamy-Aroraの2-wayはここだけが参照になる。
4. **statsmodels**: plmの分散成分で変換した`y`と定数列への`OLS`（対数尤度・AIC・BIC・残差）と、
   バランスパネルの`MixedLM`（REML。分散成分）。
5. **推定法どうしの一致**: このモデルでは`wallace_hussain`と`amemiya`が常に同じ値になり、
   不均衡パネルでは`swamy_arora`も同じ値になる（公開ドキュメントの記述を固定する）。
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    indexed,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _helpers import levels_to_dict, load_wooldridge_dataset
from _re_oracle import assert_stats_close, hand_computed, result_stats
from _tolerances import TOLERANCES
from econometricsmodels import RE, REOptions
from linearmodels.panel import RandomEffects

from benchmark.panel.re_null_model_cases import (
    CASES,
    COV_TYPES,
    WAGEPAN_CSV,
    Case,
)
from benchmark.panel.references.dense_two_way import inverse_symmetric_root

_TOL = TOLERANCES["re_null_model"]
_RTOL = _TOL["rtol"]
_ATOL = _TOL["atol"]
_RTOL_P = _TOL["rtol_p_value"]

_FIXTURES = load_fixtures_with_cov(BENCHMARKS_DIR / "re_null_model.json")

_CASE_IDS = [case.name for case in CASES]

_METHODS = ["swamy_arora", "wallace_hussain", "amemiya"]


@cache
def _data(csv: str) -> pl.DataFrame:
    if csv == WAGEPAN_CSV:
        return load_wooldridge_dataset("wagepan")
    return pl.read_csv(DATA_DIR / f"{csv}.csv")


def _fit(
    case: Case,
    *,
    two_way: bool,
    cov_type: str = "classical",
    variance_method: str = "swamy_arora",
):
    effects = [case.entity_col]
    if two_way:
        effects.append(case.time_col)
    options = REOptions(
        null_model=True,
        cov_type=cov_type,
        variance_method=variance_method,
        cluster=case.entity_col if cov_type == "cluster" else None,
        dk_time=case.time_col if cov_type == "dk" else None,
    )
    return RE(
        _data(case.csv),
        y=case.y_col,
        x=[],
        effects=effects,
        options=options,
    ).fit()


def _fixture(case: Case) -> dict:
    group = "wooldridge" if case.csv == WAGEPAN_CSV else "synthetic"
    return _FIXTURES[group][case.name]


# ── 凍結フィクスチャとの数値照合（plm） ──────────────────────────


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_wallace_hussain_matches_plm(case, two_way):
    entries = _fixture(case)["two_way" if two_way else "one_way"]
    # フィクスチャの欠けを黙って通さない（不均衡の2-wayは係数と分散成分のclassicalだけ）。
    point_only = two_way and not case.balanced
    assert set(entries) == ({"classical"} if point_only else set(COV_TYPES))
    for cov_type, ref in entries.items():
        assert ("std_errors" in ref) is not point_only
        assert {"params", "sigma2_eps", "sigma2_u"} <= set(ref)
        assert ("sigma2_lambda" in ref) is two_way
        res = _fit(
            case,
            two_way=two_way,
            cov_type=cov_type,
            variance_method="wallace_hussain",
        )
        label = f"{case.name}/{cov_type}"
        assert_dict_close(
            res.params,
            ref["params"],
            f"{label}/params",
            rtol=_RTOL,
            atol=_ATOL,
        )
        for key in ("sigma2_eps", "sigma2_u", "sigma2_lambda"):
            if key in ref:
                assert_close(
                    getattr(res, key),
                    ref[key],
                    f"{label}/{key}",
                    rtol=_RTOL,
                    atol=_ATOL,
                )
        if "std_errors" not in ref:
            continue
        for key in ("std_errors", "test_stats"):
            assert_dict_close(
                getattr(res, key),
                ref[key],
                f"{label}/{key}",
                rtol=_RTOL,
                atol=_ATOL,
            )
        assert_dict_close(
            res.p_values,
            ref["p_values"],
            f"{label}/p_values",
            rtol=_RTOL_P,
            atol=0.0,
        )
        for side in (0, 1):
            assert_close(
                res.conf_int["const"][side],
                ref["conf_int"]["const"][side],
                f"{label}/conf_int/{side}",
                rtol=_RTOL,
                atol=_ATOL,
            )
        assert_cov_params_close(
            res.cov_params, ref["cov_params"], label, rtol=_RTOL
        )


# ── ライブ linearmodels との照合 ─────────────────────────────────


@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_one_way_swamy_arora_matches_linearmodels(case):
    df = _data(case.csv)
    frame = pd.DataFrame(
        {
            "entity": df[case.entity_col].to_numpy(),
            # linearmodelsは時点の列に数値を要求する。順序は結果に影響しない。
            "time": df[case.time_col].rank("dense").to_numpy(),
            "y": df[case.y_col].to_numpy(),
        }
    ).set_index(["entity", "time"])
    ref = RandomEffects(
        frame.y, pd.DataFrame({"const": 1.0}, index=frame.index)
    ).fit(small_sample=True)

    res = _fit(case, two_way=False)

    conf_int = ref.conf_int().loc["const"]
    for label, ours, theirs in [
        ("t", res.test_stats["const"], ref.tstats["const"]),
        ("lower", res.conf_int["const"][0], conf_int.iloc[0]),
        ("upper", res.conf_int["const"][1], conf_int.iloc[1]),
        ("loglik", res.log_likelihood, ref.loglik),
        ("df_resid", res.df_resid, ref.df_resid),
    ]:
        assert_close(
            ours, theirs, f"{case.name}/{label}", rtol=_RTOL, atol=_ATOL
        )
    assert_close(
        res.p_values["const"],
        ref.pvalues["const"],
        f"{case.name}/p",
        rtol=_RTOL_P,
        atol=0.0,
    )
    assert_cov_params_close(
        res.cov_params,
        {"const": {"const": ref.cov.loc["const", "const"]}},
        case.name,
        rtol=_RTOL,
    )
    assert_dict_close(
        indexed(res.residuals),
        indexed(ref.wresids.reindex(frame.index).to_numpy()),
        f"{case.name}/residuals",
        rtol=_RTOL,
        atol=_ATOL,
    )
    assert_dict_close(
        levels_to_dict(res.theta_entity),
        {str(e): float(v) for e, v in ref.theta.iloc[:, 0].items()},
        f"{case.name}/theta",
        rtol=_RTOL,
        atol=_ATOL,
    )

    decomposition = ref.variance_decomposition
    for label, ours, theirs in [
        ("const", res.params["const"], ref.params["const"]),
        ("se", res.std_errors["const"], ref.std_errors["const"]),
        ("sigma2_eps", res.sigma2_eps, decomposition["Residual"]),
        ("sigma2_u", res.sigma2_u, decomposition["Effects"]),
        ("icc", res.icc, decomposition["Percent due to Effects"]),
    ]:
        assert_close(
            ours, theirs, f"{case.name}/{label}", rtol=_RTOL, atol=_ATOL
        )


# ── 手計算との照合（全cov_type） ─────────────────────────────────


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_null_model_matches_the_hand_computation(case, method, two_way):
    df = _data(case.csv)
    for cov_type in COV_TYPES:
        res = _fit(
            case,
            two_way=two_way,
            cov_type=cov_type,
            variance_method=method,
        )
        ref = hand_computed(
            df,
            [],
            cov_type,
            two_way=two_way,
            variance_method=method,
            entity_col=case.entity_col,
            time_col=case.time_col,
            y_col=case.y_col,
        )
        label = f"{case.name}/{method}/{cov_type}"
        assert_stats_close(
            result_stats(res),
            ref,
            label,
            rtol=_RTOL,
            atol=_ATOL,
            rtol_p_value=_RTOL_P,
        )


@pytest.mark.parametrize(
    "case", [c for c in CASES if c.name in ("balanced", "wagepan")], ids=str
)
def test_balanced_one_way_variance_components_are_close_to_reml(case):
    # バランスの1-wayでσ_u² > 0なら、Swamy-Arora（ANOVA推定量）はREMLの解に一致する。
    # `MixedLM`は反復最適化なので、許容誤差は最適化の打ち切りの大きさ。
    df = _data(case.csv)
    reml = sm.MixedLM(
        df[case.y_col].to_numpy(),
        np.ones((df.height, 1)),
        groups=df[case.entity_col].to_numpy(),
    ).fit(reml=True)

    res = _fit(case, two_way=False)

    assert res.sigma2_u > 0.0
    for label, ours, theirs in [
        ("sigma2_eps", res.sigma2_eps, reml.scale),
        ("sigma2_u", res.sigma2_u, float(np.asarray(reml.cov_re)[0, 0])),
    ]:
        assert_close(ours, theirs, label, rtol=_TOL["rtol_reml"], atol=0.0)


# ── statsmodels（plmの分散成分で変換したデータ）との照合 ─────────


def _transformed(case: Case, two_way: bool, ref: dict):
    """plmの分散成分から作った重みで変換した`(y*, 定数列)`。"""
    df = _data(case.csv)
    y = df[case.y_col].to_numpy().astype(float)
    ecodes = np.unique(df[case.entity_col].to_numpy(), return_inverse=True)[1]
    tcodes = np.unique(df[case.time_col].to_numpy(), return_inverse=True)[1]
    eps, u = ref["sigma2_eps"], ref["sigma2_u"]
    ones = np.ones_like(y)

    def mean_by(values, codes):
        return (np.bincount(codes, values) / np.bincount(codes))[codes]

    if not two_way:
        theta = 1.0 - np.sqrt(eps / (np.bincount(ecodes)[ecodes] * u + eps))
        return y - theta * mean_by(y, ecodes), 1.0 - theta
    lam = ref["sigma2_lambda"]
    if not case.balanced:
        root = inverse_symmetric_root(ecodes, tcodes, u / eps, lam / eps)
        return root @ y, root @ ones
    n_entities, n_periods = ecodes.max() + 1, tcodes.max() + 1
    s1 = eps + n_periods * u
    s2 = eps + n_entities * lam
    theta1 = 1.0 - np.sqrt(eps / s1)
    theta2 = 1.0 - np.sqrt(eps / s2)
    theta3 = theta1 + theta2 - 1.0 + np.sqrt(eps / (s1 + n_entities * lam))
    y_star = (
        y
        - theta1 * mean_by(y, ecodes)
        - theta2 * mean_by(y, tcodes)
        + theta3 * y.mean()
    )
    return y_star, (1.0 - theta1 - theta2 + theta3) * ones


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_likelihood_and_residuals_match_statsmodels_on_transformed_data(
    case, two_way
):
    ref = _fixture(case)["two_way" if two_way else "one_way"]["classical"]
    y_star, const = _transformed(case, two_way, ref)
    ols = sm.OLS(y_star, const[:, None]).fit()

    res = _fit(case, two_way=two_way, variance_method="wallace_hussain")

    for label, ours, theirs in [
        ("loglik", res.log_likelihood, ols.llf),
        ("aic", res.aic, ols.aic),
        ("bic", res.bic, ols.bic),
    ]:
        assert_close(
            ours, theirs, f"{case.name}/{label}", rtol=_RTOL, atol=_ATOL
        )
    assert_dict_close(
        indexed(res.residuals),
        indexed(ols.resid),
        f"{case.name}/residuals",
        rtol=_RTOL,
        atol=_ATOL,
    )


# ── 推定法どうしの一致 ───────────────────────────────────────────


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize("case", CASES, ids=_CASE_IDS)
def test_variance_methods_coincide_as_documented(case, two_way):
    wallace = _fit(case, two_way=two_way, variance_method="wallace_hussain")
    others = ["amemiya"]
    if not case.balanced:
        others.append("swamy_arora")

    for method in others:
        other = _fit(case, two_way=two_way, variance_method=method)
        for key in ("params", "std_errors"):
            assert_dict_close(
                getattr(other, key),
                getattr(wallace, key),
                f"{case.name}/{method}/{key}",
                rtol=_RTOL,
                atol=_ATOL,
            )
        keys = ["sigma2_eps", "sigma2_u"]
        if two_way:
            keys.append("sigma2_lambda")
        for key in keys:
            assert_close(
                getattr(other, key),
                getattr(wallace, key),
                f"{case.name}/{method}/{key}",
                rtol=_RTOL,
                atol=_ATOL,
            )


# ── `cov_type`以外のオプション（手計算） ─────────────────────────

# (ID, `REOptions`の引数, `hand_computed`の引数)。`group`は個体を3つずつまとめた
# クラスター列、`half`は時点を2つずつまとめたDKの時点列。
_OPTION_CASES = [
    (
        "cluster_coarser_than_entity",
        {"cov_type": "cluster", "cluster": "group"},
        {},
    ),
    (
        "dk_other_time",
        {"cov_type": "dk", "dk_time": "half"},
        {"dk_time_col": "half"},
    ),
    (
        "dk_bandwidth_zero",
        {"cov_type": "dk", "dk_time": "time", "dk_bandwidth": 0},
        {"dk_bandwidth": 0},
    ),
    (
        "dk_parzen",
        {"cov_type": "dk", "dk_time": "time", "dk_kernel": "parzen"},
        {"dk_kernel": "parzen"},
    ),
    (
        "dk_qs_fractional",
        {
            "cov_type": "dk",
            "dk_time": "time",
            "dk_kernel": "qs",
            "dk_bandwidth": 1.5,
        },
        {"dk_kernel": "qs", "dk_bandwidth": 1.5},
    ),
    (
        "confidence_level",
        {"confidence_level": 0.9},
        {"confidence_level": 0.9},
    ),
]


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize(
    "csv",
    ["fe_baseline", "re_unb_small_panel"],
    ids=["balanced", "unbalanced"],
)
@pytest.mark.parametrize(
    "options,hand_options",
    [case[1:] for case in _OPTION_CASES],
    ids=[case[0] for case in _OPTION_CASES],
)
def test_options_match_the_hand_computation(
    options, hand_options, csv, two_way
):
    df = _data(csv)
    entity = np.unique(df["entity"].to_numpy(), return_inverse=True)[1]
    time = np.unique(df["time"].to_numpy(), return_inverse=True)[1]
    df = df.with_columns(
        pl.Series("group", entity // 3), pl.Series("half", time // 2)
    )

    res = RE(
        df,
        y="y",
        x=[],
        effects=["entity", "time"] if two_way else ["entity"],
        options=REOptions(null_model=True, **options),
    ).fit()

    ref = hand_computed(
        df,
        [],
        options.get("cov_type", "classical"),
        two_way=two_way,
        cluster=entity // 3 if "cluster" in options else None,
        **hand_options,
    )
    assert_stats_close(
        result_stats(res),
        ref,
        csv,
        rtol=_RTOL,
        atol=_ATOL,
        rtol_p_value=_RTOL_P,
    )
