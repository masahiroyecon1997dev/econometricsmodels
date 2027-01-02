"""DIDの成功パス（構造・結果型・オプション反映・定義式との照合）のテスト。

推定の値は、numpyで定義式から計算した値（群平均の差、影響関数の標準誤差、Wald統計量）と
照合する。許容誤差は`TOLERANCES["did_api"]`。

役割分担:
    - 構造・API・定義式との照合: このファイル
    - `ValidationError`/`ComputationError` パス: `test_did_validation.py`
    - 主リファレンス（R `did`）との数値照合: `test_did_reference.py`
    - 独立実装（R `fixest`）とのクロスチェック: `test_did_crosscheck.py`
"""

from __future__ import annotations

import copy
import pickle
from functools import partial

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import (
    assert_close,
    assert_option_case_insensitive,
    assert_p_value_floored,
)
from _did_helpers import (
    TIMES,
    fit_panel,
    noisy_panel,
    staggered_panel,
)
from _helpers import CASE_SPELLINGS, respell
from _tolerances import TOLERANCES
from econometricsmodels import (
    DID,
    ChiSquareFResult,
    DIDOptions,
    DIDResults,
    PreTrendTestResult,
    _lib,
)
from scipy import stats

from benchmark.causal.datasets import load_dataset

_TOL = TOLERANCES["did_api"]
close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])
close_p = partial(assert_p_value_floored, rtol=_TOL["rtol"], atol=_TOL["atol"])

_TABLES = (
    "group_time_effects",
    "event_study",
    "cohort_effects",
    "calendar_effects",
)
_INFERENCE_COLUMNS = (
    "std_error",
    "test_stat",
    "p_value",
    "conf_lower",
    "conf_upper",
)


# ── 成功パス・結果型 ──────────────────────────────────────────────


def test_fit_succeeds_and_returns_did_results() -> None:
    res = fit_panel(noisy_panel())

    assert isinstance(res, DIDResults)
    assert res.n_entities == 12
    assert (res.stat_dist, res.stat_df) == ("normal", None)


def test_default_options_use_robust_never_treated() -> None:
    res = DID(noisy_panel(), "y", "d", "adopt", "id", "year").fit()

    assert (res.cov_type, res.control_group) == ("robust", "never_treated")
    assert (res.anticipation, res.relative_time) == (0, "periods")
    assert res.confidence_level == 0.95
    assert (res.cluster_used, res.n_clusters) == (None, None)


def test_result_attributes() -> None:
    res = fit_panel(staggered_panel())

    assert (res.n_entities, res.n_clusters) == (27, None)
    lower, upper = res.conf_int["att"]
    assert lower < res.params["att"] < upper
    close(
        res.cov_params["att"]["att"],
        res.std_errors["att"] ** 2,
        label="variance",
    )


def test_repeated_cross_section_has_no_entities() -> None:
    res = fit_panel(noisy_panel(), None, repeated_cross_section=True)

    assert (res.n_obs, res.n_entities) == (72, None)
    assert res.params.keys() == {"att"}
    assert res.pre_trend_test().relative_times == [-3, -2]


def test_repeated_cross_section_counts_clusters() -> None:
    res = fit_panel(
        staggered_panel(),
        None,
        repeated_cross_section=True,
        cov_type="cluster",
        cluster="id",
    )

    assert (res.n_obs, res.n_entities, res.n_clusters) == (162, None, 27)


def test_a_boolean_treated_column_is_accepted() -> None:
    res = fit_panel(
        staggered_panel().with_columns(pl.col("d").cast(pl.Boolean))
    )

    assert res.params == fit_panel(staggered_panel()).params


# ── API構造 ──────────────────────────────────────────────────────


def test_tables_have_the_documented_columns() -> None:
    res = fit_panel(staggered_panel())

    effect = ["effect", *_INFERENCE_COLUMNS]
    for rows, keys in [
        (
            res.group_time_effects,
            [
                "cohort",
                "time",
                "relative_time",
                "n_treated",
                "n_control",
                "n_trimmed",
            ],
        ),
        (res.event_study, ["relative_time", "n_cohorts"]),
        (res.cohort_effects, ["cohort", "n_treated", "weight", "n_periods"]),
        (res.calendar_effects, ["time", "n_cohorts"]),
    ]:
        assert list(rows[0]) == keys + effect
    assert [row["cohort"] for row in res.cohort_effects] == [3, 4, 5]
    assert [row["time"] for row in res.calendar_effects] == [3, 4, 5, 6]
    att = sum(row["weight"] * row["effect"] for row in res.cohort_effects)
    close(res.params["att"], att, label="att")


def test_event_study_cov_has_the_estimated_relative_times_as_keys() -> None:
    res = fit_panel(staggered_panel())

    estimated = [
        str(row["relative_time"])
        for row in res.event_study
        if row["relative_time"] != -1
    ]
    assert estimated[0].startswith("-")
    assert list(res.event_study_cov) == estimated
    for key, row in res.event_study_cov.items():
        assert list(row) == estimated, key
    for row in res.event_study:
        if row["relative_time"] != -1:
            key = str(row["relative_time"])
            close(
                res.event_study_cov[key][key],
                row["std_error"] ** 2,
                label=key,
            )


def test_event_study_cov_of_an_untestable_row_is_zero() -> None:
    """時点2と基準期（時点3）に揺らぎが無いので、相対時点−2の行は標準誤差が0になる。"""
    res = fit_panel(noisy_panel(noise=frozenset({1, 4, 5, 6})))

    assert set(res.event_study_cov["-2"].values()) == {0.0}
    assert {row["-2"] for row in res.event_study_cov.values()} == {0.0}
    assert res.event_study_cov["-3"]["-3"] > 0.0
    (row,) = [r for r in res.event_study if r["relative_time"] == -2]
    assert [row[key] for key in _INFERENCE_COLUMNS] == [None] * 5


# 設定の控えがすべて既定と違う値になるオプション。
NON_DEFAULT = {
    "cov_type": "cluster",
    "cluster": "id",
    "confidence_level": 0.9,
    "control_group": "not_yet_treated",
    "anticipation": 1,
    "relative_time": "values",
}


@pytest.mark.parametrize(
    "options", [{}, NON_DEFAULT], ids=["default", "non_default"]
)
def test_properties_are_the_values_of_the_binding(
    options: dict[str, object],
) -> None:
    data = noisy_panel()
    raw = _lib.fit_did(
        data, "y", "d", "adopt", "id", "year", DIDOptions(**options)
    )

    res = fit_panel(data, **options)

    for name in (
        "param_names",
        "n_obs",
        "n_entities",
        "n_clusters",
        "cluster_used",
        "cov_type",
        "confidence_level",
        "control_group",
        "anticipation",
        "relative_time",
        "stat_dist",
        "stat_df",
    ):
        assert getattr(res, name) == getattr(raw, name), name

    assert res.params == {"att": raw.params[0]}
    assert res.std_errors == {"att": raw.std_errors[0]}
    assert res.test_stats == {"att": raw.test_stats[0]}
    assert res.p_values == {"att": raw.p_values[0]}
    assert res.conf_int == {"att": (raw.conf_lower[0], raw.conf_upper[0])}
    assert res.cov_params == {"att": {"att": raw.cov_params[0][0]}}
    assert res.group_time_effects == raw.group_time_effects
    assert res.event_study == raw.event_study
    assert res.cohort_effects == raw.cohort_effects
    assert res.calendar_effects == raw.calendar_effects
    assert res.event_study_cov == raw.event_study_cov
    assert res.dep_var_name == "y"


@pytest.mark.parametrize(
    "roundtrip",
    [lambda r: pickle.loads(pickle.dumps(r)), copy.copy, copy.deepcopy],
    ids=["pickle", "copy", "deepcopy"],
)
@pytest.mark.parametrize("time", ["int", "date"])
def test_results_survive_pickle_and_copy(roundtrip, time: str) -> None:
    data = staggered_panel()
    if time == "date":
        data = _dated(data, pl.Date)
    res = fit_panel(data, cov_type="cluster", cluster="cl")

    again = roundtrip(res)

    assert again.params == res.params
    for table in _TABLES:
        assert getattr(again, table) == getattr(res, table), table
    assert again.event_study_cov == res.event_study_cov
    assert again.pre_trend_test() == res.pre_trend_test()


# ── オプションの反映 ──────────────────────────────────────────────


def _check_case_insensitive(
    option: str, value: str, spelling: str, **extra: object
) -> None:
    """推定結果の表まで、正規形の綴りと一致することを確かめる。"""

    def fit(label: str) -> DIDResults:
        return fit_panel(staggered_panel(), **{option: label}, **extra)

    assert_option_case_insensitive(fit, option, value, spelling)
    res, canonical = fit(respell(value, spelling)), fit(value)
    for table in _TABLES:
        assert getattr(res, table) == getattr(canonical, table), table


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", ["robust", "cluster"])
def test_cov_type_is_case_insensitive(cov_type: str, spelling: str) -> None:
    extra = {"cluster": "cl"} if cov_type == "cluster" else {}
    _check_case_insensitive("cov_type", cov_type, spelling, **extra)


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
def test_control_group_is_case_insensitive(
    control_group: str, spelling: str
) -> None:
    _check_case_insensitive("control_group", control_group, spelling)


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("relative_time", ["periods", "values"])
def test_relative_time_is_case_insensitive(
    relative_time: str, spelling: str
) -> None:
    _check_case_insensitive("relative_time", relative_time, spelling)


def test_confidence_level_changes_interval_width() -> None:
    wide = fit_panel(staggered_panel(), confidence_level=0.99)
    narrow = fit_panel(staggered_panel(), confidence_level=0.8)

    assert wide.params == narrow.params
    assert wide.std_errors == narrow.std_errors
    wide_lower, wide_upper = wide.conf_int["att"]
    narrow_lower, narrow_upper = narrow.conf_int["att"]
    assert wide_lower < narrow_lower < narrow_upper < wide_upper


def test_every_table_reports_normal_inference_at_the_confidence_level() -> (
    None
):
    res = fit_panel(staggered_panel(), confidence_level=0.8)

    assert res.confidence_level == 0.8
    # 推論が無いのは基準期の行だけ。
    for row in res.group_time_effects:
        assert (row["std_error"] is None) == (row["time"] == row["cohort"] - 1)
    for row in res.event_study:
        assert (row["std_error"] is None) == (row["relative_time"] == -1)
    for row in [*res.cohort_effects, *res.calendar_effects]:
        assert row["std_error"] is not None
    critical = stats.norm.ppf(0.9)
    lower, upper = res.conf_int["att"]
    overall = {
        "effect": res.params["att"],
        "std_error": res.std_errors["att"],
        "test_stat": res.test_stats["att"],
        "p_value": res.p_values["att"],
        "conf_lower": lower,
        "conf_upper": upper,
    }
    rows = [overall, *(row for t in _TABLES for row in getattr(res, t))]
    for row in rows:
        if row["std_error"] is None:
            assert row["test_stat"] is None and row["conf_lower"] is None
            continue
        z = row["effect"] / row["std_error"]
        close(row["test_stat"], z, label="test_stat")
        close_p(row["p_value"], 2 * stats.norm.sf(abs(z)), label="p_value")
        half = critical * row["std_error"]
        close(row["conf_lower"], row["effect"] - half, label="conf_lower")
        close(row["conf_upper"], row["effect"] + half, label="conf_upper")


def test_settings_are_echoed_back() -> None:
    res = fit_panel(noisy_panel(), **NON_DEFAULT)

    assert (res.cov_type, res.cluster_used, res.n_clusters) == (
        "cluster",
        "id",
        12,
    )
    assert (res.control_group, res.anticipation) == ("not_yet_treated", 1)
    assert (res.relative_time, res.confidence_level) == ("values", 0.9)


def test_options_can_be_changed_and_printed() -> None:
    options = DIDOptions()
    options.cov_type = "cluster"
    options.cluster = "cl"
    options.covariates = ["x"]
    options.control_group = "not_yet_treated"
    options.anticipation = 1
    options.relative_time = "values"
    options.repeated_cross_section = True
    options.confidence_level = 0.9

    assert repr(options) == (
        'DIDOptions(cov_type="cluster", confidence_level=0.9, cluster="cl", '
        'covariates=["x"], '
        'control_group="not_yet_treated", anticipation=1, '
        'relative_time="values", repeated_cross_section=True)'
    )


def test_clustering_by_entity_gives_the_robust_std_error() -> None:
    # 小標本の補正が無いので、個体ごとのクラスターは個体を独立とみなすのと同じ。
    data = staggered_panel()
    robust = fit_panel(data)

    res = fit_panel(data, cov_type="cluster", cluster="id")

    assert (res.n_clusters, res.cluster_used, res.cov_type) == (
        27,
        "id",
        "cluster",
    )
    _assert_same_results(res, robust)


def test_control_group_and_anticipation_are_passed_to_the_estimator() -> None:
    res = fit_panel(
        staggered_panel(), control_group="not_yet_treated", anticipation=1
    )

    assert (res.control_group, res.anticipation) == ("not_yet_treated", 1)
    reference = [
        row
        for row in res.group_time_effects
        if row["std_error"] is None and row["effect"] == 0.0
    ]
    assert [(r["cohort"], r["time"]) for r in reference] == [
        (3, 1),
        (4, 2),
        (5, 3),
    ]


def test_relative_time_in_values_labels_the_event_study_with_differences() -> (
    None
):
    spaced = staggered_panel().with_columns(pl.col("year", "adopt") * 10)

    res = fit_panel(spaced, relative_time="values")

    assert [row["relative_time"] for row in res.event_study] == [
        -40,
        -30,
        -20,
        -10,
        0,
        10,
        20,
        30,
    ]


# ── 定義式との照合 ────────────────────────────────────────────────


def _cell_mean(data: pl.DataFrame, cohort: int | None, year: int) -> float:
    group = (
        pl.col("adopt").is_null()
        if cohort is None
        else pl.col("adopt") == cohort
    )
    selected = data.filter(group, pl.col("year") == year)["y"]
    return float(np.mean(selected.to_numpy()))


@pytest.mark.parametrize(
    "entity,options",
    [("id", {}), (None, {"repeated_cross_section": True})],
    ids=["panel", "repeated_cross_section"],
)
def test_group_time_effects_are_the_difference_in_differences_of_means(
    entity: str | None, options: dict[str, object]
) -> None:
    data = staggered_panel()

    res = fit_panel(data, entity, **options)

    rows = res.group_time_effects
    assert len(rows) == 3 * len(TIMES)
    for row in rows:
        cohort, year = row["cohort"], row["time"]
        base = cohort - 1
        expected = (
            _cell_mean(data, cohort, year) - _cell_mean(data, cohort, base)
        ) - (_cell_mean(data, None, year) - _cell_mean(data, None, base))
        close(row["effect"], expected, label=f"({cohort}, {year})")
        assert row["relative_time"] == year - cohort
        assert (row["std_error"] is None) == (year == base)


def _influence_std_error(
    data: pl.DataFrame, cohort: int, year: int, controls: list, by: str
) -> float:
    """2×2比較のATT(g,t)の標準誤差を、影響関数を`by`の列ごとに合計して計算する。

    影響関数の平均は群内で0なので、分散は`Σ_c (Σ_{i∈c} ψ_i)² / n²`（`n`は全個体数）。
    """
    base = cohort - 1
    change = (
        data.filter(pl.col("year") == year)
        .join(data.filter(pl.col("year") == base), on="id", suffix="_base")
        .with_columns((pl.col("y") - pl.col("y_base")).alias("change"))
    )
    treated = (pl.col("adopt") == cohort).fill_null(False)
    control = pl.col("id").is_in(controls)
    n_units = change.height
    total: dict[object, float] = {}
    for group, sign in ((treated, 1.0), (control, -1.0)):
        rows = change.filter(group)
        values = rows["change"].to_numpy()
        psi = sign * n_units / len(values) * (values - values.mean())
        for key, value in zip(rows[by].to_list(), psi, strict=True):
            total[key] = total.get(key, 0.0) + value
    return float(np.sqrt(sum(v**2 for v in total.values())) / n_units)


@pytest.mark.parametrize(
    "options,by",
    [({}, "id"), ({"cov_type": "cluster", "cluster": "cl"}, "cl")],
    ids=["robust", "cluster"],
)
def test_group_time_std_errors_come_from_the_named_units(
    options: dict[str, object], by: str
) -> None:
    data = staggered_panel()
    never = data.filter(pl.col("adopt").is_null())["id"].unique().to_list()

    res = fit_panel(data, **options)

    estimated = [
        row
        for row in res.group_time_effects
        if row["time"] != row["cohort"] - 1
    ]
    assert len(estimated) == 15
    for row in estimated:
        expected = _influence_std_error(
            data, row["cohort"], row["time"], never, by
        )
        close(row["std_error"], expected, label=f"{by} {row}")
    assert res.n_clusters == (7 if by == "cl" else None)


def test_tables_report_the_counts_and_weights() -> None:
    res = fit_panel(staggered_panel())

    sizes = {3: 6, 4: 4, 5: 9}
    for row in res.group_time_effects:
        assert (row["n_treated"], row["n_control"]) == (
            sizes[row["cohort"]],
            8,
        )
    assert [r["n_treated"] for r in res.cohort_effects] == [6, 4, 9]
    assert [r["n_periods"] for r in res.cohort_effects] == [4, 3, 2]
    for row in res.cohort_effects:
        close(row["weight"], sizes[row["cohort"]] / 19, label="weight")
    assert [r["n_cohorts"] for r in res.calendar_effects] == [1, 2, 3, 3]
    assert [r["n_cohorts"] for r in res.event_study] == [
        1,
        2,
        3,
        3,
        3,
        3,
        2,
        1,
    ]


def test_not_yet_treated_controls_are_used() -> None:
    res = fit_panel(staggered_panel(), control_group="not_yet_treated")

    first_cohort = [
        r["n_control"] for r in res.group_time_effects if r["cohort"] == 3
    ]
    assert first_cohort == [21, 21, 21, 17, 8, 8]


@pytest.mark.parametrize("control_group", ["never_treated", "not_yet_treated"])
def test_two_periods_of_anticipation_move_the_base_period_back(
    control_group: str,
) -> None:
    # 時点4・5・6から処置にして、どの群にも基準期（g−3）があるようにする。
    data = staggered_panel().with_columns(
        pl.col("adopt").replace_strict({3: 4, 4: 5, 5: 6}, default=None)
    )

    res = fit_panel(data, anticipation=2, control_group=control_group)

    for row in res.group_time_effects:
        cohort, year = row["cohort"], row["time"]
        base = cohort - 3
        control = data.filter(pl.col("adopt").is_null())
        if control_group == "not_yet_treated":
            # `t`と基準期の両方で、予期の期間にも入っていない単位。
            control = data.filter(
                pl.col("adopt").is_null()
                | (
                    (pl.col("adopt") > max(year, base) + 2)
                    & (pl.col("adopt") != cohort)
                )
            )
        treated = data.filter(pl.col("adopt") == cohort)
        change = [
            group.filter(pl.col("year") == year)["y"].mean()
            - group.filter(pl.col("year") == base)["y"].mean()
            for group in (treated, control)
        ]
        assert row["n_control"] == control["id"].n_unique()
        close(row["effect"], change[0] - change[1], label=f"{cohort} {year}")
        assert (row["std_error"] is None) == (year == base)
    # 予期の期は、群ごとの集約に入らない。
    assert [row["n_periods"] for row in res.cohort_effects] == [3, 2, 1]
    for row in res.cohort_effects:
        post = [
            r["effect"]
            for r in res.group_time_effects
            if r["cohort"] == row["cohort"] and r["time"] >= row["cohort"]
        ]
        close(row["effect"], float(np.mean(post)), label="cohort effect")


@pytest.mark.parametrize(
    "entity,options",
    [("id", {}), (None, {"repeated_cross_section": True})],
    ids=["panel", "repeated_cross_section"],
)
def test_an_empty_cell_has_no_estimate(
    entity: str | None, options: dict[str, object]
) -> None:
    # 時点4の群の、時点5の観測を除く。
    data = staggered_panel().filter(
        ~((pl.col("adopt") == 4).fill_null(False) & (pl.col("year") == 5))
    )

    res = fit_panel(data, entity, **options)

    (empty,) = [r for r in res.group_time_effects if r["effect"] is None]
    assert (empty["cohort"], empty["time"]) == (4, 5)
    assert (empty["n_treated"], empty["n_control"]) == (0, 8)
    assert [empty[key] for key in _INFERENCE_COLUMNS] == [None] * 5
    assert [r["n_periods"] for r in res.cohort_effects] == [4, 2, 2]
    assert [r["n_cohorts"] for r in res.calendar_effects] == [1, 2, 2, 3]


@pytest.mark.parametrize(
    "entity,options",
    [("id", {}), (None, {"repeated_cross_section": True})],
    ids=["panel", "repeated_cross_section"],
)
def test_shifting_and_rescaling_the_outcome(
    entity: str | None, options: dict[str, object]
) -> None:
    """`y`に定数を足しても変わらず、定数倍すると効果と標準誤差が同じ倍率になる。"""
    base = fit_panel(staggered_panel(), entity, **options)

    res = fit_panel(
        staggered_panel().with_columns(pl.col("y") * 1000 + 1e6),
        entity,
        **options,
    )

    for table in _TABLES:
        rows, others = getattr(res, table), getattr(base, table)
        for row, other in zip(rows, others, strict=True):
            for key in ("effect", "std_error", "conf_lower", "conf_upper"):
                if other[key] is not None:
                    close(row[key], 1000 * other[key], label=f"{table} {key}")
            if other["p_value"] is not None:
                close(row["p_value"], other["p_value"], label=table)
    close(
        res.pre_trend_test().statistic,
        base.pre_trend_test().statistic,
        label="pre_trend statistic",
    )


def test_cells_without_controls_have_no_estimate() -> None:
    data = staggered_panel().filter(pl.col("adopt").is_not_null())

    res = fit_panel(data, control_group="not_yet_treated")

    missing = [r for r in res.group_time_effects if r["effect"] is None]
    # 時点5以降は全群が処置済み。時点5の群の基準期(4)には、他の群も処置済み。
    assert [(r["cohort"], r["time"]) for r in missing] == [
        (3, 5),
        (3, 6),
        (4, 5),
        (4, 6),
        (5, 1),
        (5, 2),
        (5, 3),
        (5, 5),
        (5, 6),
    ]
    for row in missing:
        assert (row["n_control"], row["std_error"]) == (0, None)
    assert [r["cohort"] for r in res.cohort_effects] == [3, 4]
    assert [r["time"] for r in res.calendar_effects] == [3, 4]


def test_an_unbalanced_panel_uses_the_entities_seen_in_both_periods() -> None:
    data = staggered_panel().filter(
        (pl.col("id") * 5 + pl.col("year") * 3) % 11 != 0
    )

    res = fit_panel(data)

    assert res.n_obs == data.height
    for row in res.group_time_effects:
        cohort, year = row["cohort"], row["time"]
        if year == cohort - 1:
            continue
        change = data.filter(pl.col("year") == year).join(
            data.filter(pl.col("year") == cohort - 1), on="id", suffix="_base"
        )
        difference = change["y"] - change["y_base"]
        treated = difference.filter(
            (change["adopt"] == cohort).fill_null(False)
        )
        control = difference.filter(change["adopt"].is_null())
        assert (row["n_treated"], row["n_control"]) == (
            len(treated),
            len(control),
        )
        expected = float(
            np.mean(treated.to_numpy()) - np.mean(control.to_numpy())
        )
        close(row["effect"], expected, label=f"({cohort}, {year})")


# ── 共変量（二重頑健推定） ────────────────────────────────────────


def _with_covariates(data: pl.DataFrame) -> pl.DataFrame:
    """個体内で一定の0/1の`group`と、時点で変わる連続値の`x`を足す。"""
    return data.with_columns(
        group=(pl.col("id") % 2),
        x=((pl.col("id") * 5 + pl.col("year") * 3) % 11) / 3.0,
    )


def _effects(res: DIDResults) -> dict[tuple[int, int], float]:
    return {
        (row["cohort"], row["time"]): row["effect"]
        for row in res.group_time_effects
    }


def test_a_saturated_covariate_gives_the_stratified_differences() -> None:
    # 0/1の共変量1つなら、ロジットも回帰も各層の平均そのものになり、ATT(g,t)は層ごとの
    # 差の差を、群の中の層の割合で加重した値になる。
    data = _with_covariates(staggered_panel())
    res = fit_panel(data, covariates=["group"])

    assert res.covariates == ["group"]
    for (cohort, time), effect in _effects(res).items():
        base = cohort - 1
        change = (
            data.filter(pl.col("year") == time)
            .join(data.filter(pl.col("year") == base), on="id", suffix="_b")
            .with_columns(dy=pl.col("y") - pl.col("y_b"))
        )
        treated = change.filter(pl.col("adopt") == cohort)
        control = change.filter(pl.col("d") == 0)
        expected = 0.0
        for level in (0, 1):
            ours = treated.filter(pl.col("group") == level)
            theirs = control.filter(pl.col("group") == level)
            share = ours.height / treated.height
            expected += share * (ours["dy"].mean() - theirs["dy"].mean())
        close(effect, expected, f"({cohort}, {time})")


def _doubly_robust_panel(
    y_change: np.ndarray, design: np.ndarray, treated: np.ndarray
) -> tuple[float, float]:
    """パネルの二重頑健推定（Sant'Anna–Zhao 2020）の推定値と標準誤差を、定義式から
    計算する。

    `design`は切片を含む共変量。傾向スコアのロジットは`statsmodels`で、収束を厳しくして
    解く。傾向スコアが打ち切りの水準に届かないデータに限る。
    """
    score = (
        sm.Logit(treated, design)
        .fit(method="newton", tol=1e-14, maxiter=100, disp=0)
        .predict(design)
    )
    assert score.max() < 0.995
    control = 1.0 - treated
    beta = np.linalg.lstsq(
        design[control == 1], y_change[control == 1], rcond=None
    )[0]
    residual = y_change - design @ beta
    n = len(treated)
    w1 = treated
    w0 = control * score / (1.0 - score)
    eta1 = (w1 * residual).sum() / w1.sum()
    eta0 = (w0 * residual).sum() / w0.sum()

    # 影響関数。回帰とロジットの係数を推定した分を引く・足す。
    regression = (design * (control * residual)[:, None]) @ np.linalg.inv(
        (design * control[:, None]).T @ design / n
    )
    logit = (design * (treated - score)[:, None]) @ np.linalg.inv(
        (design * (score * (1.0 - score))[:, None]).T @ design / n
    )
    psi1 = (
        w1 * (residual - eta1)
        - regression @ (w1[:, None] * design).mean(axis=0)
    ) / w1.mean()
    psi0 = (
        w0 * (residual - eta0)
        + logit @ ((w0 * (residual - eta0))[:, None] * design).mean(axis=0)
        - regression @ (w0[:, None] * design).mean(axis=0)
    ) / w0.mean()
    psi = psi1 - psi0
    return eta1 - eta0, float(np.sqrt((psi**2).sum()) / n)


def test_covariate_estimates_follow_the_definition() -> None:
    # 参照値（R `did`）はロジットの収束判定が緩いので、基本方針の相対誤差では、定義式から
    # 収束を厳しくして計算した値と比べる。
    data = load_dataset("dr_baseline")
    res = DID(
        data,
        "y",
        "d",
        "start",
        "id",
        "t",
        options=DIDOptions(covariates=["x1", "x2"]),
    ).fit()
    units = data.filter(pl.col("t") == 1).sort("id")

    checked = 0
    for row in res.group_time_effects:
        cohort, time = row["cohort"], row["time"]
        base = cohort - 1
        if time == base:
            continue
        keep = (units["d"] == 0) | (units["start"] == cohort).fill_null(False)
        change = (
            data.filter(pl.col("t") == time).sort("id")["y"]
            - data.filter(pl.col("t") == base).sort("id")["y"]
        )
        # 共変量は、比較する2期のうち早い方の値。
        earlier = data.filter(pl.col("t") == min(time, base)).sort("id")
        design = sm.add_constant(
            earlier.select("x1", "x2").to_numpy()[keep.to_numpy()]
        )
        effect, std_error = _doubly_robust_panel(
            change.to_numpy()[keep.to_numpy()],
            design,
            units["d"].to_numpy()[keep.to_numpy()].astype(float),
        )
        close(row["effect"], effect, label=f"({cohort}, {time}) effect")
        close(
            row["std_error"], std_error, label=f"({cohort}, {time}) std_error"
        )
        checked += 1
    assert checked == 14


def test_covariates_change_the_estimates() -> None:
    data = _with_covariates(staggered_panel())

    plain = _effects(fit_panel(data))
    adjusted = _effects(fit_panel(data, covariates=["group"]))

    assert max(abs(plain[k] - adjusted[k]) for k in plain) > 0.01


def test_an_empty_list_of_covariates_is_no_covariates() -> None:
    data = _with_covariates(staggered_panel())

    res = fit_panel(data, covariates=[])

    assert res.covariates == []
    assert _effects(res) == _effects(fit_panel(data))
    assert [row["n_trimmed"] for row in res.group_time_effects] == [0] * len(
        res.group_time_effects
    )


def test_panel_covariates_are_taken_from_the_earlier_period() -> None:
    # 処置時点が4（基準期3）の1群。処置後の期は基準期の値、処置前の期はその期の値を
    # 使うので、期4以降の値を変えても結果は変わらない。
    data = _with_covariates(noisy_panel())
    changed = data.with_columns(
        x=pl.when(pl.col("year") >= 4).then(pl.col("x") * 7 + 1).otherwise("x")
    )

    before = fit_panel(data, covariates=["x"])
    after = fit_panel(changed, covariates=["x"])

    assert before.group_time_effects == after.group_time_effects
    # 基準期の値を変えると結果が変わる。
    at_base = data.with_columns(
        x=pl.when(pl.col("year") == 3).then(pl.col("x") ** 2).otherwise("x")
    )
    assert _effects(fit_panel(at_base, covariates=["x"])) != _effects(before)


def test_repeated_cross_sections_use_the_value_of_each_row() -> None:
    data = _with_covariates(noisy_panel())
    changed = data.with_columns(
        x=pl.when(pl.col("year") >= 4).then(pl.col("x") ** 2).otherwise("x")
    )
    options = {"repeated_cross_section": True, "covariates": ["x"]}

    before = fit_panel(data, entity=None, **options)
    after = fit_panel(changed, entity=None, **options)

    assert _effects(before) != _effects(after)


def test_shifting_and_rescaling_the_covariates_changes_nothing() -> None:
    data = _with_covariates(staggered_panel())
    changed = data.with_columns(
        x=pl.col("x") * 1000 + 5, group=pl.col("group") * -0.5 + 2
    )

    res = fit_panel(data, covariates=["x", "group"])
    other = fit_panel(changed, covariates=["group", "x"])

    for before, after in zip(
        res.group_time_effects, other.group_time_effects, strict=True
    ):
        close(after["effect"], before["effect"], "effect")
        if before["std_error"] is not None:
            close(after["std_error"], before["std_error"], "std_error")


def test_a_covariate_named_const_is_an_ordinary_column() -> None:
    data = _with_covariates(staggered_panel())

    res = fit_panel(data.rename({"group": "const"}), covariates=["const"])

    assert _effects(res) == _effects(fit_panel(data, covariates=["group"]))


def _trimming_panel() -> pl.DataFrame:
    """処置群80個体と対照40個体の2期。対照の先頭の3個体は処置群より`x`が大きく、
    そのうち2個体の傾向スコアが0.995以上になる。"""
    rows = []
    for unit in range(120):
        treated = unit < 80
        x = (unit % 41) / 10.0
        if 80 <= unit < 83:
            x = 3.5 + (unit - 80) / 10.0
        elif not treated:
            x -= 3.5
        before = (unit * 7 % 11) / 3.0 + 0.3 * x
        after = before + (unit * 13 % 7) / 3.0 + 0.5 * x + 2.0 * treated
        for year, y in ((1, before), (2, after)):
            adopt = 2 if treated else None
            rows.append((unit, year, y, int(treated), adopt, x))
    return pl.DataFrame(
        rows, schema=["id", "year", "y", "d", "adopt", "x"], orient="row"
    )


@pytest.mark.parametrize("rcs", [False, True], ids=["panel", "rcs"])
def test_n_trimmed_counts_controls_with_extreme_scores(rcs: bool) -> None:
    data = _trimming_panel()
    options: dict[str, object] = {"covariates": ["x"]}
    if rcs:
        options["repeated_cross_section"] = True

    res = fit_panel(data, entity=None if rcs else "id", **options)

    # 傾向スコアは、比較に使う行（パネルは個体ごとに1行）のロジットの当てはめ値。
    rows = data if rcs else data.filter(pl.col("year") == 1)
    design = sm.add_constant(rows["x"].to_numpy())
    score = sm.Logit(rows["d"].to_numpy(), design).fit(disp=0).predict(design)
    expected = int(((rows["d"].to_numpy() == 0) & (score >= 0.995)).sum())
    assert expected == (4 if rcs else 2)
    base, post = res.group_time_effects
    assert (base["n_trimmed"], post["n_trimmed"]) == (0, expected)
    # 打ち切った対照も`n_control`に数える。
    assert post["n_control"] == 40


def test_covariates_survive_pickling_and_copying() -> None:
    res = fit_panel(_with_covariates(staggered_panel()), covariates=["x"])

    for other in (pickle.loads(pickle.dumps(res)), copy.deepcopy(res)):
        assert other.covariates == ["x"]
        assert other.group_time_effects == res.group_time_effects


# ── 行の順と時点の列 ──────────────────────────────────────────────


def _labelled(data: pl.DataFrame, dtype: pl.DataType) -> pl.DataFrame:
    return data.with_columns(
        pl.format("p{}", "year").cast(dtype).alias("year"),
        pl.when(pl.col("d") == 1)
        .then(pl.format("p{}", "adopt"))
        .cast(dtype)
        .alias("adopt"),
    )


def _reverse_coded(data: pl.DataFrame) -> pl.DataFrame:
    """専用の`Categories`に、時点の大きい順でラベルを登録した`Categorical`。"""
    dtype = pl.Categorical(pl.Categories("did_api_reverse"))
    # 列の変換は並列に走り登録順が定まらないので、先に1列で登録する。登録は参照がある間だけ
    # 残るので、変換が終わるまで`registered`を持つ。
    registered = pl.Series([f"p{t}" for t in reversed(TIMES)], dtype=dtype)
    converted = _labelled(data, dtype)
    del registered
    codes = converted["year"].head(len(TIMES)).to_physical().to_list()
    assert codes == sorted(codes, reverse=True)
    return converted


def _reverse_labelled(data: pl.DataFrame) -> pl.DataFrame:
    """時点1〜6を"f"〜"a"にし、この順を定義順にした`Enum`にする。"""
    labels = dict(zip(TIMES, "fedcba", strict=True))
    dtype = pl.Enum(list(labels.values()))
    return data.with_columns(
        pl.col("year", "adopt").replace_strict(labels, return_dtype=dtype)
    )


def _dated(data: pl.DataFrame, dtype: pl.DataType) -> pl.DataFrame:
    return data.with_columns(
        pl.date(2000 + pl.col("year"), 1, 1).cast(dtype).alias("year"),
        pl.date(2000 + pl.col("adopt"), 1, 1).cast(dtype).alias("adopt"),
    )


def _assert_same_tables(ours, expected) -> None:
    for name in _TABLES:
        rows, others = getattr(ours, name), getattr(expected, name)
        assert len(rows) == len(others), name
        for row, other in zip(rows, others, strict=True):
            for key, value in row.items():
                if isinstance(value, float):
                    close(value, other[key], label=f"{name} {key}")
                else:
                    assert value == other[key], (name, key)


def _assert_same_results(ours, expected) -> None:
    """全体ATT・4つの表・`event_study_cov`・事前トレンド検定が一致すること。"""
    close(ours.params["att"], expected.params["att"], label="att")
    close(ours.std_errors["att"], expected.std_errors["att"], label="att se")
    _assert_same_tables(ours, expected)
    assert list(ours.event_study_cov) == list(expected.event_study_cov)
    for a, row in expected.event_study_cov.items():
        for b, value in row.items():
            close(ours.event_study_cov[a][b], value, label=f"cov {a} {b}")
    test, other = ours.pre_trend_test(), expected.pre_trend_test()
    close(test.statistic, other.statistic, label="pre_trend statistic")
    assert test.relative_times == other.relative_times


@pytest.mark.parametrize(
    "rearrange",
    [
        lambda d: d.sample(fraction=1.0, shuffle=True, seed=3),
        lambda d: d.reverse(),
        lambda d: pl.concat([d.head(50), d.tail(112)], rechunk=False),
    ],
    ids=["shuffled", "reversed", "chunked"],
)
@pytest.mark.parametrize("entity", ["id", None], ids=["panel", "rcs"])
@pytest.mark.parametrize(
    "extra",
    [{}, {"cov_type": "cluster", "cluster": "cl"}],
    ids=["robust", "cluster"],
)
def test_the_order_of_the_rows_does_not_matter(
    rearrange, entity: str | None, extra: dict[str, object]
) -> None:
    options = {"repeated_cross_section": True} if entity is None else {}
    options |= extra
    data = _dated(staggered_panel(), pl.Date)

    res = fit_panel(rearrange(data), entity, **options)

    _assert_same_results(res, fit_panel(data, entity, **options))


@pytest.mark.parametrize(
    "convert",
    [
        lambda d: d.with_columns(
            pl.col("year", "adopt").cast(pl.Float64) + 0.5
        ),
        lambda d: d.with_columns(pl.col("year", "adopt").cast(pl.Int32)),
        lambda d: _labelled(d, pl.String),
        # 内部コードの順は辞書順と逆になる。
        lambda d: _reverse_coded(d),
        # 定義順が時間順で、辞書順は逆になる。
        lambda d: _reverse_labelled(d),
        lambda d: _dated(d, pl.Date),
        lambda d: _dated(d, pl.Datetime),
    ],
    ids=["float", "int32", "str", "categorical", "enum", "date", "datetime"],
)
def test_time_columns_of_any_ordered_dtype_give_the_same_estimates(
    convert,
) -> None:
    base = fit_panel(staggered_panel())
    data = convert(staggered_panel())

    res = fit_panel(data)

    assert res.params == base.params
    assert res.event_study == base.event_study
    # 時点の値は、元の列の値で返す。
    values = data["year"].unique(maintain_order=True).to_list()
    assert [row["time"] for row in res.calendar_effects] == values[2:]
    assert [row["cohort"] for row in res.cohort_effects] == values[2:5]


def test_a_treatment_time_between_periods_belongs_to_the_next_period() -> None:
    data = staggered_panel()
    spaced = data.with_columns(pl.col("year") * 2, pl.col("adopt") * 2 - 1)

    res = fit_panel(spaced)

    assert res.params == fit_panel(data).params
    assert [row["cohort"] for row in res.cohort_effects] == [6, 8, 10]


# `adopt`の時点`g`を、時点`g−1`と`g`の間の値にする。`time`の列には現れない。
_BETWEEN = {
    "float": lambda d: d.with_columns(
        pl.col("year").cast(pl.Float64), pl.col("adopt") - 0.5
    ),
    "str": lambda d: _between_labels(d, pl.String),
    "categorical": lambda d: _between_labels(d, pl.Categorical),
    # 定義順で間に入るカテゴリ（辞書順では`p2`より前になる名前）。
    "enum": lambda d: _between_labels(
        d,
        pl.Enum(
            ["p1", "p2", "a3", "p3", "a4", "p4", "a5", "p5", "p6"],
        ),
        {3: "a3", 4: "a4", 5: "a5"},
    ),
    "date": lambda d: d.with_columns(
        pl.date(2000 + pl.col("year"), 1, 1).alias("year"),
        pl.date(1999 + pl.col("adopt"), 7, 1).alias("adopt"),
    ),
}


def _between_labels(
    data: pl.DataFrame,
    dtype: pl.DataType,
    labels: dict[int, str] | None = None,
) -> pl.DataFrame:
    """時点を`"p1"`のような文字列にし、処置時点`g`を直前の時点より後の値にする。"""
    labels = labels or {g: f"p{g - 1}a" for g in (3, 4, 5)}
    return data.with_columns(
        pl.format("p{}", "year").cast(dtype).alias("year"),
        pl.col("adopt")
        .replace_strict(labels, default=None, return_dtype=pl.String)
        .cast(dtype),
    )


@pytest.mark.parametrize("kind", _BETWEEN)
def test_a_treatment_time_between_periods_of_other_dtypes(kind: str) -> None:
    data = _BETWEEN[kind](staggered_panel())

    res = fit_panel(data)

    assert res.params == fit_panel(staggered_panel()).params
    values = data["year"].unique(maintain_order=True).to_list()
    assert [row["cohort"] for row in res.cohort_effects] == values[2:5]


# ── 推論の値が無い結果 ────────────────────────────────────────────


def test_inference_without_variation_is_none() -> None:
    """揺らぎが無ければ全体ATTの標準誤差は0で、推論の値は`None`（推定値は返る）。"""
    res = fit_panel(noisy_panel(noise=frozenset()))

    assert res.params["att"] is not None
    assert res.std_errors == {"att": None}
    assert res.test_stats == {"att": None}
    assert res.p_values == {"att": None}
    assert res.conf_int == {"att": (None, None)}
    assert res.cov_params == {"att": {"att": None}}
    (row,) = res.params_table()
    assert row["param"] == res.params["att"]
    assert [row[key] for key in _INFERENCE_COLUMNS] == [None] * 5


def _common_change(data: pl.DataFrame) -> pl.DataFrame:
    """群内の変化がすべて同じになる`y`（処置の効果は2）。"""
    effect = pl.when(pl.col("year") >= pl.col("adopt")).then(2).otherwise(0)
    return data.with_columns((pl.col("year") + effect).alias("y"))


@pytest.mark.parametrize(
    "data,options,att",
    [
        # 群内の変化がすべて同じ。
        (_common_change(staggered_panel()), {}, 2.0),
        # 結果変数が定数。
        (noisy_panel().with_columns(pl.lit(1.0).alias("y")), {}, 0.0),
        # 処置群と対照群が1個体ずつ。
        (noisy_panel(n_units=2), {}, None),
        # クラスターが2つで、処置群と対照群に分かれる（どちらの群も合計の影響が0）。
        (
            noisy_panel().with_columns(pl.col("d").alias("cl")),
            {"cov_type": "cluster", "cluster": "cl"},
            None,
        ),
    ],
    ids=["common_change", "constant_y", "one_unit_each", "one_cluster_each"],
)
def test_zero_standard_errors_give_no_inference(
    data: pl.DataFrame, options: dict[str, object], att: float | None
) -> None:
    res = fit_panel(data, **options)

    if att is None:
        assert np.isfinite(res.params["att"])
    else:
        close(res.params["att"], att, label="att")
    for values in (res.std_errors, res.test_stats, res.p_values):
        assert values == {"att": None}
    assert res.conf_int == {"att": (None, None)}
    assert res.cov_params == {"att": {"att": None}}
    for table in _TABLES:
        for row in getattr(res, table):
            assert np.isfinite(row["effect"]), (table, row)
            assert [row[k] for k in _INFERENCE_COLUMNS] == [None] * 5, (
                table,
                row,
            )
    for row in res.event_study_cov.values():
        assert set(row.values()) == {0.0}


def test_repr_shows_a_missing_standard_error_as_none() -> None:
    res = fit_panel(noisy_panel(noise=frozenset()))

    last = repr(res).splitlines()[-1].split()

    assert (last[0], last[-1]) == ("att", "None")


# ── 事前トレンド検定 ──────────────────────────────────────────────


def test_pre_trend_test_returns_the_values_of_the_binding() -> None:
    data = noisy_panel()
    raw = _lib.fit_did(
        data, "y", "d", "adopt", "id", "year", DIDOptions()
    ).pre_trend_test()

    test = fit_panel(data).pre_trend_test()

    assert isinstance(test, PreTrendTestResult)
    assert isinstance(test, ChiSquareFResult)
    assert test.to_dict() == {
        "statistic": raw.statistic,
        "p_value": raw.p_value,
        "df": 2,
        "df_denom": None,
        "distribution": "chi2",
        "relative_times": [-3, -2],
        "excluded": [],
    }


def test_pre_trend_test_returns_the_wald_test_of_the_event_study() -> None:
    res = fit_panel(staggered_panel())

    test = res.pre_trend_test()

    assert (test.df, test.df_denom, test.distribution) == (3, None, "chi2")
    assert test.relative_times == [-4, -3, -2]
    assert test.excluded == []
    rows = {row["relative_time"]: row["effect"] for row in res.event_study}
    effects = np.array([rows[e] for e in test.relative_times])
    cov = np.array(
        [
            [res.event_study_cov[str(a)][str(b)] for b in test.relative_times]
            for a in test.relative_times
        ]
    )
    wald = float(effects @ np.linalg.solve(cov, effects))
    close(test.statistic, wald, label="statistic")
    p_value = stats.chi2.sf(test.statistic, test.df)
    close_p(test.p_value, p_value, label="p_value")


def test_pre_trend_test_lists_the_left_out_coefficients() -> None:
    """時点2と基準期（時点3）に揺らぎが無いので、相対時点−2の係数は検定できない。"""
    test = fit_panel(
        noisy_panel(noise=frozenset({1, 4, 5, 6}))
    ).pre_trend_test()

    assert (test.relative_times, test.df) == ([-3], 1)
    assert test.excluded == [{"relative_time": -2, "reason": "zero_std_error"}]


def test_pre_trend_test_leaves_out_a_period_equal_to_the_base() -> None:
    # 時点1の値を時点4（基準期）の値にすると、相対時点-4の標準誤差は0になる。
    data = staggered_panel().filter(
        pl.col("adopt").is_null() | (pl.col("adopt") == 5)
    )
    at_base = pl.col("y").filter(pl.col("year") == 4).first().over("id")
    data = data.with_columns(
        pl.when(pl.col("year") == 1).then(at_base).otherwise("y").alias("y")
    )

    test = fit_panel(data).pre_trend_test()

    assert test.relative_times == [-3, -2]
    assert test.excluded == [{"relative_time": -4, "reason": "zero_std_error"}]


def test_pre_trend_test_marks_coefficients_mixed_with_anticipation() -> None:
    times = {1: 2000, 2: 2001, 3: 2002, 4: 2003, 5: 2006, 6: 2007}
    data = staggered_panel().with_columns(
        pl.col("year").replace_strict(times),
        pl.col("adopt").replace_strict({3: 2002, 4: 2003, 5: 2006}),
    )

    test = fit_panel(
        data, anticipation=1, relative_time="values"
    ).pre_trend_test()

    # 時点2003の群の処置前（2000）と、時点2006の群の予期の期（2003）が同じ相対時点−3。
    assert test.relative_times == [-6, -5]
    assert test.excluded == [
        {"relative_time": -3, "reason": "mixed_with_anticipation"}
    ]


def test_pre_trend_test_to_dict_returns_copies() -> None:
    test = fit_panel(
        noisy_panel(noise=frozenset({1, 4, 5, 6}))
    ).pre_trend_test()

    copied = test.to_dict()
    copied["relative_times"].append(0)
    copied["excluded"][0]["reason"] = "changed"

    assert test.relative_times == [-3]
    assert test.excluded[0]["reason"] == "zero_std_error"
