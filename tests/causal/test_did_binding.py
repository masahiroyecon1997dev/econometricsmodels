"""DIDのPyO3バインディング（`_lib.fit_did`）の検証。

Pythonのラッパーを通さず、`_lib`を直接呼ぶ。推定の数値は`engine`の単体テストがR `did`と照合して
いるので、ここでは配線（列の取り込み、時点の型、オプション、結果の形）と、送出するエラーを確かめる。
ATT(g,t)はnumpyで計算した群平均の差と照合する。許容誤差は`TOLERANCES["did_binding"]`。
"""

from __future__ import annotations

import copy
import pickle
from functools import partial

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close
from _errors import raises_error
from _helpers import CASE_SPELLINGS
from _tolerances import TOLERANCES
from econometricsmodels import ErrorCode, _lib
from scipy import stats

_TOL = TOLERANCES["did_binding"]
close = partial(assert_close, rtol=_TOL["rtol"], atol=_TOL["atol"])

# 個体0-7は処置されず、8-13は時点3、14-17は時点4、18-26は時点5から処置。
TREATMENT = [None] * 8 + [3] * 6 + [4] * 4 + [5] * 9
TIMES = range(1, 7)


def panel() -> pl.DataFrame:
    """27個体×6期のパネル。`cl`は個体の番号を7で割った余り。"""
    rows = []
    for unit, g in enumerate(TREATMENT):
        for t in TIMES:
            effect = 2.0 if g is not None and t >= g else 0.0
            y = (unit * 7 + t * 13 + unit * t * 3) % 17 + effect
            rows.append((unit, t, y, int(g is not None), g, unit % 7))
    return pl.DataFrame(
        rows,
        schema=["id", "year", "y", "d", "adopt", "cl"],
        orient="row",
    )


def fit(data: pl.DataFrame, entity: str | None = "id", **options: object):
    return _lib.fit_did(
        data, "y", "d", "adopt", entity, "year", _lib.DIDOptions(**options)
    )


def cell_mean(data: pl.DataFrame, cohort: int | None, year: int) -> float:
    group = (
        pl.col("adopt").is_null()
        if cohort is None
        else pl.col("adopt") == cohort
    )
    selected = data.filter(group, pl.col("year") == year)["y"]
    return float(np.mean(selected.to_numpy()))


# ── 推定の配線 ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "entity,options",
    [("id", {}), (None, {"repeated_cross_section": True})],
    ids=["panel", "repeated_cross_section"],
)
def test_group_time_effects_are_the_difference_in_differences_of_means(
    entity: str | None, options: dict[str, object]
) -> None:
    data = panel()

    res = fit(data, entity, **options)

    rows = res.group_time_effects
    assert len(rows) == 3 * len(TIMES)
    for row in rows:
        cohort, year = row["cohort"], row["time"]
        base = cohort - 1
        expected = (
            cell_mean(data, cohort, year) - cell_mean(data, cohort, base)
        ) - (cell_mean(data, None, year) - cell_mean(data, None, base))
        close(row["effect"], expected, label=f"({cohort}, {year})")
        assert row["relative_time"] == year - cohort
        assert (row["std_error"] is None) == (year == base)


def test_result_attributes() -> None:
    res = fit(panel())

    assert res.param_names == ["att"]
    assert res.dep_var_name == "y"
    assert (res.n_obs, res.n_entities, res.n_clusters) == (162, 27, None)
    assert (res.cov_type, res.cluster_used) == ("robust", None)
    assert (res.control_group, res.anticipation) == ("never_treated", 0)
    assert res.relative_time == "periods"
    assert (res.stat_dist, res.stat_df) == ("normal", None)
    assert res.confidence_level == 0.95
    assert res.conf_lower[0] < res.params[0] < res.conf_upper[0]
    close(res.cov_params[0][0], res.std_errors[0] ** 2, label="variance")


def test_tables_have_the_documented_columns() -> None:
    res = fit(panel())

    effect = [
        "effect",
        "std_error",
        "test_stat",
        "p_value",
        "conf_lower",
        "conf_upper",
    ]
    for rows, keys in [
        (
            res.group_time_effects,
            ["cohort", "time", "relative_time", "n_treated", "n_control"],
        ),
        (res.event_study, ["relative_time", "n_cohorts"]),
        (res.cohort_effects, ["cohort", "n_treated", "weight", "n_periods"]),
        (res.calendar_effects, ["time", "n_cohorts"]),
    ]:
        assert list(rows[0]) == keys + effect
    assert [row["cohort"] for row in res.cohort_effects] == [3, 4, 5]
    assert [row["time"] for row in res.calendar_effects] == [3, 4, 5, 6]
    att = sum(row["weight"] * row["effect"] for row in res.cohort_effects)
    close(res.params[0], att, label="att")
    estimated = [
        str(row["relative_time"])
        for row in res.event_study
        if row["relative_time"] != -1
    ]
    assert list(res.event_study_cov) == estimated
    assert list(res.event_study_cov["0"]) == estimated


def test_clustering_by_entity_gives_the_robust_std_error() -> None:
    # 小標本の補正が無いので、個体ごとのクラスターは個体を独立とみなすのと同じ。
    data = panel()
    robust = fit(data)

    res = fit(data, cov_type="cluster", cluster="id")

    assert (res.n_clusters, res.cluster_used, res.cov_type) == (
        27,
        "id",
        "cluster",
    )
    close(res.std_errors[0], robust.std_errors[0], label="std_error")


def test_control_group_and_anticipation_are_passed_to_the_estimator() -> None:
    res = fit(panel(), control_group="not_yet_treated", anticipation=1)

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


@pytest.mark.parametrize(
    "option,value",
    [
        ("cov_type", "robust"),
        ("cov_type", "cluster"),
        ("control_group", "never_treated"),
        ("control_group", "not_yet_treated"),
        ("relative_time", "periods"),
        ("relative_time", "values"),
    ],
)
def test_options_are_case_insensitive(option: str, value: str) -> None:
    extra = {"cluster": "cl"} if value == "cluster" else {}
    expected = fit(panel(), **{option: value}, **extra)
    for spell in CASE_SPELLINGS.values():
        res = fit(panel(), **{option: spell(value)}, **extra)

        assert getattr(res, option) == value
        assert res.std_errors == expected.std_errors
        assert res.group_time_effects == expected.group_time_effects
        assert res.event_study == expected.event_study


def test_options_can_be_changed_and_printed() -> None:
    options = _lib.DIDOptions()
    options.cov_type = "cluster"
    options.cluster = "cl"
    options.control_group = "not_yet_treated"
    options.anticipation = 1
    options.relative_time = "values"
    options.repeated_cross_section = True
    options.confidence_level = 0.9

    assert repr(options) == (
        'DIDOptions(cov_type="cluster", confidence_level=0.9, cluster="cl", '
        'control_group="not_yet_treated", anticipation=1, '
        'relative_time="values", repeated_cross_section=True)'
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("anticipation", True),
        ("anticipation", 1.0),
        ("repeated_cross_section", 1),
        ("control_group", None),
        ("relative_time", 1),
    ],
)
def test_options_reject_other_types(name: str, value: object) -> None:
    with pytest.raises(TypeError, match=name):
        _lib.DIDOptions(**{name: value})
    options = _lib.DIDOptions()
    with pytest.raises(TypeError, match=name):
        setattr(options, name, value)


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
    data = panel()
    never = data.filter(pl.col("adopt").is_null())["id"].unique().to_list()

    res = fit(data, **options)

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


def test_every_table_reports_normal_inference_at_the_confidence_level() -> (
    None
):
    res = fit(panel(), confidence_level=0.8)

    assert res.confidence_level == 0.8
    # 推論が無いのは基準期の行だけ。
    for row in res.group_time_effects:
        assert (row["std_error"] is None) == (row["time"] == row["cohort"] - 1)
    for row in res.event_study:
        assert (row["std_error"] is None) == (row["relative_time"] == -1)
    for row in [*res.cohort_effects, *res.calendar_effects]:
        assert row["std_error"] is not None
    critical = stats.norm.ppf(0.9)
    overall = {
        "effect": res.params[0],
        "std_error": res.std_errors[0],
        "test_stat": res.test_stats[0],
        "p_value": res.p_values[0],
        "conf_lower": res.conf_lower[0],
        "conf_upper": res.conf_upper[0],
    }
    rows = [
        overall,
        *res.group_time_effects,
        *res.event_study,
        *res.cohort_effects,
        *res.calendar_effects,
    ]
    for row in rows:
        if row["std_error"] is None:
            assert row["test_stat"] is None and row["conf_lower"] is None
            continue
        z = row["effect"] / row["std_error"]
        close(row["test_stat"], z, label="test_stat")
        close(row["p_value"], 2 * stats.norm.sf(abs(z)), label="p_value")
        half = critical * row["std_error"]
        close(row["conf_lower"], row["effect"] - half, label="conf_lower")
        close(row["conf_upper"], row["effect"] + half, label="conf_upper")
    for row in res.event_study:
        if row["std_error"] is not None:
            key = str(row["relative_time"])
            variance = res.event_study_cov[key][key]
            close(variance, row["std_error"] ** 2, label=key)


def test_tables_report_the_counts_and_weights() -> None:
    res = fit(panel())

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
    res = fit(panel(), control_group="not_yet_treated")

    first_cohort = [
        r["n_control"] for r in res.group_time_effects if r["cohort"] == 3
    ]
    assert first_cohort == [21, 21, 21, 17, 8, 8]


def test_cells_without_controls_have_no_estimate() -> None:
    data = panel().filter(pl.col("adopt").is_not_null())

    res = fit(data, control_group="not_yet_treated")

    missing = [r for r in res.group_time_effects if r["effect"] is None]
    assert missing
    for row in missing:
        assert (row["n_control"], row["std_error"]) == (0, None)
        # 時点5以降は全群が処置済み。時点5の群の基準期(4)には、他の群も処置済み。
        assert row["time"] >= 5 or row["cohort"] == 5
    assert [r["cohort"] for r in res.cohort_effects] == [3, 4]


def _assert_same_tables(ours, expected) -> None:
    for name in (
        "group_time_effects",
        "event_study",
        "cohort_effects",
        "calendar_effects",
    ):
        rows, others = getattr(ours, name), getattr(expected, name)
        assert len(rows) == len(others), name
        for row, other in zip(rows, others, strict=True):
            for key, value in row.items():
                if isinstance(value, float):
                    close(value, other[key], label=f"{name} {key}")
                else:
                    assert value == other[key], (name, key)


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
def test_the_order_of_the_rows_does_not_matter(
    rearrange, entity: str | None
) -> None:
    options = {"repeated_cross_section": True} if entity is None else {}
    data = _dated(panel(), pl.Date)

    res = fit(rearrange(data), entity, **options)

    _assert_same_tables(res, fit(data, entity, **options))


def test_an_unbalanced_panel_uses_the_entities_seen_in_both_periods() -> None:
    data = panel().filter((pl.col("id") * 5 + pl.col("year") * 3) % 11 != 0)

    res = fit(data)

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


def test_repeated_cross_section_attributes() -> None:
    res = fit(
        panel(),
        None,
        repeated_cross_section=True,
        cov_type="cluster",
        cluster="id",
    )

    assert (res.n_obs, res.n_entities, res.n_clusters) == (162, None, 27)


def test_a_boolean_treated_column_is_accepted() -> None:
    res = fit(panel().with_columns(pl.col("d").cast(pl.Boolean)))

    assert res.params == fit(panel()).params


# ── 時点の列 ──────────────────────────────────────────────────────────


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
    dtype = pl.Categorical(pl.Categories("did_binding_reverse"))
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
    base = fit(panel())
    data = convert(panel())

    res = fit(data)

    assert res.params == base.params
    assert res.event_study == base.event_study
    # 時点の値は、元の列の値で返す。
    values = data["year"].unique(maintain_order=True).to_list()
    assert [row["time"] for row in res.calendar_effects] == values[2:]
    assert [row["cohort"] for row in res.cohort_effects] == values[2:5]


def test_a_treatment_time_between_periods_belongs_to_the_next_period() -> None:
    data = panel()
    spaced = data.with_columns(pl.col("year") * 2, pl.col("adopt") * 2 - 1)

    res = fit(spaced)

    assert res.params == fit(data).params
    assert [row["cohort"] for row in res.cohort_effects] == [6, 8, 10]


def test_relative_time_in_values_labels_the_event_study_with_differences() -> (
    None
):
    spaced = panel().with_columns(pl.col("year", "adopt") * 10)

    res = fit(spaced, relative_time="values")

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


# ── 事前トレンド検定 ──────────────────────────────────────────────────


def test_pre_trend_test_returns_the_wald_test_of_the_event_study() -> None:
    res = fit(panel())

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
    close(test.p_value, p_value, label="p_value")


def test_pre_trend_test_lists_the_coefficients_it_leaves_out() -> None:
    # 時点1の値を時点4（基準期）の値にすると、相対時点-4の標準誤差は0になる。
    data = panel().filter(pl.col("adopt").is_null() | (pl.col("adopt") == 5))
    at_base = pl.col("y").filter(pl.col("year") == 4).first().over("id")
    data = data.with_columns(
        pl.when(pl.col("year") == 1).then(at_base).otherwise("y").alias("y")
    )

    test = fit(data).pre_trend_test()

    assert test.relative_times == [-3, -2]
    assert test.excluded == [{"relative_time": -4, "reason": "zero_std_error"}]


def test_pre_trend_test_marks_coefficients_mixed_with_anticipation() -> None:
    times = {1: 2000, 2: 2001, 3: 2002, 4: 2003, 5: 2006, 6: 2007}
    data = panel().with_columns(
        pl.col("year").replace_strict(times),
        pl.col("adopt").replace_strict({3: 2002, 4: 2003, 5: 2006}),
    )

    test = fit(data, anticipation=1, relative_time="values").pre_trend_test()

    assert {"mixed_with_anticipation"} == {
        row["reason"] for row in test.excluded
    }
    assert not set(test.relative_times) & {
        row["relative_time"] for row in test.excluded
    }


def test_overall_att_without_inference_is_none() -> None:
    # 群内の変化がすべて同じで、標準誤差が0になる。
    data = panel().with_columns(
        (
            pl.col("year")
            + pl.when(pl.col("year") >= pl.col("adopt")).then(2).otherwise(0)
        ).alias("y")
    )

    res = fit(data)

    close(res.params[0], 2.0, label="att")
    for values in (
        res.std_errors,
        res.test_stats,
        res.p_values,
        res.conf_lower,
        res.conf_upper,
        res.cov_params[0],
    ):
        assert values == [None]


@pytest.mark.parametrize("roundtrip", [copy.deepcopy, copy.copy])
def test_copies_keep_the_tables_and_the_test(roundtrip) -> None:
    res = fit(_dated(panel(), pl.Date), cov_type="cluster", cluster="cl")

    for other in (roundtrip(res), pickle.loads(pickle.dumps(res))):
        assert other.params == res.params
        assert other.group_time_effects == res.group_time_effects
        assert other.cohort_effects == res.cohort_effects
        assert other.event_study_cov == res.event_study_cov
        assert (
            other.pre_trend_test().statistic == res.pre_trend_test().statistic
        )


# ── エラー（引数とオプション） ────────────────────────────────────────


@pytest.mark.parametrize(
    "option,value",
    [
        ("cov_type", "hc1"),
        ("control_group", "never"),
        ("relative_time", "time"),
    ],
)
def test_unknown_option_values(option: str, value: str) -> None:
    with raises_error(
        ErrorCode.OPTION_UNKNOWN_VALUE, option=option, value=value
    ):
        fit(panel(), **{option: value})


def test_negative_anticipation() -> None:
    with raises_error(ErrorCode.ANTICIPATION_NEGATIVE, value=-1):
        fit(panel(), anticipation=-1)


def test_entity_none_needs_repeated_cross_section() -> None:
    with raises_error(ErrorCode.REPEATED_CROSS_SECTION_REQUIRED):
        fit(panel(), entity=None)
    with raises_error(
        ErrorCode.OPTION_UNUSED, option="repeated_cross_section"
    ):
        fit(panel(), repeated_cross_section=True)


def test_cluster_options() -> None:
    with raises_error(ErrorCode.CLUSTER_REQUIRED):
        fit(panel(), cov_type="cluster")
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        fit(panel(), cluster="cl")


@pytest.mark.parametrize(
    "roles",
    [
        ("y", "y", "adopt", "id", "year"),
        ("y", "d", "d", "id", "year"),
        ("y", "d", "year", "id", "year"),
        ("y", "d", "adopt", "year", "year"),
        ("y", "d", "adopt", "id", "id"),
        ("y", "id", "adopt", "id", "year"),
    ],
)
def test_the_same_column_cannot_have_two_roles(roles: tuple) -> None:
    with raises_error(ErrorCode.ROLE_COLUMN_OVERLAP):
        _lib.fit_did(panel(), *roles, _lib.DIDOptions())


def test_settings_are_reported_before_the_data() -> None:
    not_binary = panel().with_columns(pl.col("d") + 2)
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE):
        fit(not_binary, confidence_level=2.0)
    # 使われないオプションは、必須の指定の欠落より先。
    with raises_error(ErrorCode.OPTION_UNUSED, option="cluster"):
        fit(panel(), entity=None, cluster="cl")


# ── エラー（データ） ──────────────────────────────────────────────────


_COLUMNS = [
    ("y", "y"),
    ("d", "treated"),
    ("adopt", "treatment_time"),
    ("id", "entity"),
    ("year", "time"),
    ("cl", "cluster"),
]
_CLUSTERED = {"cov_type": "cluster", "cluster": "cl"}


def _with_first(
    data: pl.DataFrame, column: str, value: object
) -> pl.DataFrame:
    """`column`の最初の行を`value`にする。"""
    return data.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(value))
        .otherwise(column)
        .alias(column)
    )


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_missing_columns(column: str, argument: str) -> None:
    with raises_error(
        ErrorCode.COLUMN_NOT_FOUND, column=column, argument=argument
    ):
        fit(panel().drop(column), **_CLUSTERED)


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_missing_values(column: str, argument: str) -> None:
    # 処置群の行の`treatment_time`の欠損は別の`code`。
    if column == "adopt":
        data = panel().filter(pl.col("d") == 1)
        with raises_error(
            ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, argument=argument
        ):
            fit(
                pl.concat(
                    [
                        _with_first(data, column, None),
                        panel().filter(pl.col("d") == 0),
                    ]
                )
            )
        return
    with raises_error(
        ErrorCode.COLUMN_CONTAINS_NULL, column=column, argument=argument
    ):
        fit(_with_first(panel(), column, None), **_CLUSTERED)


@pytest.mark.parametrize("column", ["y", "d", "year"])
def test_non_finite_values(column: str) -> None:
    data = panel().with_columns(pl.col(column).cast(pl.Float64))
    if column == "year":
        data = data.with_columns(pl.col("adopt").cast(pl.Float64))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column=column):
        fit(_with_first(data, column, float("inf")))


@pytest.mark.parametrize("column,argument", _COLUMNS)
def test_unusable_dtypes(column: str, argument: str) -> None:
    data = panel().with_columns(pl.concat_list(column).alias(column))
    with raises_error(
        ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column=column, argument=argument
    ):
        fit(data, **_CLUSTERED)


@pytest.mark.parametrize("column", ["id", "cl", "year"])
def test_blank_labels(column: str) -> None:
    columns = ["year", "adopt"] if column == "year" else [column]
    data = panel().with_columns(pl.col(columns).cast(pl.String))
    with raises_error(ErrorCode.COLUMN_BLANK_LABEL, column=column, row=0):
        fit(_with_first(data, column, " "), **_CLUSTERED)


def test_outcome_out_of_the_supported_magnitude() -> None:
    with raises_error(ErrorCode.COLUMN_MAGNITUDE_OUT_OF_RANGE, column="y"):
        fit(panel().with_columns(pl.col("y") * 1e80))


def test_any_value_on_a_control_row_is_rejected_as_not_null() -> None:
    floats = panel().with_columns(pl.col("year", "adopt").cast(pl.Float64))
    with raises_error(ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS):
        fit(floats.with_columns(pl.col("adopt").fill_null(float("nan"))))
    labels = _labelled(panel(), pl.String)
    with raises_error(ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS):
        fit(labels.with_columns(pl.col("adopt").fill_null("")))


def test_enum_columns_need_the_same_categories() -> None:
    data = _reverse_labelled(panel())
    wider = pl.Enum([*"fedcba", "z"])
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        dtype="Enum",
        time_dtype="Enum",
    ):
        fit(data.with_columns(pl.col("adopt").cast(pl.String).cast(wider)))


def test_values_that_cannot_be_counted_are_rejected() -> None:
    data = panel().with_columns(
        pl.col("year", "adopt").replace_strict(
            {1: -(2**63), 2: 0, 3: 1, 4: 2, 5: 3, 6: 2**63 - 1}
        )
    )
    with raises_error(ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED):
        fit(data, relative_time="values")
    assert fit(data).params == fit(panel()).params


def test_cluster_column_errors() -> None:
    with raises_error(ErrorCode.CLUSTER_COUNT_TOO_SMALL):
        fit(panel().with_columns(pl.lit(1).alias("cl")), **_CLUSTERED)
    varying = panel().with_columns(pl.col("year").alias("cl"))
    with raises_error(ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="cl"):
        fit(varying, **_CLUSTERED)
    with raises_error(ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="d"):
        fit(_with_first(panel().with_columns(pl.col("d") * 0 + 1), "d", 0))


def test_outcome_and_time_values() -> None:
    data = panel()
    first = pl.int_range(pl.len()) == 0
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="y"):
        fit(
            data.with_columns(
                pl.when(first).then(float("nan")).otherwise("y").alias("y")
            )
        )
    with raises_error(ErrorCode.COLUMN_CONTAINS_NULL, column="year"):
        fit(
            data.with_columns(
                pl.when(first).then(None).otherwise("year").alias("year")
            )
        )
    with raises_error(ErrorCode.COLUMN_UNSUPPORTED_DTYPE, column="year"):
        fit(data.with_columns(pl.col("year") > 3))


def test_treatment_time_values() -> None:
    data = panel()
    floats = data.with_columns(pl.col("year", "adopt").cast(pl.Float64))
    with raises_error(ErrorCode.COLUMN_NON_FINITE, column="adopt", row=48):
        fit(
            floats.with_columns(
                pl.when(pl.int_range(pl.len()) == 48)
                .then(float("nan"))
                .otherwise("adopt")
                .alias("adopt")
            )
        )
    labels = _labelled(data, pl.String)
    with raises_error(ErrorCode.COLUMN_BLANK_LABEL, column="adopt", row=48):
        fit(
            labels.with_columns(
                pl.when(pl.int_range(pl.len()) == 48)
                .then(pl.lit(" "))
                .otherwise("adopt")
                .alias("adopt")
            )
        )
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        column="adopt",
        dtype="i32",
        time_column="year",
        time_dtype="i64",
    ):
        fit(data.with_columns(pl.col("adopt").cast(pl.Int32)))
    # 時間単位だけが違う`Datetime`は、単位まで表示する。
    dated = _dated(data, pl.Datetime("us"))
    with raises_error(
        ErrorCode.TREATMENT_TIME_DTYPE_MISMATCH,
        dtype="Datetime(ms)",
        time_dtype="Datetime(us)",
    ):
        fit(dated.with_columns(pl.col("adopt").cast(pl.Datetime("ms"))))
    with raises_error(ErrorCode.RELATIVE_TIME_VALUES_UNSUPPORTED):
        fit(_dated(data, pl.Date), relative_time="values")


def test_treatment_indicator_and_time_must_agree() -> None:
    data = panel()
    with raises_error(ErrorCode.TREATMENT_INDICATOR_NOT_BINARY, row=0):
        fit(data.with_columns(pl.col("d") + 2))
    with raises_error(ErrorCode.TREATED_GROUP_EMPTY):
        fit(
            data.with_columns(
                pl.lit(0).alias("d"), pl.lit(None).alias("adopt")
            )
        )
    with raises_error(ErrorCode.COLUMN_NULL_ON_SELECTED_ROWS, column="adopt"):
        fit(data.with_columns(pl.lit(None).alias("adopt")))
    with raises_error(
        ErrorCode.COLUMN_NOT_NULL_ON_UNSELECTED_ROWS, column="adopt", row=0
    ):
        fit(data.with_columns(pl.col("adopt").fill_null(3)))
    with raises_error(ErrorCode.TREATMENT_TIME_AFTER_LAST_PERIOD):
        fit(data.with_columns(pl.col("adopt") + 10))


def test_panel_structure() -> None:
    data = panel()
    with raises_error(ErrorCode.COLUMN_VARIES_WITHIN_ENTITY, column="adopt"):
        fit(
            data.with_columns(
                pl.when(pl.int_range(pl.len()) == 49)
                .then(4)
                .otherwise("adopt")
                .alias("adopt")
            )
        )
    with raises_error(ErrorCode.TIME_DUPLICATED_WITHIN_ENTITY, column="year"):
        fit(pl.concat([data, data.head(1)]))
    with raises_error(ErrorCode.TREATED_OBSERVATIONS_WITHOUT_BASE_PERIOD):
        fit(data, anticipation=2)
    with raises_error(ErrorCode.NEVER_TREATED_GROUP_EMPTY):
        fit(data.filter(pl.col("d") == 1))
    with raises_error(ErrorCode.POST_TREATMENT_EFFECTS_NOT_ESTIMABLE):
        fit(
            data.filter(
                (pl.col("d") == 0) | (pl.col("year") < pl.col("adopt"))
            ).with_columns(pl.col("adopt").replace_strict({3: 6, 4: 6, 5: 6}))
        )


def test_confidence_level() -> None:
    with raises_error(ErrorCode.CONFIDENCE_LEVEL_OUT_OF_RANGE, value=1.0):
        fit(panel(), confidence_level=1.0)


def test_pre_trend_test_errors() -> None:
    data = panel()
    short = data.filter(
        pl.col("adopt").is_null() | (pl.col("adopt") == 3)
    ).filter(pl.col("year") >= 2)
    with raises_error(ErrorCode.PRE_TREND_PERIODS_EMPTY):
        fit(short).pre_trend_test()

    one_period = short.filter(pl.col("year") <= 3).with_columns(
        pl.when(pl.col("year") == 2).then(0.0).otherwise("y").alias("y")
    )
    one_period = pl.concat(
        [
            one_period.filter(pl.col("year") == 2).with_columns(
                pl.lit(1, dtype=pl.Int64).alias("year")
            ),
            one_period,
        ]
    )
    with raises_error(
        ErrorCode.PRE_TREND_COEFFICIENTS_ALL_EXCLUDED,
        relative_times=["-2"],
    ):
        fit(one_period).pre_trend_test()

    with raises_error(
        ErrorCode.PRE_TREND_COVARIANCE_SINGULAR, n_coefficients=3, n_units=3
    ):
        fit(
            data.with_columns(pl.col("id") % 3),
            entity=None,
            repeated_cross_section=True,
            cov_type="cluster",
            cluster="id",
        ).pre_trend_test()
