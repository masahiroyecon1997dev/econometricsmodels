"""FE/FEIV/FEIV/REの必須引数`effects`（個体・時点の列のリスト）の検証と意味のテスト。

`effects`は、REが1〜2要素、FEが1〜5要素のリストで、1要素が1-way、2要素が2-way
（`effects[0]`が個体、`effects[1]`が時点）、FEの3要素以上が高次元の固定効果。
`effects`の列はクラスター列として暗黙には使わない。2要素の順序は
バランスパネルではモデルが対称で検証では検出できないため、入れ替えたときの結果の
対応をここで固定する。列の型の規則（`effects[0]`は同一性だけのキー、`effects[1]`は
時点のキー）は`test_key_columns.py`・`test_input_dtypes.py`が見る。
"""

from __future__ import annotations

import random

import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close, assert_dict_differs
from _errors import raises_error
from _helpers import effects_by_label, levels_to_dict
from _tolerances import TOLERANCES
from econometricsmodels import (
    FE,
    FEIV,
    RE,
    FEIVOptions,
    FEOptions,
    REOptions,
)

N_ENTITIES = 8
N_PERIODS = 5


_TOL = TOLERANCES["effects_argument"]
RTOL_INVARIANT = _TOL["rtol_invariant"]
MIN_REL_CLUSTER_EFFECT = _TOL["min_rel_cluster_effect"]


def _assert_same_inference(ours, ref) -> None:
    """係数と標準誤差が`effects`の並びによらず一致する。"""
    for field in ("params", "std_errors"):
        assert_dict_close(
            getattr(ours, field),
            getattr(ref, field),
            field,
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    """個体8×時点5のバランスパネル（個体効果・時点効果あり）。"""
    rng = random.Random(7)
    entity_effect = [rng.gauss(0, 1) for _ in range(N_ENTITIES)]
    period_effect = [rng.gauss(0, 0.5) for _ in range(N_PERIODS)]
    rows = []
    for i in range(N_ENTITIES):
        for t in range(N_PERIODS):
            x1 = rng.gauss(0, 1)
            x2 = rng.gauss(0, 1)
            y = (
                1.0
                + 2.0 * x1
                - 1.0 * x2
                + entity_effect[i]
                + period_effect[t]
                + rng.gauss(0, 0.3)
            )
            rows.append((f"e{i}", t, f"g{i % 3}", x1, x2, y))
    return pl.DataFrame(
        rows,
        schema=["firm", "year", "group", "x1", "x2", "y"],
        orient="row",
    )


MODELS = [("FE", FE), ("RE", RE)]


def _fit(model, df, effects, **options):
    options_cls = FEOptions if model is FE else REOptions
    return model(
        df,
        y="y",
        x=["x1", "x2"],
        effects=effects,
        options=options_cls(**options),
    ).fit()


# ── 型 ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_effects_must_be_a_list_of_column_names(name, model, panel):
    with pytest.raises(TypeError, match="effects must be a list"):
        model(panel, y="y", x=["x1"], effects="firm").fit()  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="effects"):
        model(panel, y="y", x=["x1"], effects=["firm", 1]).fit()  # type: ignore[list-item]


# ── 列数・重複・他の役割との重複 ─────────────────────────────────────────


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_empty_effects_raises(name, model, panel):
    with raises_error("ROLE_EMPTY", argument="effects"):
        _fit(model, panel, [])


def test_re_rejects_three_effects(panel):
    with raises_error(
        "EFFECTS_TOO_MANY", model="RE", n_columns=3, max_columns=2
    ):
        _fit(RE, panel, ["firm", "year", "group"])


def test_fe_accepts_three_effects(panel):
    results = _fit(FE, panel, ["firm", "year", "group"])
    assert list(results.n_groups) == ["firm", "year", "group"]


def test_fe_rejects_more_than_five_effects(panel):
    columns = ["firm", "year", "group", "x1", "x2", "y"]
    with raises_error(
        "EFFECTS_TOO_MANY", model="FE", n_columns=6, max_columns=5
    ):
        _fit(FE, panel, columns)


@pytest.mark.parametrize(
    ("name", "model", "effects"),
    [
        ("FE", FE, ["firm", "firm", "year", "g", "h", "i"]),
        ("RE", RE, ["firm", "firm", "year"]),
    ],
)
def test_too_many_effects_is_reported_before_other_checks(
    name, model, effects, panel
):
    """列数の検査は列の役割の検査より先（重複があっても列数のエラー）。"""
    with raises_error("EFFECTS_TOO_MANY", model=name):
        _fit(model, panel, effects)


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_duplicate_effects_raise(name, model, panel):
    with raises_error(
        "ROLE_DUPLICATE_COLUMN", column="firm", argument="effects"
    ):
        _fit(model, panel, ["firm", "firm"])


@pytest.mark.parametrize(("name", "model"), MODELS)
@pytest.mark.parametrize("column", ["y", "x1"])
def test_effects_overlapping_y_or_x_raise(name, model, panel, column):
    # 先に宣言された役割（`y`、次いで`x`の側）が`argument`、`effects`が相手になる。
    with raises_error(
        "ROLE_COLUMN_OVERLAP",
        column=column,
        argument="y" if column == "y" else "x",
        other_argument="effects",
    ):
        _fit(model, panel, ["firm", column])


# ── 1要素と2要素 ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_n_groups_has_one_entry_per_effect_in_order(name, model, panel):
    one_way = _fit(model, panel, ["firm"])
    two_way = _fit(model, panel, ["firm", "year"])
    swapped = _fit(model, panel, ["year", "firm"])

    assert one_way.n_groups == {"firm": N_ENTITIES}
    assert two_way.n_groups == {"firm": N_ENTITIES, "year": N_PERIODS}
    assert list(swapped.n_groups) == ["year", "firm"]


def test_fixed_effects_are_keyed_by_the_effects_columns(panel):
    one_way = effects_by_label(_fit(FE, panel, ["firm"]))
    two_way = effects_by_label(_fit(FE, panel, ["firm", "year"]))

    assert list(one_way) == ["firm"]
    assert len(one_way["firm"]) == N_ENTITIES
    assert list(two_way) == ["firm", "year"]
    assert len(two_way["firm"]) == N_ENTITIES
    assert len(two_way["year"]) == N_PERIODS


# ── クラスター列 ──────────────────────────────────────────────────────


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_the_cluster_column_is_never_taken_from_effects(name, model, panel):
    """`cluster`の省略は`effects`の列で補わない。案内の例は`effects`の1つ目の列名。"""
    with raises_error("CLUSTER_REQUIRED", setting="cov_type", example="year"):
        _fit(model, panel, ["year", "firm"], cov_type="cluster")


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_clustering_on_an_effect_column_follows_the_named_column(
    name, model, panel
):
    """`cluster`に名指しした効果の列でクラスタリングする。クラスターの列はどの係数の
    標準誤差にも効くので、全ての係数で`firm`と`year`のクラスターの値が違うことを求める。"""
    on_first = _fit(
        model, panel, ["firm", "year"], cov_type="cluster", cluster="firm"
    )
    on_second = _fit(
        model, panel, ["firm", "year"], cov_type="cluster", cluster="year"
    )

    assert_dict_differs(
        on_first.std_errors,
        on_second.std_errors,
        "cluster=firm vs year/std_errors",
        min_rel=MIN_REL_CLUSTER_EFFECT,
    )


# ── 2要素の順序 ───────────────────────────────────────────────────────


def test_fe_two_way_coefficients_do_not_depend_on_the_order(panel):
    forward = _fit(FE, panel, ["firm", "year"])
    reverse = _fit(FE, panel, ["year", "firm"])

    _assert_same_inference(forward, reverse)
    assert forward.df_resid == reverse.df_resid


def test_fe_two_way_order_does_not_change_the_clustered_std_errors(panel):
    options = {"cov_type": "cluster", "cluster": "firm"}
    forward = _fit(FE, panel, ["firm", "year"], **options)
    reverse = _fit(FE, panel, ["year", "firm"], **options)

    _assert_same_inference(forward, reverse)


def test_re_two_way_order_swaps_the_entity_and_time_components(panel):
    """REの2要素は順序に意味がある: 入れ替えると個体側と時点側の成分が入れ替わる。"""
    forward = _fit(RE, panel, ["firm", "year"], cov_type="classical")
    reverse = _fit(RE, panel, ["year", "firm"], cov_type="classical")

    for ours, swapped in (
        ("sigma2_u", "sigma2_lambda"),
        ("sigma2_lambda", "sigma2_u"),
    ):
        assert_close(
            getattr(forward, ours),
            getattr(reverse, swapped),
            f"{ours} vs swapped {swapped}",
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
    for ours, swapped in (
        ("theta_entity", "theta_time"),
        ("theta_time", "theta_entity"),
    ):
        assert_dict_close(
            levels_to_dict(getattr(forward, ours)),
            levels_to_dict(getattr(reverse, swapped)),
            f"{ours} vs swapped {swapped}",
            rtol=RTOL_INVARIANT,
            atol=0.0,
        )
    assert_dict_close(
        forward.params,
        reverse.params,
        "params",
        rtol=RTOL_INVARIANT,
        atol=0.0,
    )


# ── FEIV ────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def panel_iv(panel) -> pl.DataFrame:
    """`panel`に、`x1`の操作変数`z`（`x1`と`x2`の関数）を足したもの。"""
    return panel.with_columns(z=pl.col("x1") * 0.8 + pl.col("x2") ** 2)


def _fit_iv(df, effects, **options):
    return FEIV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z"],
        effects=effects,
        options=FEIVOptions(**options),
    ).fit()


def test_fe_iv_effects_must_be_a_list_of_column_names(panel_iv):
    with pytest.raises(TypeError, match="effects must be a list"):
        _fit_iv(panel_iv, "firm")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="effects"):
        _fit_iv(panel_iv, ["firm", 1])  # type: ignore[list-item]


def test_fe_iv_empty_effects_raises(panel_iv):
    with raises_error("ROLE_EMPTY", argument="effects"):
        _fit_iv(panel_iv, [])


def test_fe_iv_accepts_up_to_five_effects(panel_iv):
    assert list(_fit_iv(panel_iv, ["firm", "year"]).n_groups) == [
        "firm",
        "year",
    ]
    assert list(_fit_iv(panel_iv, ["firm", "year", "group"]).n_groups) == [
        "firm",
        "year",
        "group",
    ]


def test_fe_iv_rejects_more_than_five_effects(panel_iv):
    columns = ["firm", "year", "group", "x1", "x2", "y"]
    with raises_error(
        "EFFECTS_TOO_MANY", model="FEIV", n_columns=6, max_columns=5
    ):
        _fit_iv(panel_iv, columns)


def test_fe_iv_duplicate_effects_raise(panel_iv):
    with raises_error(
        "ROLE_DUPLICATE_COLUMN", column="firm", argument="effects"
    ):
        _fit_iv(panel_iv, ["firm", "firm"])


def test_fe_iv_effects_overlapping_a_role_raise(panel_iv):
    with raises_error("ROLE_COLUMN_OVERLAP", column="x1"):
        _fit_iv(panel_iv, ["firm", "x1"])


def test_fe_iv_effects_order_changes_only_labels(panel_iv):
    """`effects`の順序を入れ替えても係数は同じで、`n_groups`の並びは`effects`の順。"""
    one = _fit_iv(panel_iv, ["firm", "year"])
    other = _fit_iv(panel_iv, ["year", "firm"])
    assert list(other.n_groups) == ["year", "firm"]
    assert_dict_close(
        other.params, one.params, "params", rtol=RTOL_INVARIANT, atol=0.0
    )


# ── FEIV ───────────────────────────────────────────────────────────────


def _fit_gmm(df, effects, **options):
    return FEIV(
        df,
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z"],
        effects=effects,
        options=FEIVOptions(estimator="gmm", **options),
    ).fit()


def test_fe_iv_gmm_effects_must_be_a_list_of_column_names(panel_iv):
    with pytest.raises(TypeError, match="effects must be a list"):
        _fit_gmm(panel_iv, "firm")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="effects"):
        _fit_gmm(panel_iv, ["firm", 1])  # type: ignore[list-item]


def test_fe_iv_gmm_empty_effects_raises(panel_iv):
    with raises_error("ROLE_EMPTY", argument="effects"):
        _fit_gmm(panel_iv, [])


def test_fe_iv_gmm_accepts_up_to_five_effects(panel_iv):
    assert list(_fit_gmm(panel_iv, ["firm", "year"]).n_groups) == [
        "firm",
        "year",
    ]
    assert list(_fit_gmm(panel_iv, ["firm", "year", "group"]).n_groups) == [
        "firm",
        "year",
        "group",
    ]


def test_fe_iv_gmm_rejects_more_than_five_effects(panel_iv):
    columns = ["firm", "year", "group", "x1", "x2", "y"]
    with raises_error(
        "EFFECTS_TOO_MANY", model="FEIV", n_columns=6, max_columns=5
    ):
        _fit_gmm(panel_iv, columns)


def test_fe_iv_gmm_duplicate_effects_raise(panel_iv):
    with raises_error(
        "ROLE_DUPLICATE_COLUMN", column="firm", argument="effects"
    ):
        _fit_gmm(panel_iv, ["firm", "firm"])


def test_fe_iv_gmm_effects_overlapping_a_role_raise(panel_iv):
    with raises_error("ROLE_COLUMN_OVERLAP", column="x1"):
        _fit_gmm(panel_iv, ["firm", "x1"])


def test_fe_iv_gmm_effects_order_changes_only_labels(panel_iv):
    """`effects`の順序を入れ替えても係数は同じで、`n_groups`の並びは`effects`の順。"""
    one = _fit_gmm(panel_iv, ["firm", "year"])
    other = _fit_gmm(panel_iv, ["year", "firm"])
    assert list(other.n_groups) == ["year", "firm"]
    assert_dict_close(
        other.params, one.params, "params", rtol=RTOL_INVARIANT, atol=0.0
    )


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_fe_iv_never_takes_the_cluster_column_from_effects(
    panel_iv, estimator
):
    fit = _fit_iv if estimator == "2sls" else _fit_gmm
    with raises_error("CLUSTER_REQUIRED", setting="cov_type", example="year"):
        fit(panel_iv, ["year", "firm"], cov_type="cluster")


def test_fe_iv_gmm_cluster_weight_needs_the_cluster_column(panel_iv):
    with raises_error(
        "CLUSTER_REQUIRED", setting="gmm_weight_type", example="year"
    ):
        _fit_gmm(panel_iv, ["year", "firm"], gmm_weight_type="cluster")
