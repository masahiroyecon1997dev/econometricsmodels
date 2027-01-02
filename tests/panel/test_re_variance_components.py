"""REの分散成分（`sigma2_*`）と準偏差変換の重み（`theta*`）の公開値のテスト。

参照実装（linearmodels・plm）との数値照合は`test_re_reference.py`・
`test_re_time_invariant.py`・`test_re_two_way_reference.py`が担う。ここでは、行の順序に
よらず重みが正しいエンティティに結び付くこと、IDのdtypeごとのキー、
`cov_type`などのオプションに値が依存しないこと、0への切り上げ・退化ケース、
使わない側が`None`になることを確認する。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from _assertions import assert_close, assert_dict_close
from _errors import raises_error
from _helpers import levels_to_dict
from _tolerances import TOLERANCES
from econometricsmodels import FE, RE, ErrorCode, REOptions

_TOL = TOLERANCES["re_variance_components"]
RTOL_IDENTITY = _TOL["rtol_identity"]
RTOL_GLS = _TOL["rtol_gls"]
RTOL_FE_LIMIT = _TOL["rtol_fe_limit"]


def _assert_params_match(res, beta) -> None:
    """`const`・`x`の係数が、手で準偏差変換した回帰の係数`beta`と一致する。"""
    assert_dict_close(
        res.params,
        dict(zip(("const", "x"), beta, strict=True)),
        "params",
        rtol=RTOL_GLS,
        atol=0.0,
    )


def _panel(
    seed: int,
    n_entities: int = 8,
    n_periods: int = 5,
    *,
    entity_sd: float = 0.0,
    time_sd: float = 3.0,
    noise_sd: float = 1.0,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    e = np.repeat(np.arange(n_entities), n_periods)
    t = np.tile(np.arange(n_periods), n_entities)
    a = rng.normal(size=n_entities) * entity_sd
    g = rng.normal(size=n_periods) * time_sd
    x = rng.normal(size=n_entities * n_periods)
    y = 1 + x + a[e] + g[t] + noise_sd * rng.normal(size=len(x))
    return pl.DataFrame(
        {"entity": [f"e{i}" for i in e], "time": t, "y": y, "x": x}
    )


def _fit(df, *, two_way=False, **options):
    return RE(
        df,
        y="y",
        x=["x"],
        effects=["entity", "time"] if two_way else ["entity"],
        options=REOptions(**options),
    ).fit()


def test_theta_is_attached_to_the_right_entity_on_an_unsorted_unbalanced_panel():
    """行がエンティティ順でなく、観測数も違うパネルでも、`theta[id]`は
    そのエンティティの観測数`T_i`から`1 - sqrt(σ_ε² / (T_i·σ_u² + σ_ε²))`で
    決まる値になる（出現順と辞書順が食い違う`b`・`a`・`c`）。"""
    rng = np.random.default_rng(5)
    labels = ["b", "b", "a", "a", "a", "a", "a", "c", "c", "c", "b", "a", "c"]
    counts = {k: labels.count(k) for k in "abc"}
    n = len(labels)
    effect = {"a": 5.0, "b": -5.0, "c": 1.0}
    x = rng.normal(size=n)
    y = 1 + x + np.array([effect[k] for k in labels]) + rng.normal(size=n)
    df = pl.DataFrame({"entity": labels, "y": y, "x": x})
    res = _fit(df, cov_type="classical")

    assert list(levels_to_dict(res.theta_entity)) == ["a", "b", "c"]
    for entity, theta in levels_to_dict(res.theta_entity).items():
        want = 1.0 - np.sqrt(
            res.sigma2_eps / (counts[entity] * res.sigma2_u + res.sigma2_eps)
        )
        assert_close(
            theta, want, f"theta_entity/{entity}", rtol=RTOL_IDENTITY, atol=0.0
        )
    assert (
        len(set(levels_to_dict(res.theta_entity).values())) == 3
    )  # T_iが違えばθ_iも違う


@pytest.mark.parametrize(
    "ids",
    [
        list(range(1, 13)),
        [f"unit{i}" for i in (1, 2, 10, 11, 3, 12, 4, 5, 6, 7, 8, 9)],
    ],
    ids=["integer", "string"],
)
def test_theta_table_lists_the_entity_ids_in_the_order_of_their_dtype(ids):
    """`theta_entity`の水準は元の型のIDで、値の順に並ぶ（整数は`2`が`10`より前、
    文字列は辞書順で`"unit10"`が`"unit2"`より前）。"""
    rng = np.random.default_rng(1)
    rows = [(i, t) for i in ids for t in range(4)]
    n = len(rows)
    x = rng.normal(size=n)
    df = pl.DataFrame(
        {
            "entity": [r[0] for r in rows],
            "y": 1 + x + rng.normal(size=n),
            "x": x,
        }
    )
    res = _fit(df, cov_type="classical")

    assert res.theta_entity["entity"].dtype == df["entity"].dtype
    assert res.theta_entity["entity"].to_list() == sorted(ids)
    assert (
        len(levels_to_dict(res.theta_entity))
        == res.n_groups["entity"]
        == len(ids)
    )
    assert all(
        isinstance(v, float) for v in levels_to_dict(res.theta_entity).values()
    )


@pytest.mark.parametrize(
    "options",
    [
        {"cov_type": "classical"},
        {"cov_type": "hc1"},
        {"cov_type": "cluster", "cluster": "time"},
        {"cov_type": "dk", "dk_time": "time", "dk_bandwidth": 1},
        {"cov_type": "classical", "confidence_level": 0.9},
    ],
)
def test_variance_components_do_not_depend_on_inference_options(options):
    df = _panel(2, entity_sd=1.0, time_sd=1.0)
    base = _fit(df, two_way=True, cov_type="classical")
    res = _fit(df, two_way=True, **options)
    for name in (
        "sigma2_eps",
        "sigma2_u",
        "sigma2_lambda",
    ):
        assert getattr(res, name) == getattr(base, name), name
    for name in ("theta_entity", "theta_time"):
        assert getattr(res, name).equals(getattr(base, name)), name


def test_two_way_with_only_the_time_variance_keeps_only_the_time_weight():
    """`σ_u² = 0`・`σ_λ² > 0`なら`θ₁ = 0`・`θ₃ = 0`・`θ₂ > 0`で、変換は時点平均
    だけを引く（時点効果だけのRE）。係数は`y - θ₂ȳ.ₜ`・`x - θ₂x̄.ₜ`への最小二乗と一致する。"""
    df = _panel(0)
    res = _fit(df, two_way=True, cov_type="classical")
    assert res.sigma2_u == 0.0
    assert res.sigma2_lambda > 0.0
    assert set(levels_to_dict(res.theta_entity).values()) == {0.0}
    (th,) = set(levels_to_dict(res.theta_time).values())
    assert th > 0.0

    y = (
        df["y"].to_numpy()
        - th
        * df.select(pl.col("y").mean().over("time")).to_series().to_numpy()
    )
    x = (
        df["x"].to_numpy()
        - th
        * df.select(pl.col("x").mean().over("time")).to_series().to_numpy()
    )
    design = np.column_stack([np.full(df.height, 1 - th), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    _assert_params_match(res, beta)


def test_two_way_with_only_the_entity_variance_keeps_only_the_entity_weight():
    df = _panel(3, entity_sd=3.0, time_sd=0.0)
    res = _fit(df, two_way=True, cov_type="classical")
    assert res.sigma2_lambda == 0.0
    assert res.sigma2_u > 0.0
    assert set(levels_to_dict(res.theta_time).values()) == {0.0}
    (th,) = set(levels_to_dict(res.theta_entity).values())
    assert th > 0.0
    # 変換は個体平均だけを引く（個体効果だけのRE）。係数は変換後の回帰と一致する。
    y = (
        df["y"].to_numpy()
        - th
        * df.select(pl.col("y").mean().over("entity")).to_series().to_numpy()
    )
    x = (
        df["x"].to_numpy()
        - th
        * df.select(pl.col("x").mean().over("entity")).to_series().to_numpy()
    )
    beta = np.linalg.lstsq(
        np.column_stack([np.full(df.height, 1 - th), x]), y, rcond=None
    )[0]
    _assert_params_match(res, beta)


def test_one_way_negative_estimate_is_raised_to_zero():
    """個体効果の無いデータで`σ_u²`の推定が負になると0に切り上げ、`θ_i`はすべて0
    （変換なし）で、係数はpooled OLSと一致する。"""
    df = _panel(0, entity_sd=0.0, time_sd=0.0)
    res = _fit(df, cov_type="classical")
    assert res.sigma2_u == 0.0
    assert set(levels_to_dict(res.theta_entity).values()) == {0.0}
    x = df["x"].to_numpy()
    ols = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), x]), df["y"].to_numpy(), rcond=None
    )[0]
    assert_close(res.params["x"], ols[1], "params/x", rtol=RTOL_GLS, atol=0.0)


def test_one_way_with_only_dk_time_has_no_time_weights():
    res = _fit(_panel(5), cov_type="dk", dk_time="time", dk_bandwidth=1)
    assert res.sigma2_lambda is None
    assert res.theta_time is None


def test_two_way_weights_are_given_per_group():
    """バランスパネルの2-wayは、`theta_entity`・`theta_time`の全ての水準が同じ値。"""
    res = _fit(_panel(5, entity_sd=1.0), two_way=True, cov_type="classical")
    assert len(levels_to_dict(res.theta_entity)) == res.n_groups["entity"]
    assert len(levels_to_dict(res.theta_time)) == res.n_groups["time"]
    assert len(set(levels_to_dict(res.theta_entity).values())) == 1
    assert len(set(levels_to_dict(res.theta_time).values())) == 1
    assert all(
        isinstance(v, float)
        for v in (res.sigma2_eps, res.sigma2_u, res.sigma2_lambda)
    )


def test_two_way_without_regressors_that_vary_in_both_dimensions():
    """2-way within変換後に分散のある列が無くても（内部のFEの説明変数が0個）、
    `σ_ε²`は2-way within変換した`y`の残差平方和を`(N-1)(T-1)`で割った値になる。"""
    df = _panel(6, entity_sd=1.0, time_sd=1.0).with_columns(
        xi=pl.col("entity").str.slice(1).cast(pl.Float64) * 0.7
    )
    res = RE(
        df,
        y="y",
        x=["xi"],
        effects=["entity", "time"],
        options=REOptions(cov_type="classical"),
    ).fit()
    y = df["y"].to_numpy().reshape(8, 5)
    within = y - y.mean(axis=1, keepdims=True) - y.mean(axis=0) + y.mean()
    want = float((within**2).sum()) / ((8 - 1) * (5 - 1))
    assert_close(
        res.sigma2_eps, want, "sigma2_eps", rtol=RTOL_IDENTITY, atol=0.0
    )


def test_tiny_error_variance_gives_theta_close_to_one_or_a_perfect_fit():
    """誤差分散が極小でも、`θ ≈ 1`で成功する。完全に当てはまる極限
    （`σ_ε² ≈ 1e-18`）では、分散成分を求めるwithin回帰の残差が総平方和の
    `k * epsilon`倍以下になり、完全フィット（`PERFECT_FIT`）として止まる。"""
    ok = _fit(
        _panel(1, entity_sd=1.0, time_sd=0.0, noise_sd=1e-6),
        cov_type="classical",
    )
    assert 0.9999 < min(levels_to_dict(ok.theta_entity).values()) < 1.0
    with raises_error(
        ErrorCode.PERFECT_FIT,
        stage="VARIANCE_COMPONENT_WITHIN_REGRESSION",
    ):
        _fit(
            _panel(1, entity_sd=1.0, time_sd=0.0, noise_sd=1e-9),
            cov_type="classical",
        )


def test_noise_just_above_the_perfect_fit_threshold_estimates_the_within_slope():
    """完全フィットの閾値（残差の標準偏差が個体内のyの約`3e-8`倍）のすぐ上では、`σ_ε²`が
    極小で`θ ≈ 1`となり、最終回帰の準偏差変換した定数列`1 - θ`は他の列より桁違いに小さい。
    これは単位の違いにすぎず（列を共線にはしない）、全体のWald/F検定は相関スケール化した部分
    行列で判定するので失敗しない。`θ → 1`のRE推定は個体内（FE）推定に収束するため、傾きは
    FEと一致する。この帯の下は`PERFECT_FIT`、上（`1e-7`以上）も通常どおり推定できる。"""
    for seed in (1, 2, 3, 4):
        df = _panel(seed, entity_sd=1.0, time_sd=0.0, noise_sd=3e-8)
        res = _fit(df, cov_type="classical")
        fe = FE(df, y="y", x=["x"], effects=["entity"]).fit()
        assert min(levels_to_dict(res.theta_entity).values()) > 1 - 1e-6
        assert_close(
            res.params["x"],
            fe.params["x"],
            "params/x",
            rtol=RTOL_FE_LIMIT,
            atol=0.0,
        )
        # 標準誤差・F統計量はREとFEで自由度と定数列の扱いが違い、一致を期待できない
        # （標準誤差で約10〜40%）ため、有限であることだけを確かめる。
        assert np.isfinite(res.f_statistic)
        assert np.isfinite(res.std_errors["x"])
    with raises_error(
        ErrorCode.PERFECT_FIT, stage="VARIANCE_COMPONENT_WITHIN_REGRESSION"
    ):
        _fit(
            _panel(1, entity_sd=1.0, time_sd=0.0, noise_sd=1e-8),
            cov_type="classical",
        )
    _fit(
        _panel(1, entity_sd=1.0, time_sd=0.0, noise_sd=1e-7),
        cov_type="classical",
    )


def test_theta_is_computed_once_per_result():
    """`theta`は個体数に比例する辞書のため、同じ結果オブジェクトでは同じ辞書を返す
    （参照のたびに作り直さない）。"""
    res = _fit(_panel(5), cov_type="classical")
    assert res.theta_entity is res.theta_entity
