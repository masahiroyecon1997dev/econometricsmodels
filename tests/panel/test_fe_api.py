"""FE の成功パスの構造・API・オプション反映の検証。

確定済み設計（`docs/spec/panel-common.md`）どおりの結果型・
辞書キー・ラベルになっていること、`FEOptions`の各フィールドが
engine_pybind経由で反映されることを確認する。`ValidationError`/
`ComputationError`パスは`test_fe_validation.py`、主リファレンス
（linearmodels）との数値照合は`test_fe_reference.py`、Rクロスチェックは
`test_fe_crosscheck.py`（OLS/WLS/IVの`test_<手法>_api.py`等と同じ4分割）。

`fe_dataset`フィクスチャと`our_fit`ヘルパーは`tests/panel/conftest.py`／
`tests/support/_fe_helpers.py`。
"""

from __future__ import annotations

import polars as pl
import pytest
from _assertions import (
    assert_option_case_insensitive,
    assert_params_table_matches_attributes,
    assert_same_estimates,
)
from _constants import DATA_DIR
from _fe_helpers import our_fit
from _helpers import CASE_SPELLINGS, HAC_AUTO_LAG_SAMPLE_SIZES, respell
from _panel_helpers import hac_lag_panel_frame
from econometricsmodels import FE, FEOptions, FEResults

from benchmark.common import hac_auto_lag
from benchmark.panel.constants import (
    PANEL_COV_TYPES,
)

# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_fe_results(fe_dataset):
    res = our_fit(fe_dataset)
    assert isinstance(res, FEResults)


def test_default_options_use_classical_cov_type_one_way(fe_dataset):
    """`options`省略時は`FEOptions()`の既定値（cov_type="classical"）が使われる。"""
    res = our_fit(fe_dataset)
    assert res.cov_type == "classical"
    n_entities = fe_dataset["entity"].n_unique()
    assert res.df_model == n_entities + 2  # neffects(=n_entities) + k(=2)


def test_residuals_length_matches_n_obs(fe_dataset):
    res = our_fit(fe_dataset)
    assert len(res.residuals) == res.n_obs == fe_dataset.height


# ── API構造 ───────────────────────────────────────────────────────────


def test_param_names_have_no_intercept(fe_dataset):
    """FEはwithin変換で切片が構造的に消えるため`param_names`に"const"は
    含まれない（`param_names[0]`が常に"const"になるREとの対比、
    docs/spec/re-spec.md 2章）。
    """
    res = our_fit(fe_dataset)
    assert res.param_names == ["x1", "x2"]


def test_params_table_structure(fe_dataset):
    res = our_fit(fe_dataset)
    table = res.params_table()
    assert_params_table_matches_attributes(res)

    assert isinstance(table, list)
    assert len(table) == 2  # x1, x2
    expected_keys = {
        "param_name",
        "param",
        "std_error",
        "test_stat",
        "p_value",
        "conf_lower",
        "conf_upper",
    }
    for row in table:
        assert set(row.keys()) == expected_keys
    assert [row["param_name"] for row in table] == ["x1", "x2"]


def test_conf_int_structure(fe_dataset):
    res = our_fit(fe_dataset)
    ci = res.conf_int

    assert isinstance(ci, dict)
    assert set(ci.keys()) == {"x1", "x2"}
    for lower, upper in ci.values():
        assert lower < upper


def test_params_std_errors_test_stats_p_values_share_keys(fe_dataset):
    res = our_fit(fe_dataset)
    expected_keys = {"x1", "x2"}

    assert set(res.params.keys()) == expected_keys
    assert set(res.std_errors.keys()) == expected_keys
    assert set(res.test_stats.keys()) == expected_keys
    assert set(res.p_values.keys()) == expected_keys


def test_n_obs_dep_var_name_and_n_groups(fe_dataset):
    res = our_fit(fe_dataset)
    assert res.n_obs == fe_dataset.height
    assert res.dep_var_name == "y"
    assert res.n_groups["entity"] == fe_dataset["entity"].n_unique()


def test_n_groups_has_one_key_per_effect_in_order(fe_dataset):
    """`n_groups`は`effects`の列名→グループ数で、`effects`の順。1-wayは1要素
    のみ。`dk_time`のみ指定した1-wayでも`time`は含まれない。"""
    one_way = our_fit(fe_dataset)
    assert list(one_way.n_groups) == ["entity"]
    dk_one_way = our_fit(
        fe_dataset, options=FEOptions(cov_type="dk", dk_time="time")
    )
    assert list(dk_one_way.n_groups) == ["entity"]
    two_way = our_fit(fe_dataset, effects=["entity", "time"])
    assert list(two_way.n_groups) == ["entity", "time"]
    assert two_way.n_groups["time"] == fe_dataset["time"].n_unique()


# ── オプションの反映 ──────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", PANEL_COV_TYPES)
def test_cov_type_is_case_insensitive(fe_dataset, cov_type, spelling):
    """全`cov_type`で、`res.cov_type`が正規形（小文字）で返り、どの大文字小文字の
    綴りでも正規形と同一の推定結果になること。`hc0`はパネルでは受け付けない
    （`test_fe_validation.py`）。`dk`は`dk_time`が無いと`ValidationError`に
    なるため`dk_time="time"`を渡す（`test_fe_validation.py`の
    `test_dk_requires_dk_time_raises`と対照）。
    """
    kwargs = {
        "dk": {"dk_time": "time"},
        "cluster": {"cluster": "entity"},
    }.get(cov_type, {})

    def fit(label: str):
        return our_fit(fe_dataset, options=FEOptions(cov_type=label, **kwargs))

    res = fit(respell(cov_type, spelling))
    assert res.cov_type == cov_type
    assert_same_estimates(res, fit(cov_type))


def test_confidence_level_changes_interval_width(fe_dataset):
    narrow = our_fit(fe_dataset, options=FEOptions(confidence_level=0.80))
    wide = our_fit(fe_dataset, options=FEOptions(confidence_level=0.99))

    for name in narrow.param_names:
        narrow_lo, narrow_hi = narrow.conf_int[name]
        wide_lo, wide_hi = wide.conf_int[name]
        assert (wide_hi - wide_lo) > (narrow_hi - narrow_lo)


def test_effects_length_switches_one_way_two_way(fe_dataset):
    """`effects`が1要素なら1-way、2要素なら2-way（`fe-spec.md`1章）。自由度の式の違い
    （`fe-spec.md`3.2節: 1-way`n-n_entities-k`、2-way`n-n_entities-n_periods+1-k`）が
    `df_model`に反映されることで区別する。
    """
    n_entities = fe_dataset["entity"].n_unique()
    n_periods = fe_dataset["time"].n_unique()

    one_way = our_fit(fe_dataset)
    two_way = our_fit(fe_dataset, effects=["entity", "time"])

    assert one_way.df_model == n_entities + 2
    assert two_way.df_model == n_entities + n_periods - 1 + 2


def test_dk_bandwidth_zero_succeeds(fe_dataset):
    """`dk_bandwidth=0`（ラグ項なし）も有効な範囲`[0, t)`として受理される
    （docs/spec/fe-spec.md 3.3節参照）。
    """
    options = FEOptions(cov_type="dk", dk_time="time", dk_bandwidth=0)
    res = our_fit(fe_dataset, effects=["entity", "time"], options=options)
    assert all(se > 0.0 for se in res.std_errors.values())


# ── fixed_effects()（追加メソッド、docs/spec/fe-spec.md 3.5節） ───────


def test_fixed_effects_one_way_structure(fe_dataset):
    """1-way（`effects`が1要素）も`{列名: {水準: 効果}}`の入れ子。"""
    res = our_fit(fe_dataset)
    effects = res.fixed_effects()

    assert isinstance(effects, dict)
    assert set(effects.keys()) == {"entity"}
    assert set(effects["entity"].keys()) == set(
        fe_dataset["entity"].unique().to_list()
    )
    assert all(isinstance(v, float) for v in effects["entity"].values())


def test_fixed_effects_two_way_structure(fe_dataset):
    """2-wayはトップレベルキーが`effects`の列名（"entity"/"time"）の
    `dict[str, dict[str, float]]`。
    """
    res = our_fit(fe_dataset, effects=["entity", "time"])
    effects = res.fixed_effects()

    assert set(effects.keys()) == {"entity", "time"}
    assert set(effects["entity"].keys()) == set(
        fe_dataset["entity"].unique().to_list()
    )
    assert set(effects["time"].keys()) == set(
        fe_dataset["time"].unique().to_list()
    )
    assert all(isinstance(v, float) for v in effects["entity"].values())
    assert all(isinstance(v, float) for v in effects["time"].values())


@pytest.mark.parametrize(
    "scenario", ["unbalanced", "unbalanced_sparse", "unbalanced_disconnected"]
)
def test_fixed_effects_two_way_on_an_unbalanced_panel_reproduce_the_residuals(
    scenario,
):
    """不均衡な2-wayでも、`y - Xβ - α_i - γ_t`が`residuals`に一致する
    （効果の組合せ`α_i + γ_t`は基準化によらず決まる）。連結成分が複数あるパネルでは、
    各成分の最初の時点の効果が0になる。"""
    df = pl.read_csv(DATA_DIR / f"fe_{scenario}.csv")
    res = our_fit(df, effects=["entity", "time"])
    effects = res.fixed_effects()
    fitted = (
        sum(res.params[name] * df[name] for name in ("x1", "x2"))
        + df["entity"].replace_strict(
            effects["entity"], return_dtype=pl.Float64
        )
        + df["time"].replace_strict(effects["time"], return_dtype=pl.Float64)
    )
    residual = (df["y"] - fitted).to_list()
    assert residual == pytest.approx(res.residuals, abs=1e-8)
    # 時点の効果は時間順に並び、少なくとも先頭の時点は基準（0）。
    assert next(iter(effects["time"].values())) == 0.0


# ── 統計的健全性チェック（クラスターSE） ──────────────────────────────


def test_cluster_se_exceeds_classical_under_serial_correlation():
    """真のエンティティ内系列相関（AR(1)）を持つDGPで、entity単位の
    cluster標準誤差の合計（分散の和、係数個別では相関の効き方が非対称になり
    単調とは限らないため集計値で見る）がclassicalより明確に大きくなること。

    `test_ols_api.py`のMoulton型健全性チェックと同じ位置づけ（`.claude/rules/
    testing-policy.md`が要求する「テストの3系統」のいずれにも当てはまらない、
    実装が統計的に意味のある挙動をしていることの確認）。`fe_autocorrelated.csv`
    はエンティティ内でAR(1)誤差を持つ合成データ（`benchmark/panel/
    datasets.py`参照）。
    """
    df = pl.read_csv(DATA_DIR / "fe_autocorrelated.csv")
    classical = FE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=FEOptions(cov_type="classical"),
    ).fit()
    clustered = FE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=["entity"],
        options=FEOptions(cov_type="cluster", cluster="entity"),
    ).fit()

    classical_variance_sum = sum(se**2 for se in classical.std_errors.values())
    clustered_variance_sum = sum(se**2 for se in clustered.std_errors.values())
    assert clustered_variance_sum > classical_variance_sum


# ── Driscoll-Kraayバンド幅の実使用値（dk_bandwidth_used） ─────────────


@pytest.mark.parametrize("n_periods", HAC_AUTO_LAG_SAMPLE_SIZES)
def test_dk_bandwidth_used_matches_python_auto_lag_formula(n_periods):
    """`dk_bandwidth`省略時の`dk_bandwidth_used`が、時点数`t`に対する
    Python側の独立実装（`benchmark.common.hac_auto_lag`、OLSのHACと
    同じ式を`n`ではなく`t`に適用）と一致すること。
    """
    df = hac_lag_panel_frame(n_periods)
    options = FEOptions(cov_type="dk", dk_time="time")
    res = our_fit(df, options=options)
    assert res.dk_bandwidth_used == hac_auto_lag(n_periods)


@pytest.mark.parametrize("dk_bandwidth", [0, 2, 5])
def test_dk_bandwidth_used_echoes_explicit_dk_bandwidth(dk_bandwidth):
    df = hac_lag_panel_frame(10)
    options = FEOptions(
        cov_type="dk", dk_time="time", dk_bandwidth=dk_bandwidth
    )
    assert our_fit(df, options=options).dk_bandwidth_used == dk_bandwidth


@pytest.mark.parametrize("cov_type", ["classical", "hc1", "cluster"])
def test_dk_bandwidth_used_is_none_unless_dk(cov_type):
    df = hac_lag_panel_frame(10)
    res = our_fit(
        df,
        options=FEOptions(
            cov_type=cov_type,
            cluster="entity" if cov_type == "cluster" else None,
        ),
    )
    assert res.dk_bandwidth_used is None


# ── Driscoll-Kraayのカーネル（dk_kernel・dk_kernel_used） ───────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "qs"])
def test_dk_kernel_is_case_insensitive(fe_dataset, kernel, spelling):
    def fit(label: str):
        return our_fit(
            fe_dataset,
            options=FEOptions(cov_type="dk", dk_time="time", dk_kernel=label),
        )

    assert_option_case_insensitive(fit, "dk_kernel_used", kernel, spelling)


def test_dk_kernel_defaults_to_bartlett_and_is_none_unless_dk(fe_dataset):
    def fit(label: str | None):
        return our_fit(
            fe_dataset,
            options=FEOptions(cov_type="dk", dk_time="time", dk_kernel=label),
        )

    default = fit(None)
    assert default.dk_kernel_used == "bartlett"
    assert_same_estimates(default, fit("bartlett"))
    assert our_fit(fe_dataset).dk_kernel_used is None
