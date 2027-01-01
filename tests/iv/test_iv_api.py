"""IV の成功パスの構造・API・オプション反映の検証。

確定済み設計（`docs/spec/iv-spec.md`）どおりの結果型・辞書キー・
ラベルになっていること、`IVOptions` の各フィールド（2SLS/GMM 共通・GMM 固有）が
engine_pybind 経由で反映されることを確認する。`ValidationError`/
`ComputationError` パスは `test_iv_validation.py`、主リファレンス（linearmodels）
との数値照合は `test_iv_reference.py`（2SLS）・`test_iv_gmm_reference.py`（GMM）、
R クロスチェックは `test_iv_crosscheck.py`（OLS/WLS/Logit/Probit の
`test_<手法>_api.py` 等と同じ4分割）。

`iv_dataset`/`clustered_dataset` フィクスチャと `our_fit` ヘルパーは
`tests/iv/conftest.py`／`tests/support/iv/_iv_helpers.py`。
"""

from __future__ import annotations

import pickle

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_hac_time_reorders_rows,
    assert_option_case_insensitive,
    assert_same_estimates,
)
from _constants import DATA_DIR
from _hac_helpers import (
    HAC_AUTO_LAG_SAMPLE_SIZES,
    ROW_TIME,
    hac_lag_frame,
    hac_time_for,
    reorder_rows,
    with_row_time,
)
from _helpers import CASE_SPELLINGS, respell, with_cluster_groups
from _iv_helpers import our_fit
from _tolerances import TOLERANCES
from econometricsmodels import IV, IVOptions, IVResults

from benchmark.common import hac_auto_lag
from benchmark.iv.constants import IV_COV_TYPES
from benchmark.iv.datasets import (
    MULTI_ENDOG_SCENARIOS,
    THREE_ENDOG_INSTRUMENTS,
    THREE_ENDOG_X_ENDOG,
    multi_endog_instruments,
)


def _assert_valid_test_statistic(
    statistic: float | None, p_value: float | None
) -> None:
    """統計量が正、p値が開区間(0, 1)にあること。`is not None`だけでは見逃す
    退化した値（0・NaN・スケールの誤り等）への簡易ガード。
    """
    assert statistic is not None
    assert p_value is not None
    assert statistic > 0.0
    assert 0.0 < p_value < 1.0


# ── 成功パス・結果型 ──────────────────────────────────────────────────


def test_fit_succeeds_and_returns_iv_results(iv_dataset):
    res = our_fit(iv_dataset)
    assert isinstance(res, IVResults)


def test_default_options_use_2sls_classical(iv_dataset):
    """`options`省略時は`IVOptions()`の既定値（estimator="2sls", classical）が
    使われ、2SLSは常に`converged=True`/`n_iter=1`（閉形式・非反復）。
    """
    res = our_fit(iv_dataset)
    assert res.cov_type == "classical"
    assert res.converged
    assert res.n_iter == 1


def test_residuals_length_matches_n_obs(iv_dataset):
    res = our_fit(iv_dataset)
    assert len(res.residuals) == res.n_obs == iv_dataset.height


def test_cluster_g2_boundary_succeeds_when_x_exog_is_empty():
    """`G=2`クラスター・`x_exog=[]`・丁度識別（`instruments`1本）という、
    ベンチマーク作成中に発見した`ComputationError`（`docs/spec/iv-spec.md`
    3.7節参照）の再現条件そのもの。第一段階回帰の`has_intercept`の
    取り違えが原因で、真の傾き係数数`q=1`（`z1`のみ）のところ`q=2`（定数項も
    含めて誤ってカウント）になり、`G=2`クラスターの構造的特異性
    （`rank(Ŝ)≤G-1=1`）で必ず失敗していた（`without_baked_in_intercept`の
    導入で修正、`engine/src/iv/two_sls/cov.rs`の同名Rustテストと対）。
    """
    df = pl.read_csv(DATA_DIR / "iv_baseline_g2.csv")
    df = with_cluster_groups(df, 2)
    options = IVOptions(cov_type="cluster", cluster="cluster_group")
    res = IV(
        df,
        y="y",
        x_exog=[],
        x_endog=["endog1"],
        instruments=["z1"],
        options=options,
    ).fit()
    assert res.params["endog1"] != 0.0


# ── API構造 ───────────────────────────────────────────────────────────


def test_first_stage_structure(iv_dataset):
    """`first_stage`は`x_endog`の変数名をキーにした`OLSResults`の辞書を返す。"""
    from econometricsmodels import OLSResults

    res = our_fit(iv_dataset)
    first_stage = res.first_stage

    assert set(first_stage.keys()) == {"endog1"}
    assert isinstance(first_stage["endog1"], OLSResults)
    # 第一段階の設計行列はconst, x_exog, instruments（x_endogは含まない）。
    assert set(first_stage["endog1"].param_names) == {
        "const",
        "x1",
        "z1",
        "z2",
    }


def test_weak_instrument_f_statistics_keyed_by_endog_name(iv_dataset):
    res = our_fit(iv_dataset)
    assert set(res.weak_instrument_f_statistics.keys()) == {"endog1"}
    assert res.weak_instrument_f_statistics["endog1"] > 0.0


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
@pytest.mark.parametrize(
    "x_endog",
    [["endog3", "endog1", "endog2"], ["endog2", "endog3", "endog1"]],
    ids=["312", "231"],
)
def test_per_endogenous_results_follow_the_order_of_x_endog(
    estimator, x_endog
):
    """`weak_instrument_f_statistics`と`first_stage`は`x_endog`の順に並ぶ
    （名前順ではなく指定順。何度呼んでも、pickleから復元しても同じ）。"""
    res = our_fit(
        pl.read_csv(DATA_DIR / "iv_baseline_three_endog.csv"),
        x_endog=x_endog,
        instruments=THREE_ENDOG_INSTRUMENTS,
        options=IVOptions(estimator=estimator),
    )
    for result in (res, pickle.loads(pickle.dumps(res))):
        # 順序が実行ごとに変わる実装が偶然通らないよう、繰り返し確かめる。
        for _ in range(10):
            assert list(result.weak_instrument_f_statistics) == x_endog
            assert list(result.first_stage) == x_endog


def test_overid_statistic_present_when_over_identified(iv_dataset):
    """`instruments`が2本、`x_endog`が1本（過剰識別）なので`overid_statistic`
    はNoneにならない（2SLSのSargan検定）。
    """
    res = our_fit(iv_dataset)
    _assert_valid_test_statistic(res.overid_statistic, res.overid_p_value)


def test_overid_statistic_none_when_just_identified(iv_dataset):
    res = IV(
        iv_dataset,
        y="y",
        x_exog=["x1"],
        x_endog=["endog1"],
        instruments=["z1"],
    ).fit()
    assert res.overid_statistic is None
    assert res.overid_p_value is None


def test_overid_statistic_present_for_gmm_hansen_j(iv_dataset):
    """`estimator="gmm"`でも過剰識別なら`overid_statistic`（Hansen J検定）は
    Noneにならない。
    """
    options = IVOptions(estimator="gmm")
    res = our_fit(iv_dataset, options=options)
    _assert_valid_test_statistic(res.overid_statistic, res.overid_p_value)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (IVOptions(), "sargan"),
        (IVOptions(cov_type="classical"), "sargan"),
        (IVOptions(cov_type="hc0"), "hansen_j"),
        (IVOptions(cov_type="hc1"), "hansen_j"),
        (IVOptions(cov_type="hc2"), "hansen_j"),
        (IVOptions(cov_type="hc3"), "hansen_j"),
        (IVOptions(cov_type="cluster", cluster="cluster_group"), "hansen_j"),
        (IVOptions(cov_type="hac", hac_bandwidth=2, hac_time="t"), "hansen_j"),
        (IVOptions(estimator="gmm"), "hansen_j"),
        # 古典重み・1段階GMMはSargan統計量と一致しうるが、式はHansen J。
        (
            IVOptions(estimator="gmm", gmm_type="one_step"),
            "hansen_j",
        ),
        (
            IVOptions(estimator="gmm", gmm_weight_type="classical"),
            "hansen_j",
        ),
    ],
)
def test_overid_test_names_the_test_of_overid_statistic(
    iv_dataset, options, expected
):
    data = with_cluster_groups(iv_dataset, 6).with_columns(
        pl.Series("t", range(iv_dataset.height))
    )
    res = our_fit(data, options=options)
    assert res.overid_statistic is not None
    assert res.overid_test == expected
    assert pickle.loads(pickle.dumps(res)).overid_test == expected


def test_overid_test_is_none_exactly_when_overid_statistic_is_none(
    iv_dataset,
):
    just_identified = IV(
        iv_dataset,
        y="y",
        x_exog=["x1"],
        x_endog=["endog1"],
        instruments=["z1"],
    ).fit()
    assert just_identified.overid_statistic is None
    assert just_identified.overid_test is None

    options = IVOptions(cov_type="cluster", cluster="cluster_group")
    below = our_fit(with_cluster_groups(iv_dataset, 3), options=options)
    assert below.overid_statistic is None
    assert below.overid_test is None


def test_overid_statistic_of_2sls_follows_cov_type(iv_dataset):
    """2SLSの`overid_statistic`は`cov_type`に追従する。classicalはSargan、
    ロバストな`cov_type`はそれと異なる値（同じ重みの2段階GMMのHansen J）で、
    自由度は同じ。
    """
    classical = our_fit(iv_dataset)
    robust = our_fit(iv_dataset, options=IVOptions(cov_type="hc0"))
    assert classical.overid_df == robust.overid_df == 1
    assert classical.overid_statistic != robust.overid_statistic


def test_overid_statistic_is_the_same_for_hc0_to_hc3(iv_dataset):
    """重みの`S`は小標本補正もレバレッジ補正も含まない素のロバストな
    `Σ ε̂ᵢ² zᵢzᵢ'`なので、`hc0`〜`hc3`は同じ値になる。
    """
    expected = our_fit(iv_dataset, options=IVOptions(cov_type="hc0"))
    for cov_type in ("hc1", "hc2", "hc3"):
        res = our_fit(iv_dataset, options=IVOptions(cov_type=cov_type))
        assert res.overid_statistic == expected.overid_statistic, cov_type
        assert res.overid_p_value == expected.overid_p_value, cov_type
        assert res.overid_df == expected.overid_df, cov_type


def test_overid_statistic_of_2sls_equals_gmm_hansen_j_of_the_same_weight(
    iv_dataset,
):
    """2SLS残差から作った`S`でGMMを再推定した解でのHansen Jは、同じ重みの種類の
    2段階GMM（`estimator="gmm"`）のHansen Jと一致する。classicalのSarganも、
    等分散の重みのGMMと一致する。
    """
    clustered = with_cluster_groups(iv_dataset, 10)
    cases = {
        "classical": (
            iv_dataset,
            IVOptions(),
            IVOptions(estimator="gmm", gmm_weight_type="classical"),
        ),
        "hc0": (
            iv_dataset,
            IVOptions(cov_type="hc0"),
            IVOptions(estimator="gmm", gmm_weight_type="robust"),
        ),
        "cluster": (
            clustered,
            IVOptions(cov_type="cluster", cluster="cluster_group"),
            IVOptions(
                estimator="gmm",
                gmm_weight_type="cluster",
                cluster="cluster_group",
            ),
        ),
        "hac": (
            iv_dataset,
            IVOptions(cov_type="hac", **hac_time_for("hac")),
            IVOptions(
                estimator="gmm",
                gmm_weight_type="hac",
                **hac_time_for("hac"),
            ),
        ),
    }
    tolerance = TOLERANCES["iv_api"]["rtol_overid_same_weight"]
    for name, (df, two_sls_options, gmm_options) in cases.items():
        two_sls = our_fit(df, options=two_sls_options)
        gmm = our_fit(df, options=gmm_options)
        assert two_sls.overid_statistic is not None, name
        assert gmm.overid_statistic is not None, name
        assert_close(
            two_sls.overid_statistic,
            gmm.overid_statistic,
            f"{name}/overid_statistic",
            rtol=tolerance,
            atol=0.0,
        )
        assert_close(
            two_sls.overid_p_value,
            gmm.overid_p_value,
            f"{name}/overid_p_value",
            rtol=tolerance,
            atol=0.0,
        )


def test_overid_statistic_of_2sls_cluster_is_none_below_instrument_count(
    iv_dataset,
):
    """クラスター数`G`が全操作変数の数`l`（定数項・`x1`・`z1`・`z2`で4）より少ないと、
    クラスターの`S`は必ず特異で、過剰識別検定は定義できない。`fit()`は失敗せず、
    検定の3つの値だけが`None`になる（`G = l`は定義できる）。
    """
    options = IVOptions(cov_type="cluster", cluster="cluster_group")
    below = our_fit(with_cluster_groups(iv_dataset, 3), options=options)
    assert below.overid_statistic is None
    assert below.overid_p_value is None
    assert below.overid_df is None
    assert set(below.params) == {"const", "x1", "endog1"}

    at = our_fit(with_cluster_groups(iv_dataset, 4), options=options)
    _assert_valid_test_statistic(at.overid_statistic, at.overid_p_value)
    assert at.overid_df == 1


def test_overid_statistic_of_2sls_cluster_at_the_boundary_matches_gmm(
    iv_dataset,
):
    """`G = l`ちょうどで定義でき、同じクラスターの重みのGMMのHansen Jと一致する。
    `x_exog=[]`（切片だけ）では`l = 3`なので、`G = 2`は`None`、`G = 3`は定義できる
    （構造方程式の傾きは`endog1`の1個なので`G = 2`は`G > q`を満たす）。
    """
    tolerance = TOLERANCES["iv_api"]["rtol_overid_same_weight"]
    for n_groups in (2, 3):
        df = with_cluster_groups(iv_dataset, n_groups)
        kwargs = {"x_exog": [], "instruments": ["z1", "z2"]}
        two_sls = our_fit(
            df,
            options=IVOptions(cov_type="cluster", cluster="cluster_group"),
            **kwargs,
        )
        if n_groups == 2:
            assert two_sls.overid_statistic is None
            assert two_sls.overid_df is None
            continue
        gmm = our_fit(
            df,
            options=IVOptions(
                estimator="gmm",
                gmm_weight_type="cluster",
                cluster="cluster_group",
            ),
            **kwargs,
        )
        assert two_sls.overid_statistic is not None
        assert gmm.overid_statistic is not None
        assert_close(
            two_sls.overid_statistic,
            gmm.overid_statistic,
            "G = l/overid_statistic",
            rtol=tolerance,
            atol=0.0,
        )


def test_overid_statistic_of_2sls_hac_uses_hac_time_order_not_row_order(
    iv_dataset,
):
    """HACの重みは、行順ではなく`hac_time`の順でラグを取る。行を並べ替えて元の時間列を
    `hac_time`に渡すと並べ替え前と同じ値になり、並べ替えた行順を時間として渡すと別の値になる
    （並べ替えが効いていること）。
    """
    n = iv_dataset.height
    ordered = with_row_time(iv_dataset)
    row_order = list(range(n))[::2] + list(range(n))[1::2]
    shuffled = reorder_rows(ordered, row_order).with_columns(
        pl.Series("position", range(n))
    )

    def statistic(df: pl.DataFrame, hac_time: str) -> float:
        res = IV(
            df,
            y="y",
            x_exog=["x1"],
            x_endog=["endog1"],
            instruments=["z1", "z2"],
            options=IVOptions(
                cov_type="hac", hac_bandwidth=2, hac_time=hac_time
            ),
        ).fit()
        assert res.overid_statistic is not None
        return res.overid_statistic

    expected = statistic(ordered, ROW_TIME)
    assert_close(
        statistic(shuffled, ROW_TIME),
        expected,
        "shuffled rows with the original time",
        rtol=0.0,
        atol=TOLERANCES["iv_api"]["atol_hac_time_reorder"],
    )
    effect = abs(statistic(shuffled, "position") - expected) / expected
    assert effect > TOLERANCES["iv_api"]["min_rel_hac_time_row_order_effect"]


@pytest.mark.parametrize(
    "options",
    [
        IVOptions(),
        IVOptions(cov_type="hc0"),
        IVOptions(cov_type="hac", **hac_time_for("hac")),
        IVOptions(estimator="gmm", gmm_weight_type="classical"),
        IVOptions(estimator="gmm", gmm_weight_type="robust"),
        IVOptions(
            estimator="gmm", gmm_weight_type="hac", **hac_time_for("hac")
        ),
    ],
    ids=[
        "2sls",
        "2sls_hc0",
        "2sls_hac",
        "gmm_classical",
        "gmm_robust",
        "gmm_hac",
    ],
)
def test_overid_test_rejects_only_when_instrument_is_invalid(
    iv_dataset, options
):
    """過剰識別検定（Sargan/Hansen J）が、操作変数が有効なデータ（`iv_baseline`）
    では棄却せず、最後の操作変数が構造誤差と相関するデータ（`invalid_instrument`）
    では明確に棄却する（p値が1e-4未満）。`invalid_instrument`の相関の強さを
    変えて棄却が弱くなった場合に、リファレンス照合が通ったまま過剰識別検定が
    棄却できることの確認だけが失われるのを防ぐ。
    """
    valid = our_fit(iv_dataset, options=options)
    invalid = our_fit(
        pl.read_csv(DATA_DIR / "iv_invalid_instrument.csv"), options=options
    )
    assert valid.overid_p_value is not None
    assert invalid.overid_p_value is not None
    assert (
        valid.overid_p_value > TOLERANCES["iv_api"]["overid_valid_min_p_value"]
    )
    assert (
        0.0
        < invalid.overid_p_value
        < TOLERANCES["iv_api"]["overid_rejection_max_p_value"]
    )


@pytest.mark.parametrize("scenario", MULTI_ENDOG_SCENARIOS)
@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_multi_endog_overid_df_and_wu_hausman_df(scenario, estimator):
    """複数内生変数（`k_endog=2`）の過剰識別検定とWu-Hausman検定の自由度。
    過剰識別検定の自由度は`len(instruments) - len(x_endog)`（丁度識別の
    `just_identified`は`None`）、Wu-Hausman検定はF(n_endog, df_resid - n_endog)
    （2SLS・GMMとも同じ）。内生変数1本の小データだけを見る
    `tests/cross_method/test_test_dfs.py`では`df_num=2`・`overid_df=l-2`が
    検証されない。
    """
    df = pl.read_csv(DATA_DIR / f"iv_{scenario}_multi_endog.csv")
    instruments = multi_endog_instruments(scenario)
    res = our_fit(
        df,
        x_endog=["endog1", "endog2"],
        instruments=instruments,
        options=IVOptions(estimator=estimator),
    )

    n_endog = 2
    if len(instruments) == n_endog:
        assert res.overid_df is None
    else:
        assert res.overid_df == len(instruments) - n_endog
    assert res.wu_hausman_df_num == n_endog
    assert res.wu_hausman_df_denom == res.df_resid - n_endog


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_three_endog_overid_df_and_wu_hausman_df(estimator):
    """内生変数3本・操作変数4本（過剰識別度1）の自由度。過剰識別検定は
    `len(instruments) - len(x_endog) = 1`、Wu-Hausman検定（2SLS・GMMとも）は
    F(3, df_resid - 3)。
    """
    df = pl.read_csv(DATA_DIR / "iv_baseline_three_endog.csv")
    res = our_fit(
        df,
        x_endog=THREE_ENDOG_X_ENDOG,
        instruments=THREE_ENDOG_INSTRUMENTS,
        options=IVOptions(estimator=estimator),
    )

    assert res.overid_df == 1
    assert res.wu_hausman_df_num == 3
    assert res.wu_hausman_df_denom == res.df_resid - 3


def _wu_hausman_cases(iv_dataset):
    """`cov_type`ごとの（データ・2SLSのオプション・GMMのオプションの一覧）。
    GMMの重み・方式は`cov_type`と独立で、組み合わせても値が変わらない。
    """
    clustered = with_cluster_groups(iv_dataset, 10)
    cov_options = {
        "classical": (iv_dataset, {}),
        "hc0": (iv_dataset, {}),
        "hc1": (iv_dataset, {}),
        "hc2": (iv_dataset, {}),
        "hc3": (iv_dataset, {}),
        "cluster": (clustered, {"cluster": "cluster_group"}),
        "hac": (iv_dataset, hac_time_for("hac")),
    }
    gmm_options = [
        {"gmm_type": "one_step"},
        {"gmm_type": "two_step", "gmm_weight_type": "classical"},
        {"gmm_type": "two_step", "gmm_weight_type": "robust"},
        {
            "gmm_type": "iterated",
            "gmm_weight_type": "robust",
            "gmm_max_iter": 10,
        },
    ]
    return [
        (cov_type, df, extra, gmm)
        for cov_type, (df, extra) in cov_options.items()
        for gmm in gmm_options
    ]


def test_wu_hausman_of_gmm_equals_2sls_of_the_same_cov_type(iv_dataset):
    """`estimator="gmm"`のWu-Hausmanは、同じデータ・`cov_type`の2SLSと同じ値になる
    （補助回帰は第一段階残差を足した最小二乗で、第二段階の係数もGMMの重みも使わない）。
    GMMの方式（1段階・2段階・反復）・重みの種類によらない。
    """
    tolerance = TOLERANCES["iv_api"]["rtol_wu_hausman_across_estimators"]
    for cov_type, df, extra, gmm_kwargs in _wu_hausman_cases(iv_dataset):
        label = f"{cov_type}/{gmm_kwargs}"
        two_sls = our_fit(df, options=IVOptions(cov_type=cov_type, **extra))
        gmm = our_fit(
            df,
            options=IVOptions(
                estimator="gmm", cov_type=cov_type, **extra, **gmm_kwargs
            ),
        )
        _assert_valid_test_statistic(
            gmm.wu_hausman_statistic, gmm.wu_hausman_p_value
        )
        assert_close(
            gmm.wu_hausman_statistic,
            two_sls.wu_hausman_statistic,
            f"{label}/wu_hausman_statistic",
            rtol=tolerance,
            atol=0.0,
        )
        assert_close(
            gmm.wu_hausman_p_value,
            two_sls.wu_hausman_p_value,
            f"{label}/wu_hausman_p_value",
            rtol=tolerance,
            atol=0.0,
        )
        assert gmm.wu_hausman_df_num == two_sls.wu_hausman_df_num, label
        assert gmm.wu_hausman_df_denom == two_sls.wu_hausman_df_denom, label


def test_wu_hausman_of_gmm_follows_cov_type_not_the_weight(iv_dataset):
    """`cov_type`を変えると値が変わり、`gmm_weight_type`を変えても変わらない
    （GMMの重みは使わない）。
    """
    classical = our_fit(iv_dataset, options=IVOptions(estimator="gmm"))
    hc1 = our_fit(
        iv_dataset, options=IVOptions(estimator="gmm", cov_type="hc1")
    )
    robust_weight = our_fit(
        iv_dataset,
        options=IVOptions(estimator="gmm", gmm_weight_type="robust"),
    )
    assert classical.wu_hausman_statistic != hc1.wu_hausman_statistic
    assert classical.wu_hausman_statistic == robust_weight.wu_hausman_statistic
    assert classical.wu_hausman_p_value == robust_weight.wu_hausman_p_value


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_wu_hausman_ignores_a_column_named_like_the_auxiliary_residual(
    iv_dataset, estimator
):
    """外生変数の列名が補助回帰の第一段階残差の列名（`{内生変数}_first_stage_resid`）と
    同じでも、Wu-Hausmanの結果は列名を変えただけの同じモデルと変わらない（補助列名は
    補助回帰の内部のラベルで、結果は位置で読む）。"""
    clash = "endog1_first_stage_resid"
    options = IVOptions(estimator=estimator)
    reference = our_fit(iv_dataset, options=options)
    renamed = our_fit(
        iv_dataset.rename({"x1": clash}), x_exog=[clash], options=options
    )

    assert renamed.wu_hausman_statistic == reference.wu_hausman_statistic
    assert renamed.wu_hausman_p_value == reference.wu_hausman_p_value
    assert renamed.wu_hausman_df_num == reference.wu_hausman_df_num
    assert renamed.wu_hausman_df_denom == reference.wu_hausman_df_denom
    assert renamed.param_names == [
        "const",
        clash,
        "endog1",
    ]


def test_gmm_wu_hausman_degrades_to_none_with_few_clusters(
    iv_dataset,
):
    """GMMでも、`cov_type="cluster"`で構造方程式は`G > q`でも補助回帰は
    `G <= q_aug`（`q_aug = q + k_endog`）になる入力では、`wu_hausman_*`だけが`None`
    になり、`fit()`は成功する（2SLSと同じ。`G=3`、`q=2`、`q_aug=3`）。
    """
    df = with_cluster_groups(iv_dataset, 3)
    options = IVOptions(
        estimator="gmm", cov_type="cluster", cluster="cluster_group"
    )
    res = our_fit(df, instruments=["z1"], options=options)

    assert res.wu_hausman_statistic is None
    assert res.wu_hausman_p_value is None
    assert res.wu_hausman_df_num is None
    assert res.wu_hausman_df_denom is None
    assert res.params["endog1"] is not None


def test_wu_hausman_is_not_none_for_2sls(iv_dataset):
    res = our_fit(iv_dataset)
    _assert_valid_test_statistic(
        res.wu_hausman_statistic, res.wu_hausman_p_value
    )


def test_wu_hausman_degrades_to_none_when_cluster_count_at_most_augmented_slopes(
    iv_dataset,
):
    """`cov_type="cluster"`で構造方程式は`G > q`（`fit()`冒頭のチェックを通過）だが、
    Wu-Hausman拡張回帰は第一段階残差列の分だけ傾き係数が増える
    （`q_aug = q + k_endog`）ため`G <= q_aug`になり、拡張回帰が
    `InsufficientClustersForInference`を返す → `wu_hausman_*`が`None`にdegradeする
    （`fit()`全体は成功。既存の`x_endog=[]`・完全予測退化ケースの
    degradeと同じ意味論）。`x_exog=["x1"]`+`x_endog=["endog1"]`+丁度識別
    （`instruments=["z1"]`、第一段階`q_fs=2`なので`G=3`で第一段階は成功）で
    構造方程式`q=2`・`k_endog=1`・`q_aug=3`、`G=3`（`q=2 < G=3 <= q_aug=3`）。
    """
    df = with_cluster_groups(iv_dataset, 3)
    options = IVOptions(cov_type="cluster", cluster="cluster_group")
    res = our_fit(df, instruments=["z1"], options=options)

    assert res.wu_hausman_statistic is None
    assert res.wu_hausman_p_value is None
    # 主要な推定結果は正常に返る。
    assert res.params["endog1"] is not None


# ── オプションの反映 ──────────────────────────────────────────────────


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("cov_type", IV_COV_TYPES)
def test_cov_type_is_case_insensitive(
    iv_dataset, clustered_dataset, cov_type, spelling
):
    """全`cov_type`で、`res.cov_type`が正規形（小文字）で返り、どの大文字小文字の
    綴りでも正規形と同一の推定結果になること（`engine_pybind`側の
    `parse_cov_kind`のRust実装と対になる、Python API境界での確認。
    OLS/WLS/Logit/Probit/Tobit/FE/REの`test_cov_type_is_case_insensitive`と同型）。
    clusterは`cluster`列を持つ`clustered_dataset`を使う。
    """
    df = clustered_dataset if cov_type == "cluster" else iv_dataset
    kwargs = {"cluster": "cluster_group"} if cov_type == "cluster" else {}

    def fit(label: str):
        options = IVOptions(cov_type=label, **kwargs, **hac_time_for(cov_type))
        return our_fit(df, options=options)

    res = fit(respell(cov_type, spelling))
    assert res.cov_type == cov_type
    assert_same_estimates(res, fit(cov_type))


def test_confidence_level_changes_interval_width(iv_dataset):
    wide = our_fit(iv_dataset, options=IVOptions(confidence_level=0.99))
    narrow = our_fit(iv_dataset, options=IVOptions(confidence_level=0.80))

    for name in ["const", "x1", "endog1"]:
        wide_width = wide.conf_int[name][1] - wide.conf_int[name][0]
        narrow_width = narrow.conf_int[name][1] - narrow.conf_int[name][0]
        assert narrow_width < wide_width, name


def test_include_intercept_false_omits_const(iv_dataset):
    """`include_intercept=False`だと`param_names`に`"const"`が含まれない
    （`x_endog`/`instruments`には元々自動で切片が付かない仕様と対称）。
    """
    options = IVOptions(include_intercept=False)
    res = our_fit(iv_dataset, options=options)
    assert res.param_names == ["x1", "endog1"]


def test_include_intercept_false_allows_const_in_x_endog():
    """`include_intercept=False`なら`x_endog`に`"const"`という名前の（切片
    ではない）通常の内生変数を含められること（衝突チェックは
    `include_intercept=True`のときのみ働く仕様、`test_const_collision_in_
    x_endog_with_include_intercept_raises`と対称）。
    """
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x1": [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
            "const": [5.0, 4.0, 3.0, 6.0, 2.0, 1.0],
            "z1": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
        }
    )
    options = IVOptions(include_intercept=False)
    res = our_fit(
        df,
        x_exog=["x1"],
        x_endog=["const"],
        instruments=["z1"],
        options=options,
    )
    assert res.param_names == ["x1", "const"]


def test_include_intercept_false_allows_const_in_instruments():
    """`include_intercept=False`なら`instruments`に`"const"`という名前の
    （切片ではない）通常の操作変数を含められること（前項のテストと対称）。
    """
    df = pl.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x1": [2.0, 4.0, 1.0, 5.0, 3.0, 6.0],
            "endog1": [5.0, 4.0, 3.0, 6.0, 2.0, 1.0],
            "const": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
        }
    )
    options = IVOptions(include_intercept=False)
    res = our_fit(
        df,
        x_exog=["x1"],
        x_endog=["endog1"],
        instruments=["const"],
        options=options,
    )
    assert res.first_stage["endog1"].param_names == ["x1", "const"]


def test_hac_auto_lags_runs_and_returns_finite_std_errors(iv_dataset):
    """`hac_bandwidth`省略時（`None`、自動計算式）でもエラーなく動作すること。"""
    options = IVOptions(cov_type="hac", hac_time=ROW_TIME)
    res = our_fit(iv_dataset, options=options)
    assert res.cov_type == "hac"
    for se in res.std_errors.values():
        assert se > 0.0


def test_hac_time_reorders_rows_before_computing_lags():
    """`hac_time`を指定すると、DataFrameの行順に関わらず時系列順で
    ラグ付き自己共分散を計算すること（`test_ols_api.py`の同名テストと同じ発想を
    IVに適用、engine_pybindの`hac_time`列抽出経路をAPI境界から検証する）。
    """
    ordered_df = pl.DataFrame(
        {
            "y": [2.0, 4.0, 5.0, 4.0, 5.0, 6.0, 5.0, 7.0],
            "endog1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "z1": [1.5, 2.5, 2.0, 4.5, 3.0, 5.5, 6.0, 7.5],
            "time": [float(i) for i in range(8)],
        }
    )
    shuffled_df = reorder_rows(ordered_df, [3, 1, 5, 2, 4, 0, 7, 6])

    def fit_std_errors(df: pl.DataFrame, hac_time: str) -> dict[str, float]:
        options = IVOptions(cov_type="hac", hac_bandwidth=1, hac_time=hac_time)
        return (
            IV(
                df,
                y="y",
                x_exog=[],
                x_endog=["endog1"],
                instruments=["z1"],
                options=options,
            )
            .fit()
            .std_errors
        )

    assert_hac_time_reorders_rows(
        fit_std_errors(ordered_df, "time"),
        fit_std_errors(shuffled_df, "time"),
        fit_std_errors(with_row_time(shuffled_df), ROW_TIME),
        atol_invariant=TOLERANCES["iv_api"]["atol_hac_time_reorder"],
        min_rel_effect=TOLERANCES["iv_api"][
            "min_rel_hac_time_row_order_effect"
        ],
    )


@pytest.mark.parametrize("cov_type", ["classical", "hc0", "hac", "cluster"])
def test_gmm_cov_type_options_run_independently_of_weight_type(
    iv_dataset, clustered_dataset, cov_type
):
    """`estimator="gmm"`で`cov_type`（SE計算方式）と`gmm_weight_type`（点推定に使う
    重み行列、既定`classical`のまま）が独立な軸であること
    （`engine_pybind/src/iv/common/mod.rs`のモジュールdocコメント参照）を、
    `gmm_weight_type`を固定したまま`cov_type`だけ変えても成功パスで動作する
    ことで確認する。
    """
    df = clustered_dataset if cov_type == "cluster" else iv_dataset
    kwargs = {"cluster": "cluster_group"} if cov_type == "cluster" else {}
    options = IVOptions(
        estimator="gmm", cov_type=cov_type, **kwargs, **hac_time_for(cov_type)
    )
    res = our_fit(df, options=options)
    assert res.cov_type == cov_type
    assert res.converged


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("estimator", ["2sls", "gmm", "liml", "kclass"])
def test_estimator_is_case_insensitive(iv_dataset, estimator, spelling):
    """`res.estimator`が正規形（小文字）で返り、どの大文字小文字の綴りでも
    正規形と同一の推定結果になること（`test_cov_type_is_case_insensitive`と同型）。
    """

    kappa = {"kappa": 0.5} if estimator == "kclass" else {}

    def fit(label):
        return our_fit(iv_dataset, options=IVOptions(estimator=label, **kappa))

    assert_option_case_insensitive(fit, "estimator", estimator, spelling)


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize(
    "gmm_weight_type", ["classical", "robust", "cluster", "hac"]
)
def test_weight_type_is_case_insensitive(
    iv_dataset, clustered_dataset, gmm_weight_type, spelling
):
    """`estimator="gmm"`の全`gmm_weight_type`で、`res.gmm_weight_type`が正規形
    （小文字）で返り、どの大文字小文字の綴りでも正規形と同一の推定結果で収束
    すること（`engine_pybind`側の`parse_iv_option_values`と対になる、Python API
    境界での確認。数値照合は`test_iv_gmm_reference.py`）。`cluster`/`hac`は
    `cov_type`と同じ`cluster`フィールドと`hac_bandwidth`フィールドを共用する仕様
    （`docs/spec/iv-spec.md`3.10節参照）。
    """
    df = clustered_dataset if gmm_weight_type == "cluster" else iv_dataset
    kwargs = (
        {"cluster": "cluster_group"} if gmm_weight_type == "cluster" else {}
    )

    def fit(label: str):
        options = IVOptions(
            estimator="gmm",
            gmm_weight_type=label,
            **kwargs,
            **hac_time_for(gmm_weight_type),
        )
        return our_fit(df, options=options)

    res = fit(respell(gmm_weight_type, spelling))
    assert res.gmm_weight_type == gmm_weight_type
    assert res.converged
    assert_same_estimates(res, fit(gmm_weight_type))


def test_weight_type_is_none_for_2sls(iv_dataset):
    """`gmm_weight_type`はGMM専用の概念のため、`estimator="2sls"`では常に`None`
    であること。
    """
    res = our_fit(iv_dataset, options=IVOptions(estimator="2sls"))
    assert res.gmm_weight_type is None


def test_gmm_tol_stops_before_max_iterations(iv_dataset):
    """現実的な`gmm_tol`を指定すると、`gmm_max_iter`の上限に達する
    前に収束判定を満たして反復を打ち切ること（`IVOptions.gmm_tol`の
    「早期収束」という主要な挙動、非収束のみを確認する既存テストと対になる）。
    """
    options = IVOptions(
        estimator="gmm",
        gmm_type="iterated",
        gmm_weight_type="robust",
        gmm_tol=1e-4,
        gmm_max_iter=10,
    )
    res = our_fit(iv_dataset, options=options)
    assert res.converged
    assert res.n_iter < 10


def test_gmm_raise_on_non_convergence_false_returns_converged_false(
    iv_dataset,
):
    """厳しすぎる`gmm_tol`でも`raise_on_non_convergence=False`なら
    例外を投げず`converged=False`を返す（例外を送出する既定挙動側は
    `test_iv_validation.py::test_gmm_raise_on_non_convergence_true_raises_
    computation_error`）。
    """
    options = IVOptions(
        estimator="gmm",
        gmm_type="iterated",
        gmm_weight_type="robust",
        gmm_tol=1e-300,
        gmm_max_iter=3,
        raise_on_non_convergence=False,
    )
    res = our_fit(iv_dataset, options=options)
    assert res.converged is False
    assert res.n_iter == 3


def test_gmm_only_options_default_to_none():
    """GMM専用オプションの既定値は`None`（指定有無を区別し、使われる
    モードでのみ実効既定値に解決するため）。
    """
    options = IVOptions()
    assert options.gmm_type is None
    assert options.gmm_weight_type is None
    assert options.gmm_max_iter is None
    assert options.gmm_tol is None
    assert options.raise_on_non_convergence is None


# ── GMM（estimator="gmm"） ────────────────────────────────────────────


def test_gmm_method_runs_and_converges(iv_dataset):
    """`estimator="gmm"`の既定オプション（`gmm_type="two_step"`、2-step
    efficient GMM）が成功パスで動作すること。
    """
    options = IVOptions(estimator="gmm")
    res = our_fit(iv_dataset, options=options)
    assert res.converged
    assert res.n_iter == 2
    assert res.gmm_type == "two_step"


def test_gmm_one_step_has_no_weight_type_and_runs_once(iv_dataset):
    """`gmm_type="one_step"`は`gmm_weight_type`を使わず、`gmm_weight_type`は
    `None`、`n_iter=1`で常に収束扱い。
    """
    options = IVOptions(estimator="gmm", gmm_type="one_step")
    res = our_fit(iv_dataset, options=options)
    assert res.gmm_type == "one_step"
    assert res.gmm_weight_type is None
    assert res.n_iter == 1
    assert res.converged


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize(
    "gmm_type", ["one_step", "two_step", "iterated", "cue"]
)
def test_gmm_type_is_case_insensitive(iv_dataset, gmm_type, spelling):
    """`res.gmm_type`が正規形（小文字）で返り、どの大文字小文字の綴りでも正規形と
    同一の推定結果になること。
    """

    def fit(label):
        options = IVOptions(estimator="gmm", gmm_type=label)
        return our_fit(iv_dataset, options=options)

    assert_option_case_insensitive(fit, "gmm_type", gmm_type, spelling)


def test_gmm_iterated_uses_effective_defaults(iv_dataset):
    """`gmm_max_iter`/`gmm_tol`が`None`（既定）でも`"iterated"`では
    実効既定値（100 / 1e-6）で反復し、収束すること。
    """
    options = IVOptions(
        estimator="gmm", gmm_type="iterated", gmm_weight_type="robust"
    )
    res = our_fit(iv_dataset, options=options)
    assert res.gmm_type == "iterated"
    assert res.converged
    assert 3 <= res.n_iter <= 100


def test_gmm_type_is_none_for_2sls(iv_dataset):
    res = our_fit(iv_dataset, options=IVOptions(estimator="2sls"))
    assert res.gmm_type is None


@pytest.mark.parametrize("spelling", CASE_SPELLINGS)
@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "qs"])
def test_hac_kernel_is_case_insensitive(iv_dataset, kernel, spelling):
    def fit(label: str):
        options = IVOptions(
            cov_type="hac", hac_time=ROW_TIME, hac_kernel=label
        )
        return our_fit(iv_dataset, options=options)

    assert_option_case_insensitive(fit, "hac_kernel_used", kernel, spelling)


def test_hac_kernel_defaults_to_bartlett_and_is_none_unless_hac(iv_dataset):
    def fit(cov_type: str, kernel: str | None = None):
        options = IVOptions(
            cov_type=cov_type,
            hac_time=ROW_TIME if cov_type == "hac" else None,
            hac_kernel=kernel,
        )
        return our_fit(iv_dataset, options=options)

    default = fit("hac")
    assert default.hac_kernel_used == "bartlett"
    assert_same_estimates(default, fit("hac", "bartlett"))
    assert fit("hc1").hac_kernel_used is None


# ── HACの実使用値（hac_bandwidth_used） ────────────────────────────────


@pytest.mark.parametrize("n", HAC_AUTO_LAG_SAMPLE_SIZES)
@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_hac_bandwidth_used_matches_python_auto_lag_formula(n, estimator):
    """`hac_bandwidth`省略時の`hac_bandwidth_used`が、Python側の独立実装
    （`benchmark.common.hac_auto_lag`）と複数の標本サイズで一致すること
    （2SLSとGMMはRust側で別々に実装されている）。第一段階の結果も同じ値になる。
    """
    options = IVOptions(estimator=estimator, cov_type="hac", hac_time=ROW_TIME)
    res = our_fit(hac_lag_frame(n), options=options)
    assert res.hac_bandwidth_used == hac_auto_lag(n)
    for first_stage in res.first_stage.values():
        assert first_stage.hac_bandwidth_used == hac_auto_lag(n)


@pytest.mark.parametrize("n", [20, 1000])
@pytest.mark.parametrize("hac_kernel", [None, "parzen", "qs"])
@pytest.mark.parametrize("gmm_type", ["two_step", "iterated"])
def test_hac_bandwidth_used_with_hac_weight_type_only(n, gmm_type, hac_kernel):
    """GMMで`cov_type`はHacでなく`gmm_weight_type="hac"`だけでも、実際に
    使われたバンド幅とカーネルが返ること。
    """
    options = IVOptions(
        estimator="gmm",
        gmm_type=gmm_type,
        gmm_weight_type="hac",
        hac_time=ROW_TIME,
        hac_kernel=hac_kernel,
        # 収束は検証対象外（反復GMMが収束しなくてもラグは報告される）
        **(
            {"raise_on_non_convergence": False}
            if gmm_type == "iterated"
            else {}
        ),
    )
    res = our_fit(hac_lag_frame(n), options=options)
    assert res.cov_type == "classical"
    assert res.hac_bandwidth_used == hac_auto_lag(n)
    assert res.hac_kernel_used == (hac_kernel or "bartlett")


@pytest.mark.parametrize("estimator", ["2sls", "gmm"])
def test_hac_bandwidth_used_echoes_explicit_hac_bandwidth(
    iv_dataset, estimator
):
    options = IVOptions(
        estimator=estimator, cov_type="hac", hac_bandwidth=3, hac_time=ROW_TIME
    )
    assert our_fit(iv_dataset, options=options).hac_bandwidth_used == 3


@pytest.mark.parametrize(
    "options",
    [
        IVOptions(cov_type="hc1"),
        IVOptions(estimator="gmm", cov_type="hc1"),
        # `one_step`は重み行列を持たないため`gmm_weight_type`は使われない。
        IVOptions(estimator="gmm", gmm_type="one_step"),
        IVOptions(
            estimator="gmm", gmm_type="two_step", gmm_weight_type="robust"
        ),
    ],
    ids=["2sls_hc1", "gmm_hc1", "gmm_one_step", "gmm_robust_weight"],
)
def test_hac_bandwidth_used_is_none_unless_hac(iv_dataset, options):
    assert our_fit(iv_dataset, options=options).hac_bandwidth_used is None
