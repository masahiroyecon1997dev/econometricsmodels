"""WLSの独立実装（R: lm(weights=) + sandwich/lmtest）とのクロスチェックテスト。

主リファレンス（statsmodels）との厳密比較は`test_wls_reference.py`で行う。ここでは
`tests/fixtures/benchmarks/wls_crosscheck.json`
（`benchmark/linear/fixtures/generate_wls_crosscheck_fixtures.py`で生成）
を用いて、statsmodelsとは独立した実装（R）との一致を確認する。役割分担・
pyfixest除外の理由は`test_ols_crosscheck.py`と同じ。

classical/HC0-3/cluster/HACはRとほぼ機械精度で一致する（実測で相対誤差1e-13〜1e-15
程度）ため`RTOL_STRICT`で厳密比較する。HACのR側は`NeweyWest(adjust = FALSE)`
（`adjust = TRUE`（`kernHAC`の既定。`NeweyWest`の既定は`FALSE`）は共分散全体に`n/(n-k)`を掛けるが本実装・statsmodelsは
掛けず、これだけが差の全て。OLSと完全に同じ値で、WLSに固有の乖離は無い。
`benchmark/linear/references/run_lm_crosscheck.R`・`docs/spec/wls-spec.md`
「テスト」参照）。

係数・標準誤差に加え、t値・p値・信頼区間・R²・調整済みR²・AIC・BIC・対数尤度・
F統計量・F検定p値も検証する（`test_ols_crosscheck.py`と同じ方針）。

`include_intercept=False`（切片なし）・`confidence_level`非既定は、baseline
シナリオのみで全cov_type（classical/HC0-3/cluster/HAC）と組み合わせてRとも
数値照合する（`test_ols_crosscheck.py`と同じ方針の横展開）。

`predict()`と`augment(interval=...)`もRの`predict.lm`（重み付きの`lm`）と照合する
（`cov_type="classical"`だけ）。予測値と信頼区間は重みを使わず、予測区間の新規観測の
誤差分散だけが重み`w0`に反比例する（`sigma^2 / w0`。baselineの新規データは
`PREDICT_NEW_WEIGHT`を`weight`列に付けて渡し、Rは`predict(weights=)`で同じ重みを使う）。

Note:
    合成データはフィクスチャ生成時と同じ入力データを、`tests/
    fixtures/benchmarks/data/`に固定済みのCSVから読む（重み列`weight`も
    同じCSVに含まれる）。401ksubs（Wooldridge）は`load_wooldridge.py`経由で
    都度ロードする（データの再配布ライセンスが未確認のためCSVとして
    固定しない）。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
    assert_fields_close,
)
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _hac_helpers import ROW_TIME, with_row_time
from _helpers import load_wooldridge_dataset, with_cluster_groups
from _tolerances import TOLERANCES
from econometricsmodels import WLS, WLSOptions

from benchmark.common import imbalanced_cluster_groups
from benchmark.linear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    HAC_LAGS_EXPLICIT,
    NON_HAC_COV_TYPES,
    PREDICT_INTERVAL_LEVEL_DEFAULT,
    PREDICT_INTERVAL_LEVEL_NON_DEFAULT,
    PREDICT_NEW_DATA,
    PREDICT_NEW_WEIGHT,
    WLS_REGRESSOR_WEIGHT_DATASET,
)
from benchmark.linear.constants import (
    NUMERIC_SCENARIOS as SYNTHETIC_SCENARIOS,
)
from benchmark.linear.datasets import add_age_bin

FIXTURE_PATH = BENCHMARKS_DIR / "wls_crosscheck.json"

# classical/HC0-3/clusterはRとほぼ機械精度で一致する（実測で相対誤差1e-13〜1e-15
# 程度）。testing-policy.md「許容誤差」の基本方針（相対誤差1e-8）と揃える。
RTOL_STRICT = TOLERANCES["wls_crosscheck"]["rtol_strict"]


# 絶対誤差フロア（ref値が0近傍のとき相対誤差比較が意味を持たなくなるのを防ぐ）。
ATOL = TOLERANCES["wls_crosscheck"]["atol"]


@pytest.fixture(scope="module")
def crosscheck() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


_assert_dict_close = partial(assert_dict_close, rtol=RTOL_STRICT, atol=ATOL)
_assert_close = partial(assert_close, rtol=RTOL_STRICT, atol=ATOL)
_assert_fields_close = partial(
    assert_fields_close, rtol=RTOL_STRICT, atol=ATOL
)


def _assert_fit_stats_close(res, ref: dict, label: str, rtol: float) -> None:
    """R²・調整済みR²・AIC・BIC・対数尤度・F統計量・F検定p値・t値・p値・
    信頼区間の検証（`test_ols_crosscheck.py`と同じ方針）。
    """
    # 係数の分散共分散行列（`<手法>_cov_crosscheck.json`）も同じrtolで比べる。
    # 標準誤差（対角の平方根）の比較とは別に、非対角成分も検証する。
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=rtol
    )
    _assert_fields_close(
        res,
        ref,
        ("r_squared", "adj_r_squared", "aic", "bic", "log_likelihood"),
        label,
    )
    _assert_fields_close(
        res, ref, ("f_statistic", "f_p_value"), label, rtol=rtol
    )
    _assert_dict_close(
        res.test_stats, ref["test_stats"], f"{label}/test_stats", rtol=rtol
    )
    _assert_dict_close(
        res.p_values,
        ref["p_values"],
        f"{label}/p_values",
        rtol=rtol,
    )
    for name, (ref_lower, ref_upper) in ref["conf_int"].items():
        our_lower, our_upper = res.conf_int[name]
        _assert_close(
            our_lower, ref_lower, f"{label}/conf_lower/{name}", rtol=rtol
        )
        _assert_close(
            our_upper, ref_upper, f"{label}/conf_upper/{name}", rtol=rtol
        )


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", NON_HAC_COV_TYPES)
@pytest.mark.parametrize("scenario", SYNTHETIC_SCENARIOS)
def test_matches_r(crosscheck, scenario, cov_type):
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    options = WLSOptions(cov_type=cov_type)
    res = WLS(
        with_row_time(df), y="y", x=x_cols, weight="weight", options=options
    ).fit()

    ref = crosscheck["synthetic"][scenario][cov_type]
    label = f"{scenario}/{cov_type}/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


INTERVAL_KINDS = ("confidence", "prediction")


def _assert_interval_close(augmented, ref: dict, label: str) -> None:
    """`augment(interval=...)`の`lower`・`upper`が、Rの`predict.lm(interval=)`の
    `lwr`・`upr`と一致すること。
    """
    assert augmented.height == len(ref["lower"]) == len(ref["upper"])
    for i, (lower, upper) in enumerate(
        zip(augmented["lower"], augmented["upper"], strict=True)
    ):
        _assert_close(lower, ref["lower"][i], f"{label}/lower row {i}")
        _assert_close(upper, ref["upper"][i], f"{label}/upper row {i}")


@pytest.mark.parametrize("scenario", SYNTHETIC_SCENARIOS)
def test_predict_none_matches_r_fitted_values(crosscheck, scenario):
    """`predict(new_data=None)`が、重み付きの`lm`のRの`fitted()`（元のスケールの予測値。
    重みは関与しない）と一致すること。
    """
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    res = WLS(with_row_time(df), y="y", x=x_cols, weight="weight").fit()

    ref = crosscheck["synthetic"][scenario]["predict"]["fitted"]
    predicted = res.predict().to_list()

    assert len(predicted) == len(ref)
    for i, (our_val, ref_val) in enumerate(zip(predicted, ref, strict=True)):
        _assert_close(our_val, ref_val, f"{scenario}/predict(None)/R row {i}")


@pytest.mark.parametrize("kind", INTERVAL_KINDS)
@pytest.mark.parametrize("scenario", SYNTHETIC_SCENARIOS)
def test_augment_interval_matches_r(crosscheck, scenario, kind):
    """`augment(interval=...)`の学習データの信頼区間・予測区間がRの
    `predict(model, interval=...)`（重み付きの`lm`。予測区間は学習時の重みを使う）と
    一致すること（`cov_type="classical"`、既定の水準）。
    """
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    res = WLS(with_row_time(df), y="y", x=x_cols, weight="weight").fit()

    ref = crosscheck["synthetic"][scenario]["predict"]["intervals"][
        str(PREDICT_INTERVAL_LEVEL_DEFAULT)
    ]["training"][kind]

    _assert_interval_close(
        res.augment(interval=kind), ref, f"{scenario}/augment({kind})/R"
    )


@pytest.mark.parametrize("on_new_data", [True, False])
@pytest.mark.parametrize("kind", INTERVAL_KINDS)
@pytest.mark.parametrize(
    "level",
    [PREDICT_INTERVAL_LEVEL_DEFAULT, PREDICT_INTERVAL_LEVEL_NON_DEFAULT],
)
def test_augment_interval_baseline_matches_r(
    crosscheck, level, kind, on_new_data
):
    """baselineの新規データと学習データで、既定と非既定の水準の区間がRの
    `predict(model, newdata=..., weights=<新規観測の重み>, interval=..., level=...)`と
    一致すること。新規データは列順を入れ替え、重みの列（`weight`）も付けて渡す。
    予測区間の誤差分散は新規観測の重みに反比例する（`sigma^2 / w0`）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    res = WLS(
        with_row_time(df), y="y", x=["x1", "x2", "x3"], weight="weight"
    ).fit()
    entry = crosscheck["synthetic"]["baseline"]["predict"]["intervals"][
        str(level)
    ]
    if on_new_data:
        new_data = pl.DataFrame(
            {
                "weight": PREDICT_NEW_WEIGHT,
                **{
                    name: PREDICT_NEW_DATA[name] for name in ("x3", "x1", "x2")
                },
            }
        )
        augmented = res.augment(
            new_data=new_data, interval=kind, confidence_level=level
        )
        ref = entry["new"][kind]
    else:
        augmented = res.augment(interval=kind, confidence_level=level)
        ref = entry["training"][kind]

    _assert_interval_close(
        augmented, ref, f"baseline/augment({kind}, {level}, {on_new_data})/R"
    )


def test_cluster_matches_r(crosscheck):
    """クラスターロバストSE。generate_wls_crosscheck_fixtures.pyと同じ疑似
    グループ（行番号%10）を再現する。統計的な意味はなく、実装の動作確認用。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df = with_cluster_groups(df, 10)
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["cluster"]
    _assert_dict_close(res.params, ref["params"], "cluster/R params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], "cluster/R std_errors"
    )
    _assert_fit_stats_close(res, ref, "cluster/R", rtol=RTOL_STRICT)


def test_cluster_imbalanced_matches_r(crosscheck):
    """不均衡クラスタ（サイズ[2, 3, 5, 10, 30, 50]のタイル、
    OLSの同種ケース相当）。

    均等サイズの疑似グループ（行番号%10）だけでは見逃す、実務で起こりやすい
    グループサイズの偏りを持つケース（`testing-policy.md`「テスト用データセット」3.）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    groups = imbalanced_cluster_groups(df.height)
    df = df.with_columns(pl.Series("cluster_group", groups))
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["cluster_imbalanced"]
    _assert_dict_close(
        res.params, ref["params"], "cluster_imbalanced/R params"
    )
    _assert_dict_close(
        res.std_errors, ref["std_errors"], "cluster_imbalanced/R std_errors"
    )
    _assert_fit_stats_close(res, ref, "cluster_imbalanced/R", rtol=RTOL_STRICT)


def test_cluster_g2_matches_r(crosscheck):
    """クラスタ数境界（G=2、q=1でG>q）の成功パス（OLSの同種ケース相当）。

    説明変数1個（q=1）に絞っている。baseline既定の3個（q=3）のままG=2にすると、
    `rank(Ŝ)≤G-1`のためロバストWald検定のq×q部分行列が構造的に特異になり、
    `fit()`冒頭のバリデーションが`ValidationError`で弾く（成功パスにならない。
    `test_wls_validation.py::test_cluster_count_at_most_slopes_raises_validation_error`
    参照）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline_k1.csv")
    df = with_cluster_groups(df, 2)
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df), y="y", x=["x1"], weight="weight", options=options
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["cluster_g2"]
    _assert_dict_close(res.params, ref["params"], "cluster_g2/R params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], "cluster_g2/R std_errors"
    )
    _assert_fit_stats_close(res, ref, "cluster_g2/R", rtol=RTOL_STRICT)


@pytest.mark.parametrize(
    "scenario", ["high_condition_number", "moderate_multicollinearity"]
)
def test_cluster_ill_conditioned_matches_r(crosscheck, scenario):
    """悪条件・多重共線性シナリオとクラスターロバストSEの組み合わせ（OLSの
    同種ケース相当）。

    他のcov_typeと同様に、悪条件・多重共線性との組み合わせをクラスターでも
    確認する。均等な疑似グループ（行番号%10）のみ確認する（グルーピング
    パターン自体の網羅性は`test_cluster_matches_r`等`baseline`シナリオで確認）。
    """
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    df = with_cluster_groups(df, 10)
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"][scenario]["cluster"]
    label = f"{scenario}/cluster/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


def test_weight_in_x_matches_r(crosscheck):
    """`weight`と同じ列を`x`にも含める成功パス。

    列名の重複が許容されることの数値的な確認が目的で、cov_type間の
    挙動差を検証する趣旨ではないためclassicalのみ
    （`generate_wls_crosscheck_fixtures.py`と同じ方針）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    options = WLSOptions(cov_type="classical")
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3", "weight"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["weight_in_x"]
    _assert_dict_close(res.params, ref["params"], "weight_in_x/R params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], "weight_in_x/R std_errors"
    )
    _assert_fit_stats_close(res, ref, "weight_in_x/R", rtol=RTOL_STRICT)


@pytest.mark.parametrize("scenario", SYNTHETIC_SCENARIOS)
def test_hac_matches_r(crosscheck, scenario):
    """HAC標準誤差。フィクスチャ生成時に本実装の自動ラグ式で計算した
    ラグ（`hac_lag`）をそのまま使い、ラグ選択方式自体の違いを比較対象から
    除外した上でNewey-West公式自体の妥当性を確認する。全合成シナリオ
    （小標本・高次元・悪条件を含む）で他のcov_typeと同じ機械精度で一致する
    （R側が`adjust = FALSE`、`run_lm_crosscheck.R`参照）。
    """
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    ref = crosscheck["synthetic"][scenario]["hac"]
    options = WLSOptions(
        cov_type="hac", hac_bandwidth=ref["hac_lag"], hac_time=ROW_TIME
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=x_cols,
        weight="weight",
        options=options,
    ).fit()

    label = f"{scenario}/hac/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


@pytest.mark.parametrize("cov_type", [*NON_HAC_COV_TYPES, "hac"])
def test_regressor_weight_matches_r(crosscheck, cov_type):
    """説明変数（x1・x2）に依存し範囲の広い重み`exp(0.5*x1 - 0.5*x2)`
    （wideデータ、`WLS_REGRESSOR_WEIGHT_DATASET`）で、全cov_typeの統計量が
    Rと一致すること。HACはフィクスチャのラグ（`hac_lag`）を使う
    （`test_hac_matches_r`と同じ）。
    """
    scenario = WLS_REGRESSOR_WEIGHT_DATASET
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    ref = crosscheck["synthetic"][scenario][cov_type]
    if cov_type == "hac":
        options = WLSOptions(
            cov_type="hac", hac_bandwidth=ref["hac_lag"], hac_time=ROW_TIME
        )
    else:
        options = WLSOptions(cov_type=cov_type)
    res = WLS(
        with_row_time(df), y="y", x=x_cols, weight="weight", options=options
    ).fit()

    label = f"{scenario}/{cov_type}/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


def test_regressor_weight_cluster_matches_r(crosscheck):
    """説明変数に依存し範囲の広い重み×クラスターロバストSE。
    `generate_wls_crosscheck_fixtures.py`と同じ疑似グループ
    （行番号%10、G=10 > 傾き8個）。
    """
    scenario = WLS_REGRESSOR_WEIGHT_DATASET
    df = with_cluster_groups(
        pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv"), 10
    )
    x_cols = [
        c for c in df.columns if c not in ("y", "weight", "cluster_group")
    ]
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df), y="y", x=x_cols, weight="weight", options=options
    ).fit()

    ref = crosscheck["synthetic"][scenario]["cluster"]
    label = f"{scenario}/cluster/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


#
# include_intercept=False・confidence_level非既定（凍結フィクスチャ、baselineシナリオ、OLS側の横展開）。
# クラスターも含める。HACは`hac_lag`を使う専用テスト（`test_*_hac_matches_r`）で、
# 同じ`RTOL_STRICT`で確認する。


NO_INTERCEPT_AND_CONFIDENCE_LEVEL_STRICT_COV_TYPES = [
    *NON_HAC_COV_TYPES,
    "cluster",
]


def _options_kwargs_for_cov_type(df: pl.DataFrame, cov_type: str):
    """`cov_type="cluster"`のときのみ疑似グループ列を付け、
    `cluster`を返す。それ以外は`cluster=None`。
    """
    if cov_type == "cluster":
        return with_cluster_groups(df, 10), {"cluster": "cluster_group"}
    return df, {"cluster": None}


@pytest.mark.parametrize(
    "cov_type", NO_INTERCEPT_AND_CONFIDENCE_LEVEL_STRICT_COV_TYPES
)
def test_no_intercept_matches_r(crosscheck, cov_type):
    """`include_intercept=False`が、cov_typeによらずWLSでもRと一致すること
    （baselineシナリオ、classical/HC0-3/cluster、OLS側の横展開）。HACはフィクスチャの
    `hac_lag`を`hac_bandwidth`に渡す必要があるため`test_no_intercept_hac_matches_r`で
    別途確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df, kwargs = _options_kwargs_for_cov_type(df, cov_type)
    options = WLSOptions(include_intercept=False, cov_type=cov_type, **kwargs)
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["no_intercept"][cov_type]
    label = f"no_intercept/{cov_type}/R"
    assert res.param_names == ["x1", "x2", "x3"]
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


def test_no_intercept_hac_matches_r(crosscheck):
    """`include_intercept=False`のHAC標準誤差。フィクスチャ生成時の自動ラグ
    （`hac_lag`）をそのまま使う（`test_hac_matches_r`と同じ方針）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    ref = crosscheck["synthetic"]["baseline"]["no_intercept"]["hac"]
    options = WLSOptions(
        include_intercept=False,
        cov_type="hac",
        hac_bandwidth=ref["hac_lag"],
        hac_time=ROW_TIME,
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    label = "no_intercept/hac/R"
    assert res.param_names == ["x1", "x2", "x3"]
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label} std_errors",
        rtol=RTOL_STRICT,
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


@pytest.mark.parametrize(
    "cov_type", NO_INTERCEPT_AND_CONFIDENCE_LEVEL_STRICT_COV_TYPES
)
def test_confidence_level_matches_r(crosscheck, cov_type):
    """confidence_level非既定（`CONFIDENCE_LEVEL_NON_DEFAULT`）が、cov_type
    によらずWLSでもRと一致すること（baselineシナリオ、classical/HC0-3/
    cluster、OLS側の横展開）。HACはフィクスチャの
    `hac_lag`を`hac_bandwidth`に渡す必要があるため`test_confidence_level_hac_matches_r`で
    別途確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df, kwargs = _options_kwargs_for_cov_type(df, cov_type)
    options = WLSOptions(
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        cov_type=cov_type,
        **kwargs,
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    ref = crosscheck["synthetic"]["baseline"]["confidence_level"][cov_type]
    label = f"confidence_level/{cov_type}/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


def test_confidence_level_hac_matches_r(crosscheck):
    """confidence_level非既定のHAC標準誤差。フィクスチャ生成時の自動ラグ
    （`hac_lag`）をそのまま使う（`test_hac_matches_r`と同じ方針）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    ref = crosscheck["synthetic"]["baseline"]["confidence_level"]["hac"]
    options = WLSOptions(
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        cov_type="hac",
        hac_bandwidth=ref["hac_lag"],
        hac_time=ROW_TIME,
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    label = "confidence_level/hac/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label} std_errors",
        rtol=RTOL_STRICT,
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


@pytest.mark.parametrize("hac_bandwidth", HAC_LAGS_EXPLICIT)
def test_hac_bandwidth_matches_r(crosscheck, hac_bandwidth):
    """自動選択とは別に`hac_bandwidth`を明示指定したHAC標準誤差が、Rの
    `NeweyWest(lag = )`と一致すること（baselineシナリオ）。`hac_bandwidth=0`は
    HC0相当の境界値。ラグはフィクスチャの`hac_lag`ではなくパラメータの値を
    渡し、記録された`hac_lag`と一致することも確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    ref = crosscheck["synthetic"]["baseline"]["hac_lags"][str(hac_bandwidth)]
    assert ref["hac_lag"] == hac_bandwidth
    options = WLSOptions(
        cov_type="hac", hac_bandwidth=hac_bandwidth, hac_time=ROW_TIME
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    label = f"hac_bandwidth={hac_bandwidth}/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)
    assert res.hac_bandwidth_used == hac_bandwidth, (
        f"{label}/hac_bandwidth_used"
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", NON_HAC_COV_TYPES)
def test_401ksubs_matches_r(crosscheck, cov_type):
    """実データ（401ksubs、fsize==1）でのWLSクロスチェック。回帰式・重み定義は
    `test_wls_reference.py::test_401ksubs_matches_statsmodels`と揃える。
    HACは時系列順の無いクロスセクションデータのため対象外
    （`benchmark/linear/constants.py`のNON_HAC_COV_TYPESと同じ方針）。
    """
    df = load_wooldridge_dataset("401ksubs").filter(pl.col("fsize") == 1)
    df = df.with_columns((1.0 / pl.col("inc")).alias("inv_inc"))
    options = WLSOptions(cov_type=cov_type)

    res = WLS(
        with_row_time(df),
        y="nettfa",
        x=["inc", "incsq", "age", "agesq", "male", "e401k"],
        weight="inv_inc",
        options=options,
    ).fit()

    ref = crosscheck["wooldridge"]["401ksubs"][cov_type]
    label = f"401ksubs/{cov_type}/R"
    _assert_dict_close(res.params, ref["params"], f"{label} params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], f"{label} std_errors"
    )
    _assert_fit_stats_close(res, ref, label, rtol=RTOL_STRICT)


def test_401ksubs_cluster_matches_r(crosscheck):
    """実データ（401ksubs、fsize==1）でのクラスターロバストSE。地域等の実
    カテゴリ列が無いため、ageの分位ビン（8分位、`add_age_bin`）を疑似的な
    クラスター列として使う（`test_wls_reference.py`
    ::test_401ksubs_cluster_matches_statsmodelsと同じグループ構成）。
    """
    df = load_wooldridge_dataset("401ksubs").filter(pl.col("fsize") == 1)
    df = df.with_columns((1.0 / pl.col("inc")).alias("inv_inc"))
    df = add_age_bin(df)
    options = WLSOptions(cov_type="cluster", cluster="age_bin")

    res = WLS(
        with_row_time(df),
        y="nettfa",
        x=["inc", "incsq", "age", "agesq", "male", "e401k"],
        weight="inv_inc",
        options=options,
    ).fit()

    ref = crosscheck["wooldridge"]["401ksubs"]["cluster"]
    _assert_dict_close(res.params, ref["params"], "401ksubs/cluster/R params")
    _assert_dict_close(
        res.std_errors, ref["std_errors"], "401ksubs/cluster/R std_errors"
    )
    _assert_fit_stats_close(res, ref, "401ksubs/cluster/R", rtol=RTOL_STRICT)
