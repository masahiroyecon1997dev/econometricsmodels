"""WLSの主リファレンス（statsmodels）との数値照合テスト。

`tests/fixtures/benchmarks/wls.json`（`benchmark/linear/fixtures/
generate_wls_fixtures.py`で生成）を読み込み、合成データシナリオ×
classical/HC0-3/HAC + クラスター + 実データ（401ksubs）で、
係数・標準誤差・検定統計量・適合度統計量を相対誤差1e-8で厳密比較する
（`.claude/rules/testing-policy.md`「許容誤差」の基本方針。`test_ols_reference.py`
と同じ方針）。クラスター系（baselineの均等・不均衡・G=2グループ、
`CLUSTER_ILL_CONDITIONED_SCENARIOS`、401ksubs）も、係数・標準誤差だけでなく
t値・p値・信頼区間・適合度統計量まで`_check_result`で検証する。
`include_intercept=False`（切片なし）・`confidence_level`非既定も、
baselineシナリオで全cov_type（classical/HC0-3/cluster/HAC）と
組み合わせて同じフィクスチャ経由で検証する。
列のスケール・相関が大きい実データ（`EXACT_CLUSTER_CASES`）のクラスターロバスト推定は、
フィクスチャではなく有理数の厳密値と比べる（末尾の節）。

役割分担:
    - 構造・API・OLSとの不変条件回帰テスト: `test_wls_api.py`
    - `ValidationError`/`ComputationError` パス: `test_wls_validation.py`
    - 主リファレンス（statsmodels）との数値照合: このファイル
    - 独立実装（R）とのクロスチェック: `test_wls_crosscheck.py`

Note:
    合成データはフィクスチャ生成時と同じ入力データを、`tests/
    fixtures/benchmarks/data/`に固定済みのCSV（`benchmark/linear/freeze.py`
    参照）から読む（重み列`weight`も同じCSVに含まれる）。401ksubs
    （Wooldridge）は`load_wooldridge.py`経由で都度ロードする（データの
    再配布ライセンスが未確認のためCSVとして固定しない）。
"""

from __future__ import annotations

from functools import partial

import polars as pl
import pytest
from _assertions import (
    assert_close,
    assert_dict_close,
    assert_fields_close,
    assert_inference_close,
)
from _constants import BENCHMARKS_DIR, DATA_DIR, WIDE_X
from _exact_cluster import (
    EXACT_CLUSTER_CASES,
    REGION,
    WEIGHT,
    exact_cluster_inference,
    load_exact_cluster_case,
)
from _fixture_cov import load_fixtures_with_cov
from _helpers import (
    ROW_TIME,
    load_wooldridge_dataset,
    with_cluster_groups,
    with_row_time,
)
from _ols_helpers import sm_wls_fit
from _tolerances import TOLERANCES
from econometricsmodels import WLS, WLSOptions

from benchmark.common import imbalanced_cluster_groups

# SCENARIOS/COV_TYPESはフィクスチャ生成と常に一致させる必要があるため、
# `benchmark/linear/constants.py`をimportして単一の定義元にする。
from benchmark.linear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    COV_TYPES,
    HAC_LAGS_EXPLICIT,
    NON_HAC_COV_TYPES,
    WLS_REGRESSOR_WEIGHT_DATASET,
)
from benchmark.linear.constants import (
    NUMERIC_SCENARIOS as SCENARIOS,
)
from benchmark.linear.datasets import add_age_bin

FIXTURE_PATH = BENCHMARKS_DIR / "wls.json"

RTOL = TOLERANCES["wls_reference"]["rtol"]
ATOL = TOLERANCES["wls_reference"]["atol"]
RTOL_EXACT = TOLERANCES["wls_exact_cluster"]["rtol"]

# HACのラグは`hac_bandwidth`を省略して本実装の自動選択に任せる。フィクスチャ生成側
# （benchmark/linear/references/statsmodels_ref.py）は同じ式（`hac_auto_lag(n)`）で
# 選んだラグを`hac_lag`に残しており、`_check_result`が`hac_bandwidth_used`との一致を
# 確認する（Rクロスチェックも同じラグで照合する）。


@pytest.fixture(scope="module")
def fixtures() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


_assert_close = partial(assert_close, rtol=RTOL, atol=ATOL)
_assert_dict_close = partial(assert_dict_close, rtol=RTOL, atol=ATOL)
_assert_fields_close = partial(assert_fields_close, rtol=RTOL, atol=ATOL)


def _check_result(res, ref: dict, label: str) -> None:
    assert_inference_close(res, ref, label, rtol=RTOL, atol=ATOL)

    _assert_fields_close(
        res,
        ref,
        (
            "r_squared",
            "adj_r_squared",
            "f_statistic",
            "f_p_value",
            "aic",
            "bic",
            "log_likelihood",
        ),
        label,
    )
    assert res.n_obs == ref["nobs"], f"{label}/n_obs"
    if res.cov_type == "hac":
        # `hac_lag`が無い（フィクスチャ再生成で落ちた）場合はKeyErrorで失敗させる。
        assert res.hac_bandwidth_used == ref["hac_lag"], (
            f"{label}/hac_bandwidth_used"
        )


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.mark.parametrize("cov_type", COV_TYPES)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_matches_statsmodels(fixtures, scenario, cov_type):
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
    options = WLSOptions(cov_type=cov_type, **kwargs)
    res = WLS(
        with_row_time(df), y="y", x=x_cols, weight="weight", options=options
    ).fit()

    _check_result(
        res,
        fixtures["synthetic"][scenario][cov_type],
        f"{scenario}/{cov_type}",
    )


def test_cluster_matches_statsmodels(fixtures):
    """クラスターロバストSE。`generate_wls_fixtures.py`と同じ疑似グループ
    （行番号%10）を再現する。統計的な意味はなく、実装の動作確認用のため
    `baseline`シナリオのみ。params/std_errorsだけでなくt値・p値・信頼区間・適合度統計量
    まで`_check_result`で検証する。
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

    _check_result(res, fixtures["synthetic"]["baseline"]["cluster"], "cluster")


def test_cluster_imbalanced_matches_statsmodels(fixtures):
    """不均衡クラスタ（サイズ[2, 3, 5, 10, 30, 50]のタイル、OLSの同種ケース相当）。

    均等サイズの疑似グループ（行番号%10）だけでは見逃す、実務で起こりやすい
    グループサイズの偏りを持つケース（`testing-policy.md`「テスト用データセット」3.）。
    params/std_errorsに加えt値・p値・信頼区間・適合度統計量も検証する。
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

    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["cluster_imbalanced"],
        "cluster_imbalanced",
    )


def test_cluster_g2_matches_statsmodels(fixtures):
    """クラスタ数境界（G=2、q=1でG>q）の成功パス（OLSの同種ケース相当）。

    説明変数1個（q=1）に絞っている。baseline既定の3個（q=3）のままG=2にすると、
    `rank(Ŝ)≤G-1`のためロバストWald検定のq×q部分行列が構造的に特異になり、
    `fit()`冒頭のバリデーションが`ValidationError`で弾く（成功パスにならない。
    `test_cluster_count_at_most_slopes_raises_validation_error`参照）。
    params/std_errorsに加えt値・p値・信頼区間・適合度統計量も検証する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline_k1.csv")
    df = with_cluster_groups(df, 2)
    options = WLSOptions(cov_type="cluster", cluster="cluster_group")
    res = WLS(
        with_row_time(df), y="y", x=["x1"], weight="weight", options=options
    ).fit()

    _check_result(
        res, fixtures["synthetic"]["baseline"]["cluster_g2"], "cluster_g2"
    )


@pytest.mark.parametrize(
    "scenario", ["high_condition_number", "moderate_multicollinearity"]
)
def test_cluster_ill_conditioned_matches_statsmodels(fixtures, scenario):
    """悪条件・多重共線性シナリオとクラスターロバストSEの組み合わせ（OLSの
    同種ケース相当）。

    クラスターロバスト共分散`Ŝ=(X'X)⁻¹(...)`は`(X'X)⁻¹`を他のcov_type
    （classical/HC0-3/HAC）と共有するため、悪条件・多重共線性との組み合わせでの
    数値的挙動をクラスターでも確認する。均等な疑似グループ（行番号%10）のみ確認する
    （グルーピングパターン自体の網羅性は`test_cluster_matches_statsmodels`等
    `baseline`シナリオで確認済みのため重複させない）。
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

    _check_result(
        res, fixtures["synthetic"][scenario]["cluster"], f"{scenario}/cluster"
    )


def test_weight_in_x_matches_statsmodels(fixtures):
    """`weight`と同じ列を`x`にも含める成功パス。

    列名の重複が許容されることの数値的な確認が目的で、cov_type間の
    挙動差を検証する趣旨ではないためclassicalのみ
    （`generate_wls_fixtures.py`と同じ方針）。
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

    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["weight_in_x"],
        "baseline/weight_in_x",
    )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_regressor_weight_matches_statsmodels(fixtures, cov_type):
    """説明変数（x1・x2）に依存し範囲の広い重み`exp(0.5*x1 - 0.5*x2)`
    （wideデータ、`WLS_REGRESSOR_WEIGHT_DATASET`）で、全cov_typeの統計量が
    凍結フィクスチャと一致すること。

    重みが一様乱数（`NUMERIC_SCENARIOS`）や`|x1|`にだけ依存する重み
    （heteroskedastic）のときは見えない、重みの変動が大きく複数の説明変数と
    相関するときだけ現れる不具合を拾う。
    """
    scenario = WLS_REGRESSOR_WEIGHT_DATASET
    df = pl.read_csv(DATA_DIR / f"synthetic_{scenario}.csv")
    x_cols = [c for c in df.columns if c not in ("y", "weight")]
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
    options = WLSOptions(cov_type=cov_type, **kwargs)
    res = WLS(
        with_row_time(df), y="y", x=x_cols, weight="weight", options=options
    ).fit()

    _check_result(
        res,
        fixtures["synthetic"][scenario][cov_type],
        f"{scenario}/{cov_type}",
    )


def test_regressor_weight_cluster_matches_statsmodels(fixtures):
    """説明変数に依存し範囲の広い重み×クラスターロバストSE。
    `generate_wls_fixtures.py`と同じ疑似グループ（行番号%10、G=10 > 傾き8個）。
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

    _check_result(
        res,
        fixtures["synthetic"][scenario]["cluster"],
        f"{scenario}/cluster",
    )


# ── 凍結フィクスチャとの数値照合（オプション） ────────────────────────


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_no_intercept_matches_statsmodels(fixtures, cov_type):
    """`include_intercept=False`（切片なし）が、cov_typeによらずWLSでも
    statsmodelsと一致すること（baselineシナリオ）。クラスターは
    `test_no_intercept_cluster_matches_statsmodels`で別途確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
    options = WLSOptions(include_intercept=False, cov_type=cov_type, **kwargs)
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    assert res.param_names == ["x1", "x2", "x3"]
    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["no_intercept"][cov_type],
        f"no_intercept/{cov_type}",
    )


def test_no_intercept_cluster_matches_statsmodels(fixtures):
    """`include_intercept=False`（切片なし）×クラスターロバストSEの組み合わせ
    （OLS側の横展開）。

    均等な疑似グループ（行番号%10）のみ（グルーピングパターン自体の網羅性は
    `test_cluster_matches_statsmodels`等baselineシナリオで確認済み）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df = with_cluster_groups(df, 10)
    options = WLSOptions(
        include_intercept=False,
        cov_type="cluster",
        cluster="cluster_group",
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    assert res.param_names == ["x1", "x2", "x3"]
    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["no_intercept"]["cluster"],
        "no_intercept/cluster",
    )


@pytest.mark.parametrize("cov_type", COV_TYPES)
def test_confidence_level_matches_statsmodels(fixtures, cov_type):
    """confidence_level非既定が、cov_typeによらずWLSでもstatsmodelsと一致
    すること（baselineシナリオ）。幅の単調性は`test_wls_api.py::
    test_confidence_level_changes_interval_width`で確認する。クラスターは
    `test_confidence_level_cluster_matches_statsmodels`で別途確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    kwargs = {"hac_time": ROW_TIME} if cov_type == "hac" else {}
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

    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["confidence_level"][cov_type],
        f"confidence_level/{cov_type}",
    )


def test_confidence_level_cluster_matches_statsmodels(fixtures):
    """confidence_level非既定×クラスターロバストSEの組み合わせ（OLS側の
    横展開）。

    均等な疑似グループ（行番号%10）のみ（グルーピングパターン自体の網羅性は
    `test_cluster_matches_statsmodels`等baselineシナリオで確認済み）。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
    df = with_cluster_groups(df, 10)
    options = WLSOptions(
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
        cov_type="cluster",
        cluster="cluster_group",
    )
    res = WLS(
        with_row_time(df),
        y="y",
        x=["x1", "x2", "x3"],
        weight="weight",
        options=options,
    ).fit()

    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["confidence_level"]["cluster"],
        "confidence_level/cluster",
    )


@pytest.mark.parametrize("hac_bandwidth", HAC_LAGS_EXPLICIT)
def test_hac_bandwidth_matches_statsmodels(fixtures, hac_bandwidth):
    """自動選択とは別に`hac_bandwidth`を明示指定したHAC標準誤差が、statsmodelsの
    `maxlags`と一致すること（baselineシナリオ）。`hac_bandwidth=0`はHC0相当の
    境界値。自動ラグは合成データ・実データの`hac`ケースで確認する。
    """
    df = pl.read_csv(DATA_DIR / "synthetic_baseline.csv")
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

    _check_result(
        res,
        fixtures["synthetic"]["baseline"]["hac_lags"][str(hac_bandwidth)],
        f"hac_bandwidth={hac_bandwidth}",
    )


# ── 凍結フィクスチャとの数値照合（実データ） ──────────────────────────


@pytest.mark.parametrize("cov_type", NON_HAC_COV_TYPES)
def test_401ksubs_matches_statsmodels(fixtures, cov_type):
    """実データ（401ksubs、fsize==1）でのWLSベンチマーク。

    回帰式・重み定義は`docs/spec/wls-spec.md`
    「テスト」参照（`nettfa ~ inc + incsq + age + agesq + male + e401k`、
    重み=1/inc）。HACは時系列順の無いクロスセクションデータのため対象外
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

    _check_result(
        res,
        fixtures["wooldridge"]["401ksubs"][cov_type],
        f"401ksubs/{cov_type}",
    )


def test_401ksubs_cluster_matches_statsmodels(fixtures):
    """実データ（401ksubs、fsize==1）でのクラスターロバストSE。

    地域等の実カテゴリ列が無いため、ageの分位ビン（8分位、`add_age_bin`）を
    疑似的なクラスター列として使う（`testing-policy.md`「実データでの
    グループ列も検証する」）。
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

    _check_result(
        res, fixtures["wooldridge"]["401ksubs"]["cluster"], "401ksubs/cluster"
    )


# ── ライブ statsmodels との照合 ───────────────────────────────────────


@pytest.mark.parametrize("cov_type", ["classical", "cluster"])
def test_wide_dataset_per_name_statistics_match_statsmodels(
    wide_dataset, cov_type
):
    """説明変数8列（x1..x8）で、係数・標準誤差・t値・p値・信頼区間が列名ごとに、
    また全体Fがstatsmodelsと一致すること（列の取り違えは、値の並びが入れ替わる形で
    現れる）。`cluster`はクラスターごとのスコアを列別に合計するため、classicalとは
    別に確認する（クラスター数10 > 傾き数8）。
    """
    sm_res = sm_wls_fit(wide_dataset, cov_type, x=WIDE_X)
    cluster = "cluster" if cov_type == "cluster" else None
    res = WLS(
        wide_dataset,
        y="y",
        x=WIDE_X,
        weight="weight",
        options=WLSOptions(cov_type=cov_type, cluster=cluster),
    ).fit()
    sm_ci = sm_res.conf_int(alpha=0.05)

    for i, name in enumerate(res.param_names):
        _assert_close(res.params[name], sm_res.params[i], f"params/{name}")
        _assert_close(res.std_errors[name], sm_res.bse[i], f"se/{name}")
        _assert_close(res.test_stats[name], sm_res.tvalues[i], f"t/{name}")
        _assert_close(res.p_values[name], sm_res.pvalues[i], f"p/{name}")
        _assert_close(res.conf_int[name][0], sm_ci[i][0], f"ci_lower/{name}")
        _assert_close(res.conf_int[name][1], sm_ci[i][1], f"ci_upper/{name}")
    _assert_close(res.f_statistic, sm_res.fvalue, "f_statistic")


# ── 厳密値（有理数）との照合（実データ） ──────────────────────────────


@pytest.mark.parametrize("case_name", list(EXACT_CLUSTER_CASES))
def test_cluster_badly_scaled_real_data_matches_exact_values(case_name):
    """列のスケール・相関が大きい実データで、クラスターロバストの係数・標準誤差・全体Fが
    有理数の厳密値と一致すること。重みは`w = (1 + ダミー)²`で、厳密値は`√w`倍した変数の
    OLSとして求める。`card_poly`（経験年数の4次多項式）は、`X'X`を明示的に反転してサンドイッチを
    組む経路では全体Fがずれる設計で、その経路の再発を検出する。
    """
    df, case = load_exact_cluster_case(load_wooldridge_dataset, case_name)
    assert df[REGION].n_unique() == case.n_clusters
    exact, f_exact = exact_cluster_inference(df, case, weighted=True)

    res = WLS(
        df,
        y=case.y,
        x=case.x,
        weight=WEIGHT,
        options=WLSOptions(cov_type="cluster", cluster=REGION),
    ).fit()

    assert res.param_names == ["const", *case.x]
    label = f"{case_name}/cluster/exact"
    for name, beta, se in zip(
        res.param_names, exact.beta, exact.se, strict=True
    ):
        assert_close(
            res.params[name],
            beta,
            f"{label} params/{name}",
            rtol=RTOL_EXACT,
            atol=0.0,
        )
        assert_close(
            res.std_errors[name],
            se,
            f"{label} std_errors/{name}",
            rtol=RTOL_EXACT,
            atol=0.0,
        )
    assert_close(
        res.f_statistic,
        f_exact,
        f"{label} f_statistic",
        rtol=RTOL_EXACT,
        atol=0.0,
    )
