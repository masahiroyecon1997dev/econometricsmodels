"""結果とオプションのpickle・`copy`のテスト。

`multiprocessing`・`joblib`・キャッシュに載せられるように、`pickle`・`copy.copy`・`copy.deepcopy`で
往復しても元と同じ値・同じ挙動になることを確かめる。往復には`fit()`に渡した`polars.DataFrame`
（`source_data`）も含まれるので、`augment()`と事後診断も往復後に動く。

- 対象クラスの網羅: `_lib`の`#[pyclass]`を列挙し、pickleに対応したクラスが`SAMPLES`（往復の
  見本）と一致すること。クラスを足してpickle対応を忘れたとき、`SAMPLES`にも足し忘れたときに落ちる。
- 往復: 全プロトコルで`pickle`、`copy.copy`、`copy.deepcopy`。
- Pythonのラッパー（`OLSResults`等）: 公開プロパティ・`predict()`・`augment()`・事後診断が往復後も一致する。
- 復元の失敗: 形式の版・種別・キーの集合・値の型が合わない状態は`PICKLE_FORMAT_MISMATCH`。
- 別プロセス: `spawn`の子プロセスへオプションと結果を送り、子プロセスで推定した結果を受け取る。
"""

from __future__ import annotations

import copy
import inspect
import math
import pickle
import threading
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import polars as pl
import pytest
from _constants import MARGEFF_AT
from _cross_method_helpers import fit_fe, fit_re
from _dtype_helpers import make_frame
from _errors import raises_error
from _heckman_data import heckman_dataset
from _helpers import effects_by_label
from econometricsmodels import (
    FE,
    FEIV,
    IV,
    OLS,
    WLS,
    ErrorCode,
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
    _lib,
)

PROTOCOLS = range(pickle.HIGHEST_PROTOCOL + 1)

# `fit()`の途中結果を包むだけで、利用者が保持しない内部の型（すぐ`dataclass`に包まれる）。
TRANSIENT = frozenset(
    {
        "WhiteTestOutput",
        "BreuschPaganTestOutput",
        "BreuschGodfreyTestOutput",
        "JarqueBeraTestOutput",
        "ResetTestOutput",
        "DurbinWatsonTestOutput",
        "CraggDonaldOutput",
        "KleibergenPaapOutput",
        "EffectiveFOutput",
        "CStatisticOutput",
        "PreTrendTestOutput",
    }
)


def _frame() -> pl.DataFrame:
    """未使用の列（`unused`）・重み（`w`）・重複しない順序列（`order`）を足した、全手法で使えるデータ。"""
    return make_frame().with_columns(
        w=(pl.col("t") + 1).cast(pl.Float64),
        unused=pl.col("entity").cast(pl.Utf8),
        order=pl.int_range(pl.len()),
    )


def _fit_ols():
    return OLS(_frame(), y="y", x=["x1", "x2"]).fit()


def _fit_ols_cluster():
    return OLS(
        _frame(),
        y="y",
        x=["x1", "x2"],
        options=OLSOptions(cov_type="cluster", cluster="entity"),
    ).fit()


def _fit_wls():
    return WLS(_frame(), y="y", x=["x1", "x2"], weight="w").fit()


def _fit_iv(**options):
    return IV(
        _frame(),
        y="y",
        x_endog=["x1"],
        x_exog=["x2"],
        instruments=["z", "z2"],
        options=IVOptions(**options),
    ).fit()


def _binary_options(model, options: dict[str, object]):
    option_class = LogitOptions if model is Logit else ProbitOptions
    return option_class(**options)


def _logit_raw():
    return Logit(_frame(), y="y01", x=["x1", "x2"]).fit()._raw


def _probit_raw():
    return Probit(_frame(), y="y01", x=["x1", "x2"]).fit()._raw


def _multinomial_logit_raw():
    # 説明変数は1個。共分散は`(J-1)k`の2乗の大きさで、2個だと小さい`_frame()`では、観測数に比例する
    # バイト列が無いことの検査（`test_fitted_state_holds_no_design_matrix`）の閾値を超える。
    return MultinomialLogit(_frame(), y="yo", x=["x1"]).fit()._raw


def _ordered_logit_raw():
    return OrderedLogit(_frame(), y="yo", x=["x1", "x2"]).fit()._raw


def _ordered_probit_raw():
    return OrderedProbit(_frame(), y="yo", x=["x1", "x2"]).fit()._raw


def _tobit_raw():
    options = TobitOptions(lower=0.0)
    return Tobit(_frame(), y="yc", x=["x1", "x2"], options=options).fit()._raw


def _heckman_frame() -> pl.DataFrame:
    """選択の指示`s`を持ち、選択されない行の`y`と`x2`がnullのデータ。"""
    return (
        _frame()
        .with_columns(s=pl.col("y01") == 1)
        .with_columns(
            yh=pl.when(pl.col("s")).then(pl.col("y")),
            x2=pl.when(pl.col("s")).then(pl.col("x2")),
        )
    )


def _heckman_raw(**options):
    return _lib.fit_heckman(
        _heckman_frame(),
        "yh",
        ["x1", "x2"],
        "s",
        ["x1", "z"],
        _lib.HeckmanOptions(**options),
    )


def _did_raw() -> object:
    """後半6個体が時点3から処置のDIDの結果。時点の値が`Date`の列を持つ。"""
    treated = pl.col("entity") >= 4
    frame = _frame().with_columns(
        d=treated.cast(pl.Int64),
        t=pl.date(2000 + pl.col("t"), 1, 1),
        adopt=pl.when(treated).then(pl.date(2003, 1, 1)),
    )
    return _lib.fit_did(
        frame,
        "y",
        "d",
        "adopt",
        "entity",
        "t",
        _lib.DIDOptions(cov_type="cluster", cluster="entity"),
    )


# クラス名 -> 往復する見本を作る関数。結果は`_lib`の本体（ラッパーの`_raw`）を使う。
# オプションには、既定値から変えた値を入れる（既定値のままだと取りこぼしに気づけない）。
SAMPLES = {
    "OLSOptions": lambda: OLSOptions(
        cov_type="hac",
        include_intercept=False,
        confidence_level=0.9,
        hac_bandwidth=2,
        hac_time="t",
    ),
    "WLSOptions": lambda: WLSOptions(
        cov_type="hac",
        include_intercept=False,
        confidence_level=0.8,
        cluster="cluster",
        hac_bandwidth=1,
        hac_time="t",
    ),
    "LogitOptions": lambda: LogitOptions(
        cov_type="hc1",
        include_intercept=False,
        confidence_level=0.7,
        cluster="entity",
        solver="bfgs",
        max_iter=77,
        tol=1e-7,
        raise_on_non_convergence=False,
    ),
    "ProbitOptions": lambda: ProbitOptions(
        cov_type="cluster", cluster="entity", solver="lbfgs", max_iter=55
    ),
    "MultinomialLogitOptions": lambda: MultinomialLogitOptions(
        cov_type="hc0",
        include_intercept=False,
        confidence_level=0.6,
        cluster="entity",
        solver="bfgs",
        max_iter=44,
        tol=1e-6,
        raise_on_non_convergence=False,
        base_category=3,
    ),
    "OrderedLogitOptions": lambda: OrderedLogitOptions(
        cov_type="hc1",
        confidence_level=0.7,
        cluster="entity",
        solver="bfgs",
        max_iter=77,
        tol=1e-7,
        raise_on_non_convergence=False,
    ),
    "OrderedProbitOptions": lambda: OrderedProbitOptions(
        cov_type="opg",
        confidence_level=0.8,
        cluster="entity",
        solver="lbfgs",
        max_iter=66,
        tol=1e-9,
        raise_on_non_convergence=False,
    ),
    "TobitOptions": lambda: TobitOptions(
        lower=0.5,
        upper=2.5,
        tol=1e-6,
        include_intercept=False,
        cluster="entity",
        raise_on_non_convergence=False,
    ),
    "IVOptions": lambda: IVOptions(
        estimator="gmm",
        include_intercept=False,
        cluster="cluster",
        hac_bandwidth=3,
        hac_time="t",
        gmm_type="iterated",
        gmm_weight_type="hc1",
        gmm_max_iter=9,
        gmm_tol=1e-5,
        raise_on_non_convergence=False,
        confidence_level=0.99,
    ),
    "FEOptions": lambda: FEOptions(
        cov_type="dk",
        confidence_level=0.85,
        cluster="entity",
        dk_time="t",
        dk_bandwidth=1,
        dk_kernel="qs",
    ),
    "FEIVOptions": lambda: _lib.FEIVOptions(
        estimator="gmm",
        cov_type="dk",
        confidence_level=0.85,
        cluster="entity",
        dk_time="t",
        dk_bandwidth=1,
        dk_kernel="parzen",
        gmm_type="iterated",
        gmm_weight_type="cluster",
        gmm_max_iter=9,
        gmm_tol=1e-5,
        raise_on_non_convergence=False,
        max_iter=500,
    ),
    "REOptions": lambda: REOptions(
        cov_type="cluster",
        cluster="cluster",
        variance_method="wallace_hussain",
        dk_kernel="parzen",
        tol=1e-6,
        max_iter=50,
    ),
    "OLSResult": lambda: _fit_ols()._raw,
    "WLSResult": lambda: _fit_wls()._raw,
    "REResult": lambda: (
        fit_re(
            _frame(),
            two_way=True,
            time_column="t",
            cov_type="dk",
            dk_time="t",
            dk_bandwidth=1,
            dk_kernel="qs",
        )._raw
    ),
    "IVResult": lambda: _fit_iv()._raw,
    "FEResult": lambda: (
        fit_fe(
            _frame(),
            two_way=True,
            time_column="t",
            cov_type="dk",
            dk_time="t",
            dk_bandwidth=1,
            dk_kernel="parzen",
        )._raw
    ),
    "FEIVResult": lambda: _lib.fit_fe_iv(
        _frame(),
        "y",
        ["x2"],
        ["x1"],
        ["z", "z2"],
        ["entity", "t"],
        _lib.FEIVOptions(
            cov_type="dk", dk_time="t", dk_bandwidth=1, dk_kernel="qs"
        ),
    ),
    "LogitResult": _logit_raw,
    "TobitResult": _tobit_raw,
    "ProbitResult": _probit_raw,
    "MultinomialLogitResult": _multinomial_logit_raw,
    "OrderedLogitResult": _ordered_logit_raw,
    "OrderedProbitResult": _ordered_probit_raw,
    "HeckmanOptions": lambda: _lib.HeckmanOptions(
        cov_type="cluster",
        include_intercept=False,
        confidence_level=0.9,
        cluster="entity",
        solver="bfgs",
        max_iter=66,
        tol=1e-7,
        raise_on_non_convergence=False,
    ),
    # 頑健な共分散は、1段目の`V_γ`と`γ`のブロックが違う。
    "HeckmanResult": lambda: _heckman_raw(cov_type="hc0"),
    "DIDOptions": lambda: _lib.DIDOptions(
        cov_type="cluster",
        confidence_level=0.9,
        cluster="entity",
        covariates=["x1"],
        control_group="not_yet_treated",
        anticipation=1,
        relative_time="values",
        repeated_cross_section=True,
    ),
    "DIDResult": lambda: _did_raw(),
    "MarginalEffectsResult": lambda: _logit_raw().marginal_effects(),
    "CategoryMarginalEffectsResult": lambda: (
        _ordered_logit_raw().marginal_effects()
    ),
    "CensoringFitCheckResult": lambda: _tobit_raw().censoring_fit_check(),
    "CensoringFitCategoryResult": lambda: (
        _tobit_raw().censoring_fit_check().uncensored
    ),
}


def _lib_classes() -> dict[str, type]:
    """`_lib`の`#[pyclass]`（例外クラスを除く）。"""
    return {
        name: cls
        for name, cls in inspect.getmembers(_lib, inspect.isclass)
        if cls.__module__ == _lib.__name__ and not issubclass(cls, Exception)
    }


def _same(a: object, b: object) -> bool:
    """`NaN`同士を等しいとみなす、入れ子の値の一致。"""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, pl.DataFrame):
        # `equals`はdtypeを見ないので、スキーマも比べる。
        return (
            isinstance(b, pl.DataFrame)
            and a.schema == b.schema
            and a.equals(b)
        )
    if isinstance(a, pl.Series):
        return (
            isinstance(b, pl.Series)
            and a.name == b.name
            and a.equals(b, null_equal=True)
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(a[k], b[k]) for k in a)
        )
    if isinstance(a, list | tuple):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b, strict=True))
        )
    if type(a).__module__ == _lib.__name__ and not isinstance(a, Exception):
        # `_lib`のpyclass（ネストした結果）は`==`を持たないので、公開属性で比べる。
        return type(a) is type(b) and _same(_public_state(a), _public_state(b))
    return a == b


def _public_state(obj: object) -> dict[str, object]:
    """利用者が読める属性（メソッドを除く）。`_lib`のクラスは`#[pyo3(get)]`の値。"""
    cls = type(obj)
    names = [
        n
        for n in dir(cls)
        if not n.startswith("_") and not callable(getattr(cls, n))
    ]
    return {n: getattr(obj, n) for n in names}


def _assert_same_state(a: object, b: object) -> None:
    assert type(a) is type(b)
    state_a, state_b = _public_state(a), _public_state(b)
    assert state_a, f"{type(a).__name__} exposes no public attribute"
    for name, value in state_a.items():
        assert _same(value, state_b[name]), name


@pytest.fixture(scope="module")
def samples() -> dict[str, object]:
    return {name: make() for name, make in SAMPLES.items()}


# ── 対象クラスの網羅 ─────────────────────────────────────────────


def test_every_lib_class_is_picklable_or_listed() -> None:
    """`_lib`のクラスは、往復の見本があるか、内部の型として挙げられている。

    クラスを足してpickle対応を忘れた、または見本を足し忘れたときに落ちる。
    """
    classes = _lib_classes()
    unaccounted = set(classes) - set(SAMPLES) - TRANSIENT
    assert not unaccounted, f"add a __reduce__ and a sample for {unaccounted}"
    stale = (set(SAMPLES) | TRANSIENT) - set(classes)
    assert not stale, f"no such class in _lib: {stale}"
    assert not (set(SAMPLES) & TRANSIENT)


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_sampled_class_defines_reduce(name: str) -> None:
    assert _lib_classes()[name].__reduce__ is not object.__reduce__


# ── 往復 ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_pickle_round_trip_keeps_every_attribute(
    samples: dict[str, object], name: str, protocol: int
) -> None:
    original = samples[name]
    clone = pickle.loads(pickle.dumps(original, protocol=protocol))
    assert clone is not original
    _assert_same_state(original, clone)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_copy_keeps_every_attribute(
    samples: dict[str, object], name: str, copier
) -> None:
    original = samples[name]
    clone = copier(original)
    assert clone is not original
    _assert_same_state(original, clone)


def test_shallow_copy_shares_the_training_data_and_deepcopy_does_not() -> None:
    """`copy.copy`は元のDataFrameを共有し、`copy.deepcopy`は複製する（利用者向けガイドの記述）。"""
    result = _fit_ols()
    source = _reduce_args(result._raw)[2]["source_data"]
    assert _reduce_args(copy.copy(result)._raw)[2]["source_data"] is source
    assert (
        _reduce_args(copy.deepcopy(result)._raw)[2]["source_data"]
        is not source
    )
    # ラッパーを介さない`_lib`の結果でも同じ。
    assert _reduce_args(copy.copy(result._raw))[2]["source_data"] is source
    assert (
        _reduce_args(copy.deepcopy(result._raw))[2]["source_data"]
        is not source
    )


def test_restored_options_are_independent_and_mutable() -> None:
    original = OLSOptions(cov_type="hc1")
    clone = pickle.loads(pickle.dumps(original))
    clone.confidence_level = 0.5
    assert original.confidence_level == 0.95
    assert clone.cov_type == "hc1"


def test_restored_options_run_a_fit() -> None:
    options = pickle.loads(pickle.dumps(OLSOptions(cov_type="hc3")))
    direct = OLS(_frame(), y="y", x=["x1"], options=OLSOptions(cov_type="hc3"))
    restored = OLS(_frame(), y="y", x=["x1"], options=options)
    assert direct.fit().std_errors == restored.fit().std_errors


@pytest.mark.parametrize(
    "options",
    [
        TobitOptions(lower=0.0),
        TobitOptions(upper=2.5),
        TobitOptions(lower=0.5, upper=2.5),
    ],
    ids=["lower_only", "upper_only", "both"],
)
def test_censoring_fit_check_round_trips_with_and_without_each_bound(
    options: TobitOptions,
) -> None:
    # 境界の外の値があると`fit()`が拒否するので、`y`を使う境界で打ち切る。
    frame = _frame().with_columns(
        yc=pl.col("y").clip(options.lower, options.upper)
    )
    check = (
        Tobit(frame, y="yc", x=["x1", "x2"], options=options)
        .fit()
        ._raw.censoring_fit_check()
    )
    assert (check.lower is None) == (options.lower is None)
    assert (check.upper is None) == (options.upper is None)
    _assert_same_state(check, pickle.loads(pickle.dumps(check)))


def test_restored_result_without_intercept_predicts_new_data() -> None:
    """切片の有無（`has_intercept`、非公開）も往復する。"""
    options = OLSOptions(include_intercept=False)
    result = OLS(_frame(), y="y", x=["x1", "x2"], options=options).fit()
    clone = pickle.loads(pickle.dumps(result))
    new_data = _frame().head(5)
    assert (
        clone.predict(new_data=new_data).to_list()
        == result.predict(new_data=new_data).to_list()
    )
    assert clone.predict().to_list() == result.predict().to_list()


# ── ラッパー（OLSResults・WLSResults・REResults）─────────────────


def _result_properties(result: object) -> dict[str, object]:
    cls = type(result)
    return {
        n: getattr(result, n)
        for n in dir(cls)
        if isinstance(getattr(cls, n), property)
    }


@pytest.mark.parametrize(
    "fit",
    [_fit_ols, _fit_ols_cluster, _fit_wls, lambda: fit_re(_frame())],
    ids=["ols", "ols_cluster", "wls", "re"],
)
def test_wrapped_results_survive_pickle(fit) -> None:
    result = fit()
    clone = pickle.loads(pickle.dumps(result))
    assert type(clone) is type(result)
    properties = _result_properties(result)
    assert properties
    for name, value in properties.items():
        assert _same(value, getattr(clone, name)), name
    assert _same(result.params_table(), clone.params_table())


@pytest.mark.parametrize(
    "fit",
    [
        _fit_ols_cluster,
        lambda: WLS(
            _frame(),
            y="y",
            x=["x1", "x2"],
            weight="w",
            options=WLSOptions(cov_type="cluster", cluster="entity"),
        ).fit(),
        lambda: _fit_iv(cov_type="cluster", cluster="entity"),
        lambda: fit_re(_frame(), cov_type="cluster", cluster="entity"),
        lambda: FEIV(
            _frame(),
            y="y",
            x_exog=["x2"],
            x_endog=["x1"],
            instruments=["z", "z2"],
            effects=["entity"],
            options=FEIVOptions(cov_type="cluster", cluster="entity"),
        ).fit(),
    ],
    ids=["ols", "wls", "iv", "re", "fe_iv"],
)
def test_cluster_settings_survive_pickle(fit) -> None:
    clone = pickle.loads(pickle.dumps(fit()))
    assert clone.cluster_used == "entity"
    assert clone.n_clusters == _frame()["entity"].n_unique()


@pytest.mark.parametrize("fit", [_fit_ols, _fit_wls], ids=["ols", "wls"])
def test_restored_linear_results_predict_and_augment(fit) -> None:
    """`source_data`が往復に含まれるので、元のデータの全列が`augment()`に残る。"""
    result = fit()
    clone = pickle.loads(pickle.dumps(result))
    assert clone.predict().to_list() == result.predict().to_list()
    new_data = _frame().head(5)
    assert (
        clone.predict(new_data=new_data).to_list()
        == result.predict(new_data=new_data).to_list()
    )
    augmented = clone.augment()
    assert augmented.equals(result.augment())
    assert "unused" in augmented.columns
    assert augmented.columns[-2:] == ["residuals", "predicted"]


@pytest.mark.parametrize("fit", [_fit_ols, _fit_wls], ids=["ols", "wls"])
@pytest.mark.parametrize("interval", ["confidence", "prediction"])
def test_restored_linear_results_keep_the_interval_and_its_default_level(
    fit, interval
) -> None:
    """往復後の`augment(interval=...)`が元の結果と同じ値になる。`confidence_level`を省いたときの
    既定の水準（`fit()`のオプションの水準）も結果が保持するので、既定値の区間と、その水準を
    明示した区間が往復後も一致し、元の水準（0.95）とは別の水準の区間になる。
    """
    options = {"confidence_level": 0.8}
    result = (
        OLS(_frame(), y="y", x=["x1", "x2"], options=OLSOptions(**options))
        if fit is _fit_ols
        else WLS(
            _frame(),
            y="y",
            x=["x1", "x2"],
            weight="w",
            options=WLSOptions(**options),
        )
    ).fit()
    clone = pickle.loads(pickle.dumps(result))
    new_data = _frame().head(5)

    assert clone.augment(interval=interval).equals(
        result.augment(interval=interval)
    )
    assert clone.augment(new_data=new_data, interval=interval).equals(
        result.augment(new_data=new_data, interval=interval)
    )
    assert clone.augment(interval=interval).equals(
        clone.augment(interval=interval, confidence_level=0.8)
    )
    assert not clone.augment(interval=interval).equals(
        clone.augment(interval=interval, confidence_level=0.95)
    )


def test_restored_ols_result_runs_the_diagnostic_tests() -> None:
    """事後診断は元のデータを読む。往復後も同じ値が出る。"""
    result = _fit_ols()
    clone = pickle.loads(pickle.dumps(result))
    assert clone.white_test() == result.white_test()
    assert clone.breusch_pagan_test() == result.breusch_pagan_test()
    assert clone.breusch_godfrey_test(
        time="order", nlags=2
    ) == result.breusch_godfrey_test(time="order", nlags=2)


@pytest.mark.parametrize("model", [Logit, Probit], ids=["logit", "probit"])
@pytest.mark.parametrize("include_intercept", [True, False])
def test_restored_binary_choice_result_keeps_every_method(
    model, include_intercept: bool
) -> None:
    """学習データを使うメソッド（`predict`・`pred_table`・`marginal_effects`・`augment`）が往復後も同じ値を返す。"""
    options = {"include_intercept": include_intercept}
    result = model(
        _frame(),
        y="y01",
        x=["x1", "x2"],
        options=_binary_options(model, options),
    ).fit()
    clone = pickle.loads(pickle.dumps(result))
    new_data = _frame().head(7)
    assert clone.predict().to_list() == result.predict().to_list()
    assert (
        clone.predict(new_data=new_data).to_list()
        == result.predict(new_data=new_data).to_list()
    )
    assert clone.pred_table() == result.pred_table()
    assert clone.pred_table(threshold=0.3) == result.pred_table(threshold=0.3)
    for at in MARGEFF_AT:
        assert _same(
            clone.marginal_effects(at=at, confidence_level=0.9),
            result.marginal_effects(at=at, confidence_level=0.9),
        )
    assert clone.augment().equals(result.augment())
    assert _same(result.params_table(), clone.params_table())


@pytest.mark.parametrize(
    "options",
    [
        TobitOptions(lower=0.0),
        TobitOptions(upper=2.5),
        TobitOptions(lower=0.5, upper=2.5, include_intercept=False),
    ],
    ids=["lower_only", "upper_only", "both_no_intercept"],
)
def test_restored_tobit_result_keeps_every_method(
    options: TobitOptions,
) -> None:
    """`target`ごとの予測・限界効果、打ち切りの当てはまりの確認、`augment`が往復後も同じ値を返す。"""
    frame = _frame().with_columns(
        yc=pl.col("y").clip(options.lower, options.upper)
    )
    result = Tobit(frame, y="yc", x=["x1", "x2"], options=options).fit()
    clone = pickle.loads(pickle.dumps(result))
    new_data = frame.head(7)
    targets = (
        "expected_latent",
        "expected_observed",
        "prob_uncensored",
        "expected_uncensored",
    )
    for target in targets:
        if target == "expected_uncensored" and (
            options.lower is None or options.upper is None
        ):
            continue
        assert (
            clone.predict(target=target).to_list()
            == result.predict(target=target).to_list()
        )
        assert (
            clone.predict(new_data=new_data, target=target).to_list()
            == result.predict(new_data=new_data, target=target).to_list()
        )
        for at in MARGEFF_AT:
            assert _same(
                clone.marginal_effects(at=at, target=target),
                result.marginal_effects(at=at, target=target),
            )
    assert _same(clone.censoring_fit_check(), result.censoring_fit_check())
    assert clone.augment(target="expected_latent").equals(
        result.augment(target="expected_latent")
    )
    assert _same(result.params_table(), clone.params_table())


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"include_intercept": False},
        {"cov_type": "cluster", "cluster": "entity"},
    ],
    ids=["classical", "no_intercept", "cluster"],
)
def test_restored_multinomial_result_keeps_every_method(
    options: dict[str, object],
) -> None:
    """カテゴリ・基準カテゴリ、入れ子の係数、カテゴリ別の確率、的中表、限界効果が往復後も同じ値を返す。

    `y`のコードを0始まりにずらし、基準カテゴリを指定しても保たれる。
    """
    frame = _frame().with_columns(yo=pl.col("yo") - 1)
    result = MultinomialLogit(
        frame,
        y="yo",
        x=["x1", "x2"],
        options=MultinomialLogitOptions(base_category=2, **options),
    ).fit()
    restored = pickle.loads(pickle.dumps(result))
    assert repr(restored) == repr(result)
    assert restored.categories == result.categories
    assert restored.base_category == result.base_category == 2
    assert restored.params == result.params
    assert restored.cov_params == result.cov_params
    assert restored.pred_table() == result.pred_table()
    new_data = frame.select("x2", "x1").head(5)
    for ours, theirs in zip(
        restored.predict(new_data=new_data).values(),
        result.predict(new_data=new_data).values(),
        strict=True,
    ):
        assert ours.equals(theirs)
    assert restored.augment().equals(result.augment())
    for at in MARGEFF_AT:
        assert restored.marginal_effects(
            at=at, confidence_level=0.9
        ) == result.marginal_effects(at=at, confidence_level=0.9)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"include_intercept": False},
        {"cov_type": "hc1"},
        {"estimator": "mle"},
    ],
    ids=["classical", "no_intercept", "hc1", "mle"],
)
def test_restored_heckman_result_keeps_every_method(
    options: dict[str, object],
) -> None:
    """方程式ごとの入れ子の結果、`target`ごとの予測と限界効果、的中表が往復後も同じ値を返す。"""
    # 最尤推定は、選択を`y`で決める小さいデータでは境界解になるので、別のデータを使う。
    frame = (
        heckman_dataset().rename({"y": "yh", "z1": "z"})
        if options.get("estimator") == "mle"
        else _heckman_frame()
    )
    result = Heckman(
        frame,
        "yh",
        ["x1", "x2"],
        "s",
        ["x1", "z"],
        options=HeckmanOptions(**options),
    ).fit()
    restored = pickle.loads(pickle.dumps(result))
    assert repr(restored) == repr(result)
    assert _result_properties(restored) == _result_properties(result)
    assert restored.params_table() == result.params_table()
    assert restored.pred_table() == result.pred_table()
    new_data = _frame().select("z", "x2", "x1").head(5)
    for target in ["expected_latent", "expected_selected", "prob_selected"]:
        assert restored.predict(target=target).equals(
            result.predict(target=target)
        )
        assert restored.predict(new_data=new_data, target=target).equals(
            result.predict(new_data=new_data, target=target)
        )
        assert restored.augment(target=target).equals(
            result.augment(target=target)
        )
        for at in MARGEFF_AT:
            assert restored.marginal_effects(
                at=at, target=target
            ) == result.marginal_effects(at=at, target=target)


@pytest.mark.parametrize(
    "options",
    [{}, {"cov_type": "cluster", "cluster": "entity"}],
    ids=["classical", "cluster"],
)
@pytest.mark.parametrize(
    ("model", "options_cls"),
    [
        (OrderedLogit, OrderedLogitOptions),
        (OrderedProbit, OrderedProbitOptions),
    ],
    ids=["OrderedLogit", "OrderedProbit"],
)
def test_restored_ordered_result_keeps_every_method(
    model: type, options_cls: type, options: dict[str, str]
) -> None:
    """カテゴリ・閾値、カテゴリ別の確率（`predict`・`augment`）、的中表、限界効果が往復後も同じ値を返す。

    `y`のコードを0始まりにずらしても、`categories`と閾値の名前が往復で保たれる。
    """
    frame = _frame().with_columns(yo=pl.col("yo") - 1)
    result = model(
        frame, y="yo", x=["x1", "x2"], options=options_cls(**options)
    ).fit()
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert clone.categories == result.categories == [0, 1, 2, 3]
        assert clone.cutpoints == result.cutpoints
        assert clone.cutpoint_names == result.cutpoint_names
        assert clone.param_names == result.param_names
        new_data = frame.head(7)
        assert pl.DataFrame(clone.predict()).equals(
            pl.DataFrame(result.predict())
        )
        assert pl.DataFrame(clone.predict(new_data=new_data)).equals(
            pl.DataFrame(result.predict(new_data=new_data))
        )
        assert clone.pred_table() == result.pred_table()
        assert clone.augment().equals(result.augment())
        for at in MARGEFF_AT:
            assert clone.marginal_effects(
                at=at, confidence_level=0.9
            ) == result.marginal_effects(at=at, confidence_level=0.9)
        assert _same(result.params_table(), clone.params_table())


def test_fixed_effects_are_the_same_across_threads() -> None:
    """初回の`fixed_effects`を複数スレッドから同時に呼んでも、同じ値になる。"""
    result = fit_fe(_frame(), two_way=True, time_column="t")
    expected = effects_by_label(
        fit_fe(_frame(), two_way=True, time_column="t")
    )
    outputs: list[object] = []

    def call() -> None:
        outputs.append(effects_by_label(result))

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(outputs) == 8
    assert all(output == expected for output in outputs)


@pytest.mark.parametrize("two_way", [False, True], ids=["one_way", "two_way"])
@pytest.mark.parametrize(
    "compute_before", [False, True], ids=["lazy", "cached"]
)
def test_restored_fe_result_keeps_the_fixed_effects(
    two_way: bool, compute_before: bool
) -> None:
    """固定効果は遅延計算。計算前に`pickle`しても、計算後に`pickle`しても同じ値が出る。"""
    options = {"two_way": two_way, "time_column": "t"}
    result = fit_fe(_frame(), **options)
    expected = effects_by_label(fit_fe(_frame(), **options))
    if compute_before:
        effects_by_label(result)
    clone = pickle.loads(pickle.dumps(result))
    assert effects_by_label(clone) == expected
    # 時点の並び（時間順）も保たれる。
    if two_way:
        assert list(effects_by_label(clone)["t"]) == list(expected["t"])
    # 復元した結果をもう一度pickleしても変わらない。
    again = pickle.loads(pickle.dumps(clone))
    assert effects_by_label(again) == expected


@pytest.mark.parametrize(
    "compute_before", [False, True], ids=["lazy", "cached"]
)
def test_restored_multi_way_fe_result_keeps_the_fixed_effects(
    compute_before: bool,
) -> None:
    """3つ以上の効果でも、固定効果は遅延計算の前後どちらで`pickle`しても同じ値になる。"""

    def fit():
        return FE(
            _frame(),
            y="y",
            x=["x1", "x2"],
            effects=["entity", "t", "cluster"],
        ).fit()

    result, expected = fit(), effects_by_label(fit())
    if compute_before:
        effects_by_label(result)
    clone = pickle.loads(pickle.dumps(result))
    assert list(expected) == ["entity", "t", "cluster"]
    assert effects_by_label(clone) == expected
    assert clone.n_groups == result.n_groups
    assert effects_by_label(pickle.loads(pickle.dumps(clone))) == expected


@pytest.mark.parametrize(
    "options",
    [{}, {"estimator": "gmm", "cov_type": "hc1"}],
    ids=["2sls", "gmm"],
)
def test_restored_iv_result_keeps_first_stage_and_diagnostics(
    options: dict[str, str],
) -> None:
    result = _fit_iv(**options)
    clone = pickle.loads(pickle.dumps(result))
    first, restored = result.first_stage, clone.first_stage
    assert first.keys() == restored.keys() == {"x1"}
    properties = _result_properties(first["x1"])
    assert properties
    for prop, value in properties.items():
        assert _same(value, getattr(restored["x1"], prop)), prop
    # 第一段階は通常のOLS回帰なので、独立に推定したOLSと一致する（往復の比較だけでは検出できない、
    # `first_stage`が返す値そのものの誤りを検出する）。
    independent = OLS(
        _frame(),
        y="x1",
        x=["x2", "z", "z2"],
        options=OLSOptions(cov_type=options.get("cov_type", "classical")),
    ).fit()
    for prop in ("params", "std_errors", "r_squared", "adj_r_squared", "aic"):
        assert _same(
            getattr(restored["x1"], prop), getattr(independent, prop)
        ), prop
    assert _same(
        result.weak_instrument_f_statistics,
        clone.weak_instrument_f_statistics,
    )
    assert _same(result.params_table(), clone.params_table())


# 第一段階の結果が元のデータを持つことの検証に使うIVの設定。重みはGMM以外が受ける。
IV_RETENTION_VARIANTS = {
    "2sls": {},
    "gmm": {"estimator": "gmm"},
    "liml": {"estimator": "liml"},
    "2sls_weighted": {"weight": "w"},
}

# (メソッド, 位置引数)。`order`は重複しない順序列。
FIRST_STAGE_TESTS = [
    ("white_test", ()),
    ("breusch_pagan_test", ()),
    ("breusch_godfrey_test", ("order", 2)),
    ("jarque_bera_test", ()),
    ("reset_test", ()),
    ("durbin_watson_test", ("order",)),
]


def _fit_iv_two_endogenous(variant: str, frame: pl.DataFrame | None = None):
    return IV(
        _frame() if frame is None else frame,
        y="y",
        x_endog=["x1", "x2"],
        x_exog=[],
        instruments=["z", "z2"],
        options=IVOptions(**IV_RETENTION_VARIANTS[variant]),
    ).fit()


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("variant", IV_RETENTION_VARIANTS)
def test_iv_first_stage_results_keep_their_data_through_a_round_trip(
    variant: str, alone: bool
) -> None:
    """`IVResults.first_stage`の結果も元のデータを持つので、往復した後も`augment()`と
    事後診断が使える。`IVResults`ごと往復しても、第一段階の結果だけを往復しても同じ
    （重みありの第一段階は`WLSResults`で、重みの列名を持つので同じ診断が使える）。"""
    fitted = _fit_iv_two_endogenous(variant)
    original = fitted.first_stage
    if alone:
        restored = {
            name: pickle.loads(pickle.dumps(first))
            for name, first in original.items()
        }
    else:
        restored = pickle.loads(pickle.dumps(fitted)).first_stage
    for name, first in original.items():
        clone = restored[name]
        assert _same(first.params, clone.params)
        assert clone.augment().equals(first.augment())
        assert clone.augment(interval="confidence").equals(
            first.augment(interval="confidence")
        )
        for method, args in FIRST_STAGE_TESTS:
            assert _same(
                getattr(first, method)(*args).to_dict(),
                getattr(clone, method)(*args).to_dict(),
            ), (name, method)


@pytest.mark.parametrize("variant", IV_RETENTION_VARIANTS)
def test_iv_pickle_holds_the_training_data_once(variant: str) -> None:
    """第一段階の結果は`IVResults`と同じデータへの参照を持つだけなので、1つのpickleの
    中に`DataFrame`は内生変数の数ではなく1回だけ入る（目印の文字列の出現数で数える）。"""
    marker = "FRAME-COPY-MARKER-0123456789"
    frame = _frame().with_columns(
        unused=pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.lit(marker))
        .otherwise(pl.lit(""))
    )
    fitted = _fit_iv_two_endogenous(variant, frame)
    assert len(fitted.first_stage) == 2
    assert pickle.dumps(fitted).count(marker.encode()) == 1
    assert pickle.dumps(frame).count(marker.encode()) == 1


def test_wls_results_keep_the_weight_column_name() -> None:
    """事後診断が`sqrt(w)`を作り直せるよう、WLSの結果と重みありIVの第一段階の結果は
    重みの列名を持つ（往復しても変わらない）。"""
    wls = _fit_wls()
    assert _reduce_args(wls._raw)[2]["weight_name"] == "w"
    assert (
        _reduce_args(pickle.loads(pickle.dumps(wls))._raw)[2]["weight_name"]
        == "w"
    )
    fitted = _fit_iv_two_endogenous("2sls_weighted")
    for first in fitted.first_stage.values():
        assert _reduce_args(first._raw)[2]["weight_name"] == "w"
        clone = pickle.loads(pickle.dumps(first))
        assert _reduce_args(clone._raw)[2]["weight_name"] == "w"


@pytest.mark.parametrize("variant", IV_RETENTION_VARIANTS)
def test_iv_first_stage_shares_the_training_data_with_the_iv_result(
    variant: str,
) -> None:
    """第一段階の結果は`IVResults`と同じ`DataFrame`のオブジェクトを持つ（コピーしない）。
    `copy.copy`はそれを共有し、`copy.deepcopy`は複製する。"""
    fitted = _fit_iv_two_endogenous(variant)
    source = _reduce_args(fitted._raw)[2]["source_data"]
    for first in fitted.first_stage.values():
        assert _reduce_args(first._raw)[2]["source_data"] is source
        assert _reduce_args(copy.copy(first)._raw)[2]["source_data"] is source
        assert (
            _reduce_args(copy.deepcopy(first)._raw)[2]["source_data"]
            is not source
        )


# ── 復元の失敗 ───────────────────────────────────────────────────


def _reduce_args(obj: object) -> tuple[str, int, dict]:
    _, (kind, version, state) = obj.__reduce__()
    return kind, version, dict(state)


@pytest.mark.parametrize("version", [0, 1, -1, 2**40, "1", None, 1.5])
def test_restore_rejects_another_or_malformed_format_version(
    samples: dict[str, object], version: object
) -> None:
    kind, _, state = _reduce_args(samples["OLSOptions"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, state)


def test_restore_rejects_the_next_format_version(
    samples: dict[str, object],
) -> None:
    kind, version, state = _reduce_args(samples["OLSOptions"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version + 1, state)


@pytest.mark.parametrize("state", [[], None, "state", 1])
def test_restore_rejects_a_state_that_is_not_a_dict(
    samples: dict[str, object], state: object
) -> None:
    kind, version, _ = _reduce_args(samples["OLSOptions"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, state)


def test_restore_rejects_an_unknown_kind(samples: dict[str, object]) -> None:
    _, version, state = _reduce_args(samples["OLSOptions"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object="NoSuchClass"):
        _lib._restore_pickled("NoSuchClass", version, state)


def test_restore_rejects_a_kind_that_is_not_a_string(
    samples: dict[str, object],
) -> None:
    _, version, state = _reduce_args(samples["OLSOptions"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object="(unknown)"):
        _lib._restore_pickled(5, version, state)


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_restore_rejects_every_missing_or_extra_key(
    samples: dict[str, object], name: str
) -> None:
    kind, version, state = _reduce_args(samples[name])
    for key in state:
        without = {k: v for k, v in state.items() if k != key}
        with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
            _lib._restore_pickled(kind, version, without)
    extra = {**state, "added_by_a_future_version": 1}
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, extra)
    renamed = {
        ("renamed" if k == next(iter(state)) else k): v
        for k, v in state.items()
    }
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, renamed)


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_restore_checks_the_type_of_every_field(
    samples: dict[str, object], name: str
) -> None:
    """1つのフィールドだけを型の違う値にしても拒否する（どのフィールドの型検査も効いている）。"""
    kind, version, state = _reduce_args(samples[name])
    # 辞書は、どのフィールドの型（数値・真偽値・文字列・`bytes`・リスト・タプル・`DataFrame`・`None`）
    # にもならない。
    wrong = {"not": "a field value"}
    for key in state:
        broken = {**state, key: wrong}
        with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
            _lib._restore_pickled(kind, version, broken)


# 係数の分散共分散行列（`cov_params`）を状態に持たない結果クラス。検定・限界効果の結果は
# 係数の共分散行列を持たず、`DIDResult`は全体ATTの分散を標準誤差から作る。
_RESULTS_WITHOUT_COV_PARAMS = frozenset(
    {
        "CensoringFitCategoryResult",
        "CensoringFitCheckResult",
        "MarginalEffectsResult",
        "CategoryMarginalEffectsResult",
        "DIDResult",
    }
)
_RESULT_NAMES = sorted(name for name in SAMPLES if name.endswith("Result"))
_COV_STATE_NAMES = [
    name for name in _RESULT_NAMES if name not in _RESULTS_WITHOUT_COV_PARAMS
]


def test_results_without_cov_params_are_all_pickle_samples() -> None:
    """`_RESULTS_WITHOUT_COV_PARAMS`の名前は、どれも`SAMPLES`の結果クラスである。

    結果クラスを改名・削除したときに、古い名前が黙って残らないようにする。
    """
    assert _RESULTS_WITHOUT_COV_PARAMS <= set(_RESULT_NAMES)


@pytest.mark.parametrize("name", _RESULT_NAMES)
def test_every_result_class_is_listed_by_whether_it_keeps_cov_params(
    samples: dict[str, object], name: str
) -> None:
    """結果クラスの状態に`cov_params`があるかどうかが、`_RESULTS_WITHOUT_COV_PARAMS`の記載と一致する。

    結果クラスを足したときに、`cov_params`の形の検査（下のテスト）の対象から黙って漏れない
    ようにする。
    """
    _, _, state = _reduce_args(samples[name])
    assert ("cov_params" in state) == (name not in _RESULTS_WITHOUT_COV_PARAMS)


@pytest.mark.parametrize("name", _COV_STATE_NAMES)
@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(((1.0, 2.0),), id="row_is_not_bytes"),
        pytest.param([b"\x00" * 8], id="matrix_is_not_a_tuple"),
        pytest.param((b"\x00" * 7,), id="row_length_is_not_a_multiple_of_8"),
    ],
)
def test_restore_rejects_a_malformed_cov_params(
    samples: dict[str, object], name: str, broken: object
) -> None:
    """`cov_params`は行ごとの`bytes`のタプル。形の違う値は、別のフィールドの型違いと同じく拒否する。"""
    kind, version, state = _reduce_args(samples[name])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, {**state, "cov_params": broken})


def test_single_coefficient_cov_params_round_trips() -> None:
    """係数が1つ（1x1の行列）でも往復で値が変わらない。"""
    result = FE(_frame(), y="y", x=["x1"], effects=["entity"]).fit()
    assert list(result.cov_params) == ["x1"]
    clone = pickle.loads(pickle.dumps(result))
    assert clone.cov_params == result.cov_params


def test_fe_iv_results_wrapper_round_trips_with_the_endogenous_order() -> None:
    """`FEIVResults`は、`x_endog`の順を保って往復し、往復後も診断が計算できる。"""
    data = _frame().with_columns(
        z3=pl.col("x2") ** 2 + pl.col("z"), z4=pl.col("z2") * pl.col("x2")
    )
    result = FEIV(
        data,
        y="y",
        x_exog=["x2"],
        x_endog=["x1", "z2"],
        instruments=["z", "z3", "z4"],
        effects=["entity"],
    ).fit()
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert clone.params == result.params
        assert list(clone.weak_instrument_f_statistics) == ["x1", "z2"]
        assert list(clone.first_stage) == ["x1", "z2"]
        assert clone.cragg_donald() == result.cragg_donald()
        assert effects_by_label(clone) == effects_by_label(result)


def test_fe_iv_gmm_results_wrapper_round_trips_and_computes_c_stat() -> None:
    """`FEIVResults`は往復の後も、元のデータから`c_stat()`を計算できる。"""
    result = FEIV(
        _frame(),
        y="y",
        x_exog=["x2"],
        x_endog=["x1"],
        instruments=["z", "z2"],
        effects=["entity"],
        options=FEIVOptions(estimator="gmm"),
    ).fit()
    expected = result.c_stat(variables=["x1"])
    for clone in (pickle.loads(pickle.dumps(result)), copy.deepcopy(result)):
        assert clone.params == result.params
        assert clone.gmm_type == result.gmm_type
        assert clone.n_groups == result.n_groups
        assert clone.c_stat(variables=["x1"]) == expected


FITTED_NAMES = [
    "LogitResult",
    "ProbitResult",
    "TobitResult",
    "MultinomialLogitResult",
    "OrderedLogitResult",
    "OrderedProbitResult",
    "HeckmanResult",
]
ORDERED_FITTED_NAMES = frozenset({"OrderedLogitResult", "OrderedProbitResult"})


def _fitted_layout(name: str) -> dict[str, int]:
    """`fitted`のタプルの並び。

    `y`・`x`は状態に入れず、`source_data`の列から作り直す。Logit/Probitは
    (xの列名, yの列名, 切片の有無, params, cov)、
    Tobitは(xの列名, yの列名, 切片の有無, lower, upper, params, sigma, cov)、
    順序モデルは(xの列名, yの列名, カテゴリのコード, params, cov)、
    多項ロジットは(xの列名, yの列名, 切片の有無, 指定した基準カテゴリ, カテゴリのコード, params, cov)、
    これらは末尾に標準化した座標の共分散(std_cov)が続く。
    Heckmanは(xの列名, x_selectの列名, selectedの列名, 切片の有無, params, cov, 1段目のcov,
    推定量の名前, `γ`を標準化した座標のcov(std_cov), 1段目の標準化した座標のcov)。
    Heckmanの`dep`は、`source_data`から作り直すのに使う`selected`の列（`y`は読まない）。
    """
    if name == "HeckmanResult":
        return {
            "x_names": 0,
            "x_select_names": 1,
            "dep": 2,
            "intercept": 3,
            "params": 4,
            "cov": 5,
            "selection_cov": 6,
            "estimator": 7,
            "std_cov": 8,
            "selection_std_cov": 9,
        }
    if name == "MultinomialLogitResult":
        return {
            "x_names": 0,
            "dep": 1,
            "intercept": 2,
            "base_category": 3,
            "categories": 4,
            "params": 5,
            "cov": 6,
            "std_cov": 7,
        }
    if name in ORDERED_FITTED_NAMES:
        return {
            "x_names": 0,
            "dep": 1,
            "categories": 2,
            "params": 3,
            "cov": 4,
            "std_cov": 5,
        }
    if name == "TobitResult":
        return {
            "x_names": 0,
            "dep": 1,
            "intercept": 2,
            "lower": 3,
            "upper": 4,
            "params": 5,
            "sigma": 6,
            "cov": 7,
            "std_cov": 8,
        }
    return {
        "x_names": 0,
        "dep": 1,
        "intercept": 2,
        "params": 3,
        "cov": 4,
        "std_cov": 5,
    }


def _restore_with(
    kind: str, version: int, state: dict, fitted: list, **changes: object
) -> None:
    _lib._restore_pickled(
        kind, version, {**state, "fitted": tuple(fitted), **changes}
    )


@pytest.mark.parametrize("name", FITTED_NAMES)
def test_fitted_state_holds_no_design_matrix(
    samples: dict[str, object], name: str
) -> None:
    """`y`・`x`は`source_data`から作り直すので、観測数に比例するバイト列を状態に入れない。"""
    _, _, state = _reduce_args(samples[name])
    n = state["source_data"].height
    assert len(_fitted_layout(name)) == len(state["fitted"])
    for item in state["fitted"]:
        data = item[2] if isinstance(item, tuple) and len(item) == 3 else item
        assert not isinstance(data, bytes) or len(data) < n * 8


# 改ざんした`fitted`の部品。`layout`は`_fitted_layout`、`parts`は元の`fitted`のリスト。
TAMPERED_PARTS = {
    # `source_data`に無い列
    "unknown_x": lambda layout, parts: {
        layout["x_names"]: [*parts[layout["x_names"]], "zz"]
    },
    "unknown_y": lambda layout, parts: {layout["dep"]: "zz"},
    # 係数の数と合わない列数
    "fewer_x": lambda layout, parts: {
        layout["x_names"]: parts[layout["x_names"]][:-1]
    },
    # `fit()`が拒否する列の構成（空・重複・`y`を`x`に含む・切片と`const`の衝突）
    "no_x": lambda layout, parts: {layout["x_names"]: []},
    "duplicated_x": lambda layout, parts: {
        layout["x_names"]: parts[layout["x_names"]] * 2
    },
    "many_duplicated_x": lambda layout, parts: {
        layout["x_names"]: parts[layout["x_names"]][:1] * 10_000
    },
    "y_in_x": lambda layout, parts: {
        layout["x_names"]: [*parts[layout["x_names"]], parts[layout["dep"]]]
    },
    "const_in_x": lambda layout, parts: {
        layout["x_names"]: ["const", *parts[layout["x_names"]][1:]],
        layout["intercept"]: True,
    },
    # 切片の有無を反転すると係数の数が合わない
    "intercept": lambda layout, parts: {
        layout["intercept"]: not parts[layout["intercept"]]
    },
    "params": lambda layout, parts: {
        layout["params"]: parts[layout["params"]] + bytes(8)
    },
    "cov_shape": lambda layout, parts: {layout["cov"]: (1, 1, bytes(8))},
}

# 切片の有無を持たない順序モデルでは、切片に関わる改ざんの代わりに、カテゴリのコードと閾値を改ざんする。
_INTERCEPT_CASES = frozenset({"const_in_x", "intercept"})
ORDERED_TAMPERED_PARTS = {
    # `source_data`の`y`がカテゴリのコードで書かれていない
    "categories_shifted": lambda layout, parts: {
        layout["categories"]: [c + 1 for c in parts[layout["categories"]]]
    },
    # 閾値の数と合わない（傾きの数が`x`の列数と合わなくなる）
    "categories_fewer": lambda layout, parts: {
        layout["categories"]: parts[layout["categories"]][:-1]
    },
    "categories_empty": lambda layout, parts: {layout["categories"]: []},
    # 連続しないコード
    "categories_gap": lambda layout, parts: {
        layout["categories"]: [
            *parts[layout["categories"]][:-1],
            parts[layout["categories"]][-1] + 1,
        ]
    },
    # 閾値が単調増加でない（末尾の2つの閾値を入れ替える）
    "cutpoints_not_increasing": lambda layout, parts: {
        layout["params"]: parts[layout["params"]][:-16]
        + parts[layout["params"]][-8:]
        + parts[layout["params"]][-16:-8]
    },
}


# 多項ロジットは2値モデルの改ざんに、カテゴリのコードと基準カテゴリの改ざんを足す。
MULTINOMIAL_TAMPERED_PARTS = {
    **{
        case: tamper
        for case, tamper in ORDERED_TAMPERED_PARTS.items()
        if case != "cutpoints_not_increasing"
    },
    # `y`に無い基準カテゴリ
    "unknown_base_category": lambda layout, parts: {
        layout["base_category"]: 99
    },
}


# Heckmanは2値モデルの改ざんに、選択式の列名と1段目の共分散の改ざんを足す。
HECKMAN_TAMPERED_PARTS = {
    "unknown_x_select": lambda layout, parts: {
        layout["x_select_names"]: [*parts[layout["x_select_names"]][:-1], "zz"]
    },
    "no_x_select": lambda layout, parts: {layout["x_select_names"]: []},
    "many_duplicated_x_select": lambda layout, parts: {
        layout["x_select_names"]: parts[layout["x_select_names"]][:1] * 10_000
    },
    "selection_cov_shape": lambda layout, parts: {
        layout["selection_cov"]: (1, 1, bytes(8))
    },
    "selection_std_cov_shape": lambda layout, parts: {
        layout["selection_std_cov"]: (1, 1, bytes(8))
    },
    "unknown_estimator": lambda layout, parts: {layout["estimator"]: "other"},
    # 係数の数（two-stepは補助パラメータ1個）と合わない。
    "estimator_with_other_length": lambda layout, parts: {
        layout["estimator"]: "mle"
    },
}


# 標準化した座標の共分散を持つ状態の改ざん。
STD_COV_TAMPERED_PARTS = {
    "std_cov_shape": lambda layout, parts: {
        layout["std_cov"]: (1, 1, bytes(8))
    },
}


def _tampered_cases(name: str) -> dict:
    base = {**TAMPERED_PARTS, **STD_COV_TAMPERED_PARTS}
    if name == "HeckmanResult":
        return {**base, **HECKMAN_TAMPERED_PARTS}
    if name == "MultinomialLogitResult":
        return {**base, **MULTINOMIAL_TAMPERED_PARTS}
    if name in ORDERED_FITTED_NAMES:
        common = {
            case: tamper
            for case, tamper in base.items()
            if case not in _INTERCEPT_CASES
        }
        return {**common, **ORDERED_TAMPERED_PARTS}
    return base


@pytest.mark.parametrize(
    ("name", "case"),
    [
        (name, case)
        for name in FITTED_NAMES
        for case in sorted(_tampered_cases(name))
    ],
)
def test_restore_rejects_a_fitted_state_with_inconsistent_parts(
    samples: dict[str, object], name: str, case: str
) -> None:
    """`fit()`では作れない部品の組（次元・列の構成）を拒否する。

    列を読む前の検査と`from_columns`/`from_parts`まで届く入力で、復元後のメソッドが添字の範囲外を読まないこと、
    小さいpickleから巨大な行列を確保しないことの検査。
    """
    kind, version, state = _reduce_args(samples[name])
    fitted = list(state["fitted"])
    layout = _fitted_layout(name)
    tampered = list(fitted)
    for index, value in _tampered_cases(name)[case](layout, fitted).items():
        tampered[index] = value
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _restore_with(kind, version, state, tampered)


@pytest.mark.parametrize("name", FITTED_NAMES)
def test_restore_rejects_a_fitted_state_without_the_standardized_covariance(
    samples: dict[str, object], name: str
) -> None:
    """標準化した座標の共分散を持たない並び（項目が足りない状態）は、他の例外や誤った復元にしない。"""
    kind, version, state = _reduce_args(samples[name])
    layout = _fitted_layout(name)
    missing = {layout["std_cov"], layout.get("selection_std_cov")}
    fitted = [
        item for i, item in enumerate(state["fitted"]) if i not in missing
    ]
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _restore_with(kind, version, state, fitted)


BROKEN_SOURCES = {
    "missing_x": lambda source, x, dep: source.drop(x),
    "missing_y": lambda source, x, dep: source.drop(dep),
    "string_x": lambda source, x, dep: source.with_columns(
        pl.col(x).cast(pl.String)
    ),
    "null_x": lambda source, x, dep: source.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(None)
        .otherwise(pl.col(x))
        .alias(x)
    ),
    "infinite_y": lambda source, x, dep: source.with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(float("inf"))
        .otherwise(pl.col(dep))
        .alias(dep)
    ),
    "no_rows": lambda source, x, dep: source.clear(),
}


@pytest.mark.parametrize("name", FITTED_NAMES)
@pytest.mark.parametrize("case", sorted(BROKEN_SOURCES))
def test_restore_rejects_a_source_data_that_cannot_rebuild_the_design(
    samples: dict[str, object], name: str, case: str
) -> None:
    """設計行列を作り直せない`source_data`（列が無い・数値でない・欠損値・無限大・0行）を拒否する。"""
    kind, version, state = _reduce_args(samples[name])
    fitted = list(state["fitted"])
    layout = _fitted_layout(name)
    frame = BROKEN_SOURCES[case](
        state["source_data"],
        fitted[layout["x_names"]][0],
        fitted[layout["dep"]],
    )
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _restore_with(kind, version, state, fitted, source_data=frame)


def test_restore_rejects_tobit_bounds_that_exclude_the_outcome(
    samples: dict[str, object],
) -> None:
    """`y`が境界の外にある状態は`fit()`が拒否するので、復元も拒否する。"""
    kind, version, state = _reduce_args(samples["TobitResult"])
    fitted = list(state["fitted"])
    layout = _fitted_layout(kind)
    for key, value in (("lower", 1e9), ("upper", -1e9)):
        tampered = list(fitted)
        tampered[layout[key]] = value
        tampered[layout["upper" if key == "lower" else "lower"]] = None
        with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
            _restore_with(kind, version, state, tampered)


@pytest.mark.parametrize("model", [Logit, Probit], ids=["logit", "probit"])
def test_restore_rebuilds_the_design_from_any_numeric_dtype(model) -> None:
    """`y`・`x`がInt・Boolean・Decimalでも、`fit()`と同じ変換で作り直して同じ値になる。

    使わない列（文字列・リスト・欠損値を含む列）が`source_data`にあっても復元できる。
    """
    frame = _frame().with_columns(
        y_int=pl.col("y01").cast(pl.Int8),
        y_bool=pl.col("y01").cast(pl.Boolean),
        x_int=(pl.col("x1") * 10).round().cast(pl.Int32),
        x_dec=pl.col("x2").round(3).cast(pl.Decimal(10, 3)),
        junk_list=pl.concat_list(pl.col("x1"), pl.col("x2")),
        junk_null=pl.when(pl.int_range(pl.len()) == 0)
        .then(None)
        .otherwise(pl.col("x1")),
    )
    for dep in ("y_int", "y_bool"):
        result = model(frame, y=dep, x=["x_int", "x_dec", "x1"]).fit()
        clone = pickle.loads(pickle.dumps(result))
        assert clone.predict().to_list() == result.predict().to_list()
        assert clone.pred_table() == result.pred_table()
        assert clone.marginal_effects() == result.marginal_effects()


def test_restored_design_matrix_comes_from_source_data() -> None:
    """復元した結果の`y`・`x`は`source_data`の列で、元の値と同じ。値を入れ替えると予測が変わる。"""
    frame = _frame()
    result = Logit(frame, y="y01", x=["x1", "x2"]).fit()
    kind, version, state = _reduce_args(result._raw)
    same = _lib._restore_pickled(kind, version, state)
    assert same.predict().to_list() == result._raw.predict().to_list()
    shifted = frame.with_columns(pl.col("x1") + 1.0)
    other = _lib._restore_pickled(
        kind, version, {**state, "source_data": shifted}
    )
    assert other.predict().to_list() != result._raw.predict().to_list()


def test_logit_pickle_is_close_to_the_size_of_the_data() -> None:
    """設計行列を状態に入れないので、pickleは`source_data`のサイズに近い。"""
    rows = 20_000
    frame = pl.DataFrame(
        {
            "y01": [float(i % 2) for i in range(rows)],
            "x1": [((i * 37) % 101) / 10.0 + (i % 2) for i in range(rows)],
            "x2": [((i * 91) % 103) / 10.0 for i in range(rows)],
        }
    )
    result = Logit(frame, y="y01", x=["x1", "x2"]).fit()
    assert len(pickle.dumps(result)) < 1.3 * len(pickle.dumps(frame))


@pytest.mark.parametrize(
    "changes",
    [
        {"sigma": 0.0},
        {"sigma": -1.0},
        {"sigma": float("nan")},
        {"sigma": float("inf")},
        {"lower": None, "upper": None},
        {"lower": 2.0, "upper": 1.0},
        {"lower": 1.0, "upper": 1.0},
        {"lower": float("nan"), "upper": None},
        {"lower": None, "upper": float("inf")},
    ],
    ids=[
        "sigma_zero",
        "sigma_negative",
        "sigma_nan",
        "sigma_infinite",
        "no_bounds",
        "bounds_reversed",
        "bounds_equal",
        "bound_nan",
        "bound_infinite",
    ],
)
def test_restore_rejects_a_tobit_state_with_a_bad_sigma_or_bounds(
    samples: dict[str, object], changes: dict
) -> None:
    kind, version, state = _reduce_args(samples["TobitResult"])
    fitted = list(state["fitted"])
    layout = _fitted_layout(kind)
    for key, value in changes.items():
        fitted[layout[key]] = value
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _restore_with(kind, version, state, fitted)


@pytest.mark.parametrize(
    "effects",
    [
        ("three_way", {"a": 1.0}),
        ("one_way", {"a": "x"}),
        ("one_way", [("a", 1.0)]),
        ("two_way", {"a": 1.0}, {"t": 1.0}),
        ("two_way", {"a": 1.0}, [("t", "x")]),
        ("two_way", {"a": 1.0}),
        ("one_way", {"a": 1.0}, [("t", 1.0)]),
        {"a": 1.0},
        None,
    ],
)
def test_restore_rejects_malformed_fixed_effects(
    samples: dict[str, object], effects: object
) -> None:
    kind, version, state = _reduce_args(samples["FEResult"])
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(
            kind, version, {**state, "fixed_effects": effects}
        )


def test_restore_rejects_a_source_data_that_is_not_a_dataframe(
    samples: dict[str, object],
) -> None:
    """壊れた`source_data`が、復元後の`augment()`での`AttributeError`にならない。"""
    for name in ("OLSResult", "WLSResult"):
        kind, version, state = _reduce_args(samples[name])
        for value in (42, "df", [1, 2], None):
            broken = {**state, "source_data": value}
            if value is None:
                # `IVResults.first_stage`由来の結果（重みなしは`OLSResult`、重みありは`WLSResult`）は
                # 元のデータを持たない（`None`が正しい状態）。
                _lib._restore_pickled(kind, version, broken)
                continue
            with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
                _lib._restore_pickled(kind, version, broken)


def test_restore_rejects_a_byte_string_that_is_not_whole_floats(
    samples: dict[str, object],
) -> None:
    kind, version, state = _reduce_args(samples["OLSResult"])
    assert isinstance(state["params"], bytes)
    assert len(state["params"]) % 8 == 0
    broken = {**state, "params": state["params"] + b"x"}
    with raises_error(ErrorCode.PICKLE_FORMAT_MISMATCH, object=kind):
        _lib._restore_pickled(kind, version, broken)


# ── 別プロセス（spawn）───────────────────────────────────────────


def test_results_and_options_cross_a_spawned_process() -> None:
    import _pickle_workers

    frame = _frame()
    options = OLSOptions(cov_type="hc1")
    context = get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        returned = pool.submit(
            _pickle_workers.fit_ols, frame, options
        ).result()
        sent = _fit_ols()
        described = pool.submit(
            _pickle_workers.describe, sent, options
        ).result()
    local = OLS(frame, y="y", x=["x1", "x2"], options=options).fit()
    assert returned.params == local.params
    assert returned.std_errors == local.std_errors
    assert returned.augment().equals(local.augment())
    assert described["params"] == sent.params
    assert described["predicted"] == sent.predict().to_list()
    assert described["white"] == sent.white_test().statistic
    assert described["cov_type"] == "hc1"
