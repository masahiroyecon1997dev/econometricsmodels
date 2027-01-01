"""`fit()`と推定後のメソッドが計算中にGILを手放すことと、手放すメソッドの一覧が公開ページと
一致することのテスト。

GILを持ったまま推定すると、Webサーバー・GUIに組み込んだときに他のPythonスレッドが止まり、
複数のfitをスレッドで並行しても速くならない。境界の関数は、列の取り込み（GILが要る）の後の
純Rust部分を`py.detach`で囲んでいる。

判定は、`fit()`の実行中にバックグラウンドの空ループが止まっていた最長の時間で行う。GILを
持ったままだと、Rustの計算が終わるまで空ループは一度も進めず、最長の停止時間は`fit()`の
ほぼ全体になる（GILを握り続けるC関数で実測すると1.0）。手放していれば、GILを返して
もらうまでの待ち（切り替え間隔）と、OSのスケジューラが空ループのスレッドを止めた時間に
収まる。空ループの回数で見ないのは、`fit()`の前後のPython側の処理中にも空ループが進むため。`sleep`は刻みがOSで
違う（Windowsは約15ms）ので、空ループにしている。

この方法では、GILを待った停止とOSがスレッドを止めた停止を区別できない。コア数より多くの
スレッドが動く状態（テストの並列実行等）では、手放していても一度に十数msほど止められ、
短い呼び出しでは所要時間の1割を超える。そこで上限は、所要時間に対する割合と停止時間の
絶対値の下限の大きい方にする。計算の全体でGILを持ったままなら停止は所要時間のほぼ全体に
なるので、所要時間を下限より十分に長くしておけば（足りなければ行数を倍にし、届かなければ
失敗にする）、下限を足しても見逃さない。一部の区間だけGILを持つ場合は、その区間が上限
（短い呼び出しでは下限の方）を超えたときだけ検出できる。それでも上限を超えた回は測り
直し、1回でも収まれば合格にする（GILを持ったままなら、どの回も呼び出しのほぼ全体が
停止になる）。
"""

from __future__ import annotations

import inspect
import re
import sys
import threading
import time
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import econometricsmodels
import numpy as np
import polars as pl
import pytest
from econometricsmodels import (
    DID,
    FE,
    FEIV,
    IV,
    OLS,
    RE,
    WLS,
    FEIVOptions,
    Heckman,
    HeckmanOptions,
    IVOptions,
    Logit,
    MultinomialLogit,
    OrderedLogit,
    OrderedProbit,
    Probit,
    Tobit,
)

X_NAMES = ["x1", "x2", "x3", "x4", "x5"]
PERIODS = 10


def _fe_iv_gmm_fit(d: pl.DataFrame) -> object:
    return FEIV(
        d,
        y="y",
        x_exog=X_NAMES,
        x_endog=["endog"],
        instruments=["z1", "z2"],
        effects=["entity"],
        options=FEIVOptions(estimator="gmm"),
    ).fit()


FITS: dict[str, Callable[[pl.DataFrame], object]] = {
    "OLS": lambda d: OLS(d, y="y", x=X_NAMES).fit(),
    "WLS": lambda d: WLS(d, y="y", x=X_NAMES, weight="w").fit(),
    "Logit": lambda d: Logit(d, y="y_bin", x=X_NAMES).fit(),
    "Probit": lambda d: Probit(d, y="y_bin", x=X_NAMES).fit(),
    "Tobit": lambda d: Tobit(d, y="y_cens", x=X_NAMES).fit(),
    "Heckman": lambda d: Heckman(
        d, y="y_sel", x=X_NAMES, selected="s", x_select=[*X_NAMES, "z1"]
    ).fit(),
    "MultinomialLogit": lambda d: MultinomialLogit(
        d, y="y_ord", x=X_NAMES
    ).fit(),
    "OrderedLogit": lambda d: OrderedLogit(d, y="y_ord", x=X_NAMES).fit(),
    "OrderedProbit": lambda d: OrderedProbit(d, y="y_ord", x=X_NAMES).fit(),
    "IV": lambda d: IV(
        d, y="y", x_exog=X_NAMES, x_endog=["endog"], instruments=["z1", "z2"]
    ).fit(),
    "FE": lambda d: FE(d, y="y", x=X_NAMES, effects=["entity"]).fit(),
    "FEIV": lambda d: FEIV(
        d,
        y="y",
        x_exog=X_NAMES,
        x_endog=["endog"],
        instruments=["z1", "z2"],
        effects=["entity"],
    ).fit(),
    "RE": lambda d: RE(d, y="y", x=X_NAMES, effects=["entity"]).fit(),
    "DID": lambda d: DID(
        d,
        y="y",
        treated="d",
        treatment_time="start",
        entity="entity",
        time="period",
    ).fit(),
}

# ケースごとの行数（`PERIODS`の倍数）。開発環境（devプロファイルのビルド）で1回の呼び出しが
# 0.15〜0.25秒程度になるように選んである。releaseビルドでは2〜4倍速く、行数を1〜2回倍にして
# 測る。反復最適化・第一段階を持つ手法は、同じ行数でも桁違いに遅い。
ROWS = {
    "OLS": 1_000_000,
    "WLS": 1_000_000,
    "Logit": 60_000,
    "Probit": 50_000,
    "Tobit": 40_000,
    "Heckman": 60_000,
    "Heckman.fit_mle": 30_000,
    "MultinomialLogit": 30_000,
    "OrderedLogit": 30_000,
    "OrderedProbit": 30_000,
    "IV": 200_000,
    "IV.fit_liml": 200_000,
    "FE": 600_000,
    "FEIV": 160_000,
    "FEIV.fit_gmm": 120_000,
    "RE": 200_000,
    "DID": 600_000,
    # 推定後のメソッド。White検定は補助回帰の項数が多く、同じ行数でも遅い。
    # `marginal_effects`は`fit()`より桁違いに速いので行数が大きく、測定の外の`fit()`に
    # 時間がかかる（Logit・Probitで約10秒）。
    "OLS.white_test": 200_000,
    "OLS.breusch_pagan_test": 600_000,
    "OLS.breusch_godfrey_test": 400_000,
    "OLS.jarque_bera_test": 4_000_000,
    "OLS.reset_test": 400_000,
    # `method="normal"`（`"exact"`は`O(n^3)`で、この行数では測れない）。
    "OLS.durbin_watson_test": 400_000,
    # WLSの事後診断はOLSと同じ計算に、重みの列の取り込みと`sqrt(w)`倍が加わる。
    "WLS.white_test": 200_000,
    "WLS.breusch_pagan_test": 600_000,
    "WLS.breusch_godfrey_test": 400_000,
    "WLS.jarque_bera_test": 4_000_000,
    "WLS.reset_test": 400_000,
    "WLS.durbin_watson_test": 400_000,
    # 区間付きの`augment()`。行ごとに`x0'Vx0`を計算する。
    "OLS.augment.confidence": 400_000,
    "WLS.augment.prediction": 400_000,
    "Logit.marginal_effects": 2_560_000,
    "Probit.marginal_effects": 2_560_000,
    "Tobit.marginal_effects": 1_200_000,
    "Heckman.marginal_effects": 1_200_000,
    "MultinomialLogit.marginal_effects": 80_000,
    "OrderedLogit.marginal_effects": 500_000,
    "OrderedProbit.marginal_effects": 1_280_000,
    # `marginal_effects_cov`は`marginal_effects`と同じ`w`・`s`の計算に`J Σ Jᵀ`が加わる
    # （`k`が小さいので`n`に比べて無視できる）。行数は`marginal_effects`と同じ。
    "Logit.marginal_effects_cov": 2_560_000,
    "Probit.marginal_effects_cov": 2_560_000,
    "Tobit.marginal_effects_cov": 1_200_000,
    "Heckman.marginal_effects_cov": 1_200_000,
    "MultinomialLogit.marginal_effects_cov": 80_000,
    "OrderedLogit.marginal_effects_cov": 500_000,
    "OrderedProbit.marginal_effects_cov": 1_280_000,
    "IV.cragg_donald": 400_000,
    "IV.kleibergen_paap": 400_000,
    "IV.effective_f": 200_000,
    "IV.c_stat": 400_000,
    "FEIV.cragg_donald": 160_000,
    "FEIV.kleibergen_paap": 120_000,
    "FEIV.effective_f": 100_000,
    "FEIV.fixed_effects": 160_000,
    "FEIV.c_stat": 300_000,
}


def _fit_case(fit: Callable[[pl.DataFrame], object]):
    """`fit()`そのものを測るケース。"""
    return lambda data: partial(fit, data)


def _post_case(method: str, call: Callable[[Any], object]):
    """推定後のメソッド`call(results)`を測るケース。`fit()`は測定の外で済ませる。"""
    return lambda data: partial(call, FITS[method](data))


# 測るケース。キーは手法名（`fit()`）か`<手法名>.<メソッド名>`（推定後のメソッド。同じメソッドを
# 引数の違いで分けるときは`<手法名>.<メソッド名>.<変種>`）。推定後のメソッドは、列の取り込み
# （GILが要る）の後の計算をGILを手放して走らせるもので、公開ページの表と一致させる
# （`test_performance_guide_lists_the_releasing_methods`）。
CASES: dict[str, Callable[[pl.DataFrame], Callable[[], object]]] = {
    **{method: _fit_case(fit) for method, fit in FITS.items()},
    "Heckman.fit_mle": _fit_case(
        lambda d: Heckman(
            d,
            y="y_sel",
            x=X_NAMES,
            selected="s",
            x_select=[*X_NAMES, "z1"],
            options=HeckmanOptions(estimator="mle"),
        ).fit()
    ),
    "OLS.white_test": _post_case("OLS", lambda r: r.white_test()),
    "OLS.breusch_pagan_test": _post_case(
        "OLS", lambda r: r.breusch_pagan_test()
    ),
    "OLS.breusch_godfrey_test": _post_case(
        "OLS", lambda r: r.breusch_godfrey_test(time="t", nlags=2)
    ),
    "OLS.jarque_bera_test": _post_case("OLS", lambda r: r.jarque_bera_test()),
    "OLS.reset_test": _post_case("OLS", lambda r: r.reset_test()),
    "OLS.durbin_watson_test": _post_case(
        "OLS", lambda r: r.durbin_watson_test("t", method="normal")
    ),
    "WLS.white_test": _post_case("WLS", lambda r: r.white_test()),
    "WLS.breusch_pagan_test": _post_case(
        "WLS", lambda r: r.breusch_pagan_test()
    ),
    "WLS.breusch_godfrey_test": _post_case(
        "WLS", lambda r: r.breusch_godfrey_test(time="t", nlags=2)
    ),
    "WLS.jarque_bera_test": _post_case("WLS", lambda r: r.jarque_bera_test()),
    "WLS.reset_test": _post_case("WLS", lambda r: r.reset_test()),
    "WLS.durbin_watson_test": _post_case(
        "WLS", lambda r: r.durbin_watson_test("t", method="normal")
    ),
    # `augment()`は区間を付けるときだけGILを手放す。WLSの予測区間は`new_data`を渡して、
    # 学習時の重みの列も取り込む経路を通す。
    "OLS.augment.confidence": _post_case(
        "OLS", lambda r: r.augment(interval="confidence")
    ),
    "WLS.augment.prediction": lambda data: partial(
        FITS["WLS"](data).augment,
        new_data=data,
        interval="prediction",
    ),
    "Logit.marginal_effects": _post_case(
        "Logit", lambda r: r.marginal_effects()
    ),
    "Probit.marginal_effects": _post_case(
        "Probit", lambda r: r.marginal_effects()
    ),
    "Tobit.marginal_effects": _post_case(
        "Tobit", lambda r: r.marginal_effects()
    ),
    "Heckman.marginal_effects": _post_case(
        "Heckman", lambda r: r.marginal_effects(target="expected_selected")
    ),
    "MultinomialLogit.marginal_effects": _post_case(
        "MultinomialLogit", lambda r: r.marginal_effects()
    ),
    "OrderedLogit.marginal_effects": _post_case(
        "OrderedLogit", lambda r: r.marginal_effects()
    ),
    "OrderedProbit.marginal_effects": _post_case(
        "OrderedProbit", lambda r: r.marginal_effects()
    ),
    "Heckman.marginal_effects_cov": _post_case(
        "Heckman",
        lambda r: r.marginal_effects_cov(target="expected_selected"),
    ),
    **{
        f"{name}.marginal_effects_cov": _post_case(
            name, lambda r: r.marginal_effects_cov()
        )
        for name in (
            "Logit",
            "Probit",
            "Tobit",
            "MultinomialLogit",
            "OrderedLogit",
            "OrderedProbit",
        )
    },
    "IV.cragg_donald": _post_case("IV", lambda r: r.cragg_donald()),
    "IV.kleibergen_paap": _post_case("IV", lambda r: r.kleibergen_paap()),
    "IV.effective_f": _post_case("IV", lambda r: r.effective_f()),
    "IV.c_stat": _post_case("IV", lambda r: r.c_stat(variables=["endog"])),
    "FEIV.cragg_donald": _post_case("FEIV", lambda r: r.cragg_donald()),
    "FEIV.kleibergen_paap": _post_case("FEIV", lambda r: r.kleibergen_paap()),
    "FEIV.effective_f": _post_case("FEIV", lambda r: r.effective_f()),
    # 読んだ値は結果が保持するので、測り直しのたびに新しい結果を作って再推定させる。
    "FEIV.fixed_effects": _post_case(
        "FEIV", lambda r: type(r)(r._raw).fixed_effects
    ),
    # k-classは第二段階の解き方と`kappa`の固有値計算が2SLSと別の経路。
    "IV.fit_liml": _fit_case(
        lambda d: IV(
            d,
            y="y",
            x_exog=X_NAMES,
            x_endog=["endog"],
            instruments=["z1", "z2"],
            options=IVOptions(estimator="liml"),
        ).fit()
    ),
    "FEIV.fit_gmm": _fit_case(_fe_iv_gmm_fit),
    "FEIV.c_stat": lambda data: partial(
        _fe_iv_gmm_fit(data).c_stat, variables=["endog"]
    ),
}


# GILを保持したまま処理する結果のメソッド（メソッド名ごとの手法名）。どれもモデルを推定し直さない。
# 区間の無い`augment()`と`predict()`は行数に比例する軽い処理。OLS・WLSの`augment()`は区間を
# 付けるとGILを手放すので、`CASES`にも載る。新しい手法を足したときに扱いを決め忘れない
# ように、手法名はまとめずに書き並べる。
_NONLINEAR = {
    "Logit",
    "Probit",
    "Tobit",
    "Heckman",
    "MultinomialLogit",
    "OrderedLogit",
    "OrderedProbit",
}
_ALL = {"OLS", "WLS", "IV", "FE", "FEIV", "RE"} | _NONLINEAR
HOLDING_METHODS: dict[str, set[str]] = {
    "augment": _ALL,
    "censoring_fit_check": {"Tobit"},
    "cutpoint_identification_check": {"OrderedLogit", "OrderedProbit"},
    "params_table": _ALL | {"DID"},
    "pred_table": _NONLINEAR - {"Tobit"},
    # 行ごとの再計算をせず、係数の数（時点の数で決まる）の3乗で済む。行数を増やしても
    # 長くならないので、この検査の方法では測れない。
    "pre_trend_test": {"DID"},
    "predict": {"OLS", "WLS"} | _NONLINEAR,
}

# 読むとモデルを推定し直すプロパティ（最初の参照だけ）。GILを手放すので、メソッドと同じく
# `CASES`と`docs/guide/performance.md`の表に載る。
RELEASING_PROPERTIES = {("FEIV", "fixed_effects")}

PERFORMANCE_GUIDE = (
    Path(__file__).parents[2] / "docs" / "guide" / "performance.md"
)

# 最長の停止時間が`fit()`の所要時間に占める割合の上限。GILを持ったままだと1.0に近く、
# 手放していれば負荷の無い開発環境で0.02以下。全体の1割を超えてGILを握る区間（例: 反復
# ごとのHessian計算）が残っても検出できるよう、実測に対して十分な余裕を残して低くしてある。
# ただし上限は`MIN_STALL_SECONDS`を下回らないので、所要時間が0.3秒未満の呼び出しでは、
# 検出できる区間は1割より長い（0.1秒の呼び出しなら3割）。
MAX_STALL_FRACTION = 0.10

# 停止時間の上限の下限（秒）。OSがスレッドを止めた一度の停止で上限を超えないようにする。
# 12コアの開発環境で他のテストを4つ並列に走らせた（load averageが12〜15）とき、手放した
# 場合の最長の停止は約14msだったので、その約2倍にしてある。止められる長さはCPUの速さより
# OSのスケジューラの割り当て時間と負荷で決まる。Windowsと、より過密な状態では未確認。
MIN_STALL_SECONDS = 0.03

# GILを返してもらうまでの待ちを短くして、手放した場合の停止時間を安定して小さくする。
SWITCH_INTERVAL = 0.0002

# 所要時間がこの長さに届くまで行数を倍にして測り直し、`MAX_DOUBLINGS`回倍にしても届かない
# ときは失敗にする。GILを持ったままの停止（所要時間のほぼ全体）が`MIN_STALL_SECONDS`を
# 2倍の余裕で超える長さにしてある。`ROWS`は開発環境でこれより長くなるように選んであり、
# 倍にするのは速い環境で届かなかったときだけ。
MIN_MEASURABLE_SECONDS = 2 * MIN_STALL_SECONDS
MAX_DOUBLINGS = 3

# 停止時間が上限を超えたときに、同じ呼び出しを測る回数の上限。
MAX_ATTEMPTS = 5


# 行数の大きいケースがあるので、直前の1つだけを残す（行数が同じケースが続けば使い回す）。
@lru_cache(maxsize=1)
def make_data(n: int) -> pl.DataFrame:
    """全手法で使える列を持つ`n`行のデータ。`y_bin`（二値）・`y_cens`（0で左打ち切り）・
    `y_ord`（潜在変数の四分位で区切った1〜4の順序カテゴリ）・`s`（選択の指示）・`y_sel`（`s`が偽の行がnull）・`w`（重み）・`entity`（10期のパネル）・時間順`t`・内生変数`endog`と操作変数`z1`/`z2`・パネル内の時点`period`・処置群の指示`d`と処置時点`start`（個体の3分の1は処置されない）を含む。"""
    rng = np.random.default_rng(587)
    x = rng.normal(size=(n, len(X_NAMES)))
    z = rng.normal(size=(n, 2))
    u = rng.normal(size=n)
    endog = z.sum(axis=1) + 0.5 * u + rng.normal(size=n)
    latent = x @ np.arange(1.0, len(X_NAMES) + 1) + endog + u
    frame = {name: x[:, i] for i, name in enumerate(X_NAMES)}
    frame.update(
        y=latent,
        y_bin=(latent > 0).astype(int),
        y_cens=np.maximum(latent, 0.0),
        y_ord=np.digitize(latent, np.quantile(latent, [0.25, 0.5, 0.75])) + 1,
        w=rng.uniform(0.5, 2.0, size=n),
        entity=np.arange(n) // PERIODS,
        t=np.arange(n),
        period=np.arange(n) % PERIODS,
        d=(np.arange(n) // PERIODS % 3 > 0).astype(int),
        endog=endog,
        z1=z[:, 0],
        z2=z[:, 1],
        # 他の列の値を変えないよう、乱数は最後に引く。
        s=x[:, 0] + z[:, 0] + rng.normal(size=n) > 0,
    )
    return pl.DataFrame(frame).with_columns(
        y_sel=pl.when(pl.col("s")).then(pl.col("y")),
        start=pl.when(pl.col("d") == 1).then(3 + pl.col("entity") % 5),
    )


def _longest_stall_during(fit: Callable[[], object]) -> tuple[float, float]:
    """`fit()`中にバックグラウンドの空ループが止まっていた最長の時間と、`fit()`の所要時間。

    空ループは、GILを取り戻してから停止時間を記録する。GILを握り続けた最後の1回は、`fit()`が
    戻って空ループが走るまで記録されないので、最後に動いた時刻（ハートビート）からの
    経過も停止時間に含める。
    """
    longest = 0.0
    heartbeat = 0.0
    started = threading.Event()
    stop = threading.Event()

    def spin() -> None:
        nonlocal longest, heartbeat
        last = time.perf_counter()
        started.set()
        while not stop.is_set():
            now = time.perf_counter()
            longest = max(longest, now - last)
            last = heartbeat = now

    previous = sys.getswitchinterval()
    sys.setswitchinterval(SWITCH_INTERVAL)
    thread = threading.Thread(target=spin)
    thread.start()
    try:
        started.wait()
        longest = 0.0
        t0 = time.perf_counter()
        fit()
        t1 = time.perf_counter()
        return max(longest, t1 - heartbeat), t1 - t0
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(previous)


def _is_stalled(stall: float, duration: float) -> bool:
    return stall >= max(MAX_STALL_FRACTION * duration, MIN_STALL_SECONDS)


def _measure(case: str) -> tuple[float, float, float, int]:
    """`case`を測る。短すぎれば行数を倍にして測り直し、停止時間が上限を超えていれば
    同じ呼び出しを`MAX_ATTEMPTS`回まで測り直す。最後の測定の停止時間と所要時間、行数を
    決めた測定の所要時間、行数を返す。

    測れる長さかは、行数を決めた測定で判定する。測り直しの回は負荷の変化で短くなることが
    あり、そこで判定すると、行数を決めた後で測れないことになってしまう。
    """
    n = ROWS[case]
    for _ in range(MAX_DOUBLINGS + 1):
        call = CASES[case](make_data(n))
        stall, duration = _longest_stall_during(call)
        if duration >= MIN_MEASURABLE_SECONDS:
            break
        n *= 2
    # 行数を決めた`n`を保つ（ループを抜けずに終わると、`n`は測った行数の2倍になる）。
    rows = n if duration >= MIN_MEASURABLE_SECONDS else n // 2
    sized_duration = duration
    for _ in range(MAX_ATTEMPTS - 1):
        if not _is_stalled(stall, duration):
            break
        stall, duration = _longest_stall_during(call)
    return stall, duration, sized_duration, rows


def test_every_method_is_covered():
    """公開されている手法（`*Options`）の`fit()`が`FITS`に載り、測るケース（`CASES`）と
    行数（`ROWS`）が揃っている。新しい手法を足したときの足し忘れを検出する。"""
    methods = {
        name.removesuffix("Options")
        for name in econometricsmodels.__all__
        if name.endswith("Options")
    }
    assert set(FITS) == methods
    assert set(ROWS) == set(CASES)
    assert methods <= set(CASES)
    for case in CASES.keys() - methods:
        assert case.partition(".")[0] in methods, case
    assert all(n % PERIODS == 0 for n in ROWS.values())


def _releasing_methods() -> set[tuple[str, str]]:
    """`CASES`の推定後のメソッドの(手法名, メソッド名)。`fit`の変種は除く。"""
    pairs = (tuple(case.split(".")[:2]) for case in CASES if "." in case)
    return {
        (method, name) for method, name in pairs if not name.startswith("fit")
    }


def _result_methods() -> set[tuple[str, str]]:
    """公開されている結果クラス（`*Results`）の公開メソッドの(手法名, メソッド名)。
    プロパティは含めない（推定し直すものは`RELEASING_PROPERTIES`）。"""
    return {
        (class_name.removesuffix("Results"), name)
        for class_name in econometricsmodels.__all__
        if class_name.endswith("Results")
        for name, _ in inspect.getmembers(
            getattr(econometricsmodels, class_name), inspect.isfunction
        )
        if not name.startswith("_")
    }


def test_every_result_method_is_classified():
    """結果クラスの公開メソッドは、GILを手放すもの（`CASES`）か、保持するもの
    （`HOLDING_METHODS`）のどちらかに入る。新しい手法・メソッドを足したときに、GILの扱いを
    決め忘れないようにする。既存のメソッドに重い引数を足した場合は検出できない。"""
    for method, name in RELEASING_PROPERTIES:
        results_class = getattr(econometricsmodels, f"{method}Results")
        assert isinstance(getattr(results_class, name), property)
    methods = _result_methods() | RELEASING_PROPERTIES
    releasing = _releasing_methods()
    holding = {
        (method, name)
        for name, method_names in HOLDING_METHODS.items()
        for method in method_names
    }
    assert methods - releasing - holding == set()
    # 実在しないメソッドが一覧に残っていないこと
    assert (releasing | holding) - methods == set()


def test_performance_guide_lists_the_releasing_methods():
    """公開ページ`docs/guide/performance.md`の表が、GILを手放す推定後のメソッド
    （`CASES`）と一致する。"""
    text = PERFORMANCE_GUIDE.read_text(encoding="utf-8")
    section = text.split("## Using fits from threads\n")[1].split("\n## ")[0]
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    documented = set()
    for row in rows:
        methods_cell, results_cell = row.strip("|").split("|")
        documented |= {
            (method.strip(), name)
            for method in results_cell.split(",")
            for name in re.findall(r"`(\w+)(?:\([^`]*\))?`", methods_cell)
        }
    assert documented == _releasing_methods()


@pytest.mark.parametrize("case", CASES)
def test_other_python_threads_run_during(case):
    stall, duration, sized_duration, n = _measure(case)
    assert sized_duration >= MIN_MEASURABLE_SECONDS, (
        f"{case} took only {sized_duration:.4f}s at {n} rows, "
        "too short to measure"
    )
    assert not _is_stalled(stall, duration), (
        f"another thread was stalled for {stall:.3f}s of a {duration:.3f}s call "
        f"in each of {MAX_ATTEMPTS} measurements"
    )
