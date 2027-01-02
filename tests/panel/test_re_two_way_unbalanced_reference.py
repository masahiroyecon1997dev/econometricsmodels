"""不均衡パネル（個体と時点の組が欠けるか重複する）の2-way REの数値照合。

不均衡パネルの2-wayの`plm`は、係数と分散成分は使えるが、`vcov`が`σ_ε²`を掛けておらず
F統計量・`phtest`も使えない。そのため参照を次の3つに分ける。

1. **plm**（`re_two_way_unbalanced.json`、
   `benchmark/panel/fixtures/generate_re_two_way_unbalanced_fixtures.py`）: 分散成分の
   推定法ごとの係数・分散成分と、Driscoll-Kraayの標準誤差・共分散行列・ハウスマン検定
   （密な行列で変換した列への`vcovSCC`）。
2. **独立な手計算**（`_re_oracle.py`）: 密な`Ω`の固有値分解で作った対称平方根で変換し、
   HC1〜HC3・clusterはstatsmodelsのOLSで計算する。分散成分も密な行列で書く。全統計量を
   比べる。`plm`が受け付けない重複行のあるパネルはこれが唯一の参照。
3. **statsmodels**: 密な`Ω`を`sigma`に渡したGLS（古典的な標準誤差・F統計量）と、密な行列で
   変換したデータのOLS（対数尤度・AIC・BIC）。

観測数×観測数の分解は大きいパネルで時間がかかるので、3と「`plm`の分散成分を与えた手計算」は
合成データだけで確かめる（実データは1の`plm`と2の手計算が持つ）。

構造・API・バリデーションのテストは`test_re_two_way_{api,validation}.py`。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from _assertions import assert_close
from _constants import BENCHMARKS_DIR, DATA_DIR
from _fixture_cov import load_fixtures_with_cov
from _helpers import load_wooldridge_dataset
from _re_oracle import (
    CONDITIONING_SENSITIVE_KEYS,
    _Panel,
    assert_stats_close,
    hand_computed,
    result_stats,
    unbalanced_two_way_variance_components,
)
from _tolerances import TOLERANCES
from econometricsmodels import RE, REOptions

from benchmark.panel.re_two_way_cases import (
    UNBALANCED_CASES,
    WAGEPAN_UNBALANCED_CASES,
    UnbalancedCase,
    wagepan_two_way_unbalanced,
)
from benchmark.panel.references.dense_two_way import inverse_symmetric_root

FIXTURE_PATH = BENCHMARKS_DIR / "re_two_way_unbalanced.json"

_TOL = TOLERANCES["re_two_way_unbalanced"]
RTOL = _TOL["rtol"]
ATOL = _TOL["atol"]
RTOL_P_VALUE = _TOL["rtol_p_value"]
RTOL_ABSOLUTE_YEAR = _TOL["rtol_absolute_year"]
RTOL_SMALL_COMPONENT = _TOL["rtol_small_component"]

_CASES = {**UNBALANCED_CASES, **WAGEPAN_UNBALANCED_CASES}


@dataclass(frozen=True)
class Data:
    """ケースのデータと列名。"""

    name: str
    case: UnbalancedCase
    df: pl.DataFrame
    y_col: str
    entity_col: str
    time_col: str

    def fit(self, cov_type: str, variance_method: str):
        options = REOptions(
            cov_type=cov_type,
            cluster=self.entity_col if cov_type == "cluster" else None,
            dk_time=self.time_col if cov_type == "dk" else None,
            variance_method=variance_method,
        )
        return RE(
            self.df,
            y=self.y_col,
            x=self.case.x_cols,
            effects=[self.entity_col, self.time_col],
            options=options,
        ).fit()

    def oracle(self, cov_type: str, sigma2: tuple[float, ...]) -> dict:
        return hand_computed(
            self.df,
            self.case.x_cols,
            cov_type,
            two_way=True,
            entity_col=self.entity_col,
            time_col=self.time_col,
            y_col=self.y_col,
            sigma2=sigma2,
        )

    def dense_arrays(
        self, sigma2: tuple[float, float, float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """`y`、定数列つきの`X`、個体・時点のコードから作る`Ω^{-1/2}`と`Ω`。"""
        codes = [
            np.unique(self.df[c].to_numpy(), return_inverse=True)[1]
            for c in (self.entity_col, self.time_col)
        ]
        eps, u, lam = sigma2
        root = inverse_symmetric_root(*codes, u / eps, lam / eps)
        omega = (
            eps * np.eye(self.df.height)
            + u * (codes[0][:, None] == codes[0][None, :])
            + lam * (codes[1][:, None] == codes[1][None, :])
        )
        x = np.column_stack(
            [np.ones(self.df.height)]
            + [self.df[c].to_numpy().astype(float) for c in self.case.x_cols]
        )
        return self.df[self.y_col].to_numpy().astype(float), x, root, omega

    def tolerances(self, *extra_keys: str) -> dict:
        """絶対年の列を含む入力は、丸め誤差が拡大する統計量（`CONDITIONING_SENSITIVE_KEYS`
        と`extra_keys`）だけ許容誤差を緩める。"""
        tol = {"rtol": RTOL, "atol": ATOL, "rtol_p_value": RTOL_P_VALUE}
        by_key: dict[str, float] = {}
        if self.name.startswith("wagepan"):
            # `σ_λ²`が`σ_ε²`の1e-4倍と小さく、`plm`の`σ_λ²`の相対誤差がそのまま
            # `theta_time`の水準ごとの値に出る。
            by_key["theta_time"] = RTOL_SMALL_COMPONENT
        if self.name == "absolute_year":
            by_key |= dict.fromkeys(
                CONDITIONING_SENSITIVE_KEYS | set(extra_keys),
                RTOL_ABSOLUTE_YEAR,
            )
        if by_key:
            tol["rtol_by_key"] = by_key
        return tol


@cache
def _data(name: str) -> Data:
    case = _CASES[name]
    if name in WAGEPAN_UNBALANCED_CASES:
        df = wagepan_two_way_unbalanced(load_wooldridge_dataset("wagepan"))
        return Data(name, case, df, "lwage", "nr", "year")
    df = pl.read_csv(DATA_DIR / f"{case.dataset}.csv")
    return Data(name, case, df, "y", "entity", "time")


@cache
def _oracle_sigma2(name: str, method: str) -> tuple[float, float, float]:
    """独立な手計算の分散成分（観測数×観測数の行列を使うので、ケースと推定法ごとに1回）。"""
    data = _data(name)
    panel = _Panel(
        data.df,
        data.case.x_cols,
        data.entity_col,
        data.time_col,
        data.y_col,
    )
    return unbalanced_two_way_variance_components(panel, method)


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_fixtures_with_cov(FIXTURE_PATH)


# 手計算そのものの確認と、ライブのstatsmodelsとの照合に使うケース。
SYNTHETIC_NAMES = list(UNBALANCED_CASES)


def _entry(reference: dict, name: str) -> dict:
    group = "wooldridge" if name in WAGEPAN_UNBALANCED_CASES else "synthetic"
    return reference[group][name]


def _sigma2(entry: dict) -> tuple[float, float, float]:
    return (entry["sigma2_eps"], entry["sigma2_u"], entry["sigma2_lambda"])


PLM_PARAMS = [
    (name, method)
    for name, case in _CASES.items()
    for method in case.plm_methods
]
DK_CASES = [name for name, case in _CASES.items() if case.dk_method]
ORACLE_PARAMS = [
    (name, cov_type)
    for name, case in _CASES.items()
    for cov_type in case.cov_types
]
METHOD_PARAMS = [
    (name, method) for name, case in _CASES.items() for method in case.methods
]


# ── 凍結フィクスチャとの数値照合（plm） ──────────────────────────


@pytest.mark.parametrize(("name", "method"), PLM_PARAMS)
def test_coefficients_variance_components_and_weights_match_plm(
    reference, name, method
):
    data = _data(name)
    plm = _entry(reference, name)[method]
    res = data.fit("classical", method)

    assert_stats_close(
        result_stats(res),
        plm,
        f"{name}/{method}",
        keys=[
            "params",
            "sigma2_eps",
            "sigma2_u",
            "sigma2_lambda",
            "theta_entity",
            "theta_time",
        ],
        # `plm`は絶対年の列で係数と分散成分の丸め誤差も拡大する（年を中心化した
        # `absolute_year_centred`と、密な行列の手計算は`rtol`で一致する）。
        **data.tolerances("params", "sigma2_lambda", "theta_time"),
    )


@pytest.mark.parametrize("name", DK_CASES)
def test_driscoll_kraay_matches_plm(reference, name):
    """Driscoll-Kraayの標準誤差・共分散行列とハウスマン検定が、密な行列で変換した列への
    `vcovSCC`と一致する。バンド幅は`plm`に渡した値（本実装の既定式）。"""
    data = _data(name)
    plm = _entry(reference, name)["dk"]
    res = data.fit("dk", plm["variance_method"])

    assert res.dk_bandwidth_used == plm["maxlag"]
    assert_stats_close(
        result_stats(res),
        plm,
        f"{name}/dk",
        keys=[
            "params",
            "std_errors",
            "cov_params",
            "hausman_statistic",
            "hausman_p_value",
            "hausman_df",
        ],
        **data.tolerances(),
    )


# ── 独立な手計算との照合 ─────────────────────────────────────────


@pytest.mark.parametrize(("name", "method"), METHOD_PARAMS)
def test_variance_components_match_hand_computed(name, method):
    """分散成分が、二乗和の期待値を密な行列で書いた値と一致する。"""
    data = _data(name)
    res = data.fit("classical", method)
    ours = result_stats(res)
    hand = dict(
        zip(
            ("sigma2_eps", "sigma2_u", "sigma2_lambda"),
            _oracle_sigma2(name, method),
            strict=True,
        )
    )
    assert_stats_close(ours, hand, f"{name}/{method}", **data.tolerances())


@pytest.mark.parametrize(("name", "cov_type"), ORACLE_PARAMS)
def test_matches_hand_computed(name, cov_type):
    """全統計量が、密な対称平方根で変換した独立な手計算と一致する。分散成分は
    手計算の値を与える（分散成分そのものは上のテストで比べる）。"""
    data = _data(name)
    res = data.fit(cov_type, "swamy_arora")
    hand = data.oracle(cov_type, _oracle_sigma2(name, "swamy_arora"))

    assert_stats_close(
        result_stats(res),
        hand,
        f"{name}/{cov_type}",
        **data.tolerances(),
    )


@pytest.mark.parametrize(
    ("name", "method"),
    [
        (name, method)
        for name, method in METHOD_PARAMS
        if method != "swamy_arora"
    ],
)
def test_other_variance_methods_match_hand_computed(name, method):
    """`swamy_arora`以外の推定法でも、変換と推論が手計算と一致する。"""
    data = _data(name)
    res = data.fit("classical", method)
    hand = data.oracle("classical", _oracle_sigma2(name, method))

    assert_stats_close(
        result_stats(res),
        hand,
        f"{name}/{method}",
        **data.tolerances(),
    )


@pytest.mark.parametrize(
    ("name", "method"),
    [(name, method) for name, method in PLM_PARAMS if name in SYNTHETIC_NAMES],
)
def test_hand_computed_with_plm_variance_components_matches_plm(
    reference, name, method
):
    """`plm`の分散成分を与えた手計算の係数が`plm`の係数と一致する（手計算が`plm`と
    同じ推定量を計算していることの確認）。"""
    data = _data(name)
    plm = _entry(reference, name)[method]
    hand = data.oracle("classical", _sigma2(plm))

    assert_stats_close(
        hand,
        plm,
        f"{name}/{method}",
        keys=["params"],
        **data.tolerances("params"),
    )


# ── 独立な手計算との照合（オプション） ───────────────────────────


def _with_option_columns(df: pl.DataFrame) -> pl.DataFrame:
    """個体と別のクラスター列（大きさの偏った5グループ）と、時点と別の並び順の
    DK時点列を足す。"""
    entity = np.unique(df["entity"].to_numpy(), return_inverse=True)[1]
    return df.with_columns(
        grp=pl.Series(np.searchsorted([2, 5, 10, 20], entity, side="right")),
        dk_perm=pl.col("time").replace_strict(
            {
                f"t{t}": order
                for t, order in enumerate([30, 10, 50, 20, 60, 40])
            },
            return_dtype=pl.Int64,
        ),
    )


# (REOptionsの引数, 手計算の引数)。
_OPTION_CASES = {
    "cluster_time": ({"cov_type": "cluster", "cluster": "time"}, "time"),
    "cluster_other_column": ({"cov_type": "cluster", "cluster": "grp"}, "grp"),
    "dk_other_time": (
        {"cov_type": "dk", "dk_time": "dk_perm"},
        {"dk_time_col": "dk_perm"},
    ),
    **{
        f"dk_{kernel}_{bandwidth}": (
            {
                "cov_type": "dk",
                "dk_time": "time",
                "dk_kernel": kernel,
                "dk_bandwidth": bandwidth,
            },
            {"dk_kernel": kernel, "dk_bandwidth": bandwidth},
        )
        for kernel, bandwidth in [
            ("bartlett", 0),
            ("bartlett", 3),
            ("parzen", 2),
            ("qs", 1.5),
        ]
    },
    "confidence_level": (
        {"cov_type": "hc1", "confidence_level": 0.9},
        {"confidence_level": 0.9},
    ),
}


@pytest.mark.parametrize("option", list(_OPTION_CASES))
def test_options_match_hand_computed(option):
    """クラスター列・DKの時点列・カーネル・バンド幅・信頼水準の指定が、変換後の
    回帰の共分散と推論（ハウスマン検定を含む）に使われる。"""
    options, oracle_args = _OPTION_CASES[option]
    data = _data("heteroskedastic")
    df = _with_option_columns(data.df)
    if isinstance(oracle_args, str):
        codes = np.unique(df[oracle_args].to_numpy(), return_inverse=True)[1]
        oracle_args = {"cluster": codes}
    res = RE(
        df,
        y="y",
        x=data.case.x_cols,
        effects=["entity", "time"],
        options=REOptions(**options),
    ).fit()
    hand = hand_computed(
        df,
        data.case.x_cols,
        options["cov_type"],
        two_way=True,
        sigma2=_oracle_sigma2(data.name, "swamy_arora"),
        **oracle_args,
    )

    assert_stats_close(result_stats(res), hand, option, **data.tolerances())


# ── ライブ statsmodels との照合 ──────────────────────────────────


@pytest.mark.parametrize("name", SYNTHETIC_NAMES)
def test_classical_inference_matches_statsmodels_gls(name):
    """古典的な標準誤差・F統計量は、密な`Ω`を渡したstatsmodelsのGLSと一致する。"""
    data = _data(name)
    y, x, _, omega = data.dense_arrays(_oracle_sigma2(name, "swamy_arora"))
    ref = sm.GLS(y, x, sigma=omega).fit()
    slopes = np.eye(x.shape[1])[1:]
    f_test = ref.wald_test(slopes, use_f=True, scalar=True)
    names = ["const", *data.case.x_cols]
    hand = {
        "params": dict(zip(names, ref.params, strict=True)),
        "std_errors": dict(zip(names, ref.bse, strict=True)),
        "f_statistic": float(f_test.statistic),
    }

    assert_stats_close(
        result_stats(data.fit("classical", "swamy_arora")),
        hand,
        name,
        **data.tolerances(),
    )


@pytest.mark.parametrize("name", SYNTHETIC_NAMES)
def test_information_criteria_match_statsmodels_on_transformed_data(name):
    """密な行列で変換した`y`・`X`（`σ_ε Ω^{-1/2}`）のstatsmodelsのOLSと、対数尤度・
    AIC・BICが一致する。"""
    data = _data(name)
    y, x, root, _ = data.dense_arrays(_oracle_sigma2(name, "swamy_arora"))
    ref = sm.OLS(root @ y, root @ x).fit()
    res = data.fit("classical", "swamy_arora")
    tol = data.tolerances()

    for key, ours, theirs in [
        ("log_likelihood", res.log_likelihood, ref.llf),
        ("aic", res.aic, ref.aic),
        ("bic", res.bic, ref.bic),
    ]:
        assert_close(
            ours,
            float(theirs),
            f"{name}/{key}",
            rtol=tol["rtol"],
            atol=ATOL,
        )
