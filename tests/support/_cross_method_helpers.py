"""`tests/cross_method/`のうち、FE/REの自由度・分布を調べるテスト
（`test_stat_dist.py`・`test_test_dfs.py`）が共有する定数と補助関数。

パネルのデータは`tests/cross_method/conftest.py`の`panel_df`・`panel_df_unbalanced`
フィクスチャが作る。定数はそのデータの形（`N_ENTITIES`×`N_PERIODS`）と、
クラスター列の水準数（`N_GROUPS`・`N_COARSE`）・粗い時点列の水準数
（`N_PERIODS_COARSE`）に対応する。
"""

from __future__ import annotations

from econometricsmodels import FE, RE, FEOptions, REOptions

N_ENTITIES = 20
N_PERIODS = 10
N = N_ENTITIES * N_PERIODS
N_GROUPS = 7
N_COARSE = N_ENTITIES // 4
N_PERIODS_COARSE = N_PERIODS // 2
FE_DF_RESID_ONE_WAY = N - N_ENTITIES - 2
# 2-way: df_model = k + n_entities + n_periods - 1
FE_DF_RESID_TWO_WAY = N - (2 + N_ENTITIES + N_PERIODS - 1)
RE_DF_RESID = N - 3


def fit_fe(df, *, two_way=False, time_column="time", **options):
    """`y ~ x1 + x2`のFEを推定する。

    `two_way=True`で`time_column`（既定は`time`）を2つ目の効果にも使う。
    """
    effects = ["entity", time_column] if two_way else ["entity"]
    return FE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=effects,
        options=FEOptions(**options),
    ).fit()


def fit_re(df, *, two_way=False, time_column="time", **options):
    """`y ~ x1 + x2`のREを推定する。

    `two_way=True`で`time_column`（既定は`time`）を2つ目の効果にも使う。
    """
    effects = ["entity", time_column] if two_way else ["entity"]
    return RE(
        df,
        y="y",
        x=["x1", "x2"],
        effects=effects,
        options=REOptions(**options),
    ).fit()


# IVの推定量ごとの`IVOptions`の引数（`kclass`は`kappa`が必須）。推定量ごとに経路が分かれる検査を
# 全推定量にかけるときに使う。
IV_ESTIMATOR_OPTIONS: dict[str, dict] = {
    "2sls": {"estimator": "2sls"},
    "gmm": {"estimator": "gmm"},
    "liml": {"estimator": "liml"},
    "kclass": {"estimator": "kclass", "kappa": 0.5},
}
