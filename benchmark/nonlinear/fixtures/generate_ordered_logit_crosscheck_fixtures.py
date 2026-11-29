"""OrderedLogit のクロスチェック（R `MASS::polr` + `sandwich`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_logit_crosscheck.json`（統計量）を書く。係数の分散共分散行列は
同じ`build_fixtures()`から`generate_ordered_logit_cov_crosscheck_fixtures.py`が
`ordered_logit_cov_crosscheck.json`に書く。

**`cov_type="hc1"`・`"opg"`はここが主リファレンス**（statsmodels の`OrderedModel`は`HC1`の
小標本補正が無く、`opg`を持たない）。`classical`・`hc0`・`cluster`は主リファレンス
（`ordered_logit.json`）に対するクロスチェック。`polr`の設定（Hessianの差分幅・再fit・
`ginv`の代わりの`solve`）と理由は`benchmark/nonlinear/references/run_polr_crosscheck.R`の冒頭。

ケースは主リファレンスと同じ木（`NUMERIC_SCENARIOS`・baseline の派生・`happiness`・
`beauty`）で、`cov_type`は`NON_CLUSTER_COV_TYPES`（classical・opg・hc0・hc1）。
カテゴリ別確率は先頭10行・列和・`new_data`（各説明変数の平均±1標準偏差）を持つ。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_logit_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    HAPPINESS_CLUSTER,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.cov_fixtures import strip_cov_params
from benchmark.common.load_wooldridge import load_happiness_ordered
from benchmark.nonlinear.constants import (
    CONFIDENCE_LEVEL_NON_DEFAULT,
    NON_CLUSTER_COV_TYPES,
)
from benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures import (
    NUMERIC_SCENARIOS,
    ORDERED_X_SCALES,
    WOOLDRIDGE_DATASETS,
    baseline_cluster_groups,
    load_beauty,
    load_scenario,
)
from benchmark.nonlinear.references.ordered import (
    polr_reference_settings,
    polr_reference_versions,
    run_polr_r,
)


def build_fixtures() -> dict:
    fixtures: dict = {}
    for scenario in NUMERIC_SCENARIOS:
        df, _ = load_scenario(scenario)
        scales = ORDERED_X_SCALES.get(scenario)
        fixtures[scenario] = {
            cov_type: run_polr_r(df, cov_type, x_scales=scales)
            for cov_type in NON_CLUSTER_COV_TYPES
        }

    df, _ = load_scenario("baseline")
    clusters = baseline_cluster_groups(df.height)
    for name, groups in clusters.items():
        fixtures["baseline"][name] = run_polr_r(df, "cluster", groups=groups)
    fixtures["baseline"]["confidence_level"] = {
        cov_type: run_polr_r(
            df, cov_type, confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT
        )
        for cov_type in NON_CLUSTER_COV_TYPES
    }
    fixtures["baseline"]["confidence_level"]["cluster"] = run_polr_r(
        df,
        "cluster",
        groups=clusters["cluster"],
        confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
    )

    happiness = load_happiness_ordered()
    happiness_x = happiness.drop(HAPPINESS_CLUSTER)
    fixtures["happiness"] = {
        cov_type: run_polr_r(happiness_x, cov_type)
        for cov_type in NON_CLUSTER_COV_TYPES
    }
    fixtures["happiness"]["cluster"] = run_polr_r(
        happiness_x,
        "cluster",
        groups=happiness[HAPPINESS_CLUSTER].to_list(),
    )
    beauty = load_beauty()
    fixtures["beauty"] = {
        cov_type: run_polr_r(beauty, cov_type)
        for cov_type in NON_CLUSTER_COV_TYPES
    }

    fixtures["_meta"] = {
        "method": "ordered_logit",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "r-MASS-polr-sandwich (hc1, opg)",
        "role": "crosscheck (classical, hc0, cluster); primary (hc1, opg)",
        **polr_reference_versions(),
        "polr_reference_settings": polr_reference_settings(),
        "note": (
            "polrのHessianはoptim(hessian=TRUE)がlog増分のパラメータでpolrの解析勾配を"
            "差分したもの（ndepsを1e-5に締めた）。共分散はvcov.polrと同じヤコビアンで、"
            "ginvの代わりにsolveを使った（large_meansでginvが小さな特異値を落とすため）。"
            "polrの最適化はBFGS固定で、startに前回の推定値を渡す再fitを繰り返しても点推定は"
            "1e-7〜1e-6程度までしか締まらない（refit_count・refit_max_rel_changeに記録）。"
            "hc0・hc1はsandwich(bread.=n·classical, meat.=meat(adjust=FALSE/TRUE))、opgは"
            "vcovOPG（estfun.polrの解析スコア）、clusterはmeatCL(type='HC1', cadjust=TRUE)。"
            "z・p値・信頼区間は正規分布で作った。AIC・BICはpolrのlogLik（df=傾き+閾値）から。"
            "pred_tableはpredict(type='class')と実際のカテゴリのクロス集計。scale_varianceは"
            "x1を1e6、x2を1e-3で割って戻したデータで推定し、βと共分散をdiag(1/s)で"
            "元の尺度に戻した（new_xも元の尺度）。"
        ),
    }
    return group_by_dataset_source(fixtures, WOOLDRIDGE_DATASETS)


if __name__ == "__main__":
    run_fixture_cli(
        lambda: strip_cov_params(build_fixtures()),
        BENCHMARKS_DIR / "ordered_logit_crosscheck.json",
        description=__doc__,
    )
