"""Driscoll-Kraay型パネルHACのカーネル（Parzen・QS）の主リファレンス（linearmodels）の
フィクスチャ（tests/fixtures/benchmarks/panel_dk_kernel.json）を生成するスクリプト。

ケースの定義は`benchmark/panel/dk_kernel_cases.py`、小標本補正の換算とFE-IVの組み立ては
`benchmark/panel/references/linearmodels_dk_kernel_ref.py`のモジュールdoc参照。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`panel_dk_kernel_cov.json`に
書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_panel_dk_kernel_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels
import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.dk_kernel_cases import (
    PRIMARY_MODELS,
    WAGEPAN,
    Case,
    bandwidth_option,
    cases,
    csv_path,
    n_periods,
    resolved_bandwidth,
    spec,
)
from benchmark.panel.references.linearmodels_dk_kernel_ref import (
    run_fe_iv,
    run_panel,
)


def _frame(case: Case) -> pl.DataFrame:
    if case.dataset == WAGEPAN:
        return load_wooldridge(WAGEPAN)
    return pl.read_csv(csv_path(case.model, case.dataset))


def _run(case: Case) -> dict:
    df = _frame(case)
    columns = spec(case.model, case.dataset)
    t_periods = n_periods(df, case.model, case.dataset)
    common = {
        "y": columns.y,
        "entity": columns.entity,
        "time": columns.time,
        "kernel": case.kernel,
        # `default`はNoneのまま渡し、linearmodels自身の規則に選ばせる。
        "bandwidth": bandwidth_option(case.bandwidth_key, t_periods),
    }
    if case.model == "fe_iv":
        result = run_fe_iv(
            df,
            x_exog=columns.x,
            x_endog=columns.x_endog,
            instruments=columns.instruments,
            **common,
        )
    else:
        result = run_panel(df, case.model, x=columns.x, **common)
    # 本実装の`dk_bandwidth_used`と比べる値。
    return {
        **result,
        "bandwidth": resolved_bandwidth(case.bandwidth_key, t_periods),
    }


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in cases(PRIMARY_MODELS):
        (
            fixtures.setdefault(case.dataset, {})
            .setdefault(case.model, {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = _run(case)

    fixtures["_meta"] = {
        "method": "panel_dk_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "FE・RE・FE-IVのDriscoll-Kraay（Parzen・QS）。linearmodelsの"
            "debiased=Trueの共分散にT/(T-1)·(n-1)/nを掛けて本実装の小標本補正に"
            "揃え、t検定の自由度はT-1。FE・REはPanelOLS・RandomEffects、FE-IVは"
            "個体内平均を引いた列にDriscollKraay共分散クラスを直接使う（係数は"
            "IV2SLS、WaldのF形式は手計算）。バンド幅のキー`default`は"
            "linearmodelsにバンド幅を渡さない。"
        ),
    }
    return group_by_dataset_source(fixtures, [WAGEPAN])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "panel_dk_kernel.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "panel_dk_kernel_cov.json",
        cov_purpose=(
            "linearmodelsによる、Driscoll-Kraay（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャpanel_dk_kernel.jsonと同じケース。"
        ),
    )
