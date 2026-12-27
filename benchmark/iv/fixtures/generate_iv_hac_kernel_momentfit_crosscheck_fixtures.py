"""IVのHACのカーネル（Parzen・QS）のGMMとC統計量の、独立クロスチェック（R momentfit）の
フィクスチャ（tests/fixtures/benchmarks/iv_hac_kernel_momentfit_crosscheck.json）を生成する
スクリプト。

ケースの定義は`benchmark/iv/hac_kernel_cases.py`、momentfitを本実装と揃える設定は
`benchmark/iv/references/run_momentfit.R`（C統計量は`run_momentfit_c_stat.R`）のコメント参照。
ivreg2rはGMMの標準誤差の定義が違うので、GMMの標準誤差・検定はここで照合する。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_hac_kernel_momentfit_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.hac_kernel_keys import resolved_bandwidth
from benchmark.iv.constants import C_STAT_SINGLE_ENDOG_TESTS
from benchmark.iv.hac_kernel_cases import (
    INSTRUMENTS,
    ITERATED_MAX_ITER,
    X_ENDOG,
    X_EXOG,
    Case,
    Y,
    c_stat_cases,
    csv_path,
    frame,
    model_options,
    momentfit_cases,
)
from benchmark.iv.references.r import run_momentfit_c_stat_r, run_momentfit_r

_GMM_TYPES = {
    "one_step": "onestep",
    "two_step": "twostep",
    "iterated": f"iterated:{ITERATED_MAX_ITER}",
    "cue": "cue",
}


def _formula(rhs_endog: list[str]) -> str:
    """`y ~ x_exog + x_endog | x_exog + rhs_endog + instruments`。"""
    lhs = " + ".join((*X_EXOG, *X_ENDOG))
    rhs = " + ".join((*X_EXOG, *rhs_endog, *INSTRUMENTS))
    return f"{Y} ~ {lhs} | {rhs}"


def _run(case: Case) -> dict:
    options = model_options(case.model)
    bandwidth = resolved_bandwidth(
        case.bandwidth_key, frame(case.dataset).height
    )
    result = run_momentfit_r(
        csv_path(case.dataset),
        _formula([]),
        # 1段階は重みの種類を持たない。momentfitの`onestep`のHansen Jは`classical`の
        # `S`で作る（本実装と同じ）。
        options.get("gmm_weight_type", "classical"),
        options["cov_type"],
        hac_lag=bandwidth,
        gmm_type=_GMM_TYPES[options["gmm_type"]]
        if "gmm_type" in options
        else "twostep",
        hac_kernel=case.kernel,
    )
    # 2SLSのフィクスチャ・linearmodelsと同じキーに揃える。
    result["wald_statistic"] = result.pop("f_statistic")
    result["wald_p_value"] = result.pop("f_p_value")
    result["overid_statistic"] = result.pop("hansen_j_statistic")
    result["overid_p_value"] = result.pop("hansen_j_p_value")
    result.pop("hac_lag")
    return {**result, "bandwidth": bandwidth}


def _r_output(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    fixtures: dict = {}
    for case in momentfit_cases():
        (
            fixtures.setdefault(case.dataset, {})
            .setdefault(case.model, {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = _run(case)

    for case in c_stat_cases():
        bandwidth = resolved_bandwidth(
            case.bandwidth_key, frame(case.dataset).height
        )
        tests = {
            name: run_momentfit_c_stat_r(
                csv_path(case.dataset),
                _formula(tested_endog),
                "hac",
                [*tested_endog, *tested_instruments],
                hac_lag=bandwidth,
                hac_kernel=case.kernel,
            )
            for name, (
                tested_endog,
                tested_instruments,
            ) in C_STAT_SINGLE_ENDOG_TESTS.items()
        }
        (
            fixtures[case.dataset]
            .setdefault("c_stat", {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = {"bandwidth": bandwidth, "tests": tests}

    fixtures["_meta"] = {
        "method": "iv_hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "momentfit (R)",
        "r_version": _r_output("getRversion()"),
        "momentfit_version": _r_output('packageVersion("momentfit")'),
        "note": (
            "IVのHAC（Parzen・QS）のGMM（2段階・反復・CUE、重みか共分散の片方だけHAC）と"
            "C統計量。C統計量はmomentfitの部品から`run_momentfit_c_stat.R`が組み立てる"
            "（独立性は部品の範囲）。小標本補正なし。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_hac_kernel_momentfit_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR
        / "iv_hac_kernel_momentfit_cov_crosscheck.json",
        cov_purpose=(
            "R momentfitによる、IVのHAC（Parzen・QS）のGMMの係数の分散共分散行列。"
            "iv_hac_kernel_momentfit_crosscheck.jsonと同じケース。"
        ),
    )
