"""IVのHACのカーネル（Parzen・QS）の独立クロスチェック（R ivreg2r）のフィクスチャ
（tests/fixtures/benchmarks/iv_hac_kernel_crosscheck.json）を生成するスクリプト。

ケースの定義は`benchmark/iv/hac_kernel_cases.py`、比較する量とバンド幅の対応は
`benchmark/iv/references/run_ivreg2r_hac_kernel.R`のコメント参照。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_hac_kernel_crosscheck_fixtures
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.hac_kernel_keys import (
    ivreg2r_bandwidth,
    resolved_bandwidth,
)
from benchmark.iv.hac_kernel_cases import (
    INSTRUMENTS,
    K_CLASS_MODELS,
    X_ENDOG,
    X_EXOG,
    Case,
    Y,
    csv_path,
    frame,
    ivreg2r_cases,
    model_options,
)
from benchmark.iv.references.ivreg2r_k_class_ref import run_ivreg2r_k_class

_R_SCRIPT = (
    Path(__file__).parents[1] / "references" / "run_ivreg2r_hac_kernel.R"
)


def _run(dataset: str, kernel: str, bandwidth: float) -> dict:
    command = [
        "Rscript",
        str(_R_SCRIPT),
        str(csv_path(dataset)),
        Y,
        ",".join(X_EXOG),
        ",".join(X_ENDOG),
        ",".join(INSTRUMENTS),
        kernel,
        str(ivreg2r_bandwidth(kernel, bandwidth)),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({command}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def _run_k_class(cases: list[Case]) -> dict[Case, dict]:
    """1つのデータのk-classのケースを、Rを1回呼んでまとめて得る。"""
    df = frame(cases[0].dataset).with_row_index("t")
    configs = {}
    for case in cases:
        bandwidth = resolved_bandwidth(case.bandwidth_key, df.height)
        options = model_options(case.model)
        configs[case.label] = {
            **options,
            "bw": ivreg2r_bandwidth(case.kernel, bandwidth),
            "tvar": "t",
            "kernel": case.kernel,
            "confidence_level": 0.95,
        }
    with tempfile.TemporaryDirectory() as tmp:
        data_path = Path(tmp) / "case.csv"
        df.write_csv(data_path)
        results = run_ivreg2r_k_class(
            data_path,
            Y,
            list(X_EXOG),
            list(X_ENDOG),
            list(INSTRUMENTS),
            configs,
        )
    entries = {}
    for case in cases:
        result = results[case.label]
        # `kclass`の過剰識別検定は本実装が`None`にするので持たない。
        if case.model == "kclass":
            del result["overid_statistic"], result["overid_p_value"]
        entries[case] = result
    return entries


def _r_output(expression: str) -> str:
    return subprocess.run(
        ["Rscript", "-e", f"cat(as.character({expression}))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def build_fixtures() -> dict:
    fixtures: dict = {}
    # 1回の実行で2SLSとGMMの両方を返すので、(データ, カーネル, キー)ごとに1回だけ呼ぶ。
    runs: dict[tuple[str, str, str], dict] = {}
    k_class = [c for c in ivreg2r_cases() if c.model in K_CLASS_MODELS]
    k_class_results: dict[Case, dict] = {}
    for dataset in dict.fromkeys(c.dataset for c in k_class):
        k_class_results |= _run_k_class(
            [c for c in k_class if c.dataset == dataset]
        )
    for case in ivreg2r_cases():
        bandwidth = resolved_bandwidth(
            case.bandwidth_key, frame(case.dataset).height
        )
        if case.model in K_CLASS_MODELS:
            result = k_class_results[case]
        else:
            key = (case.dataset, case.kernel, case.bandwidth_key)
            if key not in runs:
                runs[key] = _run(case.dataset, case.kernel, bandwidth)
            result = runs[key][case.model]
        (
            fixtures.setdefault(case.dataset, {})
            .setdefault(case.model, {})
            .setdefault(case.kernel, {})
        )[case.bandwidth_key] = {
            **result,
            "bandwidth": bandwidth,
        }

    fixtures["_meta"] = {
        "method": "iv_hac_kernel",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "ivreg2r (R)",
        "r_version": _r_output("getRversion()"),
        "ivreg2r_version": _r_output('packageVersion("ivreg2r")'),
        "note": (
            "IVのHAC（Parzen・QS）。2SLSは係数・標準誤差・共分散行列・Hansen J、"
            "2段階GMMは係数とHansen J（GMMの標準誤差等はmomentfitのフィクスチャ）、"
            "LIML・Fuller・k-classは係数・標準誤差・共分散行列・κ・過剰識別検定"
            "（kclass以外）。小標本補正なし。"
        ),
    }
    return group_by_dataset_source(fixtures, [])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_hac_kernel_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_hac_kernel_cov_crosscheck.json",
        cov_purpose=(
            "R ivreg2rによる、IVの2SLS・k-classのHAC（Parzen・QS）の係数の分散共分散行列。"
            "標準誤差のフィクスチャiv_hac_kernel_crosscheck.jsonと同じケース。"
        ),
    )
