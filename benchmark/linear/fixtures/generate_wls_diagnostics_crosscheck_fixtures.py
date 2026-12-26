"""WLSの事後診断のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
wls_diagnostics_crosscheck.json）を生成する。

独立実装はR（`lmtest`・`tseries`、`benchmark/linear/references/run_wls_diagnostics_crosscheck.R`）。
主リファレンスのstatsmodels（`generate_wls_diagnostics_fixtures.py`）と同じケース定義
（`benchmark/linear/constants.py`の`WLS_DIAGNOSTIC_*`）を使い、statsmodelsが対象外の
Breusch-Godfreyと、Durbin-Watsonのp値を加える。

Rの`lmtest`の検定を重み付きの`lm(weights = )`に直接当てた値は使わない（検定ごとに重みの扱いが
異なり、重み付き残差での検定と別物になる）。Rスクリプトは、`weighted.residuals()`と
`model.matrix()`から作った`sqrt(w)`倍の変換後データ（重みなしの`lm`）に各検定を当てる。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_wls_diagnostics_crosscheck_fixtures
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common import (
    BENCHMARKS_DIR,
    load_frozen_dataset,
    run_fixture_cli,
)
from benchmark.linear.constants import (
    WLS_DIAGNOSTIC_DW_EXACT_MAX_N,
    WLS_DIAGNOSTIC_NLAGS,
    WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS,
    WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX,
    WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
    WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS,
    WLS_DIAGNOSTIC_WOOLDRIDGE_CASES,
    wls_diagnostic_bp_variable_sets,
)
from benchmark.linear.datasets import (
    with_wls_diagnostic_extra_column,
    wls_diagnostic_wooldridge_frame,
)
from benchmark.linear.fixtures.generate_ols_white_crosscheck_fixtures import (
    aux_rhs,
)

R_SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "references"
    / "run_wls_diagnostics_crosscheck.R"
)

# RESETで足す当てはめ値の冪（Rの`resettest`の既定と同じ）。
RESET_POWERS = "2,3"


def _run_r(
    csv_path: Path,
    formula: str,
    x_cols: list[str],
    n_obs: int,
    weight_col: str = "weight",
    bp_variable_sets: dict[str, list[str]] | None = None,
    extra_reset_powers: list[tuple[int, ...]] | None = None,
) -> dict:
    """Rスクリプトを実行する。`bp_variable_sets`・`extra_reset_powers`を渡すと、既定以外のオプション
    （BPの`variables`・RESETの別の冪）の値も出す。"""
    nlags = ",".join(str(m) for m in WLS_DIAGNOSTIC_NLAGS)
    extra_args = [
        "|".join(
            f"{name}={' + '.join(cols)}"
            for name, cols in (bp_variable_sets or {}).items()
        ),
        ";".join(",".join(map(str, p)) for p in extra_reset_powers or []),
    ]
    proc = subprocess.run(
        [
            "Rscript",
            str(R_SCRIPT),
            str(csv_path),
            formula,
            weight_col,
            " + ".join(x_cols),
            aux_rhs(x_cols),
            nlags,
            RESET_POWERS,
            "TRUE" if n_obs <= WLS_DIAGNOSTIC_DW_EXACT_MAX_N else "FALSE",
            *extra_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout)
    for name, cols in (bp_variable_sets or {}).items():
        result["breusch_pagan_variables"][name]["columns"] = list(cols)
    return result


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        for scenario in WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS:
            df, _ = load_frozen_dataset("synthetic", scenario)
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            csv_path = tmpdir / f"{scenario}.csv"
            with_wls_diagnostic_extra_column(df).write_csv(csv_path)
            formula = "y ~ " + " + ".join(x_cols)
            extra = {
                "bp_variable_sets": wls_diagnostic_bp_variable_sets(x_cols),
                "extra_reset_powers": WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
            }
            fixtures["synthetic"][scenario] = _run_r(
                csv_path, formula, x_cols, df.height, **extra
            )
            if scenario in WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS:
                fixtures["synthetic"][
                    f"{scenario}{WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX}"
                ] = _run_r(
                    csv_path,
                    f"{formula} - 1",
                    x_cols,
                    df.height,
                    **extra,
                )

        for case, (
            dataset,
            formula,
        ) in WLS_DIAGNOSTIC_WOOLDRIDGE_CASES.items():
            df = wls_diagnostic_wooldridge_frame(dataset)
            csv_path = tmpdir / f"{case}.csv"
            df.write_csv(csv_path)
            x_cols = [t.strip() for t in formula.split("~")[1].split("+")]
            fixtures["wooldridge"][case] = _run_r(
                csv_path,
                formula,
                x_cols,
                df.height,
                bp_variable_sets=WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS,
                extra_reset_powers=[(2, 3, 4)],
            )

    meta = fixtures["synthetic"]["baseline"]["_meta"]
    fixtures["_meta"] = {
        "method": "wls_diagnostics_crosscheck",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": meta["reference"],
        # 全ケースで同じRの環境で実行するため、代表として1ケース分の版情報を持つ。
        "r_version": meta["r_version"],
        "lmtest_version": meta["lmtest_version"],
        "tseries_version": meta["tseries_version"],
        "jsonlite_version": meta["jsonlite_version"],
        "dw_exact_max_n": WLS_DIAGNOSTIC_DW_EXACT_MAX_N,
        "note": (
            "重みつきlmに検定を直接当てた値は使わない（bptestは重みを独自に扱い、bgtestは"
            "重みを無視し、dwtestは拒否し、resettestは変換後のモデルと値が異なる）。"
            "weighted.residuals()とmodel.matrix()から作ったsqrt(w)倍の変換後データ（切片は"
            "sqrt(w)の列）の重みなしlmに、各検定を当てる。White・Breusch-Paganの補助回帰の"
            "説明変数は元の列と定数。Durbin-Watsonの厳密なp値はnがdw_exact_max_nを超える"
            "ケースでは計算しない。401ksubs_polynomialは補助回帰のinc^2がincsqとほぼ従属"
            "になり、Rのlmが許容誤差1e-7でエイリアスにする。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "wls_diagnostics_crosscheck.json",
        description=__doc__,
    )
