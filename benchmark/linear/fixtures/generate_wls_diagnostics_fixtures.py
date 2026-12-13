"""WLSの事後診断の主リファレンス（statsmodels）のフィクスチャ
（tests/fixtures/benchmarks/wls_diagnostics.json）を生成する。

`WLSResults`の事後診断（White・Breusch-Pagan・Jarque-Bera・RESET・Durbin-Watson。
Breusch-GodfreyはRのクロスチェックだけ）を、重み付き残差`sqrt(w) * u`
（statsmodelsの`WLS.wresid`）で計算する。ケース定義は`benchmark/linear/constants.py`の
`WLS_DIAGNOSTIC_*`。計算は`benchmark/linear/references/statsmodels_wls_diagnostics_ref.py`。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_wls_diagnostics_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import statsmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    load_frozen_dataset,
    run_fixture_cli,
)
from benchmark.linear.constants import (
    WHITE_NEAR_DEPENDENT_TERMS,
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
from benchmark.linear.references.statsmodels_wls_diagnostics_ref import (
    run_wls_diagnostics,
)


def build_fixtures() -> dict:
    fixtures: dict = {"synthetic": {}, "wooldridge": {}}

    for scenario in WLS_DIAGNOSTIC_SYNTHETIC_SCENARIOS:
        df, _ = load_frozen_dataset("synthetic", scenario)
        x_cols = [c for c in df.columns if c not in ("y", "weight")]
        extra = {
            "bp_variable_sets": wls_diagnostic_bp_variable_sets(x_cols),
            "extra_reset_powers": WLS_DIAGNOSTIC_RESET_EXTRA_POWERS,
        }
        df = with_wls_diagnostic_extra_column(df)
        fixtures["synthetic"][scenario] = run_wls_diagnostics(
            df, "y", x_cols, "weight", **extra
        )
        if scenario in WLS_DIAGNOSTIC_NO_INTERCEPT_SCENARIOS:
            fixtures["synthetic"][
                f"{scenario}{WLS_DIAGNOSTIC_NO_INTERCEPT_SUFFIX}"
            ] = run_wls_diagnostics(
                df, "y", x_cols, "weight", include_intercept=False, **extra
            )

    for case, (dataset, formula) in WLS_DIAGNOSTIC_WOOLDRIDGE_CASES.items():
        df = wls_diagnostic_wooldridge_frame(dataset)
        lhs, rhs = formula.split("~")
        x_cols = [t.strip() for t in rhs.split("+")]
        fixtures["wooldridge"][case] = run_wls_diagnostics(
            df,
            lhs.strip(),
            x_cols,
            "weight",
            bp_variable_sets=WLS_DIAGNOSTIC_WOOLDRIDGE_BP_VARIABLE_SETS,
            extra_reset_powers=[(2, 3, 4)],
            white_drop_terms=WHITE_NEAR_DEPENDENT_TERMS.get(case),
        )

    fixtures["_meta"] = {
        "method": "wls_diagnostics",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels",
        "statsmodels_version": statsmodels.__version__,
        "note": (
            "重み付き残差sqrt(w)*u（WLS.wresid）で検定する。White・Breusch-Paganの"
            "補助回帰の説明変数は元の列と定数（重みを掛けない）。RESETは変換後データ"
            "（wendog・wexog）へのOLSにlinear_resetを当てる。Durbin-Watsonは統計量のみ"
            "（p値はRのクロスチェック）。Breusch-Godfreyはstatsmodelsが定数列を持たない"
            "モデルの補助回帰に定数を足し、WLSの変換後のモデル（切片列がsqrt(w)）では"
            "定義が合わないため対象外（Rのクロスチェックのみ）。既定以外のオプション（合成データのみ）: "
            "breusch_pagan_variables（補助回帰の説明変数を、モデルに無い列だけ・モデルの列との組合せ・"
            "全説明変数の並べ替えにしたもの。重みを掛けない）、reset_extra_powers（冪(2,)・(2,4)・(2,3,4)。"
            "実データは(2,3,4)のみ）。401ksubs_polynomialは補助回帰のinc^2がincsqとほぼ"
            "従属になるケースで、het_whiteはこの項を残す（Rのlmは除く）ため、除いた補助回帰を"
            "statsmodelsのOLSで当てて照合する（white_drop_terms）。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "wls_diagnostics.json",
        description=__doc__,
    )
