"""Windmeijer（2005）補正のクロスチェック用フィクスチャ
（tests/fixtures/benchmarks/iv_windmeijer_crosscheck.json）を生成するスクリプト。

静的な線形IVの2段階GMMにWindmeijer補正を出すパッケージは、linearmodels・statsmodels・momentfitに
無い。`plm::pgmm`（階差GMM）が補正の実装を持つので、その階差式の推定問題を`IV(estimator="gmm")`に
写して照合する（`benchmark/iv/references/run_pgmm.R`のヘッダコメントに、揃える設定と小標本補正の違い）。

## 対象範囲

- シナリオ（`WINDMEIJER_PANEL_SCENARIOS`）: 操作変数の数が違う2つの動的パネル（`baseline`・`short`）。
- 段階（`PGMM_MODELS`）: 1段階（`pgmm`の`onestep`。個体でクラスターしたロバストな分散）と、2段階
  （`twosteps`。Windmeijer補正済みの分散）。
- **比較する統計量**: 係数・標準誤差・分散共分散行列・nobs・全体のWald統計量・2段階のSargan統計量
  （本実装のHansen J）。z値・p値・信頼区間は、係数・標準誤差から作る派生値で`pgmm`のsummaryにも
  無い（正規分布）ので、フィクスチャには持たず、構造テストが標準誤差・正規分布の分位点との整合を確かめる。
- **対象外**: `robust`・`hac`の重み（`pgmm`はクラスターの重みだけ）。この2つはエンジンの単体テストの
  有限差分のオラクルだけが検証する（`docs/guide/verification-details.md`）。

入力データは`tests/fixtures/benchmarks/data/`に固定済みのCSV（`benchmark/iv/freeze.py`）。係数の分散共分散行列は、
同じ`build_fixtures()`のツリーから`iv_windmeijer_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_windmeijer_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime

from benchmark.common import BENCHMARKS_DIR, DATA_DIR, run_fixture_cli
from benchmark.iv.constants import PGMM_FORMULA, PGMM_MODELS
from benchmark.iv.datasets import WINDMEIJER_PANEL_SCENARIOS
from benchmark.iv.references.r import run_pgmm_r


def build_fixtures() -> dict:
    synthetic = {
        scenario: {
            step: run_pgmm_r(
                DATA_DIR / f"iv_windmeijer_panel_{scenario}.csv", model
            )
            for step, model in PGMM_MODELS.items()
        }
        for scenario in WINDMEIJER_PANEL_SCENARIOS
    }

    def r_expr(expr: str) -> str:
        return subprocess.run(
            ["Rscript", "-e", f"cat({expr})"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    return {
        "synthetic": synthetic,
        "_meta": {
            "method": "gmm",
            "primary_reference": "R plm::pgmm",
            "purpose": (
                "Windmeijer（2005）補正の独立実装（R: plm::pgmm、階差GMM）との"
                "クロスチェック用。係数・標準誤差・分散共分散行列・nobs・"
                "全体のWald統計量・Sargan統計量（本実装のHansen J）を含む。"
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "r_version": r_expr("as.character(getRversion())"),
            "plm_version": r_expr("as.character(packageVersion('plm'))"),
            "formula": PGMM_FORMULA,
            "pgmm_arguments": {
                "effect": "individual",
                "transformation": "d",
                "fsm": "I",
                "collapse": False,
                "robust_vcov": "vcovHC",
            },
            "note": (
                'pgmmの階差式を本実装のIVに写して比べる。fsm="I"で1段階目の重みを'
                '(Z\'Z)^-1にし、effect="individual"・transformation="d"。two_stepの分散は'
                "Windmeijer補正済み、one_stepは個体でクラスターしたロバストな分散。"
                "pgmmは小標本補正(G/(G-1))((n-1)/(n-k))を掛けないので、比較では本実装の"
                "分散をこの係数で割る。"
            ),
        },
    }


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_windmeijer_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_windmeijer_cov_crosscheck.json",
        cov_purpose=(
            "Windmeijer補正のクロスチェックの係数の分散共分散行列"
            "（plm::pgmmの`vcovHC`。2段階はWindmeijer補正済み）。"
        ),
    )
