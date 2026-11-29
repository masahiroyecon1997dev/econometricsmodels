"""OrderedProbit（クロスチェック: R `MASS::polr` + `sandwich`）の係数の分散共分散行列の
フィクスチャ（tests/fixtures/benchmarks/ordered_probit_cov_crosscheck.json）を生成する。

統計量のフィクスチャ（`ordered_probit_crosscheck.json`）と同じ`build_fixtures()`のツリーから、
各ケースの`cov_params`だけを取り出して書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_probit_cov_crosscheck_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR
from benchmark.common.cov_fixtures import run_cov_fixture_cli
from benchmark.nonlinear.fixtures.generate_ordered_probit_crosscheck_fixtures import (
    build_fixtures,
)

if __name__ == "__main__":
    run_cov_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ordered_probit_cov_crosscheck.json",
        source_fixture="ordered_probit_crosscheck.json",
        purpose=(
            "R（MASS::polr + sandwich）による、OrderedProbitの係数・閾値の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャordered_probit_crosscheck.jsonと同じケース。"
        ),
        description=__doc__,
    )
