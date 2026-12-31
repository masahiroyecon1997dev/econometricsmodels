"""OrderedProbit のクロスチェック（R `MASS::polr(method="probit")` + `sandwich`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_probit_crosscheck.json`（統計量）を書く。

**`cov_type="hc1"`・`"opg"`はここが主リファレンス**（statsmodels の`OrderedModel`は`HC1`の
小標本補正が無く、`opg`を持たない）。`classical`・`hc0`・`cluster`は主リファレンス
（`ordered_probit.json`）に対するクロスチェック。ケースは`_ordered_fixtures.py`のモジュール docstring。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`ordered_probit_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_probit_crosscheck_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.nonlinear.fixtures._ordered_fixtures import build_polr_fixtures

LINK = "probit"


def build_fixtures() -> dict:
    return build_polr_fixtures(LINK)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ordered_probit_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "ordered_probit_cov_crosscheck.json",
        cov_purpose=(
            "R（MASS::polr + sandwich）による、OrderedProbitの係数・閾値の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャordered_probit_crosscheck.jsonと同じケース。"
        ),
    )
