"""OrderedProbit の主リファレンス（statsmodels `OrderedModel`、`distr="probit"`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_probit.json`（統計量）を書く。係数の分散共分散行列は
同じ`build_fixtures()`から`generate_ordered_probit_cov_fixtures.py`が`ordered_probit_cov.json`に書く。
ケース・変換・`cov_type`の分担は`_ordered_fixtures.py`のモジュール docstring。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_probit_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.common.cov_fixtures import strip_cov_params
from benchmark.nonlinear.fixtures._ordered_fixtures import (
    build_statsmodels_fixtures,
)

LINK = "probit"


def build_fixtures() -> dict:
    return build_statsmodels_fixtures(LINK)


if __name__ == "__main__":
    run_fixture_cli(
        lambda: strip_cov_params(build_fixtures()),
        BENCHMARKS_DIR / "ordered_probit.json",
        description=__doc__,
    )
