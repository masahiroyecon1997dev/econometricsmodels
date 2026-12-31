"""OrderedProbit の主リファレンス（statsmodels `OrderedModel`、`distr="probit"`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_probit.json`（統計量）を書く。
ケース・変換・`cov_type`の分担は`_ordered_fixtures.py`のモジュール docstring。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`ordered_probit_cov.json`に書き出す。
行列は statsmodels の`cov_params()`（`log`増分の尺度）を
ヤコビアンで直接の`τ`の尺度に変換したもの。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_probit_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.nonlinear.fixtures._ordered_fixtures import (
    build_statsmodels_fixtures,
)

LINK = "probit"


def build_fixtures() -> dict:
    return build_statsmodels_fixtures(LINK)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ordered_probit.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "ordered_probit_cov.json",
        cov_purpose=(
            "statsmodels主リファレンスによる、OrderedProbitの係数・閾値の分散共分散行列（cov_typeごと、直接のτの尺度）。標準誤差のフィクスチャordered_probit.jsonと同じケース。"
        ),
    )
