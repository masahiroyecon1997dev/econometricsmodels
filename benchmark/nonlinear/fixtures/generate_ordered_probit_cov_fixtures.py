"""OrderedProbit（主リファレンス: statsmodels）の係数の分散共分散行列のフィクスチャ
（tests/fixtures/benchmarks/ordered_probit_cov.json）を生成する。

統計量のフィクスチャ（`ordered_probit.json`）と同じ`build_fixtures()`のツリーから、各ケースの
`cov_params`だけを取り出して書き出す。行列は statsmodels の`cov_params()`（`log`増分の尺度）を
ヤコビアンで直接の`τ`の尺度に変換したもの。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_probit_cov_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR
from benchmark.common.cov_fixtures import run_cov_fixture_cli
from benchmark.nonlinear.fixtures.generate_ordered_probit_fixtures import (
    build_fixtures,
)

if __name__ == "__main__":
    run_cov_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "ordered_probit_cov.json",
        source_fixture="ordered_probit.json",
        purpose=(
            "statsmodels主リファレンスによる、OrderedProbitの係数・閾値の分散共分散行列（cov_typeごと、直接のτの尺度）。標準誤差のフィクスチャordered_probit.jsonと同じケース。"
        ),
        description=__doc__,
    )
