"""OrderedLogit のクロスチェック（R `MASS::polr(method="logistic")` + `sandwich`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/ordered_logit_crosscheck.json`（統計量）を書く。係数の分散共分散行列は
同じ`build_fixtures()`から`generate_ordered_logit_cov_crosscheck_fixtures.py`が
`ordered_logit_cov_crosscheck.json`に書く。

**`cov_type="hc1"`・`"opg"`はここが主リファレンス**（statsmodels の`OrderedModel`は`HC1`の
小標本補正が無く、`opg`を持たない）。`classical`・`hc0`・`cluster`は主リファレンス
（`ordered_logit.json`）に対するクロスチェック。ケースは`_ordered_fixtures.py`のモジュール docstring。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_ordered_logit_crosscheck_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.common.cov_fixtures import strip_cov_params
from benchmark.nonlinear.fixtures._ordered_fixtures import build_polr_fixtures

LINK = "logit"


def build_fixtures() -> dict:
    return build_polr_fixtures(LINK)


if __name__ == "__main__":
    run_fixture_cli(
        lambda: strip_cov_params(build_fixtures()),
        BENCHMARKS_DIR / "ordered_logit_crosscheck.json",
        description=__doc__,
    )
