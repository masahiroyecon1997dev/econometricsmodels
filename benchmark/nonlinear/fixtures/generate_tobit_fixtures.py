"""Tobit の主リファレンス用フィクスチャ（tests/fixtures/benchmarks/tobit.json）を
生成するスクリプト。

主リファレンスは R `AER::tobit`（`survival::survreg` エンジン、
`docs/spec/nonlinear-common.md` 8章）。交差検証（`censReg`）は
`generate_tobit_crosscheck_fixtures.py` が担う。両者は生成ロジックを共有する
（`_tobit_fixtures.build`）——`run_tobit_crosscheck.R` の `engine` 引数を
切り替えるだけの違いしかないため。

入力データは `tests/fixtures/benchmarks/data/` に固定済みの tobit_*.csv と
tobit_censoring_bounds.json を読む（`benchmark/nonlinear/freeze.py` 参照）。
Wooldridge mroz（hours、生スケール）は `load_wooldridge` 経由で都度ロードする。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`tobit_cov.json`に書き出す。
行列の出どころ: `(β, log σ)`の行列をヤコビアン`diag(1,…,1,σ)`で`(β, σ)`空間へ変換したもの（標準誤差の計算に使った行列そのもの）。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_tobit_fixtures
"""

from __future__ import annotations

from benchmark.common import BENCHMARKS_DIR, run_fixture_cli
from benchmark.nonlinear.fixtures._tobit_fixtures import build


def build_fixtures() -> dict:
    return build(engine="survreg")


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "tobit.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "tobit_cov.json",
        cov_purpose=(
            "R AER::tobit（survreg）による、Tobitの係数の分散共分散行列（cov_typeごと、末尾にsigmaを含む）。標準誤差のフィクスチャtobit.jsonと同じケース。"
        ),
    )
