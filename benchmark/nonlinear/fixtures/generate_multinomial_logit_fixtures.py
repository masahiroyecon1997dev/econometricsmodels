"""MultinomialLogitの主リファレンス（statsmodels `MNLogit`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/multinomial_logit.json`（統計量）を書く。ケースの構成は
`_multinomial_fixtures.py`、参照実装の扱いは
`benchmark/nonlinear/references/multinomial.py`のモジュール docstring。`hc1`・`opg`は
`generate_multinomial_logit_crosscheck_fixtures.py`（R）が主リファレンス。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`multinomial_logit_cov.json`に
書き出す（statsmodelsの`cov_params()`）。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_multinomial_logit_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import statsmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.constants import MULTINOMIAL_STATSMODELS_COV_TYPES
from benchmark.nonlinear.fixtures._multinomial_fixtures import (
    PREFIX,
    build_tree,
)
from benchmark.nonlinear.references.multinomial import (
    run_statsmodels_multinomial,
)

_NOTE = (
    "newtonの収束判定はtol=1e-12。パラメータの名前は'<コード>:<列>'（基準以外のコードの昇順が"
    "外側）、限界効果は'<列>[<コード>]'（基準を含む）。llnullはstatsmodelsの数値最適化の値"
    "ではなく閉形式Σ n_j ln(n_j/n)で、lr_statistic・lr_p_value・pseudo_r_squaredもそこから"
    "作った。限界効果はget_margeff(method='dydx')の効果と標準誤差で、z・p値・信頼区間は"
    "正規分布で作った。base_categoryは、そのコードが最小になるようにyを振り直して推定した。"
    "cov_typeはclassical・hc0・cluster（hc1・opgはmultinomial_logit_crosscheck.jsonの"
    "Rが主リファレンス）。clusterはbaselineの均等20群・不均衡30群・境界G=q+1=10群と、"
    "alcohol（年齢で35群。個体や州の列が無いための疑似的なグループ）。"
    "perfect_multicollinearity・complete_separation・quasi_complete_separationは含まない"
    "（ComputationErrorの確認だけをテスト側で行う）。"
)


def build_fixtures() -> dict:
    def run(df, x_cols, cov_type, *, x_scales=None, **options):
        # statsmodelsの`newton`は、尺度の悪い列でも凍結CSVのまま推定できる。
        return run_statsmodels_multinomial(df, x_cols, cov_type, **options)

    fixtures = build_tree(run, MULTINOMIAL_STATSMODELS_COV_TYPES)
    fixtures["_meta"] = {
        "method": PREFIX,
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "statsmodels MNLogit (method='newton')",
        "statsmodels_version": statsmodels.__version__,
        "note": _NOTE,
    }
    return group_by_dataset_source(fixtures, ["alcohol"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "multinomial_logit.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "multinomial_logit_cov.json",
        cov_purpose=(
            "statsmodels主リファレンスによる、MultinomialLogitの係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャmultinomial_logit.jsonと同じケース。"
        ),
    )
