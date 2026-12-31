"""MultinomialLogitのクロスチェック（R `nnet::multinom` + `sandwich`）のフィクスチャを生成する。

`tests/fixtures/benchmarks/multinomial_logit_crosscheck.json`（統計量）を書く。ケースの
構成は`_multinomial_fixtures.py`で、主リファレンスと同じ。`cov_type`は`classical`・`opg`・
`hc0`・`hc1`・`cluster`で、`hc1`・`opg`はこのRの値が主リファレンス。

`many_regressors`は`marginaleffects`が1ケース約4分かかる（20変数のデルタ法を数値微分
するため）。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから
`multinomial_logit_cov_crosscheck.json`に書き出す。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.fixtures.generate_multinomial_logit_crosscheck_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common import (
    BENCHMARKS_DIR,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.nonlinear.constants import NON_CLUSTER_COV_TYPES
from benchmark.nonlinear.fixtures._multinomial_fixtures import (
    PREFIX,
    build_tree,
)
from benchmark.nonlinear.references.multinomial import (
    multinom_reference_settings,
    multinom_reference_versions,
    run_multinom_r,
)

_NOTE = (
    "multinom（BFGS）の点推定から、H⁻¹Σsᵢ（Hはnnetの解析的な観測情報行列、sᵢは"
    "estfun.multinomのスコア）のNewtonの仕上げをした。classicalはsolve(H)（vcov.multinom"
    "の擬似逆行列はlarge_meansでSEが壊れる）、hc0・hc1はsandwich(meat(adjust=FALSE/TRUE))、"
    "opgはvcovOPG、clusterはmeatCL(type='HC1', cadjust=TRUE)。z・p値・信頼区間は正規分布。"
    "AIC・BICはmultinomのlogLik、帰無対数尤度はmultinom(y ~ 1)。限界効果はmarginaleffects"
    "（overallはavg_slopes、mean・medianはslopes）をtype='probs'で呼び、切片があるときは"
    "列を平均0にずらしたモデルで評価した（0/1の列が離散差分にならず、平均の大きい列でも"
    "数値微分のSEがずれない）。scale_varianceはx1を1e6、x2を1e-3で割って戻したデータで"
    "推定し、係数・共分散・限界効果をdiag(1/s)で元の尺度に戻した。"
)


def build_fixtures() -> dict:
    def run(df, x_cols, cov_type, *, with_predict=False, **options):
        # Rのスクリプトは予測値を常に返し、`x_cols`はCSVの列から決まる。
        return run_multinom_r(df, cov_type, **options)

    fixtures = build_tree(run, NON_CLUSTER_COV_TYPES)
    fixtures["_meta"] = {
        "method": PREFIX,
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "r-nnet-multinom-sandwich (hc1, opg)",
        "role": (
            "crosscheck (classical, hc0, cluster, margeff); primary (hc1, opg)"
        ),
        **multinom_reference_versions(),
        "multinom_reference_settings": multinom_reference_settings(),
        "note": _NOTE,
    }
    return group_by_dataset_source(fixtures, ["alcohol"])


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "multinomial_logit_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "multinomial_logit_cov_crosscheck.json",
        cov_purpose=(
            "R nnet::multinom + sandwichによる、MultinomialLogitの係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャmultinomial_logit_crosscheck.jsonと同じケース。"
        ),
    )
