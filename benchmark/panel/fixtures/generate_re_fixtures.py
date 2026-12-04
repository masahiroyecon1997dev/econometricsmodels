"""REのテストフィクスチャ（tests/fixtures/benchmarks/re.json）を生成する。

`benchmark/panel/references/linearmodels_ref.py`の`run_re()`（1回呼べば1ケース
分の結果を返す汎用アダプタ）を全シナリオ×全cov_typeの組み合わせで呼び出し、
結果を1つのJSONにまとめて書き出す。

このスクリプト自体は`benchmark/`側に置く（ベンチマーク生成ツールの一部）。
生成される`re.json`は`tests/fixtures/`に置く（テストが読むデータ）。両者を
分けている理由は`.claude/skills/reference-benchmark/SKILL.md`参照。

**RE専用の合成データセットは無い**: 入力データは`tests/fixtures/benchmarks/
data/`に固定済みのFEのCSV（`fe_{scenario}.csv`）をそのまま再利用する
（`benchmark/panel/references/linearmodels_ref.py`モジュールdoc「RE
（`run_re()`）固有の相違点」参照、ユーザー確認済み・2026-09-20）。Wooldridge
データ（wagepan）は`load_wooldridge.py`経由で都度ロードする。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`re_cov.json`に書き出す。
行列の出どころ: linearmodels `RandomEffects`の`res.cov`（切片`const`を含む。標準誤差の2乗が対角に並ぶ行列そのもの）。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import linearmodels

from benchmark.common import (
    BENCHMARKS_DIR,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_Y,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.fixtures.generate_fe_fixtures import SCENARIO_X_COLS
from benchmark.panel.re_cases import (
    REFERENCE_COV_TYPES,
    SCENARIOS,
    TIME_INVARIANT_SCENARIOS,
    WAGEPAN_DATASETS,
    WAGEPAN_REFERENCE_COV_TYPES,
    wagepan_dataset,
)
from benchmark.panel.re_time_invariant_cases import (
    SCENARIO_X_COLS as TIME_INVARIANT_X_COLS,
)
from benchmark.panel.references.linearmodels_ref import run_re


def _scenario_x_cols(scenario: str) -> list[str]:
    if scenario in TIME_INVARIANT_SCENARIOS:
        return TIME_INVARIANT_X_COLS[scenario]
    return SCENARIO_X_COLS.get(scenario, ["x1", "x2"])


def _run_wagepan(dataset: str, cov_type: str) -> dict:
    df, x_cols = wagepan_dataset(load_wooldridge("wagepan"), dataset)
    return run_re(
        dataset,
        x_cols,
        cov_type,
        entity_col=WAGEPAN_ENTITY,
        time_col=WAGEPAN_TIME,
        y_col=WAGEPAN_Y,
        df_override=df,
    )


def _run_re(scenario: str, cov_type: str) -> dict:
    # `time_col`は常に実在の"time"列を渡す（linearmodels呼び出し側の
    # MultiIndex構築専用、RE.fit()自体はtimeを使わない）。
    return run_re(
        scenario,
        _scenario_x_cols(scenario),
        cov_type,
        time_col="time",
        dataset_source="synthetic",
    )


def build_fixtures() -> dict:
    fixtures: dict = {}

    for scenario in SCENARIOS:
        fixtures[scenario] = {
            cov_type: _run_re(scenario, cov_type)
            for cov_type in REFERENCE_COV_TYPES
        }

    for dataset in WAGEPAN_DATASETS:
        fixtures[dataset] = {
            cov_type: _run_wagepan(dataset, cov_type)
            for cov_type in WAGEPAN_REFERENCE_COV_TYPES
        }

    fixtures["_meta"] = {
        "method": "re",
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_reference": "linearmodels",
        "linearmodels_version": linearmodels.__version__,
        "note": (
            "合成データはFE（tests/fixtures/benchmarks/data/fe_*.csv）と"
            "同じ固定済みCSVを再利用する（RE専用のデータセット生成・凍結コード"
            "は追加しない、ユーザー確認済み・2026-09-20。benchmark/linear系統で"
            'OLS/WLSがprefix"synthetic"を共有する前例と同型）。'
            "singleton_entity/singleton_time/unbalanced_two_way/"
            "zero_variance_regressorシナリオはここに含まない（いずれもFE同様"
            "ValidationErrorの発生確認のみ、テストコード側で対応）。"
            "hc2/hc3はlinearmodels.RandomEffectsが提供しないため対象外"
            "（generate_re_crosscheck_fixtures.pyのplmクロスチェックのみで"
            "検証する単一参照実装の例外）。cluster/dkは本実装の小標本補正が"
            "Stata・R型に変わりlinearmodelsと一致しないため同様にplmのみで"
            "検証する。aic/bicも同じ理由でlinearmodelsに"
            '無く、かつplmのmodel="random"もlogLik()未対応のため、REの'
            "aic/bic/log_likelihoodは独立検証していない（式自体の正しさは"
            "OLS本体のテストで別途担保、linearmodels_ref.pyモジュールdoc参照）。"
            "ハウスマン検定（hausman_statistic/hausman_p_value/hausman_df）は"
            "linearmodelsに専用実装が無いため本フィクスチャに含まない——"
            "plm::phtestのみを参照値とする例外として"
            "generate_re_crosscheck_fixtures.json側にのみ含める"
            "（panel-common.md5.3節）。v1のハウスマン検定ベンチマークは"
            "1-way（REOptions.dk_time未指定の内部FE呼び出し）に限定する"
            "（RE自身がv1でentity方向のみをサポートするため、`re-spec.md`5章。2-way内部"
            "FE呼び出しのクロスチェックは別issueで検討、ユーザー確認済み・"
            "2026-09-20）。"
            "wagepan（Wooldridge、N=545人×T=8年、1980-1987、バランスパネル）は"
            "FEと同じ変数選定理由（benchmark/common/constants.pyのWAGEPAN_X"
            "参照）。"
            "linearmodelsはfit(small_sample=True)で推定する（不均衡パネルの"
            "1-wayのSwamy-Aroraが本実装・plmのswarと同じトレース形になる。"
            "バランスパネルでは既定と同じ値）。不均衡パネル（unbalanced・"
            "time_invariant_unbalanced・time_invariant_multi_unbalanced・"
            "wagepan_unbalanced）のrsquared_betweenは、linearmodelsが個体を"
            "重み付けせず本実装（T_iで重み付け）と定義が違うため、テストで"
            "比べない。時間不変の列を含むシナリオ（zero_variance_regressor・"
            "time_invariant_unbalanced・time_invariant_multi_unbalanced・"
            "wagepan_time_invariant）もlinearmodels 7.1は時間不変の列を"
            "within回帰の自由度に数えず、本実装・plmと機械精度で一致する。"
            "f_statistic/f_p_valueはlinearmodelsのres.f_statistic_robust"
            "（cov_typeに連動するWald二次形式）。res.f_statistic（変換済みyの"
            "単純平均を基準にしたSST/SSR方式、cov_type非依存）は不均衡パネルで"
            "本実装と一致せず極端な不均衡では負値になるため使わない。"
        ),
    }
    return group_by_dataset_source(fixtures, WAGEPAN_DATASETS)


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "re_cov.json",
        cov_purpose=(
            "linearmodels主リファレンスによる、REの係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャre.jsonと同じケース。"
        ),
    )
