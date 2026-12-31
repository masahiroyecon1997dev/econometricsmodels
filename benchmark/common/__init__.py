"""系統（linear/nonlinear/iv）をまたいで使う共通ヘルパー。

関心事ごとにサブモジュールへ分割した。利用側が
`from benchmark.common import DATA_DIR` のように書けるよう、公開 API をここで
re-export する（サブモジュール構成が変わっても利用側の import は変わらない）。

- `datasets_io`: `DATA_DIR` / `load_frozen_dataset` / `freeze_scenarios` /
  `run_freeze_cli`（固定CSV/JSONの読み書き・凍結CLI）。
- `dgp`: `balanced_cluster_groups` / `imbalanced_cluster_groups` / `linear_predictor` /
  `correlated_design_matrix` / `apply_perfect_multicollinearity` /
  `hac_auto_lag` / `validate_choice` / `preview_dataset`（DGPまわり）。
- `dgp_constants`: 誤差項・スケール倍率の数値定数（直接 import する）。
- `reference.extract`: `extract_params_std_errors`（fit結果からの統計量抽出）。
- `load_wooldridge`: Wooldridgeデータローダ（直接 import する）。
"""

from __future__ import annotations

from benchmark.common.constants import (
    ALCOHOL_CLUSTER,
    ALCOHOL_X,
    APPLE_CLUSTER,
    APPLE_FORMULA,
    APPLE_X,
    BEAUTY_X,
    HAPPINESS_CLUSTER,
    HAPPINESS_X,
    MROZ_FORMULA,
    MROZ_X,
    SYNTHETIC_FORMULA,
    TOBIT_MROZ_FORMULA,
    WAGEPAN_ENTITY,
    WAGEPAN_TIME,
    WAGEPAN_TREND,
    WAGEPAN_X,
    WAGEPAN_Y,
    WEIGHT_COLUMN_NAME,
    build_formula,
)
from benchmark.common.datasets_io import (
    BENCHMARKS_DIR,
    DATA_DIR,
    freeze_scenarios,
    load_frozen_dataset,
    run_freeze_cli,
)
from benchmark.common.dgp import (
    apply_perfect_multicollinearity,
    balanced_cluster_groups,
    correlated_design_matrix,
    hac_auto_lag,
    imbalanced_cluster_groups,
    linear_predictor,
    preview_dataset,
    three_group_labels,
    two_group_labels,
    validate_choice,
)
from benchmark.common.driver import group_by_dataset_source, run_fixture_cli
from benchmark.common.reference.extract import extract_params_std_errors

__all__ = [
    "ALCOHOL_CLUSTER",
    "ALCOHOL_X",
    "APPLE_CLUSTER",
    "APPLE_FORMULA",
    "APPLE_X",
    "BEAUTY_X",
    "BENCHMARKS_DIR",
    "DATA_DIR",
    "HAPPINESS_CLUSTER",
    "HAPPINESS_X",
    "MROZ_FORMULA",
    "MROZ_X",
    "SYNTHETIC_FORMULA",
    "TOBIT_MROZ_FORMULA",
    "WAGEPAN_ENTITY",
    "WAGEPAN_TIME",
    "WAGEPAN_TREND",
    "WAGEPAN_X",
    "WAGEPAN_Y",
    "WEIGHT_COLUMN_NAME",
    "apply_perfect_multicollinearity",
    "balanced_cluster_groups",
    "build_formula",
    "correlated_design_matrix",
    "extract_params_std_errors",
    "freeze_scenarios",
    "group_by_dataset_source",
    "hac_auto_lag",
    "imbalanced_cluster_groups",
    "linear_predictor",
    "load_frozen_dataset",
    "preview_dataset",
    "run_fixture_cli",
    "run_freeze_cli",
    "three_group_labels",
    "two_group_labels",
    "validate_choice",
]
