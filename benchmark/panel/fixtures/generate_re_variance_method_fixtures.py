"""REの分散成分の推定法`variance_method`（Wallace-Hussain・Amemiya）のplmクロスチェック用
フィクスチャ（tests/fixtures/benchmarks/re_variance_method.json）を生成するスクリプト。

## 参照実装が`plm`だけの理由（単一参照実装の例外）

`linearmodels.RandomEffects`はSwamy-Aroraしか持たず、Wallace-Hussain・Amemiyaを計算する
Python・R実装は`plm`（`random.method = "walhus"`・`"amemiya"`）しか無い。値は
`plm::plm(model = "random", effect = "individual" | "twoways", random.method = ...)`と
`ercomp`の分散成分で、係数・標準誤差・t・p値・信頼区間・F統計量・ハウスマン検定は既存の
plmスクリプト（1-wayは`run_plm_benchmark.R`・`run_plm_hausman_tilde_benchmark.R`、
2-wayは`run_plm_re_two_way_benchmark.R`）に環境変数`PLM_RANDOM_METHOD`で推定法を渡して得る。
Swamy-Aroraは、不均衡の1-way（`linearmodels`は不均衡パネルでσ_u²の式が違い、plmが主参照）と
相関ランダム効果のケースだけ含める（他の入力は`re_time_invariant.json`・`re_two_way.json`が持つ）。

## 推定法ごとの入力の制約（plmの挙動）

- Wallace-Hussainはどの入力でも推定できる。
- Amemiyaはwithin変動の無い列（時間不変の列。2-wayでは個体間・時点間でのみ変わる列も）があると、
  不均衡パネルではplmが推定を拒否し、全列がそうなら`empty model`で失敗する。本実装は
  バランスパネルを含めて`ValidationError`で拒否する（`re-spec.md`3.1.2節）。そのためAmemiyaは
  within変動のある列だけの入力を持ち、拒否される入力はフィクスチャに含めない（テスト側が
  例外を確かめる）。
- バランス（1-wayは全個体の観測数が等しい、2-wayは常に）は閉形式、不均衡の1-wayはトレース項の式
  （plmは`dfcor = 3`固定）。

## シナリオ

`re_variance_method_cases.py`の`ONE_WAY_CASES`・`TWO_WAY_CASES`参照。`full`のケースは全`cov_type`（classical・hc1〜hc3・
cluster・dk）、それ以外はclassicalとclusterだけを持つ（手計算との照合は全ケース×全`cov_type`で、
フィクスチャの`cov_type`に依らない）。dkのバンド幅は本実装の既定式で求めた値を`maxlag`に渡す。

- 個体効果なし・時点効果なしのDGP（`re_no_entity_effect`・`re_no_time_effect`）は、推定した
  `σ_u²`・`σ_λ²`が負になり0に切り上げられる入力（θ=0、GLSがプールドOLSに退化）。
- `ow_equal_counts_shifted_time`は全個体の観測数が同じで時点がずれたパネル。plmは時点集合も
  同じことを要求してトレース形を使うため、Wallace-Hussain・Amemiyaは本実装（閉形式）と値が
  異なる。plmとの一致は比べず（`Case.differs_from_plm`）、差そのものをテストが固定する。
  Swamy-Arora（`ow_equal_counts_shifted_time_swamy_arora`）はトレース形と閉形式が一致するので
  plmと比べる。
- 不均衡の1-wayのケースは`swamy_arora`も持ち、plmの`swar`（`dfcor = 3`のトレース形）と比べる。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`re_variance_method_cov.json`に書き出す。
行列の出どころ: plmの共分散行列（標準誤差の計算に使った行列そのもの。推定法〔Swamy-Arora・Wallace-Hussain・Amemiya・Nerlove・与えた分散成分〕ごと）。

使用例（リポジトリルートから）:
    python -m benchmark.panel.fixtures.generate_re_variance_method_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    DATA_DIR,
    WAGEPAN_TIME,
    WAGEPAN_TREND,
    build_formula,
    group_by_dataset_source,
    run_fixture_cli,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.panel.constants import (
    HAUSMAN_KEY,
)
from benchmark.panel.re_variance_method_cases import (
    CASES,
    WAGEPAN_CSV,
    Case,
    with_mean_columns,
)
from benchmark.panel.references.r import (
    default_dk_bandwidth,
    run_re_hausman_tilde_plm_r,
    run_re_plm_r,
    run_re_two_way_plm_r,
)

# `variance_method`の値 -> plmの`random.method`。`swamy_arora`は、不均衡の1-wayのケース（plmの
# `swar`のトレース形と比べる）と、バランスパネルの相関ランダム効果（Mundlak型）のケースが持つ
# （Swamy-Aroraのバランスパネルの他の入力は`re_time_invariant.json`・`re_two_way.json`の担当）。
PLM_RANDOM_METHOD = {
    "swamy_arora": "swar",
    "wallace_hussain": "walhus",
    "amemiya": "amemiya",
}


def _formula(case: Case) -> str:
    return build_formula(case.y_col, list(case.x))


def _csv_path(case: Case, tmp: Path) -> Path:
    if case.csv == WAGEPAN_CSV:
        frame = load_wooldridge("wagepan").with_columns(
            pl.col(WAGEPAN_TIME).alias(WAGEPAN_TREND)
        )
    else:
        if not (case.means or case.time_means or case.near_means):
            return DATA_DIR / f"{case.csv}.csv"
        frame = pl.read_csv(DATA_DIR / f"{case.csv}.csv")
    path = tmp / f"{case.name}.csv"
    with_mean_columns(frame, case).write_csv(path)
    return path


def _run_one_way(case: Case, csv_path: Path, method: str) -> dict:
    formula = _formula(case)
    bandwidth = default_dk_bandwidth(csv_path, case.time_col)
    random_method = PLM_RANDOM_METHOD[method]
    entry: dict = {}
    for cov_type in case.cov_types:
        maxlag = bandwidth if cov_type == "dk" else None
        entry[cov_type] = run_re_plm_r(
            csv_path,
            formula,
            cov_type,
            entity_col=case.entity_col,
            time_col=case.time_col,
            maxlag=maxlag,
            random_method=random_method,
        )
    if not case.hausman:
        return entry
    entry[HAUSMAN_KEY] = {
        cov_type: run_re_hausman_tilde_plm_r(
            csv_path,
            formula,
            cov_type,
            entity_col=case.entity_col,
            time_col=case.time_col,
            maxlag=bandwidth if cov_type == "dk" else None,
            random_method=random_method,
        )
        for cov_type in case.cov_types
    }
    return entry


def _run_two_way(case: Case, csv_path: Path, method: str) -> dict:
    formula = _formula(case)
    bandwidth = default_dk_bandwidth(csv_path, case.time_col)
    return {
        cov_type: run_re_two_way_plm_r(
            csv_path,
            formula,
            cov_type,
            entity_col=case.entity_col,
            time_col=case.time_col,
            maxlag=bandwidth if cov_type == "dk" else None,
            random_method=PLM_RANDOM_METHOD[method],
        )
        for cov_type in case.cov_types
    }


def _drop_cov_params(entry: dict) -> None:
    """plmの行列を落とす（plmと値が異なるケース）。

    plmの行列は分散成分にトレース形を使うため、本実装の閉形式の行列と異なって当然で、
    リファレンスにならない。手計算で比べても、計算方法が本実装と同じでは独立なリファレンスに
    ならないので、行列は比べない（`tests/support/common/_fixture_cov.py`の`NO_COV_LEAVES`に
    理由つきで登録している）。
    """
    for per_method in entry.values():
        for cov_entry in per_method.values():
            if isinstance(cov_entry, dict):
                cov_entry.pop("cov_params", None)


def build_fixtures() -> dict:
    fixtures: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            csv_path = _csv_path(case, Path(tmp))
            run = _run_two_way if case.two_way else _run_one_way
            fixtures[case.name] = {
                method: run(case, csv_path, method) for method in case.methods
            }
            if case.differs_from_plm:
                _drop_cov_params(fixtures[case.name])

    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    plm_version = subprocess.run(
        ["Rscript", "-e", 'cat(as.character(packageVersion("plm")))'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    fixtures["_meta"] = {
        "method": "re_variance_method",
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": "plm (R)",
        "r_version": r_version,
        "plm_version": plm_version,
        "plm_call": (
            "plm(formula, data, model='random', effect='individual' | 'twoways', "
            "random.method='swar' | 'walhus' | 'amemiya')"
        ),
        "r_scripts": [
            "benchmark/panel/run_plm_benchmark.R",
            "benchmark/panel/run_plm_hausman_tilde_benchmark.R",
            "benchmark/panel/references/run_plm_re_two_way_benchmark.R",
        ],
        "note": (
            "variance_method（Wallace-Hussain・Amemiya。不均衡の1-wayとバランスの相関ランダム効果の"
            "ケースはSwamy-Aroraも）の単一リファレンスplm。"
            "分散成分はercompの値、係数・標準誤差・F統計量はplmの値、t値・p値・信頼区間は"
            "run_plm_benchmark.R・run_plm_re_two_way_benchmark.Rと同じ規約（t分布）で"
            "計算し直した値、ハウスマン検定はphtest(method='aux')の補助回帰を再現して"
            "係数を名前で選んだ値。バランスパネルは閉形式（dfcor=1）、不均衡の1-wayは"
            "トレース項の式（dfcor=3）。Amemiyaはwithin変動の無い列を含む入力を持たない"
            "（本実装は拒否する）。相関ランダム効果（Mundlak型。説明変数に個体平均`<列>_bar`・時点平均"
            "`<列>_tbar`・個体平均に近い列`<列>_near`を加える）のケースでは、plmの`lm`が別名として"
            "落とした補助回帰の係数を除いて、残った`X̃`だけを名前で選んで検定した値"
            "（phtest(method='aux')は係数を位置で選ぶため参照にできない）。"
            "dkのバンド幅は本実装の既定式をmaxlagに渡している。"
            "wagepanはyear列の複製yrを時点トレンドに使う（時点列そのものは説明変数にできない）。"
        ),
    }
    return group_by_dataset_source(
        fixtures,
        [c.name for c in CASES if c.csv == WAGEPAN_CSV],
    )


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "re_variance_method.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "re_variance_method_cov.json",
        cov_purpose=(
            "R plmによる、分散成分の推定法別のREの係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャre_variance_method.jsonと同じケース。"
        ),
    )
