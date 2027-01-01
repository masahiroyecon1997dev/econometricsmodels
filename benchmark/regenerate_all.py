"""ベンチマークの合成データCSV＋全フィクスチャJSONを一括再生成する開発用スクリプト。

合成データセットのシナリオを追加・変更した場合、対応する凍結CSV
（`tests/fixtures/benchmarks/data/`）と、それを読む全フィクスチャJSON
（`tests/fixtures/benchmarks/*.json`）の両方を更新する必要がある。片方だけ
更新するとテストが期待値と食い違う。このスクリプトはその一括再生成を行う。

通常運用では呼ばれない（フィクスチャは手動更新が前提、`benchmark-fixtures.md`
「ベンチマーク値のフィクスチャ化」）。シナリオ追加・リファレンス実装の
バージョン更新など、意図的に再生成するときだけ実行する。

- `--datasets-only`: 凍結CSVのみ（`Rscript` 不要）
- `--fixtures-only`: フィクスチャJSONのみ（既存の凍結CSVを読む）
- 既定: 両方（CSV → JSON の順。JSONはCSVを読むため）
- `--jobs N`: 生成スクリプトを同時にN本実行する（既定はコア数と8の小さい方。順に実行するには1）
- `--only PATTERN`: 名前が合う生成スクリプトだけを実行する（複数指定できる）。名前は
  `generate_<名前>_fixtures.py`の`<名前>`で、`<系統>.<名前>`でも指定できる。`*`が使える。
  指定した場合、凍結CSVは作り直さない

生成スクリプトは互いに独立（他のフィクスチャJSONを読まず、出力先も重ならない）。各生成
スクリプトの線形代数のスレッド数は1に固定される（`benchmark/__init__.py`）。
係数の分散共分散行列（`<手法>_cov*.json`）は、統計量のJSONを書くスクリプトが一緒に書く。

**クロスチェック用フィクスチャ（`*_crosscheck.json`）の生成には `Rscript` が
必要**（`sandwich` / `lmtest` / `ivreg` / `momentfit` / `marginaleffects` 等）。Rが無い環境
ではそのステップのみ FAILED になり、他のステップは続行する。

使用例（リポジトリルートから）:
    python -m benchmark.regenerate_all
    python -m benchmark.regenerate_all --datasets-only
    python -m benchmark.regenerate_all --only 'iv.*' --only ols
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatch
from pathlib import Path

from benchmark.causal.freeze import freeze as _freeze_causal
from benchmark.common import DATA_DIR
from benchmark.iv.freeze import freeze as _freeze_iv
from benchmark.linear.freeze import freeze as _freeze_linear
from benchmark.nonlinear.freeze import freeze as _freeze_nonlinear
from benchmark.panel.freeze import freeze as _freeze_panel

_REPO_ROOT = Path(__file__).resolve().parents[1]

# 各手法のフィクスチャ生成モジュール（`python -m` で実行する。出力先は各モジュール
# の既定＝`tests/fixtures/benchmarks/<name>.json`）。generate_tobit_fixtures 以降は
# `Rscript` 必須（Tobit は主・交差検証とも R、以降の *_crosscheck も R）。
_FIXTURE_MODULES = [
    "benchmark.linear.fixtures.generate_ols_fixtures",
    "benchmark.linear.fixtures.generate_ols_white_fixtures",
    "benchmark.linear.fixtures.generate_ols_breusch_pagan_fixtures",
    "benchmark.linear.fixtures.generate_ols_breusch_godfrey_fixtures",
    "benchmark.linear.fixtures.generate_ols_jarque_bera_fixtures",
    "benchmark.linear.fixtures.generate_ols_durbin_watson_fixtures",
    "benchmark.linear.fixtures.generate_ols_reset_fixtures",
    "benchmark.linear.fixtures.generate_wls_fixtures",
    "benchmark.linear.fixtures.generate_wls_diagnostics_fixtures",
    "benchmark.linear.fixtures.generate_hac_kernel_fixtures",
    "benchmark.nonlinear.fixtures.generate_logit_fixtures",
    "benchmark.nonlinear.fixtures.generate_probit_fixtures",
    "benchmark.nonlinear.fixtures.generate_ordered_logit_fixtures",
    "benchmark.nonlinear.fixtures.generate_ordered_probit_fixtures",
    "benchmark.nonlinear.fixtures.generate_multinomial_logit_fixtures",
    "benchmark.iv.fixtures.generate_iv_fixtures",
    "benchmark.iv.fixtures.generate_iv_gmm_fixtures",
    "benchmark.iv.fixtures.generate_iv_k_class_fixtures",
    "benchmark.iv.fixtures.generate_iv_cue_fixtures",
    "benchmark.iv.fixtures.generate_iv_hac_kernel_fixtures",
    "benchmark.panel.fixtures.generate_fe_fixtures",
    "benchmark.panel.fixtures.generate_re_fixtures",
    # Tobit は主リファレンス（AER::tobit）も交差検証（censReg）も R 実装のため
    # 両方 Rscript 必須。
    "benchmark.nonlinear.fixtures.generate_tobit_fixtures",
    # Heckman は主リファレンス（sampleSelection）も交差検証も R 実装。
    "benchmark.nonlinear.fixtures.generate_heckman_fixtures",
    "benchmark.nonlinear.fixtures.generate_heckman_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_heckman_momentfit_fixtures",
    "benchmark.nonlinear.fixtures.generate_heckman_mle_fixtures",
    "benchmark.nonlinear.fixtures.generate_heckman_mle_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_white_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_breusch_pagan_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_breusch_godfrey_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_jarque_bera_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_durbin_watson_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_ols_reset_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_wls_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_wls_diagnostics_crosscheck_fixtures",
    "benchmark.linear.fixtures.generate_hac_kernel_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_logit_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_probit_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_tobit_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_ordered_logit_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_ordered_probit_crosscheck_fixtures",
    "benchmark.nonlinear.fixtures.generate_multinomial_logit_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_gmm_crosscheck_fixtures",
    # LIML・Fuller・k-classの独立クロスチェックはR ivreg2r（`Rscript`必須）。
    "benchmark.iv.fixtures.generate_iv_k_class_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_cue_crosscheck_fixtures",
    # HAC（Parzen・QS）の独立クロスチェックはR ivreg2r（`Rscript`必須）。
    "benchmark.iv.fixtures.generate_iv_hac_kernel_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_hac_kernel_momentfit_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_windmeijer_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_weak_diagnostics_crosscheck_fixtures",
    "benchmark.iv.fixtures.generate_iv_c_statistic_crosscheck_fixtures",
    # 重み付き2SLSの値は、linearmodelsとR ivreg2rから得る（`Rscript`必須）。
    "benchmark.iv.fixtures.generate_iv_weighted_crosscheck_fixtures",
    # Stock-Yogoの臨界値表は、データに依らずR ivreg2rの`diagnostics()`と照合する（`Rscript`必須）。
    "benchmark.iv.fixtures.generate_iv_stock_yogo_ivreg2r_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_plm_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_panel_dk_kernel_fixtures",
    "benchmark.panel.fixtures.generate_panel_dk_kernel_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_re_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_re_time_invariant_fixtures",
    "benchmark.panel.fixtures.generate_re_two_way_fixtures",
    "benchmark.panel.fixtures.generate_re_two_way_unbalanced_fixtures",
    "benchmark.panel.fixtures.generate_re_variance_method_fixtures",
    "benchmark.panel.fixtures.generate_re_null_model_fixtures",
    "benchmark.panel.fixtures.generate_re_statsmodels_cluster_fixtures",
    "benchmark.panel.fixtures.generate_re_gls_fixtures",
    "benchmark.panel.fixtures.generate_re_residuals_fixtures",
    "benchmark.panel.fixtures.generate_fe_multi_way_fixtures",
    "benchmark.panel.fixtures.generate_fe_multi_way_crosscheck_fixtures",
    # FE-2SLS（`FEIV`）。主リファレンスはR fixest、独立なクロスチェックはダミー変数を明示した2SLS
    # （linearmodels）・plm・ivDiag・ivreg2r（DKの弱操作変数診断）。ivDiag・ivreg2r・第一段階の
    # HC2・HC3は`Rscript`必須。
    "benchmark.panel.fixtures.generate_fe_iv_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_dummy_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_overid_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_plm_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_weak_diagnostics_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_dk_diagnostics_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_first_stage_hc_crosscheck_fixtures",
    # FE-GMM（`FEIV`）。固定効果をwithin変換で除いた列に、主リファレンスはlinearmodels IVGMM、
    # 独立なクロスチェックはR momentfitを当てる。C統計量はnumpyのオラクルとmomentfit。
    # Hansen JとC統計量は、`dofminus`つきのR ivreg2rも当てる。momentfit・ivreg2rは`Rscript`必須。
    # FE-2SLSのDriscoll-Kraay（Bartlett・Parzen・QS）の係数・共分散行列・Waldは、R ivreg2rとも照合する。
    "benchmark.panel.fixtures.generate_fe_iv_dk_kernel_ivreg2r_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_cue_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_cue_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_windmeijer_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_c_statistic_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_cue_c_statistic_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_c_statistic_crosscheck_fixtures",
    "benchmark.panel.fixtures.generate_fe_iv_gmm_ivreg2r_crosscheck_fixtures",
    "benchmark.causal.fixtures.generate_did_fixtures",
    "benchmark.causal.fixtures.generate_did_crosscheck_fixtures",
    "benchmark.causal.fixtures.generate_did_dr_crosscheck_fixtures",
]


# 時間のかかる生成スクリプト。並列実行で最後に長い1本が残らないように、先に始める。
_SLOWEST = (
    "did",
    "re_variance_method",
    "ordered_logit",
    "re_crosscheck",
    "ordered_probit",
    "re_time_invariant",
    "re_two_way",
    "ordered_probit_crosscheck",
)

_MAX_DEFAULT_JOBS = 8


def _short_name(module: str) -> str:
    return (
        module.rsplit(".", 1)[-1]
        .removeprefix("generate_")
        .removesuffix("_fixtures")
    )


def select_modules(patterns: list[str]) -> list[str]:
    """`--only`のパターンに合う生成モジュールを、`_FIXTURE_MODULES`の順で返す。

    Args:
        patterns: `<名前>`または`<系統>.<名前>`のパターン（`fnmatch`の書式）。

    Raises:
        ValueError: どのモジュールにも合わないパターンがある場合。
    """
    selected: set[str] = set()
    for pattern in patterns:
        matched = {
            module
            for module in _FIXTURE_MODULES
            if fnmatch(_short_name(module), pattern)
            or fnmatch(
                f"{module.split('.')[1]}.{_short_name(module)}", pattern
            )
        }
        if not matched:
            raise ValueError(f"no fixture module matches {pattern!r}")
        selected |= matched
    return [module for module in _FIXTURE_MODULES if module in selected]


def regenerate_datasets() -> None:
    """全系統の合成データセットを `tests/fixtures/benchmarks/data/` へ凍結する。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _freeze_linear(DATA_DIR)
    _freeze_nonlinear(DATA_DIR)
    _freeze_iv(DATA_DIR)
    _freeze_panel(DATA_DIR)
    _freeze_causal(DATA_DIR)
    print(f"[ok] frozen datasets -> {DATA_DIR}")


def _run_module(module: str) -> tuple[int, str, float]:
    """生成モジュールを1つ実行し、(終了コード, 標準エラーの末尾, 秒数)を返す。"""
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", module],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    tail = "\n    ".join(proc.stderr.strip().splitlines()[-3:])
    return proc.returncode, tail, time.perf_counter() - start


def regenerate_fixtures(modules: list[str], jobs: int) -> list[str]:
    """`generate_*_fixtures.py`を`python -m`で実行する。

    Args:
        modules: 実行する生成モジュール。
        jobs: 同時に実行する数。

    Returns:
        失敗したモジュール名のリスト（空なら全成功）。
    """
    ordered = sorted(
        modules,
        key=lambda m: (
            _SLOWEST.index(_short_name(m))
            if _short_name(m) in _SLOWEST
            else len(_SLOWEST)
        ),
    )
    failed: list[str] = []
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        futures = {pool.submit(_run_module, m): m for m in ordered}
        for done, future in enumerate(as_completed(futures), start=1):
            module = futures[future]
            returncode, tail, seconds = future.result()
            progress = f"({done}/{len(ordered)}, {seconds:.0f}s)"
            if returncode == 0:
                print(f"[ok] {module} {progress}", flush=True)
            else:
                failed.append(module)
                print(f"[FAILED] {module} {progress}\n    {tail}", flush=True)
    finally:
        # 中断したとき、まだ始めていないモジュールを実行しない。
        pool.shutdown(cancel_futures=True)
    return [module for module in modules if module in failed]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ベンチマークの合成データCSV＋全フィクスチャJSONを一括再生成する。",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--datasets-only",
        action="store_true",
        help="凍結CSVのみ再生成する（Rscript 不要）。",
    )
    group.add_argument(
        "--fixtures-only",
        action="store_true",
        help="フィクスチャJSONのみ再生成する（既存の凍結CSVを読む）。",
    )
    group.add_argument(
        "--only",
        action="append",
        metavar="PATTERN",
        help="名前が合うフィクスチャだけを再生成する（複数指定可、凍結CSVは作り直さない）。",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, _MAX_DEFAULT_JOBS),
        help="同時に実行する生成スクリプトの数（既定: %(default)s）。",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be 1 or more")
    try:
        modules = select_modules(args.only) if args.only else _FIXTURE_MODULES
    except ValueError as error:
        parser.error(str(error))

    if not (args.fixtures_only or args.only):
        regenerate_datasets()
    if args.datasets_only:
        return 0

    start = time.perf_counter()
    failed = regenerate_fixtures(modules, args.jobs)
    minutes = (time.perf_counter() - start) / 60
    if failed:
        print(
            f"\n{len(failed)} fixture module(s) failed after "
            f"{minutes:.1f} min: {', '.join(failed)}"
        )
        return 1
    print(f"\n{len(modules)} fixture modules regenerated in {minutes:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
