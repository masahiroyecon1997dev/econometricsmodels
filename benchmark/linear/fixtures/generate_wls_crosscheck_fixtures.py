"""WLSのクロスチェック用フィクスチャ（tests/fixtures/benchmarks/wls_crosscheck.json）を
生成するスクリプト。

`tests/fixtures/benchmarks/wls.json`（statsmodels、主リファレンス）とは別に、
独立実装（R: lm(weights=) + sandwich/lmtest）によるクロスチェック値を生成する。
役割分担・許容誤差の方針はOLSの`generate_ols_crosscheck_fixtures.py`と同じ
（`.claude/rules/testing-policy.md`「リファレンス実装」章の通り確定済み）:

- R（lm(weights=) + sandwich/lmtest）: 全cov_type（classical/HC0-3/cluster/HAC）の
  正式なクロスチェック。fixest（≒pyfixestの実装元）とは独立した実装のため採用。
- pyfixestは正確性検証には使わない（性能比較専用）。

全cov_type（HACを含む）がRとほぼ機械精度で一致するため厳密比較する（HACはR側を
`NeweyWest(adjust = FALSE)`にして小標本補正の慣習差を揃える）（`tests/linear/test_wls_crosscheck.py`参照）。

係数・標準誤差に加え、t値・p値・信頼区間・R²・調整済みR²・AIC/BIC/対数尤度・
F統計量・F検定p値もRクロスチェック対象に含める（`testing-policy.md`
「リファレンス実装」章の方針）。AIC/BICの計算式・F統計量の定義・信頼区間の
計算方法（confidence_level=0.95固定の手計算）に関する注記は
`generate_ols_crosscheck_fixtures.py`と同じ（`run_lm_crosscheck.R`側で
本実装・statsmodelsと同じ式を使う）。

このスクリプト自体は`benchmark/`側に置く。生成される`wls_crosscheck.json`は
`tests/fixtures/benchmarks/`に置く。合成データの入力は`tests/
fixtures/benchmarks/data/`に固定済みのCSVを読む（`benchmark/linear/freeze.py`
参照）。401ksubs（Wooldridge）は`load_wooldridge.py`経由で都度ロードする
（データの再配布ライセンスが未確認のためCSVとして固定しない）。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`wls_cov_crosscheck.json`に書き出す。
クロスチェックはRの`lm(weights=)`に対する`vcov`・`vcovHC`・`vcovCL`・`NeweyWest`。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_wls_crosscheck_fixtures
"""

from __future__ import annotations

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from benchmark.common import (
    BENCHMARKS_DIR,
    WEIGHT_COLUMN_NAME,
    balanced_cluster_groups,
    build_formula,
    imbalanced_cluster_groups,
    load_frozen_dataset,
    run_fixture_cli,
    two_group_labels,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.linear.constants import (
    CLUSTER_ILL_CONDITIONED_SCENARIOS,
    CONFIDENCE_LEVEL_NON_DEFAULT,
    COV_TYPES,
    HAC_LAGS_EXPLICIT,
    NON_HAC_COV_TYPES,
    NUMERIC_SCENARIOS,
    PREDICT_INTERVAL_LEVEL_DEFAULT,
    PREDICT_INTERVAL_LEVEL_NON_DEFAULT,
    PREDICT_NEW_DATA,
    PREDICT_NEW_WEIGHT,
    WLS_REGRESSOR_WEIGHT_DATASET,
)
from benchmark.linear.datasets import add_age_bin
from benchmark.linear.references.r import run_lm_predict_r, run_lm_r


def _write_csv(df, tmpdir: Path, name: str) -> Path:
    path = tmpdir / f"{name}.csv"
    df.write_csv(path)
    return path


def build_synthetic_fixtures(tmpdir: Path) -> dict:
    fixtures: dict = {}

    for scenario in NUMERIC_SCENARIOS:
        df, _ = load_frozen_dataset("synthetic", scenario)
        # 列名からformulaを組み立てる（many_regressorsのx1..x20等、3列以外の
        # シナリオにも対応するため。generate_ols_crosscheck_fixtures.pyと同じ発想）。
        x_cols = [c for c in df.columns if c not in ("y", WEIGHT_COLUMN_NAME)]
        formula = build_formula("y", x_cols)
        csv_path = _write_csv(df, tmpdir, scenario)
        n = df.height

        fixtures[scenario] = {}
        for cov_type in COV_TYPES:
            entry = run_lm_r(
                csv_path, formula, cov_type, weight_col=WEIGHT_COLUMN_NAME
            )

            fixtures[scenario][cov_type] = entry

        # `predict()`・`augment(interval=...)`のクロスチェック（Rの`predict.lm`。classicalの
        # 共分散だけ）。全シナリオで学習データ、baselineは新規データ（重みは
        # `PREDICT_NEW_WEIGHT`）と非既定の信頼水準も。重みは予測値・信頼区間に使わず、
        # 予測区間の誤差分散`sigma^2 / w0`にだけ使う。
        if scenario == "baseline":
            new_data_csv_path = _write_csv(
                pl.DataFrame(
                    {
                        **PREDICT_NEW_DATA,
                        WEIGHT_COLUMN_NAME: PREDICT_NEW_WEIGHT,
                    }
                ),
                tmpdir,
                "predict_new_data",
            )
            fixtures[scenario]["predict"] = run_lm_predict_r(
                csv_path,
                formula,
                new_data_csv_path=new_data_csv_path,
                weight_col=WEIGHT_COLUMN_NAME,
                levels=(
                    PREDICT_INTERVAL_LEVEL_DEFAULT,
                    PREDICT_INTERVAL_LEVEL_NON_DEFAULT,
                ),
            )
        else:
            fixtures[scenario]["predict"] = run_lm_predict_r(
                csv_path,
                formula,
                weight_col=WEIGHT_COLUMN_NAME,
                levels=(PREDICT_INTERVAL_LEVEL_DEFAULT,),
            )

        if scenario == "baseline":
            fixtures[scenario]["cluster"] = _run_cluster_case(
                df, csv_path, formula
            )
            fixtures[scenario]["cluster_imbalanced"] = _run_cluster_case(
                df,
                csv_path,
                formula,
                groups=imbalanced_cluster_groups(n),
                suffix="_cluster_imbalanced",
            )
            # OLS側（generate_ols_crosscheck_fixtures.py）と同じ理由でq=1
            # （説明変数1個）に絞る。baseline既定の3個のままG=2にすると、
            # ロバストWald検定の共分散部分行列が特異になりComputationError
            # になる（成功パスにならない）。
            df_g2, _ = load_frozen_dataset("synthetic", "baseline_k1")
            formula_g2 = "y ~ x1"
            csv_path_g2 = _write_csv(df_g2, tmpdir, f"{scenario}_g2")
            fixtures[scenario]["cluster_g2"] = _run_cluster_case(
                df_g2,
                csv_path_g2,
                formula_g2,
                groups=two_group_labels(df_g2.height),
                suffix="_cluster_g2",
            )
            # `weight`と同じ列を`x`にも含める成功パス。
            # 列名の重複が許容されることの数値的な確認が目的で、cov_type間の
            # 挙動差を検証する趣旨ではないためclassicalのみ
            # （generate_wls_fixtures.pyと同じ方針）。
            fixtures[scenario]["weight_in_x"] = run_lm_r(
                csv_path,
                "y ~ x1 + x2 + x3 + weight",
                "classical",
                weight_col=WEIGHT_COLUMN_NAME,
            )

            # include_intercept=False（切片なし）。R側はformula自体に"- 1"を
            # 付けるだけで表現できる。全cov_type（COV_TYPES + cluster）と
            # 組み合わせて確認する（OLS側の横展開）。
            formula_no_intercept = f"{formula} - 1"
            fixtures[scenario]["no_intercept"] = {}
            for cov_type in COV_TYPES:
                entry = run_lm_r(
                    csv_path,
                    formula_no_intercept,
                    cov_type,
                    weight_col=WEIGHT_COLUMN_NAME,
                )
                fixtures[scenario]["no_intercept"][cov_type] = entry
            fixtures[scenario]["no_intercept"]["cluster"] = _run_cluster_case(
                df,
                csv_path,
                formula_no_intercept,
                suffix="_no_intercept_cluster",
            )

            # confidence_level非既定（0.95以外）。全cov_type
            # （COV_TYPES + cluster）と組み合わせて確認する（OLS側の横展開）。
            fixtures[scenario]["confidence_level"] = {}
            for cov_type in COV_TYPES:
                entry = run_lm_r(
                    csv_path,
                    formula,
                    cov_type,
                    weight_col=WEIGHT_COLUMN_NAME,
                    confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
                )
                fixtures[scenario]["confidence_level"][cov_type] = entry
            fixtures[scenario]["confidence_level"]["cluster"] = (
                _run_cluster_case(
                    df,
                    csv_path,
                    formula,
                    suffix="_confidence_level_cluster",
                    confidence_level=CONFIDENCE_LEVEL_NON_DEFAULT,
                )
            )

            # 自動選択とは別に明示指定したhac_lags（HAC_LAGS_EXPLICIT）。
            fixtures[scenario]["hac_lags"] = {
                str(lag): run_lm_r(
                    csv_path,
                    formula,
                    "hac",
                    weight_col=WEIGHT_COLUMN_NAME,
                    hac_lag=lag,
                )
                for lag in HAC_LAGS_EXPLICIT
            }
        elif scenario in CLUSTER_ILL_CONDITIONED_SCENARIOS:
            # 悪条件・多重共線性シナリオとクラスターの組み合わせでの数値的
            # 頑健性確認用（generate_ols_crosscheck_fixtures.pyと同じ理由）。
            # 均等な疑似グループ（行番号%10）のみ。
            fixtures[scenario]["cluster"] = _run_cluster_case(
                df, csv_path, formula
            )

    # 説明変数に依存し範囲の広い重み（`exp(0.5*x1 - 0.5*x2)`、wideデータ。
    # `REGRESSOR_WEIGHT_COEFS`参照）。全cov_type＋クラスターで確認する
    # （generate_wls_fixtures.pyと同じ）。
    regressor_weight = WLS_REGRESSOR_WEIGHT_DATASET
    df_rw, _ = load_frozen_dataset("synthetic", regressor_weight)
    x_cols_rw = [
        c for c in df_rw.columns if c not in ("y", WEIGHT_COLUMN_NAME)
    ]
    formula_rw = build_formula("y", x_cols_rw)
    csv_path_rw = _write_csv(df_rw, tmpdir, regressor_weight)
    fixtures[regressor_weight] = {
        cov_type: run_lm_r(
            csv_path_rw, formula_rw, cov_type, weight_col=WEIGHT_COLUMN_NAME
        )
        for cov_type in COV_TYPES
    }
    fixtures[regressor_weight]["cluster"] = _run_cluster_case(
        df_rw, csv_path_rw, formula_rw
    )

    return fixtures


def _run_cluster_case(
    df,
    csv_path: Path,
    formula: str,
    groups: list | None = None,
    suffix: str = "_cluster",
    confidence_level: float = 0.95,
) -> dict:
    """クラスターロバストSEのcrosscheck。

    Args:
        df: 疑似グループを付与する対象データ。
        csv_path: 元データのCSVパス（グループ付きCSVの命名に使う）。
        formula: 回帰式。`include_intercept=False`相当はformula自体に
            "- 1"を付けて呼び出し側で表現する。
        groups: 各行のグループラベル。Noneなら既定（行番号%10、10均等グループ）。
        suffix: 一時CSVファイル名に付けるsuffix（呼び出しごとに衝突しないように）。
        confidence_level: 信頼区間の信頼水準（既定0.95以外×クラスターの
            組み合わせ確認用）。
    """
    n = df.height
    cluster_group = (
        groups if groups is not None else balanced_cluster_groups(n)
    )
    grouped = df.with_columns(pl.Series("cluster_group", cluster_group))
    tmp_path = csv_path.with_name(csv_path.stem + suffix + ".csv")
    grouped.write_csv(tmp_path)
    return run_lm_r(
        tmp_path,
        formula,
        "cluster",
        cluster="cluster_group",
        weight_col=WEIGHT_COLUMN_NAME,
        confidence_level=confidence_level,
    )


def build_401ksubs_fixture(tmpdir: Path) -> dict:
    """実データ（401ksubs、fsize==1）でのWLSクロスチェック。

    回帰式・重み定義はgenerate_wls_fixtures.py（statsmodels側）と揃える
    （docs/spec/wls-spec.md参照）。classical/HC0-3に加え、地域等の実カテゴリ列が
    無いため、ageの分位ビン（`benchmark.linear.datasets.add_age_bin`の8分位）を
    疑似的なクラスター列としたクラスターロバストSEも確認する。
    """
    df = load_wooldridge("401ksubs").filter(pl.col("fsize") == 1)
    df = df.with_columns((1.0 / pl.col("inc")).alias("inv_inc"))
    formula = "nettfa ~ inc + incsq + age + agesq + male + e401k"
    csv_path = _write_csv(df, tmpdir, "401ksubs")

    fixtures = {
        cov_type: run_lm_r(csv_path, formula, cov_type, weight_col="inv_inc")
        for cov_type in NON_HAC_COV_TYPES
    }

    df_clustered = add_age_bin(df)
    csv_path_clustered = _write_csv(df_clustered, tmpdir, "401ksubs_cluster")
    fixtures["cluster"] = run_lm_r(
        csv_path_clustered,
        formula,
        "cluster",
        cluster="age_bin",
        weight_col="inv_inc",
    )
    return fixtures


def build_fixtures() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        fixtures = {
            "synthetic": build_synthetic_fixtures(tmpdir),
            "wooldridge": {"401ksubs": build_401ksubs_fixture(tmpdir)},
        }

    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    sandwich_version, lmtest_version = (
        subprocess.run(
            ["Rscript", "-e", f'cat(as.character(packageVersion("{pkg}")))'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for pkg in ("sandwich", "lmtest")
    )

    fixtures["_meta"] = {
        "method": "wls",
        "purpose": (
            "statsmodels主リファレンス（wls.json）とは独立した実装（R: "
            "lm(weights=) + sandwich/lmtest）によるクロスチェック用。係数・"
            "標準誤差・t値・p値・信頼区間・R²・調整済みR²・AIC・BIC・"
            "対数尤度・F統計量・F検定p値を含む（信頼区間はconfidence_level=0.95"
            "固定で計算）。全cov_type（HACを含む）を厳密比較する"
            "想定（testing-policy.md参照）"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version,
        "sandwich_version": sandwich_version,
        "lmtest_version": lmtest_version,
        "note": (
            "perfect_multicollinearity・scale_varianceシナリオはここに含まない"
            "（いずれもComputationErrorの発生確認のみ、テストコード側で対応。"
            "scale_varianceはOLSと同じ理由でロバストWald検定の"
            "共分散部分行列が全cov_typeで数値的にほぼ特異になる、"
            "WLSでも実測確認済み）。"
            "HACのラグは本実装の自動ラグ式に合わせてRラッパーが決め、`hac_lag`に残す（statsmodels側のols.json/wls.jsonも同じ自動ラグ）。"
            "clusterはR側のみ確認。baselineシナリオで疑似グループ（行番号%10）"
            "に加え、不均衡グループ（cluster_imbalanced）・クラスタ数境界G=2"
            "（cluster_g2）を含む（OLSの同種ケース相当。グルーピングパターンの"
            "バリエーションはbaselineシナリオのみ、他シナリオは均等疑似グループ"
            "1パターンのみ、後述）。"
            "baseline_wide_regressor_weightは、wideデータ（n=100・x1..x8）の重みを"
            "exp(0.5*x1 - 0.5*x2)（最大/最小が約35で、x1・x2と符号つきで相関）に"
            "置き換えたシナリオ。NUMERIC_SCENARIOSには入れず、COV_TYPES全種＋"
            "clusterで確認する（generate_wls_fixtures.pyと同じ）。"
            "high_condition_number/baseline_df1は境界値・悪条件ケース"
            "（OLSの同種ケース相当）。high_condition_number/"
            "moderate_multicollinearityにもclusterエントリを持つ（悪条件・"
            "多重共線性シナリオとの組み合わせの確認用。"
            "均等な疑似グループ（行番号%10）のみ。OLS側と同じ）。"
            "baseline.weight_in_xは、weightと同じ列をxにも含める成功パス。"
            "classicalのみ（cov_type間の挙動差の検証が"
            "目的ではないため）。"
            "many_regressorsはk=20・列ごとに0.1〜100倍のスケール差を持つ"
            "高次元シナリオ（OLSの同種ケース相当）。"
            "outlier_regressorはx1の5%を外れ値に置き換えた成功パス"
            "（OLSの同種ケース相当）。"
            "パラメータ名は全ソースで切片を'const'に正規化済み。"
            "重みは合成データセットの'weight'列。401ksubsはinv_inc（1/inc）。"
            "401ksubsはclassical/HC0-3（HACは時系列順が無いため対象外）に加え、"
            "ageの分位ビン（8分位、benchmark.linear.datasets.add_age_bin）を"
            "疑似的なクラスター列としたクラスターロバストSEも含む。"
            "pyfixestとの比較は正確性検証から除外（性能比較専用）。"
            "baseline.no_interceptはinclude_intercept=False（切片なし、"
            "formulaに'- 1'を付与）をCOV_TYPES全種＋clusterと組み合わせて"
            "確認する（statsmodels主リファレンス側〔wls.json〕・OLS側の横展開）。"
            "baseline.hac_lagsは自動選択とは別に明示したHACラグ"
            f"（{HAC_LAGS_EXPLICIT}、キーは文字列。0はHC0相当）。"
            "baseline.confidence_levelはconfidence_level="
            f"{CONFIDENCE_LEVEL_NON_DEFAULT}（既定0.95以外）をCOV_TYPES"
            "全種＋clusterと組み合わせて確認する（run_lm_crosscheck.R側の"
            "'--confidence-level='フラグを利用、同じくstatsmodels主リファレンス"
            "側・OLS側の横展開）。"
            "各シナリオのpredictエントリは、学習データの予測値（fitted）と、"
            "predict.lm(weights=, interval=)の信頼区間・予測区間（intervals。"
            "classicalの共分散だけ。信頼水準0.95、baselineは新規データのpredicted・"
            "区間（新規観測の重みはPREDICT_NEW_WEIGHT）と信頼水準"
            f"{PREDICT_INTERVAL_LEVEL_NON_DEFAULT}も）。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "wls_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "wls_cov_crosscheck.json",
        cov_purpose=(
            "R（lm + sandwich）による、係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャwls_crosscheck.jsonと同じケース。"
        ),
    )
