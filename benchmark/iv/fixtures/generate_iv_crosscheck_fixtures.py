"""IV（2SLS）のクロスチェック用フィクスチャ（tests/fixtures/benchmarks/
iv_crosscheck.json）を生成するスクリプト。

`tests/fixtures/benchmarks/iv.json`（linearmodels、主リファレンス）とは
別に、独立実装（R: ivreg + sandwich/lmtest）によるクロスチェック値を生成する
（`docs/spec/iv-spec.md`4章参照）。

シナリオ・クラスタケースの構成は`generate_iv_fixtures.py`（linearmodels）と揃える
（ユーザー確認済み）。シナリオは`benchmark/iv/datasets.py`、cov_typeは
`benchmark/iv/constants.py`が定義元で、linearmodelsに無いhc2/hc3も含む。

## 対象範囲

- **cov_type**: classical/hc0〜hc3/cluster/hac。hc2/hc3は`vcovHC(type="HC2"/"HC3")`
  で計算でき本実装と数値一致することを実機確認済みのため対象に含む
  （`iv-spec.md`3.1節、`benchmark/iv/references/run_ivreg.R`参照）。
- **weak_instrument_f・sargan（過剰識別検定）**: ivregの`summary(diagnostics=TRUE)`が
  常にclassical（iid）vcovで計算する仕様のため、cov_typeによらず同じ値を全cov_type
  エントリに含める（`weak_instrument_f_statistics`と、classicalの`overid_statistic`
  （Sargan）が対応する）。
- **overid_statistic/overid_p_value（classical以外）**: 本実装の2SLSの過剰識別検定は
  `cov_type`に追従する（`docs/spec/iv-spec.md`3.5節）。ivregに対応する検定が無いので、
  `momentfit`の2段階GMMのHansen J（同じ重みの種類）を`_run_ivreg`が足す。
- **wu_hausman**: 本実装がcov_typeに追従する設計のため、`summary(diagnostics=TRUE)`の
  `vcov.`引数に各cov_typeの共分散計算式を関数化して渡し、全cov_typeでクロスチェック
  する（`vcov.`は行列ではなく関数として渡す必要があることが判明、
  `benchmark/iv/references/run_ivreg.R`のモジュールコメント参照）。ただしcluster cov_typeのみ、
  ivreg側のWald検定がF分布の分母自由度にクラスター数を反映しない既知の制約により
  p値が一致しないため、統計量のみ比較しp値は対象外にする（ユーザー確認済み）。
- **test_stats/p_values/conf_int**・**nobs/df_resid**:
  `coeftest()`/手計算の信頼区間・`nrow(df)`/`df_inference`から抽出し、全cov_type
  エントリに含める。

このスクリプト自体は`benchmark/`側に置く。生成される`iv_crosscheck.json`は
`tests/fixtures/benchmarks/`に置く（`benchmark-fixtures.md`「ベンチマーク値の
フィクスチャ化」参照）。

入力データは`tests/fixtures/benchmarks/data/`に固定済みのCSVを読む
（`benchmark/iv/freeze.py`参照）。

係数の分散共分散行列は、同じ`build_fixtures()`のツリーから`iv_cov_crosscheck.json`に書き出す。
行列の出どころ: Rの`vcov`・`vcovHC`・`vcovCL`・`NeweyWest`（標準誤差の計算に使った行列そのもの）。

使用例（リポジトリルートから）:
    python -m benchmark.iv.fixtures.generate_iv_crosscheck_fixtures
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
    balanced_cluster_groups,
    imbalanced_cluster_groups,
    load_frozen_dataset,
    run_fixture_cli,
    two_group_labels,
)
from benchmark.common.load_wooldridge import load as load_wooldridge
from benchmark.iv.constants import (
    CARD_INSTRUMENTS,
    CARD_REGION_COLUMN,
    CARD_X_ENDOG,
    CARD_X_EXOG,
    CARD_Y,
    CLUSTER_ILL_CONDITIONED_SCENARIOS,
    IVREG_ONLY_COV_TYPES,
    LINEARMODELS_COV_TYPES,
    NON_CLUSTER_COV_TYPES,
)
from benchmark.iv.datasets import (
    IVREG_UNSUPPORTED_NO_INTERCEPT,
    MULTI_ENDOG_SCENARIOS,
    NO_INTERCEPT_SCENARIOS,
    NUMERIC_SCENARIOS,
    THREE_ENDOG_INSTRUMENTS,
    THREE_ENDOG_X_ENDOG,
    multi_endog_instruments,
    scenario_instruments,
    scenario_x_exog,
    with_card_region,
)
from benchmark.iv.references.r import run_ivreg_r, run_momentfit_r


def _ivreg_formula(
    x_exog_cols: list[str],
    x_endog_cols: list[str],
    instrument_cols: list[str],
    y_col: str = "y",
    include_intercept: bool = True,
) -> str:
    """`ivreg`の式。`include_intercept=False`は両辺に`0 +`を付けて切片を除く
    （`ivreg`は`|`の左右それぞれに切片の有無を持つため、片側だけだと
    第一段階と構造式の定義が食い違う）。
    """
    prefix = "" if include_intercept else "0 + "
    lhs = " + ".join(x_exog_cols + x_endog_cols)
    instruments = " + ".join(x_exog_cols + instrument_cols)
    return f"{y_col} ~ {prefix}{lhs} | {prefix}{instruments}"


def _formula_roles(formula: str) -> tuple[int, int, int]:
    """`ivreg`の式から（切片を含む外生変数の数、内生変数の数、除外操作変数の数）を数える。

    式は`y ~ [0 +] x_exog + x_endog | [0 +] x_exog + instruments`（`_ivreg_formula`）。
    `|`の左右の項の差が内生変数・除外操作変数。
    """
    _, rhs = formula.split("~")
    left, right = (part.split("+") for part in rhs.split("|"))
    has_intercept = left[0].strip() != "0"
    left_terms = {t.strip() for t in left if t.strip() != "0"}
    right_terms = {t.strip() for t in right if t.strip() != "0"}
    n_exog = len(left_terms & right_terms) + (1 if has_intercept else 0)
    return n_exog, len(left_terms - right_terms), len(right_terms - left_terms)


# momentfitの2段階GMMのHansen J。`hc0`・`hc1`・`hc2`・`hc3`は同じ重み（素のロバスト）なので、
# 同じ入力の呼び出しを1回にまとめる。
_MOMENTFIT_J_CACHE: dict[tuple, tuple[float, float]] = {}


def _momentfit_hansen_j(
    csv_path: Path,
    formula: str,
    weight_type: str,
    cluster: str | None,
    hac_lag: int | None,
) -> tuple[float, float]:
    key = (str(csv_path), formula, weight_type, cluster, hac_lag)
    if key not in _MOMENTFIT_J_CACHE:
        result = run_momentfit_r(
            csv_path,
            formula,
            weight_type,
            "classical",
            cluster=cluster,
            hac_lag=hac_lag,
        )
        _MOMENTFIT_J_CACHE[key] = (
            result["hansen_j_statistic"],
            result["hansen_j_p_value"],
        )
    return _MOMENTFIT_J_CACHE[key]


def _run_ivreg(
    csv_path: Path,
    formula: str,
    cov_type: str,
    *,
    cluster: str | None = None,
) -> dict:
    """`run_ivreg_r`の結果に、`cov_type`に追従する過剰識別検定の参照値を足す。

    本実装の2SLSの`overid_statistic`は、`classical`がSargan、それ以外は2SLS残差から作った
    同じ種類の重みの2段階GMMのHansen J（`docs/spec/iv-spec.md`3.5節）。`ivreg`は
    ロバストな過剰識別検定を持たないので、`momentfit`の2段階GMM（`weight_type`は
    `hc*`が`robust`、`cluster`、`hac`）のHansen Jを参照にする（linearmodelsの`IVGMM`とは別実装）。

    - `classical`は`ivreg`のSargan（`sargan_statistic`）で、ここでは`overid_*`を足さない
      （切片なしでは`ivreg`のSarganが定義と合わず、テストは比較しない）。
    - 丁度識別は`None`。クラスター数が全操作変数の数より少ないときも`None`
      （`S`が必ず特異で、本実装も`None`）。
    """
    entry = run_ivreg_r(csv_path, formula, cov_type, cluster=cluster)
    if cov_type == "classical":
        return entry
    n_exog, n_endog, n_excluded = _formula_roles(formula)
    if n_excluded <= n_endog:
        entry["overid_statistic"] = None
        entry["overid_p_value"] = None
        return entry
    if cov_type == "cluster":
        n_groups = pl.read_csv(csv_path)[cluster].n_unique()
        if n_groups < n_exog + n_excluded:
            entry["overid_statistic"] = None
            entry["overid_p_value"] = None
            return entry
        weight_type = "cluster"
    elif cov_type == "hac":
        weight_type = "hac"
    else:
        weight_type = "robust"
    statistic, p_value = _momentfit_hansen_j(
        csv_path,
        formula,
        weight_type,
        cluster if weight_type == "cluster" else None,
        entry.get("hac_lag") if weight_type == "hac" else None,
    )
    entry["overid_statistic"] = statistic
    entry["overid_p_value"] = p_value
    return entry


def build_synthetic_fixtures(tmpdir: Path) -> dict:
    fixtures: dict = {}

    for scenario in NUMERIC_SCENARIOS:
        x_exog = scenario_x_exog(scenario)
        instruments = scenario_instruments(scenario)
        x_endog = ["endog1"]
        formula = _ivreg_formula(x_exog, x_endog, instruments)
        csv_path = DATA_DIR / f"iv_{scenario}.csv"
        df, _ = load_frozen_dataset("iv", scenario)
        n = df.height

        fixtures[scenario] = {}
        # clusterは別途個別に扱う。baselineのみ別途複数パターンで確認（下記）。
        for cov_type in NON_CLUSTER_COV_TYPES:
            entry = _run_ivreg(csv_path, formula, cov_type)
            fixtures[scenario][cov_type] = entry

        if scenario in CLUSTER_ILL_CONDITIONED_SCENARIOS:
            # 悪条件・多重共線性×クラスターロバストSE（均等な疑似グループ）。
            fixtures[scenario]["cluster"] = _run_cluster_case(
                df, csv_path, formula, tmpdir
            )

        if scenario == "baseline":
            fixtures[scenario]["cluster"] = _run_cluster_case(
                df, csv_path, formula, tmpdir
            )
            fixtures[scenario]["cluster_imbalanced"] = _run_cluster_case(
                df,
                csv_path,
                formula,
                tmpdir,
                groups=imbalanced_cluster_groups(n),
                suffix="_cluster_imbalanced",
            )
            fixtures[scenario]["cluster_g2"] = _run_cluster_g2_case(tmpdir)

    # 複数内生変数（k_endog>=2）。generate_iv_fixtures.pyのmulti_endogと
    # 同じ構成。
    fixtures["multi_endog"] = {}
    for scenario in MULTI_ENDOG_SCENARIOS:
        multi_endog_csv = DATA_DIR / f"iv_{scenario}_multi_endog.csv"
        multi_endog_formula = _ivreg_formula(
            ["x1"], ["endog1", "endog2"], multi_endog_instruments(scenario)
        )
        fixtures["multi_endog"][scenario] = {}
        # clusterは別途個別に扱う。
        for cov_type in NON_CLUSTER_COV_TYPES:
            entry = _run_ivreg(multi_endog_csv, multi_endog_formula, cov_type)
            fixtures["multi_endog"][scenario][cov_type] = entry
        if scenario == "baseline":
            # 複数内生変数×クラスターロバストSE（Wu-Hausmanの自由度が(2, G-1)に
            # なる経路。generate_iv_fixtures.pyと同じ構成）。
            multi_endog_df, _ = load_frozen_dataset(
                "iv", f"{scenario}_multi_endog"
            )
            fixtures["multi_endog"][scenario]["cluster"] = _run_cluster_case(
                multi_endog_df, multi_endog_csv, multi_endog_formula, tmpdir
            )

    # 内生変数3本（k_endog=3）。generate_iv_fixtures.pyのthree_endogと同じ構成。
    three_endog_csv = DATA_DIR / "iv_baseline_three_endog.csv"
    three_endog_formula = _ivreg_formula(
        ["x1"], THREE_ENDOG_X_ENDOG, THREE_ENDOG_INSTRUMENTS
    )
    fixtures["three_endog"] = {
        cov_type: _run_ivreg(three_endog_csv, three_endog_formula, cov_type)
        for cov_type in NON_CLUSTER_COV_TYPES
    }

    # 自由度1境界（df_resid=1ちょうど）。generate_iv_fixtures.pyのdf1と
    # 同じ構成。n=3ではHACの自動ラグ選択式（hac_auto_lag）が0を返す可能性が
    # あるが、Rラッパー（resolve_hac_lag）が他シナリオと同じくその値をそのまま使う。
    df1_csv = DATA_DIR / "iv_baseline_df1.csv"
    df1_formula = _ivreg_formula([], ["endog1"], ["z1"])
    fixtures["df1"] = {}
    # clusterは別途個別に扱う。n=3では意味のあるクラスタ数を確保できないため対象外。
    for cov_type in NON_CLUSTER_COV_TYPES:
        entry = _run_ivreg(df1_csv, df1_formula, cov_type)
        fixtures["df1"][cov_type] = entry

    fixtures["no_intercept"] = build_no_intercept_fixtures(tmpdir)
    return fixtures


def build_no_intercept_fixtures(tmpdir: Path) -> dict:
    """include_intercept=False（切片なし）。`generate_iv_fixtures.py`の
    `NO_INTERCEPT_SCENARIOS`と同じシナリオ。cov_typeはlinearmodelsと同じ
    classical/hc0/hc1/hac、ivregだけの参照としてhc2/hc3、baselineのみcluster。

    - `IVREG_UNSUPPORTED_NO_INTERCEPT`のシナリオはivregが失敗するため含めない。
    - `sargan_statistic`/`sargan_p_value`はnullにする。ivregのSarganは補助回帰の
      残差平方和を残差の**中心化**TSS（`sum((r - mean(r))^2)`）で割る式で、
      Zに定数項が入っている前提のため、切片なしでは統計量が負になりうる
      （実測: baselineで-317、linearmodelsは0.19）。他の統計量（係数・SE・
      R²・Wald F・Wu-Hausman・弱操作変数F）は一致を確認済み。
    """
    fixtures: dict = {}
    for name, spec in NO_INTERCEPT_SCENARIOS.items():
        if name in IVREG_UNSUPPORTED_NO_INTERCEPT:
            continue
        csv_path = DATA_DIR / f"iv_{spec['dataset']}.csv"
        df, _ = load_frozen_dataset("iv", spec["dataset"])
        formula = _ivreg_formula(
            spec["x_exog"],
            spec["x_endog"],
            spec["instruments"],
            include_intercept=False,
        )
        fixtures[name] = {}
        # hc2/hc3はlinearmodelsに無くivregだけが参照になる（切片ありと同じ）。
        # レバレッジは射影行列に依存し、切片の有無で値が変わる。
        for cov_type in LINEARMODELS_COV_TYPES + IVREG_ONLY_COV_TYPES:
            entry = _run_ivreg(csv_path, formula, cov_type)
            entry["sargan_statistic"] = None
            entry["sargan_p_value"] = None
            fixtures[name][cov_type] = entry

        if name == "baseline":
            # 切片なし×クラスターロバストSE（`generate_iv_fixtures.py`と同じ
            # 疑似グループ）。cluster cov_typeのWu-Hausman p値はivregの既知の制約で
            # null（切片ありと同じ）。
            entry = _run_cluster_case(df, csv_path, formula, tmpdir)
            entry["sargan_statistic"] = None
            entry["sargan_p_value"] = None
            fixtures[name]["cluster"] = entry
    return fixtures


def _run_cluster_case(
    df: pl.DataFrame,
    csv_path: Path,
    formula: str,
    tmpdir: Path,
    groups: list | None = None,
    suffix: str = "_cluster",
) -> dict:
    """クラスターロバストSEのcrosscheck（`generate_ols_crosscheck_fixtures.py`の
    `_run_cluster_case`と同じ発想）。
    """
    n = df.height
    cluster_group = (
        groups if groups is not None else balanced_cluster_groups(n)
    )
    grouped = df.with_columns(pl.Series("cluster_group", cluster_group))
    tmp_path = tmpdir / (csv_path.stem + suffix + ".csv")
    grouped.write_csv(tmp_path)
    return _run_ivreg(tmp_path, formula, "cluster", cluster="cluster_group")


def _run_cluster_g2_case(tmpdir: Path) -> dict:
    """G=2境界の成功パス確認用（`generate_iv_fixtures.py`の
    `_run_cluster_g2_case`と同じ再現条件、`docs/spec/iv-spec.md`
    3.7節参照）。
    """
    csv_path = DATA_DIR / "iv_baseline_g2.csv"
    df, _ = load_frozen_dataset("iv", "baseline_g2")
    n = df.height
    formula = _ivreg_formula([], ["endog1"], ["z1"])
    grouped = df.with_columns(pl.Series("cluster_group", two_group_labels(n)))
    tmp_path = tmpdir / (csv_path.stem + "_cluster_g2.csv")
    grouped.write_csv(tmp_path)
    return _run_ivreg(tmp_path, formula, "cluster", cluster="cluster_group")


def build_wooldridge_fixtures(tmpdir: Path) -> dict:
    """実データセット（card、`benchmark/iv/constants.py`のCARD_X_EXOG）の
    Rクロスチェック。
    """
    df = with_card_region(load_wooldridge("card"))
    csv_path = tmpdir / "card.csv"
    df.write_csv(csv_path)
    formula = _ivreg_formula(
        CARD_X_EXOG, CARD_X_ENDOG, CARD_INSTRUMENTS, y_col=CARD_Y
    )

    fixtures: dict = {}
    # clusterは下で居住地域の列を使って個別に扱う。
    for cov_type in NON_CLUSTER_COV_TYPES:
        entry = _run_ivreg(csv_path, formula, cov_type)
        fixtures[cov_type] = entry
    # 実データのグループ列（居住地域、9グループ・不均衡）でのクラスターロバストSE。
    # Wu-Hausman p値はivregの既知の制約でnull（テスト側で再計算して比較する）。
    fixtures["cluster"] = _run_ivreg(
        csv_path, formula, "cluster", cluster=CARD_REGION_COLUMN
    )
    return fixtures


def build_fixtures() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        fixtures = {
            "synthetic": build_synthetic_fixtures(tmpdir),
            "wooldridge": {"card": build_wooldridge_fixtures(tmpdir)},
        }

    r_version = subprocess.run(
        ["Rscript", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    ivreg_version = subprocess.run(
        [
            "Rscript",
            "-e",
            "cat(as.character(packageVersion('ivreg')))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    momentfit_version = subprocess.run(
        [
            "Rscript",
            "-e",
            "cat(as.character(packageVersion('momentfit')))",
        ],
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
        "method": "2sls",
        "purpose": (
            "linearmodels主リファレンス（iv.json）とは独立した実装（R: ivreg + "
            "sandwich/lmtest）によるクロスチェック用。係数・標準誤差・t値・p値・"
            "信頼区間・nobs/df_resid・R²・ロバストWald検定（f_statistic/"
            "f_p_value）・弱操作変数F統計量・Sargan（過剰識別検定、classical）・"
            "Wu-Hausman（全cov_type、clusterのみp値除く）を含む。"
            "classical以外のcov_typeの過剰識別検定（overid_statistic/overid_p_value）"
            "はR momentfitの2段階GMMのHansen J（同じ重みの種類）"
            "（iv-spec.md 3.5節・4章）"
        ),
        "generated_at": datetime.now(UTC).isoformat(),
        "r_version": r_version,
        "ivreg_version": ivreg_version,
        "sandwich_version": sandwich_version,
        "lmtest_version": lmtest_version,
        "momentfit_version": momentfit_version,
        "note": (
            'hc2/hc3も`vcovHC(type="HC2"/"HC3")`で計算し含める（本実装と数値'
            "一致することを実機確認済み、iv-spec.md 3.1節）。GMMはivregが"
            "対応していないため対象外（R momentfitによるクロスチェックは"
            "`iv_gmm_crosscheck.json`、iv-spec.md4章）。"
            "weak_instrument_f・sargan_statistic/sargan_p_valueはivregの"
            "summary(diagnostics=TRUE)が常にclassical vcovで計算する仕様のため、"
            "全cov_typeエントリで同じ値になる（実測確認済み）。just_identified"
            "シナリオはsargan_statistic/sargan_p_valueがnull（丁度識別）。"
            "本実装の2SLSのoverid_statistic/overid_p_valueはcov_typeに追従するため、"
            "classical以外のエントリにはivregに対応する検定が無く、`_run_ivreg`が"
            "momentfitの2段階GMM（weight_typeはhc0〜hc3がrobust、clusterがcluster、"
            "hacがhac）のHansen Jをoverid_statistic/overid_p_valueとして足す"
            "（hc0〜hc3は同じ値: 小標本補正・レバレッジ補正を入れない定義の確認で、"
            "momentfitがhc2/hc3の補正を持つわけではない）。丁度識別と、"
            "クラスター数が全操作変数の数より少ない場合（Sが必ず特異）はnull"
            "（後者は生成スクリプトの規則で、momentfitへの問い合わせではない）。"
            "classicalのエントリは従来どおりsargan_*だけを比較する。"
            "wu_hausman_statistic/wu_hausman_p_valueは全cov_typeで実測値を持つ"
            "（`summary(diagnostics=TRUE, vcov.=<関数>)`で本実装と同じ"
            "cov_type別のロバスト共分散を診断表に反映できることが判明、"
            "benchmark/iv/references/run_ivreg.Rのモジュールコメント参照）。"
            "ただしcluster"
            "cov_typeのみ、ivreg側のWald検定がF分布の分母自由度にクラスター数を"
            "反映しない既知の制約により、wu_hausman_p_valueがnull（statisticのみ"
            "実測値、ユーザー確認済み）。"
            "test_stats/p_values/conf_intはcoeftest()・手計算信頼区間から、"
            "nobs/df_residはnrow(df)・df_inferenceから抽出する。"
            "scale_variance_mildはscale_variance（x1*1e6, x2*1e-3、全cov_typeで"
            "ComputationError）より緩いスケール差（x1*1e2, x2*1e-1）の成功パス"
            "（generate_iv_fixtures.pyと"
            "同じ構成）。"
            "perfect_multicollinearityはここに含まない（ComputationErrorの"
            "発生確認のみ、テストコード側で対応）。cluster_g2（G=2境界の成功"
            "パス）は`docs/spec/iv-spec.md`3.7節に記録の`k_constant`"
            "取り違えバグの修正後にフィクスチャ化した。"
            "high_condition_number・moderate_multicollinearityはclusterも持つ。"
            "cardはクラスター（居住地域から作った9グループ）も持つ。three_endogは"
            "内生変数3本（k_instruments=4）。"
            "invalid_instrument・many_regressors・outlier_regressorは"
            "generate_iv_fixtures.pyの同名注記と同じ構成。"
            "multi_endog（複数内生変数、x_endog=['endog1','endog2']）は"
            "MULTI_ENDOG_SCENARIOS（baseline・just_identified・weak_instruments・"
            "heteroskedastic）ごとに持つ。"
            "benchmark/iv/datasets.pyの第一段階誤差vが内生変数ごとに独立になる"
            "よう修正した後のデータで生成（"
            "generate_iv_fixtures.pyの同名注記参照）。weak_instrument_fは"
            "内生変数名をキーにしたdict（本実装のweak_instrument_f_statistics"
            "と同じ形、benchmark/iv/references/run_ivreg.R参照）。"
            "df1（自由度1境界、n=3・x_exog=[]・x_endog=['endog1']・"
            "instruments=['z1']）は境界値・悪条件シナリオの一環。"
            "cluster cov_typeはn=3では意味のあるクラスタ数を確保できないため"
            "対象外。"
            "no_intercept（`include_intercept=False`、式の両辺に`0 +`）は"
            "baseline・just_identified・multi_endogのclassical/hc0/hc1/hac。"
            "切片なしはbaselineのみ追加でcluster、全"
            f"{len(set(NO_INTERCEPT_SCENARIOS) - IVREG_UNSUPPORTED_NO_INTERCEPT)}"
            "シナリオに追加でhc2/hc3"
            "（linearmodelsには無くivregだけの参照）。"
            "x_exog_empty（`x_exog=[]`かつ切片なし）はivregが"
            "`incorrect number of dimensions`で失敗するため含めない。"
            "no_interceptのsargan_statistic/sargan_p_valueはivregが残差の中心化TSSを"
            "使う式で切片なしだと負になりうるためnull。"
            "wooldridge.card（Wooldridge実データ、Card 1995、`generate_iv_fixtures.py`"
            "のCARD_X_EXOGと同じ構成）は"
            f"{len(NON_CLUSTER_COV_TYPES)}種のcov_typeに加え、居住地域から作った"
            "9グループのclusterも持つ。"
        ),
    }
    return fixtures


if __name__ == "__main__":
    run_fixture_cli(
        build_fixtures,
        BENCHMARKS_DIR / "iv_crosscheck.json",
        description=__doc__,
        cov_output=BENCHMARKS_DIR / "iv_cov_crosscheck.json",
        cov_purpose=(
            "R（ivreg + sandwich）による、2SLSの係数の分散共分散行列（cov_typeごと）。標準誤差のフィクスチャiv_crosscheck.jsonと同じケース。"
        ),
    )
