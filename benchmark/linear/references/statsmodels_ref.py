"""statsmodelsでベンチマーク値（係数・標準誤差・適合度統計量）を生成するスクリプト。

OLS/WLSの主リファレンスとして使用する（classical/HC0-3/cluster/HAC、AIC/BIC/log-likelihood、
ロバストWald検定まで一貫してカバーできるため）。pyfixestは固定効果が絡む
Phase4以降で中心的に使う想定（`docs/spec/ols-spec.md`「テスト」参照）。
`--weight-col`を指定すると`smf.wls`を使う（WLS用、`docs/spec/wls-spec.md`
参照。分散共分散行列の計算式自体はOLSと共通でありstatsmodels側も同じ実装のため、
このスクリプト自体はOLS/WLSで分岐せず共通で使う）。

合成データは`benchmark/linear/datasets.py`を直接呼ばず、`tests/fixtures/
benchmarks/data/`に固定済みのCSVを読む（`benchmark/linear/freeze.py`参照。
ジェネレータ側のコードが将来変わっても既存フィクスチャの期待値と無言で
不整合にならないようにするため）。Wooldridgeデータは`load_wooldridge.py`経由で
都度ロードする（データの再配布ライセンスが未確認のためCSVとして固定しない。
`benchmark/linear/freeze.py`のdocstring参照）。

使用例（リポジトリルートから）:
    python -m benchmark.linear.references.statsmodels_ref --dataset-source synthetic \\
        --dataset heteroskedastic --cov-type HC1

    python -m benchmark.linear.references.statsmodels_ref --dataset-source wooldridge \\
        --dataset wage1 --formula "lwage ~ educ + exper + tenure" \\
        --cov-type cluster --cluster nearc4

    python -m benchmark.linear.references.statsmodels_ref --dataset-source synthetic \\
        --dataset baseline --cov-type classical --weight-col weight
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import polars as pl

from benchmark.common import (
    build_formula,
    extract_params_std_errors,
    hac_auto_lag,
    load_frozen_dataset,
)
from benchmark.common.load_wooldridge import load as _load_wooldridge
from benchmark.common.reference.extract import extract_cov_params
from benchmark.common.reference.normalize import (
    normalize_cov_params,
    normalize_names,
)


def _load_synthetic(dataset: str) -> tuple[pl.DataFrame, list[float]]:
    return load_frozen_dataset("synthetic", dataset)


def extract_full_fit_stats(model, confidence_level: float = 0.95) -> dict:
    """statsmodelsのfit結果から、係数・標準誤差に加えcov_type依存の検定統計量
    （t値・p値・信頼区間・ロバストWald F検定）・適合度統計量まで含めたフルの
    辞書を取り出す。`run()`本体と、クラスター専用フィクスチャ生成
    （`generate_ols_fixtures.py`の`_run_cluster_case`等）の双方で共有する
    （クラスターでもt値・p値・信頼区間まで検証するため）。

    Args:
        model: statsmodelsのfit結果（`use_t=True`でfitしたもの。呼び出し側の
            責務——`cov_type="cluster"`のとき`use_t=True`が無いと既定で
            正規分布（自由度`n-k`ではなく暗黙に無限大）を使ってしまい、
            本プロジェクトのt分布統一方針・`cluster`時の自由度`G-1`
            〔`docs/spec/ols-spec.md`「標準誤差」〕と一致しなくなる）。
        confidence_level: 信頼区間の信頼水準。

    Returns:
        `params`/`std_errors`/`test_stats`/`p_values`/`conf_int`/`r_squared`/
        `adj_r_squared`/`f_statistic`/`f_p_value`/`aic`/`bic`/
        `log_likelihood`/`nobs`/`df_resid`/`cov_params`（係数の分散共分散行列、
        `{名前: {名前: 値}}`）を含む辞書（パラメータ名の
        "Intercept"→"const"正規化済み）。
    """
    alpha = 1.0 - confidence_level
    ci = model.conf_int(alpha=alpha)

    raw: dict = {
        **extract_params_std_errors(model),
        "test_stats": {
            str(k): float(v) for k, v in model.tvalues.to_dict().items()
        },
        "p_values": {
            str(k): float(v) for k, v in model.pvalues.to_dict().items()
        },
        "conf_int": {
            str(idx): [float(row[0]), float(row[1])]
            for idx, row in ci.iterrows()
        },
    }
    # patsy（formula API）由来の生の切片名"Intercept"を、生成時点で本実装の
    # "const"へ正規化する（Rクロスチェック側`normalize_names`と同じ処理を
    # 生成時に揃える）。
    result = normalize_names(raw, stat_key="test_stats")
    result["r_squared"] = float(model.rsquared)
    result["adj_r_squared"] = float(model.rsquared_adj)
    result["f_statistic"] = float(model.fvalue)
    result["f_p_value"] = float(model.f_pvalue)
    result["aic"] = float(model.aic)
    result["bic"] = float(model.bic)
    result["log_likelihood"] = float(model.llf)
    result["nobs"] = int(model.nobs)
    result["df_resid"] = int(model.df_resid)
    # 係数の分散共分散行列。統計量のフィクスチャには含めず、`cov_fixtures`が
    # 別のJSONに分ける（`benchmark/common/cov_fixtures.py`）。
    result["cov_params"] = normalize_cov_params(extract_cov_params(model))
    return result


def run(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    cov_type: str,
    cluster: str | None = None,
    confidence_level: float = 0.95,
    weight_col: str | None = None,
    include_intercept: bool = True,
    hac_lags: int | None = None,
) -> dict:
    import statsmodels.formula.api as smf

    true_beta = None
    if dataset_source == "synthetic":
        df, true_beta = _load_synthetic(dataset)
        pandas_df = df.to_pandas()
        if formula is None:
            exclude = {"y", "weight"} | ({weight_col} if weight_col else set())
            x_cols = [c for c in df.columns if c not in exclude]
            formula = build_formula("y", x_cols)
    elif dataset_source == "wooldridge":
        pandas_df = _load_wooldridge(dataset).to_pandas()
        if formula is None:
            raise ValueError(
                "wooldridgeデータセットの場合は--formulaの指定が必須です"
            )
    else:
        raise ValueError(f"unknown dataset_source: {dataset_source!r}")

    # include_intercept=Falseのときformulaに"- 1"を付けて切片を落とす
    # （benchmark/nonlinear/fixtures/_tobit_fixtures.py::_runと同じ方式）。
    fit_formula = formula if include_intercept else f"{formula} - 1"

    sm_cov_type = {"classical": "nonrobust"}.get(
        cov_type.lower(), cov_type.lower()
    )

    # statsmodelsはcov_type="nonrobust"以外（HC0-3/cluster/HAC）でuse_t=Falseが既定
    # （p値・信頼区間に正規分布を使う）。本プロジェクトはcov_typeによらずt分布で統一する
    # 方針のため（docs/spec/ols-spec.md「標準誤差」）、
    # 明示的にuse_t=Trueを指定する。
    fit_kwargs: dict = {"cov_type": sm_cov_type, "use_t": True}
    if sm_cov_type == "cluster":
        fit_kwargs["cov_kwds"] = {"groups": pandas_df[cluster]}
    elif sm_cov_type == "hac":
        # ラグは`hac_lags`で明示しない限り本実装の自動選択式（`hac_auto_lag(n)`）に
        # 合わせ、Rクロスチェック・IVと同じラグで照合する。使ったラグは結果の
        # `hac_lag`に残す。
        hac_lag = (
            hac_lags if hac_lags is not None else hac_auto_lag(len(pandas_df))
        )
        fit_kwargs["cov_kwds"] = {"maxlags": hac_lag}

    if weight_col is not None:
        model = smf.wls(
            formula=fit_formula, data=pandas_df, weights=pandas_df[weight_col]
        ).fit(**fit_kwargs)
    else:
        model = smf.ols(formula=fit_formula, data=pandas_df).fit(**fit_kwargs)

    result = extract_full_fit_stats(model, confidence_level)
    if true_beta is not None:
        result["true_beta"] = true_beta
    if sm_cov_type == "hac":
        result["hac_lag"] = hac_lag

    import statsmodels

    result["_meta"] = {
        "reference": "statsmodels",
        "statsmodels_version": statsmodels.__version__,
        "generated_at": datetime.now(UTC).isoformat(),
        "cov_type_requested": cov_type,
        "cov_type_statsmodels": sm_cov_type,
        "confidence_level": confidence_level,
        "formula": formula,
        "include_intercept": include_intercept,
        "weighted": weight_col is not None,
        "weight_col": weight_col,
    }
    return result


def run_predict(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    new_data: dict[str, list] | None = None,
) -> dict:
    """fitted/predicted値を計算する（`run()`とは別関数。predict()の結果は
    係数のみに依存しcov_typeに依存しないため、cov_typeごとに`run()`を呼ぶ
    ループの中で重複計算・重複格納しないようにする）。

    R側`run_lm_predict_crosscheck.R`と同じ役割分担: 全シナリオで学習データに
    対する予測値（`fitted`）を返し、`new_data`指定時（baselineシナリオのみ）は
    out-of-sample予測値（`predicted`）も返す。
    """
    import statsmodels.formula.api as smf

    if dataset_source == "synthetic":
        df, _ = _load_synthetic(dataset)
        pandas_df = df.to_pandas()
        if formula is None:
            x_cols = [c for c in df.columns if c not in ("y", "weight")]
            formula = build_formula("y", x_cols)
    elif dataset_source == "wooldridge":
        pandas_df = _load_wooldridge(dataset).to_pandas()
        if formula is None:
            raise ValueError(
                "wooldridgeデータセットの場合は--formulaの指定が必須です"
            )
    else:
        raise ValueError(f"unknown dataset_source: {dataset_source!r}")

    model = smf.ols(formula=formula, data=pandas_df).fit()

    result: dict = {"fitted": [float(v) for v in model.fittedvalues]}
    if new_data is not None:
        new_pandas_df = pl.DataFrame(new_data).to_pandas()
        result["predicted"] = [float(v) for v in model.predict(new_pandas_df)]

    import statsmodels

    result["_meta"] = {
        "reference": "statsmodels",
        "statsmodels_version": statsmodels.__version__,
        "generated_at": datetime.now(UTC).isoformat(),
        "formula": formula,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-source",
        choices=["synthetic", "wooldridge"],
        default="synthetic",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--formula", default=None, help="省略時はsyntheticのy,x列から自動生成"
    )
    parser.add_argument("--cov-type", default="classical")
    parser.add_argument("--cluster", default=None)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument(
        "--weight-col", default=None, help="指定するとWLS（smf.wls）を使う"
    )
    parser.add_argument(
        "--no-intercept",
        action="store_true",
        help="指定するとinclude_intercept=False相当（formulaに'- 1'を付与）",
    )
    args = parser.parse_args()

    output = run(
        args.dataset_source,
        args.dataset,
        args.formula,
        args.cov_type,
        args.cluster,
        args.confidence_level,
        args.weight_col,
        include_intercept=not args.no_intercept,
    )
    print(json.dumps(output, indent=2))
