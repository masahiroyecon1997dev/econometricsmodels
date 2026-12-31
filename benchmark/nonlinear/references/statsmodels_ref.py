"""statsmodelsでLogit/Probitのベンチマーク値（係数・標準誤差・適合度統計量・
限界効果）を生成するスクリプト。

Logit/Probitの主リファレンスとして使用する。`benchmark/linear/references/
statsmodels_ref.py`（OLS/WLS用）と同型の設計。元々Logit専用だったが、
Probit追加にあたり`--model logit`/`--model probit`で切り替えられる
よう一般化した（`--weight-col`でOLS/WLSを切り替える`linear`系統の設計と同じ発想。
`smf.logit`/`smf.probit`のAPI形状が完全に同じで、下記の各種既知の欠落・回避策も
両モデルで同一のため、一般化の実装コストが小さいことをベンチマーク作成時に
実機確認した上でユーザー確認済み）。

**`cov_type="opg"`はstatsmodelsのdiscrete model（`Logit.fit`/`Probit.fit`）が
`cov_type`引数としてネイティブに受け付けない**（`classical`/`hc0-3`/`cluster`は
`get_robustcov_results`経由でサポートされるが、`opg`/`oim`は`GenericLikelihoodModel`系
のモデル専用で、`Logit`/`Probit`のような組み込み`DiscreteModel`では
"cov_type not recognized"エラーになる。ベンチマーク作成時に両モデルで実機確認済み）。
このため`opg`は`model.score_obs(params)`（statsmodels自身が検証済みのスコア計算）を
使い、`Σ = (Σᵢ sᵢsᵢ')⁻¹`（`nonlinear-common.md`3章の式）を手計算する。
係数自体は`cov_type`に依存しないため、`classical`でfitした`params`をそのまま使う。

**`cov_type="opg"`の限界効果はstatsmodels側では算出しない**（`get_margeff()`は
`results.cov_params()`を内部で使うが、fit済みresultsの`cov_params_default`を
事後的に上書きしてもキャッシュされた内部状態には反映されないことが実装時に
判明した。`cov_params_default`属性への代入自体は成功するが、`cov_params()`の
戻り値・`get_margeff()`の計算結果のどちらにも反映されない。原因はstatsmodels
内部のキャッシュ機構の詳細に依存し、正しく反映させるには`DiscreteMargins`の
内部関数を個別に呼び出す必要があり、統合予定のR側`marginaleffects`パッケージ
（`vcov=`引数でカスタム共分散行列を直接渡せる）の方が確実で保守しやすいため、
`opg`の限界効果クロスチェックは`benchmark/nonlinear/references/run_glm_crosscheck.R`
（`marginaleffects`）側を正とする。`generate_logit_fixtures.py`/`generate_probit_fixtures.py`の
`_meta`にもこの分担を明記する。

**`cov_type="hc1"`はstatsmodelsのdiscrete modelでは実質的に未実装**（ベンチマーク
作成時に発覚、Probitでも同じ欠落を実機確認済み）。`statsmodels.base.covtype.
get_robustcov_results`は`HC1`指定時に`getattr(self, "cov_HC1", None)`でモデル固有の
補正済みプロパティを探すが、これは`RegressionResults`（OLS等）にしか定義されておらず、
`LogitResults`/`ProbitResults`は未定義のため、補正なしの
`cov_white_simple(use_correction=False)`（`HC0`と同じ計算）に暗黙にフォールバック
する。実機確認済み（`Logit.fit(cov_type="HC0")`と`"HC1"`、`Probit.fit`の同組も
`bse`まで完全一致）。**このため`hc1`はstatsmodelsではなくR
（`sandwich::vcovHC(glm_obj, type="HC1")`、`n/(n-k)`補正を正しく適用し本実装の
式と一致）を主リファレンスとして扱う（ユーザー確認済み）**。このスクリプトの
呼び出し元（`fixtures/generate_logit_fixtures.py`/`generate_probit_fixtures.py`）は
`cov_type="hc1"`を`STATSMODELS_COV_TYPES`（`benchmark/nonlinear/constants.py`）に含めない。`fixtures/generate_logit_crosscheck_fixtures.py`/
`generate_probit_crosscheck_fixtures.py`（R側）が`hc1`の数値比較のfixtureを担う。

使用例（リポジトリルートから）:
    python -m benchmark.nonlinear.references.statsmodels_ref --model logit \\
        --dataset-source synthetic --dataset baseline --cov-type hc0

    python -m benchmark.nonlinear.references.statsmodels_ref --model probit \\
        --dataset-source synthetic --dataset baseline --cov-type hc0

    python -m benchmark.nonlinear.references.statsmodels_ref --model logit \\
        --dataset-source wooldridge --dataset mroz \\
        --formula "inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6" \\
        --cov-type hc0

`--cluster`にはデータセットに既にある列名を指定する。合成データにはグループ列が
無いため、疑似グループは`run(groups=...)`で渡す（`fixtures/generate_logit_fixtures.py`/
`generate_probit_fixtures.py`が使う）。mrozの`city`はG=2で本実装が
`InsufficientClustersForInference`として弾くため、クラスターのフィクスチャにしていない。
多クラスターの実データは`--dataset apple`（`ecolbs > 0`の2値`y`、州でG=49）を使う。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from benchmark.common import build_formula
from benchmark.common import load_frozen_dataset as _load_synthetic
from benchmark.common.load_wooldridge import load as _load_wooldridge
from benchmark.common.load_wooldridge import load_apple_adoption
from benchmark.common.reference.extract import extract_cov_params
from benchmark.common.reference.normalize import (
    normalize_cov_params,
    normalize_names,
)
from benchmark.nonlinear.constants import MARGEFF_AT


def _margeff_frame(fit_result, at: str, alpha: float) -> dict:
    sf = fit_result.get_margeff(at=at).summary_frame(alpha=alpha)
    return {
        str(name): {
            "effect": float(row.iloc[0]),
            "std_error": float(row.iloc[1]),
            "test_stat": float(row.iloc[2]),
            "p_value": float(row.iloc[3]),
            "conf_lower": float(row.iloc[4]),
            "conf_upper": float(row.iloc[5]),
        }
        for name, row in sf.iterrows()
    }


_SMF_MODEL_FN = {"logit": "logit", "probit": "probit"}


def run(
    dataset_source: str,
    dataset: str,
    formula: str | None,
    cov_type: str,
    cluster: str | None = None,
    confidence_level: float = 0.95,
    model: str = "logit",
    method: str = "newton",
    groups: Sequence | None = None,
    include_intercept: bool = True,
) -> dict:
    """1ケース分のstatsmodels結果を返す。

    `include_intercept=False`は式に`- 1`を付けて切片を落とす（パラメータ名に`const`は現れず、`log_likelihood_null`は切片のみのモデルを
    参照する）。

    `groups`は合成データにグループ列が無いときの疑似グループラベル（データ行数と同じ長さ）。
    渡すと列`_group`として付与し、`cluster`が未指定ならそれでクラスターする。
    """
    import statsmodels.formula.api as smf

    if model not in _SMF_MODEL_FN:
        raise ValueError(
            f"unknown model: {model!r}. choose from {list(_SMF_MODEL_FN)}"
        )
    smf_fit = getattr(smf, _SMF_MODEL_FN[model])

    true_beta = None
    if dataset_source == "synthetic":
        df, true_beta = _load_synthetic(model, dataset)
        pandas_df = df.to_pandas()
        if groups is not None:
            pandas_df["_group"] = list(groups)
            cluster = cluster or "_group"
        if formula is None:
            x_cols = [c for c in df.columns if c != "y"]
            formula = build_formula("y", x_cols)
    elif dataset_source == "wooldridge":
        # appleは`ecolbs > 0`の2値`y`を導出してから使う（Wooldridgeの生データには無い）。
        frame = (
            load_apple_adoption()
            if dataset == "apple"
            else _load_wooldridge(dataset)
        )
        pandas_df = frame.to_pandas()
        if formula is None:
            raise ValueError(
                "wooldridgeデータセットの場合は--formulaの指定が必須です"
            )
    else:
        raise ValueError(f"unknown dataset_source: {dataset_source!r}")

    alpha = 1.0 - confidence_level
    fit_formula = formula if include_intercept else f"{formula} - 1"

    if cov_type.lower() == "opg":
        base = smf_fit(formula=fit_formula, data=pandas_df).fit(
            disp=0, method=method
        )
        params = base.params.to_numpy()
        param_names = list(base.params.index)
        scores = base.model.score_obs(params)
        opg_cov = np.linalg.inv(scores.T @ scores)
        se = np.sqrt(np.diag(opg_cov))
        z = params / se
        from scipy import stats as _stats

        p_values = 2.0 * (1.0 - _stats.norm.cdf(np.abs(z)))
        z_crit = _stats.norm.ppf(1.0 - alpha / 2.0)
        conf_low = params - z_crit * se
        conf_high = params + z_crit * se

        raw: dict = {
            "params": dict(zip(param_names, params.tolist())),
            "std_errors": dict(zip(param_names, se.tolist())),
            "test_stats": dict(zip(param_names, z.tolist())),
            "p_values": dict(zip(param_names, p_values.tolist())),
            "conf_int": {
                name: [float(lo), float(hi)]
                for name, lo, hi in zip(param_names, conf_low, conf_high)
            },
        }
        # opgの限界効果はRクロスチェック（marginaleffects）側を正とするため
        # margeffはNoneのまま（fix_margeff=Falseで正規化対象から外す）。
        result = normalize_names(raw, stat_key="test_stats")
        result["cov_params"] = normalize_cov_params(
            {
                row: dict(zip(param_names, values))
                for row, values in zip(param_names, opg_cov.tolist())
            }
        )
        result["margeff"] = None
        model_for_stats = base
    else:
        sm_cov_type = {"classical": "nonrobust"}.get(
            cov_type.lower(), cov_type.lower()
        )
        fit_kwargs: dict = {"cov_type": sm_cov_type, "method": method}
        if sm_cov_type == "cluster":
            fit_kwargs["cov_kwds"] = {"groups": pandas_df[cluster]}

        sm_model = smf_fit(formula=fit_formula, data=pandas_df)
        fitted = sm_model.fit(disp=0, **fit_kwargs)

        ci = fitted.conf_int(alpha=alpha)
        raw = {
            "params": {
                str(k): float(v) for k, v in fitted.params.to_dict().items()
            },
            "std_errors": {
                str(k): float(v) for k, v in fitted.bse.to_dict().items()
            },
            "test_stats": {
                str(k): float(v) for k, v in fitted.tvalues.to_dict().items()
            },
            "p_values": {
                str(k): float(v) for k, v in fitted.pvalues.to_dict().items()
            },
            "conf_int": {
                str(idx): [float(row[0]), float(row[1])]
                for idx, row in ci.iterrows()
            },
            "margeff": {
                at: _margeff_frame(fitted, at, alpha) for at in MARGEFF_AT
            },
        }
        # patsy（formula API）由来の生の切片名"Intercept"を、生成時点で
        # 本実装の"const"へ正規化する（Rクロスチェック側`normalize_names`と
        # 同じ処理を生成時に揃える）。margeffの内側の
        # パラメータ名も同時に畳む（fix_margeff=True）。
        result = normalize_names(raw, stat_key="test_stats", fix_margeff=True)
        result["cov_params"] = normalize_cov_params(extract_cov_params(fitted))
        model_for_stats = fitted

    result["log_likelihood"] = float(model_for_stats.llf)
    result["log_likelihood_null"] = float(model_for_stats.llnull)
    result["lr_statistic"] = float(model_for_stats.llr)
    result["lr_p_value"] = float(model_for_stats.llr_pvalue)
    result["pseudo_r_squared"] = float(model_for_stats.prsquared)
    result["aic"] = float(model_for_stats.aic)
    result["bic"] = float(model_for_stats.bic)
    result["nobs"] = int(model_for_stats.nobs)
    result["df_model"] = float(model_for_stats.df_model)
    result["df_resid"] = float(model_for_stats.df_resid)
    result["converged"] = bool(model_for_stats.mle_retvals["converged"])
    # bfgs（lbfgsと異なりHessian近似`Hinv`のみを返す）は"iterations"キーを持たない
    # （scipy.optimize.fmin_bfgsの戻り値の都合）。他手法との反復回数比較は
    # 用途上不要なため、無い場合はNoneのまま出力する。
    n_iter = model_for_stats.mle_retvals.get("iterations")
    result["n_iter"] = int(n_iter) if n_iter is not None else None
    result["pred_table"] = model_for_stats.pred_table().tolist()

    if true_beta is not None:
        result["true_beta"] = true_beta

    import statsmodels

    result["_meta"] = {
        "reference": "statsmodels",
        "statsmodels_version": statsmodels.__version__,
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model,
        "cov_type_requested": cov_type,
        "method_requested": method,
        "confidence_level": confidence_level,
        "formula": fit_formula,
        "include_intercept": include_intercept,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["logit", "probit"], default="logit"
    )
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
    parser.add_argument("--method", default="newton")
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
        args.model,
        args.method,
        include_intercept=not args.no_intercept,
    )
    print(json.dumps(output, indent=2))
