"""FE-2SLS（`FEIV`）の独立クロスチェック: 固定効果のダミー変数を明示した2SLS。

Frisch-Waugh-Lovellにより、固定効果をwithin変換で除いた2SLSは、固定効果のダミー変数を外生変数に
入れた2SLS（LSDV）と、傾き係数・共分散・診断が一致する。このモジュールは、`linearmodels.iv.IV2SLS`
にダミー変数を渡して本実装と同じ量を計算する。within変換（交互射影）を使わないため、本実装の
within変換・自由度の数え方（`n_absorbed`）・診断とは独立な参照になる。

## ダミーの作り方

1つ目の効果は全水準のダミー、2つ目以降は最初の水準を落とす（定数項は入れない）。ダミーの数が
`n_absorbed`（吸収した効果の数）になる。

## 比べる量と、linearmodels・本実装の定義の対応（実測で確認）

- 係数・標準誤差・共分散: `classical`は`unadjusted`・`debiased=True`、`hc1`は`robust`・`debiased=True`、
  時点クラスターは`clustered`・`debiased=True`。クラスターは**1-wayの個体FE × 時点クラスター**だけ
  （固定効果がクラスターに入れ子にならない）。個体クラスターや2-wayでは、本実装がクラスターに入れ子の
  効果を`K`から除く（`K.fixef = "nonnested"`）ため、ダミーを全て数えるlinearmodelsと`K`が違う。
- HC2・HC3: linearmodelsに無いため、ダミーを外生変数に入れた`ivreg` + `sandwich::vcovHC`（`_ivreg_hc`。
  定数項なし）が参照。レバレッジはダミー込みの`X̂`のハット行列の対角で、numpyで書いたダミー変数2SLS
  （`_numpy_hc`）と1e-9以内で一致することを生成時に確かめる。
- HC2・HC3のKleibergen-Paap（rk LMとrk Wald F）: どのパッケージも計算しないので、`benchmark/iv/references/
  kp_oracle.py`の手計算（`_kp_oracle`）が唯一の参照で、独立な参照ではない。linearmodelsが計算する`hc1`・
  クラスターと、fixestの第一段階のWald F（内生変数が1個のHC2・HC3）との一致を先に確かめてある。
- 過剰識別（`classical`はSargan）: linearmodelsの`sargan`は`e'e/n`の尺度（fixestと同じ）。本実装は
  `e'e/(n − n_absorbed)`なので、`本実装 = linearmodelsの値 × (n − n_absorbed) / n`の関係にある
  （分子はFWLで同じ）。
- 過剰識別（`hc1`）: `wooldridge_overid`（ロバストなscore検定）に`(n − n_absorbed) / n`を掛けた値。
  score検定はダミーを入れても、within変換後の2段階GMMのHansen Jと代数的に同じ量になる。
- 過剰識別（クラスター）: linearmodelsのscore検定にクラスター版が無いため、numpyで書いた
  ダミー変数のscore検定（`_cluster_score_overid`。補正は掛けない）。この検定は`K`に依らないので、
  クラスターの全ケースを比べる（`run_cluster_overid`）。
- Wu-Hausman: `wooldridge_regression.stat / 内生変数の数`が本実装のF統計量（補助回帰の
  Wald統計量を内生変数の数で割ったもの）。`wu_hausman()`は別の定式化で一致しない。
- 部分F・Cragg-Donald・Kleibergen-Paap: `first_stage`の`diagnostics["f.stat"]`（本実装の部分Fは
  `cov_type`によらず等分散なので、classicalのケースだけに置く）・`cragg_donald_f`・
  `kleibergen_paap`（rk LM）・`kleibergen_paap_f`（rk Wald F）。**linearmodelsの`robust`のFは本実装の
  `hc1`、`robust`のLMは`hc0`に対応する**（本実装に`hc0`は無いため、`hc1`ではLMを比べない）。
- 有効F: `benchmark/iv/references/mop_oracle.py`（論文の式だけから書いた独立実装）にダミーを外生変数
  として渡す（`n_absorbed = 0`）。内生変数が1個のときだけ。HC2・HC3の有効Fもここが参照になる。
- R²: `PanelOLS._rsquared(params)`（非公開メソッド。構造係数を渡すと構造残差ベースのR²を返す。
  返り値の順は`(overall, within, between)`）。2-wayのwithinは、linearmodelsが個体だけを除く別定義のため
  使えず、ダミー射影による構造残差ベースの手計算（`_two_way_within_r_squared`）を置く。3-wayは
  `PanelOLS`が扱えないためR²を置かない。
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS
from scipy import stats

from benchmark.common.reference.extract import cov_frame_to_dict
from benchmark.iv.references import kp_oracle
from benchmark.iv.references import mop_oracle as mop
from benchmark.iv.references.r import run_ivreg_r
from benchmark.panel.fe_iv_cases import Case

# linearmodelsの`cov_type`・`debiased`への対応（`hc2`・`hc3`はnumpyで計算する）。
_LM_COV = {
    "classical": {"cov_type": "unadjusted", "debiased": True},
    "hc1": {"cov_type": "robust", "debiased": True},
}
_MOP_COV = {
    "classical": "classical",
    "hc1": "hc1",
    "hc2": "hc2",
    "hc3": "hc3",
    "cluster": "cluster",
}


def n_absorbed_count(df: pd.DataFrame, effects: tuple[str, ...]) -> int:
    """吸収した効果の数（本実装・fixestの数え方）: `Σ n_d − (K − 1)`。

    連結成分が複数あってダミー行列がランク落ちしても、成分の数は引かない（`dummy_matrix`が落とす
    冗長な列の数だけ、ダミーの列数より多い）。
    """
    return sum(df[name].nunique() for name in effects) - (len(effects) - 1)


def n_dropped_dummies(df: pd.DataFrame, effects: tuple[str, ...]) -> int:
    """`dummy_matrix`が落とした冗長な列の数（連結成分が複数のときだけ正）。"""
    return n_absorbed_count(df, effects) - dummy_matrix(df, effects).shape[1]


def _independent_columns(columns: np.ndarray) -> np.ndarray:
    """列の張る空間を変えずに残す列の添字（ピボット付きQRで冗長な列を除く。元の並びを保つ）。"""
    _, r, pivots = scipy.linalg.qr(columns, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    rank = int(
        (diag > diag[0] * max(columns.shape) * np.finfo(float).eps).sum()
    )
    return np.sort(pivots[:rank])


def dummy_matrix(df: pd.DataFrame, effects: tuple[str, ...]) -> pd.DataFrame:
    """固定効果のダミー変数（1つ目は全水準、2つ目以降は最初の水準を落とす）。

    個体と時点のつながりが複数の連結成分に分かれると、2つ目以降のダミーが1つ目のダミーの和と
    重なってランク落ちする（成分ごとに1列）。linearmodels・`ivreg`は階数不足を受け付けないので、
    冗長な列を落とす。落とした列の数は`n_absorbed_count`との差で、自由度の補正（`run_dummy_2sls`）に使う。
    """
    parts = []
    for i, name in enumerate(effects):
        dm = pd.get_dummies(df[name], prefix=name, dtype=float)
        parts.append(dm.iloc[:, 1:] if i else dm)
    dummies = pd.concat(parts, axis=1)
    keep = _independent_columns(dummies.to_numpy())
    return dummies.iloc[:, keep] if len(keep) < dummies.shape[1] else dummies


def _numpy_hc(
    y: np.ndarray,
    exog: np.ndarray,
    endog: np.ndarray,
    inst: np.ndarray,
    dummies: np.ndarray,
    variant: str,
) -> dict:
    """ダミー変数を入れた2SLSのHC2・HC3共分散（numpy）。`X̂`のハット行列の対角を
    レバレッジに使い、構造残差で`bread · Σ w_i x̂_i x̂_i' · bread`を作る。"""
    x_full = np.hstack([exog, endog, dummies])
    z_full = np.hstack([exog, inst, dummies])
    proj = z_full @ np.linalg.solve(z_full.T @ z_full, z_full.T)
    x_hat = proj @ x_full
    bread = np.linalg.inv(x_hat.T @ x_hat)
    beta = bread @ x_hat.T @ y
    e = y - x_full @ beta
    hat = np.einsum("ij,jk,ik->i", x_hat, bread, x_hat)
    weight = e**2 / (1.0 - hat) ** (1 if variant == "hc2" else 2)
    cov = bread @ (x_hat.T * weight) @ x_hat @ bread
    return {"params": beta, "cov": cov, "df_resid": len(y) - x_full.shape[1]}


def _ivreg_hc(
    df: pd.DataFrame, case: Case, dummies: pd.DataFrame, variant: str
) -> dict:
    """ダミー変数を入れた2SLSのHC2・HC3共分散（R `ivreg` + `sandwich::vcovHC`）。

    `ivreg`はダミーを外生変数に入れ、定数項は入れない（1つ目の効果が全水準のダミーを持つため）。
    `vcovHC`のレバレッジは第二段階OLS（`X̂`）のもので、本実装と同じ定義。
    """
    named = dummies.set_axis(
        [f"fe_dummy_{i}" for i in range(dummies.shape[1])], axis=1
    )
    exog = [*case.x_exog, *named.columns]
    formula = (
        f"y ~ {' + '.join([*exog, *case.x_endog])} - 1"
        f" | {' + '.join([*exog, *case.instruments])} - 1"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.csv"
        pd.concat([df, named], axis=1).to_csv(path, index=False)
        return run_ivreg_r(path, formula, variant)


def _kp_oracle(
    df: pd.DataFrame, case: Case, exog: pd.DataFrame, variant: str
) -> dict:
    """HC2・HC3のKleibergen-Paapのrk LMとrk Wald F（手計算。`kp_oracle`のモジュールdoc）。

    パッケージが計算しないので、独立な参照は無い。`kp_oracle`は、linearmodelsが計算する`hc1`・
    クラスターと、fixestの第一段階のWald F（内生変数が1個のHC2・HC3）との一致を
    `tests/panel/test_fe_iv_kp_oracle.py`で確かめている。
    """
    kp = kp_oracle.kleibergen_paap(
        df[list(case.x_endog)].to_numpy(dtype=float),
        exog.to_numpy(dtype=float),
        df[list(case.instruments)].to_numpy(dtype=float),
        variant,
    )
    return {
        "rk_lm_statistic": kp.rk_lm_statistic,
        "rk_lm_df": kp.rk_lm_df,
        "rk_lm_p_value": kp.rk_lm_p_value,
        "rk_wald_f": kp.rk_wald_f,
    }


def _cluster_score_overid(
    exog: np.ndarray,
    endog: np.ndarray,
    inst: np.ndarray,
    resid: np.ndarray,
    groups: np.ndarray,
) -> float:
    """クラスターに頑健なscore検定の統計量（numpy）。

    追加の操作変数（後ろの`操作変数の数 − 内生変数の数`本）を`X̂`に回帰した残差`r`と構造残差の積
    `s_i = e_i r_i`をクラスターごとに足し、`(Σs)' (Σ_g s_g s_g')⁻¹ (Σs)`を作る。

    Args:
        exog: 固定効果のダミーを含む外生変数。
        endog: 内生変数。
        inst: 除外操作変数。
        resid: 2SLSの構造残差。
        groups: クラスターのラベル。
    """
    z = np.hstack([exog, inst])
    x_hat = np.hstack([exog, z @ np.linalg.lstsq(z, endog, rcond=None)[0]])
    extra = inst[:, endog.shape[1] :]
    r = extra - x_hat @ np.linalg.lstsq(x_hat, extra, rcond=None)[0]
    scores = r * resid[:, None]
    _, codes = np.unique(groups, return_inverse=True)
    summed = np.zeros((codes.max() + 1, scores.shape[1]))
    np.add.at(summed, codes, scores)
    total = scores.sum(axis=0)
    return float(total @ np.linalg.solve(summed.T @ summed, total))


def _two_way_within_r_squared(
    df: pd.DataFrame,
    case: Case,
    resid: np.ndarray,
) -> float:
    """2-wayのwithin R²: `1 − e'e / ỹ'ỹ`（`ỹ`はダミーへの射影で固定効果を除いた`y`）。"""
    d = dummy_matrix(df, case.effects).to_numpy()
    y = df["y"].to_numpy()
    y_tilde = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
    return 1.0 - float(resid @ resid) / float(y_tilde @ y_tilde)


def _r_squared(
    df: pd.DataFrame, case: Case, params: dict, resid: np.ndarray
) -> dict:
    """within・between・overallのR²（1-way・2-way。3-wayは`None`）。"""
    if len(case.effects) > 2:
        return {}
    pdf = df.copy()
    pdf["_t"] = pdf["time"].astype("category").cat.codes
    pdf = pdf.set_index(["entity", "_t"])
    names = [*case.x_endog, *case.x_exog]
    kwargs = {"entity_effects": True}
    if len(case.effects) == 2:
        kwargs["time_effects"] = True
    model = PanelOLS(pdf["y"], pdf[names], **kwargs)
    beta = np.array([[params[n]] for n in names])
    overall, within, between = model._rsquared(beta)
    if len(case.effects) == 2:
        within = _two_way_within_r_squared(df, case, resid)
    return {
        "r_squared_within": float(within),
        "r_squared_between": float(between),
        "r_squared_overall": float(overall),
    }


def _effective_f(
    df: pd.DataFrame,
    case: Case,
    dummies: pd.DataFrame,
    cov: str,
    extra: int = 0,
) -> dict:
    """有効F（MOPの論文の式だけから書いた独立実装）。内生変数が1個のときだけ。

    `extra`は、落としたダミーの列数（`dummy_matrix`）。小標本係数の吸収したパラメータ数に足して、
    本実装・fixestの数え方に揃える。HC2・HC3に小標本係数は無い（`mop_oracle`が`n_absorbed > 0`を
    受け付けない）ので、`extra`を渡さない。
    """
    if len(case.x_endog) != 1:
        return {}
    x_exog = pd.concat([df[list(case.x_exog)], dummies], axis=1).to_numpy()
    cluster = case.cov.cluster if cov == "cluster" else None
    rf = mop.reduced_form(
        df["y"].to_numpy(),
        df[case.x_endog[0]].to_numpy(),
        x_exog,
        df[list(case.instruments)].to_numpy(),
        _MOP_COV[cov],
        n_absorbed=extra if cov in ("classical", "hc1", "cluster") else 0,
        groups=df[cluster].to_numpy() if cluster else None,
    )
    # 使うのは`f_eff`だけ。極小標本（`df1_boundary`）では臨界値の計算の途中で`sqrt`が警告を出すが、
    # `f_eff`が有限であることを確かめてから使う。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f_eff = float(mop.mop_effective_f(rf).f_eff)
    if not np.isfinite(f_eff):
        raise ValueError(f"effective F is not finite: {case.label}")
    return {"effective_f": f_eff}


def _wu_hausman(res, q: int, extra: int) -> float:
    """Wu-Hausmanの`F`（`wooldridge_regression.stat`を内生変数の数で割る）。

    統計量は補助回帰の小標本補正（残差自由度`d = n − p`の`1/d`倍、ロバストは`n/(n − p)`倍）に
    比例する。補助回帰の列は構造式の列に内生変数の残差`q`本を足したもので、残差自由度は
    `res.df_resid − q`。落としたダミーの`extra`列の分だけ、本実装の数え方（自由度が`extra`少ない）に直す。
    """
    stat = float(res.wooldridge_regression.stat)
    if extra == 0:
        return stat / q
    d = res.df_resid - q
    return stat * (d - extra) / d / q


def run_dummy_2sls(df: pd.DataFrame, case: Case) -> dict:
    """ダミー変数を明示した2SLSの係数・共分散・診断を返す。

    Args:
        df: データ（`entity`・`time`・`y`と、`case`の列）。
        case: ケース。`case.cov`は`classical`・`hc1`・`hc2`・`hc3`・時点クラスター
            （1-wayの個体FEだけ）のいずれか。

    Returns:
        `params`・`std_errors`・`cov_params`・`df_resid`・`n_absorbed`と、診断
        （Sargan・Wu-Hausman・部分F・Cragg-Donald・KP・有効F・R²）。診断は`hc2`・`hc3`では
        有効Fだけ。
    """
    cov = case.cov
    dummies = dummy_matrix(df, case.effects)
    n = len(df)
    n_absorbed = n_absorbed_count(df, case.effects)
    # 連結成分が複数あると冗長なダミーを落とすため、本実装・fixestの数え方より自由度が`extra`多くなる。
    extra = n_absorbed - dummies.shape[1]
    exog = pd.concat([df[list(case.x_exog)], dummies], axis=1)
    endog = df[list(case.x_endog)]
    inst = df[list(case.instruments)]
    slopes = [*case.x_exog, *case.x_endog]

    if cov.cov_type in ("hc2", "hc3"):
        k = len(slopes)
        oracle = _numpy_hc(
            df["y"].to_numpy(),
            df[list(case.x_exog)].to_numpy(),
            endog.to_numpy(),
            inst.to_numpy(),
            dummies.to_numpy(),
            cov.cov_type,
        )
        ref = _ivreg_hc(df, case, dummies, cov.cov_type)
        cov_mat = pd.DataFrame(
            [[ref["cov_params"][a][b] for b in slopes] for a in slopes],
            index=slopes,
            columns=slopes,
        )
        # 2つの独立実装（Rの`ivreg`と、numpyの手計算）が一致することを生成時に確かめる。
        np.testing.assert_allclose(
            cov_mat.to_numpy(), oracle["cov"][:k, :k], rtol=1e-9
        )
        assert ref["df_resid"] == oracle["df_resid"], case.label
        # HC2・HC3は自由度の補正を持たないので、共分散は落とした列の影響を受けない。
        return {
            "params": {name: float(ref["params"][name]) for name in slopes},
            "std_errors": {
                name: float(ref["std_errors"][name]) for name in slopes
            },
            "cov_params": cov_frame_to_dict(cov_mat),
            "df_resid": int(ref["df_resid"]) - extra,
            "n_absorbed": n_absorbed,
            **_kp_oracle(df, case, exog, cov.cov_type),
            **_effective_f(df, case, dummies, cov.cov_type, extra),
        }

    model = IV2SLS(df["y"], exog, endog, inst)
    if cov.cov_type == "cluster":
        fit_kwargs = {
            "cov_type": "clustered",
            "clusters": df[cov.cluster],
            "debiased": True,
        }
    else:
        fit_kwargs = _LM_COV[cov.cov_type]
    res = model.fit(**fit_kwargs)
    first = res.first_stage
    # `debiased=True`の小標本補正（`classical`は`n − p`、`hc1`は`n/(n − p)`の`p`）を、落とした列の分だけ
    # 本実装の数え方（`p`に`extra`を足す）に直す。クラスターは1-wayだけで`extra = 0`。
    df_scale = res.df_resid / (res.df_resid - extra) if extra else 1.0
    # 第一段階のF（Cragg-Donaldなど）の分母の自由度`n − 外生変数の列 − 除外操作変数`の補正。
    d_first = n - exog.shape[1] - len(case.instruments)
    f_scale = (d_first - extra) / d_first if extra else 1.0
    cov_params = res.cov.loc[slopes, slopes] * df_scale
    std_errors = (
        res.std_errors
        if not extra
        else pd.Series(np.sqrt(np.diag(cov_params)), index=slopes)
    )
    q = len(case.x_endog)
    df_inst = len(case.instruments)
    result: dict = {
        "params": {name: float(res.params[name]) for name in slopes},
        "std_errors": {name: float(std_errors[name]) for name in slopes},
        "cov_params": cov_frame_to_dict(cov_params),
        "df_resid": int(res.df_resid) - extra,
        "n_absorbed": n_absorbed,
        "wu_hausman_statistic": _wu_hausman(res, q, extra),
        "cragg_donald_f": float(first.cragg_donald_f) * f_scale,
        "rk_wald_f": float(first.kleibergen_paap_f) * f_scale,
        **_effective_f(df, case, dummies, cov.cov_type, extra),
    }
    if cov.cov_type != "hc1":
        # linearmodelsの`robust`のLMはHC0基準で、本実装にHC0は無いため、hc1には置かない。
        result["rk_lm_statistic"] = float(first.kleibergen_paap.stat)
        result["rk_lm_p_value"] = float(first.kleibergen_paap.pval)
    if cov.cov_type == "classical":
        # 部分Fは本実装では`cov_type`によらず等分散。linearmodelsの`diagnostics`は
        # モデルの`cov_type`に従う頑健Fを返すため、classicalのケースだけに置く。
        result["weak_instrument_f"] = {
            name: float(first.diagnostics.loc[name, "f.stat"]) * f_scale
            for name in case.x_endog
        }
    overid = df_inst - q
    if overid > 0:
        # `classical`・`hc1`は、`n`で割った尺度を本実装の`n − n_absorbed`の尺度に直す。クラスターは
        # 直さない（モジュールdoc）。
        scale = (n - n_absorbed) / n
        if cov.cov_type == "classical":
            stat = float(res.sargan.stat) * scale
        elif cov.cov_type == "hc1":
            stat = float(res.wooldridge_overid.stat) * scale
        else:
            stat = _cluster_score_overid(
                exog.to_numpy(dtype=float),
                endog.to_numpy(dtype=float),
                inst.to_numpy(dtype=float),
                np.asarray(res.resids, dtype=float),
                df[cov.cluster].to_numpy(),
            )
        result["overid_statistic"] = stat
        result["overid_p_value"] = float(stats.chi2.sf(stat, overid))
        result["overid_df"] = overid
    else:
        result["overid_statistic"] = None
        result["overid_p_value"] = None
        result["overid_df"] = None
    residuals = np.asarray(res.resids, dtype=float)
    result.update(_r_squared(df, case, result["params"], residuals))
    return result


def run_cluster_overid(df: pd.DataFrame, case: Case) -> dict:
    """クラスターの過剰識別検定の参照: ダミー変数を明示した2SLS（numpy）のscore検定。

    Args:
        df: データ（`entity`・`time`・`y`と、`case`の列）。
        case: `cov_type="cluster"`の過剰識別のケース。

    Returns:
        `overid_statistic`・`overid_p_value`・`overid_df`。
    """
    exog = np.hstack(
        [
            df[list(case.x_exog)].to_numpy(dtype=float),
            dummy_matrix(df, case.effects).to_numpy(),
        ]
    )
    endog = df[list(case.x_endog)].to_numpy(dtype=float)
    inst = df[list(case.instruments)].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    z = np.hstack([exog, inst])
    x = np.hstack([exog, endog])
    x_hat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    beta = np.linalg.lstsq(x_hat, y, rcond=None)[0]
    stat = _cluster_score_overid(
        exog, endog, inst, y - x @ beta, df[case.cov.cluster].to_numpy()
    )
    overid = inst.shape[1] - endog.shape[1]
    return {
        "overid_statistic": stat,
        "overid_p_value": float(stats.chi2.sf(stat, overid)),
        "overid_df": overid,
    }
