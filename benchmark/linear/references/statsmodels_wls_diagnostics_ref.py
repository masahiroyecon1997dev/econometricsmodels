"""statsmodelsでWLSの事後診断（重み付き残差での検定）のベンチマーク値を生成する。

`WLSResults.white_test()`等の主リファレンス。WLSは`sqrt(w)`倍したデータへのOLSなので、
診断は重み付き残差`sqrt(w) * u`（statsmodelsの`WLS`が計算する`wresid`）で行う。

- White・Breusch-Pagan: `het_white(wresid, exog)`・`het_breuschpagan(wresid, exog)`。
  補助回帰の説明変数`exog`は**元の**説明変数（重みを掛けない）と定数。
- Jarque-Bera: `jarque_bera(wresid)`。
- RESET: 変換後のデータ（`WLS`モデルの`wendog`・`wexog`）への`OLS`に`linear_reset`を当てる
  （`WLS`の結果に直接当てると、重みなしの`exog`・当てはめ値を使い別の値になる）。LM版は
  `linear_reset`に無いので、`OLSResults.reset_test()`の主リファレンスと同じく独立に計算する。
- Durbin-Watson: `durbin_watson(wresid)`は統計量だけ（p値はRのクロスチェック）。
- Breusch-Godfrey: **対象外**（Rのクロスチェックのみ）。`acorr_breusch_godfrey`は定数列を持たない
  モデルの補助回帰に定数を足す（`OLSResults`の切片なしのモデルと同じ定義の違い）。WLSの変換後の
  モデルは切片列が`sqrt(w)`で定数ではないため、statsmodelsは定数を足してしまい本実装
  （Rの`bgtest`・Greeneの定義）と合わない。

使用例（リポジトリルートから）:
    python -m benchmark.linear.fixtures.generate_wls_diagnostics_fixtures
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import statsmodels
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    het_white,
    linear_reset,
)
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from benchmark.linear.references.statsmodels_white_ref import (
    white_without_terms,
)


def _reset(transformed, powers: tuple[int, ...]) -> dict:
    """変換後のOLS（`transformed`）に`linear_reset`を当てた値（F版・LM版）。"""
    reset = linear_reset(
        transformed, power=list(powers), test_type="fitted", use_f=True
    )
    n = int(transformed.nobs)
    t_exog = np.asarray(transformed.model.exog)
    aug = np.column_stack(
        [t_exog] + [np.asarray(transformed.fittedvalues) ** p for p in powers]
    )
    ssr_r = float(transformed.ssr)
    ssr_u = float(sm.OLS(np.asarray(transformed.model.endog), aug).fit().ssr)
    reset_lm = n * (ssr_r - ssr_u) / ssr_r
    q = len(powers)
    return {
        "f": float(reset.fvalue),
        "f_p_value": float(reset.pvalue),
        "lm": float(reset_lm),
        "lm_p_value": float(stats.chi2.sf(reset_lm, q)),
        "df": q,
        "f_df_denom": n - t_exog.shape[1] - q,
    }


def _breusch_pagan(wresid: np.ndarray, columns: np.ndarray) -> dict:
    """補助回帰の説明変数を`columns`（重みを掛けない）と定数にしたBreusch-Pagan。"""
    aux = sm.add_constant(columns, has_constant="add")
    lm, lm_p, f, f_p = het_breuschpagan(wresid, aux, robust=True)
    lm0, lm0_p, _, _ = het_breuschpagan(wresid, aux, robust=False)
    return {
        "lm": float(lm),
        "lm_p_value": float(lm_p),
        "lm_original": float(lm0),
        "lm_original_p_value": float(lm0_p),
        "f": float(f),
        "f_p_value": float(f_p),
        "df": int(columns.shape[1]),
    }


def run_wls_diagnostics(
    df: pl.DataFrame,
    y_col: str,
    x_cols: list[str],
    weight_col: str,
    include_intercept: bool = True,
    powers: tuple[int, ...] = (2, 3),
    bp_variable_sets: dict[str, list[str]] | None = None,
    extra_reset_powers: list[tuple[int, ...]] | None = None,
    white_drop_terms: list[str] | None = None,
) -> dict:
    """WLSの重み付き残差に対する診断（Breusch-Godfreyを除く5つ）を返す。

    Args:
        df: データ。
        y_col: 被説明変数の列名。
        x_cols: 説明変数の列名。
        weight_col: 重み（analytic weight）の列名。
        include_intercept: Falseなら切片なしのモデルを当てはめる。補助回帰（White・
            Breusch-Pagan）には常に定数を含める。
        powers: RESETで足す当てはめ値の冪。
        bp_variable_sets: Noneでなければ、名前 -> `df`の列名のリスト。Breusch-Paganの補助回帰の
            説明変数を、その列（重みを掛けない）と定数にした値を`breusch_pagan_variables`に足す。
            モデルに無い列を含んでよい。
        extra_reset_powers: Noneでなければ、各冪でのRESETの値を`reset_extra_powers`（キーは`"2,4"`の形）に足す。
        white_drop_terms: Noneでなければ、Whiteの補助回帰から除く項（`inc^2`の表記）。`het_white`は
            ほぼ従属な項も残すので、指定したときは除いた補助回帰を`OLS`で当てはめる
            （`statsmodels_white_ref`、Rの`lm`のエイリアスと同じ項の集合）。
    """
    y = df[y_col].to_numpy()
    w = df[weight_col].to_numpy()
    x = df.select(x_cols).to_numpy()
    exog = sm.add_constant(x, has_constant="add") if include_intercept else x
    fit = sm.WLS(y, exog, weights=w).fit()
    wresid = np.asarray(fit.wresid)

    # 補助回帰の説明変数は元の列と定数（重みを掛けない）。
    aux = sm.add_constant(x, has_constant="add")
    if white_drop_terms:
        white_lm, white_lm_p, white_f, white_f_p = white_without_terms(
            wresid, aux, list(x_cols), white_drop_terms
        )
    else:
        white_lm, white_lm_p, white_f, white_f_p = het_white(wresid, aux)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(wresid, aux, robust=True)
    bp_lm0, bp_lm0_p, bp_f0, _ = het_breuschpagan(wresid, aux, robust=False)
    # F版は`robust`に依らない（被説明変数のスケールで`R^2`が変わらない）。
    assert abs(bp_f0 - bp_f) <= 1e-9 * abs(bp_f)

    jb, jb_p, skewness, kurtosis = jarque_bera(wresid)

    # RESET: 変換後のデータ（`sqrt(w) * y`・`sqrt(w) * X`）へのOLS。
    transformed = sm.OLS(
        np.asarray(fit.model.wendog), np.asarray(fit.model.wexog)
    ).fit()
    n = int(transformed.nobs)
    reset = _reset(transformed, powers)

    bp_variables = {
        name: {
            "columns": list(cols),
            **_breusch_pagan(wresid, df.select(cols).to_numpy()),
        }
        for name, cols in (bp_variable_sets or {}).items()
    }

    return {
        "n_obs": n,
        "white": {
            "lm": float(white_lm),
            "lm_p_value": float(white_lm_p),
            "f": float(white_f),
            "f_p_value": float(white_f_p),
        },
        "breusch_pagan": {
            "lm": float(bp_lm),
            "lm_p_value": float(bp_lm_p),
            "lm_original": float(bp_lm0),
            "lm_original_p_value": float(bp_lm0_p),
            "f": float(bp_f),
            "f_p_value": float(bp_f_p),
            "df": len(x_cols),
        },
        "jarque_bera": {
            "jb": float(jb),
            "p_value": float(jb_p),
            "skewness": float(skewness),
            "kurtosis": float(kurtosis),
        },
        "reset": reset,
        "durbin_watson": {"statistic": float(durbin_watson(wresid))},
        **(
            {"breusch_pagan_variables": bp_variables}
            if bp_variable_sets is not None
            else {}
        ),
        **(
            {
                "reset_extra_powers": {
                    ",".join(map(str, p)): {
                        "powers": list(p),
                        **_reset(transformed, p),
                    }
                    for p in extra_reset_powers
                }
            }
            if extra_reset_powers is not None
            else {}
        ),
        "_meta": {
            "reference": "statsmodels",
            "functions": (
                "WLS.wresid with het_white, het_breuschpagan, jarque_bera, "
                "durbin_watson; linear_reset on OLS(wendog, wexog)"
            ),
            "statsmodels_version": statsmodels.__version__,
            "generated_at": datetime.now(UTC).isoformat(),
            "y": y_col,
            "x": x_cols,
            "weight": weight_col,
            "include_intercept": include_intercept,
            "powers": list(powers),
        },
    }
