"""HAC型の共分散のカーネル（Parzen・QS）のlinearmodelsリファレンスで、OLS・WLSとIV（2SLS）が
共有する推論の組み立て。

linearmodelsは共分散行列の独立な参照で、t統計量・p値・信頼区間・全体のF統計量はここで
本実装の規約（`t(n - k)`・`F(q, n - k)`）から計算し直す。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from benchmark.common.reference.extract import cov_frame_to_dict


def t_inference(
    params: pd.Series, cov: pd.DataFrame, df_resid: int
) -> tuple[dict, float, int]:
    """係数の共分散`cov`から、`t(df_resid)`の推論と全体のWaldの`F = b'V^-1 b / q`を作る。

    `cov`の行・列は`params`と同じ順で、定数項は`const`。戻り値は
    `(係数の推論のdict, F, q)`。
    """
    se = pd.Series(np.sqrt(np.diag(cov.to_numpy())), index=params.index)
    test_stats = params / se
    crit = stats.t.ppf(0.975, df_resid)
    slopes = [name for name in params.index if name != "const"]
    b = params[slopes].to_numpy()
    v = cov.loc[slopes, slopes].to_numpy()
    q = len(slopes)
    f_statistic = float(b @ np.linalg.solve(v, b)) / q
    inference = {
        "params": {k: float(value) for k, value in params.items()},
        "std_errors": {k: float(value) for k, value in se.items()},
        "cov_params": cov_frame_to_dict(cov),
        "test_stats": {k: float(value) for k, value in test_stats.items()},
        "p_values": {
            k: float(2 * stats.t.sf(abs(value), df_resid))
            for k, value in test_stats.items()
        },
        "conf_int": {
            k: [
                float(params[k] - crit * se[k]),
                float(params[k] + crit * se[k]),
            ]
            for k in params.index
        },
    }
    return inference, f_statistic, q
