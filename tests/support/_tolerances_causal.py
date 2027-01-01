"""因果推論（`tests/causal/`）の許容誤差。

定数と方針は`_tolerances_common.py`を参照。
"""

from __future__ import annotations

from _tolerances_common import RTOL_MACHINE_PRECISION

CAUSAL_TOLERANCES: dict[str, dict[str, float]] = {
    # numpyの群平均の差との照合。本実装とは別の計算なので基本方針の相対誤差で比べる。
    # ATTは0になりうる比較が混ざるので、絶対誤差の下限を置く（値は1〜10の桁）。
    "did_binding": {"rtol": RTOL_MACHINE_PRECISION, "atol": 1e-12},
}
