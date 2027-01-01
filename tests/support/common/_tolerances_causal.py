"""因果推論（`tests/causal/`）の許容誤差。

定数と方針は`_tolerances_common.py`を参照。
"""

from __future__ import annotations

from _tolerances_common import RTOL_MACHINE_PRECISION

CAUSAL_TOLERANCES: dict[str, dict[str, float]] = {
    # 本実装内の不変条件と、numpyで定義式から計算した値（群平均の差、影響関数の標準誤差、
    # Wald統計量）との照合。別の計算なので基本方針の相対誤差で比べる。ATTは0になりうる比較が
    # 混ざるので、絶対誤差の下限を置く（値は1〜10の桁）。
    "did_api": {"rtol": RTOL_MACHINE_PRECISION, "atol": 1e-12},
    # R didとの照合。全ケースの相対差の実測は、p値が最大3.3e-12、ほかが最大7.1e-13
    # （event_study_covは対角成分の尺度で5.7e-14）。基準期の効果0と比べるので下限を置く
    # （0でない参照値の最小は1.5e-4で、相対誤差の幅が下限より大きい）。
    "did_reference": {"rtol": RTOL_MACHINE_PRECISION, "atol": 1e-12},
    # R fixestとのクロスチェック。相対差の実測は、p値が最大1.7e-12、ほかが最大3.8e-13。
    "did_crosscheck": {"rtol": RTOL_MACHINE_PRECISION, "atol": 1e-12},
}
