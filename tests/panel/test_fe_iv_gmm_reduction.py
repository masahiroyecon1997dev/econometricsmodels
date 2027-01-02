"""FE-GMM（`FEIV`）からFE-2SLS（`FEIV`）への還元の、参照（fixest・plm）との照合。

GMMは次の2つの場合にFE-2SLSと同じ量を返す。`benchmark/panel/fe_iv_gmm_cases.py`の`reduction_cases()`を、
FE-2SLSの参照（R fixest: `fe_iv.json`、R plm: `fe_iv_plm_crosscheck.json`）と比べる。

- **重みが`(Z'Z)⁻¹`の定数倍のとき**（`one_step`と`two_step`の`classical`重み）: 係数は2SLSで、共分散は
  過剰識別でも2SLSの共分散になる（サンドイッチは重みの定数倍に依らない）。FE-2SLSの全ケース
  （全シナリオ・1-way・2-way・3-way・全`cov_type`: クラスターの列・DK・信頼水準を含む）で、係数・標準誤差・
  共分散行列・z統計量（FE-2SLSのt統計量と同じ値）を比べる。Hansen Jもこのとき2SLSのSarganで、fixestの
  `e'e/n`の尺度を`(n − n_absorbed)/n`倍した`fe_iv.json`の値と一致する。
- **丁度識別のとき**: どの重みでも共分散は重みの行列に依らない。`just_identified`の1-wayの全`cov_type`で、
  `two_step`の`cluster`・`robust`重みも比べる。

丁度識別のHC2・HC3は、R `ivreg` + `sandwich`（`fe_iv_dummy_crosscheck.json`）と比べる
（`reduction_hc_cases()`。過剰識別はFE-2SLSと同じレバレッジの定義ではないので還元できない）。

`n_obs`・`df_model`・`df_resid`・吸収した効果の数（fixest）と`df_resid`（plm）も、還元した値と同じ。
R²（within・between・overall）は還元で比べられない: fixestのR²は構造残差でなく第2段階の残差で作るので、
FE-2SLSの構造残差のR²と定義が違う（`docs/guide/verification-details.md`のR²の項）。

この還元は、主リファレンス（`IVGMM`）が持たないDK・時点クラスター・入れ子のクラスターの小標本補正
（手書きのスカラー、`K`の数え方を含む）と、Hansen Jの`(n − n_absorbed)/n`の再スケールを、
fixestの値により独立に確かめる。
"""

from __future__ import annotations

import pytest
from _assertions import (
    assert_close,
    assert_cov_params_close,
    assert_dict_close,
)
from _constants import BENCHMARKS_DIR
from _fe_iv_gmm_helpers import fit_case
from _fe_iv_helpers import leaf
from _fixture_cov import load_fixtures_with_cov
from _tolerances import TOLERANCES

from benchmark.panel.fe_iv_cases import plm_cases, real_cases
from benchmark.panel.fe_iv_gmm_cases import (
    real_reduction_cases,
    reduction_cases,
    reduction_hc_cases,
)

_TOL = TOLERANCES["fe_iv_gmm_reduction"]
RTOL, ATOL = _TOL["rtol"], _TOL["atol"]

# 合成データと実データ（`real_reduction_cases()`）。
CASES = [*reduction_cases(), *real_reduction_cases()]
# plmが参照にできる`cov_type`（`plm_cases()`のキー）。
_PLM_PATHS = {case.path for case in [*plm_cases(), *real_cases("plm")]}
REFERENCES = {
    "fixest": ("fe_iv.json", lambda case: True),
    "plm": (
        "fe_iv_plm_crosscheck.json",
        lambda case: case.base.path in _PLM_PATHS,
    ),
}
# HC2・HC3の参照はR `ivreg` + `sandwich`（fixestがIVのHC2・HC3を持たず、plmは固定効果を
# 含まない定義）。ダミー変数を明示した2SLSの凍結フィクスチャで、z統計量は持たない。
HC_CASES = reduction_hc_cases()


# ── 凍結フィクスチャとの数値照合（合成データ） ────────────────────────


@pytest.fixture(scope="module")
def fixtures() -> dict[str, dict]:
    return {
        name: load_fixtures_with_cov(BENCHMARKS_DIR / file)
        for name, (file, _) in REFERENCES.items()
    }


def _cases(reference: str):
    keep = REFERENCES[reference][1]
    return [case for case in CASES if keep(case)]


class _Fe2slsLeaf:
    """FE-2SLSの葉を`leaf()`で引けるようにする（`path`はFE-2SLSのケースのもの。`cov`を渡すと、
    同じ構造の別の`cov_type`の葉を指す）。"""

    def __init__(self, case, cov: str | None = None) -> None:
        path = case.base.path
        self.path = path if cov is None else (*path[:-1], cov)
        self.is_real = case.base.is_real


def _fe_iv_leaf(fixtures: dict, case) -> dict:
    return leaf(fixtures, _Fe2slsLeaf(case))


@pytest.mark.parametrize("reference", REFERENCES)
def test_the_reference_cases_are_not_empty(reference) -> None:
    assert _cases(reference)


@pytest.mark.parametrize(
    ("reference", "case"),
    [(r, c) for r in REFERENCES for c in _cases(r)],
    ids=lambda v: v if isinstance(v, str) else v.label,
)
def test_just_identified_fe_iv_gmm_reduces_to_fe_2sls(
    fixtures, reference, case
) -> None:
    """`reduction_cases()`の全ケース（重みが`(Z'Z)⁻¹`の定数倍のとき、丁度識別のとき）の係数・標準誤差・
    z統計量・共分散行列・観測数と自由度を、FE-2SLSの参照と比べる。"""
    res = fit_case(case)
    ref = _fe_iv_leaf(fixtures[reference], case)
    label = f"{case.label}/{reference}"

    assert list(res.params) == list(ref["params"]), label
    assert_dict_close(
        res.params, ref["params"], f"{label}/params", rtol=RTOL, atol=ATOL
    )
    assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label}/std_errors",
        rtol=RTOL,
        atol=ATOL,
    )
    # z統計量はFE-2SLSのt統計量と同じ値（`β / SE`）。分布だけが違う。
    assert_dict_close(
        res.test_stats,
        ref["test_stats"],
        f"{label}/test_stats",
        rtol=RTOL,
        atol=ATOL,
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    # 自由度と観測数。GMMの`df_*`は吸収した効果の数を使い、FE-2SLSと同じ値になる。plmは`df_resid`だけを持つ。
    assert res.df_resid == ref["df_resid"], f"{label}/df_resid"
    if reference == "fixest":
        # キーが無ければ失敗させる（再生成でキーが落ちても黙って通さない）。
        assert res.n_obs == ref["n_obs"], f"{label}/n_obs"
        assert res.df_model == ref["df_model"], f"{label}/df_model"
        # 吸収した効果の数は結果の属性に無く、`df_model − 傾き係数の数`から求める（`df_model`の検査と同じ根拠）。
        assert res.df_model - len(res.params) == ref["n_absorbed"], label


@pytest.mark.parametrize(
    "case",
    [case for case in _cases("fixest") if case.spec.weight != "robust"],
    ids=lambda case: case.label,
)
def test_hansen_j_of_a_classical_weight_is_the_fe_2sls_sargan(
    fixtures, case
) -> None:
    """`one_step`と`classical`重みのHansen Jは、FE-2SLSのSargan（`fe_iv.json`の同じ構造の
    `classical`の`overid_statistic`。fixestの値に`(n − n_absorbed)/n`を掛けたもの）と同じ。
    GMMのHansen Jは重みだけで決まるので、どの`cov_type`のケースも`classical`の葉と比べる。
    丁度識別は`None`。"""
    res = fit_case(case)
    ref = leaf(fixtures["fixest"], _Fe2slsLeaf(case, "classical"))
    label = case.label

    if ref["overid_statistic"] is None:
        assert res.overid_statistic is None, label
        assert res.overid_df is None, label
        return
    assert res.overid_df == ref["overid_df"], label
    assert_close(
        res.overid_statistic,
        ref["overid_statistic"],
        f"{label}/sargan",
        rtol=RTOL,
        atol=ATOL,
    )
    assert_close(
        res.overid_p_value,
        ref["overid_p_value"],
        f"{label}/sargan_p",
        rtol=_TOL["rtol_p_value"],
        atol=_TOL["atol_p_value"],
    )


@pytest.fixture(scope="module")
def hc_fixtures() -> dict:
    return load_fixtures_with_cov(
        BENCHMARKS_DIR / "fe_iv_dummy_crosscheck.json"
    )


def test_the_hc2_hc3_reference_cases_are_not_empty() -> None:
    assert HC_CASES
    assert {c.base.cov.cov_type for c in HC_CASES} == {"hc2", "hc3"}


@pytest.mark.parametrize("case", HC_CASES, ids=lambda case: case.label)
def test_hc2_hc3_fe_iv_gmm_reduces_to_fe_2sls(hc_fixtures, case) -> None:
    """丁度識別のHC2・HC3のGMMは、どの推定方式・重みでもFE-2SLSの係数・標準誤差・共分散行列と同じ。
    参照はR `ivreg` + `sandwich`で、HC2・HC3を持つGMMのパッケージはないので、この還元が独立な参照になる。
    過剰識別は還元できない（レバレッジがFE-2SLSは`X̂`、FE-GMMは`Z̃`のハット行列で、定義が違う）。"""
    res = fit_case(case)
    ref = _fe_iv_leaf(hc_fixtures, case)
    label = f"{case.label}/ivreg"

    assert list(res.params) == list(ref["params"]), label
    assert_dict_close(
        res.params, ref["params"], f"{label}/params", rtol=RTOL, atol=ATOL
    )
    assert_dict_close(
        res.std_errors,
        ref["std_errors"],
        f"{label}/std_errors",
        rtol=RTOL,
        atol=ATOL,
    )
    assert_cov_params_close(
        res.cov_params, ref["cov_params"], label, rtol=RTOL
    )
    # フィクスチャにz統計量は無い。z統計量は`β / SE`（分布だけがFE-2SLSのtと違う）なので、
    # 参照の係数と標準誤差の比と比べる。
    assert_dict_close(
        res.test_stats,
        {k: ref["params"][k] / ref["std_errors"][k] for k in ref["params"]},
        f"{label}/test_stats",
        rtol=RTOL,
        atol=ATOL,
    )
