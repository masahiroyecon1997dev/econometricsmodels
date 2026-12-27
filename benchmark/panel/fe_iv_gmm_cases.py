"""FE-GMM（`FEIV`）のフィクスチャのケース定義。

フィクスチャを生成するスクリプト（`fixtures/generate_fe_iv_gmm_*.py`）と、それを読むテスト
（`tests/panel/test_fe_iv_gmm_*.py`）が同じ定義を使う（ケースのキーが生成側とテスト側でずれないように、
ここを唯一の定義元にする）。データのシナリオ・固定効果・`cov_type`のケースは、FE-2SLSと共通の
`fe_iv_cases.py`（`Case`・`CovCase`）を土台にする。

1つのケース（`GmmCase`）は、FE-2SLSのケース（`base`）に、推定方式と重みの種類（`GmmSpec`）を加えたもの。
フィクスチャのJSONでの`path`は、`base`の`path`の末尾の`cov`の前に`GmmSpec.key`を挟んだ並び:

- `<scenario>/<spec>/<cov>`: 1-way。
- `two_way/<scenario>/<spec>/<cov>`: 2-way。
- `three_way/<spec>/<cov>`: 3-way。
- `x_exog_empty/<spec>/<cov>`・`confidence_level/<spec>/<cov>`: `baseline`で`x_exog=[]`・信頼水準0.90。

C統計量のケース（`CStatCase`）は、`<構造>/<weight>/<test>`で指す（`<test>`は検定する変数・操作変数）。

## `cluster`の共有

`FEIVOptions.cluster`は`cov_type="cluster"`と`gmm_weight_type="cluster"`で共有する（どちらかが使うなら
必須）。`cov_type="cluster"`のケースは`cov.cluster`が、そうでないケースは`entity`が、重みの
クラスターにもなる。
"""

from __future__ import annotations

from typing import NamedTuple

from benchmark.panel.fe_iv_cases import (
    CLUSTER_REGION_UNEVEN,
    HC2,
    HC3,
    Case,
    CovCase,
    _dimensions,
    case_columns,
    dummy_cases,
    fixest_cases,
    overid_df2_cases,
    real_cases,
)

# 反復GMMの最大回数。線形の`IVGMM`の`iter_limit`と同じ意味（初期推定を数える）。
ITERATED_MAX_ITER = 3
# これ以下の収束判定は効かせない（最大回数まで回す）。実装の絶対下限（1e-8）は残る。
ITERATED_TOL = 1e-300


class GmmSpec(NamedTuple):
    """推定方式と重みの種類。`weight`は`None`（`one_step`は重み行列を使わない）・
    `classical`・`robust`・`cluster`。`max_iter`は`iterated`だけ。"""

    key: str
    gmm_type: str
    weight: str | None
    max_iter: int | None = None

    @property
    def iter_limit(self) -> int:
        """`IVGMM.fit`の`iter_limit`（初期推定を数えた推定の回数）。"""
        if self.gmm_type == "one_step":
            return 1
        if self.gmm_type == "two_step":
            return 2
        assert self.gmm_type == "iterated", "cue has no iteration limit"
        assert self.max_iter is not None
        return self.max_iter


ONE_STEP = GmmSpec("one_step", "one_step", None)
TWO_STEP_CLASSICAL = GmmSpec("two_step_classical", "two_step", "classical")
TWO_STEP_ROBUST = GmmSpec("two_step_robust", "two_step", "robust")
# 基準の推定（`gmm_type="two_step"`・重み`cluster`）。
TWO_STEP_CLUSTER = GmmSpec("two_step_cluster", "two_step", "cluster")
ITERATED = GmmSpec(
    "iterated3", "iterated", "cluster", max_iter=ITERATED_MAX_ITER
)

ITERATED_ROBUST = GmmSpec(
    "iterated3_robust", "iterated", "robust", max_iter=ITERATED_MAX_ITER
)

# 連続更新GMM（`gmm_type="cue"`）。`iter_limit`は無い（最適化は参照側の既定）。
CUE_CLASSICAL = GmmSpec("cue_classical", "cue", "classical")
CUE_ROBUST = GmmSpec("cue_robust", "cue", "robust")
CUE_CLUSTER = GmmSpec("cue_cluster", "cue", "cluster")
CUE_SPECS = (CUE_CLASSICAL, CUE_ROBUST, CUE_CLUSTER)

ALL_SPECS = (
    ONE_STEP,
    TWO_STEP_CLASSICAL,
    TWO_STEP_ROBUST,
    TWO_STEP_CLUSTER,
    ITERATED,
    ITERATED_ROBUST,
)
# 重みの種類を変えた比較で使う（既定の`TWO_STEP_CLUSTER`以外）。
OTHER_SPECS = (
    ONE_STEP,
    TWO_STEP_CLASSICAL,
    TWO_STEP_ROBUST,
    ITERATED,
    ITERATED_ROBUST,
)

# 係数・標準誤差を全ての`cov_type`で調べる基本の3つ。
BASIC_COVS = ("classical", "hc1", "cluster")

# 全ての`cov_type`（クラスターの列・DKのバンド幅・HC2・HC3）と、全ての重みを調べる構造。
# 構造は`(base.path[:-1])`で指す。
_FULL_STRUCTURES = (
    ("baseline",),
    ("just_identified",),
    ("unbalanced",),
    ("two_way", "baseline"),
    ("two_way", "unbalanced"),
    ("two_way", "unbalanced_disconnected"),
    ("two_way", "df1_boundary_two_way"),
    ("three_way",),
)
# クラスター重みの反復GMM（`ITERATED`）を作らない構造。`df1_boundary_two_way`（3個体）はクラスター数が
# モーメント条件の数と同じで`J`が係数に依らないので、本実装は`ValidationError`にする
# （反復は`ITERATED_ROBUST`で調べる）。
_ITERATED_CLUSTER_EXCLUDED = (("two_way", "df1_boundary_two_way"),)


def _specs_for(case: Case, specs: tuple[GmmSpec, ...]) -> list[GmmSpec]:
    """`specs`のうち、`case`の構造で本実装が受け付けるもの。"""
    return [
        spec
        for spec in specs
        if not (
            spec == ITERATED and case.path[:-1] in _ITERATED_CLUSTER_EXCLUDED
        )
    ]


# 重みと推定方式の全部を調べる構造。
_SWEEP_STRUCTURES = (
    ("baseline",),
    ("multi_endog",),
    ("unbalanced",),
    ("two_way", "baseline"),
    ("two_way", "unbalanced"),
    ("two_way", "unbalanced_disconnected"),
    ("two_way", "df1_boundary_two_way"),
    ("three_way",),
)
# 主リファレンスで、既定以外の重みと推定方式を調べる構造。`_SWEEP_STRUCTURES`に、時点が多く個体が少ない
# `long_panel`（20時点・12個体）を足す。C統計量・`ivreg2r`のケースは`_SWEEP_STRUCTURES`のまま。
_PRIMARY_SWEEP_STRUCTURES = (*_SWEEP_STRUCTURES, ("long_panel",))
# 独立クロスチェック（momentfit）の構造。
_CROSSCHECK_STRUCTURES = (
    ("baseline",),
    ("long_panel",),
    ("unbalanced",),
    ("two_way", "baseline"),
    ("two_way", "unbalanced"),
    ("two_way", "unbalanced_disconnected"),
    ("two_way", "df1_boundary_two_way"),
    ("three_way",),
)
# 既定以外の重みと推定方式でも、全ての`cov_type`を調べる構造。
_FULL_SPEC_STRUCTURES = (("baseline",), ("two_way", "baseline"))
_FULL_SPEC_COVS_SPECS = (TWO_STEP_ROBUST, TWO_STEP_CLASSICAL, ONE_STEP)
# HC2・HC3を追加で調べるシナリオ（1-way）。レバレッジが極端なもの（外れ値）、標本が小さいもの、
# 時点が少ないもの、悪条件のもの。`df1_boundary`（4個体×2時点）は入れない: レバレッジが1に近く、
# `1/(1 - h)²`が丸め誤差を増幅して、Waldが2e-7ずれる（標準誤差は3e-11）。
_HC_SCENARIOS = (
    ("outlier_regressor",),
    ("small_n",),
    ("short_panel",),
    ("high_condition_number",),
)


class GmmCase(NamedTuple):
    """フィクスチャの1ケース。`base`はFE-2SLSのケース（データ・固定効果・変数・`cov_type`）。"""

    base: Case
    spec: GmmSpec

    @property
    def path(self) -> tuple[str, ...]:
        return (*self.base.path[:-1], self.spec.key, self.base.cov.key)

    @property
    def label(self) -> str:
        return "/".join(self.path)

    @property
    def structure(self) -> tuple[str, ...]:
        return self.base.path[:-1]

    @property
    def cluster(self) -> str | None:
        """`cluster`オプション（共有。`cov_type="cluster"`ならその列、そうでなければ`entity`）。
        重みも共分散もクラスターを使わないときは`None`。"""
        cov = self.base.cov
        if cov.cov_type == "cluster":
            return cov.cluster
        if self.spec.weight == "cluster":
            return self.base.effects[0]
        return None


def _gmm(case: Case, spec: GmmSpec) -> GmmCase:
    return GmmCase(case, spec)


def _by_structure(
    structures: tuple[tuple[str, ...], ...],
) -> dict[tuple[str, ...], list[Case]]:
    grouped: dict[tuple[str, ...], list[Case]] = {}
    for case in fixest_cases():
        if case.path[:-1] in structures:
            grouped.setdefault(case.path[:-1], []).append(case)
    return grouped


def _with_cov(case: Case, cov: CovCase) -> Case:
    return case._replace(path=(*case.path[:-1], cov.key), cov=cov)


def primary_cases() -> list[GmmCase]:
    """主リファレンス（`linearmodels.IVGMM`をwithin変換後のデータに当てたもの）のケース。

    - 全シナリオ（1-way）・2-way・3-way・`x_exog`が空・信頼水準0.90: 既定（`two_step`・重み
      `cluster`）× classical・hc1・個体クラスター。
    - `_FULL_STRUCTURES`: 既定 × 全ての`cov_type`（時点・region・sectorのクラスター、DK）とHC2・HC3。
      DK・HC2・HC3は`linearmodels`に無く、numpyの手計算が唯一の参照（FE-2SLSに還元できる
      `just_identified`のDKはfixest・plmの値と、HC2・HC3は`reduction_hc_cases()`でR `ivreg` + `sandwich`の値と比べる）。
    - `_SWEEP_STRUCTURES`: 既定以外の重みと推定方式 × classical・hc1・個体クラスター。
    """
    cases: list[GmmCase] = []
    for case in fixest_cases():
        if case.cov.key in BASIC_COVS:
            cases.append(_gmm(case, TWO_STEP_CLUSTER))
    for structure_cases in _by_structure(_FULL_STRUCTURES).values():
        for case in structure_cases:
            if case.cov.key not in BASIC_COVS:
                cases.append(_gmm(case, TWO_STEP_CLUSTER))
        classical = next(
            c for c in structure_cases if c.cov.key == "classical"
        )
        for cov in (HC2, HC3):
            cases.append(_gmm(_with_cov(classical, cov), TWO_STEP_CLUSTER))
    for structure_cases in _by_structure(_HC_SCENARIOS).values():
        classical = next(
            c for c in structure_cases if c.cov.key == "classical"
        )
        for cov in (HC2, HC3):
            cases.append(_gmm(_with_cov(classical, cov), TWO_STEP_CLUSTER))
    for structure_cases in _by_structure(_PRIMARY_SWEEP_STRUCTURES).values():
        for case in structure_cases:
            if case.cov.key in BASIC_COVS:
                for spec in _specs_for(case, OTHER_SPECS):
                    cases.append(_gmm(case, spec))
    # 既定以外の重みでも、クラスターの列・DK・HC2・HC3を調べる。
    for structure_cases in _by_structure(_FULL_SPEC_STRUCTURES).values():
        classical = next(
            c for c in structure_cases if c.cov.key == "classical"
        )
        extra = [c for c in structure_cases if c.cov.key not in BASIC_COVS]
        extra += [_with_cov(classical, cov) for cov in (HC2, HC3)]
        for case in extra:
            for spec in _FULL_SPEC_COVS_SPECS:
                cases.append(_gmm(case, spec))
    return cases


# 連続更新GMMの構造: 1-way（均衡・多内生変数・不均衡・時点が多い）・2-way（均衡・不均衡）・3-wayと、
# 目的関数が平坦になりやすく最適化に依存しやすい1-wayのシナリオ（小標本・弱操作変数・外れ値・悪条件・
# 高次元・尺度の差）と、不均一分散・自己相関・非連結の不均衡な2-way。自由度の境界は、参照値を作れる
# 重みが構造ごとに違うので`_CUE_BOUNDARY_SPECS`に分ける。
_CUE_STRUCTURES = (
    ("baseline",),
    ("multi_endog",),
    ("unbalanced",),
    ("long_panel",),
    ("two_way", "baseline"),
    ("two_way", "unbalanced"),
    ("two_way", "unbalanced_disconnected"),
    ("three_way",),
    ("small_n",),
    ("weak_instruments",),
    ("outlier_regressor",),
    ("high_condition_number",),
    ("many_regressors",),
    ("scale_variance_mild",),
    ("heteroskedastic",),
    ("autocorrelated",),
)
# クラスターの大きさが偏るケース（`cluster_region_uneven`。`cluster`重みと同じ列のクラスター共分散）を
# 持つ構造。
_CUE_UNEVEN_STRUCTURES = (
    ("baseline",),
    ("two_way", "baseline"),
    ("three_way",),
)
# 自由度の境界の構造と、`linearmodels`が参照値を作れる重み。古典的な重みは、`df1_boundary`と2-wayで
# `IVLIML`が残差の積和の特異になる。`df1_boundary_two_way`（3個体）のクラスター重みは、クラスター数が
# モーメント条件の数と同じで目的関数が定数になる。
_CUE_BOUNDARY_SPECS = (
    (("df1_boundary",), (CUE_ROBUST, CUE_CLUSTER)),
    (("df1_boundary_two_way",), (CUE_CLASSICAL, CUE_ROBUST)),
    (("two_way", "df1_boundary_two_way"), (CUE_ROBUST,)),
)
# 連続更新GMMの実データのケースの重み（`classical`・`cluster`。FE-GMMの他の実データと同じ）。
_CUE_REAL_SPECS = (CUE_CLASSICAL, CUE_CLUSTER)


def cue_cases() -> list[GmmCase]:
    """連続更新GMMの主リファレンス（`linearmodels.IVGMMCUE`をwithin変換後のデータに`center=False`で
    当てたもの）のケース。`_CUE_STRUCTURES` × 3つの重み × classical・hc1・個体クラスター、
    `_CUE_UNEVEN_STRUCTURES`の偏ったクラスター（`cluster`重み）、`_CUE_BOUNDARY_SPECS`の自由度の境界と、
    実データ（`real_cases("fixest")` × `classical`・`cluster`重み）。"""
    cases: list[GmmCase] = []
    for structure_cases in _by_structure(_CUE_STRUCTURES).values():
        for case in structure_cases:
            if case.cov.key in BASIC_COVS:
                cases.extend(_gmm(case, spec) for spec in CUE_SPECS)
    for structure_cases in _by_structure(_CUE_UNEVEN_STRUCTURES).values():
        cases.extend(
            _gmm(case, CUE_CLUSTER)
            for case in structure_cases
            if case.cov == CLUSTER_REGION_UNEVEN
        )
    for structure, specs in _CUE_BOUNDARY_SPECS:
        cases.extend(
            _gmm(case, spec)
            for case in _by_structure((structure,))[structure]
            if case.cov.key in BASIC_COVS
            for spec in specs
        )
    cases.extend(
        _gmm(base, spec)
        for base in real_cases("fixest")
        for spec in _CUE_REAL_SPECS
    )
    return cases


def cue_crosscheck_cases() -> list[GmmCase]:
    """連続更新GMMの独立クロスチェック（momentfit）のケース。`cue_cases()`のうち、古典的な重みを
    除いたもの。古典的な重みは、momentfitの`iid`の分散が残差を中心化するため目的関数が別になる
    （`IVLIML`との照合で検証する）。"""
    return [case for case in cue_cases() if case.spec.weight != "classical"]


# Windmeijer補正の構造。`_SWEEP_STRUCTURES`に、FE-2SLSの1-wayの残りの全シナリオ（丸識別は補正が0）と
# `x_exog`が空を足す。
_WINDMEIJER_STRUCTURES = (
    *_SWEEP_STRUCTURES,
    ("just_identified",),
    ("long_panel",),
    *_HC_SCENARIOS,
    ("heteroskedastic",),
    ("autocorrelated",),
    ("weak_instruments",),
    ("invalid_instrument",),
    ("exogenous_endog",),
    ("high_variance",),
    ("moderate_multicollinearity",),
    ("scale_variance_mild",),
    ("many_regressors",),
    ("df1_boundary",),
    ("unbalanced_disconnected",),
    ("x_exog_empty",),
)
# `cov_type`に対応する重み（Windmeijer補正はこの組だけに定義される）。
_WINDMEIJER_SPEC_BY_COV = {
    "hc1": TWO_STEP_ROBUST,
    "cluster": TWO_STEP_CLUSTER,
}


def windmeijer_cases() -> list[GmmCase]:
    """Windmeijer補正（`windmeijer=True`）の独立クロスチェック（`plm::pgmm`）のケース。

    `_WINDMEIJER_STRUCTURES`の`hc1`（`robust`重み）と`cov_type="cluster"`の全ケース（個体・時点・
    region・sectorのクラスター）、過剰識別の自由度が2のケース（`overid_df2_cases()`）、実データ
    （`real_cases("fixest")`）。`path`は`GmmCase`と同じ。
    """
    bases = [
        case
        for structure_cases in _by_structure(_WINDMEIJER_STRUCTURES).values()
        for case in structure_cases
    ]
    bases += overid_df2_cases()
    bases += real_cases("fixest")
    return [
        _gmm(base, _WINDMEIJER_SPEC_BY_COV[base.cov.cov_type])
        for base in bases
        if base.cov.cov_type in _WINDMEIJER_SPEC_BY_COV
    ]


def crosscheck_cases() -> list[GmmCase]:
    """独立クロスチェック（momentfit）のケース。`_CROSSCHECK_STRUCTURES` × 全ての重みと
    推定方式 × classical・hc1・個体クラスター。"""
    cases: list[GmmCase] = []
    for structure_cases in _by_structure(_CROSSCHECK_STRUCTURES).values():
        for case in structure_cases:
            if case.cov.key in BASIC_COVS:
                for spec in _specs_for(case, ALL_SPECS):
                    cases.append(_gmm(case, spec))
    return cases


def reduction_cases() -> list[GmmCase]:
    """FE-2SLSへの還元のケース。次の2つの場合に、GMMはFE-2SLSと同じ係数・標準誤差・共分散を返す。

    - 重みが`(Z'Z)⁻¹`の定数倍のとき（`one_step`と`two_step`の`classical`重み。過剰識別でも）。
      Hansen Jもこのとき2SLSの`cov_type="classical"`のSarganになる（`classical`重みのJは本実装の尺度）。FE-2SLSの全ケース
      （全シナリオ・全構造・全`cov_type`。`fixest_cases()`）で比べる。
    - 丁度識別（操作変数と内生変数が同数）のとき、どの重みでも。`just_identified`の1-wayの全`cov_type`で、
      `two_step`と連続更新（`cue`）の`cluster`・`robust`重みも比べる（`cue`は最適化せず2SLSの解を返す）。
    """
    cases: list[GmmCase] = []
    for case in fixest_cases():
        for spec in (ONE_STEP, TWO_STEP_CLASSICAL):
            cases.append(_gmm(case, spec))
    for case in _by_structure((("just_identified",),))[("just_identified",)]:
        for spec in (
            TWO_STEP_CLUSTER,
            TWO_STEP_ROBUST,
            CUE_CLUSTER,
            CUE_ROBUST,
        ):
            cases.append(_gmm(case, spec))
    return cases


def reduction_hc_cases() -> list[GmmCase]:
    """FE-2SLSのHC2・HC3への還元のケース。丁度識別の`just_identified`（1-way）の全ての推定方式と重み。

    fixestはIVのHC2・HC3を持たないので、参照はR `ivreg` + `sandwich`（`fe_iv_dummy_crosscheck.json`。
    `dummy_cases()`のHC2・HC3）。HC2・HC3を持つGMMのパッケージはなく、還元だけが独立な参照になる。
    過剰識別では還元できない: FE-2SLSのレバレッジは`X̂`（k列）、FE-GMMは`Z̃`（l列）の
    ハット行列を使うので、重みが`(Z'Z)⁻¹`の定数倍でも標準誤差が違う（丁度識別では`l = k`で`X̂`と`Z̃`の
    張る空間が同じため一致する）。
    """
    return [
        _gmm(case, spec)
        for case in dummy_cases()
        if case.cov.cov_type in ("hc2", "hc3")
        and case.path[:-1] == ("just_identified",)
        for spec in (
            ONE_STEP,
            TWO_STEP_CLASSICAL,
            TWO_STEP_CLUSTER,
            TWO_STEP_ROBUST,
        )
    ]


# ── C統計量 ─────────────────────────────────────────────────────────


class CStatCase(NamedTuple):
    """C統計量の1ケース。`variables`は外生性を検定する内生変数、`instruments`は直交性を検定する
    除外操作変数。"""

    base: Case
    weight: str
    test: str
    variables: tuple[str, ...]
    instruments: tuple[str, ...]

    @property
    def path(self) -> tuple[str, ...]:
        return (*self.base.path[:-1], self.weight, self.test)

    @property
    def label(self) -> str:
        return "/".join(self.path)

    @property
    def cluster(self) -> str | None:
        return self.base.effects[0] if self.weight == "cluster" else None


def c_stat_tests(scenario: str) -> list[tuple[str, tuple, tuple]]:
    """シナリオで作れる検定（`(名前, 検定する内生変数, 検定する除外操作変数)`）。検定の後に、
    内生変数と同数以上の除外操作変数が残るものだけ。"""
    cols = case_columns(scenario)
    endog = tuple(cols["x_endog"])
    inst = tuple(cols["instruments"])
    tests: list[tuple[str, tuple, tuple]] = [("variables", endog[:1], ())]
    if len(inst) > len(endog):
        tests.append(("instruments", (), inst[-1:]))
        tests.append(("both", endog[:1], inst[-1:]))
    if len(endog) > 1:
        # 複数の内生変数を同時に検定する（自由度は検定する変数の数の合計）。
        tests.append(("variables_all", endog, ()))
        if len(inst) > len(endog):
            tests.append(("both_all", endog, inst[-1:]))
    return tests


def c_stat_cases() -> list[CStatCase]:
    """C統計量のケース。`_SWEEP_STRUCTURES` × 重み（classical・robust・cluster）× 検定。
    `just_identified`は検定の後に操作変数が足りないので含めない。"""
    cases: list[CStatCase] = []
    for structure_cases in _by_structure(_SWEEP_STRUCTURES).values():
        base = next(c for c in structure_cases if c.cov.key == "classical")
        scenario = base.scenario
        n_clusters = _dimensions(scenario)[0]
        for weight in ("classical", "robust", "cluster"):
            for test, variables, instruments in c_stat_tests(scenario):
                # クラスター重みは、モーメントの数（外生変数・操作変数と、検定で操作変数側に移す内生変数）が
                # 個体数（クラスターの数）を超えると、重み行列が特異になる（本実装は`C_STATISTIC_UNDEFINED`の
                # `ComputationError`、`momentfit`は`solve`の失敗）。3個体の`df1_boundary_two_way`の、内生変数を検定する
                # ケースがこれにあたるので作らない（それ以外のケースは3個体でも作れる）。
                moments = (
                    len(base.x_exog) + len(base.instruments) + len(variables)
                )
                if weight == "cluster" and moments > n_clusters:
                    continue
                cases.append(
                    CStatCase(base, weight, test, variables, instruments)
                )
    return cases


def cue_c_stat_cases() -> list[CStatCase]:
    """連続更新GMMのC統計量のケース。`_CUE_STRUCTURES` × 重み（classical・robust・cluster）× 検定。
    `cluster`重みは、個体（クラスター）の数がモーメント条件の数より多いものだけ（同じ数だと目的関数が
    定数になり、少ないと重み行列が特異）。実データは`real_c_stat_cases()`を使う。"""
    cases: list[CStatCase] = []
    for structure_cases in _by_structure(_CUE_STRUCTURES).values():
        base = next(c for c in structure_cases if c.cov.key == "classical")
        n_clusters = _dimensions(base.scenario)[0]
        for weight in ("classical", "robust", "cluster"):
            for test, variables, instruments in c_stat_tests(base.scenario):
                moments = (
                    len(base.x_exog) + len(base.instruments) + len(variables)
                )
                if weight == "cluster" and moments >= n_clusters:
                    continue
                cases.append(
                    CStatCase(base, weight, test, variables, instruments)
                )
    # 上の検定は、操作変数を外すと丁度識別になり`J_c = 0`になる。外した後も過剰識別のケースは、
    # 内生変数1個・操作変数3本（`overid_df2_cases()`）で足す。
    base = next(c for c in overid_df2_cases() if c.cov.key == "classical")
    for weight in ("classical", "robust", "cluster"):
        for test, variables, instruments in (
            ("variables", base.x_endog, ()),
            ("instruments", (), base.instruments[-1:]),
            ("both", base.x_endog, base.instruments[-1:]),
        ):
            cases.append(CStatCase(base, weight, test, variables, instruments))
    return cases


# ── ivreg2rによる独立クロスチェック ──────────────────────────────────


def ivreg2r_hansen_j_cases() -> list[GmmCase]:
    """FE-GMMのHansen Jの`ivreg2r`のケース。`_SWEEP_STRUCTURES` × 2段階GMMの3つの重み
    （classical・robust・cluster）。Hansen Jは`cov_type`に依らないので、`classical`だけ。
    `ivreg2r`は反復GMM・1段階GMMに相当する推定を持たない。"""
    cases: list[GmmCase] = []
    for structure_cases in _by_structure(_SWEEP_STRUCTURES).values():
        base = next(c for c in structure_cases if c.cov.key == "classical")
        for spec in (TWO_STEP_CLASSICAL, TWO_STEP_ROBUST, TWO_STEP_CLUSTER):
            cases.append(_gmm(base, spec))
    return cases


def ivreg2r_c_stat_cases() -> list[CStatCase]:
    """C統計量の`ivreg2r`のケース。`c_stat_cases()`のうち、`ivreg2r`で作れるもの。

    内生変数だけの検定は`endog =`、除外操作変数だけの検定は`orthog =`で作る。両方の検定は、検定する
    内生変数を外生変数側に移した式に`orthog`を当てるので、他の内生変数が残るときだけ作れる。
    """
    return [
        case
        for case in c_stat_cases()
        if not (case.variables and case.instruments)
        or len(case.base.x_endog) > len(case.variables)
    ]


# ── 実データ（`fe_iv_real.py`: `crime4`・`jtrain`） ───────────────────────
#
# どちらも内生変数1個・操作変数2個（過剰識別、自由度1）の個体1-way。重みは2段階GMMの`classical`・`cluster`
# （`ivreg2r`・`momentfit`が持つもの）。`cov_type`は`classical`・`hc1`・個体クラスター。DKは時点数が傾き係数の
# 数以下で作れない。フィクスチャでは`wooldridge`の下（`GmmCase.base.is_real`）。

_REAL_SPECS = (TWO_STEP_CLASSICAL, TWO_STEP_CLUSTER)
_REAL_C_STAT_WEIGHTS = ("classical", "cluster")


def real_primary_cases() -> list[GmmCase]:
    """主リファレンス（`linearmodels.IVGMM`）と独立クロスチェック（`momentfit`）の、実データのケース。
    `real_cases("fixest")`の`cov_type` × 2段階GMMの`classical`・`cluster`重み。"""
    return [
        _gmm(base, spec)
        for base in real_cases("fixest")
        for spec in _REAL_SPECS
    ]


def real_reduction_cases() -> list[GmmCase]:
    """FE-2SLSへの還元の、実データのケース（重みが`(Z'Z)⁻¹`の定数倍の`one_step`・`two_step`の`classical`）。
    参照はFE-2SLSの実データ（`fe_iv.json`・`fe_iv_plm_crosscheck.json`の`wooldridge`）。"""
    return [
        _gmm(base, spec)
        for base in real_cases("fixest")
        for spec in (ONE_STEP, TWO_STEP_CLASSICAL)
    ]


def real_c_stat_cases() -> list[CStatCase]:
    """C統計量の、実データのケース。重み（`classical`・`cluster`）× 検定。"""
    cases: list[CStatCase] = []
    for base in real_cases("fixest"):
        if base.cov.key != "classical":
            continue
        for weight in _REAL_C_STAT_WEIGHTS:
            for test, variables, instruments in c_stat_tests(base.scenario):
                cases.append(
                    CStatCase(base, weight, test, variables, instruments)
                )
    return cases


def real_ivreg2r_hansen_j_cases() -> list[GmmCase]:
    """Hansen Jの`ivreg2r`の、実データのケース（`cov_type`に依らないので`classical`だけ）。"""
    return [
        _gmm(base, spec)
        for base in real_cases("fixest")
        if base.cov.key == "classical"
        for spec in _REAL_SPECS
    ]


def real_ivreg2r_c_stat_cases() -> list[CStatCase]:
    """C統計量の`ivreg2r`の、実データのケース。内生変数が1個なので、両方の検定（他の内生変数が残る
    ときだけ作れる）は含めない。"""
    return [
        case
        for case in real_c_stat_cases()
        if not (case.variables and case.instruments)
        or len(case.base.x_endog) > len(case.variables)
    ]
