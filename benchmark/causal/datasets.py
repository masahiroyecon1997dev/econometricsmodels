"""DIDの合成データ（パネル・反復クロスセクション）と実データの整形。

どのデータも同じ列を持つ。

- `id`: 個体の番号（反復クロスセクションには無い）
- `t`: 時点（整数）
- `y`: 結果変数
- `d`: 処置群の指示（0/1）
- `start`: 処置が始まる時点の値（`t`と同じ尺度。対照群はnull）
- `cl`: クラスター（個体内で一定）

共変量のある推定（二重頑健推定）のデータは名前が`dr_`で始まり、共変量の列`x1`・`x2`…を
持つ。

合成データは`freeze.py`がCSVに固定する。実データはWooldridgeから都度読み込み、
ここの整形を生成側とテスト側で共有する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from benchmark.common.datasets_io import DATA_DIR
from benchmark.common.load_wooldridge import load

# 処置されない群を表す、群の指定上の値。
NEVER = None


@dataclass(frozen=True)
class Design:
    """合成データの作り方。"""

    # 時点の値（昇順）。
    times: tuple[int, ...]
    # `(処置が始まる時点の値, 個体数)`。処置されない群は時点が`NEVER`。
    cohorts: tuple[tuple[int | None, int], ...]
    seed: int
    noise: float = 1.0
    # 誤差の形: `normal`・`heteroskedastic`・`ar1`・`heavy_tails`。
    errors: str = "normal"
    level: float = 0.0
    # クラスターの大きさ。個体をこの順に割り当て、足りなければ先頭から繰り返す。
    cluster_sizes: tuple[int, ...] = (2, 3, 5, 4, 6)


def _times(n: int) -> tuple[int, ...]:
    return tuple(range(1, n + 1))


_BASE_COHORTS = ((4, 15), (6, 20), (NEVER, 25))

PANEL_DESIGNS: dict[str, Design] = {
    "baseline": Design(_times(8), _BASE_COHORTS, seed=1),
    "small_n": Design(_times(5), ((3, 3), (4, 4), (NEVER, 5)), seed=2),
    "high_variance": Design(_times(8), _BASE_COHORTS, seed=3, noise=10.0),
    "heteroskedastic": Design(
        _times(8), _BASE_COHORTS, seed=4, errors="heteroskedastic"
    ),
    "autocorrelated": Design(_times(8), _BASE_COHORTS, seed=5, errors="ar1"),
    "heavy_tails": Design(
        _times(8), _BASE_COHORTS, seed=6, errors="heavy_tails"
    ),
    # 水準が大きく、変動が小さい（桁落ちが出やすい）。
    "large_level": Design(
        _times(8), _BASE_COHORTS, seed=7, noise=0.01, level=1e6
    ),
    # 1個体だけの群。
    "single_unit_cohort": Design(
        _times(6), ((3, 1), (5, 8), (NEVER, 10)), seed=8
    ),
    "many_cohorts": Design(
        _times(12),
        ((4, 12), (5, 10), (7, 20), (9, 8), (11, 15), (NEVER, 30)),
        seed=9,
    ),
    "two_by_two": Design(_times(2), ((2, 10), (NEVER, 14)), seed=10),
    # 処置時点が1つ（TWFEのイベントスタディと一致する形）。
    "common_timing": Design(_times(6), ((4, 20), (NEVER, 30)), seed=11),
    # 時点が不等間隔で、観測期の間にある処置時点（2008は2009の群になる）を含む。
    "unequal_spacing": Design(
        (2000, 2001, 2003, 2004, 2007, 2009, 2010, 2012),
        ((2004, 14), (2008, 18), (2010, 10), (NEVER, 20)),
        seed=12,
    ),
    # 時点の値で数えると、群2004の基準期（2002、相対時点-2）と群2002の時点2000の
    # 推定値（相対時点-2）が重なる。
    "coinciding_relative_time": Design(
        (2000, 2001, 2002, 2004, 2007, 2009),
        ((2002, 10), (2004, 14), (NEVER, 18)),
        seed=16,
    ),
    # 処置されない個体が無い（`control_group="not_yet_treated"`だけで使える）。
    "no_never_treated": Design(
        _times(8), ((3, 12), (5, 16), (7, 14)), seed=13
    ),
    # クラスターの大きさを偏らせる。
    "cluster_imbalanced": Design(
        _times(8),
        _BASE_COHORTS,
        seed=14,
        cluster_sizes=(2, 3, 5, 10, 14, 26),
    ),
    # クラスターが2つだけ（最小の数）。
    "two_clusters": Design(
        _times(8), _BASE_COHORTS, seed=15, cluster_sizes=(31, 29)
    ),
}

# 不均衡パネル: `PANEL_DESIGNS`と同じ形のパネルから行を除く。
UNBALANCED_DESIGNS: dict[str, tuple[Design, float]] = {
    "unbalanced": (Design(_times(8), _BASE_COHORTS, seed=21), 0.15),
    "unbalanced_small": (
        Design(_times(6), ((3, 5), (5, 6), (NEVER, 8)), seed=22),
        0.2,
    ),
}

# 反復クロスセクション: 個体数は時点ごとの観測数の基準になる。
RCS_DESIGNS: dict[str, Design] = {
    "rcs_baseline": Design(_times(8), _BASE_COHORTS, seed=31),
    "rcs_common_timing": Design(
        _times(5), ((3, 25), (NEVER, 35)), seed=32, errors="heteroskedastic"
    ),
}


def _cohort_labels(design: Design) -> list[int | None]:
    labels = [g for g, size in design.cohorts for _ in range(size)]
    # 群が個体の番号の順に固まらないように混ぜる（乱数列は誤差と分ける）。
    order = np.random.default_rng(design.seed + 1000).permutation(len(labels))
    return [labels[i] for i in order]


def _clusters(n_units: int, sizes: tuple[int, ...]) -> list[int]:
    labels: list[int] = []
    cluster = 0
    while len(labels) < n_units:
        labels.extend([cluster] * sizes[cluster % len(sizes)])
        cluster += 1
    return labels[:n_units]


def _effect(cohort: int, t: int) -> float:
    """処置の効果。群と経過時間で異なる（群をまたぐ重みの違いが値に出る）。"""
    return 1.0 + 0.3 * (t - cohort) + 0.5 * (cohort % 3)


def _errors(
    design: Design, rng: np.random.Generator, n_units: int
) -> np.ndarray:
    """`(個体, 時点)`の誤差。"""
    n_times = len(design.times)
    draws = rng.normal(size=(n_units, n_times))
    if design.errors == "heteroskedastic":
        unit_scale = rng.uniform(0.2, 3.0, size=(n_units, 1))
        draws = draws * unit_scale * np.linspace(0.5, 2.0, n_times)
    elif design.errors == "ar1":
        rho = 0.8
        for j in range(1, n_times):
            draws[:, j] = (
                rho * draws[:, j - 1] + np.sqrt(1 - rho**2) * draws[:, j]
            )
    elif design.errors == "heavy_tails":
        outlier = rng.random(size=draws.shape) < 0.05
        draws = np.where(outlier, draws * 10.0, draws)
    return draws * design.noise


def generate_panel(design: Design) -> pl.DataFrame:
    """バランスパネル（個体、時点の順）。"""
    rng = np.random.default_rng(design.seed)
    labels = _cohort_labels(design)
    n_units = len(labels)
    unit_effect = rng.normal(0.0, 2.0, size=n_units)
    time_effect = np.cumsum(rng.normal(0.2, 0.5, size=len(design.times)))
    errors = _errors(design, rng, n_units)
    clusters = _clusters(n_units, design.cluster_sizes)
    rows = []
    for unit, g in enumerate(labels):
        for j, t in enumerate(design.times):
            effect = _effect(g, t) if g is not None and t >= g else 0.0
            y = design.level + unit_effect[unit] + time_effect[j]
            y += effect + errors[unit, j]
            rows.append(
                (unit, t, float(y), int(g is not None), g, clusters[unit])
            )
    return pl.DataFrame(
        rows,
        schema={
            "id": pl.Int64,
            "t": pl.Int64,
            "y": pl.Float64,
            "d": pl.Int64,
            "start": pl.Int64,
            "cl": pl.Int64,
        },
        orient="row",
    )


def generate_unbalanced(design: Design, drop: float) -> pl.DataFrame:
    """`generate_panel`の行を割合`drop`で除く。

    個体を丸ごと落とさないように、各個体の最後の行は残す。処置が始まった後で初めて
    観測される個体も含まれるように、先頭の時点は多めに除く。
    """
    frame = generate_panel(design)
    rng = np.random.default_rng(design.seed + 2000)
    draws = rng.random(frame.height)
    early = frame["t"].to_numpy() <= design.times[2]
    keep = draws >= np.where(early, drop * 1.5, drop)
    keep |= frame["t"].to_numpy() == design.times[-1]
    return frame.filter(pl.Series(keep))


def generate_rcs(design: Design) -> pl.DataFrame:
    """反復クロスセクション。時点ごとに群の行数を変える。行ごとに別の個体。"""
    rng = np.random.default_rng(design.seed)
    rows = []
    time_effect = np.cumsum(rng.normal(0.2, 0.5, size=len(design.times)))
    for j, t in enumerate(design.times):
        for c, (g, size) in enumerate(design.cohorts):
            n = int(rng.integers(max(2, size // 2), size + 5))
            scale = design.noise
            if design.errors == "heteroskedastic":
                scale *= 0.5 + c + 0.2 * j
            for _ in range(n):
                effect = _effect(g, t) if g is not None and t >= g else 0.0
                y = time_effect[j] + 1.5 * c + effect
                y += rng.normal(0.0, scale)
                cluster = int(rng.integers(0, 4)) + 4 * c
                rows.append((t, float(y), int(g is not None), g, cluster % 9))
    return pl.DataFrame(
        rows,
        schema={
            "t": pl.Int64,
            "y": pl.Float64,
            "d": pl.Int64,
            "start": pl.Int64,
            "cl": pl.Int64,
        },
        orient="row",
    )


# ── 共変量のあるデータ（二重頑健推定） ──────────────────────────────


@dataclass(frozen=True)
class CovariateDesign:
    """合成データに足す共変量の作り方。"""

    # 共変量を足す前のデータ（`PANEL_DESIGNS`等の名前）。
    base: str
    # 共変量の形: `mixed`（時点で変わる連続値と、個体内で一定の0/1）・`collinear`
    # （相関の高い2列）・`scales`（尺度が大きく異なる2列）・`outliers`（外れ値の
    # ある列）・`many`（6列）・`single`（処置群かどうかと無関係な連続値1列）・
    # `trimming`（傾向スコアが打ち切りの水準を超える対照がある。`base`はデータの形だけに
    # 使い、値は`_trimming_frame`が作る）。
    kind: str = "mixed"


# 個体が少なく、共変量が2列だと傾向スコアのロジットが完全分離になるシナリオ。
_TINY_BASES = ("small_n", "single_unit_cohort", "unbalanced_small")


# 共変量を足さないデータと同じ形のシナリオ（`dr_<元のシナリオ>`）。
DR_BASE_DESIGNS: dict[str, CovariateDesign] = {
    f"dr_{name}": CovariateDesign(
        name, "single" if name in _TINY_BASES else "mixed"
    )
    for name in (*PANEL_DESIGNS, *UNBALANCED_DESIGNS, *RCS_DESIGNS)
}

# 共変量の形を変えるシナリオ。
DR_SHAPE_DESIGNS: dict[str, CovariateDesign] = {
    "dr_collinear": CovariateDesign("baseline", "collinear"),
    "dr_scales": CovariateDesign("baseline", "scales"),
    "dr_outliers": CovariateDesign("baseline", "outliers"),
    "dr_many_covariates": CovariateDesign("baseline", "many"),
    "dr_trimming": CovariateDesign("two_by_two", "trimming"),
    "dr_trimming_rcs": CovariateDesign("rcs_common_timing", "trimming"),
}

DR_DESIGNS: dict[str, CovariateDesign] = {
    **DR_BASE_DESIGNS,
    **DR_SHAPE_DESIGNS,
}

_MANY_COVARIATES = 6
# 共変量の乱数のシードは、元のデータのシードにこの値を足す。個体の少ないシナリオ（`_TINY_BASES`）
# でも全ての比較が推定できる値を選んでいる。
_COVARIATE_SEED_OFFSET = 3005


def covariate_names(kind: str) -> tuple[str, ...]:
    """共変量の形`kind`の列名。"""
    count = {"many": _MANY_COVARIATES, "single": 1, "trimming": 1}.get(kind, 2)
    return tuple(f"x{i}" for i in range(1, count + 1))


def _draw_covariates(
    kind: str,
    rng: np.random.Generator,
    treated: np.ndarray,
    unit: np.ndarray,
) -> list[np.ndarray]:
    """行ごとの共変量。`unit`は行ごとの個体の番号（0始まり）。

    処置群は平均が少し異なる（傾向スコアが一定にならない）。重なりは保つ。
    """
    n_units = int(unit.max()) + 1
    n = len(unit)
    shift = np.zeros(n_units)
    shift[unit] = treated

    def level(scale: float = 1.0) -> np.ndarray:
        """個体ごとの値に、時点で変わる分を足した列。"""
        base = rng.normal(0.4 * shift, 1.0)
        return (base[unit] + 0.4 * rng.normal(size=n)) * scale

    def binary() -> np.ndarray:
        """個体内で一定の0/1の列。"""
        draws = rng.random(n_units) < 0.4 + 0.2 * shift
        return draws[unit].astype(float)

    if kind == "single":
        shift = np.zeros(n_units)
        return [level()]
    if kind == "many":
        # 列が多いと、列ごとの小さな差が積み重なって重なりが無くなる。
        shift = shift / 4
    if kind == "mixed":
        return [level(), binary()]
    if kind == "collinear":
        first = level()
        return [first, first + 0.1 * rng.normal(size=n)]
    if kind == "scales":
        # 差をさらに大きくすると、`did`は設計行列を特異とみなして推定値を返さない。
        return [level(1e3) + 1e4, level(1e-2)]
    if kind == "outliers":
        first = level()
        first[rng.random(n) < 0.05] *= 5.0
        return [first, binary()]
    return [
        binary() if i % 3 == 2 else level() for i in range(_MANY_COVARIATES)
    ]


def _with_covariates(
    frame: pl.DataFrame, design: CovariateDesign
) -> pl.DataFrame:
    """`frame`に共変量を足し、結果変数の時点ごとの傾きを共変量で変える。"""
    base = design.base
    seed, noise = (
        (UNBALANCED_DESIGNS[base][0].seed, UNBALANCED_DESIGNS[base][0].noise)
        if base in UNBALANCED_DESIGNS
        else (
            {**PANEL_DESIGNS, **RCS_DESIGNS}[base].seed,
            {**PANEL_DESIGNS, **RCS_DESIGNS}[base].noise,
        )
    )
    rng = np.random.default_rng(seed + _COVARIATE_SEED_OFFSET)
    unit = (
        frame["id"].to_numpy()
        if "id" in frame.columns
        else np.arange(frame.height)
    )
    columns = _draw_covariates(design.kind, rng, frame["d"].to_numpy(), unit)
    # 時点の順の番号（不等間隔の時点でも同じ大きさにする）。
    step = frame["t"].rank("dense").to_numpy()
    names = covariate_names(design.kind)
    trend = np.zeros(frame.height)
    for i, column in enumerate(columns):
        # 尺度の違う列も、結果変数への寄与は同じ程度にする。
        trend += 0.4 / (i + 1) * (column - column.mean()) / column.std()
    return frame.with_columns(
        y=frame["y"] + pl.Series(noise * trend * step),
        **{
            name: pl.Series(column)
            for name, column in zip(names, columns, strict=True)
        },
    )


def _trimming_frame(rcs: bool) -> pl.DataFrame:
    """処置群80個体と対照40個体の2期。対照の先頭の3個体は処置群より`x1`が大きく、
    そのうち2個体の傾向スコアが打ち切りの水準（0.995）を超える。`did`が推定値なしに
    する水準（0.999）には届かない。反復クロスセクション（`rcs`）は同じ行を別の個体と
    みなす（打ち切る行は2期の合計で4）。"""
    rows = []
    for unit in range(120):
        treated = unit < 80
        x = (unit % 41) / 10.0
        if 80 <= unit < 83:
            x = 3.5 + (unit - 80) / 10.0
        elif not treated:
            x -= 3.5
        before = (unit * 7 % 11) / 3.0 + 0.3 * x
        after = before + (unit * 13 % 7) / 3.0 + 0.5 * x + 2.0 * treated
        for t, y in ((1, before), (2, after)):
            start = 2 if treated else None
            rows.append((unit, t, y, int(treated), start, unit % 9, x))
    frame = pl.DataFrame(
        rows,
        schema={
            "id": pl.Int64,
            "t": pl.Int64,
            "y": pl.Float64,
            "d": pl.Int64,
            "start": pl.Int64,
            "cl": pl.Int64,
            "x1": pl.Float64,
        },
        orient="row",
    )
    return frame.drop("id") if rcs else frame


def synthetic_dataset(scenario: str) -> pl.DataFrame:
    """シナリオ名の合成データを作る（固定した値はCSVから読む）。"""
    if scenario in DR_DESIGNS:
        design = DR_DESIGNS[scenario]
        if design.kind == "trimming":
            return _trimming_frame(design.base in RCS_DESIGNS)
        return _with_covariates(synthetic_dataset(design.base), design)
    if scenario in PANEL_DESIGNS:
        return generate_panel(PANEL_DESIGNS[scenario])
    if scenario in UNBALANCED_DESIGNS:
        return generate_unbalanced(*UNBALANCED_DESIGNS[scenario])
    return generate_rcs(RCS_DESIGNS[scenario])


# ── 実データ（Wooldridge） ──────────────────────────────────────────


def load_kielmc() -> pl.DataFrame:
    """焼却場の建設と住宅価格（1978年と1981年の反復クロスセクション）。

    焼却場の近く（`nearinc`）が処置群で、1981年から処置。クラスターは地区`nbh`。
    """
    return load("kielmc").select(
        t=pl.col("year").cast(pl.Int64),
        y=pl.col("rprice").cast(pl.Float64),
        d=pl.col("nearinc").cast(pl.Int64),
        start=pl.when(pl.col("nearinc") == 1).then(1981).cast(pl.Int64),
        cl=pl.col("nbh").cast(pl.Int64),
    )


def load_injury_ky() -> pl.DataFrame:
    """労災給付の上限引き上げと受給期間（ケンタッキー州、改定前後の反復
    クロスセクション）。

    高所得者（`highearn`）が処置群。`t`は改定後かどうか（0/1）。クラスターは傷病の
    種類`injtype`。
    """
    return (
        load("injury")
        .filter(pl.col("ky") == 1)
        .select(
            t=pl.col("afchnge").cast(pl.Int64),
            y=pl.col("ldurat").cast(pl.Float64),
            d=pl.col("highearn").cast(pl.Int64),
            start=pl.when(pl.col("highearn") == 1).then(1).cast(pl.Int64),
            cl=pl.col("injtype").cast(pl.Int64),
        )
    )


def _with_first_period(frame: pl.DataFrame, indicator: str) -> pl.DataFrame:
    """指示列が1の最初の時点を、個体の全行の`start`にする。"""
    first = (
        frame.filter(pl.col(indicator) == 1)
        .group_by("id")
        .agg(start=pl.col("t").min())
    )
    return frame.join(first, on="id", how="left", maintain_order="left")


def load_ezunem() -> pl.DataFrame:
    """企業誘致区域の指定と失業保険の申請件数（22市、1980〜1988年のパネル）。

    区域に指定された市が処置群で、指定は1984年か1985年。クラスターは市。
    """
    frame = load("ezunem").select(
        id=pl.col("city").cast(pl.Int64),
        t=pl.col("year").cast(pl.Int64),
        y=pl.col("luclms").cast(pl.Float64),
        ez=pl.col("ez").cast(pl.Int64),
    )
    return _with_first_period(frame, "ez").select(
        "id",
        "t",
        "y",
        d=pl.col("start").is_not_null().cast(pl.Int64),
        start="start",
        cl="id",
    )


def load_jtrain(outcome: str) -> pl.DataFrame:
    """職業訓練の助成（企業のパネル、1987〜1989年）。

    助成を受けた企業が処置群で、受けた最初の年から処置（1988年か1989年）。`outcome`が
    欠損の行は除く（処置時点は除く前のデータから決める）。`hrsemp`は不均衡パネル、
    `lscrap`は54社のバランスパネルになる。クラスターは企業。
    """
    frame = load("jtrain").select(
        id=pl.col("fcode").cast(pl.Int64),
        t=pl.col("year").cast(pl.Int64),
        y=pl.col(outcome).cast(pl.Float64),
        grant=pl.col("grant").cast(pl.Int64),
    )
    return (
        _with_first_period(frame, "grant")
        .filter(pl.col("y").is_not_null() & pl.col("y").is_not_nan())
        .select(
            "id",
            "t",
            "y",
            d=pl.col("start").is_not_null().cast(pl.Int64),
            start="start",
            cl="id",
        )
    )


def load_kielmc_covariates() -> pl.DataFrame:
    """`load_kielmc`に、住宅の属性（築年数`age`・部屋数`rooms`・浴室数`baths`）を
    足す。"""
    attributes = load("kielmc").select(
        x1=pl.col("age").cast(pl.Float64),
        x2=pl.col("rooms").cast(pl.Float64),
        x3=pl.col("baths").cast(pl.Float64),
    )
    return pl.concat([load_kielmc(), attributes], how="horizontal")


def load_injury_ky_covariates() -> pl.DataFrame:
    """`load_injury_ky`に、労働者の属性（性別`male`・婚姻`married`・年齢`age`）を
    足す。属性が欠損する行は除く。"""
    attributes = (
        load("injury")
        .filter(pl.col("ky") == 1)
        .select(
            x1=pl.col("male").cast(pl.Float64),
            x2=pl.col("married").cast(pl.Float64),
            x3=pl.col("age").cast(pl.Float64),
        )
    )
    return pl.concat([load_injury_ky(), attributes], how="horizontal").filter(
        pl.all_horizontal(
            pl.col(name).is_not_null() & pl.col(name).is_not_nan()
            for name in ("x1", "x2", "x3")
        )
    )


def load_jtrain_covariates(
    outcome: str, columns: tuple[str, ...]
) -> pl.DataFrame:
    """`load_jtrain`に、企業の属性`columns`を`x1`・`x2`…の列として足す。`columns`は
    `union`（労働組合の有無）・`lemploy`（従業員数の対数）。"""
    attributes = load("jtrain").select(
        id=pl.col("fcode").cast(pl.Int64),
        t=pl.col("year").cast(pl.Int64),
        **{
            f"x{i}": pl.col(column).cast(pl.Float64)
            for i, column in enumerate(columns, start=1)
        },
    )
    return load_jtrain(outcome).join(
        attributes, on=["id", "t"], how="left", maintain_order="left"
    )


# 共変量のある実データのケースの、共変量の列。
REAL_COVARIATES: dict[str, tuple[str, ...]] = {
    "dr_kielmc": ("x1", "x2", "x3"),
    "dr_injury_ky": ("x1", "x2", "x3"),
    "dr_jtrain_lscrap": ("x1",),
    "dr_jtrain_hrsemp": ("x1", "x2"),
}


def covariates_of(name: str) -> tuple[str, ...]:
    """データ`name`の推定に使う共変量の列（共変量を使わないデータは空）。"""
    if name in DR_DESIGNS:
        return covariate_names(DR_DESIGNS[name].kind)
    return REAL_COVARIATES.get(name, ())


# 実データのケース名 → `(読み込み, データの形)`。形は`panel`・`unbalanced`・`rcs`。
REAL_DATASETS = {
    "kielmc": (load_kielmc, "rcs"),
    "injury_ky": (load_injury_ky, "rcs"),
    "ezunem": (load_ezunem, "panel"),
    "jtrain_hrsemp": (lambda: load_jtrain("hrsemp"), "unbalanced"),
    "jtrain_lscrap": (lambda: load_jtrain("lscrap"), "panel"),
    "dr_kielmc": (load_kielmc_covariates, "rcs"),
    "dr_injury_ky": (load_injury_ky_covariates, "rcs"),
    "dr_jtrain_lscrap": (
        lambda: load_jtrain_covariates("lscrap", ("union",)),
        "panel",
    ),
    "dr_jtrain_hrsemp": (
        lambda: load_jtrain_covariates("hrsemp", ("union", "lemploy")),
        "unbalanced",
    ),
}


def load_dataset(name: str) -> pl.DataFrame:
    """データ名（合成データのシナリオか実データのケース）のデータを読む。"""
    if name in REAL_DATASETS:
        return REAL_DATASETS[name][0]()
    return pl.read_csv(DATA_DIR / f"did_{name}.csv")
