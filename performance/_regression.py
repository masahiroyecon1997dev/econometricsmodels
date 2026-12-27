"""基準の版と現在の版を同じマシンで交互に測り、性能の退行を探す。

`compare_<method>.py --baseline-dir <基準の版のツリー>` が使う。保存した過去の
結果JSONとは比べない。同じコードでも実行（VM・ランナーイメージ）が違うと実行
時間が大きく変わり、コードの退行と区別できないため。

1計測点を「基準の版 → 現在の版」の順に続けて測る（順序は点ごとに入れ替え、後に
測る側が有利・不利になる偏りを打ち消す）。閾値を超えた点だけを測り直し、測り
直しでも超えた点を退行とする。測り直しの比には最初の計測値を含めない（超えた
から選んだ値なので、含めると比が上に偏る）。比は往復ごとに取って中央値にする
（往復の間の負荷の変化を打ち消す）。

engine（自パッケージ）だけを測る。このモジュールは計測の実行方法を知らず、
`measure` を受け取る（`_perf_harness` が版ごとのサブプロセス実行を渡す）。
"""

from __future__ import annotations

import statistics
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

# 基準の版に対する比（現在 / 基準）がこれを超えたら退行の候補にする。同じ版
# どうしのCI上の実測から決めた値（`docs/spec/ci-cd-notes.md`「性能の退行
# チェック」）。
DEFAULT_TIME_THRESHOLD = 1.2
DEFAULT_RSS_THRESHOLD = 1.1
# 候補の点を測り直す往復の回数。両方の順序が同じ数になるよう偶数にする。
DEFAULT_CONFIRM_ROUNDS = 4

# `measure(point, is_baseline) -> ワーカーの出力`。出力は `time_all_s` と
# `peak_rss_kb` を持つ。
Measure = Callable[[object, bool], dict]


def check_release_build(extension: Path, max_bytes: int) -> None:
    """拡張モジュールがdebugビルドらしいサイズなら中断する。

    片方だけがdebugビルドだと、もう片方の退行が出ないまま成功する。ワーカーの
    警告は標準エラーごと捨てられるので、計測の前にここで確かめる。
    """
    if extension.stat().st_size > max_bytes:
        raise SystemExit(
            f"{extension} looks like a debug build: run "
            "`maturin develop --release` in that tree"
        )


def baseline_python(baseline_dir: Path, max_extension_bytes: int) -> Path:
    """基準の版のツリーの仮想環境のPythonを返す。

    そのPythonが基準の版のパッケージ（releaseビルド）を読み込むことも確かめる。
    現在の版を読み込んでいると、同じ版どうしの比較になって退行が出ないまま
    成功するため。
    """
    python = baseline_dir / ".venv" / "bin" / "python"
    if not python.exists():
        raise SystemExit(
            f"{python} not found: build the baseline first "
            "(uv sync, then maturin develop --release, in that directory)"
        )
    proc = subprocess.run(
        [
            str(python),
            "-c",
            "from econometricsmodels import _lib; print(_lib.__file__)",
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(baseline_dir),
    )
    imported = Path(proc.stdout.strip()).resolve()
    if not imported.is_relative_to(baseline_dir.resolve()):
        raise SystemExit(
            f"the baseline python imports {imported}, which is outside "
            f"{baseline_dir}"
        )
    check_release_build(imported, max_extension_bytes)
    return python


def _point_key(point) -> dict:
    return {
        "axis": point.axis,
        "n": point.n,
        "k": point.k,
        "cov_case": point.case.label,
        "method": point.method,
    }


def _measure_pair(
    point, measure: Measure, baseline_first: bool
) -> tuple[dict, dict]:
    """(基準の版, 現在の版) の計測結果を返す。"""
    if baseline_first:
        base = measure(point, True)
        return base, measure(point, False)
    current = measure(point, False)
    return measure(point, True), current


def _ratios(pairs: Sequence[tuple[dict, dict]]) -> dict:
    """(基準, 現在) の往復をまとめ、両版の中央値と往復ごとの比の中央値を返す。"""

    def time_of(run):
        return statistics.median(run["time_all_s"])

    def rss_of(run):
        return run["peak_rss_kb"]

    median = statistics.median
    return {
        "baseline_time_s": median(time_of(b) for b, _ in pairs),
        "current_time_s": median(time_of(c) for _, c in pairs),
        "time_ratio": median(time_of(c) / time_of(b) for b, c in pairs),
        "baseline_rss_kb": median(rss_of(b) for b, _ in pairs),
        "current_rss_kb": median(rss_of(c) for _, c in pairs),
        "rss_ratio": median(rss_of(c) / rss_of(b) for b, c in pairs),
    }


# 基準の版のワーカーがこれらの引数の値を知らなければ、後から足した点。
_NEW_POINT_ERRORS = tuple(
    f"argument {flag}: invalid choice"
    for flag in ("--cov-case", "--method", "--library")
)


def compare_points(
    points: Sequence[object],
    measure: Measure,
    time_threshold: float = DEFAULT_TIME_THRESHOLD,
    rss_threshold: float = DEFAULT_RSS_THRESHOLD,
    confirm_rounds: int = DEFAULT_CONFIRM_ROUNDS,
) -> tuple[list[dict], list[dict], list[dict]]:
    """全計測点を比べ、(比べた点の行, 後から足した点, 失敗した点) を返す。

    基準の版のワーカーが失敗した点は比べられない。引数の値を知らないための
    失敗は後から足した点、それ以外は失敗した点に入れる。現在の版の失敗は例外の
    まま上げる。

    実行時間かピークRSSが閾値を超えた点を測り直し、`slower`・`heavier` は
    測り直しの値も閾値を超えたときに True。`first` は最初の計測、`confirmed` は
    測り直し（しなければ None）。
    """
    rows: list[dict] = []
    skipped: list[dict] = []
    failed: list[dict] = []
    for index, point in enumerate(points):
        key = _point_key(point)
        label = " ".join(f"{name}={value}" for name, value in key.items())
        try:
            first = _ratios([_measure_pair(point, measure, index % 2 == 0)])
            confirmed = None
            if (
                first["time_ratio"] > time_threshold
                or first["rss_ratio"] > rss_threshold
            ):
                confirmed = _ratios(
                    [
                        _measure_pair(point, measure, i % 2 == 0)
                        for i in range(confirm_rounds)
                    ]
                )
        except subprocess.CalledProcessError as error:
            if not getattr(error, "from_baseline", False):
                raise
            stderr = (error.stderr or "").strip()
            lines = stderr.splitlines()
            entry = {**key, "reason": lines[-1] if lines else str(error)}
            is_new = any(text in stderr for text in _NEW_POINT_ERRORS)
            (skipped if is_new else failed).append(entry)
            print(
                f"{'new' if is_new else 'FAILED'} (baseline): {label}: "
                f"{entry['reason']}",
                file=sys.stderr,
            )
            continue

        row = {
            **key,
            "first": first,
            "confirmed": confirmed,
            "slower": confirmed is not None
            and confirmed["time_ratio"] > time_threshold,
            "heavier": confirmed is not None
            and confirmed["rss_ratio"] > rss_threshold,
        }
        rows.append(row)
        final = confirmed or first
        print(
            f"{label}: time {final['time_ratio']:.2f}x "
            f"rss {final['rss_ratio']:.2f}x",
            file=sys.stderr,
        )
    return rows, skipped, failed
