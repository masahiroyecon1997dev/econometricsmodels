"""compare_<method>.pyの結果JSONをMarkdownに整形する。

GitHub ActionsのJob Summary（`$GITHUB_STEP_SUMMARY`）向け。手法別の計測
スクリプト（`compare_ols.py`等）と共通ハーネス（`_perf_harness.py`）はJSON
出力に専念し、表示形式への整形は責務を分けてこちらに置く。手法名・cov ケース・
ライブラリはレポートの`_meta`から読むため、このスクリプトは手法非依存。

使用例（リポジトリルートから）:
    python -m performance.compare_ols --repeats 3 --output results.json
    python -m performance.render_performance_summary results.json \
        >> "$GITHUB_STEP_SUMMARY"
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _format_time(seconds: float) -> str:
    """実行時間（秒）を表示用文字列に整形する。"""
    return f"{seconds:.4f}s"


def _format_rss(peak_rss_kb: float) -> str:
    """ピークRSS（KB）をMB表示の文字列に整形する。

    小数第1位まで表示する（`_perf_harness._measure_point` の進捗ログと桁を
    揃える。実行時間側が両所とも `.4f` で揃っているのと同じ整理）。
    """
    return f"{peak_rss_kb / 1024:.1f}MB"


def _pivot_table(
    rows: list[dict],
    axis_key: str,
    libraries: list[str],
    include_rss: bool,
) -> str:
    """`axis_key`（n または k）を行、`libraries`を列とするMarkdown表を作る。

    Args:
        rows: 対象cov_type・軸に絞り込み済みの計測結果行のリスト。
        axis_key: 行の軸となるキー（"n" または "k"）。
        libraries: 列として並べるライブラリ名のリスト（表示順）。
        include_rss: Trueならピークメモリ使用量も併記する（n軸用）。

    Returns:
        Markdownのテーブル文字列。
    """
    axis_values = sorted({row[axis_key] for row in rows})
    header = f"| {axis_key} | " + " | ".join(libraries) + " |"
    separator = "|---" * (len(libraries) + 1) + "|"
    lines = [header, separator]

    for value in axis_values:
        cells = []
        for library in libraries:
            match = next(
                (
                    r
                    for r in rows
                    if r[axis_key] == value and r["library"] == library
                ),
                None,
            )
            if match is None:
                cells.append("-")
                continue
            cell = _format_time(match["time_median_s"])
            if include_rss:
                cell += f" / {_format_rss(match['peak_rss_kb'])}"
            cells.append(cell)
        lines.append(f"| {value:,} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def case_label(row: dict) -> str:
    """計測行の cov ケース名（`cov_case`。無い旧形式の結果は `cov_type`）。"""
    return row.get("cov_case") or row["cov_type"]


def default_case(meta: dict) -> str:
    """n・k・method 軸で回した既定の標準誤差のケース名。"""
    return meta.get("default_cov_case") or meta["cov_types"][0]


def case_title(case: dict) -> str:
    """`_meta["cov_cases"]` の1要素から、表に出す読みやすい名前を作る。

    例: "cluster (G=50, random)"・"cluster (G=n/10, sorted)"・"hc1"。
    """
    label, cov_type = case["label"], case["cov_type"]
    layout = case.get("cluster_layout")
    if layout is None:
        return label
    name = cov_type if label.startswith(f"{cov_type}_") else label
    groups = (
        f"G={case['n_clusters']}"
        if case.get("n_clusters") is not None
        else f"G=n/{case['cluster_size']}"
    )
    return f"{name} ({groups}, {layout})"


def format_ratio(ratio: float) -> str:
    """速度比（参照実装の時間 / 自パッケージの時間）を表示用に整形する。"""
    return f"{ratio:.2f}x" if ratio < 1 else f"{ratio:.1f}x"


def speedup(own_time: float, ref_time: float) -> str:
    """参照実装の時間 / 自パッケージの時間 を表示用に整形する。"""
    return format_ratio(ref_time / own_time)


def _render_axis_section(
    title: str,
    subtitle: str,
    axis_key: str,
    axis_results: list[dict],
    libraries: list[str],
    include_rss: bool,
) -> list[str]:
    """n軸・k軸それぞれのセクション（見出し＋表）を組み立てる。

    その軸で実際に計測されたライブラリのみを列にする（`PerfAdapter.
    k_sweep_libraries` で軸ごとにライブラリを絞る手法があるため。絞られた側を
    "-" で埋めた列を出さない）。n軸・k軸は既定の標準誤差だけなので表は1つ。
    標準誤差が複数混ざった結果（旧形式）は標準誤差ごとに小見出しを付けて分ける。
    n軸を複数の k で回した手法（`PerfAdapter.n_sweep_extra_k`）は、k ごとに
    小見出しを付けて分ける。
    """
    if not axis_results:
        return []
    present = [
        lib
        for lib in libraries
        if any(r["library"] == lib for r in axis_results)
    ]
    labels = list(dict.fromkeys(case_label(r) for r in axis_results))
    ks = (
        list(dict.fromkeys(r["k"] for r in axis_results))
        if axis_key == "n"
        else [None]
    )
    lines = [title, "", subtitle, ""]
    for label in labels:
        for k in ks:
            rows = [
                r
                for r in axis_results
                if case_label(r) == label and (k is None or r["k"] == k)
            ]
            headings = [label] if len(labels) > 1 else []
            if len(ks) > 1:
                headings.append(f"k={k}")
            if headings:
                lines += [f"### {', '.join(headings)}", ""]
            lines.append(_pivot_table(rows, axis_key, present, include_rss))
            lines.append("")
    return lines


def _render_cov_section(
    title: str,
    subtitle: str,
    cov_results: list[dict],
    libraries: list[str],
    cov_cases: list[dict],
    first_header: str,
    speedup_header: str,
) -> list[str]:
    """cov軸のセクション（標準誤差のケースごとに1行の表）を組み立てる。

    列は計測されたライブラリの `実行時間 / ピークRSS` と速度比（参照実装の時間 /
    自パッケージの時間。参照実装が2つ以上なら速い方との比）。参照実装で計測して
    いないケースの速度比は "-"。

    Args:
        title: セクション見出し。
        subtitle: 見出し直下の説明文。
        cov_results: cov軸の計測結果行。
        libraries: 列として並べるライブラリ名（表示順。先頭が自パッケージ）。
        cov_cases: `_meta["cov_cases"]`（行の並びと表示名のもと）。
        first_header: 1列目の見出し。
        speedup_header: 速度比列の見出し。
    """
    if not cov_results:
        return []
    present = [
        lib
        for lib in libraries
        if any(r["library"] == lib for r in cov_results)
    ]
    with_speedup = len(present) >= 2
    header = [first_header, *present] + (
        [speedup_header] if with_speedup else []
    )
    lines = [
        title,
        "",
        subtitle,
        "",
        "| " + " | ".join(header) + " |",
        "|---" * len(header) + "|",
    ]
    for case in cov_cases:
        rows = {
            r["library"]: r
            for r in cov_results
            if case_label(r) == case["label"]
        }
        if not rows:
            continue
        cells = [case_title(case)]
        for library in present:
            r = rows.get(library)
            cells.append(
                "-"
                if r is None
                else f"{_format_time(r['time_median_s'])} / "
                f"{_format_rss(r['peak_rss_kb'])}"
            )
        if with_speedup:
            own = rows.get(present[0])
            ref_times = [
                rows[lib]["time_median_s"]
                for lib in present[1:]
                if lib in rows
            ]
            cells.append(
                speedup(own["time_median_s"], min(ref_times))
                if own and ref_times
                else "-"
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def method_size_cells(rows: list[dict], method: str) -> list[str]:
    """method 軸の表の n・k の列（その method の計測行の値）。"""
    row = next(r for r in rows if r["method"] == method)
    return [f"{row['n']:,}", str(row["k"])]


def _render_method_section(
    method_results: list[dict], libraries: list[str], meta: dict
) -> list[str]:
    """method軸（bfgs/lbfgs、gmm 等を代表点で計測）のセクションを組み立てる。

    行=method、列=library の1表のみ（既定の標準誤差）。既定の method
    （`default_method`）は n軸の同条件（n=method_sweep_n）を参照する。
    大きさが method で違う手法（`meta["method_sizes"]`）は、n・k の列を足す。
    """
    if not method_results:
        return []
    n = meta.get("method_sweep_n")
    n_label = f"{n:,}" if isinstance(n, int) else str(n)
    default_method = meta.get("default_method", "newton")
    sized = bool(meta.get("method_sizes"))
    size_label = (
        "n・k は表の列"
        if sized
        else f"k={meta['n_sweep_fixed_k']}, n={n_label}固定"
    )
    lines = [
        f"## method軸（{default_case(meta)}, {size_label}）",
        "",
        (
            f"実行時間（秒、中央値）。{default_method} は n軸の同条件"
            f"（n={n_label}, k={meta['n_sweep_fixed_k']}）を参照。"
        ),
        "",
    ]
    # method 軸で実際に計測されたライブラリのみを列にする（n/k 軸の
    # `_render_axis_section` と同じ扱い）。
    present = [
        lib
        for lib in libraries
        if any(r["library"] == lib for r in method_results)
    ]
    methods = sorted({r["method"] for r in method_results})
    size_columns = ["n", "k"] if sized else []
    header = ["method", *size_columns, *present]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|---" * len(header) + "|")
    for m in methods:
        cells = []
        if sized:
            cells += method_size_cells(method_results, m)
        for library in present:
            match = next(
                (
                    r
                    for r in method_results
                    if r["method"] == m and r["library"] == library
                ),
                None,
            )
            cells.append(
                _format_time(match["time_median_s"]) if match else "-"
            )
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def render(report: dict) -> str:
    """`_perf_harness.build_report()`のレポート辞書からMarkdown全文を組み立てる。

    Args:
        report: `performance/_perf_harness.py`の`build_report()`が返す辞書
            （`compare_<method>.py --output`で書き出されたJSONを読み込んだもの）。

    Returns:
        Job Summaryにそのまま書き出せるMarkdown文字列。
    """
    meta = report["_meta"]
    method: str = meta.get("method", "ols")
    libraries: list[str] = meta["libraries"]
    results: list[dict] = report["results"]

    lines = [
        f"# {method.upper()}パフォーマンス比較",
        "",
        (
            f"生成日時: {meta['generated_at']} / repeats={meta['repeats']} / "
            f"seed={meta['seed']}"
        ),
        "",
        "> [!NOTE]",
        (
            "> GitHub Actionsランナーは共有インフラのため実行時間が変動しうる。"
            "CI上の数値は参考値であり、ローカルdevcontainerでの数値ほど"
            "安定しない前提で読むこと"
            f"（`docs/performance/{method}.md`参照）。"
        ),
        "",
    ]

    # PerfAdapter.check_report が返した警告（比率ベースのデグレ・パフォーマンス
    # 悪化検知。`_perf_harness.PerfAdapter` docstring 参照）。
    warnings: list[str] = meta.get("warnings") or []
    if warnings:
        lines.append("> [!WARNING]")
        lines += [f"> {w}" for w in warnings]
        lines.append("")

    # PerfAdapter.max_n_iter の超過（ジョブを失敗させる検査。警告とは別扱い）。
    failures: list[str] = meta.get("failures") or []
    if failures:
        lines.append("> [!CAUTION]")
        lines += [f"> {f}" for f in failures]
        lines.append("")

    n_subtitle = (
        f"{default_case(meta)}。実行時間（秒、中央値） / ピークRSS（MB）"
    )
    engine_only_n = meta.get("n_sweep_engine_only") or []
    if engine_only_n:
        joined = "/".join(f"{n:,}" for n in engine_only_n)
        n_subtitle += (
            f"（n={joined} は大標本での engine の回帰検知用で "
            f"{default_case(meta)} のみ。全ライブラリでは回さない）"
        )
    n_ks = [meta["n_sweep_fixed_k"], *(meta.get("n_sweep_extra_k") or [])]
    n_title = (
        f"## n軸（k={'・'.join(map(str, n_ks))}）"
        if len(n_ks) > 1
        else f"## n軸（k={n_ks[0]}固定）"
    )
    lines += _render_axis_section(
        title=n_title,
        subtitle=n_subtitle,
        axis_key="n",
        axis_results=[r for r in results if r["axis"] == "n"],
        libraries=libraries,
        include_rss=True,
    )
    lines += _render_axis_section(
        title=f"## k軸（n={meta['k_sweep_fixed_n']:,}固定）",
        subtitle=f"{default_case(meta)}。実行時間（秒、中央値）",
        axis_key="k",
        axis_results=[r for r in results if r["axis"] == "k"],
        libraries=libraries,
        include_rss=False,
    )
    lines += _render_cov_section(
        title=(
            f"## cov軸（n={meta['cov_sweep_n']:,}, "
            f"k={meta['n_sweep_fixed_k']}固定）"
            if meta.get("cov_sweep_n")
            else "## cov軸"
        ),
        subtitle=(
            "標準誤差の種類ごとの実行時間（秒、中央値） / ピークRSS（MB）。"
            "速度比は参照実装の時間 / 自パッケージの時間（1未満なら参照実装が"
            "速い。参照実装が2つ以上なら速い方との比）。参照実装に同等の標準誤差が"
            "無いケースは自パッケージのみ。"
        ),
        cov_results=[r for r in results if r["axis"] == "cov"],
        libraries=libraries,
        cov_cases=meta.get("cov_cases") or [],
        first_header="標準誤差",
        speedup_header="速度比",
    )
    lines += _render_method_section(
        [r for r in results if r["axis"] == "method"], libraries, meta
    )

    return "\n".join(lines)


def render_comparison(report: dict) -> str:
    """基準の版との比較（`_regression`）のレポートをMarkdownにする。

    退行した点だけを表にする。全点の値は結果JSONにある。
    """
    meta = report["_meta"]
    rows: list[dict] = report["results"]
    method = meta["method"]
    baseline = meta["baseline"]
    lines = [f"# {method.upper()}性能の退行チェック（基準: {baseline}）", ""]
    if meta["new_method"]:
        lines.append(
            "基準の版にこの手法の性能比較が無いため、比較していない。"
        )
        return "\n".join(lines) + "\n"

    flagged = [r for r in rows if r["slower"] or r["heavier"]]
    time_ratios = [(r["confirmed"] or r["first"])["time_ratio"] for r in rows]
    median = f"{statistics.median(time_ratios):.2f}" if rows else "-"
    lines += [
        (
            f"比べた点: {len(rows)} / 退行: {len(flagged)} / "
            f"基準の版に無い点: {len(report['skipped'])} / "
            f"基準の版が失敗した点: {len(report['failed'])}。"
            f"実行時間の比（現在 / 基準）の中央値: {median}。"
        ),
        (
            f"閾値: 実行時間 {meta['time_threshold']}倍、"
            f"ピークRSS {meta['rss_threshold']}倍（超えた点は"
            f"{meta['confirm_rounds']}往復測り直し、再現したものだけを出す）。"
        ),
        "",
    ]
    if flagged:
        lines += [
            "> [!WARNING]",
            f"> {baseline}より遅いか、メモリを多く使う点がある。",
            "",
            (
                "| axis | n | k | cov_case | method | 実行時間（基準 → 現在） "
                "| 比 | ピークRSS（基準 → 現在） | 比 |"
            ),
            "|---" * 9 + "|",
        ]
        for r in flagged:
            c = r["confirmed"]
            lines.append(
                f"| {r['axis']} | {r['n']:,} | {r['k']} | {r['cov_case']} "
                f"| {r['method']} "
                f"| {_format_time(c['baseline_time_s'])} → "
                f"{_format_time(c['current_time_s'])} "
                f"| {c['time_ratio']:.2f}x "
                f"| {_format_rss(c['baseline_rss_kb'])} → "
                f"{_format_rss(c['current_rss_kb'])} "
                f"| {c['rss_ratio']:.2f}x |"
            )
        lines.append("")
    for title, entries in (
        ("基準の版が失敗した点", report["failed"]),
        ("基準の版に無い点", report["skipped"]),
    ):
        if not entries:
            continue
        lines += [f"## {title}", ""]
        lines += [
            f"- {e['axis']} n={e['n']:,} k={e['k']} {e['cov_case']} "
            f"{e['method']}: `{e['reason']}`"
            for e in entries
        ]
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "report", type=Path, help="compare_<method>.pyが出力したJSON"
    )
    args = parser.parse_args()

    report_data = json.loads(args.report.read_text())
    if report_data["_meta"].get("kind") == "baseline_comparison":
        print(render_comparison(report_data))
    else:
        print(render(report_data))
