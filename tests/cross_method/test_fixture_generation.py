"""フィクスチャ生成の道具（`regenerate_all`・`run_fixture_cli`）のテスト。

生成スクリプトそのものは実行しない（時間がかかり、Rも必要なため）。次を確認する。

- 生成スクリプトの一覧に漏れがなく、出力先が重ならない（並列実行の前提）。
- `--only`・`--jobs`などの指定と、失敗の報告。
- 統計量のJSONと行列のJSONへの書き分け。
- 生成スクリプトとして起動したプロセスだけ、線形代数のスレッド数が1になる。
- 実データの一時CSVは、複数のスレッドから呼んでも1回だけ書く。
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pytest

from benchmark import regenerate_all
from benchmark.common import BENCHMARKS_DIR, driver
from benchmark.common.cov_fixtures import cov_fixture_path
from benchmark.panel import fe_iv_real

REPO_ROOT = Path(__file__).resolve().parents[2]


def _module(name: str, family: str = "linear") -> str:
    return f"benchmark.{family}.fixtures.generate_{name}_fixtures"


def _file_name(value: ast.expr) -> str:
    """`BENCHMARKS_DIR / "<名前>.json"`の形の式から、ファイル名を取り出す。"""
    names = [
        node.value
        for node in ast.walk(value)
        if isinstance(node, ast.Constant)
    ]
    assert len(names) == 1, ast.unparse(value)
    return names[0]


def _generator_outputs() -> list[tuple[str, str | None]]:
    """全生成スクリプトが`run_fixture_cli`に渡す出力ファイル名。

    スクリプトごとに(統計量のJSON, 行列のJSON。無ければ`None`)を返す。スクリプトは
    importせず、ソースの呼び出しを読む。
    """
    outputs: list[tuple[str, str | None]] = []
    for module in regenerate_all._FIXTURE_MODULES:
        source = REPO_ROOT / (module.replace(".", "/") + ".py")
        calls = [
            node
            for node in ast.walk(ast.parse(source.read_text("utf-8")))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "run_fixture_cli"
        ]
        assert len(calls) == 1, module
        keywords = {k.arg: k.value for k in calls[0].keywords}
        cov = keywords.get("cov_output")
        outputs.append(
            (
                _file_name(calls[0].args[1]),
                None if cov is None else _file_name(cov),
            )
        )
    return outputs


def _output_names() -> list[str]:
    return [name for pair in _generator_outputs() for name in pair if name]


# ── 生成スクリプトの一覧 ──────────────────────────────────────────────


def test_every_generator_script_is_listed_once():
    scripts = sorted(
        ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        for path in REPO_ROOT.glob("benchmark/*/fixtures/generate_*.py")
    )

    assert sorted(regenerate_all._FIXTURE_MODULES) == scripts


def test_slowest_names_are_listed_generators():
    names = {
        regenerate_all._short_name(module)
        for module in regenerate_all._FIXTURE_MODULES
    }

    assert set(regenerate_all._SLOWEST) <= names


def test_no_two_generators_write_the_same_file():
    counts = Counter(_output_names())

    assert [name for name, count in counts.items() if count > 1] == []


def test_every_committed_fixture_has_a_generator():
    committed = {path.name for path in BENCHMARKS_DIR.glob("*.json")}

    assert set(_output_names()) == committed


def test_each_cov_output_pairs_with_its_statistics_output():
    mismatched = [
        (output, cov)
        for output, cov in _generator_outputs()
        if cov is not None and cov != cov_fixture_path(Path(output)).name
    ]

    assert mismatched == []


def test_statistics_fixtures_have_no_covariance_matrix():
    # `cov_output`を渡し忘れた生成スクリプトは、行列を統計量のJSONに書く。
    with_matrix = [
        output
        for output, _ in _generator_outputs()
        if '"cov_params":' in (BENCHMARKS_DIR / output).read_text("utf-8")
    ]

    assert with_matrix == []


# ── --only ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("patterns", "expected"),
    [
        (["ols"], [_module("ols")]),
        (["linear.ols"], [_module("ols")]),
        (
            ["ols_white*"],
            [_module("ols_white"), _module("ols_white_crosscheck")],
        ),
        # 指定の順ではなく一覧の順で返し、重なる指定は1回にまとめる。
        (["wls", "ols", "linear.ols"], [_module("ols"), _module("wls")]),
    ],
)
def test_select_modules(patterns, expected):
    assert regenerate_all.select_modules(patterns) == expected


def test_select_modules_by_family():
    expected = [
        module
        for module in regenerate_all._FIXTURE_MODULES
        if module.startswith("benchmark.iv.")
    ]

    assert regenerate_all.select_modules(["iv.*"]) == expected


@pytest.mark.parametrize("patterns", [["nope"], ["ols", "panel.ols"]])
def test_select_modules_rejects_a_pattern_without_match(patterns):
    with pytest.raises(ValueError, match="no fixture module matches"):
        regenerate_all.select_modules(patterns)


# ── 並列実行 ──────────────────────────────────────────────────────────


def test_regenerate_fixtures_starts_slow_modules_first(monkeypatch):
    first, second = regenerate_all._SLOWEST[:2]
    modules = [_module("a"), _module(second), _module("b"), _module(first)]
    called: list[str] = []

    def run(module):
        called.append(module)
        return 0, "", 0.0

    monkeypatch.setattr(regenerate_all, "_run_module", run)

    assert regenerate_all.regenerate_fixtures(modules, jobs=1) == []
    assert called == [
        _module(first),
        _module(second),
        _module("a"),
        _module("b"),
    ]


def test_regenerate_fixtures_reports_failures(monkeypatch, capsys):
    slow = regenerate_all._SLOWEST[0]
    modules = [_module("a"), _module("b"), _module(slow)]

    def run(module):
        if module == _module("b"):
            return 0, "", 1.0
        return 1, f"boom in {module}", 2.0

    monkeypatch.setattr(regenerate_all, "_run_module", run)

    failed = regenerate_all.regenerate_fixtures(modules, jobs=1)

    # 実行した順（遅いものが先）ではなく、渡した順で返す。
    assert failed == [_module("a"), _module(slow)]
    out = capsys.readouterr().out
    assert f"[ok] {_module('b')}" in out
    assert f"[FAILED] {_module('a')}" in out
    assert f"boom in {_module('a')}" in out
    assert "(3/3, " in out


@pytest.mark.parametrize("jobs", [1, 3])
def test_regenerate_fixtures_runs_jobs_modules_at_once(monkeypatch, jobs):
    # `jobs`本がそろうまで、どのモジュールも終わらない。
    barrier = threading.Barrier(jobs, timeout=10)
    lock = threading.Lock()
    running: list[str] = []
    peak: list[int] = []

    def run(module):
        with lock:
            running.append(module)
            peak.append(len(running))
        barrier.wait()
        with lock:
            running.remove(module)
        return 0, "", 0.0

    monkeypatch.setattr(regenerate_all, "_run_module", run)
    modules = [_module(f"m{i}") for i in range(jobs * 2)]

    assert regenerate_all.regenerate_fixtures(modules, jobs=jobs) == []
    assert max(peak) == jobs


def test_regenerate_fixtures_cancels_pending_modules(monkeypatch):
    modules = [_module(name) for name in "abcd"]
    called: list[str] = []
    pools: list[ThreadPoolExecutor] = []
    shutting_down = threading.Event()

    class Pool(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

        def shutdown(self, wait=True, *, cancel_futures=False):
            # 取り消しを済ませてから、実行中のモジュールを終わらせる。
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            shutting_down.set()
            super().shutdown(wait=wait)

    def run(module):
        called.append(module)
        if module == _module("a"):
            raise KeyboardInterrupt
        shutting_down.wait(timeout=10)
        return 0, "", 0.0

    monkeypatch.setattr(regenerate_all, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(regenerate_all, "_run_module", run)

    with pytest.raises(KeyboardInterrupt):
        regenerate_all.regenerate_fixtures(modules, jobs=1)
    # 取り消されていないモジュールは、ここで全て実行される。
    pools[0].shutdown(wait=True)
    assert set(called) <= {_module("a"), _module("b")}


def test_run_module_runs_from_the_repository_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # 環境変数でもリポジトリが見つかると、実行場所の指定を確かめられない。
    monkeypatch.delenv("PYTHONPATH", raising=False)

    returncode, _, seconds = regenerate_all._run_module(
        "benchmark.iv.constants"
    )

    assert returncode == 0
    assert seconds > 0


def test_run_module_returns_the_error_of_a_failed_run():
    returncode, tail, _ = regenerate_all._run_module(
        "benchmark.does_not_exist"
    )

    assert returncode != 0
    assert "No module named" in tail


# ── regenerate_allの引数 ──────────────────────────────────────────────


@pytest.fixture
def main_calls(monkeypatch):
    """`main()`が呼ぶ処理を記録に置き換える。"""
    calls: dict = {"datasets": 0, "fixtures": []}

    def datasets():
        calls["datasets"] += 1

    def fixtures(modules, jobs):
        calls["fixtures"].append((list(modules), jobs))
        return []

    monkeypatch.setattr(regenerate_all, "regenerate_datasets", datasets)
    monkeypatch.setattr(regenerate_all, "regenerate_fixtures", fixtures)
    return calls


def _run_main(monkeypatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["regenerate_all", *args])
    return regenerate_all.main()


@pytest.mark.parametrize(
    ("args", "datasets", "modules"),
    [
        ([], 1, regenerate_all._FIXTURE_MODULES),
        (["--datasets-only"], 1, None),
        (["--fixtures-only"], 0, regenerate_all._FIXTURE_MODULES),
        (["--only", "ols"], 0, [_module("ols")]),
        (
            ["--only", "wls", "--only", "ols"],
            0,
            [_module("ols"), _module("wls")],
        ),
    ],
)
def test_main_chooses_what_to_regenerate(
    monkeypatch, main_calls, args, datasets, modules
):
    assert _run_main(monkeypatch, *args, "--jobs", "3") == 0
    assert main_calls["datasets"] == datasets
    assert main_calls["fixtures"] == (
        [] if modules is None else [(modules, 3)]
    )


@pytest.mark.parametrize(("cpus", "jobs"), [(64, 8), (2, 2), (None, 1)])
def test_main_default_jobs(monkeypatch, main_calls, cpus, jobs):
    monkeypatch.setattr(regenerate_all.os, "cpu_count", lambda: cpus)

    assert _run_main(monkeypatch, "--fixtures-only") == 0
    assert main_calls["fixtures"][0][1] == jobs


@pytest.mark.parametrize(
    "args",
    [
        ["--jobs", "0"],
        ["--only", "nope"],
        ["--only", "ols", "--datasets-only"],
        ["--only", "ols", "--fixtures-only"],
    ],
)
def test_main_rejects_arguments_before_doing_anything(
    monkeypatch, main_calls, args
):
    with pytest.raises(SystemExit) as error:
        _run_main(monkeypatch, *args)

    assert error.value.code == 2
    assert main_calls == {"datasets": 0, "fixtures": []}


def test_main_returns_1_when_a_module_fails(monkeypatch, main_calls, capsys):
    monkeypatch.setattr(
        regenerate_all,
        "regenerate_fixtures",
        lambda modules, jobs: list(modules),
    )

    assert _run_main(monkeypatch, "--only", "ols") == 1
    assert _module("ols") in capsys.readouterr().out


# ── 統計量と行列の書き分け ────────────────────────────────────────────

COV = {"x1": {"x1": 0.25}}
PARAMS = {"x1": 1.5}


def _build_fixtures() -> dict:
    return {
        "synthetic": {
            "baseline": {
                "classical": {"params": PARAMS, "cov_params": COV},
                "predict": [1.0],
            }
        },
        "_meta": {
            "method": "OLS",
            "primary_reference": "reference",
            "note": "only for the statistics file",
            "generated_at": "2000-01-01T00:00:00+00:00",
            "reference_version": "1.0",
        },
    }


@pytest.mark.parametrize(
    ("args", "stats_path", "cov_path"),
    [
        ([], "default/stats.json", "default_cov/stats_cov.json"),
        # `--output`だけを指定したら、行列のパスもそこから作る。
        (["--output", "new/a.json"], "new/a.json", "new/a_cov.json"),
        (
            ["--output", "new/a_crosscheck.json"],
            "new/a_crosscheck.json",
            "new/a_cov_crosscheck.json",
        ),
        # 既定のディレクトリに別名で書いても、既定の行列は上書きしない。
        (
            ["--output", "default_cov/stats_new.json"],
            "default_cov/stats_new.json",
            "default_cov/stats_new_cov.json",
        ),
        (
            ["--output", "new/a.json", "--cov-output", "other/b.json"],
            "new/a.json",
            "other/b.json",
        ),
        (
            ["--cov-output", "other/b.json"],
            "default/stats.json",
            "other/b.json",
        ),
    ],
)
def test_run_fixture_cli_writes_both_files_from_one_build(
    monkeypatch, tmp_path, args, stats_path, cov_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate", *args])
    builds: list[None] = []

    def build():
        builds.append(None)
        return _build_fixtures()

    driver.run_fixture_cli(
        build,
        tmp_path / "default" / "stats.json",
        cov_output=tmp_path / "default_cov" / "stats_cov.json",
        cov_purpose="purpose",
    )

    assert len(builds) == 1
    written = {
        path.relative_to(tmp_path).as_posix()
        for path in tmp_path.rglob("*.json")
    }
    assert written == {stats_path, cov_path}

    stats = json.loads((tmp_path / stats_path).read_text("utf-8"))
    assert stats["synthetic"]["baseline"] == {
        "classical": {"params": PARAMS},
        "predict": [1.0],
    }
    assert stats["_meta"] == _build_fixtures()["_meta"]

    cov = json.loads((tmp_path / cov_path).read_text("utf-8"))
    assert cov["synthetic"] == {"baseline": {"classical": {"cov_params": COV}}}
    meta = cov["_meta"]
    assert meta.pop("generated_at") != "2000-01-01T00:00:00+00:00"
    assert meta == {
        "method": "OLS",
        "primary_reference": "reference",
        "purpose": "purpose",
        # 出力先を変えても、対応する統計量のフィクスチャの名前を残す。
        "source_fixture": "stats.json",
        "reference_version": "1.0",
    }


def test_run_fixture_cli_without_cov_output_writes_one_file(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(sys, "argv", ["generate"])

    driver.run_fixture_cli(_build_fixtures, tmp_path / "stats.json")

    assert [path.name for path in tmp_path.iterdir()] == ["stats.json"]
    written = json.loads((tmp_path / "stats.json").read_text("utf-8"))
    assert written == _build_fixtures()


def test_run_fixture_cli_without_cov_output_rejects_the_option(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(sys, "argv", ["generate", "--cov-output", "b.json"])

    with pytest.raises(SystemExit):
        driver.run_fixture_cli(_build_fixtures, tmp_path / "stats.json")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "kwargs", [{"cov_output": "cov.json"}, {"cov_purpose": "purpose"}]
)
def test_run_fixture_cli_requires_cov_output_and_purpose_together(
    tmp_path, kwargs
):
    with pytest.raises(ValueError, match="together"):
        driver.run_fixture_cli(
            _build_fixtures, tmp_path / "stats.json", **kwargs
        )


# ── 実データの一時CSV ─────────────────────────────────────────────────


def test_real_csv_path_writes_once_across_threads(monkeypatch):
    name = fe_iv_real.REAL_DATASETS[0]
    threads = 4
    barrier = threading.Barrier(threads, timeout=10)
    writes: list[Path] = []
    write_csv = pl.DataFrame.write_csv

    def slow_write_csv(frame, path):
        writes.append(path)
        # 書き終わる前に、他のスレッドが`real_csv_path`に入れるようにする。
        time.sleep(0.2)
        write_csv(frame, path)

    def call(_):
        barrier.wait()
        return fe_iv_real.real_csv_path(name)

    monkeypatch.setattr(pl.DataFrame, "write_csv", slow_write_csv)
    fe_iv_real._write_real_csv.cache_clear()

    with ThreadPoolExecutor(max_workers=threads) as pool:
        paths = list(pool.map(call, range(threads)))

    assert len(writes) == 1
    assert set(paths) == set(writes)


# ── 線形代数のスレッド数 ──────────────────────────────────────────────

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("benchmark.linear.fixtures.generate_ols_fixtures", "1"),
        ("benchmark.regenerate_all", "8"),
        ("tests/linear", "8"),
    ],
)
def test_only_generator_processes_use_one_thread(argument, expected):
    # `python -m <モジュール>`と同じく、モジュール名を起動時の引数に含める。
    code = (
        "import json, os, benchmark; "
        f"print(json.dumps([os.environ[k] for k in {THREAD_VARIABLES!r}]))"
    )

    proc = subprocess.run(
        [sys.executable, "-c", code, argument],
        cwd=REPO_ROOT,
        env={**os.environ, **dict.fromkeys(THREAD_VARIABLES, "8")},
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(proc.stdout) == [expected] * len(THREAD_VARIABLES)
