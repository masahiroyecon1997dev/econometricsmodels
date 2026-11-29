"""リファレンス実装の版の記載が、公開ページ・ピン・フィクスチャの間で食い違わないことのテスト。

版の一覧の正本は公開ページ`docs/guide/verification.md`の「Versions used to generate the
reference values: ...」の1文で、次の3つをこの一覧と照合する。

- 公開ページの本文で、他パッケージの挙動の主張の横に書いた版（「fixest 0.14.2では〜」等）。
  版をじかに書くのは、読者がリンクを辿らずに主張の版を知れるようにし、版を上げたときに
  旧版の検索で確かめ直すべき主張を洗い出せるようにするため。版を上げて一覧だけ直すと、
  ここで直し漏れた箇所が見つかる。
- 一覧の版と、その出どころのピン（Rパッケージは`.devcontainer/Dockerfile`の
  `remotes::install_version()`、Pythonのパッケージは`pyproject.toml`の`==`）。
- フィクスチャJSONの`_meta`に記録した版（`<名前>_version`）と、ピン（一覧に載らない
  ピン留め済みのパッケージを含む）。Rそのものの版はピンが無い（CRANのAPTリポジトリが
  最新を追う）ため、`_meta`の`r_version`を一覧のRと照合する。Rに同梱される推奨パッケージ
  （`BUNDLED_WITH_R`）も同じく、一覧の版と`_meta`を照合する。版を上げて一部の
  フィクスチャだけを作り直すと、ここで作り直し漏れが見つかる。

綴り: 公開ページ・一覧・ピンはCRAN・PyPIの綴り（`1.0-1`）で、文字列として完全一致を求める。
`_meta`はRの`packageVersion()`の綴り（`1.0.1`）なので、`_meta`との比較だけ`-`を`.`と
みなす（Rの`package_version`の比較と同じ）。
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
VERIFICATION_PAGE = DOCS / "guide" / "verification.md"
DOCKERFILE = ROOT / ".devcontainer" / "Dockerfile"
PYPROJECT = ROOT / "pyproject.toml"
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "benchmarks"

# 公開ページのうち、本文を手で書かない生成物。版の記載は生成元（性能比較のCI計測時の
# 環境、エラーカタログ）が決めるので、ここでは照合しない。
GENERATED_PAGES = {"error-codes.md", "performance-results.md"}
# 手書きのページに埋め込んだ生成ブロック（`performance.render_docs_results`が書く）。
GENERATED_BLOCK = re.compile(
    r"<!-- BEGIN GENERATED SUMMARY.*?<!-- END GENERATED SUMMARY -->",
    re.DOTALL,
)

PUBLIC_PAGES = sorted(
    p
    for p in [DOCS / "index.md", DOCS / "getting-started.md"]
    + [
        p
        for d in ("usage", "api", "guide", "methods")
        for p in (DOCS / d).glob("*.md")
    ]
    if p.name not in GENERATED_PAGES
)

FIXTURES = sorted(FIXTURE_DIR.glob("*.json"))

# `_meta`に版を記録しているが、ピン留めしていないパッケージ。版は他のパッケージの
# 依存として解決されるため、照合する相手が無い。
UNPINNED_META_PACKAGES = {
    # linearmodels・statsmodelsの依存。`pyproject.toml`ではピンせず、`uv.lock`が決める。
    "pandas": "resolved through uv.lock as a dependency of the Python references",
    # ivDiagの依存。`install_version(upgrade = "never")`が導入時のCRANの版を引き込む。
    "lfe": "pulled in by ivDiag at image build time",
    # Rの推奨パッケージで、r-baseに同梱される（AER::tobitの土台）。
    "survival": "bundled with R itself",
}

# Rに同梱される推奨パッケージのうち、リファレンスそのものとして公開ページの版の一覧に
# 載せるもの。ピンは無い（Rと一緒に入る）ので、Rそのものと同じく一覧の版を`_meta`と照合する。
BUNDLED_WITH_R = {
    # OrderedLogitのクロスチェック・hc1/opgの主リファレンス（`MASS::polr`）。
    "MASS": "MASS::polr is the reference for OrderedLogit",
}

VERSION_LIST = re.compile(
    r"Versions used to generate the reference values: (?P<body>.+?)\. "
    r"Statements on this site"
)
VERSION = r"\d+(?:[.-]\d+)+"


def _version_list() -> dict[str, str]:
    """公開ページの版の一覧を`{パッケージ名: 版}`で返す（Rを含む）。"""
    match = VERSION_LIST.search(VERIFICATION_PAGE.read_text(encoding="utf-8"))
    assert match, (
        f"{VERIFICATION_PAGE.name} has no version list "
        "('Versions used to generate the reference values: ...')"
    )
    versions = {}
    for item in re.split(r",\s*|\s+with\s+|\s+and\s+", match["body"]):
        name, _, version = item.strip().rpartition(" ")
        assert name and re.fullmatch(VERSION, version), (
            f"cannot read '{item}' in the version list as '<package> <version>'"
        )
        versions[name] = version
    return versions


def _pins() -> dict[str, str]:
    """ピン留めした版を`{パッケージ名: 版}`で返す（RはDockerfile、Pythonはpyproject）。"""
    pins = dict(
        re.findall(
            r'install_version\("([^"]+)", version = "([^"]+)"',
            DOCKERFILE.read_text(encoding="utf-8"),
        )
    )
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    for group in pyproject.get("dependency-groups", {}).values():
        for requirement in group:
            match = re.fullmatch(
                r"([A-Za-z0-9_.-]+)(?:\[[^]]*\])?==(\S+)", requirement
            )
            if match:
                pins[match[1]] = match[2]
    return pins


def _normalize(version: str) -> str:
    """`-`を`.`とみなした版（Rの`package_version`の比較と同じ）。"""
    return version.replace("-", ".")


VERSIONS = _version_list()
PINS = _pins()
# `_meta`のキーは大文字小文字が揺れる（`ivdiag_version`）ので、小文字で引く。
PINS_BY_LOWER = {
    name.lower(): (name, version) for name, version in PINS.items()
}


# ── 公開ページの本文と版の一覧 ───────────────────────────────────────


@pytest.mark.parametrize(
    "page", PUBLIC_PAGES, ids=lambda p: p.relative_to(DOCS).as_posix()
)
def test_inline_versions_match_version_list(page):
    """本文で`<パッケージ> <版>`と書いた版が、一覧の版と完全に一致する。"""
    text = GENERATED_BLOCK.sub("", page.read_text(encoding="utf-8"))
    names = "|".join(
        re.escape(name) for name in sorted(VERSIONS, key=len, reverse=True)
    )
    mention = re.compile(
        rf"(?<![\w/.-])`?(?P<name>{names})`?\s+(?P<version>{VERSION})"
    )
    stale = [
        f"line {text.count(chr(10), 0, m.start()) + 1}: "
        f"{m['name']} {m['version']} (listed: {VERSIONS[m['name']]})"
        for m in mention.finditer(text)
        if m["version"] != VERSIONS[m["name"]]
    ]
    assert not stale, (
        f"{page.name} states versions that differ from the version list in "
        f"{VERIFICATION_PAGE.name}: " + "; ".join(stale)
    )


# ── 版の一覧とピン ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name",
    sorted(n for n in VERSIONS if n != "R" and n not in BUNDLED_WITH_R),
    ids=str,
)
def test_version_list_matches_pins(name):
    """一覧の版が、Dockerfile・pyprojectのピンと完全に一致する（Rそのものと、Rに
    同梱される`BUNDLED_WITH_R`を除く）。"""
    assert name in PINS, (
        f"{name} is in the version list of {VERIFICATION_PAGE.name} but is not "
        "pinned in .devcontainer/Dockerfile or pyproject.toml"
    )
    assert VERSIONS[name] == PINS[name], (
        f"{name}: the version list says {VERSIONS[name]}, the pin says "
        f"{PINS[name]}"
    )


# ── フィクスチャの`_meta`とピン ──────────────────────────────────────


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.name)
def test_fixture_meta_versions_match_pins(fixture):
    """`_meta`の`<名前>_version`が、ピン（Rそのものと`BUNDLED_WITH_R`は一覧の版）と一致する。"""
    meta = json.loads(fixture.read_text(encoding="utf-8"))["_meta"]
    mismatched = []
    for key, recorded in meta.items():
        if not key.endswith("_version"):
            continue
        package = key.removesuffix("_version")
        if package.lower() == "r":
            # `4.5.3`と`R version 4.5.3 (2026-03-11)`の2つの書き方がある。
            found = re.search(r"\d+\.\d+\.\d+", str(recorded))
            if found:
                recorded = found[0]
            name, expected = "R", VERSIONS["R"]
        elif package in BUNDLED_WITH_R:
            name, expected = package, VERSIONS[package]
        elif package in UNPINNED_META_PACKAGES:
            continue
        else:
            assert package.lower() in PINS_BY_LOWER, (
                f"{fixture.name}: _meta records {key}, but {package} is not "
                "pinned in .devcontainer/Dockerfile or pyproject.toml. Pin it, "
                "or add it to UNPINNED_META_PACKAGES with the reason"
            )
            name, expected = PINS_BY_LOWER[package.lower()]
        if _normalize(str(recorded)) != _normalize(expected):
            mismatched.append(f"{name} {recorded} (pinned: {expected})")
    assert not mismatched, (
        f"{fixture.name} was generated with versions that differ from the pins; "
        "regenerate it: " + "; ".join(mismatched)
    )


def test_bundled_with_r_packages_are_in_version_list():
    """`BUNDLED_WITH_R`のパッケージは一覧に載っている（`_meta`の照合相手になるため）。"""
    missing = sorted(set(BUNDLED_WITH_R) - set(VERSIONS))
    assert not missing, (
        f"{missing} are in BUNDLED_WITH_R but not in the version list of "
        f"{VERIFICATION_PAGE.name}"
    )
