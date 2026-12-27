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
  （`BUNDLED_WITH_R`）も同じく、一覧の版と`_meta`を照合する。照合する相手の無い
  パッケージ（`UNPINNED_META_PACKAGES`）は、全フィクスチャで記録した版が1つにそろうことを
  確かめる。版を上げて一部のフィクスチャだけを作り直すと、ここで作り直し漏れが見つかる。

docstring（APIページに描画される）とコードのコメントは照合しない。docstringには今は版の
記載が無く、コメントには経緯の説明として旧版を書くことがあるため。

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
from _constants import BENCHMARKS_DIR

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
VERIFICATION_PAGE = DOCS / "guide" / "verification.md"
DOCKERFILE = ROOT / ".devcontainer" / "Dockerfile"
PYPROJECT = ROOT / "pyproject.toml"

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

FIXTURES = sorted(BENCHMARKS_DIR.glob("*.json"))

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
    # OrderedLogit・OrderedProbitのクロスチェック・hc1/opgの主リファレンス（`MASS::polr`）。
    "MASS": "MASS::polr is the reference for OrderedLogit and OrderedProbit",
    # MultinomialLogitのクロスチェック・hc1/opgの主リファレンス（`nnet::multinom`）。
    "nnet": "nnet::multinom is the reference for MultinomialLogit",
}

# 文が折り返されても読めるように、改行をまたいで探す。
VERSION_LIST = re.compile(
    r"Versions used to generate the reference values:\s+(?P<body>.+?)\.\s+"
    r"Statements on this site",
    re.DOTALL,
)
VERSION = r"\d+(?:[.-]\d+)+"


def _version_list() -> dict[str, str]:
    """公開ページの版の一覧を`{パッケージ名: 版}`で返す（Rを含む）。"""
    match = VERSION_LIST.search(VERIFICATION_PAGE.read_text(encoding="utf-8"))
    assert match, (
        f"{VERIFICATION_PAGE.name} has no version list "
        "('Versions used to generate the reference values: ...')"
    )
    body = " ".join(match["body"].split())
    versions = {}
    # `, and`（オックスフォードコンマ）を`,`より先に切る。
    for item in re.split(r",?\s+and\s+|,\s*|\s+with\s+", body):
        name, _, version = item.strip().rpartition(" ")
        assert name and re.fullmatch(VERSION, version), (
            f"cannot read '{item}' in the version list as '<package> <version>'"
        )
        versions[name] = version
    # `_meta`の`r_version`の照合相手。Rそのものはピンが無く、一覧だけが版を持つ。
    assert "R" in versions, (
        f"the version list of {VERIFICATION_PAGE.name} has no 'R <version>' "
        "entry, which the fixtures' r_version is checked against"
    )
    return versions


def _pins() -> dict[str, str]:
    """ピン留めした版を`{パッケージ名: 版}`で返す（RはDockerfile、Pythonはpyproject）。

    コメント行の`install_version()`は読まない。同じパッケージを2つの版でピンしていたら
    失敗にする（どちらが効いているか、この検査からは分からないため）。
    """
    found: list[tuple[str, str]] = []
    for line in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        found += re.findall(
            r'install_version\("([^"]+)", version = "([^"]+)"', line
        )
    pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    for group in pyproject.get("dependency-groups", {}).values():
        for requirement in group:
            match = re.fullmatch(
                r"([A-Za-z0-9_.-]+)(?:\[[^]]*\])?==(\S+)", requirement
            )
            if match:
                found.append((match[1], match[2]))
    pins: dict[str, str] = {}
    for name, version in found:
        assert pins.setdefault(name, version) == version, (
            f"{name} is pinned to both {pins[name]} and {version} in "
            ".devcontainer/Dockerfile or pyproject.toml"
        )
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
BUNDLED_BY_LOWER = {name.lower(): name for name in BUNDLED_WITH_R}
UNPINNED_LOWER = {name.lower() for name in UNPINNED_META_PACKAGES}


def _meta_versions(fixture: Path) -> dict[str, str]:
    """フィクスチャの`_meta`の`<名前>_version`を`{名前: 記録した版}`で返す。"""
    meta = json.loads(fixture.read_text(encoding="utf-8"))["_meta"]
    return {
        key.removesuffix("_version"): str(value)
        for key, value in meta.items()
        if key.endswith("_version")
    }


# ── 公開ページの本文と版の一覧 ───────────────────────────────────────


@pytest.mark.parametrize(
    "page", PUBLIC_PAGES, ids=lambda p: p.relative_to(DOCS).as_posix()
)
def test_inline_versions_match_version_list(page):
    """本文で`<パッケージ> <版>`と書いた版が、一覧の版と完全に一致する。

    パッケージ名はコード書式（`` `momentfit` 1.0-1 ``）・リンク（`[fixest](url) 0.14.2`）でも
    よく、版の前の`v`（`fixest v0.14.2`）も読む。
    """
    text = GENERATED_BLOCK.sub("", page.read_text(encoding="utf-8"))
    names = "|".join(
        re.escape(name) for name in sorted(VERSIONS, key=len, reverse=True)
    )
    mention = re.compile(
        rf"(?<![\w/.-])(?:\[`?(?P<linked>{names})`?\]\([^)]*\)"
        rf"|`?(?P<plain>{names})`?)\s+v?(?P<version>{VERSION})"
    )
    stale = []
    for m in mention.finditer(text):
        name = m["linked"] or m["plain"]
        if m["version"] != VERSIONS[name]:
            stale.append(
                f"line {text.count(chr(10), 0, m.start()) + 1}: "
                f"{name} {m['version']} (listed: {VERSIONS[name]})"
            )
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
    mismatched = []
    for package, recorded in _meta_versions(fixture).items():
        lower = package.lower()
        if lower == "r":
            # `4.5.3`と`R version 4.5.3 (2026-03-11)`の2つの書き方がある。
            found = re.search(r"\d+\.\d+\.\d+", recorded)
            if found:
                recorded = found[0]
            name, expected = "R", VERSIONS["R"]
        elif lower in BUNDLED_BY_LOWER:
            name = BUNDLED_BY_LOWER[lower]
            assert name in VERSIONS, (
                f"{name} is in BUNDLED_WITH_R but not in the version list of "
                f"{VERIFICATION_PAGE.name}"
            )
            expected = VERSIONS[name]
        elif lower in UNPINNED_LOWER:
            # 照合する相手が無い。版がそろっていることは別のテストで確かめる。
            continue
        else:
            assert lower in PINS_BY_LOWER, (
                f"{fixture.name}: _meta records {package}_version, but "
                f"{package} is not pinned in .devcontainer/Dockerfile or "
                "pyproject.toml. Pin it, or add it to UNPINNED_META_PACKAGES "
                "with the reason"
            )
            name, expected = PINS_BY_LOWER[lower]
        if _normalize(recorded) != _normalize(expected):
            mismatched.append(f"{name} {recorded} (pinned: {expected})")
    assert not mismatched, (
        f"{fixture.name} was generated with versions that differ from the pins; "
        "regenerate it: " + "; ".join(mismatched)
    )


@pytest.mark.parametrize("package", sorted(UNPINNED_META_PACKAGES), ids=str)
def test_unpinned_meta_versions_agree_across_fixtures(package):
    """ピンの無いパッケージは、記録した全フィクスチャで版が1つにそろう。

    照合する相手が無いので、版が変わったのに一部のフィクスチャだけを作り直した状態を、
    フィクスチャ間の食い違いとして見つける。
    """
    by_version: dict[str, list[str]] = {}
    for fixture in FIXTURES:
        for name, recorded in _meta_versions(fixture).items():
            if name.lower() == package.lower():
                by_version.setdefault(_normalize(recorded), []).append(
                    fixture.name
                )
    assert len(by_version) <= 1, (
        f"fixtures record different {package} versions; regenerate the "
        "older ones: "
        + "; ".join(
            f"{version}: {', '.join(sorted(names))}"
            for version, names in sorted(by_version.items())
        )
    )


def test_bundled_with_r_packages_are_in_version_list():
    """`BUNDLED_WITH_R`のパッケージは一覧に載っている（`_meta`の照合相手になるため）。"""
    missing = sorted(set(BUNDLED_WITH_R) - set(VERSIONS))
    assert not missing, (
        f"{missing} are in BUNDLED_WITH_R but not in the version list of "
        f"{VERIFICATION_PAGE.name}"
    )
