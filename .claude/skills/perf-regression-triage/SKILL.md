---
name: perf-regression-triage
description: 性能の退行チェック（Benchmark (performance)の基準版との比較）で出た警告を仕分ける。CHANGELOGとgit logから原因を調べ、許容・改善Issue起票・要調査を提案する。「性能の警告を確認して」「退行を調べて」等の依頼や、リリースPRで警告が出たときに使う。承認なしにIssueを起票せず、コードも変更しない
argument-hint: "[GitHub Actionsのrun id（省略時は直近の実行）]"
allowed-tools: Read, Grep, Glob, Bash(gh run list:*), Bash(gh run view:*), Bash(gh run download:*), Bash(gh issue list:*), Bash(gh issue view:*), Bash(git log:*), Bash(git diff:*), Bash(git show:*), Bash(git tag -l:*), AskUserQuestion
---

# 性能の退行警告の仕分け

比較の仕組みは`performance/_regression.py`、実行は`benchmark_performance.yml`。警告はジョブを失敗させないので、job summaryかartifactを見ないと気づけない。

## 手順

### 1. 結果を集める

1. 対象のrunは`$ARGUMENTS`。省略時は`gh run list --workflow=benchmark_performance.yml`の直近の成功を使い、どのrun（ブランチ・コミット）かをユーザーに伝える。
2. `gh run download <run-id> --pattern '*-performance-comparison' --dir <scratchpadの新しい空ディレクトリ>`で`comparison.json`を取る。
3. `_meta.baseline`（基準の版）を確認し、`results`の`slower`・`heavier`がtrueの行を手法ごとにまとめる。
4. artifactが無い手法は、比較が実行できていない（`did not run`の警告）。ジョブのログで原因を調べて、退行とは別に報告する。`failed`（基準の版が失敗した点）と、`skipped`（基準の版に無い点）に後から足した覚えのないものがあれば、同じく報告する。

### 2. 原因を調べる

退行した点のまとまり（手法、`axis`、`cov_case`、`method`、時間かメモリか）ごとに調べる。共通の原因（共有モジュールの変更、依存の更新）がないかを先に見る。

1. `CHANGELOG.md`の基準の版より後の節（`[Unreleased]`を含む）。
2. `git log <基準>..<対象> -- engine engine_pybind python_package`。該当しそうなコミットは`git show`で差分を読み、そのコードが退行した点の経路を通るか（`cov_type`・`method`・nの大きさ）を確かめる。
3. 計測側の変更: `git diff <基準> <対象> -- benchmark performance pyproject.toml Cargo.toml engine/Cargo.toml engine_pybind/Cargo.toml rust-toolchain.toml`。データ生成（DGP）やcovケースの定義が変わっていれば、比較の前提が崩れている。lockファイルは読み込みを禁止しているので、依存の版の変化はCHANGELOGと依存更新のコミットで確かめる。

コミットやCHANGELOGが見つかっても、原因の仮説にすぎない。差分から明らかでなければ、そのコミットの前後をビルドして同じ点を測る（ビルドが要るので、実行前にユーザーに確認する）。

```bash
# <dir> にそのコミットをreleaseビルドしたworktreeを用意してから
uv run --no-sync python -m performance.compare_<method> \
    --baseline-dir <dir> --axes cov --cov-filter <cov_case> --output <scratchpad>/comparison.json
```

### 3. 提案して、判断を仰ぐ

まとまりごとに、比（基準 → 現在の値も）と原因、根拠（コミット・CHANGELOGの行）を示し、次のどれかを提案する。決めるのはユーザー。

- **許容する**: 意図した変更の代償。利用者が気づく大きさなら、CHANGELOGへの追記も提案する。除外リストは作らない（次のリリースでは、その遅さを含む版が基準になる）。
- **改善Issueを起票する**: 原因は分かるが、縮められる見込みがある。既存Issueで扱えるかを先に`gh issue list`で確かめ、扱えるならコメントの追記を提案する。
- **退行の疑いとして調べる**: 説明できる変更が無い。まず同じrunの警告が出た手法のジョブを再実行して再現を確かめる。

Issueの起票・コメント（英語）とCHANGELOGの変更は、ユーザーの承認を得てから行う。
