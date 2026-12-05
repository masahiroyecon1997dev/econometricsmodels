---
name: test-run
description: 既存テスト（engine / tests）を実行し、失敗があれば原因を調査する
argument-hint: "[テスト対象パターン（省略可）]"
allowed-tools: Bash(cargo test:*), Bash(uv run --no-sync maturin develop:*), Bash(uv run --no-sync pytest:*), Bash(pytest:*), Read, Grep, Glob
---

# 既存テストの実行・失敗調査

## 対象

$ARGUMENTS が指定されていればそれに絞る（テスト名のパターンは`cargo test`にはそのまま、pytestには`-k`で渡す。ファイル・ディレクトリのパスはpytestにそのまま渡す）。指定がなければ全テストを実行する。

## 手順

1. `cargo test -p engine` と `cargo test -p engine_pybind` を実行する（後者は初回のコンパイルに10分以上かかることがあるので、バックグラウンドで実行する。worktreeで必要な環境変数はCLAUDE.md 5章）。
2. `uv run --no-sync maturin develop` でデバッグ拡張をビルドし直してから、`uv run --no-sync pytest tests --check-error-coverage --check-cov-coverage --check-no-skips` を実行する（CIと同じ指定。`--check-error-coverage`・`--check-cov-coverage`は全体実行が前提なので、絞って実行するときは外し`--check-no-skips`だけにする）。`cargo test`はPythonの拡張を更新しないので、ビルドし直さないと古い拡張を検証して成功しうる。`--no-sync`を外すと`uv run`が拡張をreleaseで再ビルドし、テスト専用関数が消える。スキップは0件のはず（出たら原因を調べる。全体実行で件数が変わったら、まず`_lib`のビルドの種類を疑う。`.claude/rules/testing-policy.md`「テストをスキップしない」）。
3. 失敗があれば、以下の観点で原因を切り分ける。
   - 実装のバグか
   - リファレンス実装（statsmodels/linearmodels/R）との前提の違い（計算方法の差異）か
   - 許容誤差の設定が厳しすぎる／緩すぎるか
4. 原因の仮説と対応方針を提示する。
   - 実装修正が必要な場合は `/implement-python` または `/implement-rust` の利用を提案する。
   - 許容誤差の見直しが必要な場合は根拠とあわせて提案し、テストコード自体の修正はユーザーの確認を得てから行う。

## 出力形式

- 実行結果のサマリ（成功/失敗件数）
- 失敗したテスト一覧
- 各失敗の原因の仮説
- 対応方針の提案
