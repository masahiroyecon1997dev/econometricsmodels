---
name: cicd
description: CI/CDワークフローの作成・編集、またはCI失敗時の原因調査を支援する
argument-hint: "[作成/編集したい内容 or 失敗調査の対象]"
allowed-tools: Bash(gh run list:*), Bash(gh run view:*), Bash(gh workflow list:*), Bash(gh workflow view:*), Bash(git log:*), Bash(git diff:*), Bash(git status:*), Bash(git show:*), Read, Write, Edit, Grep, Glob
---

# CI/CD支援

対応するCLAUDE.mdの方針: 8章（バージョニング・CI/CD）

## 対象

$ARGUMENTS

## 手順

まず `$ARGUMENTS` の内容から、以下のどちらの依頼かを判断する。両方に該当する場合は順番に対応する。

### A. ワークフローファイルの新規作成・編集の場合

1. 対象が以下のどれかを確認する。
   - `ci_engine.yml`: `engine`の`cargo test`/`clippy`/`fmt`・`cargo audit`・ライセンス一覧の鮮度。`push`は`engine/`・`Cargo.*`・ライセンス関連のパス、`pull_request`は常に、週次の`schedule`（auditだけ）。
   - `ci_python.yml`: `pytest`/`Ruff`・`engine_pybind`の`clippy`/`fmt`/`test`・`pip-audit`。`push`は`python_package/`・`engine_pybind/`・`tests/`・`benchmark/`・`tools/`・`performance/`・`pyproject.toml`・`uv.lock`等、`pull_request`は常に、週次の`schedule`（pip-auditだけ）。
   - `ci_workflows.yml`: workflowとDependabot設定の静的解析（zizmor）。`.github/**`に触れるPRと週次。
   - `cd_release.yml`: maturin-actionでのマルチOS（Linux/macOS/Windows）wheelビルド。タグpush + `workflow_dispatch`。
   - `cd_docs.yml`: mkdocs → GitHub Pages。`push`（`docs/`・`python_package/`・`engine_pybind/`等） + `workflow_dispatch`。
   - `benchmark_performance.yml`: `performance/compare_<method>.py`を手法ごとのmatrixで実行し、job summaryに出す。続けて直前のリリースタグと交互に測り、退行は警告にする。タグpush・`main`向けPR・`workflow_dispatch`（定期実行はしない）。
   - `check_r_updates.yml`・`check_cargo_tool_updates.yml`: 依存の新版を週次で確認し、Issueで通知する。
   - 各ワークフローの設計理由は`docs/spec/ci-cd-notes.md`。
2. 既存のワークフローファイルがあれば内容を読み、既存の構成・命名規則に合わせる。
3. トリガーの`paths`フィルタは`push`に付け、engine側とpython側のワークフローを混在させない。必須ステータスチェックに登録するワークフロー（`ci_engine.yml`・`ci_python.yml`）の`pull_request`には`paths`フィルタを付けない（付けると、対象パスに触れないPRがマージ不能になる。CLAUDE.md 8章）。必須に登録しないワークフローは`pull_request`も絞ってよい（例: `ci_workflows.yml`）。
4. 変更内容を提示し、問題なければファイルに反映する。

### B. CI失敗の調査の場合

1. `gh run list` で直近の実行状況を確認する。
2. `gh run view --log-failed` 等で失敗したジョブのログを取得する。
3. ログから原因を特定する（コンパイルエラー、clippy/Ruff違反、テスト失敗、依存関係の問題等）。
4. 原因と修正案を提示する。実際のコード修正が必要な場合は `/implement-python` または `/implement-rust` の利用を提案する。

## 注意

- ワークフローファイルの変更内容は必ず提示し、ユーザーの確認を得てから反映する。
- push・force-push等、破壊的なgit操作は行わない。
