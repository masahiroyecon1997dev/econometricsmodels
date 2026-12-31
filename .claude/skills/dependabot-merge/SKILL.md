---
name: dependabot-merge
description: Dependabotのpull requestを、中身を確認したうえでdevへマージし、依頼があれば作業ブランチへ反映する。「dependabotのPRをマージして」等の依頼でも、このスキルの手順で実行する。依頼が無いのに自動実行しない
argument-hint: "[PR番号...（省略時は開いている全件）]"
allowed-tools: Read, Grep, Glob, Bash(gh pr list:*), Bash(gh pr view:*), Bash(gh pr diff:*), Bash(gh release view:*), Bash(git status:*), Bash(git log:*), Bash(git diff:*), Bash(git fetch:*), AskUserQuestion
---

# DependabotのPRのマージ

対象: `$ARGUMENTS`（省略時は開いている全件）。方針はCLAUDE.md 5章（内容を確認してからマージする）と`docs/spec/ci-cd-notes.md`「依存の更新と緊急対応」。リリース中（CLAUDE.md 5章）はマージしない。

## 1. 対象の確認

```bash
gh pr list --author app/dependabot --state open --json number,title,baseRefName,headRefOid,mergeable
```

`main`向けのPR（security updates）はこのスキルの対象外。上のノートの手順に従う。

## 2. 中身の確認

PRごとに差分を読む。lockファイルは開かない。

```bash
gh pr diff <番号> --exclude '*.lock' --exclude '*-lock.json'
```

次に当たるものは確認を足し、判断が要る場合はマージ前にユーザーに聞く。

| 更新内容 | 確認すること |
|---|---|
| メジャー、または0.x系のマイナー | `gh release view <タグ> --repo <owner/repo>`で破壊的変更を読み、該当する使い方をリポジトリ内で検索する |
| `pyproject.toml`で`==`固定した参照実装・数値ライブラリ（statsmodels・linearmodels・numpy・scipy等） | フィクスチャの再生成が要る（`.claude/rules/benchmark-fixtures.md`）。そのままマージしない |
| `Cargo.lock` | `THIRD-PARTY-LICENSES.html`の再生成が要ることがある（`ci_engine.yml`の`licenses`ジョブが失敗する）。PRのブランチへのコミットになるのでユーザーに確認する |
| polarsの下限 | `pyproject.toml`と`ci_python.yml`の最古版の指定を揃える（CLAUDE.md 5章） |
| `.devcontainer/` | CIはコンテナをビルドしない。報告で未確認と伝える |

## 3. マージ

確認した`headRefOid`を番号に添えて、バックグラウンドで実行する（1件ごとにCIを約10〜20分待つ）。実行前に、件数から見込み時間をユーザーに伝える。

```bash
bash .claude/skills/dependabot-merge/merge.sh <番号>:<headRefOid> <番号>:<headRefOid>
```

- 条件を変えた使い捨てのスクリプトを書き直さない。直す必要があれば`merge.sh`を直す。
- 署名はGitHub側で付くので、ホスト端末の確認は出ない。
- `gh pr merge --auto`は使わない（`dev`の取り込みは自動で行われず、止まる）。
- 途中で止まったら、エラーを報告する。衝突はPRに`@dependabot recreate`をコメントして作り直させる（先頭が変わるので2からやり直す）。

終わったら`gh pr list`で残りが無いことを確認する。

## 4. 作業ブランチへの反映

依頼されたときだけ、対象の作業ブランチのworktreeで行う。

1. `git fetch origin`し、作業ツリーと未pushのコミットを確認する。自分が作っていないコミットがあれば報告に含める。
2. ホスト端末で署名の確認が出ることを伝えてから（`.claude/rules/commit-signing.md`）、`git merge --no-ff origin/dev`を実行する。
3. lockファイルが衝突したら、中身を開かず作業ブランチ側を土台に作り直す。
   - `uv.lock`: `git checkout --ours uv.lock && uv lock && uv lock --check`
   - `Cargo.lock`: `git checkout --ours Cargo.lock`のあと、更新されたクレートを`cargo update -p <クレート> --precise <版>`で反映し、CLAUDE.md 5章の手順で`THIRD-PARTY-LICENSES.html`を再生成する。
4. ruffを更新した場合は、`uvx ruff@<版> check .`と`uvx ruff@<版> format --check .`を実行する。指摘があれば、旧版でも出るかを確かめて、更新が原因かを分けて報告する。
5. pushは依頼されたときだけ行う。
