---
name: release-publish
description: バージョンバンプ済みのコミットを、devへのPR〜mainへの反映〜タグ付け〜PyPI公開確認まで進める（side-effectがあるため明示的な呼び出しのみ）
argument-hint: "対象バージョン番号（例: 0.2.0）"
allowed-tools: Read, Bash(git status:*), Bash(git log:*), Bash(git diff:*), Bash(git show:*), Bash(git rev-parse:*), Bash(git fetch:*), Bash(git branch --show-current:*), Bash(git tag -a:*), Bash(git tag -l:*), Bash(gh pr create:*), Bash(gh pr view:*), Bash(gh pr checks:*), Bash(gh run list:*), Bash(gh run view:*), Bash(gh run watch:*), Bash(gh workflow run cd_release.yml:*), Bash(gh release view:*), Monitor, AskUserQuestion
disable-model-invocation: true
---

# リリース公開フロー支援

対応するCLAUDE.mdの方針: 8章（バージョニング・CI/CD）、5章（Git運用: `release/vX.Y.Z` → `dev` → `main`のPR経由、自動セルフマージはしない）

## 前提

- `/release`でバージョンバンプ・CHANGELOGのコミットが完了していること（このコマンドはそこから先の、PR作成〜タグ付け〜PyPI公開確認を担う）。
- 対象バージョン: `$ARGUMENTS`（例: `0.2.0`）。以下`vX.Y.Z`と表記する。
- `dev`→`main`のマージが終わるまで、`dev`にリリース以外の変更をマージしない。
- 緊急対応のパッチリリース（`fix/*`を`main`へ直接PRする場合）は、手順1・2のブランチの流れが異なる。`docs/spec/ci-cd-notes.md`「依存の更新と緊急対応」を読み、着手前にユーザーに確認する。

## 手順

### 1. dev へのPR

1. 現在のブランチ（`release/vX.Y.Z`で、バージョンバンプのコミットがある想定。ブランチ名が異なる・コミットが無ければユーザーに確認する）をpushし、`dev`へのPRを作成する。`main`/`dev`へは直pushせず、必ずPR経由にする。
2. PRのCIを`Monitor`で監視し、結果を報告する。CIが失敗した場合は原因を報告し、次に進む前にユーザーに確認する。
3. **ユーザーにPRのマージを依頼し、待つ**（自動セルフマージはしない）。マージ完了の連絡を受けてから次に進む。

### 2. dev → main のPR

4. `dev`→`main`のPRを作成する（過去のリリース同様「release: vX.Y.Zに向けてdevをmainに反映」のようなタイトルにする）。本文には、このリリースで閉じるIssueを`Closes #N`で1件ずつ列挙する（CLAUDE.md 5章「Issueのクローズ」）。対象は`gh issue list --state open --label merged-in-dev`で拾い、CHANGELOGとコミットログに照らして漏れと余分が無いか確認する。緊急対応のパッチリリース（`fix/*`を`main`へ直接PRする場合）では、この一覧を使わず、そのPRで直すIssueだけを書く（`dev`にしか無い変更のIssueを閉じないため）。
5. CIを監視する。`main`向けPRは`dev`向けPRにない追加ジョブ（例: CodeQLの`Analyze`）が走る場合がある点に注意する。`Benchmark (performance)`の前リリースとの比較は、退行してもジョブが成功する。完了後に`gh run view <run-id>`のアノテーションを確認し、退行か比較の失敗の警告があれば`perf-regression-triage`スキルで仕分けてから次に進む。
6. **ユーザーにマージを依頼し、待つ**。マージ後、列挙したIssueが閉じたことを確認し、開いたままのものは報告する。

### 3. 公開前のビルド確認

7. マージ確認後、`gh workflow run cd_release.yml --ref main`で`workflow_dispatch`トリガーの事前ビルド確認を実行する（`cd_release.yml`のジョブ条件により`publish-pypi`以降はスキップされ、マルチOS（Linux/macOS×2/Windows/sdist）ビルドのみ検証できる）。
8. 全ビルドジョブの成功を`Monitor`で監視・確認する。失敗があれば原因を報告し、修正が必要な場合はユーザーに確認してから再実行する。

### 4. タグ付け・公開

9. `main`の最新コミット（dev→mainのマージコミット）のSHAを確認し、`vX.Y.Z`のannotated tagをローカルに作成する。
10. **タグの内容（対象コミット・メッセージ）を提示し、pushしてよいかユーザーに確認する**（タグpushは`cd_release.yml`の実トリガーであり、ビルド成功後はPyPI公開に進む）。
11. 確認が得られたらタグをpushする。
12. ビルドジョブの完了を`Monitor`で監視する。
13. `publish to PyPI`ジョブが`waiting`状態（`pypi`環境のRequired reviewersゲート）になったら、承認用のGitHub Actions実行URLを提示し、**ユーザーの承認を待つ**。
14. 承認確認後、`publish to PyPI`・`create GitHub Release`ジョブの完了を監視する。`create GitHub Release`はdraftで作成してassetを添付してから公開する（Immutable Releasesでは公開後にassetを足せないため）。

### 5. 完了確認

15. `gh release view vX.Y.Z --json isDraft,isImmutable,assets`でGitHub Releaseの内容を確認する。`isDraft`が`false`、`isImmutable`が`true`、アセット一覧がホイール・sdistの全てであること。
16. PyPI公開URL（`https://pypi.org/project/econometricsmodels/X.Y.Z/`）とGitHub ReleaseのURLをユーザーに報告する。

### 6. 公開後の後処理

17. `main`を`dev`へ取り込む（`dev`は保護されているのでPR経由。マージはユーザーに依頼する）。緊急対応のパッチリリースでも同じ。
18. `release/vX.Y.Z`のworktreeとローカルブランチを、ユーザーに確認してから削除する。

## 注意

- 各ステップの「ユーザーに依頼し、待つ」は省略しない。マージ・タグpush・PyPI公開承認はいずれもユーザー自身の操作／確認を経てから次に進む。
- タグpush・PyPI公開は実世界への副作用を伴う操作のため、手順3（事前ビルド確認）を省略しない。
- `git push`（ブランチ・タグ）と`gh pr merge`は`allowed-tools`に入れていない。実行するたびに権限確認が出る（タグpushは手順10の確認に加えて二重になるが、実世界への副作用が大きいため意図的）。force pushと`--delete`は`.claude/settings.json`でdenyしている。
- 想定外のCI失敗・承認待ち以外の異常（ジョブ失敗等）が起きた場合は、その場で報告し次のステップに進む前にユーザーに確認する。
- `create GitHub Release`ジョブが公開前に失敗すると、draftのreleaseが残る。そのままジョブを再実行すると同名のreleaseが既にあるため失敗する。draftは`gh release delete`（`.claude/settings.json`でdeny）かGitHubのUIで利用者が削除してから、失敗したジョブだけを再実行する。PyPI公開は既に済んでいるので、`publish to PyPI`は再実行しない。公開（draft解除）まで進んだreleaseは削除してもtag名を再利用できない。
