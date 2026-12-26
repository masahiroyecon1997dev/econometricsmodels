# 開発環境（devcontainer）

要点はルートの`CLAUDE.md`10章。ここには版の固定方法・更新の通知・理由を置く。

## 構成

- `.devcontainer/`（`devcontainer.json` / `Dockerfile` / `docker-compose.yml`）。ベースイメージは`python:3.14-slim-bookworm`（ダイジェストでも固定）。
- Rust（`ARG RUST_VERSION`で固定、clippy/rustfmt/llvm-tools）、uv（版とダイジェストを固定した公式イメージからコピー）、Node.js（`signed-by`のAPTリポジトリ）、R（fixest/plm/ivreg/AER/censReg/marginaleffects等。`benchmark/`の参照値の生成用）。
- Claude Code CLIは`devcontainer.json`の`ghcr.io/anthropics/devcontainer-features/claude-code`featureで入れる（`Dockerfile`で重ねて入れない）。`gh`は`ghcr.io/devcontainers/features/github-cli`featureで入れる（`/cicd`等が前提にする）。

## 版の固定と新版の通知

- Rustの版は`rust-toolchain.toml`で固定し、CI（`setup-rust-toolchain`）とローカルが同じ版を使う。`Dockerfile`の`RUST_VERSION`は同じ値にし、両方を手で上げる。新版の有無と食い違いは`check_cargo_tool_updates.yml`が週次で確認してIssueで通知する。
- `cargo install --locked`で入れる開発ツール（cargo-audit/about/llvm-cov）は`Dockerfile`の`ARG`で版を固定する。新版の有無とCI（`ci_engine.yml`）との食い違いは同じワークフローが通知する（手順は`ci-cd-notes.md`）。
- Rパッケージは`Dockerfile`の`remotes::install_version()`で版を固定し、新版の有無は`check_r_updates.yml`が週次で通知する。

## Rの入れ方の理由

- `install.packages()`は、ベクタの一部が失敗してもRUNコマンドが成功扱いになり、入っていないことに気づけない。`install_version()`を使って失敗をビルドエラーにする。
- Debian bookworm標準の`r-base`は4.2.2固定で、`ivreg`の依存（`car`→`MatrixModels`が`Matrix>=1.6.0`、つまりR>=4.4を要求）を満たせない。CRAN公式のDebian向けAPTリポジトリ（`bookworm-cran40`。最新のRリリースを追従）でR 4.x系を入れる。

## `gh`の認証

- ホストの`GITHUB_TOKEN`をコンテナの環境変数に渡さない（コンテナ内の全プロセスから読めるため）。
- コンテナ内で、このリポジトリ限定・必要な権限のみ・有効期限付きのfine-grained PATを`gh auth login --with-token`で入れる。必要な権限はContents/Pull requests/Issues/Actions/Workflowsの読み書き。
- リポジトリ設定の変更（Administration権限が必要）はUIで行うか、一時的に権限を足したPATで行う。`git push`はVS Codeの認証情報転送を使う。
