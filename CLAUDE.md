# CLAUDE.md

このファイルは、Claude Code がこのリポジトリで作業する際に毎回参照する前提知識です。全体像・非交渉事項・各詳細ファイルへの参照のみを置き、詳細は重複して書かない。

- `.claude/rules/`: 言語別の規約・テスト方針・公開ドキュメントの規則・複数ディレクトリにまたがる手法の罠（対象パスを読むと自動ロード）
- `<ディレクトリ>/CLAUDE.md`: 手法固有の実装ノウハウ（配下のファイルを読み書きするときだけ自動ロード）。置き方と書式は`.claude/rules/claude-notes.md`
- `.claude/skills/`: 定型作業。コードレビューは`.claude/agents/`のサブエージェント

## 1. プロジェクト概要

| 項目 | 内容 |
|---|---|
| 名称 | econometricsmodels |
| 目的 | 統計・計量経済学の分析手法を提供するPython API |
| 用途 | スクリプト・アプリケーションから呼び出して使う分析エンジン |
| 技術スタック | Rust + PyO3（Python拡張） |
| 線形代数クレート | faer（pure Rust、システムBLAS/LAPACK非依存） |
| ライセンス | MIT License |
| 公開先 | PyPI |
| 開発体制 | 基本一人開発。Git運用の詳細は5章参照 |

## 2. 絶対に守るべき設計方針（非交渉事項）

以下はユーザーが明示的に決定した設計方針であり、**Claudeが「使いやすさ」等の理由で自己判断により逸脱・変更を提案してはならない**。

- **データ入力はpolarsのみ**。pandas等の他形式は受け付けない。
- **Arrowのゼロコピー**でRust側にデータを渡す。コピーによるメモリ・速度のロスを避ける。
- **formula文字列パース方式（`y ~ x1 + x2`）は不採用**。
  - 被説明変数`y`は **単一の列名（`str`）渡し**、説明変数`x`は **List渡し**（例: `y="y_col", x=["x1", "x2"]`）
    - `y`をList型にしない理由: Phase1〜6（VAR等の一部時系列手法を除く）でyは常に1変数であり、`list[str]`だと「長さ1であること」を全推定関数が実行時検証する必要が生じる。将来的に真に多変量なyが必要な手法（VAR等）が出てきた場合は、その手法だけ`y: list[str]`にする。
  - 推定オプションは **オブジェクト（設定用クラス／構造体）渡し**
  - 理由: スクリプト・プログラムからの呼び出しやすさ（型補完、バリデーション、動的組み立て）を優先するため。
- 計算コアはRustで実装し高速化。Python側はPyO3バインディングとして薄く保つ。
- **引数とOptionsの置き場所**: 必須の列（モデルを定義する入力。`y`/`x`/`weight`/`x_exog`/`x_endog`/`instruments`/`effects`等）は`data`の直後の引数、任意または条件付き必須の設定（`cov_type`/`cluster`/`hac_time`/`dk_time`等）は`*Options`のフィールドに置く。`options`は末尾のキーワード専用引数。単一列は`str`で単数形、複数列は`list[str]`で`x`・`x_<役割>`・複数形。IVの`x_exog`/`x_endog`とWLSの`weight`は変えない。理由と一覧は`docs/spec/api-conventions.md`、検査は`tests/cross_method/test_call_signatures.py`。
- **プロパティとメソッド**: プロパティは「`fit()`とそのオプションだけで決まる推定結果」、それ以外はメソッドにする（呼ぶ側の指定が入るもの、`fit()`が計算しない事後診断（引数が無くても）、`params_table()`のような形の変換）。詳細は`docs/spec/api-conventions.md`7章。
- **検定・診断の公開形**: 推定量そのものの妥当性・識別に属する検定（Sargan/J・Hausman・全体F/Wald/LR等）は`fit()`時に計算してプロパティで公開し、推定後の事後診断（White・Breusch-Godfrey等、利用者の選択が入るもの）は検定ごとの独立メソッドとして公開する（事後診断は`fit()`で自動計算しない）。事後診断メソッドの返り値は検定共通のfrozen dataclass（`DiagnosticResult`: `statistic`/`p_value`/`distribution`＋`to_dict()`。χ²/F分布の検定は継承型`ChiSquareFResult`で`df`/`df_denom`を足し、Durbin-Watsonのように`df`を持たない検定は`DiagnosticResult`を直接継承する。検定固有の項目はさらに継承型に足す。例: `OLSResults.white_test()`の`WhiteTestResult`）で、ドット記法で読めJSON化は`to_dict()`で行う。例外: 弱操作変数診断（`cragg_donald()`・`kleibergen_paap()`・`effective_f()`）は識別に属してもメソッドにし、これらと`cutpoint_identification_check()`の返り値は`DiagnosticResult`を継承しない専用のfrozen dataclassにする。キーが利用者の列名で決まる結果（`params`等）と、表形式の`params_table()`/`marginal_effects()`は`dict`・`list[dict]`のまま、`fixed_effects`と`theta_entity`・`theta_time`は水準ごとに1行の`polars.DataFrame`（水準ごとに1行で大きくなりうる例外。`fixed_effects`は`effects`の列名をキーにした`dict`）、`predict()`と`residuals`は`polars.Series`（名前は`augment()`の列名と同じ。順序モデルはカテゴリごとの確率の列を`str(コード)`をキーにした`dict[str, polars.Series]`で返す。キーがデータで決まる結果は`dict`という同じ規則の適用）。詳細は`docs/spec/inference-conventions.md`6章。

これらの変更が必要と思われる場合も、まず提案として提示し、ユーザーの明示的な承認を得てから実装すること。

## 3. リポジトリ構成

```
engine/          # 純粋Rustの計算コア（PyO3非依存）。系統別 linear/ nonlinear/ iv/ panel/ と、系統が共有する shared/
engine_pybind/   # PyO3の薄いバインディング層（系統別と shared/）
python_package/econometricsmodels/  # 系統別のPolarsラッパー、diagnostics.py、error_codes.py、py.typed
tests/           # pytest。cross_method/・系統別・support/（ヘルパー）・fixtures/benchmarks/（固定CSVと参照値JSON）
benchmark/       # 参照値フィクスチャの生成（common/ と系統別。一括再生成は regenerate_all.py）
performance/     # リファレンス実装との性能比較（pytestとは無関係）
tools/           # 生成・検査のスクリプト（エラーカタログ等）
docs/            # MkDocs。usage/ api/ methods/ guide/ は公開（英語）、spec/ performance/ planning/ は内部（日本語）
.github/workflows/  # CI（ci_engine・ci_python・ci_workflows）、cd_release、cd_docs、benchmark_performance、依存の新版の確認（check_*）
.devcontainer/   # 開発環境（10章）
```

系統の中は、手法の`<手法>.rs`（ファサード）＋`<手法>/`と、系統内で共有する`common.rs`＋`common/`で構成する（詳細は`.claude/rules/rust-style.md`）。`engine`と`engine_pybind`を分離しているのは、推定ロジックをPyO3非依存で`cargo test`できるようにするため。手法追加時の計算ロジックは`engine`配下にmoduleとして足す。

## 4. 実装フェーズと進め方

「基礎から積み上げる」順に段階実装する。**一度に全フェーズ／全手法を実装しない**。フェーズ・タスク単位に細分化して、1つずつ完了させてから次に進む。

フェーズ構成・手法の割り当て・着手順序はGitHub Issueを正本とする（このファイルには複製しない）。現在の実装状況はgit logも参照する。

**新しい手法の設計前に**、`docs/planning/specs/`にある手法をまたぐ方針ノートを読む（引数とOptionsの置き場所等の決定事項）。

**新しい手法の実装に着手する前に**、既存の類似手法（系統内、無ければ直近で実装した手法）の実装を`Explore`エージェント（読み取り専用の探索用サブエージェント）で調査してから着手する。設計判断・実装パターンを毎回メインセッションでファイルを読み込んで再発見するコストを避けるため。調査結果は各系統のネストCLAUDE.md（1章参照）に集約されているため、まずそちらと、その「サブディレクトリのノート」に挙がる子ファイル（新しい手法が使うソルバー・分離検出・GMM等。自動ではロードされないことがある）を確認し、記載が無い・古い場合にのみ既存コードの探索に切り替える。

## 5. Git運用

Issue・作業内容ごとにブランチを切ってworktreeで作業し、`dev`へのPRでマージする。

- **コミットメッセージ**: Conventional Commits（`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:` 等）
- **ブランチ**:
  - `main`: PyPIに公開済みの状態。タグ付けの対象。
  - `dev`: 次のリリースに入る変更の集約先。Dependabotの更新PRの向け先。常にリリースできる状態にする（作りかけが公開APIに出ない単位でマージする）。
  - 作業ブランチ: `feat/`・`fix/`・`docs/`等＋内容。`git fetch`して`origin/dev`から切り、worktreeは`.claude/worktrees/`に作る。
  - `release/vX.Y.Z`: リリース時だけ`origin/dev`から切る、リリース準備用。
- **保護設定**: `main`と`dev`へはpull request経由のみ（ローカルからの直push禁止）で、署名必須。署名でClaudeが守る点は`.claude/rules/commit-signing.md`。
- **PR**: テストのCIはPRと`main`へのpushでだけ走るので、早めにdraftで作る。`dev`へのマージには最新の`dev`の取り込みが必須なので、同時に開くPRは少なくする。
- **緊急対応**: 配布物に入る依存の脆弱性と、公開済みの版の重大なバグは`main`へのPRで直してパッチリリースする。配布物に入らない依存の更新は緊急にしない。手順・Dependabotのsecurity updatesの扱い・配布物に入るかの判断は`docs/spec/ci-cd-notes.md`「依存の更新と緊急対応」。
- **リリースの流れ**: `release/vX.Y.Z` → `dev`（PR）→ `main`（PR）→ タグpush（`.claude/skills/release-publish/SKILL.md`）。`/release`の開始から`dev`→`main`のマージまで、リリース以外の変更を`dev`にマージしない。
- **マージ**: CIがgreenであることに加え、内容を確認してからmergeする（自動セルフマージはしない）。
- **worktreeでの作業**: メモリを抑えるため、同時にビルド・テストするworktreeは1つにし、順に進める作業はworktreeを使い回してブランチを切り替える。シェルの`VIRTUAL_ENV`は本体の`.venv`を指すので、worktreeでは`export VIRTUAL_ENV="$PWD/.venv"`してからビルドする（そのままだと本体の拡張を上書きする）。`cargo test -p engine_pybind`には、そのPythonの`PYO3_PYTHON`と`LD_LIBRARY_PATH`も要る。
- **依存の更新で同時に直すもの**: `Cargo.lock`を変えたら`cargo about generate about.hbs -o THIRD-PARTY-LICENSES.html`で再生成する（`ci_engine.yml`の`licenses`ジョブが古さを検出する）。polarsの下限を変えるときは`pyproject.toml`と`ci_python.yml`の最古版の指定を揃える。
- **Issueのクローズ**: Issueは、その変更が`main`に入った時点で閉じる（openは未リリースを意味する）。GitHubが自動で閉じるのは、キーワードがデフォルトブランチの`main`に届いたときだけで、`dev`向けPRの説明の`Closes`やIssueのコメントの`Closes`は効かない。
  - Issueを完了させるコミットのメッセージに`Closes #N`を書く。一部だけの対応では書かない。複数は`Closes #1, closes #2`のように番号ごとにキーワードを付ける。
  - `dev`へのマージを確認したら、そのIssueに`merged-in-dev`ラベルを付ける（未着手のIssueと区別し、二重の着手を防ぐ）。
  - `dev`→`main`のPRの本文にも`Closes`を列挙する（`.claude/skills/release-publish/SKILL.md`）。緊急対応の`main`向けPRは本文に書く。
- **GitHub Issue**: リポジトリがpublicなため、英語で記述する（README・MkDocsと同様の理由）。対象はIssue本文のみで、セッション内の会話・コミットメッセージは対象外（引き続き日本語）。
- **リファクタリング・テスト拡充の候補**: 実装の過程で気づいた候補は、メモファイルに溜めず、ユーザーの承認を得てGitHub Issueに直接起票する（関連する項目は1つのIssueにまとめる。既存Issueで扱える場合はコメントで追記する）。

## 6. コーディング規約

詳細は `.claude/rules/rust-style.md`（engine/engine_pybind配下で自動ロード）、`.claude/rules/engine-pybind-boundary.md`（engine_pybind配下。PyO3境界）、`.claude/rules/python-style.md`（python_package配下で自動ロード）を参照。要点: Rustはthiserror+PyErr変換・unwrap/expect回避、Pythonは型ヒント＋Googleスタイルdocstring必須・Ruff line-length=79。

**コメント・ドキュメントでの参照方針**: GitHub Issue番号、および`docs/planning/specs/`配下（各手法の設計ノート・進捗記録等、項目の追加・変更・削除が起こりうる内部管理ドキュメント。13章参照）への参照は、コード（Rust/Python問わず）・`Cargo.toml`等の設定ファイル・仕様書・各CLAUDE.md（ネストCLAUDE.md含む）のコメント/説明文に書き込まない。git log/GitHub側で常に追跡可能な経緯を重複記録する必然性がなく、かつ内部ドキュメントは変更・削除されうるためリンク切れ・文脈不明のノイズになる。一方、`docs/spec/`配下（実装済み手法の正式仕様書、13章参照）の節への参照は、今後も同期すべき生きた契約であるため許可する（例:「詳細は`docs/spec/ols-spec.md`「テスト」参照」）。過去形の由来説明からIssue番号を削除する際は、そこに書かれている理由（なぜそう実装したか）の文章は残す。複数Issueにまたがる経緯で、その変遷自体が非自明な価値を持つ場合はIssue番号を使わず平易な文章で要約し、単なる経緯の記録に過ぎない場合は削除する。

**他パッケージのコードを移植したと読める記述**: 「Xを移植した」「Xのソースどおりに」「ported/adapted/translated from X」や、Xのソースの引用は、レビュー（コメント・docstring・ドキュメントが対象）で指摘する。このリポジトリはMITで、GPLのパッケージ（`fixest`・`plm`・`sandwich`等）のコードは写せない。指摘では言い換えだけで済ませず、実際にコードを写していないかを確かめる（写していれば、表現ではなくライセンスの問題。寛容なライセンスでも著作権表示が要る）。定義・数式・数値を合わせること自体は問題なく、「Xと定義を合わせる」「Xの値と照合する」と書く。パッケージ同士の関係の説明（`ivreg2r`はStataの`ivreg2`の移植）と、このリポジトリ内の手法間の移植は対象外。

## 7. テスト方針

詳細は `.claude/rules/testing-policy.md`（tests配下で自動ロード）を参照。要点: statsmodels/linearmodels/Rとの数値比較で検証、許容誤差は相対誤差1e-8を基本（手法により例外あり）、engineの単体テストはテスト対象のロジックと同じファイルの`mod tests`、`tests/`はpytestに分離。

場面ごとの規約は、対象のパスで自動ロードされる`.claude/rules/`の`testing-layout.md`・`benchmark-fixtures.md`・`performance-benchmarking.md`・`engine-testing.md`にある。

**ビルドとテストの手順**: Rustを変えたら`uv run --no-sync maturin develop`で拡張をビルドし直してから`uv run --no-sync pytest`で実行する（`--no-sync`を外すと`uv run`が拡張をreleaseで再ビルドし、テスト専用関数が消える）。`cargo test -p engine`・`cargo test -p engine_pybind`は拡張を更新しない。CIの全体実行は`--check-error-coverage --check-cov-coverage --check-no-skips`を付ける。

**ローカルで実行する範囲**: 変更に関係するテストだけにし、全体テストはPRのCIに任せる。


## 8. バージョニング・CI/CD

- SemVer（`X.Y.Z`）。Z=バグ修正/性能改善、Y=機能追加、X=破壊的変更。
- **例外**: `0.x.x`のプレリリース期間中は、`Y`の変更でも破壊的変更を許容する。
- CIはengine（Rust）とpython側でワークフローファイルを分離（`ci_engine.yml` / `ci_python.yml`）。`main`へのpushは対応するパス配下の変更のみでトリガーし、無駄な実行を防ぐ。`pull_request`はpathsフィルタを付けず常に実行する（必須ステータスチェックとして登録しており、フィルタがあるとパスに触れないPRでマージ不能になるため）。
- `pull_request`を絞る例外は、必須チェックではない`ci_workflows.yml`（`.github/**`）と`benchmark_performance.yml`（`main`向けのPRだけ）。
- マルチプラットフォーム（Linux/macOS/Windows）向けwheelビルド・配布は`cd_release.yml`（maturin-action想定）。
- mkdocsドキュメントは`cd_docs.yml`でGitHub Pagesに自動デプロイ。

## 9. ドキュメント運用

- **mkdocs** + **GitHub Pages**。GitHub Actionsでビルド・デプロイを自動化。
- 仕様書などの内部ドキュメントも`docs/`配下（実装途中の設計ノートは`docs/planning/`）に格納する。mkdocsの公開サイトには出さない（`mkdocs.yml`の`exclude_docs`）が、リポジトリ自体がMITでpublicなため、**ソースとしては誰でも閲覧可能**という前提で運用する（ユーザー確認済み）。

## 10. 開発環境

`.devcontainer/`で統一する（Python 3.14、Rust、uv、Node.js、R）。版の固定方法・更新の通知・入れ方の理由は`docs/spec/dev-environment.md`。

- コンテナに`sudo`・`openssh-client`は入れない。パッケージを足すときは`Dockerfile`に書いて再構築する。SSHは使わずHTTPSで運用する。
- Rustの版は`rust-toolchain.toml`と`Dockerfile`の`RUST_VERSION`を同じ値にし、上げるときは両方を手で上げる。
- Rパッケージは`install.packages()`ではなく`remotes::install_version()`で版を固定して足す（導入の失敗をビルドエラーにする）。
- `gh`の認証は、このリポジトリ限定のfine-grained PATをコンテナ内で`gh auth login --with-token`する。ホストの`GITHUB_TOKEN`をコンテナの環境変数に渡さない。
- `.claude/settings.json`の`permissions.deny`/`ask`で、lockファイル・`target/`・`.venv/`・ベンチマークのフィクスチャJSON等を読み込みから除外している。

## 11. 対象プラットフォーム・Pythonバージョン

- OS: Linux（manylinux / musllinux、x86_64 / aarch64の4種）, macOS（Apple Silicon / Intel）, Windows（x64）
- Python: **3.12以上**。CIでのビルド・テスト対象は **3.12 / 3.13 / 3.14 / 3.15** の4バージョン。開発環境（devcontainer）は3.14を使用。

## 12. 今後の検討事項（未確定）

- MLEの数値最適化は`argmin`を採用済み。IO手法（動学ゲーム等）で足りるか（`ipopt-rs`等）は未定。
- 並列化（`rayon`）は未導入。候補箇所と採用の判断基準（実測してから決める）は`.claude/rules/rust-style.md`「パフォーマンス」。
- 手法が増えた段階で、配線パターンのテンプレート化やノウハウのスキル化の余地を随時検討する。

## 13. 関連ファイル

- **仕様書**: `docs/spec/`（実装済み手法の実装上の判断・内部構成・テスト方針・ベンチマーク上の注意。日本語で公開サイトには出さない。CI/CD・推論の慣習などの手法に依らないノートも置く）。実装途中の設計ノートは`docs/planning/specs/`に置き、実装が完了したら`docs/spec/`へ集約する（経緯は削除して理由を簡潔に書き、1ファイルにまとめる）。
- **手法の定義（数式）の正本**: `docs/methods/<手法>.md`（公開ページ）。`docs/spec/`には定義式を重複させず、リンクと実装上の判断・理由だけを置く。
- **公開ドキュメント**: `docs/`の`usage/`・`api/`・`methods/`・`guide/`と公開クラスのdocstringは英語。構成・正本の分担・新手法で足すページと表・校閲の手順は`.claude/rules/public-docs.md`（`docs/`・`python_package/`・`engine_pybind/`を読むと自動ロード）。
- **性能比較の開発ノート**: `docs/performance/<method>.md`（日本語。計測方法・設計判断・既知の限界を残し、結果の表は置かない。生成JSONは`docs/performance/results/`で`.gitignore`対象）。

## 14. 実装・テスト・ベンチマーク作成・仕様検討時の確認方針

- 実装・テストコード作成・ベンチマーク作成・仕様検討のいずれの段階でも、判断が分かれる点や設計上の選択肢に気づいたら、**独自判断で埋めずに先にユーザーへ確認する**。
- 特に以下のような場面で確認が必要になりやすい。
  - 参照実装・パラメータ・許容誤差の選定に複数の妥当な候補がある
  - 検証範囲（網羅的に検証するか代表ケースのみか等）が既存の方針から自明に決まらない
  - 既存ドキュメント・issueの記述と、実装時に判明した事実が食い違う
- 疑問点は着手前の計画段階でまとめて確認する。実装中に新たに判明した場合は、その都度確認してから進める（まとめて後から確認する方式は取らない）。

## 15. コンテキスト管理

- **セッション運用**: 異なる手法・異なるフェーズの作業は1つの長いセッションに混在させず、タスクの区切りで`/clear`する。
- **compaction時に保持すべき情報**: 会話が要約される場合、少なくとも以下は要約後も残す。
  - 変更・作成したファイルの一覧
  - 直前に実行した、またはこれから実行する予定のテスト・Lintコマンドとその結果
  - ユーザーとの間で未解決のまま残っている疑問点・確認待ちの判断（14章）
- **調査・大量ファイル読み込みを伴うタスク**（既存実装の調査、複数ファイルにまたがる横断検索等）は`Explore`エージェント等のサブエージェントに委譲し、メインセッションの文脈を汚さない（4章参照）。
- **ベンチマーク/検証スクリプトの出力**: 標準出力には要約（pass/fail・主要指標の差分等）またはファイル書き出し完了メッセージのみを出し、生の実行結果（フルの回帰結果・データフレーム全体等）を垂れ流さない（既存の`benchmark/`配下のスクリプトは実装済み、新規追加時も踏襲する）。
