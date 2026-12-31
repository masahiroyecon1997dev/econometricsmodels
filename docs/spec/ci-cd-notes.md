# CI/CD・セキュリティ運用ノート

CI/CDワークフロー構成・既知の脆弱性対応方針。特定の推定手法に限定しない、プロジェクト共通の記録。
バージョニング・ワークフローファイル分割の全体方針はCLAUDE.md 8章を参照。

## CI/CDワークフロー

- **`ci_engine.yml`**（`engine`＝純粋Rustの品質検証、`engine/**`・`Cargo.toml`/`Cargo.lock`・
  ワークフローファイル自体をトリガー）:
  - `test`ジョブ: `cargo fmt -p engine --check` → `cargo clippy -p engine --all-targets -- -D warnings`
    → `cargo test -p engine`。`engine_pybind`は対象外（PyO3非依存で完結させる責務分離のため、
    `engine_pybind`側は`ci_python.yml`が担当）。
  - `audit`ジョブ: workspace全体の`Cargo.lock`を`cargo-audit`で検証する。`rustsec/audit-check`
    アクションは不採用（`cargo audit --json`の出力にANSI制御文字が混ざると`JSON.parse()`が
    失敗する既知の不具合が長期未解決のため）。テキスト出力のまま`cargo audit`を直接実行する。
    `cargo-audit`はバージョンを固定する（サプライチェーン攻撃対策）。devcontainerの
    `.devcontainer/Dockerfile`（`ARG CARGO_AUDIT_VERSION`、`cargo install --locked`でソースビルド）と
    `ci_engine.yml`の`tool: cargo-audit@<版>`は同じ版に揃える（食い違いは
    `check_cargo_tool_updates.yml`が検出する）。
    `ci_engine.yml`・`ci_python.yml`には`schedule`（毎週月曜 01:00 UTC）も設定しており、
    コードを変更していない期間に公開された脆弱性も検知する。scheduleでは`audit`/`pip-audit`
    ジョブだけが動き、他のジョブは`if: github.event_name != 'schedule'`で飛ばす
    （scheduleはデフォルトブランチでしか動かない）。
  - `licenses`ジョブ: `cargo about generate about.hbs -o THIRD-PARTY-LICENSES.html`で再生成し、
    コミット済みの`THIRD-PARTY-LICENSES.html`と差分があれば失敗させる（配布物に同梱する依存
    ライセンス一覧が`Cargo.lock`に追随していることの保証。MIT/Apache-2.0は配布時に著作権表示・
    ライセンス文の同梱を求めるため）。`cargo-about`はバージョン固定で、`.devcontainer/Dockerfile`の
    `ARG CARGO_ABOUT_VERSION`と`tool: cargo-about@<版>`を揃える（`cargo-audit`と同様）。
    devcontainerでは、`cargo-about`のバイナリが`cli`フィーチャー必須（default featureなし）のため、
    他のツールとは別の`RUN`で`--features cli`を付けて入れる。`--features cli`が無いと、警告だけで
    バイナリが入らないままイメージができてしまう。そのためDockerfileの末尾で3ツールとも`--version`を
    実行し、欠けていればビルドを失敗させる（CIは`taiki-e/install-action`のビルド済みバイナリなので影響しない）。
    失敗時はローカルで同じコマンドを実行して差分をコミットする。リリース時の再生成は`/release`の手順に含む。
- **`ci_python.yml`**（`python_package`/`engine_pybind`の品質検証、3ジョブ、
  `python_package/**`・`engine_pybind/**`・`pyproject.toml`・`uv.lock`・`tests/**`を
  トリガー。`engine/**`は含めない）:
  - `test`ジョブ（Python 3.12/3.13/3.14/3.15マトリクス）: `uv sync --locked --group test --no-install-project` →
    `uv run --no-sync maturin develop` → **import時間チェック** → `pytest tests --check-error-coverage --check-cov-coverage --check-no-skips`（スキップ・xfailが1件でもあれば失敗。`.claude/rules/testing-policy.md`「テストをスキップしない」）→ `ruff check .` →
    `ruff format --check .`。Python 3.12のジョブだけ、最後に`polars==1.38.1`（`pyproject.toml`の
    `polars>=`の下限と同じ版。変えるときは両方と`docs/guide/verification.md`の表を揃える）を
    `uv pip install`で入れ替えて`pytest tests --check-no-skips`をもう一度回す（サポートする最古のpolarsの確認。
    拡張はPython側polarsの版に依存しないのでビルドは再利用する。`uv.lock`の環境を書き換える
    ため最後に置く）。下限を決めた根拠は、1.27以下は動かず、1.28〜1.31はEnum型の時点列が静かに
    別の値になり、1.32〜1.37はFloat16を読めないこと（1.38.1で全テストが通る）。
    `engine_pybind`はabi3を使っていないためPythonマイナーバージョンごとに別ビルドが必要。
    `uv sync`に`--no-install-project`を付けるのは、付けないとプロジェクトがreleaseでビルドされ、
    直後の`maturin develop`が作り直して捨てるため。以降の`uv run`は`--no-sync`にする（付けないと
    `uv run`がプロジェクトを入れ直す）。`pip-audit`ジョブ・`cd_docs.yml`・
    `benchmark_performance.yml`も同じ形にする。
    `setup-rust-toolchain`には`cache-key: pytest-py<Pythonの版>`を付ける。版を含めるのは、版が違うと
    pyo3に依存するクレートが作り直しになるため。専用のキーにするのは、Rustのキャッシュのキーがジョブidから
    作られ、付けないと`ci_engine.yml`の`test`ジョブと衝突し、engineの依存だけのキャッシュを
    復元して、polars等を毎回コンパイルする。
    import時間チェック（`python -m performance.check_import_time`）は
    直前の`maturin develop`（デバッグ）拡張をそのまま使い、`import econometricsmodels`
    −`import polars`の差分（min of 10）が50msを超えたらfailさせる（パッケージ健全性
    メトリクスの節・`docs/performance/package-health.md`参照）。
  - `engine_pybind-lint`ジョブ: `cargo fmt -p engine_pybind --check` →
    `cargo clippy -p engine_pybind --all-targets -- -D warnings`。
  - `pip-audit`ジョブ（Python 3.12固定）: `test`グループのみ対象。`pip-audit`自体は
    `audit`依存グループに`==`で固定し`uv.lock`に記録する（`--with`で実行のたびに最新版を
    解決しない。`.claude/rules/python-style.md`「開発ツールの実行方針」と同じ理由）。
- **`cd_release.yml`**（Linux（manylinux/musllinux × x86_64/aarch64の4種）/macOS/Windows向けwheelビルド、タグpush（`v*`）+
  `workflow_dispatch`のみ。PR毎には回さない）: ビルド対象Pythonは
  `-i python3.12 -i python3.13 -i python3.14 -i python3.15`を明示指定（`--find-interpreter`は未サポート
  バージョンまで検出するため不採用）。maturinの版は`maturin-version`ジョブが`pyproject.toml`の
  `[build-system]`から読んで渡し、wheelのビルドには`--locked`を付ける（`Cargo.lock`と食い違う依存で
  配布物を作らない。`maturin sdist`にはこの指定が無い）。各ビルドジョブは`Build wheels`直後に
  **wheelサイズ記録ステップ**（`python -m performance.measure_wheel_size dist`）
  を持つ。ビルド済みwheelのサイズ（圧縮/展開後/うち`.so`|`.pyd`）を
  ジョブサマリーにMarkdown表で出すだけで、**リリースはゲートしない**。linux
  x86_64 manylinuxジョブのみ`--baseline docs/performance/package-health.md --warn-pct 10`を
  渡し、展開後サイズが同ファイルの最新記録行比+10%超なら`::warning::`を出す
  （failはしない）。記録の追記は手動（タグpushはdetached HEADでCIからの
  auto-commitが脆いため。`docs/performance/package-health.md`参照）。
  `linux`ジョブは4要素のmatrix（manylinux x86_64 / musllinux x86_64 / manylinux aarch64 /
  musllinux aarch64）。aarch64はQEMUではなく**ネイティブARMランナー（`ubuntu-24.04-arm`、
  publicリポジトリは無料）**でビルドする（polars一式を含む大きな`.so`のリリースビルドは
  エミュレーション下では極端に遅くなるため）。musllinuxは`manylinux: musllinux_1_2`。
  `fail-fast: false`で1要素の失敗が他をキャンセルしない。artifact名は
  `wheels-linux-<target>-<libc>`（`publish-pypi`は`wheels-*`パターンで全て回収）。
  追加wheelの動作確認（import・推定のスモークテスト）は行わない（macOS/Windowsも同様にビルドのみ）。
- **`cd_docs.yml`**: mkdocsドキュメントのGitHub Pagesへの自動デプロイ。
- **`dependabot.yml`**（`cargo`・`uv`・`github-actions`・`docker`・`devcontainers`の5エコシステム。
  `docker`は`.devcontainer/Dockerfile`のベースイメージ、`devcontainers`は`devcontainer.json`の
  featureと`devcontainer-lock.json`が対象）。`docker`が追跡するのは`FROM`行のみ
  （dependabot-coreの`docker/file_parser.rb`・`file_updater.rb`は`^FROM`にしか一致しない）で、
  `COPY --from=<image>:<版>@sha256:...`への直書きは更新されない。uvの公式イメージは
  そのため`FROM ghcr.io/astral-sh/uv:<版>@sha256:... AS uv`のステージとして先頭に宣言し、
  `COPY --from=uv`で参照している（直書きに戻さないこと）。Python依存は`"pip"`ではなく
  **`"uv"`エコシステム**を採用（uv専用の`package-ecosystem`。`test`/`benchmark`/`dev`/`docs`
  全依存グループが更新対象になる）。`cargo audit`/`pip-audit`（CI実行時点のロックファイル検証）と
  Dependabot（レジストリの継続監視・PR自動生成）は補完関係で、統合・置き換えはしない。
- **`check_r_updates.yml`**（毎週月曜 + `workflow_dispatch`）: DependabotがCRANを扱えないため、
  `.devcontainer/Dockerfile`で`remotes::install_version()`によりピン留めしたRパッケージと
  R本体の更新を確認する（ロジックは標準ライブラリのみの`.github/scripts/check_r_updates.py`）。
  - Rパッケージ: Dockerfileのピン留め版 vs CRAN `src/contrib/PACKAGES`の最新版。版比較は
    `-`と`.`を同値に扱う（Rの規則。`0.6.8`＝`0.6-8`）。
  - R本体: APT（`bookworm-cran40`）の索引に最新版しか載らず、版を固定できない。そのため
    基準を「フィクスチャJSONの`_meta.r_version`の最大値（凍結値の生成に使ったR）」とし、
    APT索引の`r-base`最新版と比較する。`_meta.r_version`は生成スクリプトにより書式が混在する
    （`getRversion()`由来の`4.5.3`と`R.version.string`由来の`R version 4.5.3 (2026-03-11)`）
    ため、比較前に正規表現で版番号だけを取り出す（日付まで数値として読むと、同じ版が別の版と
    判定され、更新が無いのに毎週Issueが起票される）。
  - 更新があれば固定タイトルのIssue（`dependencies`/`setup`/`testing`ラベル）を自動起票し、
    未クローズの同名Issueがあれば本文を更新する。すべて最新になれば自動クローズする。
    Dependabotの`cooldown`相当の待機は設けていない（通知のみで、更新は人が判断するため）。
  - 更新時の手順: Dockerfileの版を上げ → devcontainer再構築 →
    `python -m benchmark.regenerate_all --fixtures-only` → フィクスチャ差分確認・`pytest tests`。
    メジャー更新は数値が変わりうる（例: marginaleffects 1.0.0はデルタ法の`std_err`の数値微分が
    変わり、旧版との相対差が最大1.8e-3動いた）ため、機械的にマージしない。
- **`check_cargo_tool_updates.yml`**（毎週月曜 + `workflow_dispatch`）: Dependabotは
  `.devcontainer/Dockerfile`の`cargo install`行・`ARG`値や、ワークフローの`tool: <crate>@<版>`
  （`taiki-e/install-action`の入力値）を扱えないため、ピン留めしたcargo開発ツール
  （`cargo-audit`・`cargo-about`・`cargo-llvm-cov`）の更新を確認する
  （ロジックは標準ライブラリのみの`.github/scripts/check_cargo_tool_updates.py`）。
  - 新版: ピン留め版 vs crates.io APIの最新版。**yankedとプレリリースは除く**。
    Dependabotの`cooldown`相当の待機は設けていない（通知のみで、更新は人が判断するため）。
  - 食い違い: DockerfileのARG（`cargo install`行の`<crate>@${ARG}`から対応付け）と
    `.github/workflows/*.yml`の`tool:`で同じcrateの版が異なれば報告する（現状は`cargo-audit`・`cargo-about`）。
    CIにだけあるピンも最新版の確認対象に含める。
  - 更新・食い違いがあれば固定タイトルのIssue（`dependencies`/`setup`ラベル）を自動起票し、
    未クローズの同名Issueがあれば本文を更新する。解消すれば自動クローズする。
    `check_r_updates.yml`とはIssueを分けている（更新手順が異なるため）。
  - 更新時の手順: DockerfileのARGを上げる（`cargo-audit`・`cargo-about`は`ci_engine.yml`の
    `tool:`も同じ版に。`taiki-e/install-action`は版ごとのマニフェストに載った版しか直接入れられず、
    載っていないと`cargo-binstall`経由の取得に切り替わるため、固定しているactionの版の
    `manifests/<crate>.json`に新版が無ければactionも上げる）
    → devcontainer再構築 → `cargo audit`再実行（`cargo-llvm-cov`/`cargo-about`が対象なら
    `cargo llvm-cov -p engine`等で動作確認）。
  - **Rustツールチェーン**も同じワークフローで確認する。リポジトリ直下の`rust-toolchain.toml`の
    `channel`（CIの`setup-rust-toolchain`とローカルのrustupが読む）を公式の最新stable
    （`static.rust-lang.org`の`channel-rust-stable.toml`）と比べ、DockerfileのARG `RUST_VERSION`
    との食い違いも報告する。`channel`は版の固定（`stable`等の名前は不可。スクリプトが異常終了する）。
    stableは約6週ごとに更新されるので、通知のたびに上げる必要はない（上げるときは新しいclippyの
    指摘が出うるため、`cargo clippy -p engine --all-targets -- -D warnings`と`cargo test -p engine`を
    確認する）。更新時は`rust-toolchain.toml`とDockerfileの`RUST_VERSION`を同じ値にする。
- **`benchmark_performance.yml`**: `performance/compare_<method>.py`（手法非依存の
  計測ハーネス `performance/_perf_harness.py`＋手法固有アダプタ）を手法ごとの
  matrixジョブ（`method: [ols, wls, ...]`、`fail-fast: false`）で定期実行
  （タグpush + 手動実行のみ、フルスイープが数分かかるため毎PR/週次は見送り）。
  結果整形は `performance/render_performance_summary.py`として分離し、
  `>> "$GITHUB_STEP_SUMMARY"`でjob summaryに出力する。リポジトリルートから
  `python -m performance.<...>`で実行する。
  手動でのローカル実測サマリーは `docs/performance/<method>.md`に記録する
  （生成JSONは`docs/performance/results/`、`.gitignore`対象）。
- **性能の退行チェック**（`benchmark_performance.yml`の各ジョブの後半、
  `performance/_regression.py`）: 直前のリリースタグを同じランナーでビルドし、engineの計測点を
  1点ずつ交互に測る。閾値を超えた点だけを測り直し、再現したら警告する。
  - **保存した過去の結果と比べない理由**: 同じコードを3回測った実行どうしでも、engineの実行時間は
    150点中最大72点、参照実装との時間比は92点中最大23点が1.2倍を超えた。手法ごとの中央値に
    まとめても最大1.67倍開いた。ランナーイメージの更新で退行に見えたこともある。
  - **閾値（実行時間1.2倍、ピークRSS 1.1倍）の根拠**: 同じ版どうしをCIで1回比べた188点で、
    最初の計測の比は、実行時間が5ms以上の点で最大1.11倍、ピークRSSで最大1.02倍だった。
    実行時間が1.2倍を超えた3点はどれも5ms未満で、測り直しで消えた。短い点を除く下限は
    設けていない。
  - **警告にとどめる理由**: 実装の変更に伴う正当な悪化があり、判断が要る。仕分けは
    `perf-regression-triage`スキル。前の版のビルドや比較の失敗も、`benchmark gate`を落とさず
    警告にする。
  - **限界**: 基準は直前の版なので、毎リリースの小さな悪化の積み重ねは出ない（各リリースの値は
    `docs/guide/performance-results.md`のgit履歴にある）。依存の版は各タグのlockファイルに従うので、
    依存の更新による差も含まれる。ピークRSSはimportとデータ生成を含むプロセス全体の
    最大値なので、`fit()`の増加が隠れることも、依存の版の差だけで動くこともある。
- 全ワークフローでアクションをコミットSHAで固定する（サプライチェーン攻撃対策）。
  `pypa/gh-action-pypi-publish`はDockerコンテナactionで、`uses:`のrefをそのままGHCRの
  イメージタグに使う実装のため、SHAで固定できるのは「リリースのコミットSHAと同名の
  イメージタグが公開されている版」（v1.13.0以降で確認）に限られる。tagオブジェクトの
  SHAではなくコミットSHAを使う。版を上げるときは、GHCRに同名のタグがあることを確認する
  （無いと公開ジョブが`manifest unknown`で失敗する）。SHA指定でイメージの取得とコンテナの
  起動まで進むことは、公開しない一時的なworkflowで確認済み。したがって
  リポジトリ設定の「Require actions to be pinned to a full-length commit SHA」を有効にできる。
- 全`actions/checkout`に`persist-credentials: false`を付ける（以降のステップから`.git/config`経由で
  `GITHUB_TOKEN`を読ませない。gitのpush等を行うワークフローは無い）。`run:`には`${{ }}`を
  直接埋め込まず、外部から決まりうる値（タグ名等）は`env`経由で渡す（`cd_release.yml`）。
- ワークフローの静的解析にzizmorを使う。CIは`ci_workflows.yml`（`.github/**`に触れるPRと
  週1回の定期実行。公式の`zizmorcore/zizmor-action`をSHA固定で使い、zizmor本体の版も
  `version`で固定。オンライン監査あり）。必須ステータスチェックには入れない（pathsフィルタが
  あるため）。`advanced-security`（SARIFをSecurityタブへ送る方式）は、送信にsecurity-events
  書き込みが要りDependabotのPRで失敗するため使わず、annotationsでPR上に出す。指摘があれば
  ジョブは失敗する。zizmor本体の版はDependabotの対象外なので、上げるときは手動で上げる
  （`zizmor-action`のSHA自体はDependabotが更新する）。
  設定は`.github/zizmor.yml`で、除外は理由とセットで書く。除外中は
  `benchmark_performance.yml`の`cache-poisoning`（信頼度Low）のみ: 公開物を生成せず権限も
  `contents: read`だけで、キャッシュを切るとmatrix全ジョブがengineをフルビルドするため。
  ローカルでは`uv run --no-project --with zizmor==<版> zizmor --offline .github`
  （`GITHUB_TOKEN`/`GH_TOKEN`が空文字で定義されているとエラーになるため`env -u`で外す。
  `--offline`を外し`GH_TOKEN`を渡すとCIと同じオンライン監査になる）。
- **タイムアウト**: 終わらない計算（数値反復が収束しない等）が、ジョブを既定の6時間まで止めないよう、
  `ci_python.yml`の各ジョブは`timeout-minutes: 35`、`ci_engine.yml`は`15`（通常はpythonが約10〜19分、
  engineが約3分）。pytestは`pytest-timeout`で1テスト300秒（`pyproject.toml`の`timeout`。最も遅い
  `test_gil_release.py`がローカルで約27秒）。方式は`thread`で、Rustの反復で止まっている間はPythonの
  シグナルが処理されず`signal`方式が効かないため、超えるとスタックを出してプロセスごと終了する。
  Rustの単体テストは`shared/test_timeout.rs`の`within_timeout`で、制限（既定10秒）を過ぎたら
  テスト名つきで失敗にする。反復を持つ部品（連分数・シンプレックス・反復GMM・MLEのソルバー等）の
  テストに使う。proptestは`proptest_config(cases)`で1ケース10秒の制限を付ける
  （`ProptestConfig::with_cases`は使わない。制限があると各ケースは子プロセスで走る）。

## 依存の更新と緊急対応

- **緊急対応（配布物に入る依存の脆弱性・公開済みの版の重大なバグ）**: `fix/<内容>`等の短命ブランチを切り、`main`へのPRでマージする。その後パッチリリース（Z+1。`/release`→`/release-publish`の手順）を出し、`main`の変更を`dev`と`release/*`へ取り込む（`git merge origin/main`）。利用者が使っているPyPIの版は`main`から出るため、公開済みの版にパッチを当てられるようにする。
- **配布物に入らない依存の更新**（`test`・`docs`・`dev`・`benchmark`グループ、CIのaction等）: 緊急にはしない。`dev`/`release/*`で通常どおり更新する。
- **Dependabotのsecurity updates**: `dependabot.yml`の`target-branch`を無視して、デフォルトブランチ（`main`）向けにPRが出る（Dependabotの仕様）。更新対象が配布物に入るなら上の緊急対応として扱い、入らないなら`release/*`側で同じ更新（`uv lock --upgrade-package <名前>`等）を行い、`main`向けのPRは閉じる。
- **配布物に入るかの判断**: wheel/sdistに入るのは、`engine`/`engine_pybind`がビルドするRustクレートと、実行時依存（`pyproject.toml`の`dependencies`）。`cargo audit`は機能フラグを考慮せず`Cargo.lock`全体をスキャンするので、実際にビルドされるかは`cargo tree --target all -e normal,build -i <クレート>`で確認する（下の「セキュリティ」）。

## パッケージ健全性メトリクス（import時間・インストール容量）

`benchmark/`・`performance/`が手法ごとの数値精度・推定速度をカバーするのに対し、
パッケージとしての健全性（`import econometricsmodels`の所要時間、`pip install`時の
容量）をCIで監視する。正本は`docs/performance/package-health.md`
（ベースライン実測値・監視の仕組み・サイズ記録表）。要点のみ以下に再掲する。

- **監視は「絶対値」ではなく「自前の差分」**。import時間の約98%、インストール容量の
  約85%は`polars`/`polars-runtime-32`で、CLAUDE.md 2章で「polarsのみ」と設計確定
  済みのため削減対象外。自前コードの寄与は現状ほぼゼロなので、polars分を相殺した
  差分の回帰だけを見る。
- **import時間**（`performance/check_import_time.py`）: `ci_python.yml`の`test`
  ジョブで毎PR実行・**failゲート**。判定値は`import econometricsmodels`−
  `import polars`（両者サブプロセスmin of 10）。閾値50ms（狙いは100ms級の回帰
  ＝stray import・import時実処理・将来の数値最適化ライブラリのeager import検出）。
  デバッグ/テストビルドで測る（`.so`が大きくdlopenコストは悲観側に出るため
  ガードとして安全側。ベースライン値は「デバッグビルドの上限値」）。
- **wheel/`.so`サイズ**（`performance/measure_wheel_size.py`）: `cd_release.yml`の
  各ビルドジョブで**記録のみ**（ゲートしない）。linux x86_64 manylinuxを代表値として、
  展開後サイズが`package-health.md`の最新記録比+10%超なら`::warning::`（musllinux・aarch64は
  `.so`サイズが異なるため記録のみで、基準は混ぜない）。記録表への
  追記は手動。
- **別issue候補**（本監視のスコープ外）: `[profile.release]`に`strip = true`
  （即−11MB）、`lto`/`codegen-units`。数値性能への影響を
  `.claude/rules/rust-style.md`「パフォーマンス」節の「実測してから決める」に
  従って計測してから採否判断する。`panic = "abort"`は候補にしない（境界の`guard`が
  panicを捕まえられなくなる）。

## セキュリティ（既知の脆弱性・非メンテナンス依存）

`cargo audit`が検知する既知の脆弱性は、`.cargo/audit.toml`のignore listで上流待ちとして保持している
（`allow-list`＝無視してよいという判断ではなく、「上流待ちの既知課題でci_engine.ymlをブロックしない」
ための措置。上流の対応バージョンが公開され次第、該当エントリを削除すること）。

- **`quick-xml`（RUSTSEC-2026-0194/0195、severity 7.5 high）**: 経路は
  `polars → polars-error → object_store → quick-xml`。`polars`自体の新バージョン待ち。
  **実際にはビルドに含まれない**（`object_store`のクラウドストレージ機能はオプション依存で
  有効化していない。`cargo build`のログに一度もコンパイルが出現せず、`cargo tree -p object_store`
  も空を返すことを確認済み）。`cargo audit`は機能フラグを考慮せず`Cargo.lock`を丸ごとスキャンする
  ため、実際にコンパイルされない依存でも警告に含まれる。
- **`bincode`（RUSTSEC-2025-0141、unmaintained）**: 経路は`polars-utils`のserde機能（optional依存）。
  `cargo tree`は空で実際にはビルドされない。`polars-utils`が`bincode`を`<3`で要求するため`polars`の新版待ち。
- **`paste`（RUSTSEC-2024-0436、unmaintained）**: 経路は`faer → gemm/pulp`と`argmin`の2系統。
  proc-macroとして**実際にビルドされる**が、コンパイル時のみで実行時には含まれない。
  `faer`・`argmin`の両方が`paste`を外すまで解消できない。
- **`zstd`系（`zstd`のRUSTSEC-2026-0391、`zstd-safe`の0398/0403ほかunsound、`zstd-sys`の0410）**:
  経路は`polars-arrow`のオプション依存で、**実際にはビルドされない**。上流が0.13系・7系にも修正を
  バックポートしたため、`polars-arrow`の要求範囲内の`Cargo.lock`更新（zstd 0.13.6・zstd-safe 7.4.2・
  zstd-sys 2.2.0）で解消済み。ignore listには登録しない。
  **Dependabotが検知・修正PRを出せない理由**: security updateはGitHub Advisory Databaseの
  アドバイザリを起点にするが、これらはRustSec DBにのみ存在した（`/advisories?ecosystem=rust`に
  zstd系が無いことを確認）。`cargo audit`はRustSec DBを直接読むため差が出る。推移的依存の
  パッチ版は、`cargo audit`の`Solution`欄（`^0.13.4 OR >=0.14.3`のように親の要求範囲内の版が
  載ることがある）を見て、`cargo update -p <クレート>`で取り込めるかを先に確かめる。
- **`rustix`（RUSTSEC-2026-0486、unsound）**: 経路は`polars-core → comfy-table → crossterm`で、
  **実際にビルドされる**。パッチ版1.1.6へ`Cargo.lock`を更新して解消済み（ビルドされるクレートの版が
  変わるため`THIRD-PARTY-LICENSES.html`も再生成した）。ignore listには登録しない。
- **`chrono`/`chrono-tz`（RUSTSEC-2026-0543/0555、unmaintained）、`humantime`（RUSTSEC-2026-0542、
  unmaintained）**: `chrono`/`chrono-tz`は`polars-arrow`経由で**実際にビルドされる**。`humantime`は
  `polars → object_store`経由（`quick-xml`と同じ経路）でビルドされない。いずれも修正版が無く、
  `polars`側の対応待ち。
- **ignore listに登録する基準**: unmaintained・unsoundの警告は`cargo audit`（CIは素の`cargo audit`で
  `--deny`を付けない）を失敗させないが、修正版が無く上流待ちになったものは、脆弱性と同じく
  ignore listに登録する（`bincode`・`paste`・`chrono`系）。登録しておくと、新しく出た警告だけが
  `cargo audit`の出力に残り、見落としにくい。修正版があるものは登録せず、`Cargo.lock`の更新で解消する。
- **`event-listener`（RUSTSEC-2026-0221、unsound）**: 経路は`polars-lazy → polars-stream → async-channel`
  （ビルドされない）。パッチ版5.4.2へ`Cargo.lock`を更新して解消済みのため、ignore listには登録しない。

## 参照

- `.cargo/audit.toml`: 上記ignore listの実体。
- `docs/performance/package-health.md`: パッケージ健全性メトリクスの正本
  （ベースライン実測値・サイズ記録表）。
- `performance/check_import_time.py` / `performance/measure_wheel_size.py`:
  import時間・wheelサイズの計測スクリプト。
- CLAUDE.md 8章: バージョニング・ワークフローファイル分割の全体方針。
