---
paths:
  - engine/**/*
  - engine_pybind/**/*
---

# Rustコーディング規約（engine / engine_pybind）

このファイルは `engine/` `engine_pybind/` 配下で作業する際に自動的に読み込まれる。CLAUDE.mdの非交渉事項（2章）を前提とした、Rust実装の詳細規約。

## ファイル・ディレクトリ構成（手法が増える前提）

`engine` `engine_pybind`ともに、今後20〜30手法規模に増える前提で以下の構成にする。

- **系統（統計的に近い手法のグループ）＝ディレクトリ**。命名衝突を避け、「この手法はどこにあるか」を一意にする。
  - `linear/`: OLS, WLS, GLS, 区分回帰
  - `nonlinear/`: Logit, Probit, Tobit（MLEベースの非線形モデル。被説明変数が連続なTobitも含むため「discrete_choice」ではなく推定方式で命名）
  - `iv/`: 2SLS, GMM
  - `panel/`: FE, RE
  - `causal/`: DID, RDD
  - `structural/`: IO構造推定（Nested Logit, Random Coefficient Logit, 単一エージェントモデル, 静学/動学ゲーム等）
  - `time_series/`: ARCH, GARCH, VAR（Phase7）
  - 系統名・手法の割り当ては上記を初期案とし、実装時に見直してよい（例: Phase2の"Logit"とPhase6の"Logit"は別系統ディレクトリに属するため衝突しない）
- **手法＝ファサード（`<手法>.rs`）＋子モジュール（`<手法>/`）**。手法のメインの`.rs`は外から見える面だけを持つ**ファサード**にし、ロジックは持たない（`foo/mod.rs`ではなく`foo.rs`＋`foo/`の形式。子モジュールは親のprivateなフィールドを読めるため、フィールドをprivateのまま`fit`が構造体リテラルを組み立てられる）。系統の直下には`mod.rs`（`pub mod`の宣言だけ）と各手法のファサードだけを置く。全手法に同じ形を適用し、行数の閾値は設けない（ただし分けるだけで中身が数十行になる部品は、ファイルを増やさず近い部品にまとめる）。
  - **ファサードに置くもの**: モジュールdoc、`mod`宣言、`pub use`（公開パスを保つ再エクスポート）、推定量の構造体（フィールドのdoc込み）、getter、`impl <Trait>`、`pub fn fit`（`# Errors`を含むdocコメントと、`fit::fit_<手法>(...)`への1行委譲）。式・分岐・ループ・faerの呼び出しは置かない。`Input`・`CovType`等の他の公開型は子モジュールに定義し、ファサードが`pub use`で再エクスポートする。
  - **子モジュールは変更理由（役割）ごとに分ける**（例: `input.rs`・`fit.rs`・`cov.rs`・`predict.rs`・`fitted.rs`・検定ごとのファイル）。型とその`impl`は同じファイルに置く（「型だけ」「関数だけ」で分けない）。`fit`の本体は`fit.rs`の`pub(super) fn fit_<手法>`に置く。
  - **テストはテスト対象のロジックと同じファイルの`mod tests`に置く**（式の検証はその部品のファイル）。複数のファイルが使うフィクスチャ・参照計算だけを`test_support.rs`（`#[cfg(test)] mod test_support;`）に集める。ファサードには、専用のテストが要る場合を除いて`mod tests`を置かない。
  - **例外: `fit`を通すテスト（参照値との照合・`cov_type`別・検証順序・収束・`mod proptests`）はテーマ別のファイルに分ける**。量が多く`fit.rs`の大半を占めるため、全手法で次の形にする。
    - **構成**: `fit.rs`には`#[cfg(test)] mod tests;`の1行だけを置き、`<手法>/fit/tests.rs`（ハブ。`mod`宣言と、複数のテーマが使う`pub(super)`のヘルパーだけ）と`<手法>/fit/tests/<テーマ>.rs`に置く。
    - **テーマ**: `basic`（基本挙動・getter・適合度・成功する完全適合や定数のy）・`reference`（参照実装・閉形式・独立再計算との照合）・`cov_type`（`cov_type`別の共分散・統計量）・`validation`（入力検証・エラー返却。完全適合・定数のyをエラーとして返すものを含む）・`convergence`（非線形のみ。ソルバー・収束・非収束・分離）・`proptests`。テーマは主たるアサーションで決め、重なるときは「`Err`を返す→`validation`（収束・分離の失敗は`convergence`）、外部の参照値・独立再計算と照合する→`reference`（`cov_type`別でも`reference`）、それ以外の`cov_type`別→`cov_type`」の順に当てはめる。3件に満たないテーマは`basic`にまとめるので、手法によって`reference`の有無が異なる。手法固有の機能や経路で独立した主題（`overid`・`wu_hausman`・`release_design`等）は、その名前のファイルを足してよい。
    - **ヘルパー**: 1つのテーマだけが使うものはそのテーマのファイルに、複数のテーマが使うものだけハブに置く（`test_support.rs`は`fit`の外のファイルとも共有するものに限る）。実例は`engine/src/panel/fe/fit/`。
  - **例外: テスト部分が大きいファイル（`#[cfg(test)]`の行からファイル末尾までが500行以上、かつその範囲の`#[test]`が`grep -c '#\[test\]'`で14件以上）も、同じ形に分ける**。`<ファイル>.rs`にはロジックと`#[cfg(test)] mod tests;`の1行だけを置き、`<ファイル>/tests.rs`（ハブ）と`<ファイル>/tests/<テーマ>.rs`に置く。`fit.rs`のテーマ集合（`basic`等）は強制せず、テーマは検証する機能（関数・`cov_type`・エラー・限界効果・予測等）でファイルごとに決める。3件に満たないテーマは近いテーマにまとめる（`mod proptests`は件数によらず`proptests.rs`に分ける）。ヘルパーの置き方は`fit`の例外と同じ（複数のテーマが使うものだけハブに`pub(super)`で置く。型を共有するときは`impl`も同じ場所に置く）。しきい値に満たないファイルは分けない（件数が少なく`proptests`が大半のファイルも対象外）。実例は`engine/src/iv/gmm/sandwich/`・`engine/src/nonlinear/tobit/fitted/`。
  - **可視性は最小にする**: 子同士で共有するものは`pub(super)`、他の手法から使うものはファサードの`pub(crate) use`経由、公開APIはファサードの`pub use`経由にする。フィールドを`pub(super)`にするのは、別の子が構造体リテラルを組み立てる場合に限る。
  - **公開パス（`crate::iv::two_sls::TwoSlsEstimator`等）は分割では変えない**。`engine_pybind`は無変更でビルドできること。
  - 実例は`engine/src/iv/two_sls.rs`＋`two_sls/`、`engine/src/nonlinear/tobit.rs`＋`tobit/`。移動だけの分割は、ロジック・数値・テスト名を変えず、テスト名の一覧が前後で一致することで確かめる（`cargo test -p engine -- --list`の結果を、テーマのモジュール名を除いて照合する）。
- **系統内で共有するロジック**は`<系統>/common.rs`＋`<系統>/common/`に置く。`common.rs`は手法のファサードと同じく再エクスポートだけを持ち、中身は役割別の子モジュール（`common/error.rs`・`common/options.rs`・`common/cov.rs`等）に置く。
- **全手法で共有するロジック**（DataFrameからの列抽出等、統計手法に依存しない処理）は系統ディレクトリの外、`shared/`（例: `engine_pybind/src/shared/column_extraction/`）に置く。
- **複数の系統が使う計算部品**（共分散行列のmeat/sandwich・Wald検定・最小二乗・適合度統計量・クラスターのグループ化）は`engine/src/shared/`に置く。各系統は他系統の内部ではなく`shared/`に依存する。`shared/`は**何をするコードか**（線形代数・共分散・推論等）で分け、どの系統が使うかでは分けない（利用側は手法の追加で変わり、利用者別にするとファイルの移動が繰り返し起きるため）。系統の`common.rs`（系統内で共有するロジック・エラー型）とは別物で、`shared/`の関数は特定系統のエラー型を返さない（`CommonError`か、`linear_algebra::RankDeficient`のような系統非依存の型を返し、呼び出し側が自系統のエラーへ`map_err`する）。`error.rs`（`CommonError`・`ErrorInfo`）・`error_catalog.rs`（エラーのカタログ）・`inference.rs`・`linear_algebra.rs`・`parallelism.rs`・`validation.rs`・`design_matrix.rs`も`shared/`に置く（engineのクレート直下に残るのは`lib.rs`と`shared/`・系統ディレクトリだけ）。`shared/mod.rs`では、`engine_pybind`から名前で参照するモジュール（`error`・`error_catalog`・`group_codes`・`kernel`・`parallelism`）のみ`pub mod`、それ以外は`pub(crate) mod`にする。直下への再エクスポート（`pub use shared::error;`等）は置かない。
- `engine`と`engine_pybind`で同じ系統名・ディレクトリ構成を揃える（`engine/src/linear/ols.rs`＋`ols/` ⇔ `engine_pybind/src/linear/ols/`のように対応させる。手法の中のファイル分割はengine側が上記のファサード＋子モジュールで全手法に行い、engine_pybind側は肥大化した手法だけ行う（`linear/ols/`・`shared/column_extraction/`））。共有コードも同じく、両クレートとも`shared/`に置く（`engine/src/shared/` ⇔ `engine_pybind/src/shared/`。中身は別で、engine_pybind側は列抽出・入力検証・オプション値・例外クラス・結果DataFrameの構築・`Mat<f64>`から`Vec`への変換）。

## 言語方針

- **英語にする**: 例外・バリデーションメッセージ（`ValidationError`/`ComputationError`等、Pythonユーザーに表示される文字列）、公開API（`#[pyclass]` / `#[pyfunction]`）に付ける`///`docコメント（PyO3経由でPythonの`__doc__`になり、`help()`やIDE補完でユーザーに見えるため）。
- **`#[pyclass]`には`module`属性を明示する**（例: `#[pyclass(module = "econometricsmodels._lib")]`）。PyO3のデフォルトでは`__module__ == "builtins"`になり、mkdocs（mkdocstrings/griffe）がPython側の再エクスポート（`_lib` → `python_package`側モジュール）を解決できず`AliasResolutionError`でドキュメントビルドが失敗する。
- **日本語のままでよい**: 非公開関数・非公開型（`#[pyclass]`/`#[pyfunction]`が付いていないもの）の`///`/`//!`コメント、実装の背景説明、TODOコメント等の開発者向けの記述。GitHub Issue・CLAUDE.md・rules等の開発ドキュメントは対象外（日本語のまま）。
- 理由: 因果推論・計量経済学の手法を幅広いユーザーに届けるためのPyPI公開の独立パッケージであり、Pythonエコシステムの慣習（pandas/numpy/polars等）に合わせる。例外はクラス（`ValidationError`/`ComputationError`）で分岐する設計のため、メッセージ文字列自体の言語は、呼び出し側で独自にi18n・エラーメッセージのローカライズを行う場合の妨げにならない。

## コメント運用

Issue番号・内部管理ドキュメント（`docs/planning/specs/`配下の設計ノート等）への参照可否は、CLAUDE.md 6章「コメント・ドキュメントでの参照方針」に準じる（`engine`/`engine_pybind`固有の追加規約はない）。

## 責務分離

- `engine`: 純粋Rustロジック。PyO3に依存しない。
- `engine_pybind`: PyO3の薄いバインディング層。`#[pymodule]`を定義し`engine`の関数を呼ぶだけに留める。計算ロジックを`engine_pybind`に書かない。
- polarsのDataFrameの受け取り・列抽出・pickle・オプションの規約は`engine-pybind-boundary.md`「Python境界でのデータ受け渡し」（`engine_pybind/`を読むとロードされる）。

## 推定量構造体の設計（全手法共通）

- 各推定量（`OlsEstimator`等）のフィールドは **private** にする。`pub`にして構築後も自由に書き換えられる状態にしない。
- 理由: コンストラクタ（`new()`等）でのバリデーション（次元・欠損値・観測数等）を通過した後にフィールドが書き換えられると、そのバリデーションの意味がなくなる。フィールドをprivateにし、必要な値はgetter経由で公開することで、「バリデーション済みの状態」を構築後も保証する。
- pickleで復元する最小の状態（`LogitFitted`等）は、`fit`以外の構築経路`from_parts`を持つ。フィールドはprivateのまま、`from_parts`が次元の整合を検査して「構造的に整合した状態」を保証する（最適性は再検証できない）。詳細は`docs/spec/pickle-support.md`。

## 線形代数

- **faer**（pure Rust）を使用する。システムのBLAS/LAPACKには依存しない。`ndarray-linalg`等、システムBLAS/LAPACKを要求するクレートは使わない。
- Cargo.tomlでfaerのバージョンを明示的に固定する（**0.24.4**で確定。APIが変わることがあるため、アップグレード時は要動作確認）。
- 設計行列が特異になりうるケース（完全な多重共線性等）は、`col_piv_qr`等のpivotありの分解を使い、数値的に検出・処理する。
- 特異性判定の閾値は**絶対閾値ではなく相対閾値**を使う（データのスケールに依存しないようにするため）。具体的な閾値の式は実装時に判断してよい。

## エラーハンドリング

PyO3境界の扱い（`PyErr`への変換・`guard`・`py.detach`）は`engine-pybind-boundary.md`（`engine_pybind/`を読むとロードされる）。

- 独自エラー型は **thiserror** で定義する。
- `unwrap` / `expect` はプロトタイプ段階を除き避ける。避けられない場合は理由をコメントで明記する。
- **Python側の例外はカテゴリ別に分ける**（全て`PyValueError`にまとめない）。`engine_pybind/src/shared/errors.rs`の`#[pyclass]`で、次の2クラスを定義する（`module = "econometricsmodels._lib"`）。どちらに属するかは**カタログの`code`ごとに決まる**。
  - `ValidationError`: 入力・パラメータが不正（欠損値、観測数不足、クラスター数不足、`confidence_level`の範囲外等）。Python側の`ValueError`を継承させ、素の`except ValueError`でも捕まえられるようにする。
  - `ComputationError`: 計算過程で発覚した問題（特異行列、収束しない等）。Python側の`RuntimeError`を継承させる。
  - 引数・オプションの**型**の誤りは構造化せず、組み込みの`TypeError`にする（`column_extraction/`・`option_values.rs`が作る文面は、引数名を引用符で囲まず`{argument} must be a ..., got {type}.`の形にする。`options`は`extract_options`で取り出し、`options must be an instance of OLSOptions, got WLSOptions.`の形にする。未知のキーワード引数など、Python本来の`TypeError`は対象外）。
  - メモリ不足等は専用の例外クラスを設けない（Rust/Pythonのメモリ確保失敗は通常このレイヤーで綺麗に変換できるものではないため）。
- **例外は構造化する**: `code`（UPPER_SNAKE_CASE）・`message`・`hint`・`params`を持つ。文面は`engine/src/shared/error_catalog.rs`の`CATALOG`（`code`ごとのクラス・`params`の型・`message`/`hint`のテンプレート）が正本で、手で保守する。文面の規則（英語のみ・記号を使わず単語で書く・`hint`は機械的な対処だけ等）は`error_catalog.rs`のテストが強制する。エラー型にはカタログを直接書かず、`engine::shared::error::ErrorInfo::report()`で`ErrorReport`（`code`＋`params`）を返す。
- **エラーを足す・変えるとき**:
  1. 既存の`code`で表せないかを先に確認する（`message`・`hint`・クラス・`params`のキー集合が同じなら再利用する。同じ`code`はいつでも同じ`hint`）。クラスは「推定を走らせずに、入力を見るだけで分かるか」で決める（分かれば`ValidationError`、分からなければ`ComputationError`。分解などの数値ルーチンが要るものは後者。検査の性質で決め、`fit()`のどこで実装するかでは決めない。`docs/spec/error-handling.md`3.1章）。
  2. `error_catalog.rs`に`code`を足す（名前は「何の値か＋どういう状況か」）。`UPDATE_ERROR_CATALOG_GOLDEN=1 cargo test -p engine error_catalog`でゴールデンを更新する。
  3. エラー型のバリアントを足し、`ErrorInfo::report()`の`match`に追加する（`_`で受けず全バリアントを列挙し、足し忘れをコンパイルエラーにする）。エンジンが計算した量（`min_obs`・`min_clusters`等）は`params`で渡す。
  4. `maturin develop`の後、`python tools/render_error_catalog.py`で`python_package/econometricsmodels/error_codes.py`と`docs/guide/error-codes.md`を生成し直す（CIは`--check`で食い違いを検出する）。
  5. Pythonのテストは文面ではなく`tests/support/common/_errors.py`の`raises_error(code, **params)`で照合する。`MIGRATED_CODES`に足す（全体実行の`--check-error-coverage`が、足した`code`が1度は実際に送出されることを検査する）。Pythonから構成できない`code`の扱いは同ファイルの`UNREACHABLE_CODES`を参照。
- **入れ子の回帰で起きたエラーは、ラッパーの`code`を作らず、原因の`code`に`Stage`を足して表す**（第一段階・within回帰・補助回帰等。Rust側に段階ごとの包みのバリアントがあってもよいが、`report()`は原因の`code`に`stage`（と補助の`params`）を足して返す）。文頭に`In the first stage regression for 'x1': `のような前置きが付く。`stage`を付けられる`code`はカタログの`stage_allowed`で決まり、付けられない`code`（`confidence_level`の範囲違反等）は包まずそのまま返す。パネルは`PanelError::InStage{stage, source}`と`in_stage()`で包む。
- **到達不能な状態は`INTERNAL_ERROR`**（`detail`に元の文）にする。`unwrap`/`expect`の代わりに、`CommonError::internal`や`engine_pybind`の`internal_error`を使う。
- **系統をまたいで同じ意味のバリアントが複数の系統のエラー型に重複する場合は`engine::shared::error::CommonError`に切り出す**。各系統のエラー型（`LeastSquaresError`/`MleError`/`IvError`/`PanelError`）はthiserrorの`#[error(transparent)] Common(#[from] CommonError)`バリアントでこれを包み、`report()`は`Common`アームで委譲する。`?`は`#[from]`で自動変換されるため、`CommonError`のバリアントを直接構築する箇所（`?`を経由しない`return Err(...)`等）でのみ`.into()`を明示する。系統固有のバリアントや、「意味は同じだが系統固有の追加フィールドが要る」ケースは各系統のエラー型に直接定義してよい。

## Lint / フォーマット

- `cargo clippy --all-targets -- -D warnings` で警告ゼロを基準とする。
- `cargo fmt --check` でフォーマット崩れを許容しない。
- `clippy.toml`等の追加設定は導入していない（現状`-D warnings`のみ）。必要になった時点で追加を検討する。

## パフォーマンス

- Arrowのゼロコピー原則（CLAUDE.md 2章）を壊す不要な`clone`・コピーを避ける。
- 大きなデータに対する計算量・メモリ使用量に注意する。
- **faerのグローバル並列度は`Par::Seq`固定**: `faer`は`rayon` feature既定ONで、グローバル並列度の既定が`Par::Rayon(0)`（全論理コア）。`col_piv_qr`/行列積/Choleskyの高レベルAPIは全て`get_global_parallelism()`を参照するため、放置すると全線形代数が暗黙に全コア並列で走る。OLS/WLS/IV等の設計行列はtall-skinny（n大・k小）中心で、この形の暗黙並列化は高速化せず多コア機・負荷下でシングルスレッド比20〜200倍遅く不安定になることを実測（classical n=1,000,000 で全コア＋背景負荷下 中央値24.9秒→対策後0.39秒、無負荷でも0.24秒→0.14秒＋分散1/14）。`engine::shared::parallelism::ensure_serial()`（`faer::set_global_parallelism(Par::Seq)`を呼ぶだけの冪等関数）を全`Estimator::fit()`冒頭と`engine_pybind`の`#[pymodule]`初期化で呼び、faerを常に逐次にする。**新しい手法の`fit()`を追加したら`ensure_serial()`呼び出しを忘れない**（実測は`docs/performance/ols.md`、各系統のCLAUDE.md参照）。並列化はグローバル設定に頼らず、実測で有効な箇所だけ`Par::Rayon`（スレッド数指定は`Par::rayon(n)`、`n=0`で現在のrayonスレッド数に解決）を対象APIへ明示的に渡してopt-inする。
- **faerの行列積の直後に観測ごとの重いループ（`exp`等）が続くときは、`shared::avx_state::clear_upper_avx_state()`を呼ぶ**: アセンブリのカーネル（`M·N·K > 4096`）は`vzeroupper`を呼ばずに戻り、その後のSSE命令と`exp`等がCPUによって数倍遅くなる（多項ロジットの`fit`で2〜6倍）。値は変わらず、CIのCPU（AMD）の計測にも現れない。作業用の小さい配列の確保がたまたまlibcの`memset`を通ると掃除されるので、大きさを変えた計測の比較だけでは気づけない。行列積の後にループがある箇所すべてには呼んでいない（差が測れた多項ロジットだけ）。回帰ガード: `nonlinear/multinomial_logit/`の`*upper_avx*`のテスト（限界効果の呼び出しは守れていない）。詳細: `docs/performance/multinomial_logit.md`。
- **並列化（`rayon`）の採用検討**: 現時点で`rayon`はどのクレートの直接の依存にも含まれていない（`faer`が内部依存として持つのみ、上記のとおりグローバルには`Par::Seq`で無効化）。以下のような「独立した単位の処理を大量に繰り返す」箇所は将来の候補になりうるが、**採用するかどうかは実測してから決める**（`hac_cov_params`で`Par::Seq`を明示指定した教訓——k×kの小さい出力サイズではfaer既定の並列ディスパッチのオーバーヘッドが計算本体を上回り逐次より遅くなった、実測n=10,000,k=2で6倍悪化——と同じ姿勢。並列化＝常に速いとは限らない）。
  - **MLEベースの手法**（Logit/Probit/Tobit等）の`CostFunction`/`Gradient`/`Hessian`・観測ごとのスコア計算: Newton/BFGS/L-BFGSの反復ごとに観測数`n`に比例する和を取る処理が繰り返し呼ばれるため、`n`が大きいデータセットでは最適化全体の支配的なコストになりうる（`engine/src/nonlinear/logit/problem.rs`の`LogitProblem`が該当。Probit/Tobitも同型の構造）。
  - **パネルデータ（FE/RE）の個体（グループ）ごとの計算、クラスターロバストSEのクラスターごとの計算**。ただしOLSの`cluster_cov_params`は計算量がO(G·k²)（`G`はクラスター数、通常`n`よりずっと小さい）で実測上ボトルネックにならないことを確認済み（`docs/spec/ols-spec.md`「パフォーマンス」）。クラスター数`G`が非常に大きいケース等、前提が変わる場合は再検討する。
  - **将来のブートストラップ・permutation検定等**、繰り返し数が多く各試行が独立な推論手続き。
  - **IO手法**（動学ゲーム・シミュレーテッド最尤法等）の市場・シミュレーション試行ごとの計算（Phase6着手時に本格検討、CLAUDE.md 12章参照）。
  - **`faer`自身の`Par`（行列積内部の並列化）とは別軸の並列化であることに注意**: 上記`Par::Seq`の教訓は「faerの行列積内部の並列化」の話であり、「観測・グループ単位でrayonのイテレータを並列化する」話とは粒度が異なる。前者の実測結果を根拠に後者を一律に否定しない（それぞれ独立に実測して判断する）。
  - 採用する場合はバージョンを明示固定（`=`指定、他クレートと同じ方針）し、小規模データでのオーバーヘッド逆転が起きないよう、必要なら適用範囲・閾値を絞る（`Par::Seq`と同じ発想）。

## テスト

- 純粋ロジックの単体テストは、テスト対象のロジックを置いたソースファイル内の `#[cfg(test)] mod tests`（同じファイルの末尾。`cargo test -p engine`で実行）に置く（対象コードと同じファイルにあることでリファクタリング時の追従漏れを防げるため）。手法のファサード（`<手法>.rs`）はロジックを持たないので、テストは子モジュール（`<手法>/input.rs`等。`fit`を通すテストと、テスト部分が大きいファイルは`<ファイル>/tests/`）にある。複数のファイルが使うフィクスチャは`<手法>/test_support.rs`に集める（上の「ファイル・ディレクトリ構成」）。
- 許容誤差等のテスト方針の詳細は `testing-policy.md` を参照。
- カバレッジ方針・property-basedテストは`engine-testing.md`（`engine/`を読むとロードされる）。
