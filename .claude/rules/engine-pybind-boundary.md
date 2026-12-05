---
paths:
  - engine_pybind/**/*
---

# PyO3境界の規約（engine_pybind）

Rustの一般的な規約は`rust-style.md`。ここは`engine_pybind`の全系統に共通する規約。

## Python境界でのデータ受け渡し（engine_pybind）

- polars DataFrameの受け取りには**pyo3-polars**（`PyDataFrame`）を使う。
- **既知のリスク**: `pyo3-polars`の単体リポジトリ（`pola-rs/pyo3-polars`）は2025年7月にアーカイブ済みで、本体`pola-rs/polars`リポジトリに統合されている。crates.io版`pyo3-polars`とpolars本体リポジトリ内のバージョンにズレがあり、`pyo3`自体のバージョンとの組み合わせでビルドが失敗する事例が報告されている（2026年1月時点）。現在は`engine_pybind/Cargo.toml`で`pyo3-polars = "=0.28.0"`（`pyo3 = "=0.29.3"`・`polars = "=0.55.2"`と組み合わせ）に固定して`cargo build`が通ることを確認済み（詳細は同ファイルのコメント参照）。バージョンを上げる際は同様の確認を行うこと。詰まる場合は、`pyo3-polars`を経由せずpolars本体のArrow C Data Interface相当の機能を薄く自前で使う代替案を検討する。
- `engine`はpolars/PyO3を一切知らない設計を維持する（責務分離の原則通り）。`polars DataFrame → faer::Mat<f64>`の変換は2段階に分かれる。
  1. `engine_pybind`: polars DataFrameから列ごとに`Vec<f64>`へ抽出する（`shared::column_extraction::extract_f64_column`）。
  2. `engine`: 抽出済みの列（`&[f64]`/`&[Vec<f64>]`）から`faer::Mat`を組み立てる（例: `engine::linear::ols::OlsInput::from_columns`）。切片列の自動追加等、設計行列の組み立てに関わるロジックはここに置く（「計算ロジックをengine_pybindに書かない」原則、`docs/spec/ols-spec.md`参照）。
- 変換時、列ごとに`Vec<f64>`へ抽出してから`faer::Mat`に詰め直す（2回のコピーが発生する）。より少ないコピー（polarsの`&[f64]`を直接借用してengine側で詰める等）も技術的には可能だが、`engine`の関数シグネチャにライフタイムが入り込み「pure Rustロジック、polars非依存」の独立性が損なわれるため、**採用しない**。このプロジェクトの想定データ規模では、この2回のコピーのコストはQR分解本体（O(n×k²)）に対して無視できるレベルであるため。
- **`*Options`の`#[new]`は`#[pyo3(signature = (*, ...))]`で全引数をキーワード専用にする**。フィールドの追加・並べ替えで、位置渡しの呼び出しが別のフィールドへ値を黙って渡す事故を防ぐため。クラスのdocコメントに`All arguments are keyword-only.`を書く。`*,`とdocコメントの付け忘れは`tests/cross_method/test_keyword_only_arguments.py`が検出する（結果クラスのメソッドはPython側のラッパーが公開面で、そちらの規約は`python-style.md`）。
- **文字列のオプション（`cov_type`・`solver`等）を種類（enum）にするときは`shared::option_values::parse_choice(option, value, &[("名前", 値), ...])`を使う**: 名前と値の対応が1か所になり、`allowed`の一覧も同じ表から作られるので、受け付ける値と表示する値が食い違わない（大文字小文字は区別せず、別名は受け付けない）。`match`と`allowed`を別々に書かない。特別な拒否（FE/REの`hc0`等）は`parse_choice`の前に分岐する。
- **利用者が保持する`#[pyclass]`（`*Options`・`*Result`）はpickle・`copy`に対応させる**: 同じ構造体のモジュールで`crate::shared::pickle::impl_pickle_state!(Type { 全フィールド })`を呼び、`#[pymethods]`に`__reduce__`（`crate::shared::pickle::reduce(slf)`の1行）を足し、`lib.rs`の`_restore_pickled`の`restore_by_kind!`に型を足す。フィールド一覧は分割代入と構造体リテラルに展開されるので、足し忘れはコンパイルエラーになる。`fit()`に渡した`DataFrame`（`source_data`）も状態に含める。`engine`の推定量（フィールドが非公開で`Clone`も無い）を結果に持たせず、メソッドが読む最小の状態（`*Fitted`。`from_parts`が次元の整合を検査）だけを持たせる。`source_data`の列から作り直せる部分（Logit・Probit・Tobitの`y`・`x`）は状態に入れず、`impl_pickle_state!(Type { ..., source_data } rebuilt_from(source_data) { fitted })`と`PickleFieldFromSource`で復元時に作り直す（作り直す前に`fit()`と同じ構造検査を通す。`nonlinear/common.rs`の`rebuild_columns`）。フィールドの意味を変えて既存のpickleを読めなくするときは`pickle::FORMAT_VERSION`を上げる（フィールドの追加・削除はキー集合の検査で検出される）。クラスを足したときの漏れは`tests/cross_method/test_pickle.py`の`SAMPLES`が検出する。方針の詳細は`docs/spec/pickle-support.md`。
- 欠損値（null）は`.rechunk()` + `null_count()`チェックで検出し、常にエラーとする（`testing-policy.md`・`docs/spec/ols-spec.md`の欠損値方針を参照）。サンプルの自動除外は行わない。
- クラスター変数等の「グループの同一性」だけが意味を持つ列は、整数決め打ちにせず文字列として扱う（州名・企業ID等、実務では文字列/カテゴリカルの方が多いため）。

## 列の取り込みと検証（全系統共通）

- **`pyo3`・`polars`・`pyo3-polars`は`=`で完全固定。固定値と組み合わせの理由は`engine_pybind/Cargo.toml`のコメントが正本で、ここに数字を複製しない。`pyo3`を上げるときは対応する`pyo3-polars`の新版を待つ**: Rust側`polars`とPyPIの`polars`はバージョン体系が別で、数字を合わせる必要はない（互換性は`polars_ffi::version_0`が担保）。
- **polars・pyo3のAPIの差異**: `ChunkedArray::rechunk()`は`Cow`を返すので`.into_iter()`ではなく`.iter()`。pyo3 0.28以降`PyObject`はpreludeに無いので`Py<PyAny>`を使う。`Clone`な`#[pyclass]`の`FromPyObject`自動導出はopt-inなので、引数で受け取るオプション型には`#[pyclass(from_py_object)]`を付ける。`DataFrame::new`は`(height, columns)`の2引数で、列の追加は`Column::new(name.into(), values)`と`.with_column(column)`。
- **`fit_*`と`predict()`/`augment()`の`new_data`で`PyDataFrame`への全列の変換を直接行わず、`check_dataframe`→`select_columns`で指名された列だけを取り込む。列名を持つオプションを足したら`*Options::data_columns()`に足す**: 未使用の`UInt128`列がpolars-coreのpanicを、`Extension`列が`ComputeError`を起こす。`data_columns()`に足さないと列が取り込まれず`COLUMN_NOT_FOUND`になる。存在しない列・取り込めないdtypeの列は列を引く側が報告するので、検査の順序は列を引く位置で決まる（`tests/cross_method/test_validation_order.py`）。詳細: `docs/spec/ols-spec.md`3.6節。
- **列名が要る検証（`x`が空、`y`/`x`の重複、`x`内の重複、`"const"`の衝突、単一列の役割どうしの重複）は`engine_pybind/src/shared/validation.rs`の関数を呼び、新しい手法でも独自実装しない。`y`/`x`は`validate_common_roles`（WLSは`validate_weighted_roles`）でまとめて呼び、`weight`を別に`validate_no_duplicate_roles`で呼ばない**: 「役割間の重複→`x`内の重複→`"const"`」の順を全手法で揃えている（別に呼ぶと崩れる）。`engine`は列名を知らない。詳細: `docs/spec/ols-spec.md`3.6節。
- **`engine`が既に検知する項目（`confidence_level`の範囲等）を`engine_pybind`で重複して検査しない（例外: 必須オプションの欠落（`hac_time`・`dk_time`・`cluster`）はデータを読む前の順位で報告するのでバインディングで弾く。engineの`cluster`の検査はRust APIの備え）。同じDataFrameから抽出した列どうしの行数の不一致も検査しない**: 行数の不一致は到達不能（polarsのDataFrameは全列が同じ長さ）。詳細: 同上。
- **`*Options`にフィールドを足すときは、コンストラクタを`#[pyo3(from_py_with = ...)]`、属性の代入を手書きの`#[setter]`にして`shared/option_values.rs`の関数を通し（`#[pyo3(get, set)]`の自動生成のsetterを使わない）、`__repr__`・pickleのフィールド一覧、列名なら`data_columns()`にも足す**: 標準の抽出は`bool`を数値として通し、巨大な整数が`OverflowError`になる。回帰ガード: `tests/cross_method/test_options_repr.py`・`test_pickle.py`。詳細: `shared/option_values.rs`のモジュールdoc。

## 境界のエラー・panic・GIL

- `engine_pybind`（PyO3境界）で、thiserrorのエラー型を`PyErr`に変換する。
- **境界の関数は`guard`で包む**: `engine_pybind`の`#[pyfunction]`と、処理を持つ`#[pymethods]`の本体は`crate::shared::errors::guard(|| { ... })`で包み、Rustのpanicを`INTERNAL_ERROR`（`ComputationError`）にする。包まないと`PanicException`（`BaseException`の子）になり、`except Exception`で捕まらない。戻り値は`PyResult`にする。コンストラクタ・setter・`__repr__`は対象外。`[profile.release]`は`panic = "unwind"`のままにする（`abort`だと捕まえられない）。`docs/spec/error-handling.md`「panicの境界変換」。
- **`fit_*`は純Rust部分を`py.detach`で囲み、GILを手放して走らせる**: `#[pyfunction] fit_*`は`py: Python<'_>`を受け取り、`select_columns`（polarsのPythonオブジェクトに触れるのでGILが要る）の後、`engine`を呼ぶ部分を`py.detach(|| ...)`で囲む。囲まないと推定中は他のPythonスレッドが全て止まり、複数のfitをスレッドで並行しても速くならない。クロージャには`Send`（`Ungil`）が要り、`Bound<PyAny>`は`Python<'py>`を含むので持ち込めない。渡すのは取り出し済みの値（`SelectedData.frame`の参照・`String`・`Vec<String>`・`&XxxOptions`。`XxxOptions`は`extract_options`で取り出した所有値）だけにする。結果の組み立て（`mat_to_vec`等のO(n)のコピー）までクロージャの中で行い、GILを保持する区間を減らす。結果に載せる`source`（`Py<PyAny>`）は`Send`なのでクロージャに移してよいが、GILが要る操作（`bind`・メソッド呼び出し等）はしない（GILなしの`Py`のdropは参照カウントの減算が遅延されるだけで安全。コンパイラは`Py`の持ち込みを止めないので、この規約で守る）。`source_data`が`Option`の`OLSResult`は、結果を作ってから`source`を後付けする（`linear/ols/estimator.rs`の`fit`/`fit_frame`）。形は`fit`（`py`・`SelectedData`を受け取り`detach`を呼ぶだけ）と`fit_frame`/`fit_estimator`（`&DataFrame`を取る純Rust部分）に分ける。`PyErr`は遅延生成でGILを要求しないので、クロージャ内で`?`により返してよい。`guard`は`detach`の外側に置いたままにする（panicしてもpyo3がGILを再取得するので`INTERNAL_ERROR`への変換は変わらない）。**処理を持つ結果のメソッド（O(n)の再計算を伴う事後診断・`marginal_effects`等）も同じ規約**: `py: Python<'_>`を受け取り、Pythonオブジェクトに触れる部分（`retained_source`・`select_columns`・引数の型検査）を済ませてから、計算（列の`Vec`への抽出を含む）を`py.detach(|| ...)`で囲む。`&self`の推定量・`self.residuals`等はクロージャから借用してよい（`#[pyclass]`は`Sync`。結果クラスに`&mut self`のメソッドは無いので、実行中の借用が他のスレッドの呼び出しと衝突しない）。`predict`/`augment`のようにO(n·k)で軽いものは対象外。**新しい手法の`fit_*`・該当する結果のメソッドを足したら同じ形にし、`tests/cross_method/test_gil_release.py`の`FITS`（手法）・`CASES`・`ROWS`に足す**（手法の足し忘れは同ファイルの検査が検出する。メソッドは自動検出できないので、足す側の責任）。
- **`PyErr`への変換は`to_pyerr(&err)`の1関数に集約する**（`engine_pybind/src/shared/errors.rs`。`ErrorInfo`を実装した型なら何でも渡せる）。各系統の`*_error_to_pyerr`はこれを呼ぶだけの1行にする。外部クレート（`engine`）の型には、orphan ruleにより`impl From<EngineError> for PyErr`を`engine_pybind`側で書けないため関数形式にする。自クレートの型（`ColumnExtractionError`）は`impl From<E> for PyErr`でよい。メッセージ文言の単体テストは、`PyErr::to_string()`がPythonインタプリタを要求しpanicするため、`PyErr`に変換する前の`ErrorReport::full_text()`で行う。
