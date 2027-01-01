---
paths:
  - docs/**/*
  - python_package/**/*
  - engine_pybind/**/*
  - README.md
  - tests/cross_method/test_public_docs.py
  - tests/cross_method/test_results_docstrings.py
  - tests/cross_method/test_doc_examples.py
  - tests/cross_method/test_docstring_examples.py
---

# 公開ドキュメントの規則

公開側は`docs/`の`usage/`・`methods/`・`guide/`・`api/`と公開クラスのdocstring。英語で書き、`docs/spec/`・`.claude/`・`CLAUDE.md`への参照を含めない（`tests/cross_method/test_public_docs.py`が検査する）。手法の式や定義を変えたら`methods/`を更新し、`spec/`は理由が変わったときだけ更新する。

## 手法のページ

- オプション・結果フィールドの意味の正本はコード内のdocstring（APIページが自動生成）で、`spec/`の「API引数」「結果構造体」は設計判断の理由のみ。
- 新手法の追加時は`usage/`・`api/`・`methods/`に各1ページ足し、mkdocsのnavのModels配下の節に手法を置き、手法の下にUsage / Options and results / Definitionsを載せる。
- navの節は教科書の区分（手法が扱う問題）で分け、`engine/src/`の系統には合わせない。現在はLinear models / Discrete choice models / Censoring and sample selection / Instrumental variables / Panel data models / Causal inference（DID等。RDD・傾向スコアもここ）。今後の節の案はCount data models（PPML等）・Structural models（BLP・動学的離散選択・参入ゲーム等）で、手法ができるまで作らない。区分が重なる手法も1か所にだけ置く（例: パネルデータを使うDIDはCausal inference）。`docs/index.md`の手法一覧の順はnavに揃える。
- `api/`ページは冒頭に「Options at a glance」の表を置く。Resultsクラスのdocstringは「Fields by purpose」で公開プロパティ・メソッドを、`*Options`（Rustの`///`）は「Options by purpose」でフィールドを、目的別に漏れなく列挙する（Optionsは短い導線だけで、詳細は`api/`の表。`tests/cross_method/test_results_docstrings.py`が検査する）。
- `usage/`のコード例はページ内で自己完結させる。推定量クラスのdocstringの`Examples:`は`tests/cross_method/test_docstring_examples.py`が実行して出力まで照合する。

## 横断ガイド（`docs/guide/`）

一覧表は公開ページが正本で、`docs/spec/`には選択理由・ベンチマーク上の注意だけを置く。欠損値・共線列などの共通方針は各手法のspecに複製しない。

| ページ | 内容と、更新するとき |
|---|---|
| `api-conventions.md` | 引数とOptionsの基準と全手法の引数一覧。新手法は表に1行足す（`test_call_signatures.py`が引数名の掲載を検査） |
| `inference-conventions.md` | 手法別の検定分布・自由度、他パッケージとの違い。新手法は表に1行足す |
| `accepted-data.md` | 受け付ける入力・列の役割ごとのdtype・変換と精度・引数の型。dtypeの表は`engine_pybind/src/shared/column_extraction/dtype.rs`の検査が正で、検査を変えたら同時に更新する |
| `validation.md` | バリデーションの考え方と、`ValidationError`/`ComputationError`が出る状況の分類。手法固有の検査・エラーを足したら分類表に1行足す |
| `error-codes.md` | `tools/render_error_catalog.py`の生成物（手で編集しない）。足し方は`docs/spec/error-handling.md`・`error-style-guide.md` |
| `verification.md` / `verification-details.md` | 手法×リファレンス・比較する統計量・許容誤差（`tests/support/common/_tolerances_<系統>.py`が正）・実データ。詳細側はクロスチェックの注記と「Not compared against a second reference」。新手法のテスト作成（`/test-new`）の完了条件に含める |
| `performance.md` / `performance-results.md` | 下記 |

## 性能の公開ページ

- `performance.md`は概要・既知の課題・計測条件が手書きで先頭のサマリー表が生成ブロック、`performance-results.md`は全体が生成物。
- **数値は`benchmark_performance.yml`のCI計測値を正とする**（devcontainerの単発計測は使わない）。リリース準備時（`/release`）に手動実行し、artifactから`python -m performance.render_docs_results`で再生成する。`README.md`「Performance」節にも同じ数値を丸めて転記しているので合わせて更新する。手法は`benchmark_performance.yml`のmatrixに加えれば次の再生成でページに現れる。
- 検証・性能の結果表は、日本語ノートや`docs/spec/`に重複させない。

## 校正・校閲

公開ページ（APIページに描画されるdocstringを含む）を変えたら、`/review-docs`（または「校閲して」等の依頼）で校閲する。変更しただけでは自動実行しない。他パッケージ言及の事実確認でWeb検索をするときは事前にユーザーの許可を得る。指摘はドキュメントを直さず提示し、起票は承認後にGitHub Issueへ行う。
