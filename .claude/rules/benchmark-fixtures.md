---
paths:
  - benchmark/**/*
  - tests/fixtures/**/*
  - tests/support/common/_fixture*.py
---

# ベンチマーク値のフィクスチャ（benchmark/ ・ tests/fixtures/）

テスト方針の全体は`testing-policy.md`。

## ベンチマーク値のフィクスチャ化

- リファレンス実装（statsmodels/R）の実行結果は、CIで毎回再計算せず、**JSONファイルとして`tests/fixtures/benchmarks/`にコミットし固定する**。ベンチマーク由来のフィクスチャを`fixtures/`直下ではなく`benchmarks/`サブディレクトリに分けているのは、他の目的のフィクスチャ（ベンチマーク比較以外でテストが読み込みたいデータ）と混在させないため。
- 理由: CIを軽く保つため（Rパッケージのインストールはビルドが重い）。またリファレンス実装側のバージョンアップで数値が変わり、意図せずテストが壊れることを防ぐため。
- フィクスチャの命名: 手法・シナリオ・cov_type等が分かる形にする（例: `ols.json`に、シナリオ×cov_typeをネストして持たせる。実例は`tests/fixtures/benchmarks/ols.json`参照）。
  - **最上位は全フィクスチャで`synthetic`・`wooldridge`・`_meta`の3キーに揃える（実データのケースが無いフィクスチャは`wooldridge`を省いてよい）**。`synthetic`は合成データのシナリオと、それを元にした`solver`・`no_intercept`等の特殊ケース、`wooldridge`は実データ（`wage1`・`mroz`・`card`・`wagepan`等）。その下はシナリオ×cov_typeの順にネストする（cov_typeのエントリは、リファレンス実装の結果をそのまま置く。補助値の`hac_lag`は結果と同じ階層に置く）。統計量のキーは公開APIの名前（`params`・`std_errors`・`test_stats`・`p_values`・`conf_int`）に揃える。生成スクリプトは平坦に組み立て、末尾で`benchmark.common.group_by_dataset_source`が二層に振り分ける。
- **係数の分散共分散行列（`cov_params`）は統計量のJSONに入れず、別のJSON（`<手法>_cov.json`、クロスチェックは`<手法>_cov_crosscheck.json`）に分ける**。行列は行・列とも係数名をキーにした入れ子のdictで、統計量のJSONと同じシナリオ×cov_typeの木に同じ位置の葉として並べる。2つのJSONは同じ`build_fixtures()`から`benchmark/common/cov_fixtures.py`で分けて書くので、キーはずれない。テストは`tests/support/common/_fixture_cov.py`の`load_fixtures_with_cov`で合流させて読み、葉の`sqrt(diag)`が`std_errors`と一致すること・葉の過不足がないことを読み込み時に確認する。行列の要素は`|ours - ref| <= rtol * sqrt(V_ii * V_jj)`で比べる（非対角成分が0に近くても要素自身の相対誤差に依存しない。絶対誤差のフロアは置かない）。
- **`tests/cross_method/test_cov_params.py`は、各手法が受け付ける全`cov_type`で、形・対称性・対角の平方根と`std_errors`の一致を確かめる。** 手法・`cov_type`を足したら`COV_TYPES_BY_METHOD`と`METHOD_OPTIONS`に足す（パッケージが受け付ける値との食い違いは同ファイルの検査が検出する）。
- **行列の葉は、すべてテストで比較する。** 読み込んだ行列が比較されないと、検証した気になるだけで何も検証しない。`assert_cov_params_close`が比較した行列を記録し、全体実行の`pytest tests --check-cov-coverage`（CIで有効）が、読み込んだのに比較されなかった葉を失敗として報告する（絞り込み実行では無効）。リファレンスの行列が本実装の定義と異なる、または手計算でも本実装と同じ計算方法になり独立なリファレンスにならない葉は、行列のフィクスチャに入れず（生成側で落とす）、`tests/support/common/_fixture_cov.py`の`NO_COV_LEAVES`に理由つきで登録し、`docs/guide/verification-details.md`の「Not compared against a second reference」に載せる。登録した葉に行列があると、登録されていない葉に行列が無いと、読み込み時に失敗する。
- **フィクスチャを生成するスクリプトと、生成されたJSON自体は別の場所に置く**。生成スクリプトは`benchmark/<系統>/fixtures/generate_<手法名>_fixtures.py`（コード、`benchmark/`側で管理。系統ディレクトリ構成は`.claude/skills/reference-benchmark/SKILL.md`参照）、生成物は`tests/fixtures/benchmarks/<手法名>.json`（データ、テスト側で管理）。
- **生成スクリプトとテストが共有する定義は、`benchmark/`の定数・ケース定義のモジュール（`constants.py`・`*_cases.py`・`datasets.py`。主と交差の生成スクリプトが共有する`fixtures/_<名前>_fixtures.py`も可）に1か所だけ置く**。テストは生成スクリプト（`generate_*`）をimportしない（`tests/cross_method/test_shared_constants.py`が検査する）。
- **共有する一覧（`cov_type`・シナリオ・実データのケース等）を足したら、`tests/cross_method/test_shared_constants*.py`にガードを足す**（受け付ける値は無印、シナリオは`_scenarios`、突き合わせる相手がない一覧は`_lists_<系統>`）。同じ定数でパラメータ化するフィクスチャとテストは、要素が消えると一緒に減り、どのテストも失敗しないため。受け付ける値の一覧はエラーの`allowed`と、シナリオの一覧はデータセットのシナリオと突き合わせる。突き合わせる相手がない一覧（意図して一部だけにした一覧、実データのケース、導出していて元と一緒に減る一覧）は、期待値をガードに直接書く（フィクスチャJSONは同じ定数から生成するので、相手にならない）。ガードが無い一覧もある（事後診断・HAC/DKのバンド幅・手法固有のオプションのケース等）。ガードに無い一覧を変えるときは、テストの件数が意図せず減っていないかを確認する。
- **合成データセット自体も同様にCSVとしてtests側（`tests/fixtures/benchmarks/data/`）に固定する**（`benchmark/<系統>/freeze.py`で生成）。理由: ジェネレータ側のコードが将来変わっても、既に固定したフィクスチャJSONの期待値と無言で不整合にならないようにするため。
  - **Wooldridgeデータセットはこの固定化の対象外**とする（`wooldridge`パッケージ自体はMITライセンスだが、同梱される実データの著作権は原典の教科書側にある可能性があり、フィルタ後の部分集合であってもMITライセンスの本リポジトリにCSVとして再配布してよいか未確認のため。ユーザー確認済み）。Wooldridgeデータは引き続き`load_wooldridge.py`経由で都度ロードする。`wooldridge`パッケージ自体はtest依存グループに含め標準CIで常にインストールする（実データはパッケージのwheel内に留まりリポジトリへ再配布するわけではないため、上記の再配布可否の制約とは無関係）。`wooldridge`はtest依存グループの必須の依存で、無い環境ではスキップせず`ImportError`で失敗する（下の「テストをスキップしない」参照）。
- 各フィクスチャJSONには`_meta`フィールドを含め、少なくとも以下を記録する。
  - `generated_at`: 生成日時（ISO 8601）
  - リファレンス実装のバージョン（例: `statsmodels_version`）
  - 使用したリファレンス実装の種類（`primary_reference`等）
  - （該当する場合）計算方法に関する注記
- **版の記載は`tests/cross_method/test_reference_versions.py`が照合する**: 公開ページ`docs/guide/verification.md`の版の一覧を正本として、公開ページの本文の版（`fixest 0.14.2`等）・ピン（`.devcontainer/Dockerfile`の`install_version()`、`pyproject.toml`の`==`）・全フィクスチャの`_meta`の`<名前>_version`が一致すること。リファレンス実装の版を上げたら、一覧と本文の版を直し、その版を`_meta`に記録している全フィクスチャを作り直す（一部だけ作り直すとこのテストが落ちる）。ピン留めしないパッケージを`_meta`に記録するときは、同ファイルの`UNPINNED_META_PACKAGES`に理由つきで足す。
- フィクスチャは一度固定したら手動更新が前提（自動追従しない）。リファレンス実装側の既知のバグ修正等で意図的に更新する場合は、その理由をコミットメッセージに残す。
- **フィクスチャ生成に使うリファレンス実装（statsmodels等）は、`pyproject.toml`の`test`依存グループにバージョン固定して記載する**（例: `statsmodels==0.14.6`のように`==`で固定。範囲指定にしない）。理由: 生成スクリプトを再実行した際に、フィクスチャ生成時と異なるバージョンで異なる数値が出て混乱するのを防ぐため。
