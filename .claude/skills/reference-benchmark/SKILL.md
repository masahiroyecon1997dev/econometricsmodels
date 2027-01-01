---
name: reference-benchmark
description: 主リファレンス（手法ごとに選ぶ。statsmodels/linearmodels/R）と独立実装のクロスチェックで、合成データセット/Wooldridgeデータセットを使って推定手法のベンチマーク値を生成し、tests/fixtures/benchmarks/にJSONとして固定する。新しい推定手法のテスト作成（/test-new）の一部として使用する。
argument-hint: "[手法名]"
allowed-tools: Read, Write, Bash(python3 -m benchmark.:*), Bash(python -m benchmark.:*), Bash(uv run python -m benchmark.:*), Bash(Rscript benchmark/:*), Bash(pytest:*)
---

# リファレンスベンチマーク生成

対象の推定手法について、リファレンス実装でベンチマーク値を生成し、`tests/fixtures/benchmarks/`にJSONとして固定する。方針は`.claude/rules/testing-policy.md`と`benchmark-fixtures.md`（`benchmark/`を読むと自動ロード）。このスキルはスクリプトを持たず、コードは`benchmark/`だけに置く。

## リファレンスの役割分担

手法ごとの主リファレンスとクロスチェックの一覧は`docs/guide/verification.md`が正本。

- OLS/WLS/Logit/Probit/順序モデルはstatsmodels（順序モデルのHC1・OPGはR `MASS::polr`）、IVはlinearmodels、TobitはR `AER::tobit`、FEIV・3次元以上のFEはR `fixest`が主。FE（1・2次元）とREは`cov_type`によってlinearmodelsとR（`fixest`・`plm`）を使い分ける。
- 新しい統計量・`cov_type`は、**主リファレンスと独立実装の一致を先に確認してからフィクスチャを固定する**。対象は係数・標準誤差に限らず、公開する統計量の全て。
- pyfixestは、別の根拠でも裏付けられる統計量に限って使う（`testing-policy.md`「リファレンス実装」）。
- statsmodelsの離散選択モデルは、`hc1`が小標本補正されずHC0と同じ値、`opg`は非対応（`score_obs`から手計算し、限界効果はR `marginaleffects`の`vcov=`）。詳細は`docs/spec/logit-spec.md`「テスト」。

## `benchmark/`の構成

Pythonパッケージなので、**リポジトリルートから`python -m benchmark.<...>`で実行する**（ディレクトリへ`cd`して`python foo.py`は不可）。各モジュール・`.R`の役割はそのファイルのモジュールdoc・ヘッダコメントが正本。

- `common/`: 系統をまたぐヘルパー。凍結CSVの入出力（`datasets_io.py`）、DGPの部品（`dgp.py`・`dgp_constants.py`）、`__main__`の共通処理（`driver.py`）、`cov_params`の分割（`cov_fixtures.py`）、R呼び出し（`reference/r.py`）と名前の正規化（`reference/normalize.py`）、係数の抽出（`reference/extract.py`）、`_common.R`、`load_wooldridge.py`。
- `<系統>/datasets.py`（DGPと`SCENARIOS`）・`freeze.py`（CSVの固定）・`references/`（「データとオプション→結果dict」のアダプタと`.R`）・`fixtures/generate_<手法>_fixtures.py`（全シナリオ×全オプションを回してJSONを書く）。
- アダプタのモジュール名はライブラリ名と同じにせず`_ref`を付ける（`statsmodels_ref.py`。同名だと`sys.path`経由で衝突する）。
- 生成側とテスト側が共有するケース定義は`constants.py`・`*_cases.py`（テストは`generate_*`をimportしない）。
- `regenerate_all.py`: CSVと全フィクスチャの一括再生成（`--datasets-only`・`--fixtures-only`・`--jobs N`・`--only PATTERN`）。新しい生成スクリプトは`_FIXTURE_MODULES`に足す。線形代数は1スレッドに固定される。
- 既存の実装例はOLS（`linear/fixtures/generate_ols_fixtures.py`・`generate_ols_crosscheck_fixtures.py`）。

## Rで参照値を作るときの注意

詳しい理由は各スクリプトのコメントにある。

- `read.csv()`は`check.names = FALSE`にする（列名が`make.names()`で書き換わる）。
- R標準の`AIC()`/`BIC()`は残差分散を1パラメータに数えるので、本実装と同じ式で計算し直す（`run_lm_crosscheck.R`）。
- Probitなど非正準リンクは`glm()`の期待情報行列を使わず観測情報行列を渡す。`glm()`の`epsilon`と`marginaleffects`の`eps`・`datagrid()`の指定も同じ`run_glm_crosscheck.R`を踏襲する。
- `momentfit`を本実装・linearmodelsに揃える設定は`run_momentfit.R`のヘッダと`docs/spec/iv-spec.md`4章。

## 手順

1. 新しい合成シナリオが要るなら`<系統>/datasets.py`を直し、`python -m benchmark.<系統>.freeze`でCSVを更新する（Wooldridgeは固定の対象外で`load_wooldridge.py`から読む）。
2. `$ARGUMENTS`（手法名）の全`cov_type`・オプションの組み合わせで、主リファレンスのアダプタを固定済みCSVに対して実行する。
3. 新しい統計量・`cov_type`は、独立実装でも同じ組み合わせを計算して一致を確認する。一致しなければ既定値（自由度補正等）の違いを調べる。
4. 対象系統の`SCENARIOS`と、境界値・悪条件・クラスターの不均衡を確かめる（`testing-policy.md`「テスト用データセット」。完全な多重共線性はエラーの発生確認だけ）。
5. 実データでも確認し、選定理由と変数構成を`docs/spec/<手法>-spec.md`の「テスト」節に書く。
6. `tests/fixtures/benchmarks/`にJSONで保存し、`_meta`にリファレンス・版・生成コマンドが入ることを確認する。
   - **係数の分散共分散行列（`cov_params`）は別のJSON（`<手法>_cov.json`、クロスチェックは`<手法>_cov_crosscheck.json`）に分ける**。リファレンスのアダプタ（`statsmodels_ref.py`・各`r.py`）は各ケースの結果に`cov_params`（`{名前: {名前: 値}}`、切片名は`"const"`）を常に含めて返し、`generate_<手法>_fixtures.py`の`run_fixture_cli`に`cov_output`と`cov_purpose`を渡すと、1回の`build_fixtures()`の結果を、`cov_params`を除いた統計量のJSONと`cov_params`だけの行列のJSONに分けて書く（シナリオのループは`build_fixtures()`の1か所で、2ファイルのキーは構造的にずれない）。テストは`tests/support/common/_fixture_cov.py`の`load_fixtures_with_cov`で2つを合流させ、`assert_inference_close`が比較する。許容誤差は各ケースの`sqrt(V_ii·V_jj)`を尺度にした相対誤差（`assert_cov_params_close`）。新しい手法・リファレンスを足すときは、Rスクリプトが標準誤差の計算に使った行列をそのまま`cov_params`として出力する。
7. テストコードの作成・実行は`/test-new`・`/test-run`に引き継ぐ。

## 未確定事項

- **Wooldridgeデータセットは`benchmark/<系統>/freeze.py`での固定化対象外**（`wooldridge`パッケージ自体はMITライセンスだが、同梱データの著作権が原典の教科書側にある可能性があり、フィルタ後の部分集合であってもリポジトリにCSVとして再配布してよいか未確認のため。ユーザー確認済み）。合成データセットとは異なり、Wooldridgeデータは`load_wooldridge.py`経由で都度ロードし続ける。ライセンスが明確になれば固定化を再検討する。
