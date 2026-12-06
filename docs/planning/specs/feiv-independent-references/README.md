# FEIV: 独立リファレンスの追加（Issue #689 の引き継ぎメモ）

コンテナを作り直すと会話が消えるため、#689の「独立リファレンスが無い統計量」の作業状況を残す。
実装が終わったら`docs/spec/fe-iv-spec.md`に集約してこのフォルダを消す。

## 経緯と決定事項（ユーザー確認済み）

- 対象は#689「Tests and verification not done」の最初の項目。**1つずつ完了させる**方針。
- 参照値は、ダミー変数を入れた独立実装で作り、本実装のwithin推定と照合する（既存の`dummy_2sls_ref`と同じ方式）。
- 手計算のoracleは独立検証にならない。**パッケージで参照できるものはパッケージを使う**。
  パッケージが無いものだけ手計算oracleを使い、限界をドキュメントに明記する（ユーザー確認済み）。

## 完了したもの

| 内容 | コミット |
|---|---|
| `tests/cross_method`（`test_perfect_fit`・`test_collinear_columns`・`test_column_error_context`・`test_wald_ill_conditioned`）にFEIV（2SLS・GMM）を追加 | 3b87cbe2、d3fa4bdf |
| `fe_gmm_reduction`許容誤差コメントの修正 | 02eebd3f |
| FE-2SLSのHC2・HC3の参照を、R `ivreg` + `sandwich::vcovHC`（ダミー入り、定数項なし）にした。numpyの手計算は生成時の照合（相対誤差1e-9）に残した。50ケースで3e-13以内に一致 | b110a04b |
| FE-GMMの共線列の報告（別セッションで#752として修正済み） | #752 |

#689には進捗を2回コメント済み。

## 残りの項目と、調査で分かったこと

### 1. DKのrk LM・rk Wald F（複数内生変数を含む）: R `ivreg2r`で組み込み済み

- `ivreg2r` 0.1.0（CRAN、2026-07-21公開、GPL-3、R >= 4.4。Stataの`ivreg2`の移植）。`diagnostics()`の`underid`行がrk LM、
  `weak_id_robust`行がrk Wald F。
- **全50のDKケース**（`ivreg2r_dk_cases()`。1-way・2-way・3-way、`multi_endog`・`unbalanced`・`long_panel`、バンド幅は
  既定・1・3・`T-2`）で、`kleibergen_paap()`と最大相対誤差2.9e-13で一致（rk LM 1.3e-14、rk Wald F 2.9e-13、p値 1.7e-14）。
- 呼び出しの要点（`benchmark/panel/references/run_ivreg2r_dk.R`のヘッダにも書いた）: 固定効果は全水準のダミーを外生変数に入れる
  （一部だけでは一致しない）、3部式で定数項なし、`dkraay = 本実装のバンド幅 + 1`、`tvar`・`ivar`は数値の列。
- 組み込んだもの: Dockerfileの別レイヤー（`ivreg2r` 0.1.0）、`run_ivreg2r_dk.R`、`ivreg2r_ref.py`、`ivreg2r_dk_cases()`、
  `generate_fe_iv_dk_diagnostics_crosscheck_fixtures.py`（`regenerate_all.py`に登録）、フィクスチャ
  `fe_iv_dk_diagnostics_crosscheck.json`、`tests/panel/test_fe_iv_dk_diagnostics_crosscheck.py`、許容誤差
  `fe_iv_dk_diagnostics_crosscheck`、`test_shared_constants.py`のガード、`verification.md`・`verification-details.md`・
  `fe-iv-spec.md`の記述と版の一覧。
- **DKの有効Fは参照が無いまま**（`ivreg2r`は有効Fを出さない。`mop_oracle`はDKに対応していない）。
- 未確認: `dk_kernel`（Parzen・QS、実数バンド幅）。`ivreg2r`は8つのカーネルを持つので、Bartlett以外も照合できる可能性がある。
- コンテナを作り直すときは、Dockerfileの新しいレイヤーで`ivreg2r`が入る。再構築前は、ユーザーライブラリ
  （`/home/vscode/R/library`）に手で`remotes::install_version("ivreg2r", version = "0.1.0", upgrade = "never")`した。

### 2. HC2・HC3のrk LM・rk Wald F（複数内生変数を含む）: 手計算oracleで組み込み済み

- 参照になるパッケージは無い（fixest・ivDiag・linearmodels・ivreg2r・cragg）。手計算oracle
  `benchmark/iv/references/kp_oracle.py`（`docs/methods/iv.md`のKleibergen-Paapの定義をnumpyで書いたもの）を使い、
  独立な参照ではないという限界を`verification-details.md`に明記した（ユーザー確認済み）。
- oracleの妥当性を`tests/panel/test_fe_iv_kp_oracle.py`で確かめる: linearmodelsのhc1のrk Wald F、時点クラスターのrk Wald F・rk LM
  （内生変数が複数のシナリオを含む全ケース。相対誤差4e-13）、fixestの第一段階のWald F（内生変数が1個のHC2・HC3）。
- oracleのclassicalは内生変数が複数のとき、linearmodelsと1〜2%ずれる。原因: linearmodelsの複数内生変数のclassicalのrk Wald FはCragg-Donaldの統計量に一致し（実測）、oracleのスコアの形とは式が違う。HC系・クラスターには影響しないので、classicalは検証に使わない。
- hc1のrk LMは、linearmodelsの`robust`（HC0基準）をその場で実行して比べる（oracleのhc1のrk LMに`n/(n-l)`を掛ける。25ケース、複数内生変数を含む、3e-14）。
- HC2・HC3の値は`fe_iv_dummy_crosscheck.json`のhc2・hc3の葉（`rk_lm_*`・`rk_wald_f`）に入れ、
  `test_fe_iv_dummy_crosscheck.py`が本実装と比べる（実測: rk Wald F 1.4e-12、rk LM 6.6e-12）。
- 有効Fは内生変数が1個のときだけ定義され、複数だと`effective_f()`はValidationError（参照の対象外）。

### 3. その他の残り（#689）

- FE-GMMのHC2・HC3: 参照は`IVGMM`の係数・重み行列まわりのnumpyサンドイッチだけ。`IVGMM`・momentfitにHC2・HC3が無い。別の独立した出どころを選ぶ必要がある。
- FE-GMMのrobust・cluster重み（小標本補正と`K`）、GMMのR²・`df_*`。
- 実データのフィクスチャ、`gmm_tol`の絶対下限、cluster不均衡の組み合わせ、3-way以上の実データ、`fixef`との比較、Stock-Yogoの2つ目の出典、テスト構成の整理。
- 設計判断（`first_stage()`の所有権・メモリ・DKのガード等）とリファクタ候補は#689の本文を参照。

## 作業の約束事（このセッションで確認したこと）

- 署名が走る操作（コミット）の前に、ホスト端末の確認が出ることを伝える。署名に失敗したらリトライせず報告して止まる。
- コミットは自分の変更だけを明示したパスで`git add`する（ツリーには別セッションの未コミット変更が多い。`uv.lock`などは含めない）。
- 参照実装・許容誤差・設計の選択肢は、独自判断で埋めずに先に確認する（CLAUDE.md 14章）。
- GitHub Issueへの追記は英語。コミットメッセージ・会話は日本語。
