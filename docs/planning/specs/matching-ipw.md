# Matching・IPW 設計ノート

処置効果を、処置の有無が共変量を条件として無作為とみなせる（unconfoundedness）前提で推定する2手法の、
実装前の設計。実装が完了したら`docs/spec/matching-spec.md`・`docs/spec/ipw-spec.md`へ集約する。
定義式の正本は、作成後の公開ページ`docs/methods/matching.md`・`docs/methods/ipw.md`にする。

1〜9章は決定事項、10章は未決定（案があるものは確定していない）、11章は実装時に確認する項目。
手法をまたぐ方針は`interface-decisions.md`。

## 1. クラスと置き場所

- **`IPW`（`IPWOptions`・`IPWResults`）と`Matching`（`MatchingOptions`・`MatchingResults`）の2クラス**。
  - クラスは「何をするか」（重み付けか、組を作るか）で分ける。傾向スコアと共変量の違いは「何の近さで組に
    するか」なので、`Matching`のオプションにする。caliper等も`Matching`のオプションとして非破壊で足せる。
  - IPWまで1クラス（`TreatmentEffect`等）にまとめない。DID・RDDも処置効果の推定で名前が区別にならず、
    オプションと結果の中身も違う。
- 系統は`causal/`（`engine/src/causal/ipw.rs`・`matching.rs`）。傾向スコアの推定は`causal/common/`で共有し、
  ロジットの共通コアを使う（`causal`から`nonlinear`への一方向の依存）。
- 公開ドキュメントのnavは「Causal inference」に、DID・RDDと並べて1ページずつ置く。

## 2. 入力

```python
IPW(data, y="y", treated="d", covariates=["x1", "x2"],
    options=IPWOptions(estimand="att")).fit()

Matching(data, y="y", treated="d", covariates=["x1", "x2"],
         options=MatchingOptions(distance="mahalanobis")).fit()
```

| 引数 | 内容 |
|---|---|
| `y` | 結果変数の列 |
| `treated` | 処置の有無の0/1の列 |
| `covariates` | 数値の列のリスト（カテゴリは利用者がダミーにする） |

- `covariates`はモデルを定義する必須の入力なので引数にする（DID・RDDでは任意なので`*Options`）。名前は
  そろえる。
- **利用者が計算した傾向スコアの列は受け付けない**。標準誤差が傾向スコアの推定を反映できない。

## 3. 推定対象

`estimand`は`"ate"`（既定）か`"att"`。対照群への効果（ATC）と重複重み（ATO）は初版にない。

## 4. 傾向スコア

- **ロジットだけ**（定数項あり）。プロビットは後から非破壊で足せる。
- **自動の打ち切り・刈り込みはしない**。観測を落とすと推定対象が変わるので、利用者が除く。完全分離はエラー。
- `DID`の共変量ありの推定は、傾向スコア`0.995`で対照を打ち切る（参照実装の既定に合わせた、`DID`固有の扱い）。

## 5. IPW

- **重みは群ごとに和を正規化する（Hájek型）だけ**。
- 標準誤差は、傾向スコアのスコア関数を積み重ねたサンドイッチ（M推定）で、傾向スコアの推定を反映する。
- `cov_type`は`"robust"`（既定）か`"cluster"`（`cluster`が必須）。指定の組み合わせが合わなければエラー
  （他の手法と同じ）。

## 6. Matching

| オプション | 既定 | 内容 |
|---|---|---|
| `distance` | `"propensity_score"` | `"propensity_score"`・`"mahalanobis"`・`"inverse_variance"` |
| `estimand` | `"ate"` | 3章 |
| `n_neighbors` | `1` | 組にする相手の数。距離が同じ相手はすべて使う |
| `bias_adjustment` | `False` | 共変量の距離だけ。`"propensity_score"`で`True`はエラー |
| `confidence_level` | `0.95` | 他の手法と同じ |

- **初版は復元ありの最近傍だけ**。
- `"propensity_score"`の距離は、推定した傾向スコア（確率）の差。
- 標準誤差はAbadie–Imbensの解析的な分散。
  - 傾向スコアの距離は、**傾向スコアを推定したことの補正を入れる**（Abadie and Imbens 2016）。既知とみなすと
    ATEでは保守的になり、ATTではずれの向きが定まらない。
  - 共変量の距離はAbadie and Imbens（2006）。
- **ブートストラップは持たない**。復元ありの最近傍マッチングでは妥当でない（Abadie and Imbens 2008）。

## 7. 結果

- `params`は`{"ate": …}`か`{"att": …}`の1件。`std_errors`・`test_stats`・`p_values`・`conf_int`・
  `cov_params`・`params_table()`は他の手法と同じ形。
- **検定分布は正規分布**。
- `propensity_scores`（プロパティ、`polars.Series`。共変量の距離では`None`）。
- `balance_table()`: 調整の前後の共変量のバランスを返すメソッド（列は10章）。
- `residuals`・`predict()`・`augment()`・R²は持たない。

## 8. 検証

- **IPWの主参照はR `WeightIt`**（傾向スコアの推定を反映するM推定の分散）。
- statsmodelsの`TreatmentEffect.ipw`（0.15.0）はクロスチェックにする。GMMのモーメント条件で傾向スコアを
  `[0.01, 0.99]`に丸めるので、すべての傾向スコアがこの範囲のデータに限る。
- **共変量の距離のマッチングはR `Matching`**（点推定・標準誤差・バイアス補正）。
- **傾向スコアの距離のマッチング**は、点推定をR `Matching`で照合する。Abadie–Imbens（2016）の標準誤差は、
  この環境に実行できる照合先がないので、参照スクリプトでの定義式からの再計算とシミュレーションで確認し、
  公開の`docs/guide/verification-details.md`の「Not compared against a second reference」に書く。
- `WeightIt`・`Matching`はGPLなので数値の照合だけ（コードは写さない）。版を固定する。
- 許容誤差は相対1e-8が基本。緩める場合は事前に相談する。

## 9. 着手の順序と後の拡張

- DID・RDD・QuantRegの後に着手する。`causal/`がDIDで`dev`に入っていることが前提。
- 参照パッケージの追加 → 傾向スコアの共有部品とIPW → 共変量の距離のマッチング → 傾向スコアの距離の
  マッチング → 公開 → テスト → ドキュメント・性能比較。
- 後の拡張（初版に含めない）: caliper（優先度高）、非復元・半径・カーネルのマッチング（優先度低）、
  二重頑健推定（AIPW）、プロビットの傾向スコア。

## 10. 未決定

| 項目 | 案・論点 |
|---|---|
| `Matching`の`cov_type`・`cluster` | 案: 持たない（Abadie–Imbensの分散だけ） |
| 分散の条件付き分散の推定に使う近傍数 | 案: 2に固定（Stataの`teffects`の既定） |
| 傾向スコアのロジットの`max_iter`・`tol` | 案: 公開しない |
| 結果に足すもの | 案: 観測の重み（`Series`）、`Matching`の組の一覧。潜在結果の平均は未検討 |
| `balance_table()`の列 | 標準化平均差の分母、分散比を入れるか |
| IPWのクラスターの小標本補正 | 参照の定義を確認してから決める（`DID`は補正なし） |
| PRのまとめ方 | 案: 集約ブランチに集め、`dev`へ1回でマージする |
| 性能比較の相手 | 未検討 |

## 11. 実装時に確認する項目

- `WeightIt`の重み・分散・クラスター補正の定義と、一致する桁数。
- statsmodelsの一致する桁数（Nelder-Meadで解く）。
- R `Matching`の同点の判定（`distance.tolerance`）、2つの距離・バイアス補正・分散（`Var.calc`）の定義。
- Abadie–Imbens（2016）のATE・ATTの分散の推定方法。公表されたStataの出力例と照合できるか。
- 100万行での近傍探索の方法と実行時間。
- エラーの条件: 片方の群がない、相手の群の観測が`n_neighbors`より少ない、共線な共変量・定数列、
  バイアス補正の回帰のランク落ち。
