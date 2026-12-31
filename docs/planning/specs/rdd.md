# RDD 設計ノート

回帰不連続デザイン（sharp・fuzzy）の実装前の設計。実装が完了したら`docs/spec/rdd-spec.md`へ集約する。
定義式の正本は、作成後の公開ページ`docs/methods/rdd.md`にする。

1〜9章は決定事項、10章は実装時に確認する項目。手法をまたぐ方針は`interface-decisions.md`。

## 1. 入力

```python
# sharp
RDD(data, y="y", running="score", cutoff=60.0).fit()

# fuzzy
RDD(data, y="y", running="score", cutoff=60.0,
    options=RDDOptions(treated="enrolled")).fit()
```

- **`cutoff`は必須の引数**。モデルを定義する値で、既定を置くと、指定し忘れても`running`が0の両側にある場合は
  エラーにならず、誤った結果が返る。「`y`と`options`の間は列名だけ」という署名の規則に、数値の引数を認める
  修正が要る（`tests/cross_method/test_call_signatures.py`）。
- **fuzzyは初版に含める**（実装はsharpが先）。実際の処置の列は任意なので`RDDOptions.treated`（0/1）で、指定すれば
  fuzzyになる。
- **処置される側は`RDDOptions.treated_side`**で、`"above"`（既定、`running >= cutoff`）か`"below"`
  （`running <= cutoff`）。閾値ちょうどの値は処置される側に含める。

## 2. 結果の主な形

`params`は次の2行。行ごとに推定値・標準誤差・信頼区間の関係が成り立つので、`std_errors`・`conf_int`・
`params_table()`は他の手法と同じ形になる。

| キー | 点推定 | 標準誤差 |
|---|---|---|
| `"conventional"` | 通常の局所多項式の推定値 | 通常の標準誤差 |
| `"robust"` | バイアス補正した推定値 | ロバストな標準誤差 |

- 推論には`"robust"`を使うと、ドキュメントに明記する。
- `cov_params`は持たない。2行は同じ効果の別の推定で、行の間の共分散に意味がない。
- `rdrobust`の3行目（バイアス補正した推定値と通常の標準誤差）は出さない。推論に使うべきでない組み合わせのため。

- 検定分布は正規分布。
- `first_stage`（プロパティ）は、fuzzyでは主な結果と同じ2行の`list[dict]`、sharpでは`None`。
- `bandwidth`・`bias_bandwidth`・`n_obs_by_side`・`n_effective`・`n_unique`は左右別の`dict`。`"left"`は閾値より
  下、`"right"`は上で、`treated_side`で入れ替えない。`bandwidth_method`は`"mserd"`か`"manual"`。
- ほかに`dep_var_name`・`cutoff`・`treated_side`・`n_obs`・`polynomial_order`・`kernel`・`cov_type`・
  `n_clusters`・`cluster_used`を持つ。`residuals`・`predict()`・`augment()`・R²は持たない。

## 3. 帯域幅・次数・カーネル

- `bandwidth`（`h`、推定に使う幅）と`bias_bandwidth`（`b`、バイアス推定に使う幅）は、**両方指定するか両方省略する**。
  片方だけならエラー（`rdrobust`は`h`だけなら`b = h`とするが、省略時の意味が他の指定で変わる形にしない）。
- **自動選択は`mserd`だけ**（左右共通のMSE最適。現行の`rdrobust`の手順に合わせる）。選択方法のオプションは持たない。
- 結果の帯域幅と有効観測数は、左右別の`dict`（`{"left": …, "right": …}`）にする。左右別の選択を後で足しても型が
  変わらない。
- `polynomial_order`は`1`（既定）か`2`。バイアス補正の次数は`polynomial_order + 1`に固定する。
- `kernel`は`"triangular"`（既定）・`"epanechnikov"`・`"uniform"`。

## 4. 分散推定量

| `cov_type` | 内容 |
|---|---|
| `"nn"`（既定） | 最近傍法。近傍の数は3に固定（`rdrobust`の既定） |
| `"hc0"`〜`"hc3"` | 回帰残差を使う不均一分散に頑健な推定 |
| `"cluster"` | `cluster`が必須。`rdrobust`の`cr1`に合わせる |

`"classical"`は持たない。閾値の前後で同じ分散を仮定する理由がなく、`rdrobust`にもない。

## 5. 同じ値が多い`running`（mass points）

帯域幅の選択は常に調整し（`rdrobust`の`masspoints="adjust"`に当たる）、オプションは持たない。左右の異なる値の数を
結果で返す。

## 6. スコープ

初版に含めるもの:

- **共変量（`RDDOptions.covariates`）**。実装は最後。役割は推定精度の改善だけで、識別には使わない。方法は
  Calonicoら（2019）の線形調整（`rdrobust`の`covs`）で、帯域幅の自動選択にも反映する。共線な列はエラーにする
  （`rdrobust`のように自動で落とさない）。
- **プロット用のデータ`res.plot_data(n_bins=...)`**。各側を等間隔に区切ったビン（閾値をまたがない。個数は
  利用者が指定）の平均と、推定に使った局所多項式の曲線の点（帯域幅の範囲内）を返す。データから個数を選ぶ機能
  （`rdplot`の方式）は持たない。

初版に含めないもの:

- **密度の連続性検定**。独自の帯域幅選択を持つ別の推定量なので、後のリリースの拡張にする（後から足しても
  非破壊）。
- kink、重み（手法をまたいで扱う）、複数の閾値、複数の`running`、局所ランダム化。

機能を足さず、ドキュメントで案内するもの:

- 偽の閾値（`cutoff`を変え、本当の閾値の片側のデータだけで推定する）、共変量のバランス（`y`に共変量を指定する）、
  ドーナツホール（閾値の近くの行を利用者が除く）。

## 7. 入力の検査

次の場合はエラーにする。

- 閾値の片側に観測がない
- 帯域幅内の観測や異なる値が、指定の次数の推定に足りない
- `treated`が0/1でない
- fuzzyで、第1段階の段差が丸め誤差の範囲で0（推定量が定義できない）
- `bandwidth`・`bias_bandwidth`が0以下

第1段階が弱い場合の診断は初版にない。

## 8. 実装の順序

参照実装の追加 → sharpの推定（帯域幅指定） → 帯域幅の自動選択 → クラスタ・fuzzy → 公開とテスト → 共変量 →
プロット用データ → ドキュメント・性能比較。共変量の前に、参照値との一致を確認する。

DIDを先に実装する。当面はDIDと同じv0.12.0に入れる（公開の`__init__`への追加後は、共変量とプロット用データが
終わるまでリリースしない）。

## 9. 参照実装・検証・性能比較

- 参照はR `rdrobust`（GPL-3なので数値の照合だけ。コードは写さない）で、版を固定する。
- 許容誤差は相対1e-8が基本で、帯域幅の自動選択も同じ。緩める場合は事前に相談する。
- 作者が別の`RDHonest`で、帯域幅を指定したときの通常の推定値と標準誤差をクロスチェックする。
- カーネル重みの最小二乗でも確認する。局所線形は`"conventional"`と一致し、`h = b`なら局所2次はバイアス補正した
  推定値と一致する（Calonicoら、2014）。
- 性能比較はPython版`rdrobust`。

## 10. 実装時に確認する項目

- `plot_data()`の返り値の形（実装前に決める）。
- 版を固定した`rdrobust`の挙動（`cr1`、mass points、fuzzyの帯域幅）。
- `RDHonest`で帯域幅と標準誤差をどう指定できるか。
- Python版`rdrobust`が比較する条件に対応しているかと、増える依存パッケージ。
