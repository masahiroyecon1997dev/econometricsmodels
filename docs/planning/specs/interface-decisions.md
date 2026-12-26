# 今後の手法に向けたインターフェース方針

DID・RDD・多項ロジット・BLP等を実装する前に、手法をまたぐ方針を決めたもの。手法固有の細部（RDDの帯域幅、
Staggered DIDの採用手法等）は、各手法の着手時に設計ノートで決める。

現行の規則は`docs/spec/api-conventions.md`が正本。ここの項目は、実装した時点でそちらへ移す。
**1章は決定事項、2章は未決定**（2章の「案」は確定していない）。

## 1. 決定事項

### 1.1 推定の入口は`fit()`

- 全推定クラスで、最初に呼ぶメソッドは`fit()`。`estimate()`等への改名はしない。
- 重要なのは「推定で最初に何を呼ぶか」が明瞭なこと。推定後の操作は`*Results`のメソッドにする
  （`fit()`より先には呼べない形になる）。

### 1.2 引数と`*Options`

- 規則は変えない: **必須なら引数、任意なら`*Options`**。
- 任意の列も`*Options`に置く。RDD・DIDの共変量、IV等の`weight`が該当する（WLSの`weight`は必須なので
  引数のまま）。
- 追加のテーブル（BLPの個人属性・ドロー等）も同じ規則に従う: 必須なら引数、任意なら`*Options`。
  データはpolarsの`DataFrame`のみ。
- RDD・DIDの共変量の名前は`covariates`（`x`ではない）。`exog`は、IVの`x_exog`と紛らわしいので使わない。

### 1.3 系統

- 因果推論（DID・RDD等）は`causal/`、構造推定（BLP等）は`structural/`。

### 1.4 柔軟性

- モデルの柔軟性は利点だが、柔軟にしすぎるよりは、できることをある程度限るほうがAPIとして使いやすい。
  選択肢を増やすときはこの点を考慮する。

### 1.5 結果とオプションの型

- 手法ごとに固有の`*Results`型・`*Options`型を持つ（中身がほぼ同じWLSとOLSも分けている）。推定値と
  標準誤差の関係が通常と違う手法も、その手法の型で表す。

### 1.6 `cov_type`の既定値

- 実装済み（既定は`classical`、`cluster`列は暗黙に補わない）。`docs/spec/api-conventions.md`4章を参照。

### 1.7 観測ごとの値は`polars.Series`

- `residuals`と`predict()`の戻り値を、`list[float]`から`polars.Series`に変える。全手法を同時に変える。
- `Series`を返す別メソッドは追加しない（同じ値の取り方を2通りにしない）。
- 破壊的変更。`a + b`が連結から要素ごとの加算に黙って変わることと、そのままではJSONにできないことを、
  CHANGELOGに書く。`CLAUDE.md`と`docs/spec/api-conventions.md`等の「`predict()`は`list[float]`」の記述も
  実装時に直す。
- 実装済み: Rust側のgetter・`predict()`が`Vec<f64>`から直接`Series`を作る（`shared/series.rs`）。名前は`augment()`の列名と同じ。順序モデルは`dict[str, Series]`（キーは`str(コード)`、各`Series`の名前は`predicted_probability_<code>`）。

### 1.8 `augment()`に残差を付ける

| 対象 | 変更 |
|---|---|
| OLS・WLS | 学習データ（`new_data=None`）では、`predicted`に加えて`residuals`の列も付ける |
| IV・FEIV・FE・RE | `augment()`を新設し、`residuals`の列だけを付ける（これらには予測値がない） |
| Logit・Probit・Tobit・順序モデル | 残差は付けない（定義が複数あり、`residuals`プロパティもない） |

- `new_data`を指定した場合は残差を付けない（`new_data`に`y`があっても同じ）。列の構成がデータの中身で
  変わらないようにし、`y`の検証も増やさないため。
- 残差の有無を選ぶフラグは足さない（不要な列は利用者が`drop`する）。
- 元データに`residuals`の列がある場合は、`predicted`と同じく`ValidationError`（破壊的変更）。
- FE・REの結果は元データを保持していないので、保持するように変える。pickleはその分大きくなるが、
  「`residuals`を持つ結果は`augment()`で行に並べられる」という一貫性を優先する。

- 区間の列を足す変更（1.11）と同時に、学習データでの列順を`residuals`・`predicted`の順に直す（`predicted`・`lower`・`upper`を
  常に末尾の連続したブロックにするため。`residuals`の列はリリース前なので破壊的変更にならない）。
- 実装済み（列順の変更は未実装）: OLS・WLSは学習データで`predicted`の後ろに`residuals`を付け、IV・FEIV・FE・REは`augment()`で`residuals`だけを付ける。FE・REは`source_data`を保持する（`shared/retained_frame.rs`）。

### 1.9 プロパティとメソッドの基準

**プロパティは「`fit()`とそのオプションだけで決まる推定結果」、それ以外はメソッドにする。**

次のどれかに当たるものはメソッド。

| 条件 | 該当する現行のメンバー |
|---|---|
| 呼ぶ側の指定が入る | `predict`・`augment`・`marginal_effects`・`white_test`・`breusch_pagan_test`・`breusch_godfrey_test`・`c_stat`・`effective_f` |
| `fit()`が計算しない事後診断（引数がなくてもメソッド） | `cragg_donald`・`kleibergen_paap`・`pred_table`・`censoring_fit_check` |
| 別の形への変換 | `params_table` |

- `fit()`が計算しない事後診断は「推定結果」に含めない。
- 「引数がなければプロパティ」は採らない。属性を読むだけで再推定が走り、例外も出うるため。
- 現行で基準に合わないのは`first_stage()`（IV・FEIV）と`fixed_effects()`（FE・FEIV）で、プロパティに変える。
  破壊的変更。`FEIV`の固定効果は呼ぶたびに再推定しているので、初回アクセス時に計算して保持する。
  `first_stage`も、アクセスのたびに結果を複製しないようにする。
- `cov_params`・`conf_int`・`residuals`はプロパティのまま。
- 実装時に、公開ガイドへ基準を書き、各`*Results`のどのメンバーがメソッドかを固定するテストを足す。
  `CLAUDE.md`の設計方針と`docs/spec/api-conventions.md`にも反映する。

### 1.10 固定効果は列ごとの`polars.DataFrame`

- `FE`・`FEIV`の`fixed_effects`の返り値を、`dict[str, dict[str, float]]`から、`effects`の列名をキーにした
  `dict[str, DataFrame]`に変える。破壊的変更。
- 各`DataFrame`は2列。1列目は`effects`の列と同じ名前で**元のdtypeのまま**の水準、2列目は`effect`（Float64）。
  水準は文字列に変換してから戻すのではなく、元の値を引き継ぐ。
- 行は水準のdtypeでの順に並べる（時点の列は今と同じ時間順）。
- 理由: 水準が常に文字列で元データへの結合に型変換が要る、1列目が辞書順になる、表にするのに後処理が要る。
- 「キーがデータで決まる結果は`dict`、表は`list[dict]`」の例外にする（水準ごとに1行で、大きくなりうるため）。
  実装時に`CLAUDE.md`と`docs/spec/`の規則も直す。
- 返り値の型を切り替える引数は足さない（型が引数で変わり、同じ値の取り方も2通りになる）。
- 1件を引くときはfilterになる。
- 1.9のプロパティ化と同時に実装し、できれば1.7と同じリリースにする（利用者のコード修正を1回にする）。
- 未決定: `effects`の列名が`effect`のときの衝突の扱い。文字列キーの`dict`である`REResults.theta`を
  同じ形にするか（不均衡な2-way REで`theta`を分ける場合も同じ判断に従う）。

### 1.11 OLS・WLSの`augment()`に区間を付ける

- `predict()`は`Series`のまま変えない。区間は`augment(new_data=None, *, interval=None, confidence_level=None)`の列
  （`lower`・`upper`）として足す。`predict()`に足す案は、戻り値の型が引数で変わる（または全手法の`predict()`を
  `dict`にする破壊的変更になる）ため採らない。
- `interval`は`"confidence"`・`"prediction"`・`None`（既定。区間の列を足さない）。予測区間は`cov_type="classical"`のみ。
  WLSの予測区間は`new_data`に重みの列が必要。`confidence_level`の既定は`fit()`時の値（結果に保持する）。
- `Series`を返す`predict_interval()`は別途（今回は`augment()`だけ）。Logit・Probit・Tobitは別途。
- 詳細は`docs/spec/ols-spec.md`3.5節・`docs/spec/wls-spec.md`3.6節。

### 1.12 複数の方程式を持つ係数の形

- 方程式（多項ロジットでは基準以外のカテゴリ）を外側、係数名を内側にした入れ子にする
  （`params["2"]["x1"]`）。`std_errors`・`test_stats`・`p_values`・`conf_int`も同じ。
- `cov_params`も同じキーの並びにする（`cov_params["2"]["x1"]["3"]["x2"]`）。
- 外側のキーは、`predict()`と同じ`str(code)`。
- `params_table()`は行指向のままで、`category`の列を足す。

### 1.13 結果の型をまたぐ共通性

共通の基底クラスは設けず、「同じ名前なら同じ意味」だけを守る。概念がない手法は、そのプロパティを持たない。

### 1.14 柔軟性を限る具体的な規則

1.4の具体化。選択肢は閉じた集合にする。Pythonのcallableは受けない。対応しない組合せは`ValidationError`にする。
需要が出るまで選択肢を足さない。

## 2. 未決定

| 項目 | 案・論点 | 決める時期 |
|---|---|---|
| IV・FEIV・FE・REの予測値（`predict()`と`augment()`の`predicted`列） | 未検討 | 必要になった時点 |
| 順序モデルの`predict()` | `dict[str, Series]`か`DataFrame`か | 1.7の実装時 |
| 推定せずにモデルを解く操作（動学） | 案: 推定クラスに`solve()`を足さず、別のクラスにする | 該当手法の着手時 |
| 複数の推定量にまたがる推論（Wild bootstrap等） | 案: 各`*Results`の独立メソッド | 該当手法の着手時 |
| 反実仮想・シミュレーションのメソッド名と引数 | 未検討 | 該当手法の着手時 |
| 乱数 | `seed`等の共通名。案: 同じ`seed`ならスレッド数によらず同じ結果 | 乱数を使う最初の手法の着手時 |
| 数値最適化 | 非線形モデルと反復GMMの`max_iter`・`tol`・`raise_on_non_convergence`の設計は流用できる。残り: 初期値の公開、複数初期値、二重ループのオプション名、ソルバーの`shared/`への移動 | BLPの着手時 |
| `*Options`が`DataFrame`を持つ場合 | 1.2の帰結。pickle対応とサイズの確認 | 任意のテーブルを持つ最初の手法の着手時 |
