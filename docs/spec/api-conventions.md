# 引数とOptionsの置き場所（全手法共通）

手法ごとの引数の置き場所は、この章の基準に従う。各手法のspecは基準を複製せず、ここへリンクする。
公開側の説明（英語）は`docs/guide/api-conventions.md`。引数の名前と置き場所の一覧表は公開ページが正本で、
ここには選択理由だけを置く。

## 1. 基準

**必須の列は引数、任意または条件付き必須の設定は`*Options`のフィールド。**

- 必須の列引数は「モデルを定義する入力」で、`data`の直後に並べ、デフォルト値を持たない
  （`y`・`x`・`weight`・`x_exog`・`x_endog`・`instruments`・`effects`）。
- `cluster`・`hac_time`・`dk_time`は列名を取るが、任意または`cov_type`等に応じた条件付き必須
  なので`Options`に置く。「列名だから引数」にはしない。
- FE/REの`effects`（個体・時点の列）は必須なので引数に置く。個体と時点は「効果の次元」という同じ役割で、
  1つのリストにまとめる（1要素=one-way、2要素=two-way）。1-wayか2-wayかは推定量そのものを変える
  ため、推論の設定と同じ`Options`には置かない。DKの時点列`dk_time`は`effects`と別の役割
  （`cov_type="dk"`で必須）なので`Options`に残す。理由の詳細は`panel-common.md`1.1節。
- `options`は末尾のキーワード専用引数（デフォルト`None`）。デフォルト値のある引数はすべて`*`の後ろに置く
  （`tests/cross_method/test_keyword_only_arguments.py`が検査する）。

判定は「必須か任意か」の1軸だけにする。以前は「推定方法の設定かモデルを規定するデータか」という
別の軸の説明が混在し、同じ列でも軸によって置き場所が変わって見えたため、機械的に判定できる
必須／任意に統一した。

## 2. 命名

- 1列は`str`で単数形（`y`・`weight`・`cluster`・`hac_time`・`dk_time`）。
- 複数列は`list[str]`で、`x`・`x_<役割>`・複数形（`x`・`x_exog`・`x_endog`・`instruments`・`effects`）。
- 列名を取る引数に`_col`等のサフィックスは付けない。

## 3. 名前を変えないと決めたもの

- **IVの`x_exog`/`x_endog`/`instruments`**: 外生と内生の区別が手法の本質で、`x`1つでは区別が隠れる。
  linearmodelsの`IV2SLS(dependent, exog, endog, instruments)`・Stataの`ivregress`と対応する語彙。
  詳細は`iv-spec.md`1.1節。
- **WLSの`weight`**: 1列（`str`）なので単数形で、`y`・`cluster`と同じ規則。`weights`と入力した利用者には
  Pythonの`TypeError`が`Did you mean 'weight'?`と提案する。別名の併用は、1つの概念に名前が2つできるため
  受け付けない。詳細は`wls-spec.md`1章。
- **未知の引数名に手法固有のヒントを出さない**: `__init__`に分岐が増えて、Python側を薄く保つ方針
  （CLAUDE.md 2章）に反するため。

## 4. `cov_type`の既定と列の補完

- `cov_type`の既定は全手法で`"classical"`（`FEIV`の`gmm_weight_type`も`"classical"`）。利用側のアプリは
  自分の既定値を渡せる。パネルではclassicalの標準誤差が過小になりやすいので、公開ドキュメントで警告する。
  `classical`を定義できない手法を足すときは、その手法で決める。
- 列を取る引数・オプションは暗黙に補わない。`cov_type="cluster"`の`cluster`は必須で、`effects`の列を
  借りない（`hac_time`・`dk_time`と同じ）。理由の詳細は`panel-common.md`。

## 5. テスト

`tests/cross_method/test_call_signatures.py`が全推定クラス（`<名前>Options`と`<名前>Results`を持つ
公開クラス）の署名を検査する。

- 先頭が`data: pl.DataFrame`・`y: str`、`options`が最後でキーワード専用・デフォルト`None`。
- `y`と`options`の間は必須の列引数だけで、`str`か`list[str]`、命名は2章に従う。
- 必須の列引数と同名のフィールドを`*Options`が持たない。
- 必須の列引数の名前が公開ガイドの表に載っている（手法追加時のガイドの更新漏れの検出）。

引数名の閉じたリストは持たない。新しい名前は規則に沿えば通り、表に書き足す作業だけがテストで強制される。

## 6. 結果のメソッドの選択引数

**`target`のような選択引数は、全ての選択肢で返り値の形と型が同じときに使う。形が変わるなら別メソッドにする。**

- 例: Tobitの`predict(target=...)`・`augment(target=...)`・`marginal_effects(target=...)`は、4つの`target`の
  どれでも観測ごとに1値（`polars.Series`、`augment()`は1列）を返すので、選択引数にしている。
  `marginal_effects(at=...)`も同じ。
- 反例: カテゴリ別の確率（カテゴリ数`K`の列）を返す予測と、観測ごとに1値の予測（予測クラス・線形予測子）は
  形が違うので、`target`で切り替えず、別メソッドにする。
- 理由: 返り値の形が選択肢で変わると、型ヒントが合併型になり、呼び出し側が選択肢ごとに分岐を書く必要がある。
  形が同じなら、参照実装の`which=`（statsmodels）・`type=`（R）と同じ発想で1つのメソッドにまとめられる。
- 事後診断を検定ごとの独立メソッドにする方針（CLAUDE.md 2章）も、結果の型が検定ごとに違うことが理由で、
  この基準と整合する。
