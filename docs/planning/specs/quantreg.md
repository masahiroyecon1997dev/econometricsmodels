# QuantReg（分位点回帰）設計ノート

線形の分位点回帰の実装前の設計。実装が完了したら`docs/spec/quantreg-spec.md`へ集約する。
定義式の正本は、作成後の公開ページ`docs/methods/quantreg.md`にする。

1〜8章は決定事項、9章は実装時に確認する項目。手法をまたぐ方針は`interface-decisions.md`。

## 1. 名前と置き場所

- クラスは`QuantReg`・`QuantRegOptions`・`QuantRegResults`。既存の名前（`OLS`・`Logit`・`Tobit`等）は手法の
  通称をそのまま使っており、分位点回帰の通称はstatsmodelsと同じ`QuantReg`。`QR`はQR分解と紛らわしい。
- 系統は`linear/`（`engine/src/linear/quantreg.rs`）。公開ドキュメントのnavは「Linear models」で、ページの
  題は「Quantile regression」。

## 2. 入力

```python
QuantReg(data, y="wage", x=["educ", "exper"],
         options=QuantRegOptions(quantile=0.5)).fit()
```

| オプション | 既定 | 内容 |
|---|---|---|
| `quantile` | `0.5` | 推定する分位点。`0 < quantile < 1` |
| `cov_type` | `"classical"` | `"classical"`・`"powell"`（5章） |
| `include_intercept` | `True` | OLSと同じ |
| `confidence_level` | `0.95` | OLSと同じ |
| `max_iter`・`tol`・`raise_on_non_convergence` | 実装時に決める | 名前と意味は非線形モデルにそろえる |

- **`quantile`は必須引数にせずOptionsに置く**。中央値回帰という自然な既定値がある。
- **1回の`fit()`で推定する分位点は1つ**。複数にすると`params`が入れ子になる。分位点の間で係数が等しいかの
  検定は、初版では持たない。
- 重みの列は、初版では受け付けない。クラスターの列は5章。

## 3. 推定（LPソルバー）

- **内点法（Frisch-Newton法。Portnoy and Koenker 1997）を自前で実装し、最後に頂点解へ移す**。データ件数に
  かかわらず、内点法の近似解ではなく頂点の厳密解を返す。想定する件数はOLS等と同じ10万〜100万行。
- 外部のLPクレートは使わない。
- 分離検出の`shared::linear_program`（密な単体法）は流用しない。右辺が非負の不等式だけを扱う小さい問題
  向けで、分位点回帰は観測数に比例する大きさになる。
- `quantreg`はGPLなので、コードを写さず論文から実装し、数値だけを合わせる。
- **結果は使ったソルバーを`solver`で持つ**（初版は`"interior_point"`）。指定する`QuantRegOptions.solver`は、
  2つ目のソルバーを足すときに追加する（追加は非破壊で、選択肢が1つだけのオプションは意味がない）。
- 単体法（Barrodale-Roberts型）は後のIssueにする（優先度は低い）。反復重み付き最小二乗（statsmodelsの
  方式）は、近似解で利点がないので実装しない。

## 4. 解が一意でない場合

- 頂点解を1つ、決定的に返す（同じ入力には同じ解）。
- **結果は`solution_unique: bool`を持ち、`False`のときは`repr()`に1行出す**。Pythonの警告は出さない。
- **判定は厳密にする**（`False`は、実際に最適解が複数あることを意味する）。
  - 残差が0の観測の双対値がすべて`(quantile − 1, quantile)`の内側にあれば、一意。
  - 残差が0の観測が係数の数とちょうど同じなら、この条件は必要条件でもある。
  - それより多い（退化。`y`が離散的なデータで起きやすい）ときは、双対値だけでは決まらないので、追加の
    計算で判定する。

## 5. 推論

| `cov_type` | 内容 | 照合先（`quantreg::summary.rq`） |
|---|---|---|
| `"classical"`（既定） | 誤差がiidを仮定 | `se="iid"` |
| `"powell"` | 不均一分散に頑健な、Powell型のカーネルサンドイッチ | `se="ker"` |

- **定義は主参照の`quantreg`に合わせる**。
- sparsity・密度の推定のバンド幅はHall-Sheather（`summary.rq`の`hs=TRUE`）に固定する。バンド幅の選び方と
  カーネルはオプションにしない。
- **検定分布は正規分布**（`stat_dist="normal"`、`stat_df=None`）。有限標本の厳密な分布がないため
  （`docs/spec/inference-conventions.md`1章）。
- **クラスター頑健（Parente and Santos Silva 2016）は、この環境に照合先がなくても、自前の確認（7章）だけで
  実装してよい**。独立した実装と照合していないことは、公開の`docs/guide/verification-details.md`の
  「Not compared against a second reference」に書く。初版（`classical`・`powell`）の後の、別のIssueで実装する。
- **クラスター頑健の照合にはPyFixestの`quantreg`（`CRV1`）を使う**。PyFixestはこの標準誤差をStataの
  `qreg2`の出力と照合している。自前の確認（7章）と併用する。PyFixestの`iid`・`hetero`・`nid`は照合に
  使わない（`hetero`が`iid`と同じ値を返す不具合が未解決。pyfixest #1744）。
- 含めないもの: `nid`（`quantile ± h`で推定し直す型）、ブートストラップ（`seed`の規約が先に要る）、
  順位反転法（標準誤差がなく、結果の型に合わない）。

## 6. 結果

- 係数: `params`・`std_errors`・`test_stats`・`p_values`・`conf_int`・`param_names`・`cov_params`・
  `params_table()`。
- 推定の情報: `dep_var_name`・`quantile`・`cov_type`・`stat_dist`・`stat_df`・`n_obs`・`df_model`・`df_resid`・
  `solver`・`converged`・`n_iter`・`solution_unique`・`bandwidth_used`（推定に使ったバンド幅）。
- 当てはまり: `pseudo_r_squared`（Koenker and Machado 1999）。
- 傾き全体のWald検定: `wald_statistic`・`wald_p_value`・`wald_df`・`wald_dist`（χ²分布）。`fit()`で計算する。
- 観測ごとの値: `residuals`・`predict()`・`augment()`（列の並びはOLSと同じ）。
- **持たないもの**: 対数尤度・AIC・BIC、限界効果、区間予測、事後診断。

## 7. 検証

- **主参照はR `quantreg`（6.1）**。係数は単体法（`method="br"`）の解、標準誤差は5章の`se`。版を固定して
  `.devcontainer/Dockerfile`に足す。`summary.rq`の`se`の既定は件数で変わるので、必ず指定する。
- **係数の独立した照合先はSciPyの`linprog`（HiGHS）**。
- **標準誤差は同じ定義の独立した実装がないので、2つを併用する**: 参照スクリプトでの定義式からの再計算と、
  漸近分散が分かる分布から生成したデータでの確認。
- **statsmodelsは照合の主軸にしない**。`QuantReg`（0.15.0）の係数は反復重み付き最小二乗の近似解で、
  `vcov="robust"`は全観測に共通の密度推定値を使い（Powell型ではない）、バンド幅には残差ではなく`y`の
  標準偏差を使う。
- 係数の比較は解が一意なデータで行う（相対誤差`1e-8`が基本）。一意でないデータは、目的関数の値で比べる。

## 8. Issueの分け方

親Issue1つと、ソルバー・推論・Python API・テスト・ドキュメント・性能比較の子Issue（英語）。子のPRは集約ブランチ
`feat/quantreg`に集め、`dev`へは1回でマージする。

## 9. 実装時に確認する項目

- `se="ker"`のカーネルとバンド幅の定義（公開ドキュメントには記載がない）。
- `se="iid"`のsparsity推定の定義（0でない残差の順序統計量の傾きを使う）。
- `quantreg`のp値がt分布なら、係数と標準誤差から正規分布で計算し直して照合する。
- 端の分位点・小さい件数で`quantile ± h`が`(0, 1)`を出る場合の扱い。
- sparsityが0になる（同じ残差が多い）場合や、`y`が定数・完全な当てはまりの場合のエラー。
- `include_intercept=False`の擬似R²の定義と、定数項だけのモデルのWald検定（`None`）。
- `tol`・`converged`・`n_iter`が、内点法と頂点への移行のどちらを指すか。`max_iter`・`tol`の既定値。
- 一意性の判定の追加計算のコストと、「残差が0」「双対値が境界」の許容誤差。
- 100万行での実行時間（前処理で問題を小さくする工夫が要るか）と、性能比較の相手。
- `bandwidth_used`がどの量か（分位点の単位のHall-Sheatherの幅か、残差の単位のカーネル幅か）。
- クラスター頑健の定義（密度の推定方法・バンド幅・小標本補正・検定分布）と、足すオプション・結果の項目
  （`cluster`・`n_clusters`・`cluster_used`・`cov_params_rank_deficient`）。
- クラスター頑健の照合で、残差が0の観測の扱いをPyFixest（内点法の近似解）とそろえられるか。
