# python_package/econometricsmodels/panel/ 実装ノート（FE/FEIV/RE）

配下を読み書きすると自動ロードされる。背景は`docs/spec/panel-common.md`・`fe-spec.md`・`re-spec.md`・`fe-iv-spec.md`。フィールドの意味はdocstringが正本。

## 確定済みのスコープ（再提案しない）

- **`summary()`も`predict()`も作らない（パネルの予測は必要になったら別途検討）。`*Options`は`_lib`から再輸出する**

## FE・RE

- **コンストラクタは検証せず、`fit()`で初めて`_lib.fit_*`を呼ぶ**
- **初回の参照で作る値（`fixed_effects`・`first_stage`・`theta_*`）はクラス属性の`None`にキャッシュし、`__getstate__`・`__setstate__`（`_results_utils.without_keys`）でpickle・`copy`に含めない。`dict`は外側だけ毎回作り直す**: 詳細: `docs/spec/api-conventions.md`7章。
- **`effects`は必須の`list[str]`（FEは1〜5、REは1〜2）で`[0]`が個体、`[1]`が時点。クラスターには暗黙に使わない。`dk_time`は独立で`cov_type="dk"`では必須**: 詳細: `panel-common.md`1.1節。
- **REは`effects`の順序に意味があり（`sigma2_u`・`theta_entity`が`[0]`側）、バランスパネルでは入れ替えを検出できないのでドキュメントとテストで保証する**: FEは係数・SEは同じだが`fixed_effects`のキー順と基準期間が変わる。詳細: `re-spec.md`1章。
- **`n_groups`と`fixed_effects`は列名キー（1-wayでも入れ子）。REの`sigma2_*`・`theta_*`は列名キーにせず、使わない側を`None`にする**: 詳細: `panel-common.md`2.1節、`re-spec.md`2章。
- **REに`fixed_effects`相当は足さない。`hausman_*`は検定できる係数が無いときだけ`None`**: 詳細: `re-spec.md`3.7節。
- **REは`param_names[0]`が`"const"`で`df_resid = n - k`（FEの`n - 個体数 - k`とは別）。docstringに明記する**
- **`variance_method`のdocstringはRust側（`engine_pybind/src/panel/re.rs`）が正本**

## FEIV（`panel/fe_iv.py`）

- **2SLSとGMMは1つのクラスで項目・メソッドを同じにし、docstringに「2sls only」「gmm only」と書かない**: 詳細: `fe-iv-spec.md`2.1節・2.4節。
- **`first_stage`は`FEResults`の`dict`、診断・`c_stat()`の包み方は`_results_utils.py`の共通関数を使う**
- **統計量はIVの命名（`wald_*`）。2SLSはt・F、GMMはnormal・χ²。対数尤度・AIC・BICは出さない**
- **横断テストへの登録先は`fe-iv-spec.md`6.1節。GMMは`FEIV_GMM`等の別キーにする**: 2SLSとキーが重複する。
