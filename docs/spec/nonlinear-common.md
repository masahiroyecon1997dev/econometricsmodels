# 非線形モデル（MLEベース）共通仕様

Logit/Probit/Tobit/OrderedLogit/OrderedProbit/MultinomialLogit（最尤推定ベースの非線形モデル）が共有する基盤の確定済み仕様。
`engine/src/nonlinear/common.rs`・`engine_pybind/src/nonlinear/`として実装済み。手法固有の
内容（尤度・スコア・Hessianの具体式、限界効果の`w`の式等）は
[`logit-spec.md`](./logit-spec.md) / [`probit-spec.md`](./probit-spec.md) /
[`tobit-spec.md`](./tobit-spec.md) / [`ordered-logit-spec.md`](./ordered-logit-spec.md) /
[`ordered-probit-spec.md`](./ordered-probit-spec.md) /
[`multinomial-logit-spec.md`](./multinomial-logit-spec.md)を参照し、本ドキュメントには手法が共有する設計判断のみを
記載する。1〜10章はLogit/Probit/Tobitを前提に書いてあり、順序モデル（OrderedLogit・OrderedProbit）が
共有する判断と1〜10章との違いは11章にまとめる。多項ロジットもこの基盤に乗り、固有の判断は
[`multinomial-logit-spec.md`](./multinomial-logit-spec.md)に置く。Heckman（two-step）は1段目のProbitと
`MleError`を共有し、固有の判断は[`heckman-spec.md`](./heckman-spec.md)に置く。

## 1. 数値最適化基盤

### 1.1 ライブラリ: `argmin`

`argmin`（Apache-2.0/MIT）を採用。`CostFunction`/`Gradient`/`Hessian`トレイトでモデルごとに
尤度・勾配・Hessianを実装する方式。候補として検討した`ipopt-rs`（システムのBLAS/LAPACKに
依存し、faer方針・マルチOS wheel配布と両立しない）・`cobyla`（微分不要で収束が遅く精度も
劣る）は却下した。

- **`argmin-math`はfaerバックエンドを使わない**: `argmin-math`（0.5.1）のfaerバックエンドは
  faer 0.23までしか対応しておらず、本プロジェクトの`faer = "=0.24.4"`ピンとは噛み合わない。
  `argmin-math`の`vec`機能（`Vec<f64>`/`Vec<Vec<f64>>`のみ）を使い、モデル固有の尤度・勾配・
  Hessian計算や`cov_type`の行列演算は引き続きfaer 0.24.4で行う。argminとの境界
  （`run_solver`関数の内部）でのみ`Vec<Vec<f64>>`⇔`faer::Mat`の変換を行う（k×kで
  パラメータ数は小さくコストは無視できる）。

### 1.2 ソルバー（`solver`）

`solver`引数を公開する。値は`"newton"`（既定）/`"bfgs"`/`"lbfgs"`（statsmodelsの`method`
引数の値に揃えた文字列、大小無視）。3手法いずれも解析的スコアが書け、Newton-Raphsonを
既定にできる（statsmodelsの既定とも一致）。BFGS/L-BFGSはHessian計算が重い・不安定な
ケースのフォールバックとして用意する。Nelder-Mead/SANN等の勾配不要法はv1では対象外。

**Newton法・BFGS・L-BFGSはいずれも自前実装**（`FaerNewton`/`FaerBfgs`/`FaerLbfgs`、
`argmin::core::Solver`トレイトを直接実装し`Executor`/`MoreThuenteLineSearch`自体は流用する
設計）。argmin組み込みソルバーがモデル固有に必要な制御点を公開していないため。

- **Newton**: 組み込み`Newton`ソルバーは`H: ArgminInv<H>`（Hessianの逆行列）を要求するが、
  `argmin-math`の`vec`機能には`ArgminInv`の実装が存在しない。Newtonステップの求解
  （`H·Δθ = g`）はfaerの列ピボットQR（`col_piv_qr`、OLSと共通の`linear_algebra::checked_col_piv_qr`と同じ相対閾値
  での特異性検出）で行う。特異なら`MleError::SingularHessian`。
  - **ステップの検証（LM型減衰）**: `regularized_newton_step`は`H + λI`で`cost`が狭義に減少する
    候補が見つかるまで`λ`を`0→1e-3→×4→…`（最大40段）と増やす（Tobitの不定符号Hessian対策、
    [`tobit-spec.md`](./tobit-spec.md)3.1節）。
  - **受理した候補のコストは次の反復で使い回す**（`FaerNewton::current_cost`）: ラダーの中で
    評価済みの点を次の反復で評価し直さない。推定値はビット単位で変わらない。コスト比較を省いて
    採った候補は未評価なので、次の反復で評価する。
  - **予測減少量がコストの分解能以下なら比較を省く**: Hessianが正定値（`llt`成功）で、生の
    Newtonステップの予測減少量`½gᵀH⁻¹g`が`10·ε·|cost|`（`NEWTON_COST_RESOLUTION_FACTOR`）以下の
    ときは、コスト比較とLMラダーを行わずに生のステップを返し（`RegularizedStep::BelowCostResolution`）、
    良否は`next_iter`がステップ後の勾配で判定する（1.3節「大標本Newtonの副次収束判定」）。
    収束点近傍（2次収束の最後の1〜2反復）では真のコスト減少量がコストの評価誤差を下回り、
    `cost`の比較が丸め誤差の符号で決まるため。比較を続けると、勾配を`tol`未満に下げる正しい
    ステップを棄却し、LMラダーがノイズで受理した極小ステップ・不完全に正則化されたステップで
    反復とcost評価を浪費する（実測: Probit `n=1,000,000`で10反復・cost評価155回・約6.7秒 →
    導入後5反復・約0.9秒、statsmodelsと同程度）。検証を省いても安全な理由: (a) 発火するのは
    Newton減少量`gᵀH⁻¹g ≤ 20ε|cost|`の領域だけで、ステップ長は各パラメータの標準誤差の
    `√(20ε|cost|)`倍程度（`|cost|=4e5`で約`4e-5`SE）に収まる、(b) 収束の宣言は勾配基準か
    停滞3条件に限られ偽の収束は生じない、(c) 悪いステップで減少量が閾値を超えれば次反復で
    LMラダーの検証に戻る。予測減少量が負（悪条件Hessianの求解誤差）の場合はLMラダーに回す。
  - **コスト（対数尤度の総和）は補償和で計算する**: Logit/Probit/Tobitの`cost`・適合度統計量用の
    対数尤度は、Neumaierの補償和（`compensated_sum`）で総和を取る。素朴な逐次加算では累積値への
    加算ごとの丸め誤差が`O(√n)`倍に積み上がり（`n=1e6`で`≈1e-8`、ULPの約100倍）、上記の
    分解能判定（約1 ULPの評価誤差を前提にした`10·ε·|cost|`）が成り立たない。勾配・Hessianの
    総和は素朴な加算のまま（収束点で勾配の累積値が小さく、丸め誤差が問題にならない）。
    **新しいMLE手法の`cost`も補償和で書く**こと。補償和と上の分解能判定は**両方**要る:
    補償和だけでは、ULPを下回る減少量（Tobit `n=1,000,000`の最終反復で予測減少量`7.6e-11` <
    ULP`1.28e-10`）を判定できずラダー40段が全失敗する。分解能判定だけでは、素朴な和のノイズ
    （約100 ULP）が閾値`10 ULP`を超え、その帯で空回りが残る。係数`10`は補償和後の約1 ULPに対する
    余裕。`compensated_sum`は和が非有限のとき補正項を足さない（`∞-∞=NaN`を持ち込まない）。
- **BFGS**: 組み込みBFGSの初期逆Hessianは単位行列（スケール`O(1)`）固定で、尤度Hessianの
  スケール（`O(n)`、観測数`n`個のスコアの和）との乖離が`n`が大きいほど開き、line searchが
  1反復あたり多数の関数評価を消費する（実測: n=1,000,000でnewton 0.65s・組み込みbfgs
  11.21s）。Nocedal & Wright 6.1節のself-scaling初期化・line searchの初期ステップ幅の反復間
  調整を行うための制御点（`linesearch`フィールド等）が組み込みBFGSに公開されていないため
  自前実装した。1回目の反復専用のline search初期ステップ幅を`min(1,1/‖g₀‖)`に調整し、
  2回目以降は標準の`alpha=1.0`に戻す。secant条件`yᵀs>0`を満たさない場合はrank-2更新を
  スキップする（閾値は絶対値`f64::EPSILON`固定、相対閾値は実測で反復回数・実行時間が
  かえって悪化したため不採用。secant条件は行列の特異性判定ではなく、BFGS更新の正定値性を保つ
  降下方向チェックで、`.claude/rules/rust-style.md`「線形代数」の相対閾値の方針とは性質が違う）。
  `terminate()`は勾配ノルム基準に加え、組み込みBFGSと同じコスト変化の判定
  （`|prev_cost-cost|<f64::EPSILON`）を持つ。near-separation等の退化した尤度面では、コストが
  動かなくなっても勾配ノルムが`tol`を下回らないことがあり、この判定を落とすとLogitの分離データ・
  Tobitの非classicalの`bfgs`/`lbfgs`のテストが`NonConvergence`になる。
  **初期逆Hessian**: warm start点（Logit/Probit）で`H`を1回評価し、正定値なら`H⁻¹`を
  初期逆Hessianにする（このとき1回目のself-scalingは行わず、初期ステップ幅も`1.0`）。
  上の`min(1,1/‖g₀‖)`は1回目のステップ長を初期点によらず`‖s₀‖=1`にするため、最適点に近い
  warm startでは過大になり、最初のsecantペアが遠い領域の曲率を拾って反復が増える
  （実測: Logit n=100,000で8→13反復、line searchの評価回数は変わらない）。`H⁻¹`の初期化で
  同条件が13→6反復になる。`H`が正定値でない場合（Tobit等、尤度が大域凹でない手法）は
  `H⁻¹`が降下方向を作らないため、従来の単位行列＋self-scalingに戻す。nullモデルの
  `w·X'X`で`H`を代用する案は、Hessian評価が不要になる反面、反復数が改善せず不採用
  （Logit n=1,000,000では悪化）。他の不採用案: 初期ステップ幅を`c/‖g₀‖`の`c`で調整する
  （ケースごとに最良の`c`が違い、反復数が`c`に対して非単調）、`bfgs`のときだけゼロ初期値に戻す
  （改善幅が劣り、solver共通の初期値からも外れる）。
- **L-BFGS**: 同じ理由（`s`/`y`履歴・初期`γ`を注入する公開APIが無い）で自前実装
  （`two_loop_recursion`、Nocedal & Wright Algorithm 7.4）。two-loop recursionの初期行列は、
  warm start点の厳密Hessianが正定値ならその逆行列`H₀⁻¹`を直近のペアで`sᵀy/(yᵀH₀⁻¹y)`倍に
  再スケールしたもの、正定値でなければ従来の`γI`（`FaerBfgs::init`と同じ判定）。`γI`は曲率の
  スケールしか表せず、回帰変数間の相関による悪条件（centeringでは直らない。等相関`ρ=0.9`・`k=20`で
  条件数約235）で`lbfgs`が44反復かかり既定の`max_iter=35`を超えた（`newton`3・`bfgs`4反復）。
  `H₀⁻¹`を再スケールせず使うと、warm start点と収束点でHessianが大きく違うデータ
  （Logit `near_separation`・Tobit `heavy_censoring`）で`γI`より悪化するため再スケールする
  （17→28・12→20反復。再スケールで17・14）。履歴長を20に伸ばすだけでは足りない（35反復超が
  3件残る）。コストは初期点のHessian評価1回（`O(nk²)`）と逆行列（`inverse_if_positive_definite`、
  列ピボットQR 1回で`O(k³)`）に加え、`h0`が`k×k`の密行列なのでtwo-loopの初期行列の適用が
  反復あたり`O(k²)`（`γI`の`O(mk)`から増える）。`k`が数百以上では行列を持たないという
  L-BFGSの利点が薄れる。組み込みLBFGSを置き換えた理由はもう1つあり、組み込みの`next_iter`は
  line searchの`Err`を`?`で伝播せず`TerminationReason::SolverExit`として`Ok`に握りつぶしていた。
  1回目のline search初期ステップ幅`min(1,1/‖g₀‖)`を`n_obs`で正規化する案
  （`min(1,n_obs/‖g₀‖)`）は、Tobitの退化ケース（`n=41`、`tobit/fit/tests/proptests.rs`の
  `fit_lbfgs_converges_for_a_previously_stalling_case`）が`LINE_SEARCH_MAX_ITERS`超過で失敗する
  ため不採用（大標本の`lbfgs`の遅さの主因は初期ステップではなく、1.3節の収束点近傍の
  line searchの停滞だった）。line search内側`Executor`に
  明示的な`max_iters`（`LINE_SEARCH_MAX_ITERS=100`）を設定し、到達時は`MleError::LineSearchFailed`
  （`code`は`LINE_SEARCH_FAILED`、`ComputationError`）として明示的にエラー化する（`FaerBfgs`には無い追加ガード）。`two_loop_recursion`の
  逆向きループには`yᵀs<=f64::EPSILON`のペアをゼロ除算回避のため無視するガードを持つが、
  secant条件によるhistory admissionガード自体は**不採用**（履歴凍結による収束の悪化を実測で
  確認したため。`MoreThuenteLineSearch`のstrong Wolfe条件により受理されたペアは理論上
  `yᵀs>0`を自然に満たす）。
- **line searchの評価回数バジェット**: `MoreThuenteLineSearch`は内側`Executor`に反復上限
  （既定`u64::MAX`）・ステップ幅上限（既定`f64::INFINITY`）が無いため、退化した入力で理論上
  終了しないケースがある。`run_solver`は`problem`を`BudgetedProblem`でラップし、目的関数・
  勾配の評価回数に総枠`(max_iter + 1) * 2000`を設ける。枠を使い切ると
  `MleError::EvaluationBudgetExceeded`。

**収束点のHessian評価**: `solver`の3分岐で`Executor::run()`実行後、最終パラメータで
Hessianを1回評価し直す（Newtonの最後のイテレーションで計算済みのものを使い回さない。
3手法で同じコードパスにできるため）。BFGS/L-BFGSの内部近似逆Hessianは使い回さず、
`cov_type="classical"`（観測情報行列）には常に解析的Hessianを使う。

**`Hessian`トレイトの符号規約**: `CostFunction`/`Gradient`と同じ符号（負の対数尤度の
Hessian）に統一する。`run_solver`内で`model.hessian(&params)`を呼んだ直後に1回だけ符号
反転し、以降（`SolverOutput.hessian`、`cov_type`共通行列演算）は対数尤度そのものの
Hessianとして扱う（`Σ_classical = -H⁻¹`が成り立つ前提と一致させる）。各モデルの`fit()`
実装は符号変換を意識しなくてよい。

### 1.3 収束判定

**Options**:

| フィールド | 型 | デフォルト | 説明 |
|---|---|---|---|
| `max_iter` | `int` | `35` | 最大反復回数。`solver`に関わらず単一の値（statsmodelsもdiscreteモデルで`method`に依らず`maxiter=35`を一律適用） |
| `tol` | `float \| None` | `None` | 勾配ノルム収束判定の閾値。`None`時は`solver`により既定値が異なる（下記） |
| `raise_on_non_convergence` | `bool` | `True` | `True`なら`max_iter`到達時に`ComputationError`。`False`なら最終反復時点のパラメータを`converged=False`として返す |

**Return**: `converged: bool` / `n_iter: int`。

statsmodels（`ConvergenceWarning`を出しつつ結果は必ず返す＝常に寛容）とは異なり、本
プロジェクトは**デフォルトで厳格（例外を投げる）**とする。未収束の結果をそれと知らず
使ってしまうリスクを避けるため。

**停止点から最尤解までの距離の判定（全手法）**: ソルバーの停止基準を満たした点で、Newton減少量
`d = √(gᵀ(-H)⁻¹g)`（`g`はスコア、`H`は対数尤度のHessian。単位は古典的な標準誤差で、2次近似の
範囲では全係数のずれを上から抑える）が`0.01`（`MAX_DISTANCE_TO_MAXIMUM`）を超えれば収束にしない
（`OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`、`raise_on_non_convergence=False`なら`converged=false`）。

- **距離を推定できない点は特異行列のエラー（`MATRIX_NEAR_SINGULAR`）にする**: `-H`が正定値でない点と、
  `d`が上限を超えていて`H`が数値的に特異な点（共分散の計算と同じ固有値の判定）。後者は尤度がある
  方向にほぼ平らな点（順序モデルの閾値等）で、`d`の値に意味が無く、`tol`を締めても直らない。距離の
  エラーにすると`hint`が効かない。`d`が上限内の点は特異性を判定せず、共分散の段に任せる（今まで
  推定できていた入力を変えないため）。Heckman（mle）は正定値でない点を先に`NOT_CONVERGED`にする
  （同時尤度は鞍点を持つ。`heckman-spec.md`5章）。

- **理由**: 勾配ノルムの閾値は、観測数と曲率で意味が変わる。緩い`tol`では係数が標準誤差の何百倍も
  離れた点が`converged=True`になり、`bfgs`/`lbfgs`（観測あたりの勾配）は同じ`tol`でも`n`が大きいほど
  悪化する（ほぼ`√n`に比例）。`d`は標準誤差の単位なので、閾値の意味は`n`・`solver`によらず、値は
  パラメータの線形変換で変わらない（同じパラメータ点の`d`の値はほぼ`√n`で増える）。
- **`tol`の上限は設けない**: 固定の上限は小標本に厳しすぎ、大標本ほど保証が弱くなる。意図的な
  早期停止は`raise_on_non_convergence=False`で受け取れる。
- **閾値の根拠**: 非線形系と横断テストの全停止点を記録して、分離に関係しない正常な収束の最大は約
  `1e-3`（小標本・平らな尤度の閾値）、緩い`tol`で問題になる停止点は`0.2`以上。`0.003`以下では
  正常な収束との余裕が小さい。
- **分離検出の後で判定する**（`SolverOutput::require_near_maximum`）: 分離データは勾配が小さくなっても
  `d`が小さくならず（実測で最大`0.019`）、先に判定すると分離のエラーが置き換わる。
- `converged`の意味が変わるので、`cov_params_rank_deficient`のスコア総和の判定もこれに依る。閾値内の
  停止点でもスコアの総和は厳密には0でないので、クラスター共分散のランクの症状は残りうる。

**判定基準・既定値は`solver`により異なる**:

- **`newton`**: 総和勾配に対する絶対閾値`‖∇ℓ(θ)‖ < tol`。既定`tol=1e-6`。2次収束のため
  観測数`n`が増えても追加反復はごく僅かで済む。
- **`bfgs`/`lbfgs`**: 観測数`n`で正規化した「観測あたり平均勾配」基準
  `‖∇ℓ(θ)‖ / n < tol`。既定`tol=1e-8`（実装上は`run_solver`が`tol * n_obs`を実効的な
  絶対閾値として渡す）。超1次収束のため、正規化しないと`n`が大きいほど同じ絶対閾値を
  満たすのに必要な反復・関数評価が増える（statsmodelsが対数尤度とスコアを
  `n`で割ってからscipyの`bfgs`/`l-bfgs`に渡す設計に倣った）。
- **共有の単一既定値は採れない**: `newton`の既定を`1e-8`に締めると大標本で無視できない
  速度低下（実測n=1,000,000で0.98s→3.15s）が生じ、`bfgs`/`lbfgs`の既定を`1e-6`に緩めると
  `n=500`の精度検証テストを壊す。`newton`にも正規化を適用する案は、`near_separation`・
  `heavy_censoring`等の境界シナリオで`RTOL=1e-8`精度検証テストが28件失敗したため不採用
  （`newton`は2次収束による高精度前提でテストが組まれているため、正規化で実効閾値が
  `n`倍緩むと精度マージンを食いつぶす）。
- **既定値の解決は構築時の1回だけ（既知の限界）**: `LogitOptions`等の`tol`・`solver`は構築後も
  可変だが、`tol=None`のsolver別の既定値はコンストラクタで1回だけ解決される。構築後に`solver`
  だけ変えても`tol`は再解決されない（`solver="newton"`で構築して`opts.solver="bfgs"`とすると
  `tol=1e-6`のままで、`bfgs`の既定より100倍緩い）。`tol`のdocstringに明記し、setterでの
  自動再解決はしない。
- **大標本Newtonの副次収束判定**: `tol`は総和勾配に対する絶対閾値でスケールしないため、
  勾配の評価誤差の床が`tol`を上回るほど大きな標本では、勾配ノルム基準が発火しないことが
  ありうる。コスト比較でステップの良否を判定できなかった場合（LMラダーが全失敗し`λ=0`の
  Hessianが可逆＝`RegularizedStep::NoProgress`、または予測減少量がコストの分解能以下で比較を
  省いた＝`BelowCostResolution`、1.2節）、生のNewtonステップ後の勾配で判定する。
  (1) 勾配の停滞（前反復比`≥0.9`）・(2) 収束目標近傍（`<1e4・tol`）・(3) コストHessianの
  正定値性（鞍点除外）の3条件が揃えば、現在点にとどまって収束扱いにする（`stalled_at_optimum`）。
  揃わなければ生のステップを適用して反復を続ける（収束点近傍の通常のケースは、生のステップで
  勾配が桁で減り、次の`terminate`で勾配基準により収束する）。
  **実データではこの停滞収束は現状安全網**: 導入時にTobit `n=1,000,000`で「勾配の床≈`36·tol`」と
  記録していた張り付きは、コストの素朴な逐次和の丸め誤差で生のステップが棄却され、LMラダーが
  ノイズで受理した不完全なステップの結果で、真の勾配の床ではなかった（生のステップを適用すれば
  勾配は`≈2e-10`まで下がる）。補償和と`BelowCostResolution`の導入後は、Probit/Tobit
  `n=1,000,000`とも生のステップで勾配基準に到達する。
- **`bfgs`/`lbfgs`の副次収束判定（line searchの停滞）**: 収束点近傍では1ステップあたりの
  コスト減少量（`≈‖g‖²/2H`）がコスト（`n`個の対数尤度の和）の丸め誤差と同程度まで小さくなり、
  line searchが十分減少条件を正しく判定できなくなる。到達可能な勾配ノルムの下限（`√(2Hδ)`、
  `H`・丸め誤差`δ`とも`O(n)`）は正規化後の実効閾値`tol·n`とほぼ同じ大きさのため、勾配ノルム
  基準に届くかはデータ次第になる（この状況の実測はコストを素朴な逐次和で計算していた時点の
  もので`δ`はULPの約100倍あった。現在は補償和で`δ`が約1 ULPまで下がり、Probit
  `n=1,000,000`のbfgsは約2.1秒→約1.6秒、lbfgsは約1.8秒→約1.2秒に短縮した）。argminの`MoreThuenteLineSearch`は異常終了（区間幅の下限
  到達・丸め誤差で進めない等）も正常終了と区別せず返すため、次の2つで停滞を検出し、勾配ノルムが
  収束目標の近傍（`<1e2·tol·n`、`QUASI_NEWTON_STALL_GRAD_FACTOR`）にある場合に限り収束扱いに
  する（`stalled_at_optimum`。scipyの`fmin_bfgs`がline search失敗を「precision loss」として
  打ち切るのと同じ発想）:
  1. line searchが受理したステップがstrong Wolfe条件（`c1=1e-4`・`c2=0.9`）を実際に満たすかを
     再判定し、満たさなければ停滞とみなす（`line_search_step_satisfies_wolfe`）。
  2. 収束目標の近傍ではline searchの反復上限を`10`に絞り（`NEAR_TARGET_LINE_SEARCH_MAX_ITERS`）、
     上限到達は打ち切り時点の試行点を採用せず直前の反復点で停滞とみなす。区間幅が`xtol`まで
     縮むまで諦めない失敗したline searchは、1回で約90回（cost＋勾配）の評価を消費していたため。

  近傍以外での一時的なline search失敗は従来どおり反復を継続する。**窓（`1e2·tol·n`）は`tol`に
  比例する**一方、根拠となる丸め誤差の床（`≈1e-8·n`程度）は`tol`に依存しない。既定`tol=1e-8`では
  両者が一致するが、`tol`を大きくすると窓も広がり床に届く前の正常なline searchでも上限到達で
  打ち切られうる。逆に`tol`を小さくすると停滞検出が効かず従来の遅さに戻る。コードは変えず、
  公開の`tol`のdocstringにこの挙動を明記する方針とした（ユーザー判断）。Probit
  （`generate_binary_choice_dataset("baseline", link="probit", k=5, seed=42)`）の実測で、
  `n=1,000,000`はbfgs 43秒→約2秒・lbfgs 47秒→約2秒、`n=100,000`のlbfgsは3.0秒→約0.18秒に
  短縮し、statsmodelsの同solverと同程度になった。line searchの前に予測減少量`-gᵀd`を
  コストの丸め誤差の水準と比べて打ち切る案も試したが、近似Hessianが粗い局面で`gᵀd`が
  達成可能な減少量を過小評価して早く止まり、Tobitの`bfgs`参照比較テストが精度不足で
  失敗したため不採用とした（`K=10`でも許容`3.8e-8`に対し差`8e-8`）。他の不採用案: 既定`tol`を
  `1e-7`に緩める（速くなるが根本対処でない）、scipyの`factr`相当の相対コスト変化の判定
  （`|Δf|≤1e7·ε·|f|`。速くなるがパラメータの精度が相対`1e-5`〜`1e-4`まで緩む。なお初回反復は
  `prev_cost=+∞`で右辺も`∞`になり1反復で止まるので、入れるなら`is_finite`のガードが要る）。
  近傍の反復上限は`5`と`10`で精度・テスト結果に差が無く、安全側の`10`にした。Wolfe再判定だけでは
  失敗するline search 1回分（約90評価）が残るので、反復上限の絞り込みと組み合わせる。

- **`bfgs`/`lbfgs`の返却点**: 既定の`tol`では上の停滞検出は発火せず、勾配基準`‖g‖<tol·n`で止まる。
  `newton`・参照実装との差は、停止点の`|H⁻¹g|`そのものである（Tobitの`moderate_censoring`・`mroz`で、
  `|H⁻¹g|`と`newton`解との差が3桁一致。係数の最大相対差は`1.4e-8`〜`2.3e-8`）。`tol`を締めると
  `|Δcost|<ε`の副次判定（コストが丸めで厳密に同値）で止まる。勾配の床ではなく、この判定を外すと
  勾配は`4e-12`まで下がる。argminの`best_param`はコストが厳密に下がったときだけ更新されるため、
  勾配が下がっても返却点が動かなかった。`extract_outcome`は`bfgs`/`lbfgs`のとき、最終反復点の
  コストが最良点と`10·ε·|cost|`以内なら最終反復点を返す（`newton`は対象外）。既定`tol`の出力は
  変わらず、`tol`を締めたときだけ縮む（`moderate_censoring`の係数で`1.44e-8→2.7e-9`・
  `2.32e-8→6.1e-10`）。差を縮める次の3案は見送った（実測は`tol`・Newton修正・判定撤去の各変種を
  Tobit・Logit・Probitで比べた結果）:
  - **収束後の最終Newtonステップ**（正確なHessianで1歩進める）: newtonとの差は`1e-14`前後まで
    縮み全テストも通るが、参照実装（下の実測）は準ニュートン法の結果に最終Newtonステップを
    足しておらず、準ニュートン法に別の手法を混ぜることになり`tol`の意味も曖昧になる。Hessian評価
    1回分で時間の中央値が+8〜14%。
  - **既定`tol`の引き下げ（`1e-8→1e-10`）**: 反復+0〜2・時間+5%と安価だが、`lbfgs`が停滞検出で
    止まるケース（`mroz`・`many_regressors`）には効かず、近共線Tobitの不変性テストの余裕が約13倍→
    約1.06倍に縮み、Logit/Probitの既定にも及ぶ。`1e-10`より小さくしても`|Δcost|<ε`が先に止める。
  - **`|Δcost|<ε`の判定の撤去**: 勾配は`4e-12`まで下がり、残る差はnewton自身の残差（`2.3e-10`）に
    一致するが、反復が増え（各変種の比較で+30〜100%。Tobitの`moderate_censoring`で12→20・10→28、
    `mroz`で16→42・10→32（bfgs・lbfgsの順））、`bfgs`は`k>=20`で`max_iter=35`以内に収束しない。

  参照実装の準ニュートン法もnewtonとの差は同程度以上（下の実測）なので、差そのものは欠陥ではなく、
  公開ドキュメントに「約`2e-7`で一致、最も近い一致が要るならnewton」と明記して扱う。

- **参照実装の準ニュートン法と、そのnewtonの差（実測。公開ドキュメントには載せない）**: 利用者にとって重要なのは本実装の`bfgs`/`lbfgs`が`newton`と一致する度合い（公開ページに記載）と、他パッケージの同名solverとの一致（`docs/guide/verification.md`のstatsmodels`bfgs`/`lbfgs`との比較）で、他パッケージの準ニュートン法と`newton`の差は判断に影響しないため載せない。ただし最終Newtonステップや既定`tol`の引き下げを検討するときの根拠になるので、ここに残す。同じデータ（合成データ`baseline`・`moderate_censoring`と`mroz`）で測った、各実装の自身のNewton（Tobitは`survreg`）に対するパラメータの最大相対差:
  - 本実装`bfgs`/`lbfgs`（既定`tol`）: `2e-7`以下。
  - statsmodels 0.15.0（Logit/Probit）: `bfgs`の既定（`gtol=1e-5`、観測あたり勾配の最大ノルム）で`2e-5`〜`4e-4`、`lbfgs`の既定で`1e-6`〜`3e-4`。`bfgs`を`gtol=1e-10`に締めても`1e-9`〜`5e-8`で止まり、`lbfgs`を最大限に締めると`5e-11`〜`2e-9`。`mroz`（Logit）の`lbfgs`は既定・締めた設定とも収束しない。
  - R `censReg` 0.5.40（Tobit）: `BFGS`の既定で`1e-5`〜`2e-5`（締めて`4e-9`〜`3e-8`）、`BHHH`の既定で`1e-7`〜`8e-4`、`NR`は`1e-14`前後。`mroz`（生スケール`hours`）の`BFGS`は既定・締めた設定とも収束しない。
  - 最終Newtonステップは行っていない: statsmodelsは`base/model.py`でscipyの`xopt`をそのまま推定値にし、正確なHessianは共分散にだけ使う。R `maxLik`は`optim`の結果をそのまま推定値にし、収束点の勾配とHessianは報告用に計算するだけ。
  - 測定の限界: 単一seed（42）、Tobitは左打ち切りのみ、他パッケージの設定は文書化された既定と締めた設定の2通りで調整していない。

**スケール依存への対処（標準化）**: 説明変数のスケールが異なると勾配の絶対閾値の妥当性が
崩れるため、`nonlinear/common/standardize.rs`の`standardize_columns`/`destandardize_params`で
標準化空間で最適化する。**切片ありのときは「平均0・分散1」（`x_std = (x-x̄)/std`）、
切片なしのときは「分散1のみ」（`x_std = x/std`）**。切片列と標準偏差が0の列（定数列）は
無変換。

- **切片ありで平均も引く理由**: 平均を引かないと、平均が標準偏差に比べて大きい列が切片列と
  ほぼ共線になり、標準化後のHessianが悪条件になる（Wooldridge appleで条件数約7,300、平均を
  引くと約14）。悪条件のまま`bfgs`/`lbfgs`に渡すと反復数が桁違いに増える（appleの`lbfgs`が
  Logit 95・Probit 96反復、平均を引くと19・14反復。mrozも93・73反復が22・17反復）。
  ソルバーごとの補正（初期逆Hessian等）で補うのではなく、パラメータ化の側を直す方針。
- **切片なしでは平均を引かない理由**: 平均を引く操作は切片が「平均分のズレ」を吸収する前提で
  成立する再パラメータ化のため、吸収先の切片が無いと逆変換の数式が壊れる。切片なしでは
  切片列との共線性という上の原因自体が無い。
- 逆変換: 傾き`θⱼ=θ̃ⱼ/stdⱼ`、切片（切片ありのみ）`θ₀=θ̃₀-Σ_{j≥1}x̄ⱼθⱼ`。共分散は
  `Σ_orig = J Σ_std Jᵀ`（`J`は`θ_orig=Jθ_std`の線形変換の行列。`diag(1/std)`に、切片の行の
  傾き成分`-x̄ₘ/stdₘ`が加わる）。OPG・サンドイッチ・クラスターでも、`H⁻¹`と
  スコア`s_std=Jᵀs_orig`が同じ連鎖律に従うため同じ式で戻せる。
- 分離検出（`separation/`）の行も、この標準化と同じ座標（切片ありでは平均も引く）で作る
  （理由は[`logit-spec.md`](./logit-spec.md)3.2節「分離検出の行は切片ありで平均を引く」）。
- Tobitは`x`側をこの`ColumnScale`に委ね、`TobitScaling`が`y`のスケーリングと`logσ`の扱いを
  加える（`tobit-spec.md`3.2節）。

### 1.4 設計行列のランクチェック・初期値

**多重共線性の検出は`fit()`冒頭の列ピボットQRランクチェックに一本化**: `solver`に関わらず、
`run_solver`を呼ぶ前に`nonlinear::common::ols_based_initial_params(x_std)`を必ず通し、
ランク落ちを`MleError::SingularDesignMatrix`（`ComputationError`）で弾く。旧来のゼロベクトル
初期値では検出経路が`solver`ごとに分かれ（newtonは`newton_step`内QR、bfgs/lbfgsは収束後の
`observed_information_cov_params`）、bfgs/lbfgsのみ検出漏れする構造的リスクがあった。

Logit/Probitはこの列ピボットQR解（標準化空間のLPM最小二乗解）を、nullモデル
`p≡p̄`起点のIRLS 1反復目に相当するスケール補正を施した値で初期値（warm start）にも使う
（`ols_based_initial_params`）。Tobitは標準化した設計行列の直交座標でOLSを解き（`DesignCoordinates`）、その解を
`β`初期値に、残差を`σ`初期値にする。`start_params`（ユーザー指定初期値）は現状未対応。

### 1.5 fit中のメモリ（ピークRSS）

設計行列（`n×k`）の複製を、最適化に使い続ける行列と同時に生かさない。効果はPythonから
`resource.getrusage`で測るピークRSSで確かめる（列を早く解放しても、glibcの動的なmmap閾値のため
8MB級の解放ではRSSが下がらない。ライブヒープの見積り（`engine/examples/memory_probe.rs`）は
RSSの代わりにならない）。以下はn=100万・k=5＋定数でのピークRSSの増分。

- **Logit/Probitの初期値**: `ols_based_initial_params`は標準化した設計行列を受け取り、複製せずに
  その場で列ピボットQR分解する（`linear_algebra::col_piv_qr_in_place_lstsq`。判定は
  `checked_col_piv_qr`と共有で受け入れ範囲は同じ）。呼び出し側は壊れた`x_std`をQRの後に元の`x`
  から標準化し直す（`O(nk)`）。classicalが187→141MB。hc0・クラスター・OPGはスコア行列（`n×k`）の
  段階がピークなので変わらない。
- **スコアを使う`cov_type`**: 収束点のスコア評価には`run_solver_keeping_problem`が返す問題を使い、
  最適化の前に`problem`（標準化した設計行列を含む）を複製しない。hc0のLogit/Probitが202→187MB。
  スコア行列そのものはサンドイッチに要るので残る（hc0・クラスター・OPGのピークの下限）。
- **スコアは`n×k`の行列にせず行ブロックで供給する（`ScoreRows`）**: Logit・Probit・Tobitの`fit()`は、収束点の問題（標準化した設計行列）を共分散を求めるまで持ち、スコアは`ScoreRows::fill_rows`で行ブロック（約1MB分の行数）ずつ作る。OPG・サンドイッチは行ブロックごとの`S_b'S_b`の和、クラスターは`cluster_meat`の足し込みと同じ順序で行ブロックを読む（クラスターはビット単位で同じ、OPG・サンドイッチは和の順序が変わるので丸め誤差の範囲で一致）。行列で持つ呼び出し（順序モデル・テスト）は`Mat<f64>`が`ScoreRows`を実装していて、従来と同じ行列積になる。classicalはスコアを使わないので、問題を早く手放す。ベンチマーク（`performance/compare_*.py`、n=100万・k=5、engine単独）のピークRSSは、Logitでhc0・OPGが約484→約410〜440MB、クラスターが約506→約460MB、Probitでhc0が約460→約410〜435MB、クラスターが約505→約460MBになった。Tobitは変動（classicalでも±25MB）に埋もれて効果を確認できなかった。時間は変わらない。共有の`hc_meat`（行スケールをかけた`n×k`のコピー）を同じ方法で行ブロックにしても、OLS・FE・IVのピークRSSは変わらなかった（ピークは別の箇所）ので、行列積のままにしている。
- **Tobitの直交座標**: `DesignCoordinates::new`は`OrthonormalDesign::new_checked_owned`で、標準化
  した`x_std`を消費してその場で分解する（`new_checked`は`x_std`・QRの格納・`Q`の`3·n·k`を同時に
  持つ）。classicalが234→188MB、hc0が234→203MB。

## 2. エラー型（`MleError`、共有）

Logit/Probit/Tobit共有の1つのエラー型を`engine/src/nonlinear/common/error.rs`に定義する
（OLSの「1手法1エラー型」パターンを横展開せず共有型にする。`raise_on_non_convergence`
未収束・観測数不足・`confidence_level`範囲外等、3手法でほぼ共通のバリアントが多いため）。
Tobit固有のバリアント（打ち切り境界の検証等）も同じ`MleError`にバリアントとして追加する
（型を分けない）。

| バリアント | `code`（Python例外） | 由来 |
|---|---|---|
| `Common(CommonError)` | `CommonError`のバリアントごとの`code`（`ols-spec.md`3.6節の対応表と同じ。`NearSingularMatrix`は`MATRIX_NEAR_SINGULAR`の`ComputationError`、`INSUFFICIENT_OBSERVATIONS`等は`ValidationError`、到達不能な状態は`INTERNAL_ERROR`の`ComputationError`） | 系統横断で重複するバリアントは`CommonError`（`engine::shared::error`）に切り出し、`MleError`は`#[error(transparent)] Common(#[from] CommonError)`で包む |
| `InvalidMaxIter` | `MAX_ITER_OUT_OF_RANGE`（`ValidationError`） | `max_iter`が範囲外 |
| `InvalidTol` | `TOLERANCE_NOT_POSITIVE_FINITE`（`ValidationError`） | `tol`が0以下・NaN・無限大 |
| `NonConvergence { n_iter }` | `NOT_CONVERGED`（`ComputationError`） | `raise_on_non_convergence=true`かつ`max_iter`到達 |
| `StoppedShortOfMaximum { n_iter, distance }` | `OPTIMIZER_STOPPED_SHORT_OF_MAXIMUM`（`ComputationError`） | `raise_on_non_convergence=true`で、停止基準は満たしたが最尤解から遠い（1.3節）。`max_iter`を増やしても直らないので`NOT_CONVERGED`と分ける |
| `SingularDesignMatrix` | `DESIGN_MATRIX_SINGULAR`（`ComputationError`） | 最適化前の列ピボットQRランクチェックでのランク落ち（1.4節） |
| `SingularHessian` | `MATRIX_NEAR_SINGULAR`（`matrix=HESSIAN`、`ComputationError`） | 収束点のHessianが特異で観測情報行列の逆行列が計算できない |
| `SingularOpgMatrix` | `MATRIX_NEAR_SINGULAR`（`matrix=OPG`、`ComputationError`） | OPG行列（`Σsᵢsᵢ'`、`cov_type="opg"`）が特異。`SingularHessian`と原因が異なるため別バリアントに分離 |
| `SeparationDetected` | `SEPARATION_DETECTED`（`ComputationError`） | 完全分離・準完全分離（有限のMLEが存在しない）を収束後に線形計画で厳密に検出（Logit/Probitと順序モデル。`engine/src/nonlinear/separation.rs`・`separation/lp.rs`、`logit-spec.md`3.2節・11.5節） |
| `SeparationCheckFailed { detail }` | `SEPARATION_CHECK_FAILED`（`ComputationError`） | 分離が無いことを線形計画が数値的に完了せず確認できなかった（`raise_on_non_convergence=true`のとき） |
| `EvaluationBudgetExceeded { budget }`・`LineSearchFailed { max_iters }` | `LINE_SEARCH_FAILED`（`ComputationError`） | line searchの評価回数バジェット超過（1.2節）・line searchの反復上限到達（`lbfgs`） |
| `UncensoredIntervalTooNarrow { lower, upper, sigma }`（Tobit専用） | `UNCENSORED_INTERVAL_TOO_NARROW`（`ComputationError`） | `expected_uncensored`の非打ち切り区間が`σ̂`の1%未満（`tobit-spec.md`3.5節） |
| `CensoringBoundsMissing`・`CensoringBoundsNotOrdered`・`CensoringBoundNotFinite`（Tobit専用） | `CENSORING_BOUNDS_MISSING`・`CENSORING_BOUNDS_NOT_ORDERED`・`CENSORING_BOUND_NOT_FINITE`（`ValidationError`） | 境界が両方`None`・下限≧上限・NaN/無限大 |
| `InvalidBinaryY { column, row, value }`（Logit/Probit専用） | `OUTCOME_NOT_BINARY`（`ValidationError`） | `y`が`{0.0, 1.0}`以外 |
| `OutcomeNotInteger`・`OutcomeCategoryCountOutOfRange`・`OutcomeCategoriesNotConsecutive`・`CutpointNameCollision`・`RegressorConstantWithCutpoints`（順序モデル） | `OUTCOME_NOT_INTEGER`・`OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`・`OUTCOME_CATEGORIES_NOT_CONSECUTIVE`・`CUTPOINT_NAME_COLLISION`・`REGRESSOR_CONSTANT_WITH_CUTPOINTS`（`ValidationError`） | 順序の`y`の形・閾値の名前との衝突・定数列（11.2節） |
| `YOutOfCensoringBounds { column, row, value, lower, upper }`（Tobit専用） | `OUTCOME_OUTSIDE_CENSORING_BOUNDS`（`ValidationError`） | `y`が打ち切り境界の外 |
| `NoUncensoredObservations { lower, upper }`（Tobit専用） | `NO_UNCENSORED_OBSERVATIONS`（`ValidationError`） | 境界の内側に観測が1件も無い |
| `InvalidSelectionIndicator { column, row, value }`（Heckman専用） | `OUTCOME_NOT_BINARY`（`argument="selected"`、`ValidationError`） | `selected`が`{0.0, 1.0}`以外 |
| `SelectionIndicatorConstant { column }`・`ExclusionRestrictionMissing`（Heckman専用） | `SELECTION_INDICATOR_CONSTANT`・`EXCLUSION_RESTRICTION_MISSING`（`ValidationError`） | `selected`が全行で同じ値・`x_select`の全ての列が`x`にもある |
| `InStage { stage, source }`（Heckman専用） | 原因の`code`に`stage`（`SELECTION_EQUATION`・`OUTCOME_EQUATION`）を足す | 2本の式のどちらで起きたか。`stage`を付けられない`code`は包まない |

各バリアントは`ErrorInfo::report()`で`code`・`params`に変換され、`engine_pybind`側の
`mle_error_to_pyerr`（`to_pyerr`を呼ぶだけの1行）が`ValidationError`/`ComputationError`にする。
`code`ごとの文面・`params`は`docs/guide/error-codes.md`（カタログから生成）を参照。

## 3. `cov_type`共通行列演算

`s_i`を観測`i`のスコアベクトル（対数尤度の1階微分）、`H`を収束点で評価した対数尤度の
Hessianとする。いずれも標準化空間で`Σ_std`を計算した後、`destandardize_cov_params`
（`Σ_orig = D⁻¹Σ_stdD⁻¹`、`D=diag(stds)`）で元のスケールに戻す。

| `cov_type` | 式 |
|---|---|
| `classical`（既定） | 観測情報行列 `Σ = -H⁻¹` |
| `opg` | outer product of gradients `Σ = (Σᵢ sᵢsᵢ')⁻¹`（BHHH） |
| `hc0` | サンドイッチ型 `Σ = H⁻¹(Σᵢ sᵢsᵢ')H⁻¹`（misspecification-robust） |
| `hc1` | `hc0`に小標本補正`n/(n-k)`を乗じる |
| `cluster` | `Σ = correction・H⁻¹(Σ_g S_gS_g')H⁻¹`、`S_g = Σ_{i∈g} sᵢ`（OLSの`shared::covariance::cluster_cov_params`と`cluster_meat`・`cluster_correction`・`sandwich`を共有） |

- HC2/HC3は対象外（レバレッジ・hat行列に依存した補正で線形回帰特有の概念のため）。HACも
  対象外（時系列拡張として保留）。
- **符号反転を1回の計算に集約**: `neg_hessian_inverse(H) = (-H)⁻¹`をCholesky分解で1回だけ
  計算し、`observed_information_cov_params`（`Σ=-H⁻¹`）・`sandwich_cov_params`・
  `cluster_cov_params`で同じ戻り値を再利用する（`-H⁻¹=(-H)⁻¹`、`H⁻¹ΨH⁻¹=(-H)⁻¹Ψ(-H)⁻¹`が
  成り立つため追加の符号反転が不要）。
- **クラスターの小標本補正**はOLSと同じ規約（`correction = G/(G-1) * (n-1)/(n-k)`を常に
  適用、無効化オプションなし）を踏襲する。
- **OLSとの相違点（自由度切り替え不要）**: 非線形モデルはz検定（自由度という概念がない）
  のため、OLSの`cov_type=Cluster`時の自由度切り替え（`n-k`→`G-1`）に相当する処理が不要。
  分散共分散行列のスケーリング（`correction`）だけ気にすればよい。
- **クラスター数`G`は傾き係数の数`q`（`k - k_constant`）より多くなければならない**
  （`G <= q`は`InsufficientClustersForInference`、`ValidationError`）。
  クラスターロバスト共分散`Ŝ`はクラスター寄与スコアの総和がゼロ（MLEの一次条件
  `Σᵢsᵢ=0`）のため`rank(Ŝ) ≤ G-1`で、`G<=q`だと退化する。Logit/Probitは全体検定がLR
  （`q×q`部分行列の反転を要求しない）だが、傾きの共分散が退化した入力は`fit()`冒頭で弾く
  （OLS/WLS/Tobit/IVと横断統一）。`q < G <= p`では全パラメータの`cov_params`はなお特異で、
  これは弾かずに結果の`cov_params_rank_deficient`で知らせる（`inference-conventions.md`7章）。
  少数クラスタ一般の漸近的信頼性（`G=5, q=2`等、計算は通るケース）は別軸で弾かない。
- **クラスターキー未指定・クラスター数不足の検証はこの共通関数のスコープ外**（呼び出し側の
  責務、OLSの`validate_cluster_groups`を共有し`engine::shared::validation::validate_cluster_groups`
  に集約済み）。反復最適化の無駄を避けるため、この検証は全手法`fit()`冒頭・最適化実行前に
  行う（OLS/WLSも閉形式解だが位置を統一）。
- **特異性検出は固有値分解ベースの相対閾値判定を経由する**: 非ピボットCholesky分解の失敗
  だけでは構造的な特異性・悪条件を確実には検出できない（`solver=Bfgs`/`Lbfgs`は
  `newton_step`のピボット付きQRを経由しないため顕在化した）。`ensure_well_conditioned_
  symmetric_matrix`（`engine/src/shared/linear_algebra.rs`、`SelfAdjointEigen`ベース、OLSの
  `wald_f_test`用実装を系統横断で共有）をCholesky分解の前に呼び、エラー時は
  `SingularHessian`/`SingularOpgMatrix`にマップする。

## 4. 検定分布

**標準正規分布（z検定）**を採用する。MLEの漸近理論`θ̂ ~ N(θ, Σ)`に基づき、
`z = θ̂ⱼ / se(θ̂ⱼ)`、p値は標準正規分布の両側確率、信頼区間は標準正規分布の臨界値を使う
（p値の`sf`は`shared::normal::StandardNormal`（`libm::erfc`、相対誤差`1e-14`）、臨界値は`statrs`の`inverse_cdf`。
`statrs`の`Normal::cdf`・`sf`は相対誤差が最大約`1e-10`あるので、`Φ`・`sf`には使わない。臨界値は、
上側確率`α/2`を`inverse_cdf`に渡して符号を反転する（z・tとも。`1-α/2`を作ると`confidence_level`が1に
近いほど桁を失い、`1-2⁻⁵³`では1に丸まって`inf`になる）。密度`φ`は`shared::normal::normal_pdf`）。OLSは「`cov_type`に関わらずt分布で統一」という方針だが、
MLEベースの非線形モデルは漸近理論が正規分布に基づいており、OLSの`n-k`に相当する自然な
自由度が存在しないためt分布統一方針は踏襲しない（statsmodels/R glmともにz検定が標準
であることとも一致）。

## 5. Return共通コア項目

- `params` / `std_errors` / `test_stats` / `p_values` / `conf_lower` / `conf_upper` /
  `param_names` / `dep_var_name`
- `log_likelihood`（llf）/ `log_likelihood_null`（切片のみモデルのllf）
- `lr_statistic` / `lr_p_value`（尤度比検定、カイ二乗分布。OLSのF検定に相当する全体の
  有意性検定）
- `pseudo_r_squared`（McFadden方式）
- `aic` / `bic`
- `n_obs` / `df_model` / `df_resid`
- `converged` / `n_iter`（1.3節）
- `cov_type`（3章）

分散共分散行列は`cov_params`としてPython側に公開する（`ols-spec.md`「結果構造体」参照）。
`predict()`/`pred_table()`/`marginal_effects()`が使う状態（`*Fitted`）は、結果オブジェクトが非公開
フィールド`fitted`として保持する（`fit()`時の計算を再利用し再最適化を避けるため。10章）。`summary()`は
作らない。

**Tobitはこの共通コアから2点を意図的に外す**（詳細は[`tobit-spec.md`](./tobit-spec.md)2章）:
`log_likelihood_null`/`pseudo_r_squared`は実装しない（切片のみTobitに閉形式が無く、
`AER::tobit`自体もpseudo R²を持たない）。`lr_statistic`/`lr_p_value`は`wald_statistic`/
`wald_p_value`に置き換える（`llnull`の再最適化が不要な`summary.tobit`と同じ方式）。LR検定は
将来拡張候補として9章に残す。

## 6. 限界効果・予測確率・的中表（別メソッド方針）

いずれも`fit()`のReturn本体には含めず、**Resultオブジェクトの別メソッド**として提供する。

- `marginal_effects(at="overall" | "mean" | "median", ...)`: 限界効果。既定は`at="overall"`
  （AME、average marginal effects）。標準誤差はデルタ法で計算し、`fit()`時の共分散を
  再利用する（再最適化不要。座標は下の「限界効果は標準化した座標のモデルとして求め」を参照）。Return形式は`params_table`と同じ行指向
  （`param_name`/`effect`/`std_error`/`test_stat`/`p_value`/`conf_lower`/`conf_upper`。`effect`は
  `params_table`の値の列`param`に当たる限界効果の列で、`effect`以外のキーは`params_table`と同名）。「見る/見ない」を切り替える
  フラグは設けない（可変なのは`at`のみ）。
- `marginal_effects_cov(at="overall" | "mean" | "median", ...)`: 限界効果の分散共分散行列（Logit/Probit/Tobit/順序モデル/多項ロジット。
  Tobitは`target`も取る）。`marginal_effects()`の返り値に共分散を足さず別メソッドにしたのは、`list[dict]`
  （`pl.DataFrame`・`json.dumps`にそのまま渡せる公開形）を変えず、共分散が要らない呼び出しに行列の計算を
  課さないため。`fit`の結果が`params`と`cov_params`を別の属性にしているのと同じ分け方。返り値は
  `cov_params`と同じ`dict[str, dict[str, float]]`（`marginal_effects()`の`param_name`の順。切片とTobitの
  `sigma`は除く）。`J Σ Jᵀ`は`marginal_effects_from_jacobian`が標準誤差のために作る`J`から同じ計算で得て、標準誤差は
  その対角の平方根にした（二重に計算しない）。`confidence_level`に依らないので引数に持たない。
  キャッシュはしない（`marginal_effects()`も毎回`w`・`s`を計算し直す。再最適化はしない）。
  順序モデルも同じメソッドを持つ（`target`なし）。行・列は（変数, カテゴリ）の`kK`個で、キーは
  文字列`"name[code]"`（`marginal_effects()`の行の順。`predict()`のキーが`str(code)`なのと同じ文字列系で、
  `cov_params`と同じ`dict[str, dict[str, float]]`としてJSON化できる。カテゴリのコードは整数なので末尾の
  `[..]`で一意に分解できる。タプルのキーは`dict`のJSON化ができず、4段の入れ子は`cov_params`と形が
  違いすぎるため採らない）。カテゴリをまたぐ共分散も含めるので、全カテゴリの`J`の行を集めて`J Σ Jᵀ`を1回で
  作る（カテゴリごとの`k×k`を並べるだけでは足りない）。行列は構造的に特異（変数ごとに効果の和が0、
  階数は高々`k+K-2`。効果は`β_m·w_j`で、`β`の比例的な変化と`w`の変化が重なる方向が1つあり、パラメータ数`k+K-1`より1小さい。実測の階数もこの値）。整形・正則化はせずそのまま返し、逆行列を要る使い方（全効果の結合検定）は
  docstringで避けるよう書く。対比（2つの効果の差）の分散は正しく計算できる。サイズは`(kK)²`
  （3変数・30カテゴリで90×90）だが辞書で持てる大きさなので間引かない。
  限界効果を結果オブジェクトにして共分散をプロパティにする案（`fit`の結果との一貫性は高いが`list[dict]`を
  変える）は、表形式の返り値全体の形の議論として別に扱う。
- `predict()`: 予測確率（Logit/Probit）。観測順の`polars.Series`（名前`predicted_probability`）。順序モデルはカテゴリごとの確率の`dict`（11.7節）。
- `pred_table()`: 分類の的中表（コアのReturnには含めない）。Logit/Probitは分類の閾値を引数に取る
  2×2、順序モデルは確率が最大のカテゴリに分類する`K×K`（11.7節）。Tobitには無い。

**限界効果の共通骨格**: `at="overall"`（AME）・`"mean"`・`"median"`はいずれも
`g_j(θ)=w(θ)*θⱼ`という同じ形に帰着する（`w`はAMEなら全観測平均、mean/medianなら代表点
評価。式自体はリンク関数依存でモデルごとに異なる）。この性質を使い、`w`とその勾配
`s_m=∂w/∂θ_m`の計算（`at`ごとに異なる、モデルファイル側に実装）と、そこから`dydx`・
ヤコビアン`∂g_j/∂θ_m=θⱼ*s_m+[j==m]*w`を計算する部分（`at`に依らず共通、
`dydx_and_jacobian`/`marginal_effects_from_w_s`として`nonlinear/common/marginal_effects.rs`に実装）を
分離する。分散は`Var(g_j) = jac_jの行ベクトル・Σ・jac_jの行ベクトル'`（二次形式。`Σ`は`θ`の共分散）。

多項ロジットの効果`P_j(β_jm - Σ_l P_l β_lm)`はこの形にならないので、効果とヤコビアンは
`multinomial_logit/marginal_effects.rs`で作り、デルタ法と推論統計量の組み立て（`marginal_effects_from_jacobian`）
だけを共有する。行・キーは順序モデルと同じ（11章）で、基準カテゴリを含む。

- **限界効果は標準化した座標のモデルとして求め、最後に元の説明変数1単位あたりに直す**
  （`MarginalEffects::per_original_unit`）。元の尺度の`cov_params`は切片（順序モデルは閾値）の分散が
  説明変数の平均の2乗で大きくなり、`J cov_params Jᵀ`が桁落ちする（平均が標準偏差の`1e7`倍の列で標準誤差の
  相対誤差が`1e-4`〜`1e-2`、`1e9`倍で`nan`）。元の尺度の行列を倍精度で持った時点で情報が失われるので、
  後から中心化し直しても戻らない。このため`*Fitted`は`cov_params`に加えて標準化した座標の共分散
  （`cov_standardized`）を持つ。標準化のスケールは`*Fitted`の`x`から作り直せるので持たない。
  効果の値と係数の誤差は線形予測子`x'θ`の打ち消し合い（機械イプシロン×平均/標準偏差）にとどまる。
  切片なしのモデルは列を中心化できないので、`x`に定数列やダミー一式を入れて切片の代わりにすると、この桁落ちが
  残る（Tobitで平均が標準偏差の`1e6`倍の列があると標準誤差の相対誤差が`5e-5`。係数の標準誤差は正確）。
- **離散変数（0/1のダミー変数）の自動判定は行わない**: データ入力がlist渡し（列の型情報を
  持たない、CLAUDE.md非交渉事項）のため、statsmodelsの`dummy=True`相当の離散差分は実装
  せず、常に連続変数として扱う（`dummy=False`相当）。
- **定数項は出力から除外する**（経済学的に意味を持たないため。`include_intercept`の値に
  関わらず先頭`k_constant`列をスキップ）。
- **`at="mean"`/`"median"`の代表点**は学習データの各列の標本平均・標本中央値からなる固定
  ベクトル（外部から任意の評価点を指定するオプションは見送り）。
- **Tobitは`predict()`/`marginal_effects()`/`pred_table()`のいずれも独自の形になる**
  （詳細は[`tobit-spec.md`](./tobit-spec.md)3.5〜3.6節）: `predict(target)`/
  `marginal_effects(target)`は`E[y*|x]=x'β`・`E[y|x]`（既定）・`P(uncensored|x)`・
  `E[y|lower<y<upper,x]`（非打ち切り領域での条件付き期待値）の4対象を
  取る（McDonald-Moffitt 1980）。4対象とも`dydx_j = w(θ)·βⱼ`に帰着するが`w`の式が対象
  ごとに異なるためLogit/Probitの`dydx_and_jacobian`とは共有せず独立実装する。`pred_table()`
  は廃止し`censoring_fit_check()`（方向別の観測打ち切り率 vs モデル含意率）に置き換える。

## 7. モデル固有オプション

| モデル | オプション | 状態 |
|---|---|---|
| Logit / Probit | `start_params: Option<Vec<f64>>`（ユーザー指定初期値） | 未実装（見送り）。`None`時の内部初期値は1.4節のwarm start |
| Tobit | 打ち切り方向（左/右/両側）・下限/上限値 | 確定（`TobitOptions.lower: Option<f64>`既定`Some(0.0)`・`upper: Option<f64>`既定`None`。両方`None`は`CensoringBoundsMissing`、`lower>=upper`は`CensoringBoundsNotOrdered`、NaN・無限大は`CensoringBoundNotFinite`、`y`が境界と矛盾する場合は`YOutOfCensoringBounds`） |
| Tobit | `dist`（誤差分布） | Gaussian固定。他分布はv1では対象外 |
| 多項ロジット | 基準カテゴリ（`base_category`） | 確定（`multinomial-logit-spec.md`1.2節） |
| 順序ロジット/プロビット | 閾値パラメータ数 | オプション化しない。yのカテゴリ数（K個）から`K-1`個を自動導出する |
| 全般 | `weights`（頻度/分析重み）、`offset` | 見送り。Phase6のIO手法で必要になった時点で追加検討 |

## 8. リファレンス実装・テスト比較ライブラリ

| モデル | 主リファレンス | 交差検証 |
|---|---|---|
| Logit / Probit | statsmodels | R `glm()` |
| Tobit | R `AER::tobit`（`survival::survreg`エンジン） | R `censReg`（`maxLik`エンジン。`survreg`と`maxLik`は最適化実装が完全に独立しているため交差検証として組み合わせる価値が高い） |
| 多項ロジット | statsmodels `MNLogit`（`hc1`・`opg`はR `nnet::multinom`＋`sandwich`が主） | R `nnet::multinom`＋`sandwich`・`marginaleffects` |
| 順序ロジット/プロビット | statsmodels `OrderedModel`（`newton`。`hc1`・`opg`はR `MASS::polr`＋`sandwich`が主） | R `MASS::polr`＋`sandwich` |

- Python製`py4etrics`（Tobit/Truncreg/Heckit/probit）は教材付随パッケージで査読・保守体制が
  無いため、`censReg`を本命、`py4etrics`は余力があれば追加で見る程度の位置づけとする。
- **アーキテクチャの参考: R `maxLik`パッケージ**。モデル別実装ではなく汎用MLEエンジンとして
  設計され、`censReg`（Tobit）等がこれをエンジン層として利用している。「共通engine +
  モデル固有のloglike/gradient/hessian」という本プロジェクトの構造と近い。`finalHessian`
  パターン（最適化に使ったソルバーと標準誤差算出に使う情報行列の種類を分離できる設計）は
  「収束点のHessian評価」（1.2節）の設計判断の参考にした。

## 9. 未実装・未対応・将来課題

- `start_params`（ユーザー指定初期値）
- Tobitの尤度比検定（LR statistic/p-value）の追加実装（v1では`wald_statistic`のみ）
- `NEWTON_STALL_GRAD_FACTOR`（1.3節の副次収束判定が使う絶対閾値）を、スケール不変な
  Newton減少量`√(gᵀH⁻¹g)`ベースの停止基準に置き換える検討（スコープ超で保留）。
  1.2節の`BelowCostResolution`（Newton減少量がコストの分解能以下ならコスト比較を省く）は
  この方向への部分的な一歩で、「コスト比較を省くか」の判定にはNewton減少量を使うようになった。
  ただし停止の判定そのものは勾配基準と停滞3条件のままで、Newton減少量で打ち切ると
  パラメータ誤差が約`√(ε|cost|/n)`（`≈1e-8`）残り`RTOL=1e-8`の精度検証テストに余裕がないため、
  停止基準としての置き換えは行っていない
- 手法固有の未実装・既知の限界（分離検出の較正等）は各手法のspec4章を参照

## 10. engine_pybind（Logit・Probit・Tobit）

この章はLogit・Probit・Tobitについて書く。順序モデル（OrderedLogit・OrderedProbit）の配線も同じ形で、違いは11.7節。

- **入力の組み立て**: `build_{logit,probit,tobit}_input`はMLEの手法で共通の`extract_mle_columns`（`engine_pybind/src/nonlinear/common.rs`）が
  DataFrameを見ない検査（`cov_type`の値→`solver`の値→組合せ）→役割→（Tobitの`"sigma"`の衝突。`extra_x_check`に関数で渡す）→
  `y`/`x`の列→`cluster`列を行い、その後`*Input::from_columns`（次元だけ。Tobitの打ち切り境界は`fit()`が検査する）を呼ぶ。順序を
  変えるときは`extract_mle_columns`の1か所だけを直す（`tests/cross_method/test_validation_order.py`が固定する）。`SelectedData`・
  `Bound`・`Py`は渡さない（GIL解放の構造を変えないため）。返り値は`BuiltMleInput<I>`（`input`・`cov_type`・`cov_type_name`・
  `solver`）。`cov_type`は`parse_cov_kind`→`check_cov_options`→`resolve_cov_type`の3段、`solver`は`parse_solver_type`。正規形の
  文字列は`CovKind::name()`/`solver_name()`から作り、小文字化し直さない。
- **`*Options`のフィールドの重複は意図的**: `solver`・`max_iter`・`tol`・`raise_on_non_convergence`（と`cov_type`等）は3つのpyclassで
  独立に宣言する。PyO3のコンストラクタはフラットなkwargsが前提で、共有structにすると`LogitOptions(mle=MleOptions(...))`のような
  入れ子がPythonの公開APIに漏れるか、表面積を減らさないまま間接参照が増えるだけになる（`IVOptions`が`OLSOptions`と同種の
  フィールドを独立に持つのと同じ）。`macro_rules!`でクラス全体を生成する案は、grep・定義ジャンプ・エラー位置の可読性が
  下がり、docの手法間の差を吸収する必要もあるので見送った。ずれへの備え: `tol`の既定値の解決は`resolve_mle_tol_default`に
  集約、共通フィールドの署名・既定値・setter・docは`tests/cross_method/test_mle_options_consistency.py`が検査（`include_intercept`
  のdocは「ヘッセ行列」と「設計行列」の1語だけ意図的に違う）、`__repr__`は`PyRepr`でPythonのリテラル形式にし
  `test_options_repr.py`が`eval(repr(...))`の往復を検査する。engine側の同じフィールドは公開APIの制約が無いので
  `MleFitOptions`に集約してある。
- **結果**: `*Result`のフィールド構築も3クラスで独立に書く（trait・マクロはOLS等の結果との構造の一貫性が下がる）。共通属性の
  公開し忘れは`tests/cross_method/test_mle_result_consistency.py`がラッパーと`_raw`の両方で検出する。`*Result`は非公開の`fitted`
  （`*Fitted`。`fit`の末尾で`into_fitted()`）を持ち、`predict`・`pred_table`・`marginal_effects`・`censoring_fit_check`は`fitted`への
  委譲だけにする。`*Fitted`は`Clone`を持たないので`*Result`も`Clone`を持たない（`OLSResult`との違い）。`marginal_effects`は
  3手法共有の`MarginalEffectsResult`で返し、フィールド名は結果の`param_names`・`std_errors`等と揃える（`effect`だけ新規）。
  `pred_table`・`cov_params`の行列は`shared/mat_conversion.rs`の`mat_to_rows`（`mat_to_vec`は列ベクトル専用）。
- **新規データの予測**: `predict(new_data)`・`augment(new_data)`は`predict_out_of_sample`が`x`列だけを取り込んで抽出し、
  `self.fitted.predict_new_data(...)`を呼ぶ。OLSのようにengineのフリー関数を直接呼ばないのは、`link`の選択（ロジスティック・
  正規分布CDF・Tobitの`target`ごとの予測値）という手法固有の分岐を`engine_pybind`に持ち込まないため（`engine_pybind`は
  statrsに依存しない）。`augment`のために`source_data`を常に保持する（`Option`にしない。`WLSResult`と同じ）。`new_data`
  指定時の`augment`は`predict_out_of_sample`が返す浅いコピーに列を足す（理由は`ols-spec.md`「augment()」）。追加する列名は
  Logit/Probitが`"predicted_probability"`、Tobitが`"predicted_{target}"`（`target`ごとに積み上げられるようにする）。
- **pickle**: 状態に`y`・`x`を入れず（観測数に比例する）、列名と係数・共分散（Tobitは境界と`σ`）だけを入れ、`source_data`から
  `rebuild_columns`で取り出し直して`from_parts`で組み立てる（`impl_pickle_state!`の`rebuilt_from(source_data) { fitted }`）。
  詳細は`pickle-support.md`。
- **テストの制約**: `PyErr::to_string()`（`Display`）と`Debug`はGILを要求し、Python未初期化の`#[cfg(test)]`で呼ぶとpanicする
  （`Result<_, PyErr>`への`unwrap()`/`expect()`は失敗時に`Debug`を呼んで二重パニックになり、テストバイナリ全体がSIGABRTで
  落ちて他のテストの結果も失われる。`let-else`や`is_err()`で調べる）。文言・優先順位を
  確かめたいときは、`PyErr`に包む前の純粋関数（`validation.rs`の`find_role_overlap`等）か`ErrorReport::full_text()`をテストする。
  `fit`は`SelectedData`を、`fit_frame`も結果に載せる`source`（`Py<PyAny>`）を受け取るので、GILなしの`#[cfg(test)]`からは呼べない
  （`build_*_input`がプレーンな`polars::DataFrame`を受け取るのはこの制約を避けるため）。`fit`の検証は`maturin develop`後の
  Pythonからの数値照合とpytestで行う。

## 11. 順序モデル（OrderedLogit・OrderedProbit）の共通仕様

潜在変数＋閾値の最尤推定。2手法の違いはリンク（潜在誤差の分布）と初期値だけで、リンク固有の内容は
[`ordered-logit-spec.md`](./ordered-logit-spec.md)・[`ordered-probit-spec.md`](./ordered-probit-spec.md)に置く。
定義式（モデル・スコア・Hessian・分離の条件・共分散・適合度）の正本は公開ページ
[`docs/methods/ordered_logit.md`](../methods/ordered_logit.md)。

### 11.1 構成とスコープ

- **Pythonの公開形は別クラス`OrderedLogit`・`OrderedProbit`**: Logit/Probitと同じ。リンクの違いは推定量の違い
  ではなくモデルの違いなので、`link`オプションを持つ1クラスにはしない。
- **配管は手法ごとに複製し、数式の核だけを共有する**: 入力・`*Fitted`・`*Estimator`・`fit`の流れ（`ordered_logit/`・
  `ordered_probit/`）と、バインディング・Pythonラッパーは、Logit/Probitと同じく手法ごとに持つ。数値的に繊細で
  リンクに依らない部分（区間の確率の対数空間の計算、負の対数尤度・勾配・Hessian・スコア）は
  `nonlinear/common/ordered/`で共有し、数値の修正を1か所で済ませる。リンクはゼロサイズ型の関連関数を持つ
  トレイト`OrderedLink`（`ln F`・`ln f`・`f'/f`）で、単相化される。
- **`include_intercept`は無い**: 切片は閾値と同時に識別できない。閾値の数はオプションにせず、`y`のカテゴリ数
  `K`から`K-1`個を導出する。`start_params`・`weights`・`offset`も持たない。

### 11.2 入力の検証とエラー

`y`・列の検査は`nonlinear/common/validation.rs`（順序モデルだけの検査は`nonlinear/common/ordered/validation.rs`）。利用者向けの条件は`docs/guide/validation.md`・
`docs/guide/accepted-data.md`が正本。

- **`y`は整数コードの数値だけ**（`Enum`・`Categorical`は受け付けない）。整数とみなすのは絶対値`2^53-1`以下で、
  `2^53`は`f64`で表せるが`Int64`の`2^53+1`も同じ値に丸まり、元のコードを特定できないため。
- **コードは任意の整数から始まってよいが連続であること。欠番を自動で詰めない**: `{1, 2, 4}`を黙って`1..3`に
  直すと、空のカテゴリ（データの誤りの可能性）を隠し、閾値の名前と`categories`も利用者のコードとずれる。
- **カテゴリ数は3〜30**（2は`Logit`・`Probit`へ誘導）。観測の少ないカテゴリは弾かない（有限の最尤推定量が
  無い場合は分離検出が扱う）。
- **カテゴリ数を欠番より先に調べる**: 異なる値の数はコードの付け方によらない。`{1, 3}`には欠番の指摘より
  「2カテゴリなのでLogit/Probitを使う」が役に立つ。
- **値が1種類の`y`はカテゴリ数の検査をせず`OUTCOME_CONSTANT`にする**（手法横断。判定は`error-handling.md`5.4章）。
- **検査の順序**: `confidence_level` → `max_iter` → `tol` → 整数 → カテゴリ数 → 欠番 → 閾値の名前との衝突 →
  `x`が空でないこと → 観測数（`n ≤ k`。`hc1`・`opg`・`cluster`は`n ≤ k+K-1`も） → クラスター数（`G ≤ k`） → 定数の`y` → 定数列 → ランク →
  最適化 → 分離。
- **閾値の名前と`x`の列名の衝突はengineで調べる**: 名前は`y`のコードで決まり、静的に決まらないため
  （Tobitの`"sigma"`は静的なので`engine_pybind`で調べる）。
- **定数列は専用の`ValidationError`（`REGRESSOR_CONSTANT_WITH_CUTPOINTS`、該当列を全て）**: 閾値が常に切片の
  役割をするので定数列は常に推定できず、入力だけで分かる。ランクチェックに任せると、共線の相手が列ではなく
  閾値なので原因が分からない。FEの`REGRESSOR_CONSTANT`と同じ構造だが、文面がFE専用なので別の`code`にする。
  OLS等の定数列が`DESIGN_MATRIX_SINGULAR`なのは、切片なしなら定数列が正当な入力だから。
- **`DESIGN_MATRIX_SINGULAR`の列の報告**: ランクチェックは中心化した`x`に暗黙の切片を加えて行い、報告からは
  暗黙の切片を除く（ダミー変数の罠は`[d1, d2]`）。
- **新しい`code`の再利用**: `OUTCOME_NOT_INTEGER`・`OUTCOME_CATEGORY_COUNT_OUT_OF_RANGE`の文面は「ordered」と
  書かず、多項モデルが使える形にしてある。後者の`hint`（Logit/Probitへの誘導）は最小カテゴリ数3が前提なので、
  最小が3でない手法には別の`code`を作る。`validate_categorical_y`はカテゴリ数の上下限を引数に取り、欠番の検査
  （`validate_consecutive_categories`）とは分けてある。

### 11.3 パラメータ化と最適化

- **`(β, τ)`を直接最適化する**: 対数尤度は`(β, τ)`について凹。閾値の差の対数で無制約にする方法
  （statsmodelsと同じ）は尤度の凹性が壊れてHessianが不定になり、悪い初期値からのNewtonが失敗した
  （試作の実測で、条件ごとの12回中10〜11回の成功。直接の`τ`は全216回成功）。直接の`τ`なので、標準誤差に
  デルタ法も要らない。
- **閾値の順序の保ち方**: `newton`は順序を破る候補のコストを`+∞`にしてLMラダーに棄却させる（境界までの
  距離でステップを縮める工夫は入れていない。warm startの最初のステップが領域を出たデータは96件中0件）。
  `bfgs`/`lbfgs`は、line searchのステップ幅の上限を境界までの距離の0.9倍にする。argminのline searchは
  補間で`Inf`・`NaN`が現れると`Err`を返すので、試行点に`+∞`のコストを返させない。実行可能領域は
  `FeasibleRegion`の値として`run_solver_keeping_problem_in_region`に渡す（問題の型にトレイトを足すと、
  領域を持たない多くの問題型に空の実装が要るため）。
- **中心化して標準化する（`CenteredScale`）**: 切片が無くても、閾値が列の平均を吸収する再パラメータ化が
  厳密にできる。平均の大きい列は、引かないと閾値の方向とほぼ共線になり悪条件になる。1.3節の「切片なしでは
  平均を引かない」は順序モデルには当てはまらない。Tobitの直交座標は使わない。
- **初期値は閾値だけのモデルの厳密解**（`β=0`、`τ_j = F⁻¹(累積比率)`）。1.4節のOLSベースのwarm startは
  切片を前提にするので使わない。
- `tol`の既定値・意味、補償和、`BelowCostResolution`は1章と同じ。

### 11.4 確率の数値安定化

- `F(a) - F(b)`は裾で桁落ちするので、分布の対称性で小さい側に反転してから対数空間で計算し、スコアの比は
  `P`を経由せず`exp(ln f - ln P)`で作る（`P`が0にアンダーフローしても`0/0`にならない）。式は
  `common/ordered/model.rs`のモジュールdoc。
- **Probitの`U_CLAMP`型のクランプは使えない**: 区間の両端が同じ値にクランプされると`P = 0`になる。代わりに
  リンクの`ln F`を深い裾でも有限にする。
- **見送り**: カテゴリの確率質量が`1e-6`未満になる閾値の間隔での精度改善。最適点では確率質量が`1/n`程度
  以上なので、`n=10⁶`でもHessianの相対誤差は約`1e-10`に収まる。

### 11.5 分離検出

- 有限の最尤推定量が無い条件と、LPの行の作り方は`separation/ordered.rs`のモジュールdoc。2値モデルと同じ
  錐の形なので、制約生成のLPと閾値をそのまま使う。
- **省けない**: 分離データでもNewtonの収束の判定は成り立つ（試作で分離と判定した203件の全てが「収束」した）。
- **行は中心化・標準化した`x`から都度作る**（2値モデルと違い、切片の列が無いので常に中心化する）。
  中心化は分離の有無を変えず、閾値の尺度との釣り合いが良くなる。中心化した`x`が列フルランクでないと自明でない解が出るので、ランクチェックの
  後に呼ぶ。
- **収束した後にだけ調べる**: 分離データでは、分離を報告する前に`NOT_CONVERGED`が出ることがある（裾の軽い
  probitで、既定の`max_iter`では届かず、増やすと`SEPARATION_DETECTED`になる例がある）。
  `raise_on_non_convergence=False`の分離データは、`converged=False`の結果を返すか、停止点の行列がほぼ特異なら
  `ComputationError`（`MATRIX_NEAR_SINGULAR`）になる。
- **LPの次元と費用**: 変数は`k+K-1`個で、約50個まで確かめている（`lp.rs`の回帰テストと
  `handles_about_fifty_variables_without_numerical_failure`）。大標本の費用は`docs/performance/ordered_logit.md`。
- **回帰テスト**:
  - 無作為な小標本で、LPの判定とMLEの存在が一致すること（`separation/ordered.rs`の
    `lp_verdict_matches_the_existence_of_the_mle_on_random_small_samples`）。**MLEの存在の確認に、Newtonの収束や
    停止点のHessianの条件数は使わない**（分離データも条件数が`1e10`未満になることが多く、LPの見逃しを検出
    できない）。分離は、LPの方向へ進むと尤度が増えることで確かめる。分離なしは、締めた`tol`のNewtonでステップが
    0に近づくことで確かめる。分離の有無はリンクに依らないので、この確認はlogitで行う。
  - `fit()`の結果が独立なLPソルバー（scipyのHiGHS）の判定と一致すること（pytestの
    `check_separation_verdict_matches_independent_lp`）。
  - 端のカテゴリのダミー・中間の閾値で分かれるダミー・1観測の違い・実データ（`beauty`の`belavg`）。

### 11.5.1 閾値の尤度が平らな場合（`cutpoint_identification_check`）

- **現象**: 1つのカテゴリが他から線形予測子で大きく離れ、残りのカテゴリがわずかに重なるだけのデータ（交換した観測対が傾きと下の閾値を有限に保つので、分離ではない）では、離れたカテゴリの隣の閾値の尤度が指数的に平らになる。勾配は最大点からの距離`d`で`e^{-d}`のように減るので、`tol`（newtonは絶対閾値）を下回っても最大点から遠い。`converged=True`のまま閾値とそのSEが`tol`・solverで動く（例: `tol`が`1e-6`→`1e-14`でlogitの`1|2`が43→58。statsmodelsも同じ最大点約58.5に収束し、SEが大きい点も同じ）。傾き・他の閾値・対数尤度（約`1e-6`）は動かない。probitの`bfgs`/`lbfgs`は停止点のHessianが数値的に特異で`MATRIX_NEAR_SINGULAR`になる。
- **Logit/Probitは対象外**: 2値モデルは交換ペア付きの近分離データでも、`tol`を`1e-6`→`1e-14`にしても推定値が変わらない（ギャップを`0.5`→`0.005`に狭めても）。有限の最大点の周りの曲率が消えないため。
- **診断**: 閾値ごとに`SE ÷ 線形予測子の範囲（max x'β̂ − min x'β̂）`を求め、`>=1.0`を旗にする（閾値を1.0にした根拠は下の実測）。`fit()`では計算せず、事後診断メソッド`cutpoint_identification_check()`が`CutpointIdentificationResult`（`DiagnosticResult`を継承しない専用のfrozen dataclass。p値・帰無分布が無いため。`inference-conventions.md`の規約）を返す。範囲はengineの`linear_index_range`（学習データの`x'β̂`の最小・最大）、比はPython側で作る。
- **実測（200件×条件）**: 通常データの99%点は0.26以下で最大0.76。Issueのデータは7〜6e4（`tol`・solverで動く）。無作為の近分離probit 169件の1件は36（同じ現象）。**採らなかった指標**: 停止点のステップ`|H⁻¹g|`をSEで割った値は`tol`に比例して縮み（`tol=1e-14`で`1.7e-12`）、通常データ（約`3e-7`〜`3e-4`）と分けられない。Newton減少量を停止基準にしない方針（`common/CLAUDE.md`）とも合わない。収束規則は変えていない。
- **回帰テスト**: `tests/nonlinear/test_ordered_cutpoint_identification.py`（Issueのデータで旗が立つ・`tol`を締めても旗が残る・通常データで立たない・値が定義どおり・pickle後も同じ）、engineの`linear_predictor_range_*`・`linear_index_range_*`。

### 11.6 標準誤差・検定・適合度

- `cov_type`はLogit/Probitと同じ集合（3章）。`hc1`・`cluster`の小標本補正の`k`は**総パラメータ数`k+K-1`**。`hc1`・`opg`・`cluster`は`n>k+K-1`を要求する（`classical`・`hc0`は`n<=k+K-1`でも、有限のMLEが存在すれば推定する。`df_resid`は符号付きで負になりうる）。
- クラスター数の条件の`q`は傾きの数`k`（閾値は傾きではない）。
- 検定は4章と同じ標準正規分布。全体検定はLR検定（自由度は傾きの数）。帰無モデル（閾値だけ）は常に入れ子で、
  対数尤度は閉形式なので再最適化しない。`aic`・`bic`と`df_resid`は総パラメータ数を数え、`df_model`は傾きの数。
- 平行線（比例オッズ）仮定の検定は実装していない。足すときは事後診断の独立メソッドにする。

### 11.7 API面とengine_pybind

- **閾値は`params`等の傾きの後ろに並べ、名前は`"下のコード|上のコード"`**: `MASS::polr`の`zeta`と名前も値の
  意味も同じ。statsmodelsの`"1/2"`は閾値の差の対数を指すので、表記を合わせると取り違えを招く。名前を
  分解させないために`categories`・`cutpoints`・`cutpoint_names`で構造を公開する。
- **`predict()`は`dict[str, polars.Series]`**（各`Series`の名前は`predicted_probability_<code>`）（理由は`inference-conventions.md`6章）。`target`は付けない（返り値の
  形が変わる）。クラス・累積確率が要るときは別メソッドで足す。
- `augment()`は`predicted_probability_<コード>`を`K`列足す。どれかが元のデータにあれば、1列も足す前に
  `AUGMENT_COLUMN_EXISTS`にする。
- `pred_table()`は学習データの`K×K`で、同点は小さいコード。予測されないカテゴリの列も0で残す。
- **`marginal_effects()`は（説明変数, カテゴリ）ごとの行で、`x`の列の順、列の中ではカテゴリの昇順**。キーは
  Logit/Probitの行に`category`（コードの`int`）を`param_name`の直後に足したもの。`at`・`confidence_level`・
  離散差分をしないこと・切片の扱い以外は6章と同じ。定義式は公開ページ`docs/methods/ordered_logit.md`。
  - **6章の共通骨格（`g = w·β_m`）をカテゴリごとに使う**: `marginal_effects_from_w_s`は行の数`k`と
    パラメータ数`p = k+K-1`を分け、ヤコビアンは`k×p`（Logit/Probitは`p = k`）。カテゴリごとの`w_j`・`s_j`は
    `common/ordered/marginal_effects.rs`でリンクに対して共有する。デルタ法を順序モデル専用に書かない
    （推論の組み立てが2か所に分かれるため）。
  - **`f' = f·g`の`g`（`pdf_log_slope`）は有限の引数でしか呼ばない**: 端のカテゴリには閾値が無いので
    `(f, f')`を0にする（11.4節と同じ理由）。
  - **`engine_pybind`は別のクラス`CategoryMarginalEffectsResult`で返す**: Logit等の`MarginalEffectsResult`に
    `categories`を足すと、既存のクラスのpickleの状態が変わる。
  - 0/1の列の離散差分は全手法でまとめて検討する。
- `*Options`は`LogitOptions`から`include_intercept`を除いたもの。
- 配線は10章と同じ（`extract_mle_columns`に`include_intercept: false`を渡す）。違いは、`predict`が`K`本の列を
  返してキーはPython側で組み立てること、pickleの状態に`categories`を持つこと（`pickle-support.md`）。

### 11.8 テストとリファレンス

- **主リファレンスはstatsmodels `OrderedModel`（`newton`）、クロスチェックはR `MASS::polr`＋`sandwich`**。
  statsmodelsの既定の`nm`は点推定の精度が低いので使わない。手法ごとの比較対象と許容誤差は
  `docs/guide/verification.md`・`verification-details.md`と`tests/support/common/_tolerances_nonlinear.py`。
- **`hc1`と`opg`はRが主**: statsmodelsの`HC1`は`HC0`と同じ値で、`opg`は`cov_type`に無い。`hc1`は
  statsmodelsの`hc0`に`n/(n-k)`を掛けた値とも照合する。`cluster`はRの`vcovCL(type="HC1", cadjust=TRUE)`が
  本実装と同じ式。
- **statsmodelsの閾値は位置で対応づける**（直接の`τ`へ戻し、共分散はデルタ法で変換する）。SEの許容誤差が
  点推定より緩いのは、statsmodels・`polr`のHessianが数値微分のため。statsmodelsの収束フラグは、締めた`tol`では
  値が安定していても偽になるので照合しない。
- **R側の設定**（`run_polr_crosscheck.R`）: `ndeps=1e-5`・`reltol=1e-15`・再fit。共分散は`ginv`ではなく`solve`を
  使う（`ginv`は悪条件なHessianの小さい特異値を落とし、平均の大きい列のSEが壊れる）。
- **限界効果はstatsmodelsに無いので、Rの葉だけと比べる**。主リファレンスはR`marginaleffects`（全`at`・全
  `cov_type`、上の共分散を渡す）、クロスチェックはR`erer::ocME`（解析的なデルタ法。平均点と`vcov.polr`だけ
  なので`classical`の`at="mean"`、説明変数2つ以上。`large_means`は`ginv`のため比べない）。加えてカテゴリ方向の
  和が0の不変条件（Rと比べる全fit）と、engineの数値微分のテスト。marginaleffectsの罠:
  - **共分散に名前を付けて渡す**: marginaleffectsは`polr`の係数を（閾値, 傾き）の順に並べ、`vcov()`は（傾き,
    閾値）の順なので、名前の無い行列は警告だけでずれる。
  - **0/1の列は+1ずらしたモデルで評価する**: 0/1の列を無効にする引数なしに離散差分（1-0）で計算する。
    閾値を`τ + Σβ_m`にした推定値を`start`に`maxit=0`で`polr`を作り（推定値は変わらない）、共分散は線形写像で
    変換する。
  - **`datagrid`は`FUN_numeric`・`FUN_integer`・`FUN_binary`を全て指定する**: 既定は整数の列を丸め、0/1の列を
    最頻値にするので、`mean`の代表点が他の列ごとずれる。
  - **刻みは変数ごとに`1e-4·sd(x)`、デルタ法は`numderiv=fdcenter`（`eps=1e-4`）**: Logit/Probitの設定
    （`1e-5·sd`・既定の`numderiv`）ではSEの相対誤差が`4e-3`〜`0.12`（30カテゴリで3.3）。それでも
    `large_means`と`near_separation`の代表点はSEが`1e-3`級でずれるので、許容誤差を分ける
    （`_ordered_choice_checks.py`の`MARGEFF_UNSTABLE`）。
- **`scale_variance`**は両リファレンスの数値Hessianが壊れるので、列の尺度を戻したデータで回して係数と共分散を
  元の尺度へ変換する（列の尺度に対するMLEの変換不変性で厳密）。
- `bfgs`/`lbfgs`は、閾値を別のパラメータ化で最適化するstatsmodelsの同名solverではなく、statsmodelsの`newton`と
  比べる。
- **データ**: `generate_ordered_choice_dataset(scenario, link)`（`ORDERED_SCENARIOS`と
  `ORDERED_ERROR_PATH_SCENARIOS`）、baselineの派生（クラスター・信頼水準・`solver`・コードのずらし）、実データは
  `happiness`（`region`でクラスター）と`beauty`（`belavg`・`abvavg`は`y`から作られた列なので、成功パスの
  説明変数に入れない）。
- **テストの本体は`tests/support/nonlinear/_ordered_choice_checks.py`に1つだけ置き**、手法ごとのファイルは薄いラッパーに
  する。フィクスチャの生成は`benchmark/nonlinear/fixtures/_ordered_fixtures.py`の共有ビルダー。

### 11.9 未実装・将来課題

- 平行線仮定の検定（Brant検定等）、`Enum`の`y`、クラス・累積確率の予測メソッド。
- `nonlinear/common/`の整理（ファイルが増えて大きくなっている）。
