# engine/src/causal/ 実装ノート（DID・RDD）

このファイルは `engine/src/causal/` 配下のファイルを読み書きするときだけ自動ロードされる。

## モジュール構成

- `did.rs`はファサードで、ロジックは`did/`（`input`・`att_gt`・`doubly_robust`・`aggregate`・`cov`・`fit`・`options`・`pre_trend`）にある。`fit`を通すテストは`did/fit/tests/`、共有フィクスチャは`did/test_support.rs`。エラー型は`common/error.rs`の`CausalError`。

- `rdd.rs`はファサードで、ロジックは`rdd/`（`options`・`input`・`local_fit`・`neighbors`・`variance`・`bandwidth`・`fit`）にある。共有フィクスチャは`rdd/test_support.rs`。

## 入力の契約

- **抽出の単位は、パネルが個体、反復クロスセクションが行。個体数を前提にした添字を行に使わない（`DidInput::unit_of`を通す）**: `cohorts`・影響関数・クラスターのコードはすべて単位ごと。
- **パネルを個体×時点の密な配列にしない**: 時点の列の指定を誤ると個体数×時点の数が行数の2乗の規模になる。
- **`time`と`treatment_time`は、大小が時間順になる同じ尺度の整数で渡す。順序のない型（文字列等）の順位は、2列の値を合わせた集合で付ける**: 列ごとに順位を付けると、処置時点が黙って別の期に対応する。
- **`fit`の指定（対照群・予期の期数・クラスター）に依存する検査は`fit`に、データだけで決まる検査は`DidInput::new`に置く**: 基準期の有無は予期の期数で変わる。

## 推定

- **群をまたぐ平均の標準誤差には、群の構成比を推定した分を足す（`Aggregator::by_cohort_size`）**: 群内のばらつきだけだと過小になる。回帰ガード: `different_cohort_effects_leave_the_uncertainty_of_the_weights`。
- **クラスターがある場合、構成比の項は単位ごとに足さず、`件数 × 項`をクラスターごとに合計してから最後の単位に1回足す**: 項が打ち消し合うとき、単位ごとの加算の丸め誤差は件数とともに増える。回帰ガード: `the_weight_term_stays_zero_up_to_rounding_with_large_cohorts_in_one_cluster`。
- **影響関数を`個体数×(g,t)の数`の行列として持たない。`Comparison`の要約から必要なときに組み立てる**: 群と時点が多いと、密な行列は数GBになる。
- **クラスターの和は、行ごとのコードを個体ごとに絞って（`GroupCodes::select_rows`）から`cluster_meat`に渡す**: 影響関数は個体ごとの値なので、行ごとのコードのまま渡すと長さと単位が食い違う。
- **標準誤差が0かどうかを`== 0.0`で判定しない（`cov::inference`を通す）**: 群と対照がそれぞれ1クラスターのとき等は数学的に0だが、丸めで`1e-16`程度になり、p値0の推論を黙って返す。回帰ガード: `a_cluster_variance_that_is_zero_up_to_rounding_gives_no_inference`。
- **群の平均は偏差の和で補正する（単純な加算の平均に戻さない）。しきい値に件数を掛けない**: 単純な加算の誤差は件数とともに増え、大きいセルで0の判定をすり抜ける。件数を掛けたしきい値は、値が大きくばらつきが小さいデータの正しい標準誤差を落とす。回帰ガード: `large_constant_cells_give_no_inference`・`a_tiny_relative_variation_in_large_cells_is_still_tested`。
- **小標本の補正（`cluster_correction`）を掛けない**: 他の手法と異なる。回帰ガード: `did/fit/tests/reference.rs`。

## 共変量（二重頑健推定、`did/doubly_robust.rs`）

- **傾向スコアの打ち切りは対照の重みを0にするだけで、ロジットと回帰の推定から除かない**: `DRDID`と値が一致しなくなる。回帰ガード: `controls_with_extreme_propensity_scores_are_trimmed`。
- **反復クロスセクションの影響関数は、処置群の回帰を推定した分も入れる**: パネルと違って処置群の回帰が効果に入り、抜くと標準誤差だけが合わなくなる。回帰ガード: `a_repeated_cross_section_matches_did`。
- **ロジットと回帰は、元の尺度ではなく比較ごとに中心と尺度をそろえた共変量で行う**: 値は一次変換に依らないが、平均の大きい列は桁落ちする。回帰ガード: `shifting_and_rescaling_the_covariates_does_not_change_the_estimates`。
- **影響関数の回帰の方向は`Z'Z`を作って解かず、QRの`R`で解く**: 条件数が2乗になり、ほぼ共線な共変量で標準誤差だけが黙って崩れる。回帰ガード: `nearly_collinear_covariates_among_the_controls_keep_the_std_error_accurate`。
- **ロジットの`NonConvergence`をそのまま返さない（`PropensityScoreNotConverged`にする）**: `NOT_CONVERGED`の`hint`は`max_iter`を案内するが、DIDにその指定はない。

## RDD

- **`nn`の「同じ距離」は`sqrt(ε)`の相対差まで含める（厳密な比較にしない）**: 丸めた値の`running`は、10進で同じ距離が2進で食い違い、参照（`rdrobust`）と標準誤差がずれる。回帰ガード: `distances_that_differ_only_by_rounding_are_tied`・`tied_values_of_the_running_variable_match_rdrobust`。
- **`nn`の隣は`h`と`b`の大きいほうの窓の中から取る（片側全体にしない）**: 参照と値がずれる。回帰ガード: `nearest_neighbor_variance_matches_rdrobust`。
- **`nn`は観測ごとではなく`running`の値ごとに隣を数える**: 同じ値が大量にあると、観測ごとの走査は重複数の2乗になる。
- **`y`は閾値に最も近い観測の値を引いてから当てはめ、`nn`の和は隣の組ごとの偏差で取る**: 水準の大きい`y`の桁落ちと、一定の`y`の残差が0にならないことを防ぐ。回帰ガード: `shifting_and_rescaling_the_outcome_does_not_change_the_inference`・`a_constant_outcome_gives_exactly_zero_residuals`。
- **`conventional`の行の基準と丸め誤差の尺度を、`b`の窓を含む窓全体から取らない**: `b`の窓だけにある大きな値（欠損コード等）で、推定値が黙って変わるか、誤って`PerfectFit`になる。回帰ガード: `an_observation_only_in_the_bias_window_leaves_the_conventional_row_unchanged`。
- **帯域幅ちょうどの距離の観測は、`running`の表し方の丸めで窓への出入りが変わる（テストのデータを帯域幅の刻みに置かない）**: `triangular`の重みが0か`1e-16`かで、`nn`の隣と`hc1`の`n`が変わる。自動選択の幅は値域で切られるので、左右の最も遠い値が同じデータでも起きる。
- **残差が0かだけで`PerfectFit`を判定せず、標準誤差も丸めの尺度と比べる**: 残差が0でない観測の重みが丸め誤差だと、標準誤差が`1e-18`でp値0を黙って返す。回帰ガード: `a_standard_error_that_is_zero_up_to_rounding_is_a_perfect_fit`。
- **帯域幅の自動選択の`d`の段には正則化項を掛けない（`b`・`h`の段には掛ける）**: 参照と値が大きくずれる。回帰ガード: `the_selected_bandwidths_match_rdrobust_for_each_variance`。
- **経験則の四分位範囲はRの2型の分位点**: 標準偏差より小さいときだけ効くので、正規・一様に近いデータの照合では違いが見えない。回帰ガード: `a_skewed_running_variable_uses_the_interquartile_range_as_rdrobust_does`。
- **全体の当てはめの幅と、同じ値が多いときの下限は`1 + sqrt(ε)`倍に広げる**: 端の観測の重みが0になり、相対1e-8を超えてずれる。回帰ガード: `heavy_mass_points_widen_the_preliminary_windows_as_rdrobust_does`。
- **帯域幅の選択の途中の当てはめに、条件数の上限（`new_checked`）を課さない（`PolynomialFit::preliminary`）**: `running`に外れ値があると全体の当てはめが上限を超え、`rdrobust`が値を返すデータでエラーになる。回帰ガード: `an_outlier_in_the_running_variable_matches_rdrobust`。
- **クラスター数`G`は行ごと・片側ごとの窓で数える（データ全体の数や片側全体の数にしない）**: `rdrobust`と補正が合わない。回帰ガード: `cluster_variances_match_rdrobust`。
- **クラスターの丸め誤差の尺度は、クラスター内の`|ω|`を足してから2乗する**: `Σω²`では、行が多いと数学的に0の分散をすり抜け、p値0を黙って返す。回帰ガード: `clusters_that_repeat_the_same_observations_give_no_inference`。
- **fuzzyの帯域幅の線形化を、段差（`τ_Y`・`τ_T`）にそろえない（各側の当てはめの係数を使う）**: 推定の分散は段差で線形化するが、帯域幅の選択は片側の係数で、`h`は`y`の原点に依る。そろえると参照と値がずれる。回帰ガード: `the_selected_bandwidth_depends_on_the_level_of_the_outcome_as_in_rdrobust`。
- **線形化した値の丸め誤差の尺度は、`y`と`ratio t`が打ち消し合う前の大きさにする**: 打ち消した後の大きさでは、`y`が処置で決まるデータの丸め誤差を本物の分散と扱い、p値0を黙って返す。回帰ガード: `an_outcome_determined_by_the_treatment_is_a_perfect_fit`。
- **処置の段差・係数が0かは絶対値で判定する（標準誤差の丸め尺度`is_rounding_noise`を使わない）**: 重みから作る尺度は観測数とともに小さくなり、丸め誤差は増えるので、大きいデータで数学的に0の段差を割り算する。回帰ガード: `a_jump_that_is_zero_is_rejected_with_many_observations`。
- **選んだ幅の窓が足りないときは、手動指定の窓のエラーにしない**: `hint`の「幅を広げる」に従うと、片方だけの指定で別のエラーになる。回帰ガード: `a_selected_bandwidth_narrower_than_a_gap_is_a_selection_failure`。

