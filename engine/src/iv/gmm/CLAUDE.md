# engine/src/iv/gmm/ 実装ノート（Hansen J・Wu-Hausman）

配下を読み書きすると親の`iv/CLAUDE.md`と一緒に自動ロードされる。点推定・重み・共分散・C統計量の罠は`.claude/rules/engine-gmm-core.md`。背景は`docs/spec/iv-spec.md`3.5節・3.6節。

- **Hansen J（`gmm/hansen_j.rs`）は`n`で割らない**: `S`は生の和なので`J=(Z'ê)'S⁻¹(Z'ê)`。**`S`の正規化に依存する統計量は、自己参照的でない照合（Sarganとの一致等）を必ず持つ**。
- **`OneStep`と`Classical`重みの`S`は`σ̂²₀・Z'Z`**: Jは絶対スケールに依存し、これで2SLSのSarganに一致する。回帰ガード: `fit_computes_hansen_j_statistic_matching_two_sls_sargan_when_weight_type_is_classical`。
- **Wu-Hausmanは点推定・共分散・Wald・Hansen Jの後に回し、第一段階の残差は借用する。補助回帰の前に`x`・`z`・`GmmSolution`を`drop`する**: 構造式のエラーを先に返し、ピークメモリを抑える。同じデータ・`cov_type`なら2SLSと同じ値（`gmm/fit/tests/wu_hausman.rs`）。
