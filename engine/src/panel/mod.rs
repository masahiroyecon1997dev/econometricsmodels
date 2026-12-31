pub mod common;
pub mod fe;
pub mod fe_iv;
pub mod re;

// common.rs: FE/RE/FEIVで共有するエラー型（`PanelError`）・共分散行列の計算（`panel_cov_params`）・
// within変換/準偏差変換・パネル索引（`PanelIndex`）等。
// fe.rs: FEの推定量（`FeEstimator`）の構造体とgetter。入力型（`FeInput`）・within変換・`fit`の本体は`fe/`の子モジュール。
// fe_iv.rs: 固定効果つきの操作変数法（FE-2SLS・固定効果つきGMM）。入力型（`FeIvInput`）と共有の前段は
// `fe_iv/common/`、推定量は`fe_iv/two_sls.rs`・`fe_iv/gmm.rs`。
// re.rs: REの推定量（`ReEstimator`）の構造体とgetter。入力型（`ReInput`）・分散成分・準偏差変換・`fit`の本体は`re/`の子モジュール。
