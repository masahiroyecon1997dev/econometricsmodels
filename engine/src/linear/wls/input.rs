//! `WlsEstimator::fit`への入力（元の、重み変換前の列と名前）。

/// `WlsEstimator::fit`への入力。`y`・`x_columns`・`weights`は元の（`sqrt(weight)`変換前の）値で、
/// 変換は`fit`の中で行う。フィールドはすべて公開で、構造体リテラルで組み立てる
/// （引数の順序の取り違えを、型ではなくフィールド名で防ぐため）。検証は`fit`が行う。
#[derive(Debug, Clone)]
pub struct WlsInput<'a> {
    /// 被説明変数
    pub y: &'a [f64],
    /// 説明変数（列ごと。切片は`include_intercept`で自動追加するので含めない）
    pub x_columns: &'a [Vec<f64>],
    /// `x_columns`と同じ順の列名
    pub x_names: Vec<String>,
    /// `true`なら切片列を自動追加する
    pub include_intercept: bool,
    /// 被説明変数の列名（結果の表示用）
    pub dep_var_name: String,
    /// 観測ごとの重み（正であること）
    pub weights: &'a [f64],
    /// 重みの列名（結果の表示用）
    pub weight_name: String,
}
