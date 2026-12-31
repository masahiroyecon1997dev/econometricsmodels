//! `x`列から設計行列の要素と、新しいデータの線形予測子を計算する共有ヘルパー。
//!
//! OLS/WLSの`predict(new_data)`、Logit/Probit/Tobit/順序モデルの`predict(new_data)`、および
//! OLS/Logit/Probit/Tobitの`fit()`時の設計行列の組み立てが
//! 同じ規約（`has_intercept`時は定数項を先頭列として自動付加）で
//! `x`列を扱うため、系統をまたいで共有する（`.claude/rules/rust-style.md`
//! 「全手法で共有するロジックは系統ディレクトリの外に置く」方針）。

/// `x`列（fit時の列・新規データの列）の設計行列の`(i, j)`要素を返す。`has_intercept`が`true`の場合、`j=0`は
/// 定数項（常に`1.0`）、`j>=1`は`columns[j-1][i]`。`false`の場合は`columns[j][i]`。
///
/// `fit()`時の設計行列の組み立て（`OlsInput::from_columns`と、Logit/Probit/Tobitの
/// `*Input::from_columns`の切片列自動追加）と新規データ側が同じ規約を共有するために
/// 存在する。将来どちらか一方だけ規約を変更（例: 切片列の位置）した場合に静かに
/// 不整合になるリスクがあるため、共有ヘルパーとして切り出している。
///
/// 列の持ち方は`Vec<f64>`でも借用スライス`&[f64]`でもよい（`AsRef<[f64]>`）。
pub fn design_matrix_element<C: AsRef<[f64]>>(
    has_intercept: bool,
    columns: &[C],
    i: usize,
    j: usize,
) -> f64 {
    if has_intercept {
        if j == 0 {
            1.0
        } else {
            columns[j - 1].as_ref()[i]
        }
    } else {
        columns[j].as_ref()[i]
    }
}

/// 新しいデータの`i`行目の線形予測子`Σ_j x_ij β_j`（`j`は`params`の添字。`x_ij`は
/// [`design_matrix_element`]）。`predict(new_data)`の全手法がこれを通す。
///
/// 通常は`j`の昇順の逐次加算で、その和が有限ならそのまま返す。有限でないときだけ
/// [`sum_of_products_with_large_terms_scaled`]で足し直す。新しいデータは有限でさえあれば
/// 受け付けるので、`x_ij β_j`や部分和が`f64`の範囲を超えうる。そのままだと、`x'β`が表せる値でも
/// `inf - inf = NaN`になったり、列の順序しだいで`±inf`になったりする。
pub(crate) fn new_data_linear_predictor<C: AsRef<[f64]>>(
    has_intercept: bool,
    columns: &[C],
    i: usize,
    params: &[f64],
) -> f64 {
    let factors = || {
        params
            .iter()
            .enumerate()
            .map(|(j, &b)| (design_matrix_element(has_intercept, columns, i, j), b))
    };
    let sum: f64 = factors().map(|(x, b)| x * b).sum();
    if sum.is_finite() {
        sum
    } else {
        sum_of_products_with_large_terms_scaled(factors())
    }
}

/// `2^e`（`e`は正規化数の指数の範囲）。
const fn pow2(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// 積の和`Σ x β`を、途中の積と部分和がオーバーフローしない形で求める。和が`f64`の範囲を超えれば
/// `±inf`、因子が`NaN`なら`NaN`。
///
/// 精度は通常の浮動小数点の和と同じで、誤差は`Σ|x β|`に対する丸め誤差の程度。大きい項どうしが
/// ほぼ打ち消し合う行は、積を丸めた時点で差が失われるので、値も符号も保証しない。
///
/// 絶対値が`2^900`を超える項だけを、両方の因子に`2^-600`を掛けて別に足し、最後に`2^1200`を戻す。
/// そうした項の因子はどちらも`2^-124`より大きいので縮小で桁を失わず、積は`2^848`未満になる。
/// 残りの項はそのまま足すので、大きい項どうしが打ち消し合っても切片などの小さい項は消えない
/// （全項を一律に縮小すると、小さい項がアンダーフローする）。
fn sum_of_products_with_large_terms_scaled(factors: impl Iterator<Item = (f64, f64)>) -> f64 {
    const LARGE: f64 = pow2(900);
    const DOWN: f64 = pow2(-600);
    const UP: f64 = pow2(600);
    let (mut large, mut rest) = (0.0, 0.0);
    for (x, b) in factors {
        let product = x * b;
        if product.abs() > LARGE {
            large += (x * DOWN) * (b * DOWN);
        } else {
            rest += product;
        }
    }
    large * UP * UP + rest
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 切片なしの1行（`x`）と係数`params`の線形予測子。
    fn one_row(x: &[f64], params: &[f64]) -> f64 {
        let columns: Vec<Vec<f64>> = x.iter().map(|&v| vec![v]).collect();
        new_data_linear_predictor(false, &columns, 0, params)
    }

    /// 通常の和が有限なら、`j`の昇順の逐次加算とビット単位で一致する。
    #[test]
    fn linear_predictor_is_the_plain_sum_when_it_is_finite() {
        let x = [0.1, 1e16, -1e16, 0.3];
        let params = [3.0, 1.0, 1.0, 7.0];
        let plain: f64 = x.iter().zip(&params).map(|(x, b)| x * b).sum();
        assert_eq!(one_row(&x, &params).to_bits(), plain.to_bits());
    }

    /// 2項の積が`+inf`と`-inf`に溢れても、表せる和はその値になる。
    #[test]
    fn linear_predictor_survives_products_overflowing_with_opposite_signs() {
        let big = pow2(1020);
        assert_eq!(one_row(&[big, -big], &[32.0, 31.0]), big);
        assert_eq!(one_row(&[big, -big], &[31.0, 32.0]), -big);
    }

    /// 各項の積は有限で部分和だけが溢れる場合も、列の順序によらず同じ値になる。
    #[test]
    fn linear_predictor_survives_an_overflowing_partial_sum_in_any_order() {
        let big = pow2(1023);
        for x in [[big, big, -big], [big, -big, big], [-big, big, big]] {
            assert_eq!(one_row(&x, &[1.0; 3]), big, "{x:?}");
        }
    }

    /// 大きい項が打ち消し合っても、切片などの小さい項は残る。
    #[test]
    fn linear_predictor_keeps_small_terms_when_the_large_ones_cancel() {
        let columns = [vec![pow2(1020)], vec![-pow2(1020)]];
        assert_eq!(
            new_data_linear_predictor(true, &columns, 0, &[5.0, 32.0, 32.0]),
            5.0
        );
    }

    /// 和が`f64`の範囲を超えるときは正しい符号の`±inf`。`NaN`の因子は`NaN`のまま。
    #[test]
    fn linear_predictor_beyond_the_f64_range_is_infinite_with_the_right_sign() {
        let big = pow2(1020);
        assert_eq!(one_row(&[big, -big], &[64.0, 32.0]), f64::INFINITY);
        assert_eq!(one_row(&[big, -big], &[32.0, 64.0]), f64::NEG_INFINITY);
        assert_eq!(one_row(&[big], &[64.0]), f64::INFINITY);
        assert!(one_row(&[f64::NAN, big], &[1.0, 64.0]).is_nan());
    }

    #[test]
    fn with_intercept_prepends_constant_column() {
        let columns = vec![vec![10.0, 20.0], vec![-1.0, -2.0]];
        assert_eq!(design_matrix_element(true, &columns, 0, 0), 1.0);
        assert_eq!(design_matrix_element(true, &columns, 0, 1), 10.0);
        assert_eq!(design_matrix_element(true, &columns, 1, 2), -2.0);
    }

    #[test]
    fn without_intercept_reads_columns_directly() {
        let columns = vec![vec![10.0, 20.0], vec![-1.0, -2.0]];
        assert_eq!(design_matrix_element(false, &columns, 0, 0), 10.0);
        assert_eq!(design_matrix_element(false, &columns, 1, 1), -2.0);
    }
}
