//! 数値の小道具: 補償和と、コストHessianの正定値の判定。

use faer::{Mat, Side};

/// Neumaierの補償和（改良版Kahan和）。各加算で失われた下位ビットを補正項に蓄積し、
/// 最後に足し戻す。誤差は項数`n`にほぼ依存せず、結果の数ULP程度に収まる。
///
/// **対数尤度の総和（`cost`）に使う理由**: `n`個の観測の対数尤度を素朴に逐次加算すると、
/// 累積値（大標本では`|ℓ|≈4e5`）への加算ごとに丸め誤差が入り、合計で結果のULPの
/// `O(√n)`倍（`n=1e6`で実測`≈1e-8`、ULPの約100倍）のノイズになる。収束点近傍では
/// Newtonステップによる真のコスト減少量がこのノイズを下回り、`regularized_newton_step`
/// の`cost(θ-Δθ) < cost(θ)`比較が符号の運任せになる（正しいステップを棄却し、LMラダーで
/// 無意味な極小ステップを受理して反復とcost評価を浪費する）。補償和でノイズを
/// ULP程度に抑え、コスト比較が意味を持つ範囲を広げる。ULPを下回る減少量は補償和でも
/// 判定できないため、その領域は`regularized_newton_step`側で扱う
/// （`NEWTON_COST_RESOLUTION_FACTOR`参照）。
///
/// 勾配・Hessianの総和は素朴な加算のままでよい: 勾配は収束点で0に近づくため累積値が
/// 小さく丸め誤差も小さい（`n=1e6`のProbitでraw Newtonステップ後の勾配L2ノルム
/// `≈2e-11`を実測）。Hessianはステップ方向を決めるだけで、多少の誤差は2次収束を損なわない。
///
/// **非有限値の扱いは素朴な和と同じ**: 項に`±∞`が含まれると補正項が`∞-∞=NaN`になるため、
/// 和が非有限のときは補正項を足さずに和をそのまま返す（`-∞`を含む和は`-∞`、`NaN`を含む
/// 和は`NaN`。Tobitの対数尤度の項は`σ`のアンダーフロー等で`-∞`になりうる）。
pub(crate) fn compensated_sum<I>(values: I) -> f64
where
    I: IntoIterator<Item = f64>,
{
    let mut sum = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        let t = sum + value;
        // 絶対値の大きい方を基準に、`t`で失われた小さい方の下位ビットを回収する。
        compensation += if sum.abs() >= value.abs() {
            (sum - t) + value
        } else {
            (value - t) + sum
        };
        sum = t;
    }
    if sum.is_finite() {
        sum + compensation
    } else {
        sum
    }
}

/// コスト関数（負の対数尤度`-ℓ`）のHessianが正定値か（Cholesky分解`llt`が成功するか）。
/// 真のMLE最大点＝`-ℓ`の最小点ではこれが正定値になる（内点最大の2階十分条件）。
///
/// `regularized_newton_step`が`RegularizedStep::BelowCostResolution`でコスト比較を
/// 省く前提条件（局所2次モデルが凸で、raw Newtonステップが降下方向）にも使う。
///
/// `FaerNewton::next_iter`が`RegularizedStep::NoProgress`（または`BelowCostResolution`）を
/// `stalled_at_optimum`（収束扱い）に昇格させる前の最終確認にも使う。`newton_step`の
/// 列ピボットQRは可逆性（フルランク）しか見ないため、鞍点（可逆だが不定符号）でも
/// `NoProgress`が返りうる。Tobitの`(β, logσ)`尤度は大域凹性が保証されない
/// （`docs/spec/tobit-spec.md`3.1節）ため、勾配ノルムの小ささだけを根拠に収束と
/// 判定すると、鞍点で`cov_type="opg"`（`-H`を使わない）が誤った推定値を黙って返す
/// リスクがある。ここで正定値性を明示的に確認して内点最大でのみ収束扱いにする。
pub(crate) fn cost_hessian_is_positive_definite(hessian: &[Vec<f64>]) -> bool {
    let k = hessian.len();
    let h = Mat::from_fn(k, k, |i, j| hessian[i][j]);
    h.llt(Side::Lower).is_ok()
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn compensated_sum_recovers_low_order_bits_lost_by_naive_summation() {
        // 素朴な逐次加算では`1e16 + 1.0`で`1.0`が丸めにより失われ、結果は0になる。
        let values = [1.0e16, 1.0, -1.0e16];
        assert_eq!(values.iter().sum::<f64>(), 0.0);
        assert_eq!(compensated_sum(values), 1.0);
        // 小さい値が先に来る順序（`|value| > |sum|`の分岐）でも同じく回収できる。
        assert_eq!(compensated_sum([1.0, 1.0e16, -1.0e16]), 1.0);
        assert_eq!(compensated_sum(std::iter::empty()), 0.0);
    }

    /// 非有限値の扱いは素朴な和と同じ（補正項の`∞-∞=NaN`を持ち込まない）。
    #[test]
    fn compensated_sum_propagates_non_finite_values_like_naive_summation() {
        assert_eq!(
            compensated_sum([1.0, f64::NEG_INFINITY, 2.0]),
            f64::NEG_INFINITY
        );
        assert_eq!(compensated_sum([f64::INFINITY, 1.0]), f64::INFINITY);
        assert!(compensated_sum([f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(compensated_sum([1.0, f64::NAN]).is_nan());
    }

    #[test]
    fn compensated_sum_of_many_terms_is_accurate_to_a_few_ulps() {
        // `0.1`は2進で正確に表せないため、素朴な逐次加算では誤差が項数に応じて蓄積する。
        // 補償和は正確な和`n·fl(0.1)`（`fl(0.1)`は`0.1`の倍精度表現）に数ULPで一致する。
        let n = 1_000_000;
        let exact = n as f64 * 0.1;
        let naive: f64 = std::iter::repeat_n(0.1, n).sum();
        let compensated = compensated_sum(std::iter::repeat_n(0.1, n));
        let ulp = f64::EPSILON * exact;
        assert!((compensated - exact).abs() <= 2.0 * ulp, "{compensated}");
        assert!((naive - exact).abs() > 100.0 * ulp, "{naive}");
    }
}
