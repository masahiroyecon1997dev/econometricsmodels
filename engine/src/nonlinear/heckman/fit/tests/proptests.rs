//! property-basedテスト。データは`generate`で作り、シード・行数・相関を変える。
//!
//! プロパティの有効性は、次のバグを一時的に注入して失敗することを確認した: `ρ`を1%ずらす
//! （整合性）、`σ²`の`β_λ²`を`|β_λ|`にする（`y`の尺度変換）、`γ`側の`z`の行を選択された行に
//! 対応させない（行の順序）。

use super::*;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::shared::test_timeout::proptest_config;
use proptest::prelude::*;

fn case() -> impl Strategy<Value = Data> {
    (1_u64..2_000_000, 120_usize..300, -0.95_f64..0.95)
        .prop_map(|(seed, n, rho)| generate(seed, n, rho, true))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * b.abs() + 1e-9
}

proptest! {
    #![proptest_config(proptest_config(64))]

    /// `β_λ = ρσ`、`|ρ| ≤ 1`、`σ > 0`、共分散は対称で対角が非負。
    #[test]
    fn estimates_are_internally_consistent(data in case()) {
        let result = HeckmanEstimator::fit(input(&data, true), options());
        prop_assume!(result.is_ok());
        let est = result.unwrap();

        prop_assert!(est.rho().abs() <= 1.0);
        prop_assert!(est.sigma() > 0.0);
        prop_assert!(close(est.rho() * est.sigma(), est.params()[6]));
        prop_assert_eq!(est.rho_truncated(), est.rho().abs() == 1.0);
        for i in 0..7 {
            prop_assert!(*est.cov_params().get(i, i) >= 0.0);
            for j in 0..7 {
                prop_assert!(close(*est.cov_params().get(i, j), *est.cov_params().get(j, i)));
            }
        }
    }

    /// `y`を`c`倍すると、アウトカム式の係数・標準誤差と`σ`が`c`倍になり、選択式と`ρ`は変わらない。
    #[test]
    fn rescaling_y_rescales_the_outcome_equation_only(data in case(), c in 0.01_f64..100.0) {
        let result = HeckmanEstimator::fit(input(&data, true), options());
        prop_assume!(result.is_ok());
        let base = result.unwrap();
        let mut scaled_data = data.clone();
        scaled_data.y = data.y.iter().map(|v| v.map(|v| c * v)).collect();
        let scaled = HeckmanEstimator::fit(input(&scaled_data, true), options()).unwrap();

        for j in 0..7 {
            // 並びは`[β (3), γ (3), β_λ]`。
            let factor = if (3..6).contains(&j) { 1.0 } else { c };
            prop_assert!(close(scaled.params()[j], factor * base.params()[j]));
            prop_assert!(close(scaled.std_errors()[j], factor * base.std_errors()[j]));
        }
        prop_assert!(close(scaled.sigma(), c * base.sigma()));
        prop_assert!(close(scaled.rho(), base.rho()));
    }

    /// 行の順序を逆にしても結果は変わらない。
    #[test]
    fn estimates_do_not_depend_on_the_row_order(data in case()) {
        let result = HeckmanEstimator::fit(input(&data, true), options());
        prop_assume!(result.is_ok());
        let base = result.unwrap();
        let mut reversed = data.clone();
        reversed.y.reverse();
        reversed.x1.reverse();
        reversed.x2.reverse();
        reversed.z1.reverse();
        reversed.s.reverse();
        let reversed = HeckmanEstimator::fit(input(&reversed, true), options()).unwrap();

        for j in 0..7 {
            prop_assert!(close(reversed.params()[j], base.params()[j]));
            prop_assert!(close(reversed.std_errors()[j], base.std_errors()[j]));
        }
    }
}
