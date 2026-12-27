//! property-basedテスト。データは`generate`で作り、シード・相関・単位を変える。
//!
//! 有効性は、選択式の係数の番号を取り違えるバグ（`γ_v`の代わりに常に末尾の`γ`を使う）を一時的に
//! 注入して、失敗することを確認した。

use super::*;
use crate::nonlinear::common::MarginalEffectsAt;
use crate::shared::test_timeout::proptest_config;
use proptest::prelude::*;

proptest! {
    #![proptest_config(proptest_config(32))]

    /// `x1`の単位を`c`倍しても、予測値は変わらず、`x1`の限界効果と標準誤差は`1/c`倍になる。
    #[test]
    fn rescaling_a_shared_variable_rescales_only_its_effect(
        seed in 1_u64..2_000_000,
        rho in -0.9_f64..0.9,
        c in 0.05_f64..20.0,
    ) {
        let d = generate(seed, 200, rho, true);
        let mut scaled = d.clone();
        scaled.x1.iter_mut().for_each(|v| *v *= c);
        let base = HeckmanEstimator::fit(input(&d, true), options());
        prop_assume!(base.is_ok());
        let base = base.unwrap();
        let scaled = HeckmanEstimator::fit(input(&scaled, true), options()).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.abs() + 1e-9;

        for target in TARGETS {
            for (a, b) in scaled.predict(target).iter().zip(base.predict(target)) {
                prop_assert!(close(a.unwrap(), b.unwrap()));
            }
            for at in [
                MarginalEffectsAt::Overall,
                MarginalEffectsAt::Mean,
                MarginalEffectsAt::Median,
            ] {
                let a = scaled.marginal_effects(at, target, 0.95).unwrap();
                let b = base.marginal_effects(at, target, 0.95).unwrap();
                for (r, name) in b.param_names().iter().enumerate() {
                    let factor = if name == "x1" { 1.0 / c } else { 1.0 };
                    prop_assert!(close(a.effect()[r], factor * b.effect()[r]));
                    prop_assert!(close(a.std_errors()[r], factor * b.std_errors()[r]));
                }
            }
        }
    }
}
