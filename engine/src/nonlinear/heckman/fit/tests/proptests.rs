//! property-basedテスト。データは`generate`で作り、シード・行数・相関を変える。
//!
//! 全てのプロパティを各`cov_type`で確かめる。棄却するのは`classical`が失敗するデータだけで、
//! そのデータで他の`cov_type`が失敗すればテストの失敗にする。
//!
//! プロパティの有効性は、次のバグを一時的に注入して失敗することを確認した。
//!
//! - 整合性: `ρ`を1%ずらす
//! - `y`の尺度変換: `σ²`の`β_λ²`を`|β_λ|`にする、サンドイッチの`T`の残差項`c d'`を2乗する
//! - 行の順序: `γ`側の`z`の行を選択された行に対応させない、サンドイッチの2段目の寄与を選択された行
//!   ではなく先頭の行に足す

use super::*;
use crate::nonlinear::heckman::HeckmanEstimator;
use crate::shared::group_codes::GroupCodes;
use crate::shared::test_timeout::proptest_config;
use proptest::prelude::*;

fn case() -> impl Strategy<Value = Data> {
    (1_u64..2_000_000, 120_usize..300, -0.95_f64..0.95)
        .prop_map(|(seed, n, rho)| generate(seed, n, rho, true))
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * b.abs() + 1e-9
}

/// 各`cov_type`のオプション。クラスターは行番号を10で割った余りで、`reversed`なら行と一緒に逆順にする。
fn all_options(n: usize, reversed: bool) -> [HeckmanFitOptions; 4] {
    let mut labels: Vec<String> = (0..n).map(|i| (i % 10).to_string()).collect();
    if reversed {
        labels.reverse();
    }
    let groups = Some(GroupCodes::from_labels(&labels));
    [
        HeckmanCovType::Classical,
        HeckmanCovType::Hc0,
        HeckmanCovType::Hc1,
        HeckmanCovType::Cluster { groups },
    ]
    .map(|cov_type| HeckmanFitOptions {
        cov_type,
        ..options()
    })
}

proptest! {
    #![proptest_config(proptest_config(64))]

    /// `β_λ = ρσ`、`|ρ| ≤ 1`、`σ > 0`、共分散は対称で対角が非負。
    #[test]
    fn estimates_are_internally_consistent(data in case()) {
        prop_assume!(HeckmanEstimator::fit(input(&data, true), options()).is_ok());
        for fit_options in all_options(data.s.len(), false) {
            let est = HeckmanEstimator::fit(input(&data, true), fit_options).unwrap();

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
    }

    /// `y`を`c`倍すると、アウトカム式の係数・標準誤差と`σ`が`c`倍になり、選択式と`ρ`は変わらない。
    #[test]
    fn rescaling_y_rescales_the_outcome_equation_only(data in case(), c in 0.01_f64..100.0) {
        let mut scaled_data = data.clone();
        scaled_data.y = data.y.iter().map(|v| v.map(|v| c * v)).collect();
        prop_assume!(HeckmanEstimator::fit(input(&data, true), options()).is_ok());
        for fit_options in all_options(data.s.len(), false) {
            let base = HeckmanEstimator::fit(input(&data, true), fit_options.clone()).unwrap();
            let scaled = HeckmanEstimator::fit(input(&scaled_data, true), fit_options).unwrap();

            for j in 0..7 {
                // 並びは`[β (3), γ (3), β_λ]`。
                let factor = if (3..6).contains(&j) { 1.0 } else { c };
                prop_assert!(close(scaled.params()[j], factor * base.params()[j]));
                prop_assert!(close(scaled.std_errors()[j], factor * base.std_errors()[j]));
            }
            prop_assert!(close(scaled.sigma(), c * base.sigma()));
            prop_assert!(close(scaled.rho(), base.rho()));
        }
    }

    /// 行の順序を逆にしても結果は変わらない。
    #[test]
    fn estimates_do_not_depend_on_the_row_order(data in case()) {
        let mut reversed_data = data.clone();
        reversed_data.y.reverse();
        reversed_data.x1.reverse();
        reversed_data.x2.reverse();
        reversed_data.z1.reverse();
        reversed_data.s.reverse();
        let n = data.s.len();
        prop_assume!(HeckmanEstimator::fit(input(&data, true), options()).is_ok());
        for (fit_options, reversed_options) in
            all_options(n, false).into_iter().zip(all_options(n, true))
        {
            let base = HeckmanEstimator::fit(input(&data, true), fit_options).unwrap();
            let reversed =
                HeckmanEstimator::fit(input(&reversed_data, true), reversed_options).unwrap();

            for j in 0..7 {
                prop_assert!(close(reversed.params()[j], base.params()[j]));
                prop_assert!(close(reversed.std_errors()[j], base.std_errors()[j]));
            }
        }
    }
}
