//! 乱数で作ったデータで成り立つべき不変条件。

use proptest::prelude::*;

use crate::causal::rdd::test_support::{Data, Settings, fit, fit_with};
use crate::causal::rdd::{CovType, RddEstimator};
use crate::shared::group_codes::GroupCodes;

/// `order`の順に並べたクラスターのコード（行を並べ替えるとクラスターも一緒に動く）。
fn clusters(order: impl IntoIterator<Item = usize>) -> CovType {
    let labels: Vec<String> = order.into_iter().map(|i| (i % 27).to_string()).collect();
    CovType::Cluster {
        groups: Some(GroupCodes::from_labels_without_keys(&labels)),
    }
}

/// 左右に40行ずつ、同じ値を含む`running`と`y`。最後は帯域幅を自動選択するか。
///
/// 右に1行だけ遠い観測を足す。自動選択の帯域幅は閾値から最も遠い観測で切られるので、左右の最も
/// 遠い値が同じだと、丸めの差でもう片側の観測が窓に出入りする。
fn case() -> impl Strategy<Value = (Data, Vec<usize>, CovType, bool)> {
    let side = || prop::collection::vec((1u32..60, -1.0f64..1.0), 40);
    let cov_type = prop::sample::select(vec![
        CovType::Nn,
        CovType::Hc0,
        CovType::Hc1,
        CovType::Hc2,
        CovType::Hc3,
        clusters(0..81),
    ]);
    let order = Just((0..81).collect::<Vec<usize>>()).prop_shuffle();
    (side(), side(), order, cov_type, any::<bool>()).prop_map(
        |(left, right, order, cov_type, automatic)| {
            let (running, y) = left
                .into_iter()
                .map(|(step, e)| (-f64::from(step) / 100.0, e))
                .chain(
                    right
                        .into_iter()
                        .map(|(step, e)| (f64::from(step) / 100.0, 1.0 + e)),
                )
                .chain([(0.8137, 1.5)])
                .unzip();
            (Data { y, running }, order, cov_type, automatic)
        },
    )
}

/// 帯域幅は値の刻み（0.01）の上に置かない。ちょうど帯域幅の距離にある観測は、`running`の
/// 表し方の丸めで窓に入るかが変わる。
fn settings(cov_type: CovType, automatic: bool) -> Settings {
    Settings {
        automatic,
        cutoff: 0.0,
        bandwidth: 0.405,
        bias_bandwidth: 0.605,
        cov_type,
        ..Settings::default()
    }
}

fn assert_same(a: &RddEstimator, b: &RddEstimator, scale: f64) -> Result<(), TestCaseError> {
    for (a, b) in [
        (a.conventional(), b.conventional()),
        (a.robust(), b.robust()),
    ] {
        prop_assert!((b.estimate - scale * a.estimate).abs() <= 1e-6 * (scale * a.std_error));
        prop_assert!((b.std_error - scale * a.std_error).abs() <= 1e-6 * (scale * a.std_error));
    }
    Ok(())
}

proptest! {
    #[test]
    fn the_order_of_the_rows_does_not_matter((data, order, cov_type, automatic) in case()) {
        let shuffled = Data {
            y: order.iter().map(|&i| data.y[i]).collect(),
            running: order.iter().map(|&i| data.running[i]).collect(),
        };
        let shuffled_cov_type = match &cov_type {
            CovType::Cluster { .. } => clusters(order.iter().copied()),
            other => other.clone(),
        };
        let original = fit(&data, settings(cov_type, automatic));
        prop_assume!(original.is_ok());
        let other = fit(&shuffled, settings(shuffled_cov_type, automatic)).unwrap();
        assert_same(&original.unwrap(), &other, 1.0)?;
    }

    /// `running`の原点と単位を、閾値と帯域幅も合わせて変えても結果は同じ。
    #[test]
    fn the_units_of_the_running_variable_do_not_matter(
        (data, _order, cov_type, automatic) in case(),
        scale in prop::sample::select(vec![1e-60, 1e-6, 0.37, 1e6, 1e60]),
        shift in -50.0f64..50.0,
    ) {
        let moved = Data {
            y: data.y.clone(),
            running: data.running.iter().map(|x| scale * (x + shift)).collect(),
        };
        let base = settings(cov_type.clone(), automatic);
        let original = fit(&data, settings(cov_type, automatic));
        prop_assume!(original.is_ok());
        let other = fit(&moved, Settings {
            cutoff: scale * shift,
            bandwidth: scale * base.bandwidth,
            bias_bandwidth: scale * base.bias_bandwidth,
            ..base
        }).unwrap();
        assert_same(&original.unwrap(), &other, 1.0)?;
    }

    #[test]
    fn the_units_of_the_outcome_only_rescale_the_result(
        (data, _order, cov_type, automatic) in case(),
        scale in prop::sample::select(vec![1e-6, 3.0, 1e6]),
        shift in -1e3f64..1e3,
    ) {
        let moved = Data {
            y: data.y.iter().map(|y| scale * (y + shift)).collect(),
            running: data.running.clone(),
        };
        let original = fit(&data, settings(cov_type.clone(), automatic));
        prop_assume!(original.is_ok());
        let other = fit(&moved, settings(cov_type, automatic)).unwrap();
        assert_same(&original.unwrap(), &other, scale)?;
    }

    /// fuzzyは、行の順序と`y`の単位（原点は変えない）に依らない。帯域幅の指定があれば、原点にも
    /// 依らない。
    #[test]
    fn a_fuzzy_estimate_follows_the_units_of_the_outcome(
        (data, order, cov_type, automatic) in case(),
        draws in prop::collection::vec(0.0f64..1.0, 81),
        scale in prop::sample::select(vec![1e-6, 3.0, 1e6]),
        shift in -1e3f64..1e3,
    ) {
        let treated: Vec<f64> = data
            .running
            .iter()
            .zip(&draws)
            .map(|(&x, &u)| f64::from(u8::from(u < if x >= 0.0 { 0.8 } else { 0.2 })))
            .collect();
        let shift = if automatic { 0.0 } else { shift };
        let moved = Data {
            y: order.iter().map(|&i| scale * (data.y[i] + shift)).collect(),
            running: order.iter().map(|&i| data.running[i]).collect(),
        };
        let moved_treated: Vec<f64> = order.iter().map(|&i| treated[i]).collect();
        let moved_cov_type = match &cov_type {
            CovType::Cluster { .. } => clusters(order.iter().copied()),
            other => other.clone(),
        };
        let original = fit_with(&data, Some(&treated), settings(cov_type, automatic));
        prop_assume!(original.is_ok());
        let original = original.unwrap();
        let other = fit_with(&moved, Some(&moved_treated), settings(moved_cov_type, automatic));
        let other = other.unwrap();
        assert_same(&original, &other, scale)?;
        let (a, b) = (original.first_stage().unwrap(), other.first_stage().unwrap());
        for (a, b) in [(a.conventional, b.conventional), (a.robust, b.robust)] {
            let tolerance = 1e-6 * a.std_error.max(a.estimate.abs());
            prop_assert!((b.estimate - a.estimate).abs() <= tolerance);
            prop_assert!((b.std_error - a.std_error).abs() <= tolerance);
        }
    }
}
