//! パネル入力の次元検証と、within変換の前後に行う事前検証（singleton・分散ゼロ・バランス・時間変化）。

use super::error::{ColumnRole, PanelDimension, PanelError};
use super::index::EffectNames;
use super::transform::WithinTransform;
use crate::shared::error::CommonError;
use crate::shared::group_codes::GroupCodes;
use crate::shared::validation as shared_validation;
use crate::shared::validation::{
    column_is_zero_variance, column_is_zero_variance_with_noise, has_no_variation,
};

/// `confidence_level`が`(0, 1)`の範囲外（NaNを含む）ならエラーにする。FE・RE・FEIVの`fit`が、他のどの
/// 検査より先（`tol`・`max_iter`より前。吸収する次元の解決は除く）に呼ぶ。回帰の失敗を包む[`PanelError::WithinRegressionFailed`]で返す
/// （`stage_allowed=false`の`code`なので`stage`は付かない）。
///
/// # Errors
/// `confidence_level`が範囲外: `CommonError::InvalidConfidenceLevel`
pub(crate) fn validate_confidence_level(confidence_level: f64) -> Result<(), PanelError> {
    shared_validation::validate_confidence_level(confidence_level).map_err(|source| {
        PanelError::WithinRegressionFailed {
            source: source.into(),
        }
    })
}

/// `columns`の各列の長さが被説明変数の長さ`y_rows`と一致することを確かめる
/// （不一致は`CommonError::DimensionMismatch`）。
pub(crate) fn validate_column_lengths(
    y_rows: usize,
    columns: &[Vec<f64>],
) -> Result<(), PanelError> {
    for col in columns {
        if col.len() != y_rows {
            return Err(CommonError::DimensionMismatch {
                y_rows,
                x_rows: col.len(),
            }
            .into());
        }
    }
    Ok(())
}

/// パネルの索引（効果の各次元`groups`、`effects`の順）が観測数`nobs`と整合することを確かめる。
/// 検査の順序は、各次元の長さ（`PanelError::IdentifierDimensionMismatch`。先頭から見て最初の不一致）、
/// 各次元がキーを持つか（`require_effect_keys`）。`groups`が空の場合は呼び出し側の実装誤り
/// （`CommonError::Internal`）。
pub(crate) fn validate_panel_index(nobs: usize, groups: &[&GroupCodes]) -> Result<(), PanelError> {
    if groups.is_empty() {
        return Err(CommonError::internal("effects must have at least one dimension").into());
    }
    for (index, group) in groups.iter().enumerate() {
        if group.nobs() != nobs {
            return Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::new(index),
                y_rows: nobs,
                other_rows: group.nobs(),
            });
        }
    }
    groups
        .iter()
        .try_for_each(|group| require_effect_keys(group))
}

/// 効果の次元のコードがキー（`keys()`）を持つことを確かめる。固定効果のキーに使うため、
/// キー無しのコード（`GroupCodes::from_*_without_keys`）は受け付けない。
fn require_effect_keys(group: &GroupCodes) -> Result<(), PanelError> {
    if !group.has_keys() {
        return Err(CommonError::internal(
            "effect codes must carry keys (build them with GroupCodes::from_labels or \
             GroupCodes::from_factorized)",
        )
        .into());
    }
    Ok(())
}

/// 効果の各次元`groups`（`effects`の順）に観測数1のグループがないことを検証する（`fe-spec.md`1章）。
/// 先頭の次元から順に検査し、複数の次元に該当するsingletonがあれば先の次元を報告する。
/// 列名は`names`から引く。エラーには、観測数1のグループを取り除くことを繰り返したときに落ちる行の総数
/// （`n_dropped_rows`）を載せる。
///
/// # Errors
/// 観測数1のグループが見つかった場合は`PanelError::SingletonGroup`（該当する`dimension`を含む）。
pub(crate) fn ensure_no_singleton_groups(
    names: &EffectNames,
    groups: &[&GroupCodes],
) -> Result<(), PanelError> {
    let found = groups.iter().enumerate().find_map(|(index, group)| {
        let dimension = PanelDimension::new(index);
        first_singleton_group(dimension, names.get(dimension), group)
    });
    match found {
        None => Ok(()),
        Some((dimension, column, group_id)) => Err(PanelError::SingletonGroup {
            dimension,
            column,
            group_id,
            n_dropped_rows: rows_dropped_by_repeated_removal(groups),
        }),
    }
}

/// within変換後の各列に分散ゼロの列がないことを検証する（`fe-spec.md`1章）。`names`・
/// `originals`・`transformed`は同じ列順・同じ列数で、列ごとに同じ長さを持つ（`engine`内の
/// 内部契約であり、ユーザー入力起因ではない。リリースビルドで`zip`が黙って短い方へ切り詰める
/// 事態を避けるため`debug_assert_eq!`ではなく`assert_eq!`で守る）。
///
/// # Errors
/// 分散ゼロの列が見つかった場合は`PanelError::ZeroVarianceAfterDemeaning`。該当する列を全て
/// `names`の順に`columns`へ入れる（全列を走査する）。`noise`は変換が残す誤差の相対的な大きさ
/// （閉形式の変換は0。`column_is_zero_variance_with_noise`参照）。
pub(crate) fn ensure_no_zero_variance_columns(
    role: ColumnRole,
    names: &[String],
    originals: &[Vec<f64>],
    transformed: &[Vec<f64>],
    noise: f64,
) -> Result<(), PanelError> {
    assert_eq!(
        names.len(),
        originals.len(),
        "names must have one entry per original column"
    );
    assert_eq!(
        originals.len(),
        transformed.len(),
        "transformed must have the same number of columns as the original columns"
    );
    let mut columns = Vec::new();
    for ((name, original), transformed) in names.iter().zip(originals).zip(transformed) {
        assert_eq!(
            original.len(),
            transformed.len(),
            "transformed column '{name}' must have the same length as the original column"
        );
        if column_is_zero_variance_with_noise(original, transformed, noise) {
            columns.push(name.clone());
        }
    }
    if columns.is_empty() {
        Ok(())
    } else {
        Err(PanelError::ZeroVarianceAfterDemeaning { role, columns })
    }
}

/// `columns`に、生の値が全ての行で（丸め誤差を除いて）同じ列がないことを検証する（`has_no_variation`）。
/// 固定効果を除く前に調べるので、within変換後の分散ゼロ（[`ensure_no_zero_variance_columns`]）とは
/// 別のエラーにする。`names`と`columns`は同じ列数（`engine`内の内部契約のため`assert_eq!`で守る）。
///
/// # Errors
/// 該当する列があれば`PanelError::RegressorConstant`。該当する列を全て`names`の順に`columns`へ入れる。
pub(crate) fn ensure_no_constant_columns<C: AsRef<[f64]>>(
    role: ColumnRole,
    names: &[String],
    columns: &[C],
) -> Result<(), PanelError> {
    assert_eq!(
        names.len(),
        columns.len(),
        "names must have one entry per column"
    );
    let constant: Vec<String> = names
        .iter()
        .zip(columns)
        .filter(|(_, column)| has_no_variation(column.as_ref()))
        .map(|(name, _)| name.clone())
        .collect();
    if constant.is_empty() {
        Ok(())
    } else {
        Err(PanelError::RegressorConstant {
            role,
            columns: constant,
        })
    }
}

/// `ids`（`entity`または`time`の列）で、観測順に最初に現れる観測数1のグループ
/// （次元・列名・グループのID）。複数あれば最初の1つだけを返す。観測数は`FeInput`の構築時に作ったコード
/// （`GroupCodes::counts`）をそのまま使う。
fn first_singleton_group(
    dimension: PanelDimension,
    column: &str,
    ids: &GroupCodes,
) -> Option<(PanelDimension, String, String)> {
    ids.codes()
        .iter()
        .find(|&&c| ids.counts()[c] == 1)
        .map(|&c| (dimension, column.to_string(), ids.keys()[c].clone()))
}

/// 観測数1のグループを取り除くことを、新しいsingletonが現れなくなるまで繰り返したときに落ちる行の総数。
///
/// 1つの次元だけなら観測数1のグループの数。複数の次元では、ある次元のsingletonを落とすと別の次元の
/// グループが観測数1になる連鎖を含む。各行を最大1回落とすので`O(n·K)`（`K`は次元の数）。
fn rows_dropped_by_repeated_removal(groups: &[&GroupCodes]) -> usize {
    match groups {
        [only] => only.counts().iter().filter(|&&c| c == 1).count(),
        _ => rows_dropped_across_dimensions(groups),
    }
}

/// [`rows_dropped_by_repeated_removal`]の、次元が複数あるときの連鎖の計算。
fn rows_dropped_across_dimensions(groups: &[&GroupCodes]) -> usize {
    let Some(first) = groups.first() else {
        return 0;
    };
    let rows_of: Vec<_> = groups.iter().map(|group| group.group_indices()).collect();
    let mut alive = vec![true; first.nobs()];
    // 次元ごとの、まだ落ちていない行の数。
    let mut left: Vec<Vec<usize>> = groups.iter().map(|group| group.counts().to_vec()).collect();
    // (次元, グループ)。
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for (dim, counts) in left.iter().enumerate() {
        for (g, &c) in counts.iter().enumerate() {
            if c == 1 {
                stack.push((dim, g));
            }
        }
    }
    let mut dropped = 0;
    while let Some((dim, g)) = stack.pop() {
        if left[dim][g] != 1 {
            continue;
        }
        let Some(&row) = rows_of[dim].rows(g).iter().find(|&&r| alive[r]) else {
            continue;
        };
        alive[row] = false;
        dropped += 1;
        for (other, group) in groups.iter().enumerate() {
            let code = group.codes()[row];
            left[other][code] -= 1;
            // 落とした行の次元自身は0になるので積まれない。
            if left[other][code] == 1 {
                stack.push((other, code));
            }
        }
    }
    dropped
}

/// `entity` × `time`の全組合せが過不足なく1回ずつ現れるか（バランスパネルか）。閉形式の2段階変換と
/// バランス用のレバレッジ（`1/T_i + 1/N_t − 1/n`）を使ってよい条件。
///
/// 同じ組合せが複数の行に現れる入力も正当で（`effects`の列は州と郡のような組合せでもよい）、
/// その場合は組合せが欠けるので、バランスではなく不均衡として交互射影で扱う。行数が
/// `N × T`でなければその時点で不均衡。一致するときだけ、グリッドのセル（`entity`コード×
/// `n_periods`+`time`コード、`n`個の`bool`）を一度ずつ埋めて、重複があれば不均衡とする。
///
/// `entity.nobs() == time.nobs()`は`FeInput::from_group_codes`が保証している契約。
pub(crate) fn covers_every_combination(entity: &GroupCodes, time: &GroupCodes) -> bool {
    debug_assert_eq!(
        entity.nobs(),
        time.nobs(),
        "entity and time must have the same length (FeInput contract)"
    );
    let n_periods = time.n_groups();
    if entity.nobs() != entity.n_groups().saturating_mul(n_periods) {
        return false;
    }
    let mut filled = vec![false; entity.nobs()];
    entity
        .codes()
        .iter()
        .zip(time.codes())
        .all(|(&e, &t)| !std::mem::replace(&mut filled[e * n_periods + t], true))
}

/// `x`の各列のうち、1-way within変換（`entity`でθ=1のquasi-demean）後に分散がある列
/// （時間変化のある列）の添字を昇順で返す。分散ゼロの判定は
/// `validate_no_zero_variance_regressors`と同じ`column_is_zero_variance`（相対閾値）を使うため、
/// ここで時間変化ありと判定された列は、そのままFEに渡しても分散ゼロで拒否されない。
///
/// REが時間不変の列を許容するために使う（`re-spec.md`3.1節）。FEの`fit()`は分散ゼロの列を
/// 拒否する設計のままで、この関数は拒否の代わりに「FEに渡す列を選ぶ」ために同じ判定を使う。
pub(crate) fn time_varying_regressor_indices(x: &[Vec<f64>], entity: &GroupCodes) -> Vec<usize> {
    let within = WithinTransform::one_way(entity);
    x.iter()
        .enumerate()
        .filter(|(_, original)| !column_is_zero_variance(original, &within.apply(original)))
        .map(|(j, _)| j)
        .collect()
}

/// 2-way within変換後に分散がある列の添字を昇順で返す（`time_varying_regressor_indices`の
/// 2-way版）。2-wayのwithin変換は「entityでquasi-demean→timeでquasi-demean」の2段階
/// （`within_transform_two_way`）で、バランスパネルで閉形式の二重デミーニングと一致する。
/// 時点間でのみ（個体間でのみ）変わる列は2-way within変換後に全ゼロ列になり、時間不変の列と
/// 同じく「分散ゼロ」と判定される。
///
/// **バランスパネル専用**（呼び出し側が`covers_every_combination`で確かめる。不均衡だと2段階適用は
/// 二重デミーニングと一致しないので、REは`variance_two_way.rs`で交互射影の値から判定する）。
pub(crate) fn two_way_time_varying_regressor_indices(
    x: &[Vec<f64>],
    entity: &GroupCodes,
    time: &GroupCodes,
) -> Vec<usize> {
    let within = WithinTransform::two_way(entity, time);
    x.iter()
        .enumerate()
        .filter(|(_, original)| !column_is_zero_variance(original, &within.apply(original)))
        .map(|(j, _)| j)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    #[test]
    #[should_panic(expected = "names must have one entry per original column")]
    fn ensure_no_zero_variance_columns_panics_when_names_are_fewer_than_columns() {
        let originals = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let transformed = originals.clone();
        let _ = ensure_no_zero_variance_columns(
            ColumnRole::X,
            &["x1".to_string()],
            &originals,
            &transformed,
            0.0,
        );
    }

    #[test]
    fn ensure_no_zero_variance_columns_reports_every_offending_column_in_name_order() {
        let names = ["a", "b", "c", "d"].map(String::from);
        let originals = vec![
            vec![1.0, 2.0, 3.0],
            vec![5.0, 5.0, 5.0],
            vec![7.0, 8.0, 9.0],
            vec![2.0, 2.0, 2.0],
        ];
        // 変換後の列。`b`と`d`だけが全行で同じ値になる。
        let transformed = vec![
            vec![-1.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![-1.0, 0.0, 1.0],
            vec![0.0, 0.0, 0.0],
        ];
        assert_eq!(
            ensure_no_zero_variance_columns(ColumnRole::X, &names, &originals, &transformed, 0.0),
            Err(PanelError::ZeroVarianceAfterDemeaning {
                role: ColumnRole::X,
                columns: vec!["b".to_string(), "d".to_string()],
            })
        );
        assert_eq!(
            ensure_no_zero_variance_columns(
                ColumnRole::X,
                &names[..1],
                &originals[..1],
                &transformed[..1],
                0.0
            ),
            Ok(())
        );
    }

    #[test]
    fn ensure_no_constant_columns_reports_every_constant_column_in_name_order() {
        let names = ["a", "b", "c", "d"].map(String::from);
        let columns = vec![
            vec![1.0, 2.0, 3.0],
            vec![5.0, 5.0, 5.0],
            vec![7.0, 8.0, 9.0],
            vec![2.0, 2.0, 2.0],
        ];
        assert_eq!(
            ensure_no_constant_columns(ColumnRole::XEndog, &names, &columns),
            Err(PanelError::RegressorConstant {
                role: ColumnRole::XEndog,
                columns: vec!["b".to_string(), "d".to_string()],
            })
        );
        assert_eq!(
            ensure_no_constant_columns(ColumnRole::X, &names[..1], &columns[..1]),
            Ok(())
        );
        assert_eq!(
            ensure_no_constant_columns::<Vec<f64>>(ColumnRole::X, &[], &[]),
            Ok(())
        );
    }

    #[test]
    #[should_panic(expected = "names must have one entry per column")]
    fn ensure_no_constant_columns_panics_when_names_are_fewer_than_columns() {
        let columns = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let _ = ensure_no_constant_columns(ColumnRole::X, &["x1".to_string()], &columns);
    }

    #[test]
    #[should_panic(expected = "names must have one entry per column")]
    fn ensure_no_constant_columns_panics_when_names_are_more_than_columns() {
        let columns = vec![vec![1.0, 2.0, 3.0]];
        let names = ["x1", "x2"].map(String::from);
        let _ = ensure_no_constant_columns(ColumnRole::X, &names, &columns);
    }

    #[test]
    fn ensure_no_zero_variance_columns_reports_all_columns_and_accepts_no_columns() {
        let names = ["b", "a"].map(String::from);
        let originals = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let transformed = vec![vec![0.0; 3], vec![0.0; 3]];
        // 全列が該当するときは、渡した順（名前の昇順ではない）で全て返す。
        assert_eq!(
            ensure_no_zero_variance_columns(ColumnRole::X, &names, &originals, &transformed, 0.0),
            Err(PanelError::ZeroVarianceAfterDemeaning {
                role: ColumnRole::X,
                columns: vec!["b".to_string(), "a".to_string()],
            })
        );
        assert_eq!(
            ensure_no_zero_variance_columns(ColumnRole::X, &[], &[], &[], 0.0),
            Ok(())
        );
    }

    #[test]
    fn two_way_time_varying_indices_drop_columns_explained_by_the_two_effects() {
        // 2個体×3時点のバランスパネル。
        let entity = codes(&["a", "a", "a", "b", "b", "b"]);
        let time = codes(&["1", "2", "3", "1", "2", "3"]);
        let interaction = [1.0, 4.0, 2.0, 7.0, 3.0, 5.0];
        let x = vec![
            vec![2.0, 2.0, 2.0, 9.0, 9.0, 9.0], // 個体だけで変わる
            vec![1.0, 5.0, 6.0, 1.0, 5.0, 6.0], // 時点だけで変わる
            vec![3.0; 6],                       // 定数
            // 個体の効果（0.1・0.7）と時点の効果（0.1・0.2・0.4）の和。変換後に丸め誤差が残るが、
            // 相対閾値で分散ゼロになる
            vec![0.2, 0.3, 0.5, 0.8, 0.9, 1.1],
            interaction.to_vec(),
            // 値が小さくても、変化があれば残る
            interaction.iter().map(|v| v * 1e-12).collect(),
        ];

        assert_eq!(
            two_way_time_varying_regressor_indices(&x, &entity, &time),
            vec![4, 5]
        );
        // 1-wayは時点の効果を引かないので、時点だけで変わる列と和の列も残る。
        assert_eq!(
            time_varying_regressor_indices(&x, &entity),
            vec![1, 3, 4, 5]
        );
    }
}
