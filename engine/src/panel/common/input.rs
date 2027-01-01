//! `PanelInput`（FEとREの入力データ）。
//!
//! `fe::FeInput`と`re::ReInput`はこの型の別名。被説明変数・説明変数の列と、パネル索引
//! （`PanelIndex`）を持つ。FEIVは列を役割で分けるので、別の型（`fe_iv::common::FeIvInput`）を持つ。

use super::cov_type::PanelEffects;
use super::error::PanelError;
use super::index::{EffectNames, PanelIndex};
use super::time_keys::TimeKeys;
use super::validation::validate_column_lengths;
use crate::shared::group_codes::GroupCodes;

/// FE・REの被説明変数・説明変数・パネル索引を保持する入力データ。
///
/// 変換（within変換・準偏差変換）前の生データを保持するだけの入れ物で、`Mat`を組み立てない。
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」）。コンストラクタで
/// 構築した後はgetter経由でのみアクセスする。
///
/// 効果の次元は`effects`の順で、1つ目が個体、2つ目があれば2-wayの時点（時間順のコード。
/// `panel-common.md`1.1節）、3つ目以降が高次元の固定効果（FEだけが使う）。2つ目の次元は
/// Driscoll-Kraay HACの時点列とは別物で、DKの時点は`PanelCovType::Dk.time`で別に渡す。
#[derive(Debug)]
pub struct PanelInput {
    /// 被説明変数（長さ`n`、行はパネルの観測順）。
    y: Vec<f64>,
    /// 説明変数（各列は長さ`n`）。変換前の生の値。
    x: Vec<Vec<f64>>,
    /// 説明変数名。`x`の列と対応する。
    x_names: Vec<String>,
    /// 被説明変数名。
    dep_var_name: String,
    /// 効果の各次元のコードと列名。
    index: PanelIndex,
}

impl PanelInput {
    /// 列ごとの`Vec<f64>`/`Vec<String>`から組み立てる。`time`はラベルの辞書順を時間順とみなす。
    ///
    /// # Errors
    /// 検査の順序は、各`x_columns`の行数（`y`との不一致は
    /// `PanelError::Common(CommonError::DimensionMismatch)`）、続いて`PanelIndex::new`の検査
    /// （`entity`・`time`の長さが`y`と一致しない場合は
    /// `PanelError::IdentifierDimensionMismatch`）。
    ///
    /// within変換・準偏差変換・singleton検出・分散ゼロ検証・バランスパネルの検証は行わない
    /// （いずれも`fit()`側が担う、`docs/spec/fe-spec.md`・`docs/spec/re-spec.md`）。
    ///
    /// # パニックについて
    /// `x_names.len() != x_columns.len()`の場合は`debug_assert!`でパニックする
    /// （`OlsInput::from_columns`と同じ理由: 呼び出し側`engine_pybind`の実装バグでしか
    /// 起こり得ない内部契約であり、実データに起因する`ValidationError`とは性質が異なる）。
    #[cfg(test)]
    pub(crate) fn from_columns(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        entity: &[String],
        time: Option<&[String]>,
        dep_var_name: String,
    ) -> Result<Self, PanelError> {
        Self::from_columns_ordered(
            y,
            x_columns,
            x_names,
            entity,
            time.map(|t| TimeKeys::lexicographic(t.to_vec())),
            dep_var_name,
        )
    }

    /// `from_columns`の`time`を、順序を持つ`TimeKeys`で受け取る版。時点の順序を
    /// ラベルの辞書順ではなく列の値の順序にしたい場合（整数・日付等）は、こちらを使う
    /// （`TimeKeys`のdoc参照）。`from_columns`はラベルの辞書順を時間順とみなす簡便版。
    ///
    /// # Errors
    /// `from_columns`と同じ。
    #[cfg(test)]
    pub(crate) fn from_columns_ordered(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        entity: &[String],
        time: Option<TimeKeys>,
        dep_var_name: String,
    ) -> Result<Self, PanelError> {
        Self::from_group_codes(
            y,
            x_columns,
            x_names,
            GroupCodes::from_labels(entity),
            time,
            dep_var_name,
        )
    }

    /// `from_columns_ordered`の`entity`を、コード化済みの`GroupCodes`で受け取る版。
    /// `engine_pybind`は、行ごとの`String`を作らずに`GroupCodes::from_factorized`で作ったコードを
    /// 渡す。`from_columns`/`from_columns_ordered`は、この関数にラベルから作ったコードを渡す
    /// 簡便版。
    ///
    /// `entity`はキー付き（`from_labels`/`from_factorized`）であること。固定効果のキーに使う。
    ///
    /// # Errors
    /// `from_columns`と同じ。加えて、`entity`がキー無しのコードの場合は`PanelError::Common`
    /// （`CommonError::Internal`、呼び出し側の実装誤り）。
    pub fn from_group_codes(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        entity: GroupCodes,
        time: Option<TimeKeys>,
        dep_var_name: String,
    ) -> Result<Self, PanelError> {
        let groups = std::iter::once(entity)
            .chain(time.map(TimeKeys::into_codes))
            .collect();
        Self::from_effect_groups(y, x_columns, x_names, groups, dep_var_name)
    }

    /// 効果の各次元のコード（`effects`の順、1つ以上）から組み立てる。1つ目が個体、2つ目が
    /// 2-wayの時点（時間順のコード。`TimeKeys::into_codes`）、3つ目以降が高次元の固定効果。
    /// `engine_pybind`は`effects`の列ごとに行ごとの`String`を作らずに作ったコードを渡す。
    /// 全てキー付き（`from_labels`/`from_factorized`）であること。固定効果のキーに使う。
    ///
    /// # Errors
    /// `from_columns`と同じ。次元の長さの検査は`effects`の先頭から順に行い、`groups`が空、または
    /// キー無しのコードを含む場合は`PanelError::Common`（`CommonError::Internal`、呼び出し側の
    /// 実装誤り）。
    pub fn from_effect_groups(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: Vec<String>,
        groups: Vec<GroupCodes>,
        dep_var_name: String,
    ) -> Result<Self, PanelError> {
        let index = Self::validated_index(y, x_columns, &x_names, groups)?;

        Ok(Self {
            y: y.to_vec(),
            x: x_columns.to_vec(),
            x_names,
            dep_var_name,
            index,
        })
    }

    /// [`Self::from_effect_groups`]と同じ検査・同じ結果で、`y`と`x_columns`を複製せず受け取る。
    /// 列が大きいとき（呼び出し側が一時的な列を作って渡すとき）に、複製の分のメモリを避ける。
    ///
    /// # Errors
    /// `from_effect_groups`と同じ。
    pub(crate) fn from_effect_groups_owned(
        y: Vec<f64>,
        x_columns: Vec<Vec<f64>>,
        x_names: Vec<String>,
        groups: Vec<GroupCodes>,
        dep_var_name: String,
    ) -> Result<Self, PanelError> {
        let index = Self::validated_index(&y, &x_columns, &x_names, groups)?;

        Ok(Self {
            y,
            x: x_columns,
            x_names,
            dep_var_name,
            index,
        })
    }

    /// `x_columns`の行数、続いて効果の各次元を検査して、索引を組み立てる。
    fn validated_index(
        y: &[f64],
        x_columns: &[Vec<f64>],
        x_names: &[String],
        groups: Vec<GroupCodes>,
    ) -> Result<PanelIndex, PanelError> {
        debug_assert_eq!(
            x_columns.len(),
            x_names.len(),
            "x_columns and x_names must have the same length"
        );
        validate_column_lengths(y.len(), x_columns)?;
        PanelIndex::new(y.len(), groups)
    }

    /// `columns`（`x`の列の添字）の列と、`effects`が使う次元（1-wayは個体だけ、2-wayは個体と時点）
    /// に絞った複製。REが分散成分推定の内部のFE推定に使う。2-wayで時点の次元が無ければ個体だけになる。
    /// 元の入力が検証済みなので、検査はしない。
    pub(crate) fn subset(&self, columns: &[usize], effects: PanelEffects) -> Self {
        let n_effects = match effects {
            PanelEffects::OneWay => 1,
            PanelEffects::TwoWay => 2,
        };
        Self {
            y: self.y.clone(),
            x: columns.iter().map(|&j| self.x[j].clone()).collect(),
            x_names: columns.iter().map(|&j| self.x_names[j].clone()).collect(),
            dep_var_name: self.dep_var_name.clone(),
            index: self.index.first_effects(n_effects),
        }
    }

    /// 効果の次元の列名を、`effects`の先頭から順に設定する（`engine_pybind`が`effects`の各要素を
    /// 渡す）。エラーの`column`に載るだけで、計算には影響しない。次元の数より多い名前は無視し、
    /// 足りない次元は既定の名前のまま。
    pub fn with_effect_names(mut self, names: Vec<String>) -> Self {
        self.index = self.index.with_effect_names(names);
        self
    }

    /// 効果の次元の列名。
    pub(crate) fn effect_names(&self) -> &EffectNames {
        self.index.effect_names()
    }

    /// 効果の次元の数（`effects`の長さ）。
    pub fn n_effects(&self) -> usize {
        self.index.n_effects()
    }

    /// 効果の各次元の整数コード（`effects`の順）。
    pub(crate) fn effect_codes(&self) -> &[GroupCodes] {
        self.index.effect_codes()
    }

    /// 1つ目の次元（`entity`）の整数コード。
    pub(crate) fn entity_codes(&self) -> &GroupCodes {
        self.index.entity_codes()
    }

    /// ユニークなエンティティ数。
    pub fn n_entities(&self) -> usize {
        self.index.n_entities()
    }

    /// 2つ目の次元（`time`）の整数コード（時間順。`time`が無ければ`None`）。
    /// 2-wayまでの固定効果専用で、3つ目以降の次元は含まない。
    pub(crate) fn time_codes(&self) -> Option<&GroupCodes> {
        self.effect_codes().get(1)
    }

    /// 被説明変数（長さ`n`）。
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// 説明変数（各列は長さ`n`）。
    pub fn x(&self) -> &[Vec<f64>] {
        &self.x
    }

    /// 説明変数名。`x()`の列と対応する。
    pub fn x_names(&self) -> &[String] {
        &self.x_names
    }

    /// ユニークなエンティティのラベル（コード順＝辞書順）。
    pub fn entity_labels(&self) -> &[String] {
        self.index.entity_labels()
    }

    /// 時点のラベル（時間順）。`time`が無ければ`None`。
    pub fn time_periods(&self) -> Option<&[String]> {
        self.time_codes().map(GroupCodes::keys)
    }

    /// 被説明変数名。
    pub fn dep_var_name(&self) -> &str {
        &self.dep_var_name
    }

    /// 観測数 n
    pub fn nobs(&self) -> usize {
        self.y.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::error::PanelDimension;
    use super::super::test_support::*;
    use super::*;
    use crate::shared::error::CommonError;

    #[test]
    fn from_columns_builds_one_way_input() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let x1 = vec![10.0, 20.0, 30.0, 40.0];
        let entity = labels(&["a", "a", "b", "b"]);

        let input = PanelInput::from_columns(
            &y,
            std::slice::from_ref(&x1),
            vec!["x1".to_string()],
            &entity,
            None,
            "y".to_string(),
        )
        .unwrap();

        assert_eq!(input.y(), &y);
        assert_eq!(input.x(), &[x1]);
        assert_eq!(input.x_names(), &["x1".to_string()]);
        // ユニークなラベルを辞書順（コード順）に並べたもの。
        assert_eq!(input.entity_labels(), ["a", "b"]);
        assert_eq!(input.time_periods(), None);
        assert_eq!(input.n_effects(), 1);
        assert_eq!(input.dep_var_name(), "y");
        assert_eq!(input.nobs(), 4);
        assert_eq!(input.n_entities(), 2);
    }

    #[test]
    fn from_group_codes_matches_from_columns_and_requires_entity_keys() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let x = vec![vec![1.0, 2.0, 3.0, 5.0]];
        let entity = labels(&["a", "a", "b", "b"]);

        let from_strings = PanelInput::from_columns(
            &y,
            &x,
            vec!["x1".to_string()],
            &entity,
            None,
            "y".to_string(),
        )
        .unwrap();
        let from_codes = PanelInput::from_group_codes(
            &y,
            &x,
            vec!["x1".to_string()],
            GroupCodes::from_factorized(vec![1, 1, 0, 0], &["b", "a"]).unwrap(),
            None,
            "y".to_string(),
        )
        .unwrap();
        assert_eq!(from_codes.entity_labels(), from_strings.entity_labels());
        assert_eq!(from_codes.n_entities(), 2);

        // キー無しのコードは固定効果のキーが作れないため受け付けない。
        let keyless = GroupCodes::from_labels_without_keys(&entity);
        assert!(matches!(
            PanelInput::from_group_codes(
                &y,
                &x,
                vec!["x1".to_string()],
                keyless,
                None,
                "y".to_string()
            ),
            Err(PanelError::Common(CommonError::Internal { .. }))
        ));
        // 行数の食い違いは`IdentifierDimensionMismatch`。
        assert!(matches!(
            PanelInput::from_group_codes(
                &y,
                &x,
                vec!["x1".to_string()],
                GroupCodes::from_labels(&labels(&["a", "b"])),
                None,
                "y".to_string()
            ),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::ENTITY,
                ..
            })
        ));
    }

    /// エラーの優先順位: 次元の食い違い（`y`↔各`x`列、`entity`の行数、`time`の行数）が先で、
    /// `entity`がキー無しであることの拒否は最後。
    #[test]
    fn from_group_codes_reports_dimension_mismatches_before_missing_entity_keys() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let x = vec![vec![1.0, 2.0, 3.0, 5.0]];
        let keyless = |values: &[&str]| GroupCodes::from_labels_without_keys(&labels(values));

        // `time`の行数の食い違い（`entity`は正しい長さでキー付き）。
        assert!(matches!(
            PanelInput::from_group_codes(
                &y,
                &x,
                vec!["x1".to_string()],
                GroupCodes::from_labels(&labels(&["a", "a", "b", "b"])),
                Some(TimeKeys::lexicographic(labels(&["1", "2"]))),
                "y".to_string()
            ),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::TIME,
                ..
            })
        ));
        // キー無しで、かつ`entity`の行数も食い違う: 行数のエラーが先。
        assert!(matches!(
            PanelInput::from_group_codes(
                &y,
                &x,
                vec!["x1".to_string()],
                keyless(&["a", "b"]),
                None,
                "y".to_string()
            ),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::ENTITY,
                ..
            })
        ));
        // `x`の列の行数の食い違いは、`entity`の検証より先。
        assert!(matches!(
            PanelInput::from_group_codes(
                &y,
                &[vec![1.0, 2.0]],
                vec!["x1".to_string()],
                keyless(&["a", "b"]),
                None,
                "y".to_string()
            ),
            Err(PanelError::Common(CommonError::DimensionMismatch { .. }))
        ));
    }

    /// x列 → 効果の各次元の長さ（先頭から）→ 各次元のキー、の順に最初の違反を返す。
    #[test]
    fn from_effect_groups_reports_the_first_failing_check_in_order() {
        let y = [1.0, 2.0, 3.0];
        let build = |x: Vec<f64>, groups: &[&GroupCodes]| {
            PanelInput::from_effect_groups(
                &y,
                &[x],
                labels(&["x"]),
                groups.iter().map(|&g| g.clone()).collect(),
                "y".to_string(),
            )
            .map(drop)
        };
        let entity = GroupCodes::from_labels(&labels(&["a", "a", "b"]));
        let time = GroupCodes::from_labels(&labels(&["1", "2", "1"]));
        assert_eq!(build(vec![1.0, 2.0, 3.0], &[&entity, &time]), Ok(()));

        // すべて同時に崩れていればx列の不一致が先に返る。
        let short_entity = GroupCodes::from_labels(&labels(&["a", "b"]));
        let short_time = GroupCodes::from_labels(&labels(&["1"]));
        let keyless = GroupCodes::from_labels_without_keys(&labels(&["a", "a"]));
        assert_eq!(
            build(vec![1.0], &[&keyless, &short_time]),
            Err(CommonError::DimensionMismatch {
                y_rows: 3,
                x_rows: 1
            }
            .into())
        );
        assert_eq!(
            build(vec![1.0; 3], &[&short_entity, &short_time]),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::ENTITY,
                y_rows: 3,
                other_rows: 2
            })
        );
        assert_eq!(
            build(vec![1.0; 3], &[&entity, &short_time]),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::TIME,
                y_rows: 3,
                other_rows: 1
            })
        );
        // 3つ目以降の次元も長さを検査し、次元の番号で報告する。
        assert_eq!(
            build(vec![1.0; 3], &[&entity, &time, &short_entity]),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::new(2),
                y_rows: 3,
                other_rows: 2
            })
        );
        // キー無しのentityでtimeの長さも合っていなければ、キー検査は最後なのでtimeの不一致が先。
        let keyless_full = GroupCodes::from_labels_without_keys(&labels(&["a", "a", "b"]));
        assert_eq!(
            build(vec![1.0; 3], &[&keyless_full, &short_time]),
            Err(PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::TIME,
                y_rows: 3,
                other_rows: 1
            })
        );
        assert!(matches!(
            build(vec![1.0; 3], &[&keyless_full]),
            Err(PanelError::Common(CommonError::Internal { .. }))
        ));
        // どの次元のキー無しも拒否する。
        assert!(matches!(
            build(vec![1.0; 3], &[&entity, &keyless_full]),
            Err(PanelError::Common(CommonError::Internal { .. }))
        ));
        // 次元が1つも無い入力は呼び出し側の実装誤り。
        assert!(matches!(
            build(vec![1.0; 3], &[]),
            Err(PanelError::Common(CommonError::Internal { .. }))
        ));
    }

    #[test]
    fn from_columns_builds_two_way_input() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let entity = labels(&["a", "a", "b", "b"]);
        let time = labels(&["2020", "2021", "2020", "2021"]);

        let input = PanelInput::from_columns(
            &y,
            &[vec![1.0, 1.0, 1.0, 1.0]],
            vec!["x1".to_string()],
            &entity,
            Some(&time),
            "y".to_string(),
        )
        .unwrap();

        // 時点は`lexicographic`（ラベルの辞書順）。行数と、ユニークなラベルの時間順を確認する。
        let (Some(time_codes), Some(periods)) = (input.time_codes(), input.time_periods()) else {
            panic!("time codes must be set");
        };
        assert_eq!(input.n_effects(), 2);
        assert_eq!(time_codes.nobs(), 4);
        assert_eq!(periods, ["2020", "2021"]);
    }

    #[test]
    fn from_columns_with_no_regressors_succeeds() {
        // OLSと異なり説明変数0個でも入力自体は構築できる（推定可能性の検証は
        // `fit()`側の責務、`IvInput`が識別可能性を検証しないのと同じ層分け）。
        let y = [1.0, 2.0];
        let entity = labels(&["a", "b"]);

        let input =
            PanelInput::from_columns(&y, &[], vec![], &entity, None, "y".to_string()).unwrap();

        assert!(input.x().is_empty());
        assert!(input.x_names().is_empty());
    }

    #[test]
    fn from_columns_returns_dimension_mismatch_on_mismatched_x_column_length() {
        let y = [1.0, 2.0, 3.0];
        let x1 = vec![10.0, 20.0]; // yより短い
        let entity = labels(&["a", "b", "c"]);

        let result = PanelInput::from_columns(
            &y,
            &[x1],
            vec!["x1".to_string()],
            &entity,
            None,
            "y".to_string(),
        );

        assert_eq!(
            result.unwrap_err(),
            PanelError::Common(CommonError::DimensionMismatch {
                y_rows: 3,
                x_rows: 2,
            })
        );
    }

    #[test]
    fn from_columns_returns_identifier_dimension_mismatch_for_entity() {
        let y = [1.0, 2.0, 3.0];
        let entity = labels(&["a", "b"]); // yより短い

        let result = PanelInput::from_columns(&y, &[], vec![], &entity, None, "y".to_string());

        assert_eq!(
            result.unwrap_err(),
            PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::ENTITY,
                y_rows: 3,
                other_rows: 2,
            }
        );
    }

    #[test]
    fn from_columns_returns_identifier_dimension_mismatch_for_time() {
        let y = [1.0, 2.0, 3.0];
        let entity = labels(&["a", "b", "c"]);
        let time = labels(&["2020", "2021"]); // yより短い

        let result =
            PanelInput::from_columns(&y, &[], vec![], &entity, Some(&time), "y".to_string());

        assert_eq!(
            result.unwrap_err(),
            PanelError::IdentifierDimensionMismatch {
                dimension: PanelDimension::TIME,
                y_rows: 3,
                other_rows: 2,
            }
        );
    }

    #[test]
    fn from_columns_with_zero_observations_succeeds() {
        // n=0（y/entity/timeすべて空）でも次元は一致しているため入力自体の構築は
        // 成功する。推定可能性の検証（n<=kの類）は`fit()`側の責務であり、`from_columns`は
        // 次元検証のみを行う設計であることを明示するための境界値テスト
        // （`.claude/rules/testing-policy.md`「境界値・悪条件」）。
        let input =
            PanelInput::from_columns(&[], &[], vec![], &[], Some(&[]), "y".to_string()).unwrap();

        assert_eq!(input.nobs(), 0);
        assert_eq!(input.time_codes().map(GroupCodes::nobs), Some(0));
    }

    #[test]
    #[should_panic(expected = "x_columns and x_names must have the same length")]
    fn from_columns_panics_on_mismatched_names_arity() {
        let y = [1.0, 2.0];
        let entity = labels(&["a", "b"]);
        let _ = PanelInput::from_columns(
            &y,
            &[vec![1.0, 2.0]],
            vec![], // x_columnsは1列だがx_namesは0個
            &entity,
            None,
            "y".to_string(),
        );
    }

    #[test]
    fn subset_keeps_the_chosen_columns_and_the_dimensions_of_the_effects() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let x = vec![
            vec![1.0, 2.0, 3.0, 5.0],
            vec![7.0, 7.0, 8.0, 8.0],
            vec![2.0, 4.0, 1.0, 3.0],
        ];
        let input = PanelInput::from_columns(
            &y,
            &x,
            labels(&["x1", "x2", "x3"]),
            &labels(&["a", "a", "b", "b"]),
            Some(&labels(&["1", "2", "1", "2"])),
            "y".to_string(),
        )
        .unwrap()
        .with_effect_names(labels(&["firm", "year"]));

        let one_way = input.subset(&[0, 2], PanelEffects::OneWay);
        assert_eq!(one_way.y(), &y);
        assert_eq!(one_way.x(), &[x[0].clone(), x[2].clone()]);
        assert_eq!(one_way.x_names(), labels(&["x1", "x3"]).as_slice());
        assert_eq!(one_way.dep_var_name(), "y");
        assert_eq!(one_way.n_effects(), 1);
        assert_eq!(one_way.entity_codes(), input.entity_codes());
        assert_eq!(one_way.effect_names().get(PanelDimension::ENTITY), "firm");

        let two_way = input.subset(&[], PanelEffects::TwoWay);
        assert!(two_way.x().is_empty());
        assert_eq!(two_way.n_effects(), 2);
        assert_eq!(two_way.time_periods(), input.time_periods());
        assert_eq!(two_way.effect_names().get(PanelDimension::TIME), "year");

        // 時点の次元が無ければ、2-wayを指定しても個体だけになる。
        assert_eq!(one_way.subset(&[0], PanelEffects::TwoWay).n_effects(), 1);
    }
}
