//! 全手法で共有する、列名レベルの入力バリデーション（`ValidationError`）。
//!
//! `.claude/rules/rust-style.md`「全手法で共有するロジックは系統ディレクトリの外、
//! `shared/`に置く」の方針、`column_extraction/`と同じ位置づけ。
//!
//! OLS/WLS/Logit等の`fit`/`build_*_input`冒頭で共通に行うバリデーション（xが空・
//! yやweight等のロール間の重複・x内の重複・`include_intercept=true`時の`"const"`列衝突）
//! をここに置く。
//! `validate_common_roles`は、このうち`x`が空・`y`と`x`の重複・`x`内の重複・
//! `const`衝突の4つを決まった順序でまとめて呼ぶ束ねるヘルパー。`weight`を持つWLSは、
//! `y`と`weight`の重複を`y`と`x`の重複の次に足した`validate_weighted_roles`を使う。
//!
//! `cov_type`/`method`文字列のパースはここに含めない（戻り値の型が系統ごとに異なる
//! ため。`engine::linear::ols::CovType`は`Hc2`/`Hc3`/`Hac`を持つが
//! `engine::nonlinear::common::CovType`にはなく代わりに`Opg`を持つ、`method`は
//! nonlinear系統にしかない。無理に共通化すると複雑度が上がるだけのため、系統ごとに持つ）。

use std::collections::HashSet;

use pyo3::PyResult;

use engine::shared::error::{ClusterSetting, CommonError};
use engine::shared::error_catalog::{ErrorCode, ParamValue};

use super::errors::{to_pyerr, user_error};

/// `validate_no_duplicate_roles`に渡す1ロール分の値。単一列（`y`/`weight`等）と
/// 複数列（`x`/`x_exog`/`instruments`等）の両方を同じ関数で扱えるようにするための
/// 判別共用体（IVの`instruments`が`x_exog`/`x_endog`という複数列ロールと
/// 重複していないかも検証する必要があるため）。
pub enum RoleValue<'a> {
    /// `y`/`weight`のような単一列ロール。
    Single(&'a str),
    /// `x`/`x_exog`/`x_endog`/`instruments`のような複数列ロール。
    Multi(&'a [String]),
}

/// 複数列ロール（`x`/`x_endog`/`instruments`等）が空リストでないことを検証する。
/// `role_name`はエラーメッセージに使う。
///
/// ロールごとに空を許すかが違う（IVの`x_exog`は空でもよいが、`x_endog`/`instruments`は
/// 空を許さない）ため、`validate_no_duplicate_within_role`と同じくロール名を引数で受ける。
/// OLS/WLS/Logit/Probit/Tobitは`role_name="x"`で呼ぶ。
pub fn validate_role_non_empty(role_name: &str, columns: &[String]) -> PyResult<()> {
    if columns.is_empty() {
        return Err(user_error(
            ErrorCode::RoleEmpty,
            vec![("argument", ParamValue::from(role_name))],
        ));
    }
    Ok(())
}

/// 単一の複数列ロール（`x`/`x_exog`/`x_endog`/`instruments`等）の内部に、重複した列名が
/// 無いことを検証する。`role_name`はエラーメッセージに使う。
///
/// IVの`x_exog`/`x_endog`/`instruments`という3つの複数列ロールそれぞれで同じ検証が
/// 必要なため、ロール名を引数で受ける。OLS/WLS/Logit/Probitは`role_name="x"`で呼ぶ
/// （`role_name`は`ROLE_*`の`argument`になる）。
pub fn validate_no_duplicate_within_role(role_name: &str, columns: &[String]) -> PyResult<()> {
    let mut seen = HashSet::new();
    for name in columns {
        if !seen.insert(name) {
            return Err(user_error(
                ErrorCode::RoleDuplicateColumn,
                vec![
                    ("column", ParamValue::from(name.as_str())),
                    ("argument", ParamValue::from(role_name)),
                ],
            ));
        }
    }
    Ok(())
}

/// `include_intercept=true`のとき、単一の複数列ロール（`x`/`x_exog`/`x_endog`/
/// `instruments`等）に`"const"`という列名が含まれていないことを検証する
/// （自動追加する定数項名との衝突を防ぐ）。`role_name`はエラーメッセージに使う。
///
/// IVでは`x_exog`だけでなく`x_endog`/`instruments`に`"const"`という列名が含まれて
/// いても同じ衝突が起き結果がサイレントに破損する（`first_stage()`/構造方程式本体の
/// `param_names`に`"const"`が重複し、後勝ちで真の切片係数が上書きされる）ため、
/// `validate_role_non_empty`/`validate_no_duplicate_within_role`と同じくロール名を
/// 引数で受ける。OLS/WLS/Logit/Probit/Tobitは`role_name="x"`で呼ぶ。
pub fn validate_no_const_collision(
    role_name: &str,
    x: &[String],
    include_intercept: bool,
) -> PyResult<()> {
    if include_intercept && x.iter().any(|name| name == "const") {
        return Err(user_error(
            ErrorCode::InterceptNameCollision,
            vec![("argument", ParamValue::from(role_name))],
        ));
    }
    Ok(())
}

/// `y`/`x`/`include_intercept`に関する4つの共通バリデーションを、この順序でまとめて
/// 実行する（`validate_role_non_empty`→`validate_no_duplicate_roles`（`y`と`x`の重複）→
/// `validate_no_duplicate_within_role`（`x`内部の重複）→`validate_no_const_collision`）。
///
/// OLS/Logit/Probit/Tobitの`fit`/`build_*_input`冒頭で共通に呼ぶ。Tobitは本関数の
/// 呼び出し後に`validate_no_sigma_collision`を追加で呼ぶ。`weight`を持つWLSは
/// [`validate_weighted_roles`]を使う。
///
/// `panel::fe`/`panel::re`は`entity`/`time`という動的なロール構成を持ち`const`衝突
/// チェックも無いため対象外（呼び出し元で個別にロールリストを組み立てる）。
pub fn validate_common_roles(y: &str, x: &[String], include_intercept: bool) -> PyResult<()> {
    validate_roles(y, x, None, include_intercept)
}

/// [`validate_common_roles`]に、`weight`と`y`の重複の検証を足したもの（WLS用）。
///
/// 順序は`validate_role_non_empty`→`validate_no_duplicate_roles`（`y`と`x`の重複、
/// 次に`y`と`weight`の重複）→`validate_no_duplicate_within_role`（`x`内部の重複）→
/// `validate_no_const_collision`。ロール間の重複を`x`内の重複・`"const"`の衝突より
/// 先に報告するのは、`docs/guide/validation.md`「Order in which errors are reported」の
/// 順序を全手法で揃えるため。`weight`と`x`の重複は許容する（重みに使った列を説明変数
/// にも入れる利用があるため。`docs/spec/wls-spec.md`「API引数」）ので、`weight`は`y`
/// とだけ照合する。
pub fn validate_weighted_roles(
    y: &str,
    x: &[String],
    weight: &str,
    include_intercept: bool,
) -> PyResult<()> {
    validate_roles(y, x, Some(weight), include_intercept)
}

/// `validate_common_roles`と`validate_weighted_roles`の共通の本体。`weight`が`Some`のとき
/// だけ、`y`と`weight`の重複を`y`と`x`の重複の次に検証する（`None`は`weight`を持たない手法）。
fn validate_roles(
    y: &str,
    x: &[String],
    weight: Option<&str>,
    include_intercept: bool,
) -> PyResult<()> {
    validate_role_non_empty("x", x)?;
    validate_no_duplicate_roles(&[("y", RoleValue::Single(y)), ("x", RoleValue::Multi(x))])?;
    if let Some(weight) = weight {
        validate_no_duplicate_roles(&[
            ("y", RoleValue::Single(y)),
            ("weight", RoleValue::Single(weight)),
        ])?;
    }
    validate_no_duplicate_within_role("x", x)?;
    validate_no_const_collision("x", x, include_intercept)?;
    Ok(())
}

/// `y`・`weight`・`x`・`x_exog`・`instruments`等、列名を指定する「ロール」同士の間で、
/// 同じ列名が重複して指定されていないことを検証する。
///
/// `roles`は`(ロール名, 値)`のペアのリスト（例: `[("y", RoleValue::Single(&y)),
/// ("x", RoleValue::Multi(&x))]`はOLS/Logit、IVの`instruments`が`x_exog`/`x_endog`と
/// 重複していないかの検証（`docs/spec/iv-spec.md`1.1節）にも使う）。
///
/// 判定順序は`roles`のリスト順（各ロールを、それより前の全ロールと総当たりで照合する）。
/// 複数の違反が同時に存在する場合にどのメッセージが優先されるかはこの順序に従うが、
/// **その優先順位自体に意味上の保証はない**（何らかの違反が確実に検出され
/// `ValidationError`になることが契約であり、複合違反時にどちらが先に報告されるかは
/// 実装詳細）。
///
/// **呼び出し側の契約**: 複数列ロール（`Multi`）同士が重複した場合、`argument`には
/// `roles`のリストで後方に置かれた方が使われる（`overlap_roles`参照）。重複時に
/// 「こちらの問題として報告したい」ロールは、リストの後ろに置くこと（例:
/// `instruments`が`x_exog`/`x_endog`と重複していないかを検証する場合、`instruments`を
/// 最後に置く。IV実装時の呼び出しコードは`docs/spec/iv-spec.md`1.1節の
/// 意図に沿ってこの順序を守ること）。単一列ロール（`Single`）が複数列ロール（`Multi`）と
/// 重複した場合は、リスト内の位置に関わらず常に単一列ロール側が主語になるため、この契約は
/// 影響しない。
pub fn validate_no_duplicate_roles(roles: &[(&str, RoleValue)]) -> PyResult<()> {
    match find_role_overlap(roles) {
        Some(overlap) => Err(user_error(
            ErrorCode::RoleColumnOverlap,
            vec![
                ("column", ParamValue::from(overlap.column)),
                ("argument", ParamValue::from(overlap.argument)),
                ("other_argument", ParamValue::from(overlap.other_argument)),
            ],
        )),
        None => Ok(()),
    }
}

/// 2つのロールで共有されている列の名前と、そのロールの名前。
#[derive(Debug, PartialEq, Eq)]
struct RoleOverlap {
    column: String,
    /// 主語にするロール（[`overlap_roles`]の規則で決まる）。
    argument: String,
    other_argument: String,
}

/// `validate_no_duplicate_roles`の判定ロジック本体。`PyErr`（`PyO3`）に依存しない純粋な
/// Rust関数として切り出すことで、どの列・どのロールが報告されるかをGILなしに単体テストできる
/// ようにしている（`PyErr`の`Display`実装はGIL取得を要求し、`#[cfg(test)]`（Python未初期化）では
/// 呼び出すとpanicするため）。
fn find_role_overlap(roles: &[(&str, RoleValue)]) -> Option<RoleOverlap> {
    for i in 0..roles.len() {
        let (name_i, value_i) = &roles[i];
        for (name_j, value_j) in &roles[..i] {
            if let Some(col) = overlapping_column(value_i, value_j) {
                let (argument, other_argument) = overlap_roles(name_i, value_i, name_j, value_j);
                return Some(RoleOverlap {
                    column: col.to_string(),
                    argument: argument.to_string(),
                    other_argument: other_argument.to_string(),
                });
            }
        }
    }
    None
}

/// `a`と`b`に共通する列名があれば返す（`a`側の値を基準に探索するため、両方に
/// 共通する列名が複数あっても`a`での出現順で最初に見つかったものを返す）。
fn overlapping_column<'a>(a: &RoleValue<'a>, b: &RoleValue<'_>) -> Option<&'a str> {
    match a {
        RoleValue::Single(col) => role_contains(b, col).then_some(*col),
        RoleValue::Multi(cols) => cols
            .iter()
            .map(String::as_str)
            .find(|col| role_contains(b, col)),
    }
}

fn role_contains(value: &RoleValue, col: &str) -> bool {
    match value {
        RoleValue::Single(c) => *c == col,
        RoleValue::Multi(cols) => cols.iter().any(|c| c == col),
    }
}

/// 重複が見つかったロールのペアから、`(argument, other_argument)`を決める。
///
/// `argument`には単一列ロール（`Single`）を優先する（`(i, j)`のどちらが単一列ロールかに
/// 関わらず、単一列ロールの方を先に挙げる）。`y`/`weight`のような単一列ロールの報告を、
/// リスト内の位置に左右されず安定させるため。それ以外（単一列ロール同士、または両方とも
/// 複数列ロール。例: IVの`instruments`と`x_exog`）では、リスト内で後に置かれた方
/// （`i`側、`name_i`）を`argument`にする。
fn overlap_roles<'a>(
    name_i: &'a str,
    value_i: &RoleValue,
    name_j: &'a str,
    value_j: &RoleValue,
) -> (&'a str, &'a str) {
    match (value_i, value_j) {
        (RoleValue::Multi(_), RoleValue::Single(_)) => (name_j, name_i),
        _ => (name_i, name_j),
    }
}

/// モード（`cov_type`・`estimator`・`gmm_type`等）で使われないオプションが明示指定された
/// 場合に`ValidationError`にする。黙って無視すると、`cov_type="cluster"`の書き忘れで
/// クラスター頑健でない標準誤差が返る等、利用者が誤りに気づけないため。
///
/// `is_set`はオプションが明示指定されたか、`is_used`は現在のモードでそのオプションが
/// 使われるか、`condition`は使われる条件（`cov_type="cluster"`のようにそのままエラー
/// メッセージへ埋め込む、修正方法として提示する文言）。
pub fn reject_unused_option(
    option: &str,
    is_set: bool,
    is_used: bool,
    condition: &str,
) -> PyResult<()> {
    if is_set && !is_used {
        return Err(user_error(
            ErrorCode::OptionUnused,
            vec![
                ("option", ParamValue::from(option)),
                ("condition", ParamValue::from(condition)),
            ],
        ));
    }
    Ok(())
}

/// `setting`（`cov_type="cluster"`・GMMの`gmm_weight_type="cluster"`）が要求する`cluster`が指定されて
/// いることを検査する。DataFrameは見ない。`hac_time`・`dk_time`の欠落と同じく、使われないオプションの
/// 検査の後、データを読む前に呼ぶ。パネルはヒントの例が違うので`panel::common::require_panel_cluster`を
/// 使う。
///
/// # Errors
/// `cluster`が未指定なら`ValidationError`（`CLUSTER_REQUIRED`）。
pub(crate) fn require_cluster(cluster: Option<&str>, setting: ClusterSetting) -> PyResult<()> {
    if cluster.is_none() {
        return Err(to_pyerr(&CommonError::MissingClusterColumn { setting }));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_unused_option_errors_only_when_set_and_unused() {
        let cond = "cov_type=\"cluster\"";
        assert!(reject_unused_option("cluster", true, false, cond).is_err());
        assert!(reject_unused_option("cluster", true, true, cond).is_ok());
        assert!(reject_unused_option("cluster", false, false, cond).is_ok());
        assert!(reject_unused_option("cluster", false, true, cond).is_ok());
    }

    #[test]
    fn validate_role_non_empty_ok_for_non_empty() {
        assert!(validate_role_non_empty("x", &["x1".to_string()]).is_ok());
    }

    #[test]
    fn validate_role_non_empty_returns_error_for_empty() {
        assert!(validate_role_non_empty("x", &[]).is_err());
    }

    #[test]
    fn validate_role_non_empty_returns_error_using_custom_role_name() {
        // `role_name`がメッセージにそのまま使われることの直接確認は`PyErr::to_string()`が
        // GILを要求するためできない（`docs/spec/nonlinear-common.md`10章「テストの制約」参照）。ここでは
        // `role_name`が異なっても挙動そのもの
        // （空リスト検出）が変わらないことのみ確認する。
        assert!(validate_role_non_empty("x_endog", &[]).is_err());
    }

    #[test]
    fn validate_no_duplicate_within_role_ok_for_distinct_names() {
        let x = ["x1".to_string(), "x2".to_string()];
        assert!(validate_no_duplicate_within_role("x", &x).is_ok());
    }

    #[test]
    fn validate_no_duplicate_within_role_returns_error_for_duplicate_name() {
        let x = ["x1".to_string(), "x1".to_string()];
        assert!(validate_no_duplicate_within_role("x", &x).is_err());
    }

    #[test]
    fn validate_no_duplicate_within_role_returns_error_using_custom_role_name() {
        // `role_name`がメッセージにそのまま使われることの直接確認は`PyErr::to_string()`が
        // GILを要求するためできない（`docs/spec/nonlinear-common.md`10章「テストの制約」参照）。ここでは
        // `role_name`が異なっても挙動そのもの
        // （重複検出）が変わらないことのみ確認する。
        let instruments = ["z1".to_string(), "z1".to_string()];
        assert!(validate_no_duplicate_within_role("instruments", &instruments).is_err());
    }

    #[test]
    fn validate_no_const_collision_ok_when_include_intercept_is_false() {
        let x = ["const".to_string()];
        assert!(validate_no_const_collision("x", &x, false).is_ok());
    }

    #[test]
    fn validate_no_const_collision_ok_when_no_const_column() {
        let x = ["x1".to_string()];
        assert!(validate_no_const_collision("x", &x, true).is_ok());
    }

    #[test]
    fn validate_no_const_collision_returns_error_when_include_intercept_and_const_present() {
        let x = ["x1".to_string(), "const".to_string()];
        assert!(validate_no_const_collision("x", &x, true).is_err());
    }

    #[test]
    fn validate_no_const_collision_returns_error_using_custom_role_name() {
        // `role_name`がメッセージにそのまま使われることの直接確認は`PyErr::to_string()`が
        // GILを要求するためできない（`docs/spec/nonlinear-common.md`10章「テストの制約」参照）。ここでは
        // `role_name`が異なっても挙動そのもの
        // （衝突検出）が変わらないことのみ確認する。
        let instruments = ["const".to_string()];
        assert!(validate_no_const_collision("instruments", &instruments, true).is_err());
    }

    #[test]
    fn validate_common_roles_ok_for_well_formed_input() {
        let x = ["x1".to_string(), "x2".to_string()];
        assert!(validate_common_roles("y", &x, true).is_ok());
    }

    #[test]
    fn validate_common_roles_returns_error_for_empty_x() {
        assert!(validate_common_roles("y", &[], true).is_err());
    }

    #[test]
    fn validate_common_roles_returns_error_when_y_in_x() {
        let x = ["y".to_string(), "x1".to_string()];
        assert!(validate_common_roles("y", &x, true).is_err());
    }

    #[test]
    fn validate_common_roles_returns_error_for_duplicate_within_x() {
        let x = ["x1".to_string(), "x1".to_string()];
        assert!(validate_common_roles("y", &x, true).is_err());
    }

    #[test]
    fn validate_common_roles_returns_error_for_const_collision_when_include_intercept() {
        let x = ["const".to_string()];
        assert!(validate_common_roles("y", &x, true).is_err());
    }

    #[test]
    fn validate_common_roles_ok_for_const_column_when_include_intercept_is_false() {
        let x = ["const".to_string()];
        assert!(validate_common_roles("y", &x, false).is_ok());
    }

    #[test]
    fn validate_weighted_roles_ok_for_well_formed_input() {
        let x = ["x1".to_string(), "x2".to_string()];
        assert!(validate_weighted_roles("y", &x, "w", true).is_ok());
    }

    #[test]
    fn validate_weighted_roles_ok_when_weight_is_also_in_x() {
        let x = ["x1".to_string(), "w".to_string()];
        assert!(validate_weighted_roles("y", &x, "w", true).is_ok());
    }

    #[test]
    fn validate_weighted_roles_returns_error_when_weight_is_y() {
        let x = ["x1".to_string()];
        assert!(validate_weighted_roles("y", &x, "y", true).is_err());
    }

    #[test]
    fn validate_weighted_roles_keeps_the_common_checks() {
        assert!(validate_weighted_roles("y", &[], "w", true).is_err());
        let y_in_x = ["y".to_string()];
        assert!(validate_weighted_roles("y", &y_in_x, "w", true).is_err());
        let duplicate = ["x1".to_string(), "x1".to_string()];
        assert!(validate_weighted_roles("y", &duplicate, "w", true).is_err());
        let collision = ["const".to_string()];
        assert!(validate_weighted_roles("y", &collision, "w", true).is_err());
        assert!(validate_weighted_roles("y", &collision, "w", false).is_ok());
    }

    #[test]
    fn validate_no_duplicate_roles_ok_for_distinct_names() {
        let x = ["x1".to_string(), "x2".to_string()];
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("y")),
                ("x", RoleValue::Multi(&x))
            ])
            .is_ok()
        );
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("y")),
                ("weight", RoleValue::Single("w")),
                ("x", RoleValue::Multi(&x)),
            ])
            .is_ok()
        );
    }

    #[test]
    fn validate_no_duplicate_roles_returns_error_when_single_role_also_in_x() {
        let x = ["y".to_string(), "x2".to_string()];
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("y")),
                ("x", RoleValue::Multi(&x))
            ])
            .is_err()
        );
    }

    #[test]
    fn validate_no_duplicate_roles_returns_error_when_two_roles_are_equal() {
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("same")),
                ("weight", RoleValue::Single("same")),
            ])
            .is_err()
        );
    }

    #[test]
    fn validate_no_duplicate_roles_returns_error_when_second_role_also_in_x() {
        let x = ["x1".to_string(), "w".to_string()];
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("y")),
                ("weight", RoleValue::Single("w")),
                ("x", RoleValue::Multi(&x)),
            ])
            .is_err()
        );
    }

    #[test]
    fn validate_no_duplicate_roles_ok_when_multi_roles_are_distinct() {
        // IVを想定したロール構成（`x_exog`/`x_endog`/`instruments`が互いに重複しない）。
        let x_exog = ["x1".to_string(), "x2".to_string()];
        let x_endog = ["x3".to_string()];
        let instruments = ["z1".to_string(), "z2".to_string()];
        assert!(
            validate_no_duplicate_roles(&[
                ("y", RoleValue::Single("y")),
                ("x_exog", RoleValue::Multi(&x_exog)),
                ("x_endog", RoleValue::Multi(&x_endog)),
                ("instruments", RoleValue::Multi(&instruments)),
            ])
            .is_ok()
        );
    }

    #[test]
    fn validate_no_duplicate_roles_returns_error_when_two_multi_roles_overlap() {
        // `instruments`が`x_exog`と重複する列名を含むケース
        // （`docs/spec/iv-spec.md`1.1節）。
        let x_exog = ["x1".to_string(), "x2".to_string()];
        let instruments = ["z1".to_string(), "x1".to_string()];
        assert!(
            validate_no_duplicate_roles(&[
                ("x_exog", RoleValue::Multi(&x_exog)),
                ("instruments", RoleValue::Multi(&instruments)),
            ])
            .is_err()
        );
    }

    // 以下は`find_role_overlap`（`PyErr`に依存しない純粋関数）を直接呼び、どの列・どのロールが
    // 報告されるかをGILなしに検証する。判定順序は`roles`のリスト順の総当たり
    // （各ロールを、それより前の全ロールと照合し、最初に見つかった違反を返す）に
    // 単純化した（複数列ロール同士の重複検証に対応させるため。単一列ロールと複数列ロールが
    // 同時に絡む複合違反時にどちらが先に報告されるかの優先順位は仕様上の保証としない）。
    // 単一列ロール・複数列ロールのペアでは、リスト内の位置に関わらず常に単一列ロール側が
    // `argument`になる。両方とも複数列ロールの場合のみ、リストで後に置かれた方が`argument`になる
    // （`overlap_roles`参照）。

    fn overlap(roles: &[(&str, RoleValue)]) -> Option<(String, String, String)> {
        find_role_overlap(roles).map(|o| (o.column, o.argument, o.other_argument))
    }

    fn triple(column: &str, argument: &str, other: &str) -> Option<(String, String, String)> {
        Some((column.to_string(), argument.to_string(), other.to_string()))
    }

    #[test]
    fn find_role_overlap_returns_none_for_no_duplicates() {
        let x = ["x1".to_string(), "x2".to_string()];
        assert_eq!(
            overlap(&[("y", RoleValue::Single("y")), ("x", RoleValue::Multi(&x))]),
            None
        );
        assert_eq!(
            overlap(&[
                ("y", RoleValue::Single("y")),
                ("weight", RoleValue::Single("w")),
                ("x", RoleValue::Multi(&x)),
            ]),
            None
        );
    }

    #[test]
    fn find_role_overlap_reports_first_violation_in_list_order() {
        // `y="y"`・`weight="y"`・`x=["y", "x2"]`という複合違反ケース: `weight == y`と
        // `y`が`x`に含まれることの両方が同時に成立する。リスト順の総当たりのため、
        // より前の位置にある`weight` vs `y`のペアが先に見つかる（`x`との重複は未到達）。
        let x = ["y".to_string(), "x2".to_string()];
        assert_eq!(
            overlap(&[
                ("y", RoleValue::Single("y")),
                ("weight", RoleValue::Single("y")),
                ("x", RoleValue::Multi(&x)),
            ]),
            triple("y", "weight", "y")
        );
    }

    #[test]
    fn find_role_overlap_reports_weight_equals_y() {
        let x = ["x1".to_string()];
        assert_eq!(
            overlap(&[
                ("y", RoleValue::Single("weight_col")),
                ("weight", RoleValue::Single("weight_col")),
                ("x", RoleValue::Multi(&x)),
            ]),
            triple("weight_col", "weight", "y")
        );
    }

    #[test]
    fn find_role_overlap_reports_single_role_first_even_when_multi_role_is_later_in_list() {
        // 単一列ロール（weight）が複数列ロール（x）にも含まれる場合、xがリストの
        // 後方にあっても`argument`は常に単一列ロール側（`overlap_roles`参照）。
        let x = ["x1".to_string(), "w".to_string()];
        assert_eq!(
            overlap(&[
                ("y", RoleValue::Single("y")),
                ("weight", RoleValue::Single("w")),
                ("x", RoleValue::Multi(&x)),
            ]),
            triple("w", "weight", "x")
        );
    }

    #[test]
    fn find_role_overlap_reports_multi_vs_multi_overlap_with_later_role_first() {
        let x_exog = ["x1".to_string(), "x2".to_string()];
        let instruments = ["z1".to_string(), "x1".to_string()];
        assert_eq!(
            overlap(&[
                ("x_exog", RoleValue::Multi(&x_exog)),
                ("instruments", RoleValue::Multi(&instruments)),
            ]),
            triple("x1", "instruments", "x_exog")
        );
    }

    #[test]
    fn find_role_overlap_reports_multi_vs_multi_overlap_deterministically_for_multiple_common_columns()
     {
        // `instruments`と`x_exog`に共通する列名が複数（"x1"・"x2"）ある場合、
        // `instruments`（`a`側）での出現順で最初に見つかった方（"x1"）が使われることを
        // 固定する（将来のリファクタで`overlapping_column`の探索順が変わった場合の
        // リグレッション検知用）。
        let x_exog = ["x2".to_string(), "x1".to_string()];
        let instruments = ["x1".to_string(), "x2".to_string(), "z1".to_string()];
        assert_eq!(
            overlap(&[
                ("x_exog", RoleValue::Multi(&x_exog)),
                ("instruments", RoleValue::Multi(&instruments)),
            ]),
            triple("x1", "instruments", "x_exog")
        );
    }

    #[test]
    fn find_role_overlap_reports_single_role_first_when_multi_role_is_earlier_in_list() {
        // `overlap_roles`の`(Multi, Single)`アーム（`value_i`が単一列ロール、`value_j`が
        // 複数列ロール）は、既存の全呼び出し側（OLS/WLS/Logit/Probit）が`x`をrolesリストの
        // 末尾に置くため通常は到達しない。将来IVで複数列ロールが単一列ロールより前に置かれる
        // ケースに備え、対称性（単一列ロールが常に`argument`になること）を直接検証する。
        let x = ["x1".to_string(), "y".to_string()];
        assert_eq!(
            overlap(&[("x", RoleValue::Multi(&x)), ("y", RoleValue::Single("y"))]),
            triple("y", "y", "x")
        );
    }
}
