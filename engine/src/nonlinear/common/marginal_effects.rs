//! 限界効果（`MarginalEffects`・`MarginalEffectsAt`）と、デルタ法による標準誤差・推論統計量。

use faer::Mat;

use super::error::MleError;
use super::validation::validate_confidence_level;
use crate::shared::inference::{InferenceColumns, inference_columns};
use crate::shared::normal::StandardNormal;

/// 限界効果（`marginal_effects`）をどの代表点で評価するか。文字列パース（Python文字列 →
/// この型への変換）は`engine_pybind`側の責務（`SolverType`/`CovType`と同じ設計。
/// `.claude/rules/rust-style.md`参照）。
///
/// Logit/Probit/Tobitで共通の概念（`docs/spec/nonlinear-common.md`6章）のため`nonlinear/
/// common.rs`に定義する（`SolverType`/`CovType`と同じ理由）。`w=∂p/∂z`相当のリンク関数の
/// 微分（Logitなら`p(1-p)`、Probitなら`φ(z)`）の計算式のみモデルごとの実装
/// （`logit/model.rs`等の`overall_w_and_s`/`at_point_w_and_s`）に置き、`w`・その勾配`s`から
/// `effect`（dy/dx）・デルタ法標準誤差を求める部分は`w`/`s`の意味に依存しないためこのモジュールの
/// `marginal_effects_from_w_s`に共通化している（`dydx_and_jacobian`のdoc
/// コメント参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarginalEffectsAt {
    /// 平均限界効果（AME、average marginal effects）。全観測での限界効果の平均。既定。
    Overall,
    /// 各説明変数の標本平均からなる代表点での限界効果（MEM、marginal effects at the mean）。
    Mean,
    /// 各説明変数の標本中央値からなる代表点での限界効果。
    Median,
}

/// 説明変数ごとの標本平均（列ごと、`marginal_effects`の`at="mean"`用）。切片列
/// （`has_intercept=true`の先頭列、常に1.0）も含めて計算する（呼び出し側の
/// `at_point_w_and_s`が切片の代表点として1.0が返ることを前提とするため、
/// 除外しない。元はLogitの`column_means`。モデル間の重複を避けるため
/// `common.rs`へ移設した）。
pub fn column_means(x: &Mat<f64>) -> Vec<f64> {
    let n = x.nrows();
    let k = x.ncols();
    (0..k)
        .map(|j| (0..n).map(|i| *x.get(i, j)).sum::<f64>() / (n as f64))
        .collect()
}

/// 説明変数ごとの標本中央値（列ごと、`marginal_effects`の`at="median"`用）。`n`が偶数の
/// 場合は中央2値の平均。元はLogitの`column_medians`（`common.rs`へ移設）。
///
/// 並べ替えは`total_cmp`で行い、`x`にNaNが紛れてもpanicしない。`x`の値はNaN/無限大を含まない
/// ことが`engine_pybind::column_extraction`側で既に保証されている前提（`engine`の責務境界の
/// 内側であり、クリーンな値しか受け取らない）。
pub fn column_medians(x: &Mat<f64>) -> Vec<f64> {
    let n = x.nrows();
    let k = x.ncols();
    (0..k)
        .map(|j| {
            let mut col: Vec<f64> = (0..n).map(|i| *x.get(i, j)).collect();
            col.sort_by(f64::total_cmp);
            if n % 2 == 1 {
                col[n / 2]
            } else {
                (col[n / 2 - 1] + col[n / 2]) / 2.0
            }
        })
        .collect()
}

/// `marginal_effects`の結果。`params_table`と同じ行指向で、python_package層の行キーは
/// `param_name`/`effect`/`std_error`/`test_stat`/`p_value`/`conf_lower`/`conf_upper`
/// （`docs/spec/nonlinear-common.md`6章）。定数項（切片）は行から除外する
/// （切片の限界効果は経済学的に意味を持たない、statsmodelsの`get_margeff()`と同じ扱い）。
/// Logit/Probit/Tobitいずれでも同じ形の結果になるため`common.rs`に置く（元はLogitの
/// `MarginalEffects`、`common.rs`へ移設）。
///
/// フィールドはprivate（`.claude/rules/rust-style.md`「推定量構造体の設計」参照）。
#[derive(Debug)]
pub struct MarginalEffects {
    /// 説明変数名（定数項を除く）
    param_names: Vec<String>,
    /// 限界効果の推定値（`dy/dx`）
    effect: Vec<f64>,
    /// デルタ法標準誤差
    std_errors: Vec<f64>,
    /// z統計量
    test_stats: Vec<f64>,
    /// 両側p値
    p_values: Vec<f64>,
    /// 信頼区間の下限
    conf_lower: Vec<f64>,
    /// 信頼区間の上限
    conf_upper: Vec<f64>,
    /// 限界効果の分散共分散行列（デルタ法の`J Σ Jᵀ`、`param_names`の順の`m×m`。対角の平方根が
    /// `std_errors`）。`confidence_level`には依存しない。順序モデル・多項ロジットの最終結果では
    /// （変数, カテゴリ）の`kK×kK`で、カテゴリをまたぐ共分散を含む（構造的に特異）。順序モデルの内部でカテゴリごとに作る
    /// `MarginalEffects`の`k×k`は、そのカテゴリの効果どうしだけで使わない
    cov: Mat<f64>,
}

/// カテゴリごとの限界効果（順序モデル・多項ロジット）。行は（説明変数, カテゴリ）ごとで、`x`の列の順、
/// 同じ説明変数の中ではカテゴリの昇順に並ぶ（切片を除く説明変数の数を`k`、カテゴリ数を`K`として`kK`行）。
/// `effects`の`param_names`は行ごとの説明変数名（同じ名前が`K`回続く）で、`categories`は行ごとの
/// カテゴリのコード。
#[derive(Debug)]
pub struct CategoryMarginalEffects {
    effects: MarginalEffects,
    categories: Vec<i64>,
}

impl CategoryMarginalEffects {
    /// `categories`は行ごとのカテゴリのコード（`effects`の行と同じ長さ）。
    pub(crate) fn new(effects: MarginalEffects, categories: Vec<i64>) -> Self {
        debug_assert_eq!(
            categories.len(),
            effects.param_names().len(),
            "categories must have one entry per row"
        );
        Self {
            effects,
            categories,
        }
    }

    /// 行ごとの効果・標準誤差・統計量（`param_names`は行ごとの説明変数名）
    pub fn effects(&self) -> &MarginalEffects {
        &self.effects
    }

    /// 行ごとのカテゴリのコード
    pub fn categories(&self) -> &[i64] {
        &self.categories
    }

    /// [`MarginalEffects::per_original_unit`]と同じ。`stds`は説明変数ごと（行は説明変数ごとに
    /// カテゴリの数だけ続く）。
    pub(crate) fn per_original_unit(self, stds: &[f64]) -> Self {
        let n_rows = self.categories.len();
        let n_categories = n_rows.checked_div(stds.len()).unwrap_or(0);
        let row_stds: Vec<f64> = stds
            .iter()
            .flat_map(|&s| std::iter::repeat_n(s, n_categories))
            .collect();
        Self {
            effects: self.effects.per_original_unit(&row_stds),
            categories: self.categories,
        }
    }
}

/// 限界効果の値`effect`と、そのヤコビアンの行`jac_rows`（`effect`と同じ順。各行の長さは全パラメータの数）
/// から、デルタ法の共分散`J Σ Jᵀ`・標準誤差・z値・p値・信頼区間を組み立てる。`param_names`は行ごとの
/// 説明変数名。
///
/// # Errors
/// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
pub(crate) fn marginal_effects_from_jacobian(
    param_names: Vec<String>,
    effect: Vec<f64>,
    jac_rows: &[Vec<f64>],
    cov_params: &Mat<f64>,
    confidence_level: f64,
) -> Result<MarginalEffects, MleError> {
    validate_confidence_level(confidence_level)?;
    let cov = delta_method_cov(jac_rows, cov_params);
    let InferenceColumns {
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
    } = inference_columns(&effect, &cov, &StandardNormal, confidence_level);

    Ok(MarginalEffects::from_parts(
        param_names,
        effect,
        std_errors,
        test_stats,
        p_values,
        conf_lower,
        conf_upper,
        cov,
    ))
}

/// デルタ法による限界効果の分散共分散行列`J Σ Jᵀ`。`jac_rows`は限界効果ごとのヤコビアンの行
/// （各行の長さが`Σ`の次元`p`）、`cov_params`は全パラメータの`p×p`行列。
/// 返り値の対称性は`Σ`が対称であることに依存するので、浮動小数点の丸めで1e-16程度の非対称は残る。
pub(crate) fn delta_method_cov(jac_rows: &[Vec<f64>], cov_params: &Mat<f64>) -> Mat<f64> {
    let m = jac_rows.len();
    let p = cov_params.nrows();
    let jac = Mat::from_fn(m, p, |i, a| jac_rows[i][a]);
    &jac * cov_params * jac.transpose()
}

impl MarginalEffects {
    /// クレート内の他モジュールから`MarginalEffects`を組み立てるためのコンストラクタ。
    /// フィールドはprivateのため（`.claude/rules/rust-style.md`「推定量構造体の設計」）、
    /// デルタ法の結果を自分で組み立てる呼び出し側（`marginal_effects_from_jacobian`、Tobit、
    /// 順序モデル）が使う。出力構造体の形は`params_table`と同じ行指向で全モデル共通
    /// （`docs/spec/nonlinear-common.md`6章）。
    #[allow(clippy::too_many_arguments)] // フィールドと1対1に対応する内部のコンストラクタ
    pub(crate) fn from_parts(
        param_names: Vec<String>,
        effect: Vec<f64>,
        std_errors: Vec<f64>,
        test_stats: Vec<f64>,
        p_values: Vec<f64>,
        conf_lower: Vec<f64>,
        conf_upper: Vec<f64>,
        cov: Mat<f64>,
    ) -> Self {
        // 呼び出し元の内部契約であり、
        // 実データに起因する`ValidationError`とは性質が異なるため`debug_assert_eq!`で
        // 検証する（`TobitInput::from_columns`の`x_columns.len() == x_names.len()`と
        // 同じ方針）。
        let n = param_names.len();
        debug_assert_eq!(
            effect.len(),
            n,
            "effect length must match param_names length"
        );
        debug_assert_eq!(
            std_errors.len(),
            n,
            "std_errors length must match param_names length"
        );
        debug_assert_eq!(
            test_stats.len(),
            n,
            "test_stats length must match param_names length"
        );
        debug_assert_eq!(
            p_values.len(),
            n,
            "p_values length must match param_names length"
        );
        debug_assert_eq!(
            conf_lower.len(),
            n,
            "conf_lower length must match param_names length"
        );
        debug_assert_eq!(
            conf_upper.len(),
            n,
            "conf_upper length must match param_names length"
        );
        debug_assert!(
            cov.nrows() == n && cov.ncols() == n,
            "cov must be m x m with m = param_names length"
        );
        Self {
            param_names,
            effect,
            std_errors,
            test_stats,
            p_values,
            conf_lower,
            conf_upper,
            cov,
        }
    }

    /// 標準化した説明変数について求めた限界効果を、元の説明変数1単位あたりに直す。`row_stds`は行ごとの
    /// 説明変数の標準偏差（行の順）。
    ///
    /// 限界効果は標準化した座標（切片ありは平均も引く。[`ColumnScale`](super::ColumnScale)）のモデルとして
    /// 求める。元の尺度の共分散は切片（順序モデルは閾値）の分散が説明変数の平均の2乗で大きくなり、
    /// デルタ法の2次形式が桁落ちするため。`x_j = x̄_j + std_j x̃_j`なので`∂/∂x_j = (1/std_j) ∂/∂x̃_j`で、
    /// 効果・標準誤差・信頼区間は`1/std_j`倍、共分散は`1/(std_i std_j)`倍になり、z値とp値は変わらない。
    pub(crate) fn per_original_unit(mut self, row_stds: &[f64]) -> Self {
        debug_assert_eq!(
            row_stds.len(),
            self.param_names.len(),
            "row_stds must have one entry per row"
        );
        for values in [
            &mut self.effect,
            &mut self.std_errors,
            &mut self.conf_lower,
            &mut self.conf_upper,
        ] {
            values.iter_mut().zip(row_stds).for_each(|(v, s)| *v /= s);
        }
        // 2回に分けて割る（`std_i std_j`の積が桁あふれしないように）。
        self.cov = Mat::from_fn(self.cov.nrows(), self.cov.ncols(), |i, j| {
            *self.cov.get(i, j) / row_stds[i] / row_stds[j]
        });
        self
    }

    /// 説明変数名（定数項を除く）
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// 限界効果の分散共分散行列（`param_names`の順の`m×m`）
    pub fn cov(&self) -> &Mat<f64> {
        &self.cov
    }

    /// 限界効果の推定値（`dy/dx`）
    pub fn effect(&self) -> &[f64] {
        &self.effect
    }

    /// デルタ法標準誤差
    pub fn std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    /// z統計量
    pub fn test_stats(&self) -> &[f64] {
        &self.test_stats
    }

    /// 両側p値
    pub fn p_values(&self) -> &[f64] {
        &self.p_values
    }

    /// 信頼区間の下限
    pub fn conf_lower(&self) -> &[f64] {
        &self.conf_lower
    }

    /// 信頼区間の上限
    pub fn conf_upper(&self) -> &[f64] {
        &self.conf_upper
    }
}

/// `overall_w_and_s`/`at_point_w_and_s`（モデルごとの実装、リンク関数の微分`w=∂p/∂z`と
/// その勾配`s_m=∂w/∂θ_m`を計算する）が返す`(w,s)`から、限界効果`dydx_j=w*θⱼ`と
/// そのヤコビアン`jacobian[j][m]=∂dydx_j/∂θₘ=θⱼ*s_m + [j==m]*w`を計算する。
///
/// `at="overall"`（AME）・`"mean"`・`"median"`のいずれも`g_j(θ)=w(θ)*θⱼ`という同じ形に
/// 帰着する（Logitなら`w=p(1-p)`、Probitなら`w=φ(z)`。`docs/spec/nonlinear-common.md`
/// 6章「限界効果の共通骨格」参照）ため、`w`・`s`の計算方法
/// （`at`・リンク関数ごとに異なる）とこの式（それらに依らず共通）を分離できる。
/// 元はLogitの`dydx_and_jacobian`（`common.rs`へ移設、Probitでも同型の
/// 式であることを確認済み）。`pub`にしているのは`marginal_effects_from_w_s`からの
/// 呼び出しに加え、Logit/Probitそれぞれのテスト（モデル固有の`overall_w_and_s`等が
/// 返す実際の`w(θ)`を使った数値微分によるヤコビアンの独立検証）が直接呼ぶため。
///
/// 限界効果を持つのは先頭`k`個のパラメータ（説明変数の係数）だけで、`params`・`s`はその後ろに
/// 限界効果を持たないパラメータ（順序モデルの閾値）を含んでよい。ヤコビアンは`k×p`
/// （`p = s.len()`。Logit/Probitは`p = k`）。
pub fn dydx_and_jacobian(k: usize, params: &[f64], w: f64, s: &[f64]) -> (Vec<f64>, Mat<f64>) {
    let dydx: Vec<f64> = (0..k).map(|j| w * params[j]).collect();
    let jacobian = Mat::from_fn(k, s.len(), |j, m| {
        params[j] * s[m] + if j == m { w } else { 0.0 }
    });
    (dydx, jacobian)
}

/// `marginal_effects_from_w_s`の呼び出しに必要な、フィット済みモデルの情報を束ねる
/// （`clippy::too_many_arguments`を避けるため。`w`/`s`（リンク関数依存、`at`ごとに
/// 異なる）と`confidence_level`（`fit()`とは独立に指定できるパラメータ）は
/// フィット済みモデルの情報ではないため、この構造体には含めない）。
pub struct FittedModelForMarginalEffects<'a> {
    /// 説明変数名（定数項を含む）。`LogitInput::param_names()`等
    pub param_names: &'a [String],
    /// 定数項を含むか
    pub has_intercept: bool,
    /// 説明変数の数（定数項を含む）。限界効果の行は先頭`k`個のパラメータから作る
    pub k: usize,
    /// 全パラメータ（長さ`p ≥ k`。座標は呼び出し側が決め、`cov_params`・`w`・`s`と揃える。
    /// 限界効果は標準化した座標で呼ぶ）。先頭`k`個が説明変数の係数で、残りは限界効果を
    /// 持たないパラメータ（順序モデルの閾値。Logit/Probitは`p = k`）
    pub params: &'a [f64],
    /// `params`の分散共分散行列（`p×p`）
    pub cov_params: &'a Mat<f64>,
}

/// `dydx_and_jacobian`が計算する`(dydx, jacobian)`から、デルタ法による標準誤差・z値・
/// p値・信頼区間を組み立て、定数項を除外した`MarginalEffects`を返す。`w`/`s`の計算
/// （リンク関数依存）はモデルごとの`fit()`実装側の責務（`LogitEstimator::marginal_effects`
/// 等）で、これらを渡すだけでよい。
///
/// `model`はモデルの入力データ・推定結果から呼び出し側が渡す
/// （[`FittedModelForMarginalEffects`]参照）。`s`は全パラメータ（長さ`p`）についての`w`の勾配。
///
/// # Errors
/// `confidence_level`が`(0, 1)`の範囲外: `CommonError::InvalidConfidenceLevel`
pub fn marginal_effects_from_w_s(
    model: FittedModelForMarginalEffects,
    w: f64,
    s: &[f64],
    confidence_level: f64,
) -> Result<MarginalEffects, MleError> {
    validate_confidence_level(confidence_level)?;
    let FittedModelForMarginalEffects {
        param_names,
        has_intercept,
        k,
        params,
        cov_params,
    } = model;

    let p = params.len();
    debug_assert!(k <= p, "k must not exceed the number of parameters");
    debug_assert_eq!(s.len(), p, "s must have one entry per parameter");
    debug_assert!(
        cov_params.nrows() == p && cov_params.ncols() == p,
        "cov_params must be p x p"
    );
    let (dydx, jacobian) = dydx_and_jacobian(k, params, w, s);

    // 定数項（先頭列）は行にしない。
    let rows = usize::from(has_intercept)..k;
    let jac_rows: Vec<Vec<f64>> = rows
        .clone()
        .map(|j| (0..p).map(|m| *jacobian.get(j, m)).collect())
        .collect();
    marginal_effects_from_jacobian(
        param_names[rows.clone()].to_vec(),
        dydx[rows].to_vec(),
        &jac_rows,
        cov_params,
        confidence_level,
    )
}

#[cfg(test)]
mod tests {

    use super::*;

    use crate::shared::error::CommonError;
    use crate::shared::normal::normal_sf;
    use statrs::distribution::{ContinuousCDF, Normal};

    /// `column_means`を、定数項列（1.0固定）と傾きを持つ列の両方で直接検証する
    /// （切片列も除外せず計算する契約、`column_means`のdocコメント参照）。
    #[test]
    fn column_means_computes_expected_values_including_intercept_column() {
        let x = Mat::from_fn(4, 2, |i, j| match j {
            0 => 1.0,
            _ => [10.0, 20.0, 30.0, 40.0][i],
        });
        let means = column_means(&x);
        assert!((means[0] - 1.0).abs() < 1e-12);
        assert!((means[1] - 25.0).abs() < 1e-12); // (10+20+30+40)/4
    }

    /// `column_medians`（元はLogitの単体テスト、`common.rs`集約に伴い移設）を、
    /// 奇数・偶数それぞれの観測数で直接検証する。
    #[test]
    fn column_medians_matches_expected_for_odd_and_even_n() {
        // 奇数（n=5）: ソート後の中央1点がそのまま中央値
        let x_odd = Mat::from_fn(5, 2, |i, j| match j {
            0 => [10.0, 20.0, 30.0, 40.0, 100.0][i],
            _ => [-5.0, 2.0, 8.0, -1.0, 50.0][i],
        });
        let medians_odd = column_medians(&x_odd);
        assert!((medians_odd[0] - 30.0).abs() < 1e-12); // sorted: 10,20,30,40,100
        assert!((medians_odd[1] - 2.0).abs() < 1e-12); // sorted: -5,-1,2,8,50

        // 偶数（n=4）: 中央2値の平均
        let x_even = Mat::from_fn(4, 1, |i, _| [10.0, 20.0, 30.0, 40.0][i]);
        let medians_even = column_medians(&x_even);
        assert!((medians_even[0] - 25.0).abs() < 1e-12); // (20+30)/2
    }

    /// `dydx_and_jacobian`（`w`/`s`はモデル非依存の合成値、`overall_w_and_s`等を経由しない）
    /// の式`dydx_j=w*θⱼ`・`jacobian[j][m]=θⱼ*s_m+[j==m]*w`をそのまま検算する。
    /// リンク関数依存の`w`/`s`計算との組み合わせでの検証（数値微分によるクロスチェック）は
    /// `LogitEstimator`/`ProbitEstimator`側のテストで行う（この関数自体は純粋な代数式の
    /// ため、ここでは定義式通りの単純な検算に留める）。
    #[test]
    fn dydx_and_jacobian_computes_expected_values() {
        let params = vec![0.5, -0.3, 0.2];
        let w = 0.25;
        let s = vec![0.1, -0.05, 0.02];
        let k = 3;

        let (dydx, jacobian) = dydx_and_jacobian(k, &params, w, &s);

        for (j, &param_j) in params.iter().enumerate() {
            assert!((dydx[j] - w * param_j).abs() < 1e-12);
        }
        for (j, &param_j) in params.iter().enumerate() {
            for (m, &s_m) in s.iter().enumerate() {
                let expected = param_j * s_m + if j == m { w } else { 0.0 };
                assert!((*jacobian.get(j, m) - expected).abs() < 1e-12);
            }
        }
    }

    /// `marginal_effects_from_w_s`をLogit/Probit双方のモデル固有計算とは独立に、
    /// 合成した`(w,s)`から一連の統計量（`effect`/デルタ法標準誤差/z値/p値/信頼区間）が
    /// 定義式通り計算され、かつ定数項（先頭列、`has_intercept=true`）が正しく
    /// 出力から除外されることを検証する。
    #[test]
    fn marginal_effects_from_w_s_excludes_intercept_and_computes_expected_statistics() {
        let param_names = vec!["const".to_string(), "x1".to_string(), "x2".to_string()];
        let params = vec![0.5, -0.3, 0.2];
        let k = 3;
        let w = 0.25;
        let s = vec![0.1, -0.05, 0.02];
        // 対角優位な適当な共分散行列（正定値であればよい、値そのものに意味はない）
        let cov_params = Mat::from_fn(k, k, |i, j| {
            [
                [0.04, 0.001, -0.002],
                [0.001, 0.02, 0.0005],
                [-0.002, 0.0005, 0.01],
            ][i][j]
        });

        let effects = marginal_effects_from_w_s(
            FittedModelForMarginalEffects {
                param_names: &param_names,
                has_intercept: true,
                k,
                params: &params,
                cov_params: &cov_params,
            },
            w,
            &s,
            0.95,
        )
        .unwrap();

        assert_eq!(effects.param_names(), ["x1".to_string(), "x2".to_string()]);
        assert_eq!(effects.effect().len(), 2);

        let (dydx, jacobian) = dydx_and_jacobian(k, &params, w, &s);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let z_crit = normal.inverse_cdf(0.975);
        for (idx, j) in (1..k).enumerate() {
            assert!((effects.effect()[idx] - dydx[j]).abs() < 1e-12);

            let jac_row: Vec<f64> = (0..k).map(|m| *jacobian.get(j, m)).collect();
            let mut var_j = 0.0;
            for a in 0..k {
                for b in 0..k {
                    var_j += jac_row[a] * (*cov_params.get(a, b)) * jac_row[b];
                }
            }
            let expected_se = var_j.sqrt();
            assert!((effects.std_errors()[idx] - expected_se).abs() < 1e-9);

            let expected_z = dydx[j] / expected_se;
            assert!((effects.test_stats()[idx] - expected_z).abs() < 1e-9);
            let expected_p = 2.0 * normal_sf(expected_z.abs());
            assert!((effects.p_values()[idx] - expected_p).abs() <= 1e-12 * expected_p);
            assert!(
                (effects.conf_upper()[idx]
                    - effects.conf_lower()[idx]
                    - 2.0 * z_crit * expected_se)
                    .abs()
                    < 1e-9
            );
        }
    }

    /// 限界効果の分散共分散行列が、定数項を除いた`m×m`で、`J_a Σ J_bᵀ`の定義式（各要素の二次形式）
    /// と一致し、対角の平方根が標準誤差と一致し、`confidence_level`に依らないことを検証する。
    #[test]
    fn marginal_effects_cov_matches_pairwise_quadratic_forms() {
        let param_names = vec!["const".to_string(), "x1".to_string(), "x2".to_string()];
        let params = vec![0.5, -0.3, 0.2];
        let k = 3;
        let w = 0.25;
        let s = vec![0.1, -0.05, 0.02];
        let cov_params = Mat::from_fn(k, k, |i, j| {
            [
                [0.04, 0.001, -0.002],
                [0.001, 0.02, 0.0005],
                [-0.002, 0.0005, 0.01],
            ][i][j]
        });
        let build = |level: f64| {
            marginal_effects_from_w_s(
                FittedModelForMarginalEffects {
                    param_names: &param_names,
                    has_intercept: true,
                    k,
                    params: &params,
                    cov_params: &cov_params,
                },
                w,
                &s,
                level,
            )
            .unwrap()
        };
        let effects = build(0.95);
        let cov = effects.cov();
        assert_eq!((cov.nrows(), cov.ncols()), (2, 2));

        let (_, jacobian) = dydx_and_jacobian(k, &params, w, &s);
        for (a, ja) in (1..k).enumerate() {
            for (b, jb) in (1..k).enumerate() {
                let mut expected = 0.0;
                for m in 0..k {
                    for n in 0..k {
                        expected +=
                            *jacobian.get(ja, m) * *cov_params.get(m, n) * *jacobian.get(jb, n);
                    }
                }
                assert!((*cov.get(a, b) - expected).abs() < 1e-12);
            }
            assert!((cov.get(a, a).sqrt() - effects.std_errors()[a]).abs() < 1e-12);
        }
        assert!((*cov.get(0, 1) - *cov.get(1, 0)).abs() < 1e-15);

        let other = build(0.5);
        let other_cov = other.cov();
        for a in 0..2 {
            for b in 0..2 {
                assert_eq!(*cov.get(a, b), *other_cov.get(a, b));
            }
        }
    }

    /// 切片なし（`has_intercept=false`）では出力が`k×k`になり、全ての列の効果を含む。
    #[test]
    fn marginal_effects_cov_without_intercept_covers_every_column() {
        let param_names = vec!["x1".to_string(), "x2".to_string()];
        let params = vec![-0.3, 0.2];
        let w = 0.25;
        let s = vec![-0.05, 0.02];
        let cov_params = Mat::from_fn(2, 2, |i, j| [[0.02, 0.0005], [0.0005, 0.01]][i][j]);
        let effects = marginal_effects_from_w_s(
            FittedModelForMarginalEffects {
                param_names: &param_names,
                has_intercept: false,
                k: 2,
                params: &params,
                cov_params: &cov_params,
            },
            w,
            &s,
            0.95,
        )
        .unwrap();
        let cov = effects.cov();
        assert_eq!((cov.nrows(), cov.ncols()), (2, 2));
        let (_, jacobian) = dydx_and_jacobian(2, &params, w, &s);
        for a in 0..2 {
            for b in 0..2 {
                let mut expected = 0.0;
                for m in 0..2 {
                    for n in 0..2 {
                        expected +=
                            *jacobian.get(a, m) * *cov_params.get(m, n) * *jacobian.get(b, n);
                    }
                }
                assert!((*cov.get(a, b) - expected).abs() < 1e-12);
            }
        }
    }

    /// 限界効果を持たない後ろのパラメータ（順序モデルの閾値）があるとき、行は先頭`k`個だけで、
    /// 標準誤差は全パラメータ（`p×p`の共分散）についての二次形式になる。後ろのパラメータとの共分散を
    /// 落とすと値が変わるように、係数と閾値の共分散を非零にしてある。
    #[test]
    fn marginal_effects_from_w_s_uses_trailing_parameters_without_rows() {
        let param_names = vec!["x1".to_string(), "x2".to_string(), "1|2".to_string()];
        let params = vec![0.7, -0.4, 1.3];
        let (k, p) = (2, 3);
        let w = -0.12;
        let s = vec![0.03, -0.01, 0.08];
        let cov_params = Mat::from_fn(p, p, |i, j| {
            [
                [0.05, 0.002, 0.01],
                [0.002, 0.03, -0.006],
                [0.01, -0.006, 0.04],
            ][i][j]
        });

        let effects = marginal_effects_from_w_s(
            FittedModelForMarginalEffects {
                param_names: &param_names,
                has_intercept: false,
                k,
                params: &params,
                cov_params: &cov_params,
            },
            w,
            &s,
            0.95,
        )
        .unwrap();

        assert_eq!(effects.param_names(), &param_names[..k]);
        for (j, &param_j) in params.iter().enumerate().take(k) {
            assert!((effects.effect()[j] - w * param_j).abs() < 1e-15);
            let row: Vec<f64> = (0..p)
                .map(|m| param_j * s[m] + if j == m { w } else { 0.0 })
                .collect();
            let var: f64 = (0..p)
                .flat_map(|a| (0..p).map(move |b| (a, b)))
                .map(|(a, b)| row[a] * cov_params.get(a, b) * row[b])
                .sum();
            assert!((effects.std_errors()[j] - var.sqrt()).abs() < 1e-14);
        }
    }

    /// 標準化した説明変数の効果を1単位あたりに直すと、効果・標準誤差・信頼区間は行の標準偏差で、
    /// 共分散は行と列の標準偏差で割られ、z値とp値は変わらない。カテゴリごとの結果は、同じ説明変数の
    /// 行（`x`ごとにカテゴリの数だけ続く）を同じ標準偏差で割る。
    #[test]
    fn per_original_unit_divides_by_the_standard_deviations() {
        let build = || {
            marginal_effects_from_jacobian(
                vec!["x1".into(), "x1".into(), "x2".into(), "x2".into()],
                vec![0.4, -0.4, 0.2, -0.2],
                &[
                    vec![1.0, 0.5],
                    vec![-1.0, -0.5],
                    vec![0.3, 2.0],
                    vec![-0.3, -2.0],
                ],
                &Mat::from_fn(2, 2, |i, j| [[0.04, 0.01], [0.01, 0.09]][i][j]),
                0.95,
            )
            .unwrap()
        };
        let before = build();
        let stds = [8.0, 8.0, 0.25, 0.25];
        for after in [
            build().per_original_unit(&stds),
            CategoryMarginalEffects::new(build(), vec![1, 2, 1, 2])
                .per_original_unit(&[8.0, 0.25])
                .effects,
        ] {
            for (i, s) in stds.iter().enumerate() {
                assert_eq!(after.effect()[i], before.effect()[i] / s);
                assert_eq!(after.std_errors()[i], before.std_errors()[i] / s);
                assert_eq!(after.conf_lower()[i], before.conf_lower()[i] / s);
                assert_eq!(after.conf_upper()[i], before.conf_upper()[i] / s);
                for (j, t) in stds.iter().enumerate() {
                    assert_eq!(*after.cov().get(i, j), *before.cov().get(i, j) / s / t);
                }
            }
            assert_eq!(after.test_stats(), before.test_stats());
            assert_eq!(after.p_values(), before.p_values());
        }
    }

    #[test]
    fn marginal_effects_from_w_s_returns_invalid_confidence_level_error_out_of_range() {
        let param_names = vec!["const".to_string(), "x1".to_string()];
        let params = vec![0.5, -0.3];
        let cov_params = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });

        let result = marginal_effects_from_w_s(
            FittedModelForMarginalEffects {
                param_names: &param_names,
                has_intercept: true,
                k: 2,
                params: &params,
                cov_params: &cov_params,
            },
            0.25,
            &[0.1, -0.05],
            1.5,
        );
        assert_eq!(
            result.unwrap_err(),
            MleError::Common(CommonError::InvalidConfidenceLevel {
                confidence_level: 1.5
            })
        );
    }
}
