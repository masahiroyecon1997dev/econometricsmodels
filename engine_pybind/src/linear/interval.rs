//! `OLSResult`/`WLSResult`の`augment(interval=...)`が共有する、区間の列の計算
//! （`docs/spec/ols-spec.md`「区間（`interval`）」・`docs/spec/wls-spec.md`「区間」）。
//!
//! 計算そのものは`engine::linear::ols::predict_intervals`で、ここは結果が持つ値（係数・共分散・
//! 自由度・残差・重みの列名）と`new_data`（または学習データ）の列から、その入力を組み立てる。

use engine::linear::ols::{ExtraVariance, OrthogonalCovariance, predict_intervals};
use engine::shared::error::CommonError;
use engine::shared::error_catalog::{ErrorCode, ParamValue};
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use crate::linear::common::predict_out_of_sample;
use crate::shared::augment::{RESIDUALS_COLUMN, append_predicted_columns};
use crate::shared::column_error::ColumnSource;
use crate::shared::column_extraction::{
    SelectedData, extract_f64_column, extract_prediction_x_columns, select_columns, x_column_names,
};
use crate::shared::errors::{
    common_error_to_pyerr, internal_error, unknown_option_value, user_error,
};
use crate::shared::option_values::extract_strict_float;

/// `augment(interval=...)`で選べる区間。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntervalKind {
    /// 平均の信頼区間（`x0'b ± t·sqrt(x0'Vx0)`）。
    Confidence,
    /// 新規観測の予測区間（`x0'b ± t·sqrt(σ̂²/w0 + x0'Vx0)`）。
    Prediction,
}

impl IntervalKind {
    const ALLOWED: [&'static str; 2] = ["confidence", "prediction"];

    /// `interval`引数の文字列。`None`（区間を付けない）は`Ok(None)`。
    ///
    /// # Errors
    /// `"confidence"`・`"prediction"`以外は`ValidationError`（`OPTION_UNKNOWN_VALUE`）。
    pub(crate) fn parse(interval: Option<&str>) -> PyResult<Option<Self>> {
        match interval {
            None => Ok(None),
            Some("confidence") => Ok(Some(Self::Confidence)),
            Some("prediction") => Ok(Some(Self::Prediction)),
            Some(other) => Err(unknown_option_value("interval", other, &Self::ALLOWED)),
        }
    }
}

/// 区間の計算に結果から借りる値。
pub(crate) struct IntervalModel<'a> {
    pub param_names: &'a [String],
    pub params: &'a [f64],
    /// 設計行列のQR分解の因子`R`（`param_names`の順。[`OrthogonalCovariance`]）。
    pub r_factor: &'a [Vec<f64>],
    /// `cov_type`で選んだ共分散の直交座標のミート`M̃`。
    pub orthogonal_meat: &'a [Vec<f64>],
    pub has_intercept: bool,
    pub cov_type: &'a str,
    /// 係数のt検定の自由度（クラスターは`G-1`）。
    pub stat_df: Option<i64>,
    pub df_resid: usize,
    /// `fit()`のオプションの`confidence_level`（`augment`の`confidence_level`の既定）。
    pub fit_confidence_level: f64,
    /// 元のスケールの残差（WLSも重みを掛けない値）。
    pub residuals: &'a [f64],
    /// 重みの列名（WLSだけ`Some`）。
    pub weight_name: Option<&'a str>,
}

/// `new_data`か学習データに対する、予測値と区間の下限・上限（観測順）。
pub(crate) struct IntervalColumns {
    pub predicted: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl IntervalModel<'_> {
    /// データを読む前にできる検査をして、使う信頼水準を返す。検査の順は`interval`の値（呼び出し側）
    /// → `cov_type` → 信頼水準 → データの列。
    ///
    /// 信頼水準の範囲は`engine::linear::ols::predict_intervals`も検査するが、ここで先に検査するのは、
    /// 範囲外の水準を列の取り込み（`new_data`が大きいと重い）より前に報告するため
    /// （報告する`code`は同じ`CONFIDENCE_LEVEL_OUT_OF_RANGE`）。
    ///
    /// # Errors
    /// - `kind`が予測区間で`cov_type`が`"classical"`以外: `ValidationError`
    ///   （`PREDICTION_INTERVAL_COV_TYPE_NOT_CLASSICAL`）
    /// - `confidence_level`が`(0, 1)`の範囲外: `ValidationError`（`CONFIDENCE_LEVEL_OUT_OF_RANGE`）
    pub(crate) fn resolve_level(
        &self,
        kind: IntervalKind,
        confidence_level: Option<f64>,
    ) -> PyResult<f64> {
        if kind == IntervalKind::Prediction && self.cov_type != "classical" {
            return Err(user_error(
                ErrorCode::PredictionIntervalCovTypeNotClassical,
                vec![("cov_type", ParamValue::from(self.cov_type))],
            ));
        }
        let level = confidence_level.unwrap_or(self.fit_confidence_level);
        // 否定形の比較にして、NaNも範囲外にする
        if !(level > 0.0 && level < 1.0) {
            return Err(common_error_to_pyerr(CommonError::InvalidConfidenceLevel {
                confidence_level: level,
            }));
        }
        Ok(level)
    }

    /// `data`（`new_data`か、学習データ`training`と同じもの）の各行の予測値と区間を計算する。
    ///
    /// `new_data`は`Some(data)`で渡す（`None`なら`training`の行が対象）。`level`は
    /// [`IntervalModel::resolve_level`]で検査済みの値。`training`（学習データ）は、`new_data`が`None`の
    /// ときと、WLSの予測区間（学習時の重みから`σ̂²`を求める）のときだけ読むので、それ以外は`None`でよい。
    /// 区間の中心は`x0'b`（`predict()`と同じ`new_data_linear_predictor`）で、学習データの`predicted`列
    /// （`fit()`が保持する当てはめ値）とは丸めの範囲で食い違いうる。
    ///
    /// 予測区間の誤差分散は、OLSで全行`σ̂² = Σu²/df_resid`、WLSで行ごとの`σ̂²/w0`
    /// （`σ̂² = Σ w u²/df_resid`は学習時の重みから、`w0`は`new_data`の重みの列から。`new_data=None`では
    /// 学習時の重み）。`σ̂²`の自由度は`df_resid`で、`cov_type`の自由度（クラスターの`G-1`）ではない。
    ///
    /// 行ごとに`x0'Vx0`を計算するので行数に比例して時間がかかり（`k`については2乗）、列の取り込み
    /// （GILが要る）の後はGILを手放して走る。その間に他のスレッドが`data`をその場で書き換えても
    /// 行の対応が崩れないように、区間と一緒に、列を読んだ時点の`data`の浅いコピーを返す
    /// （予測値と区間の列はこのコピーに足す）。
    ///
    /// # Errors
    /// - 必要な`x`列（予測区間でWLSなら重みの列も）が無い・数値でない・欠損値/NaN/無限大を含む:
    ///   `ValidationError`
    /// - WLSの予測区間で`new_data`の重みが0以下: `ValidationError`（`WEIGHT_NOT_POSITIVE`）
    pub(crate) fn intervals(
        &self,
        py: Python<'_>,
        kind: IntervalKind,
        level: f64,
        new_data: Option<&Bound<'_, PyAny>>,
        training: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, IntervalColumns)> {
        let (data, data_name) = match (new_data, training) {
            (Some(new_data), _) => (new_data, "new_data"),
            (None, Some(training)) => (training, "data"),
            (None, None) => {
                return Err(internal_error(
                    "the training data is needed when new_data is not given",
                ));
            }
        };
        let weight_name = match kind {
            IntervalKind::Prediction => self.weight_name,
            IntervalKind::Confidence => None,
        };
        let mut names = x_column_names(self.param_names, self.has_intercept).to_vec();
        names.extend(weight_name.map(str::to_string));
        let SelectedData { source, frame } = select_columns(data, data_name, &names)?;
        // WLSの予測区間を`new_data`に付けるときは、`σ̂²`を求める学習時の重みの列も取り込む
        let training_weight_frame = match (weight_name, new_data) {
            (Some(weight_name), Some(_)) => {
                let training = training.ok_or_else(|| {
                    internal_error(
                        "the training data is needed for the weights of a prediction interval",
                    )
                })?;
                Some(select_columns(training, "data", &[weight_name.to_string()])?.frame)
            }
            _ => None,
        };

        // 列の取り込み（GILが要る）の後は、Pythonオブジェクトに触れない。
        let columns = py.detach(|| {
            self.intervals_from_frames(
                kind,
                level,
                &frame,
                training_weight_frame.as_ref(),
                data_name,
            )
        })?;
        Ok((source, columns))
    }

    /// [`IntervalModel::intervals`]の純Rust部分（GILを手放した状態で走る）。`frame`は対象の行の列、
    /// `training_weight_frame`は学習時の重みの列（WLSの予測区間を`new_data`に付けるときだけ`Some`）。
    fn intervals_from_frames(
        &self,
        kind: IntervalKind,
        level: f64,
        frame: &DataFrame,
        training_weight_frame: Option<&DataFrame>,
        data_name: &str,
    ) -> PyResult<IntervalColumns> {
        let x_columns = extract_prediction_x_columns(
            frame,
            self.param_names,
            self.has_intercept,
            ColumnSource::new("x", data_name),
        )?;

        let (df, owned_extra) = match kind {
            IntervalKind::Confidence => {
                let df = self
                    .stat_df
                    .and_then(|df| usize::try_from(df).ok())
                    .ok_or_else(|| {
                        internal_error(
                            "an OLS or WLS result always has a positive t degrees of freedom",
                        )
                    })?;
                (df, OwnedExtraVariance::Zero)
            }
            IntervalKind::Prediction => (
                self.df_resid,
                self.prediction_extra_variance(frame, training_weight_frame, data_name)?,
            ),
        };
        let extra = match &owned_extra {
            OwnedExtraVariance::Zero => ExtraVariance::Zero,
            OwnedExtraVariance::Constant(variance) => ExtraVariance::Constant(*variance),
            OwnedExtraVariance::PerRow(variances) => ExtraVariance::PerRow(variances),
        };
        let out = predict_intervals(
            self.params,
            self.has_intercept,
            &x_columns,
            OrthogonalCovariance {
                r_factor: self.r_factor,
                meat: self.orthogonal_meat,
            },
            df,
            level,
            extra,
        )
        .map_err(common_error_to_pyerr)?;
        Ok(IntervalColumns {
            predicted: out.predicted,
            lower: out.lower,
            upper: out.upper,
        })
    }
}

/// 新規観測の誤差分散（[`ExtraVariance`]の所有版）。
enum OwnedExtraVariance {
    Zero,
    Constant(f64),
    PerRow(Vec<f64>),
}

impl IntervalModel<'_> {
    /// 予測区間で`x0'Vx0`に足す新規観測の誤差分散。OLSは全行`σ̂²`、WLSは行ごとの`σ̂²/w0`。
    ///
    /// `frame`は`data_name`（`"new_data"`か学習データの`"data"`）から取り込んだ列。
    /// `training_weight_frame`が`Some`（対象が`new_data`）のとき、学習時の重み（`σ̂²`用）はそこから、
    /// `w0`は`frame`から読む。`None`のとき両方とも`frame`（学習データ）の重み。
    fn prediction_extra_variance(
        &self,
        frame: &DataFrame,
        training_weight_frame: Option<&DataFrame>,
        data_name: &str,
    ) -> PyResult<OwnedExtraVariance> {
        let Some(weight_name) = self.weight_name else {
            let ssr: f64 = self.residuals.iter().map(|u| u * u).sum();
            return Ok(OwnedExtraVariance::Constant(ssr / self.df_resid as f64));
        };

        let training_weights = extract_f64_column(
            training_weight_frame.unwrap_or(frame),
            weight_name,
            ColumnSource::new("weight", "data"),
        )?;
        if training_weights.len() != self.residuals.len() {
            return Err(internal_error(format!(
                "the weight column has {} rows but the result has {} residuals",
                training_weights.len(),
                self.residuals.len()
            )));
        }
        let weighted_ssr: f64 = training_weights
            .iter()
            .zip(self.residuals)
            .map(|(w, u)| w * u * u)
            .sum();
        let sigma2 = weighted_ssr / self.df_resid as f64;

        let new_weights = if training_weight_frame.is_some() {
            extract_f64_column(frame, weight_name, ColumnSource::new("weight", data_name))?
        } else {
            training_weights
        };
        // 重みは取り込みで有限であることを確かめ済み（NaNは来ない）
        if let Some((row, w)) = new_weights.iter().enumerate().find(|(_, w)| **w <= 0.0) {
            return Err(user_error(
                ErrorCode::WeightNotPositive,
                vec![
                    ("column", ParamValue::from(weight_name)),
                    ("argument", ParamValue::from("weight")),
                    ("data_argument", ParamValue::from(data_name)),
                    ("row", ParamValue::from(row)),
                    ("value", ParamValue::from(*w)),
                ],
            ));
        }
        Ok(OwnedExtraVariance::PerRow(
            new_weights.iter().map(|w| sigma2 / w).collect(),
        ))
    }
}

/// `OLSResult.augment()`と`WLSResult.augment()`の本体（`docs/spec/ols-spec.md`3.5節）。
///
/// ソースデータ（`new_data`、なければ`retained`が返す学習データ）に、次の列を足した`polars.DataFrame`を返す。
/// 学習データのときは`residuals`、続いて`predicted`、`interval`を指定したときだけ`lower`・`upper`。
/// `new_data`のときは`residuals`を付けない。`interval`が`None`のとき`confidence_level`は使わない。
///
/// # Errors
/// - `interval`が`"confidence"`・`"prediction"`以外: `ValidationError`（`OPTION_UNKNOWN_VALUE`）。
///   `confidence_level`が実数でない: `TypeError`
/// - `interval`を指定したときの検査は[`IntervalModel::resolve_level`]と[`IntervalModel::intervals`]
/// - 予測値の列の検査・列名の衝突は`predict()`・[`append_predicted_columns`]と同じ
pub(crate) fn augment<'py>(
    py: Python<'py>,
    model: &IntervalModel<'_>,
    fitted_values: &[f64],
    new_data: Option<&Bound<'py, PyAny>>,
    retained: &dyn Fn() -> PyResult<Bound<'py, PyAny>>,
    interval: Option<&str>,
    confidence_level: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let kind = IntervalKind::parse(interval)?;
    let confidence_level = confidence_level
        .map(|value| extract_strict_float(value, "confidence_level"))
        .transpose()?;

    // 先頭から`residuals`（学習データのときだけ）、`predicted`、`lower`・`upper`（区間を指定したときだけ）
    let mut columns: Vec<(String, Vec<f64>)> = Vec::new();
    let source = match (kind, new_data) {
        (None, Some(new_data)) => {
            let (source, predicted) = predict_out_of_sample(
                new_data,
                model.param_names,
                model.params,
                model.has_intercept,
            )?;
            columns.push(("predicted".to_string(), predicted));
            source.into_bound(py)
        }
        (None, None) => {
            columns.push((RESIDUALS_COLUMN.to_string(), model.residuals.to_vec()));
            columns.push(("predicted".to_string(), fitted_values.to_vec()));
            retained()?
        }
        (Some(kind), new_data) => {
            let level = model.resolve_level(kind, confidence_level)?;
            // 学習データは、行そのものが対象のときと、WLSの予測区間で学習時の重みが要るときだけ読む
            let training = if new_data.is_none()
                || (kind == IntervalKind::Prediction && model.weight_name.is_some())
            {
                Some(retained()?)
            } else {
                None
            };
            let (source, out) = model.intervals(py, kind, level, new_data, training.as_ref())?;
            // 学習データの予測値は`fit()`が保持する当てはめ値（`predict()`・区間なしの`augment()`と同じ値）
            let predicted = if new_data.is_some() {
                out.predicted
            } else {
                columns.push((RESIDUALS_COLUMN.to_string(), model.residuals.to_vec()));
                fitted_values.to_vec()
            };
            columns.push(("predicted".to_string(), predicted));
            columns.push(("lower".to_string(), out.lower));
            columns.push(("upper".to_string(), out.upper));
            source.into_bound(py)
        }
    };
    append_predicted_columns(&source, columns)
}
