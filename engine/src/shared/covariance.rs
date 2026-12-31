//! 係数分散共分散行列（classical / HC0-3 / HAC / cluster）の計算部品。
//!
//! サンドイッチ型の分散`bread · meat · bread`のうち、`meat`を観測ごとのスコア`s_i`
//! （最小二乗なら`s_i = e_i x_i`、MLEなら尤度のスコア）から作る関数と、`bread`
//! （最小二乗なら`(X'X)⁻¹`、MLEなら観測情報行列の逆行列）で挟む[`sandwich`]に分けてある。
//! HCは`S'S`の行列積のためスコア行列（n×k）を作るが、HACとクラスターはスコアを返す
//! クロージャ`score(i, a)`（`i`は元データの行、`a`は係数の列）で受け取り、n×kの行列を
//! 追加で確保しない。

use faer::linalg::matmul::matmul;
use faer::prelude::Solve;
use faer::{Accum, Mat, MatRef, Par, Side};

use super::error::CommonError;
use super::group_codes::GroupCodes;
use super::kernel::HacKernel;
use crate::shared::linear_algebra::RankDeficient;

/// `(X'X)⁻¹`を求める。classical・HC0-3・HAC・クラスターのいずれの標準誤差でも必要になる。
///
/// `X'X`は対称正定値であることが呼び出し側の特異性検出（`checked_col_piv_qr`・`OrthonormalDesign::new_checked`）で既に保証されている
/// ため、Cholesky分解（`Llt`）で逆行列を求める。理論上ここで`LltError`は発生しないはずだが、
/// 浮動小数点演算の丸めにより境界的なケースで失敗しうるため、`RankDeficient`として扱う
/// （各系統が自系統のエラーへ`map_err`で変換する）。
pub(crate) fn xtx_inverse(x: &Mat<f64>) -> Result<Mat<f64>, RankDeficient> {
    let k = x.ncols();
    let xtx = x.transpose() * x;
    let llt = xtx
        .llt(Side::Lower)
        .map_err(|_| RankDeficient::GramMatrix)?;
    Ok(llt.solve(Mat::<f64>::identity(k, k)))
}

/// サンドイッチ `bread · meat · bread`。
pub(crate) fn sandwich(bread: &Mat<f64>, meat: &Mat<f64>) -> Mat<f64> {
    bread * meat * bread
}

/// classical（等分散前提）の係数分散共分散行列: `σ̂²(X'X)⁻¹`（k×k）。
pub(crate) fn classical_cov_params(sigma2: f64, xtx_inv: &Mat<f64>, k: usize) -> Mat<f64> {
    Mat::from_fn(k, k, |i, j| sigma2 * (*xtx_inv.get(i, j)))
}

/// HC0〜HC3の種類。`CovType`はclassicalも含む上位概念のため、HC計算専用の分岐であることを
/// 型で明確にする（`CovType::Classical`が紛れ込まない）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HcVariant {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
}

/// 行ごとのレバレッジ `h_ii = x_i'(X'X)⁻¹x_i`。
///
/// `(X (X'X)⁻¹ X')_ii`をn×nの行列を作らずに行ごとの内積で求める。
pub(crate) fn leverages(x: &Mat<f64>, xtx_inv: &Mat<f64>) -> Vec<f64> {
    let xh = x * xtx_inv; // (n, k)
    (0..x.nrows())
        .map(|i| {
            (0..x.ncols())
                .map(|j| (*xh.get(i, j)) * (*x.get(i, j)))
                .sum()
        })
        .collect()
}

/// `1 - h_ii`がこれ以下の行があると、HC2・HC3の行スケールは定義できない。
///
/// 丸め誤差の範囲でちょうど1の行は`1 - h_ii`が`k·ε`程度（`ε = 2.2e-16`。単位が1行だけのダミーでは
/// 約2.2e-16）になる。`1e-10`はそれより約6桁上で、「丸めの範囲か、本当に1に近いか」を分ける。
/// 閾値の直上では`1 - h_ii`の相対誤差が約1e-5（HC3の重み`1/(1-h_ii)²`では約2e-5）になるので、
/// テストの許容誤差（1e-8）を保証する線ではなく、任意の値が返るのを防ぐ線である。
pub(crate) const UNIT_LEVERAGE_TOLERANCE: f64 = 1e-10;

/// HCの種類ごとの行スケールの定義。どのレバレッジを使うか、何を小標本補正の分母にするかは
/// 呼び出し側の推定量が決めるので、補正係数とレバレッジは値として受け取る
/// （`hc_cov_params`は素の`h_ii = x_i'(X'X)⁻¹x_i`と`n/(n-k)`、パネルFEは`1/T_i`込みの
/// レバレッジと`n/df_resid`、GMMは`Z`ベースのレバレッジと構造方程式の`k`ベースの補正を渡す）。
///
/// レバレッジは各行の`h_ii`（長さ`n`）。`h_ii = 1`の行はモデルに完全にあてはまり残差が0なので、
/// HC2/HC3の`ε̂_i/(1-h_ii)`は`0/0`になる。丸め誤差で`h_ii`が1のわずかに下になった行も、`ε̂_i`の
/// 丸めノイズが`1-h_ii`で増幅されて任意の値になり、データの単位などで結果が変わる。
/// [`hc_scales`]が[`UNIT_LEVERAGE_TOLERANCE`]で検出して`CommonError::UnitLeverage`にする
/// （呼び出し側はレバレッジを検査せず`?`で伝える）。
#[derive(Debug, Clone, Copy)]
pub(crate) enum HcScale<'a> {
    /// 補正なし。
    Hc0,
    /// `factor`は残差にかける係数（通常`sqrt(n/(n-k))`）。
    Hc1 { factor: f64 },
    /// `ε̂_i / sqrt(1-h_ii)`。`leverage`の長さは`n`。
    Hc2 { leverage: &'a [f64] },
    /// `ε̂_i / (1-h_ii)`。`leverage`の長さは`n`。
    Hc3 { leverage: &'a [f64] },
}

/// HCの種類ごとの行スケール `scale_i`（`Ψ̂ = Σ_i scale_i² x_i x_i'`となるように、残差
/// `ε̂_i`に重みの平方根をかけたもの。符号は二乗で相殺されるため`ε̂_i`のままでよい）。
/// `resid(i)`は`i`行目の残差。
///
/// - HC0: `ε̂_i`
/// - HC1: `ε̂_i · factor`
/// - HC2: `ε̂_i / sqrt(1-h_ii)`
/// - HC3: `ε̂_i / (1-h_ii)`
///
/// # Errors
/// HC2/HC3で、`1 - h_ii <= UNIT_LEVERAGE_TOLERANCE`または`h_ii`が非有限の行があるとき
/// `CommonError::UnitLeverage`（該当行の数と最初の行）。
///
/// # Panics
/// HC2/HC3で`leverage`の長さが`n`と異なるとき（呼び出し側の実装の誤り。debugビルドでは
/// `debug_assert!`が、releaseビルドでは短い場合の添字境界外が検出する）。
pub(crate) fn hc_scales(
    n: usize,
    resid: impl Fn(usize) -> f64,
    scale: HcScale<'_>,
) -> Result<Vec<f64>, CommonError> {
    Ok(match scale {
        HcScale::Hc0 => (0..n).map(resid).collect(),
        HcScale::Hc1 { factor } => (0..n).map(|i| resid(i) * factor).collect(),
        HcScale::Hc2 { leverage } => {
            debug_assert_eq!(leverage.len(), n, "leverage must have one value per row");
            ensure_leverage_below_one(leverage)?;
            (0..n)
                .map(|i| resid(i) / (1.0 - leverage[i]).sqrt())
                .collect()
        }
        HcScale::Hc3 { leverage } => {
            debug_assert_eq!(leverage.len(), n, "leverage must have one value per row");
            ensure_leverage_below_one(leverage)?;
            (0..n).map(|i| resid(i) / (1.0 - leverage[i])).collect()
        }
    })
}

/// `1 - h_ii <= UNIT_LEVERAGE_TOLERANCE`または`h_ii`が非有限の行の数と最初の行（0始まり）。
/// 該当する行が無ければ`None`。HC2/HC3の行スケールの検査と、全体Wald/Fが特異で失敗したときの
/// 原因の特定（[`crate::shared::wald::name_unit_leverage_cause`]）が共有する1か所の判定。
pub(crate) fn unit_leverage_rows(leverage: &[f64]) -> Option<(usize, usize)> {
    let mut n_affected = 0;
    let mut first_row = None;
    for (i, &h) in leverage.iter().enumerate() {
        if !h.is_finite() || 1.0 - h <= UNIT_LEVERAGE_TOLERANCE {
            n_affected += 1;
            first_row.get_or_insert(i);
        }
    }
    first_row.map(|first_row| (n_affected, first_row))
}

/// 全行で`1 - h_ii > UNIT_LEVERAGE_TOLERANCE`（NaN・無限大は不可）であることを確かめる。
fn ensure_leverage_below_one(leverage: &[f64]) -> Result<(), CommonError> {
    match unit_leverage_rows(leverage) {
        Some((n_affected, first_row)) => Err(CommonError::UnitLeverage {
            n_affected,
            first_row,
        }),
        None => Ok(()),
    }
}

/// 行スケール`scale_i`をかけたスコア行列`S`（`S[i,j] = scale_i x_ij`）の`S'S = Σ_i scale_i² x_i x_i'`
/// （`x`の列数×列数）。`x_i x_i'`の外積を行ごとに手動で積み上げるより、既存の行列積を再利用できて
/// 簡潔なため。係数の`meat`（`x`が設計行列）にも、GMMのモーメント条件の分散共分散行列
/// （`x`が操作変数`Z`）にも使う。
///
/// 行列積は演算子`*`なので、faerのグローバル並列度（各`fit()`冒頭の`ensure_serial()`が固定する
/// `Par::Seq`）に依存する（`kernel_meat`は`Par::Seq`を引数で明示する点が異なる）。
///
/// # Panics
/// `row_scales.len() != x.nrows()`のとき（debugビルド。呼び出し側の実装の誤り）。
pub(crate) fn hc_meat(x: &Mat<f64>, row_scales: &[f64]) -> Mat<f64> {
    debug_assert_eq!(
        row_scales.len(),
        x.nrows(),
        "row_scales must have one value per row"
    );
    let scores = Mat::from_fn(x.nrows(), x.ncols(), |i, j| row_scales[i] * (*x.get(i, j)));
    scores.transpose() * &scores
}

/// [`hc_cov_params`]用の行スケール。素のレバレッジ`h_ii = x_i'(X'X)⁻¹x_i`と`n/(n-k)`の補正を
/// 使う。レバレッジはHC2/HC3でのみ必要なため、それ以外では計算しない。
fn hc_row_scales(
    x: &Mat<f64>,
    residuals: &Mat<f64>,
    xtx_inv: &Mat<f64>,
    variant: HcVariant,
) -> Result<Vec<f64>, CommonError> {
    let n = x.nrows();
    let k = x.ncols();
    let resid = |i: usize| *residuals.get(i, 0);
    match variant {
        HcVariant::Hc0 => hc_scales(n, resid, HcScale::Hc0),
        HcVariant::Hc1 => {
            let factor = ((n as f64) / ((n - k) as f64)).sqrt();
            hc_scales(n, resid, HcScale::Hc1 { factor })
        }
        HcVariant::Hc2 => {
            let h = leverages(x, xtx_inv);
            hc_scales(n, resid, HcScale::Hc2 { leverage: &h })
        }
        HcVariant::Hc3 => {
            let h = leverages(x, xtx_inv);
            hc_scales(n, resid, HcScale::Hc3 { leverage: &h })
        }
    }
}

/// HC0〜HC3ロバストな係数分散共分散行列: `(X'X)⁻¹Ψ̂(X'X)⁻¹`（k×k）。
///
/// `Ψ̂`は各行を[`hc_row_scales`]でスケールしたスコア行列の`S'S`（[`hc_meat`]）。
///
/// # Errors
/// HC2/HC3でレバレッジが1の行があるとき`CommonError::UnitLeverage`（[`hc_scales`]）。
pub(crate) fn hc_cov_params(
    x: &Mat<f64>,
    residuals: &Mat<f64>,
    xtx_inv: &Mat<f64>,
    variant: HcVariant,
) -> Result<Mat<f64>, CommonError> {
    let row_scale = hc_row_scales(x, residuals, xtx_inv, variant)?;
    let psi_hat = hc_meat(x, &row_scale);
    Ok(sandwich(xtx_inv, &psi_hat))
}

/// `time_order`から、時系列の昇順に並べたときの行インデックス列を求める。
///
/// 比較は`total_cmp`（全順序）を使うためNaNがあってもパニックしない（NaNは最後に並ぶ）。
/// `time_order`の値はNaN/無限大を含まないことが`engine_pybind::column_extraction`側で
/// 既に保証されている前提（本関数は`engine`の責務境界の内側であり、クリーンな値しか
/// 受け取らない）。同様に、値が互いに異なる（`engine_pybind`が昇順の位置＝順位に変換済みで、同値は
/// `ValidationError`として弾かれている）ことも前提にする。この関数自身は同値を検出せず、
/// 同値があれば安定ソートにより行順で並べるだけ。
pub(crate) fn time_ordering(time_order: &[f64], n: usize) -> Vec<usize> {
    debug_assert_eq!(time_order.len(), n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| time_order[a].total_cmp(&time_order[b]));
    order
}

/// HACの既定のバンド幅`floor(4*(m/100)^(2/9))`。データに依存しない決定的な経験則で、カーネルに
/// よらない。`m`はOLS・2SLS・GMMでは観測数`n`、パネルのDriscoll-Kraay型ではユニークな時点数`t`を渡す。
pub(crate) fn default_hac_lags(m: usize) -> usize {
    (4.0 * (m as f64 / 100.0).powf(2.0 / 9.0)).floor() as usize
}

/// `cov_type="hac"`（および GMMの`weight_type="hac"`）の`bandwidth`（`Option<f64>`）を実際に使う
/// 値に解決する。
///
/// `Some(bw)`は、カーネルが値を受けるか（[`HacKernel::accepts_bandwidth`]。受けなければ
/// `CommonError::HacBandwidthNotInteger`）、次に`0 <= bw <= n - 1`か（NaNを含む範囲外は
/// `CommonError::InvalidHacBandwidth`）を検証してそのまま使う。`None`は[`default_hac_lags`]で
/// 自動計算する。OLS/WLS・2SLS・GMMが共有する。
pub(crate) fn resolve_hac_bandwidth(
    kernel: HacKernel,
    bandwidth: Option<f64>,
    n: usize,
) -> Result<f64, CommonError> {
    match bandwidth {
        Some(bw) => {
            if !kernel.accepts_bandwidth(bw) {
                return Err(CommonError::HacBandwidthNotInteger { bandwidth: bw });
            }
            if !(0.0..=n.saturating_sub(1) as f64).contains(&bw) {
                return Err(CommonError::InvalidHacBandwidth { bandwidth: bw, n });
            }
            // 範囲内なので`abs`は`-0.0`を`0.0`にするだけ（使ったバンド幅に符号を残さない）。
            Ok(bw.abs())
        }
        None => Ok(default_hac_lags(n) as f64),
    }
}

/// HACの共分散が`dimensions`個の次元を支えられるかを検証する（`bandwidth`は
/// [`resolve_hac_bandwidth`]が返した値。条件は[`HacKernel::rank_deficient_bandwidth_limit`]）。
///
/// # Errors
/// QSのバンド幅が大きすぎるとき`CommonError::HacQsBandwidthTooLarge`。
pub(crate) fn validate_hac_rank(
    kernel: HacKernel,
    bandwidth: f64,
    n: usize,
    dimensions: usize,
) -> Result<(), CommonError> {
    match kernel.rank_deficient_bandwidth_limit(bandwidth, n, dimensions) {
        Some(max_bandwidth) => Err(CommonError::HacQsBandwidthTooLarge {
            bandwidth,
            n,
            dimensions,
            max_bandwidth,
        }),
        None => Ok(()),
    }
}

/// 解決済みのHACの設定。`bandwidth`の解決と時系列順の並べ替え（`O(n log n)`）を1度だけ行い、
/// 反復GMM・過剰識別検定で使い回す。
#[derive(Debug, Clone)]
pub(crate) struct ResolvedHac {
    pub(crate) kernel: HacKernel,
    /// [`resolve_hac_bandwidth`]が返した値。
    pub(crate) bandwidth: f64,
    /// 時系列の昇順に並べた行の添字（[`time_ordering`]）。
    pub(crate) order: Vec<usize>,
}

impl ResolvedHac {
    /// # Errors
    /// [`resolve_hac_bandwidth`]と同じ。
    pub(crate) fn new(
        kernel: HacKernel,
        bandwidth: Option<f64>,
        time_order: &[f64],
        n: usize,
    ) -> Result<Self, CommonError> {
        let bandwidth = resolve_hac_bandwidth(kernel, bandwidth, n)?;
        Ok(Self {
            kernel,
            bandwidth,
            order: time_ordering(time_order, n),
        })
    }

    /// この設定の[`kernel_meat`]。
    pub(crate) fn meat(&self, k: usize, score: impl Fn(usize, usize) -> f64) -> Mat<f64> {
        kernel_meat(
            self.order.len(),
            k,
            self.kernel,
            self.bandwidth,
            &self.order,
            score,
        )
    }
}

/// HAC型の`meat`: `Ŝ = Ŝ₀ + Σ_{l=1}^{max_lag} w_l (Ŝ_l + Ŝ_l')`（k×k）、`Ŝ_l = Σ_{t=l+1}^{n} s_t s_{t-l}'`。
///
/// `w_l`と`max_lag`は[`HacKernel::weight`]・[`HacKernel::max_lag`]が決める（Bartlett・Parzenは
/// `bandwidth`まで、QSは全ラグ`n - 1`まで）。`order`で指定された時系列順に並べ替えたスコアを使って
/// ラグ付き自己共分散を計算する。`score(i, a)`は元データの`i`行目の`a`列目のスコア。
///
/// 時系列順に並べたスコア行列`Xe`（`Xe[t,a] = score(order[t], a)`）を使うと、`Ŝ₀ = Xe'Xe`、
/// `Ŝ_l = Xe[l:,:]'Xe[:n-l,:]`という行列積に落とし込める（`Ŝ_l'`は転置を取るだけで再計算不要）。
/// 手書きの三重ループ（ラグ×観測×`k²`）よりfaerの行列積を使う方が大幅に高速（計測方法論は
/// `docs/performance/ols.md`、実測値は`docs/guide/performance-results.md`参照）。
///
/// Bartlett・Parzenはラグごとに`k×k`の積を作る（`O(n L k²)`）。QSは打ち切りが無くこの形だと
/// `O(n² k²)`になるので、全ラグをまとめて足す[`add_all_lags`]を使う（`O(n² k + n k²)`）。
///
/// **`Par::Seq`を明示指定する理由**: `Ŝ_l`の行列積はラグの数だけ繰り返し呼ぶことになるが、
/// 1回あたりの行列積は`k×k`という小さい出力サイズのため、faer既定の並列実行（グローバル
/// スレッドプールへのディスパッチ）のオーバーヘッドが計算本体を上回り、**三重ループより
/// 遅くなる**ことを実測済み（n=10,000, k=2で0.13倍＝約6倍の悪化）。この関数
/// 内だけ`Par::Seq`にスコープを切ることで、他のcov_type計算・将来手法のグローバル並列化
/// 設定に影響を与えずにこの罠を回避している。
///
/// # 前提（呼び出し側が保証する）
/// - `order`は`0..n`の置換（長さ`n`。重複や範囲外は検出されない）。時系列順に並べる必要が無い
///   ときは恒等順序`0..n`を渡す（パネルのDriscoll-Kraayは、時点を行とみなした`n = T`のスコアに
///   恒等順序で使う）。
/// - `bandwidth`は非負でカーネルが受ける値で、`n`以下（`resolve_hac_bandwidth`が保証する。
///   `None`の経験則は`n = 1`のときだけ`n`に等しくなる。DKは`resolve_dk_bandwidth`が
///   `bandwidth <= t - 1`を保証する）。Bartlett・Parzenで`n`を超えると`n - l`が`usize`で
///   アンダーフローする。
///
/// # Panics
/// `order.len() != n`、`bandwidth > n`、またはカーネルが受けない`bandwidth`のとき（debugビルド）。
pub(crate) fn kernel_meat(
    n: usize,
    k: usize,
    kernel: HacKernel,
    bandwidth: f64,
    order: &[usize],
    score: impl Fn(usize, usize) -> f64,
) -> Mat<f64> {
    debug_assert_eq!(order.len(), n, "order must be a permutation of 0..n");
    debug_assert!(
        bandwidth <= n as f64 && kernel.accepts_bandwidth(bandwidth),
        "the bandwidth must not exceed the number of rows and must be accepted by the kernel"
    );
    let xe = Mat::<f64>::from_fn(n, k, |t, a| score(order[t], a));

    // l=0項: Ŝ₀ = Xe'Xe（HC0のΨ̂と同形）
    let mut s_hat = Mat::<f64>::zeros(k, k);
    matmul(
        s_hat.as_mut(),
        Accum::Replace,
        xe.transpose(),
        xe.as_ref(),
        1.0,
        Par::Seq,
    );

    let max_lag = kernel.max_lag(bandwidth, n);
    if kernel == HacKernel::QuadraticSpectral && max_lag > 0 {
        add_all_lags(&mut s_hat, &xe, |l| kernel.weight(l, bandwidth));
        return s_hat;
    }

    // l=1..=max_lag項: w_l * (Ŝ_l + Ŝ_l')
    let mut s_l = Mat::<f64>::zeros(k, k);
    for l in 1..=max_lag {
        let weight = kernel.weight(l, bandwidth);
        let xe_top = xe.as_ref().subrows(l, n - l);
        let xe_bot = xe.as_ref().subrows(0, n - l);
        matmul(
            s_l.as_mut(),
            Accum::Replace,
            xe_top.transpose(),
            xe_bot,
            1.0,
            Par::Seq,
        );

        for a in 0..k {
            for b in 0..k {
                // (Ŝ_l + Ŝ_l')[a,b] = Ŝ_l[a,b] + Ŝ_l[b,a]
                *s_hat.get_mut(a, b) += weight * (*s_l.get(a, b) + *s_l.get(b, a));
            }
        }
    }

    s_hat
}

/// [`add_all_lags`]が重みの行列を区切るタイルの行数（列数）。小さいと行列積の呼び出しが増え、
/// 大きいとタイルがキャッシュに収まらない（64〜128が速いことを実測）。
const ALL_LAGS_TILE_ROWS: usize = 128;

/// 全ラグの加重和`Σ_{l=1}^{n-1} w_l (Ŝ_l + Ŝ_l')`を`s_hat`に足す。`w_l = weight(l)`、
/// `Ŝ_l = Σ_t x_t x_{t-l}'`（`x_t'`は`xe`の`t`行目）。`n >= 1`が前提。
///
/// `u_t = Σ_{s<t} w_{t-s} x_s`を行に並べた`U = W X`（[`lower_toeplitz_product`]）を作れば、足す和は
/// `X'U + U'X`になる。行列積は[`kernel_meat`]と同じ理由で`Par::Seq`。
fn add_all_lags(s_hat: &mut Mat<f64>, xe: &Mat<f64>, weight: impl Fn(usize) -> f64) {
    let k = xe.ncols();
    let u = lower_toeplitz_product(&lag_weights(xe.nrows(), weight), xe.as_ref());

    let mut cross = Mat::<f64>::zeros(k, k);
    matmul(
        cross.as_mut(),
        Accum::Replace,
        xe.transpose(),
        u.as_ref(),
        1.0,
        Par::Seq,
    );
    for i in 0..k {
        for j in 0..k {
            *s_hat.get_mut(i, j) += *cross.get(i, j) + *cross.get(j, i);
        }
    }
}

/// ラグ`0..n`の重みの配列。ラグ0は自己共分散の和（`Ŝ₀`）や積の対角として別に足すので、0にする。
fn lag_weights(n: usize, weight: impl Fn(usize) -> f64) -> Vec<f64> {
    std::iter::once(0.0).chain((1..n).map(weight)).collect()
}

/// 厳密な下三角のToeplitz行列`W`（n×n、`W[t,s] = weights[t-s]`、`s >= t`は0）と`x`（n×p）の積。
/// `weights`は長さ`n`で先頭は0（[`lag_weights`]）。
///
/// `W`は持たず、`b×b`のタイルに区切る。`W`はToeplitzで、ブロックのずれ`d = i - j`が同じタイルは
/// 同じ行列なので、ずれごとに1回作り、全ての`j`で`U_{j+d} += W_d X_j`に使う。追加のメモリは`U`
/// （n×p）・重み（n）・タイル1枚。計算量は`O(n² p)`。
fn lower_toeplitz_product(weights: &[f64], x: MatRef<'_, f64>) -> Mat<f64> {
    let (n, p) = (x.nrows(), x.ncols());
    let b = ALL_LAGS_TILE_ROWS.min(n);
    let n_blocks = n.div_ceil(b);
    let mut tile = Mat::<f64>::zeros(b, b);
    let mut u = Mat::<f64>::zeros(n, p);
    for d in 0..n_blocks {
        // タイルの`(r, c)`は、行`(j + d)·b + r`と列`j·b + c`の重み（ラグ`d·b + r − c`）。
        // ラグが負（`W`の上三角）か`n`以上（末尾の端数の外）は0。
        for c in 0..b {
            for r in 0..b {
                let lag = (d * b + r).checked_sub(c);
                *tile.get_mut(r, c) = lag.and_then(|l| weights.get(l)).copied().unwrap_or(0.0);
            }
        }
        for j in 0..n_blocks - d {
            let (first_row, first_col) = ((j + d) * b, j * b);
            let (rows, cols) = (b.min(n - first_row), b.min(n - first_col));
            matmul(
                u.as_mut().subrows_mut(first_row, rows),
                Accum::Add,
                tile.as_ref().submatrix(0, 0, rows, cols),
                x.subrows(first_col, cols),
                1.0,
                Par::Seq,
            );
        }
    }
    u
}

/// 対角が0の対称なToeplitz行列`T`（`T[t,s] = weight(|t-s|)`）と`x`（n×p）の積`T x`。`n >= 1`が前提。
///
/// 下三角の部分は[`lower_toeplitz_product`]で、上三角の部分`W' x`は行を逆順にすれば下三角の積になる
/// （`T`がToeplitzなので`J W J = W'`、`J`は行の逆順の置換）。
pub(crate) fn symmetric_toeplitz_product(x: &Mat<f64>, weight: impl Fn(usize) -> f64) -> Mat<f64> {
    let weights = lag_weights(x.nrows(), weight);
    let lower = lower_toeplitz_product(&weights, x.as_ref());
    let reversed = x.as_ref().reverse_rows().to_owned();
    let upper = lower_toeplitz_product(&weights, reversed.as_ref());
    lower + upper.as_ref().reverse_rows()
}

/// HACの係数分散共分散行列: `(X'X)⁻¹Ŝ(X'X)⁻¹`（k×k）。スコアは`s_i = ε̂_i x_i`
/// （`docs/spec/ols-spec.md`「標準誤差」のHAC）。
pub(crate) fn hac_cov_params(
    x: &Mat<f64>,
    residuals: &Mat<f64>,
    xtx_inv: &Mat<f64>,
    hac: &ResolvedHac,
) -> Mat<f64> {
    let meat = hac.meat(x.ncols(), |i, a| (*residuals.get(i, 0)) * (*x.get(i, a)));
    sandwich(xtx_inv, &meat)
}

/// クラスターロバストの`meat`: `Ŝ = Σ_{g=1}^{G} S_g S_g'`（k×k）と、クラスター数`G`。
///
/// `S_g = Σ_{i∈g} s_i`（クラスター内のスコアの合計。クラスター内の観測を先に合計してから
/// 外積を取ることで、クラスター内の相関を許容する）。`score(i, a)`は`i`行目の`a`列目の
/// スコア。
///
/// 実装は行を観測順に1回走査し、`G×k`のバッファへクラスターのコードで足し込む。1つの
/// `(g, a)`の合計は常に「そのクラスターの行を観測順に足す」ため、行の並びによらず浮動小数点の
/// 結果が決まる（クラスターごとに行を集めて足す実装とビット単位で同じ）。外積`S_g S_g'`の加算は
/// `groups`のコード順（キーの辞書順）で、`BTreeMap<&str, _>`の反復順と同じ（`HashMap`は
/// 反復順序がプロセスごとのハッシュシードに依存し、グループ間の加算順・丸め誤差が実行のたびに
/// 変わりうるため使わない）。行インデックスを作らず`x`・残差を連続して読むため、クラスターの行が
/// 行列内に散らばっている（ランダムな並びの）データでも遅くならない。
pub(crate) fn cluster_meat(
    groups: &GroupCodes,
    k: usize,
    score: impl Fn(usize, usize) -> f64,
) -> (Mat<f64>, usize) {
    let n_groups = groups.n_groups();
    let mut sums = vec![0.0_f64; n_groups * k];
    for (i, &code) in groups.codes().iter().enumerate() {
        let s_g = &mut sums[code * k..(code + 1) * k];
        for (a, s_g_a) in s_g.iter_mut().enumerate() {
            *s_g_a += score(i, a);
        }
    }

    let mut s_hat = Mat::<f64>::zeros(k, k);
    // `k = 0`では`sums`が空で、`chunks_exact(0)`のpanicを避けるため`k.max(1)`にする
    // （空なのでチャンクは0個）。
    for s_g in sums.chunks_exact(k.max(1)) {
        for a in 0..k {
            for b in 0..k {
                *s_hat.get_mut(a, b) += s_g[a] * s_g[b];
            }
        }
    }
    (s_hat, n_groups)
}

/// クラスターロバストの小標本補正 `G/(G-1) * (n-1)/(n-k)`（Stata方式。常に適用する。
/// `docs/spec/ols-spec.md`「標準誤差」のクラスター参照）。
pub(crate) fn cluster_correction(n_groups: usize, n: usize, k: usize) -> f64 {
    (n_groups as f64 / (n_groups as f64 - 1.0)) * ((n as f64 - 1.0) / ((n - k) as f64))
}

/// クラスターロバストな係数分散共分散行列: `(X'X)⁻¹Ŝ(X'X)⁻¹ * correction`（k×k）。
/// スコアは`s_i = ε̂_i x_i`。
///
/// `groups`が2種類以上の値を持つこと（`G >= 2`）は呼び出し側（`validate_cluster_groups`）で
/// 検証済みの前提とする。
pub(crate) fn cluster_cov_params(
    x: &Mat<f64>,
    residuals: &Mat<f64>,
    xtx_inv: &Mat<f64>,
    groups: &GroupCodes,
) -> Mat<f64> {
    let n = x.nrows();
    let k = x.ncols();
    let (s_hat, n_groups) = cluster_meat(groups, k, |i, a| (*residuals.get(i, 0)) * (*x.get(i, a)));

    let correction = cluster_correction(n_groups, n, k);
    let cov_uncorrected = sandwich(xtx_inv, &s_hat);
    Mat::from_fn(k, k, |i, j| correction * (*cov_uncorrected.get(i, j)))
}

#[cfg(test)]
mod tests;
