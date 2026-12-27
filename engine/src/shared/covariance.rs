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
use faer::{Accum, Mat, Par, Side};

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
/// `Par::Seq`）に依存する（`hac_meat`は`Par::Seq`を引数で明示する点が異なる）。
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

/// Newey-West HACの既定のラグ数（バンド幅）`floor(4*(m/100)^(2/9))`。データに依存しない
/// 決定的な経験則で、`m`はOLS・2SLS・GMMでは観測数`n`、パネルのDriscoll-Kraay型では
/// ユニークな時点数`t`を渡す。
pub(crate) fn default_hac_lags(m: usize) -> usize {
    (4.0 * (m as f64 / 100.0).powf(2.0 / 9.0)).floor() as usize
}

/// `cov_type="hac"`（および GMMの`weight_type="hac"`）の`lags`（`Option<i64>`）を実際に使う
/// ラグ数（`usize`）に解決する。
///
/// `Some(l)`は`0 <= l < n`を検証してそのまま使い、範囲外は`CommonError::InvalidHacLags`。
/// `None`は[`default_hac_lags`]で自動計算する。OLS/WLS・2SLS・GMMが共有する。
pub(crate) fn resolve_hac_lags(lags: Option<i64>, n: usize) -> Result<usize, CommonError> {
    match lags {
        Some(l) => {
            if l < 0 || (l as usize) >= n {
                return Err(CommonError::InvalidHacLags { hac_lags: l, n });
            }
            Ok(l as usize)
        }
        None => Ok(default_hac_lags(n)),
    }
}

/// Newey-West HAC（Bartlettカーネル）の`meat`: `Ŝ = Ŝ₀ + Σ_{l=1}^{L} w_l (Ŝ_l + Ŝ_l')`（k×k）。
///
/// Bartlett重み`w_l = 1 - l/(L+1)`、`Ŝ_l = Σ_{t=l+1}^{n} s_t s_{t-l}'`。`order`で指定された
/// 時系列順に並べ替えたスコアを使ってラグ付き自己共分散を計算する。`score(i, a)`は
/// 元データの`i`行目の`a`列目のスコア。
///
/// 時系列順に並べたスコア行列`Xe`（`Xe[t,a] = score(order[t], a)`）を使うと、
/// `Ŝ₀ = Xe'Xe`、`Ŝ_l = Xe[l:,:]'Xe[:n-l,:]`という行列積に落とし込める（`Ŝ_l'`は転置を
/// 取るだけで再計算不要）。手書きの三重ループ（ラグ×観測×`k²`）よりfaerの行列積を使う方が
/// 大幅に高速（計測方法論は`docs/performance/ols.md`、実測値は`docs/guide/performance-results.md`参照）。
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
/// - `lags <= n`（`resolve_hac_lags`が保証する。`lags=None`の経験則は`n = 1`のときだけ`n`に
///   等しくなる。DKは`resolve_dk_bandwidth`が`bandwidth <= t - 1`を保証する）。`lags > n`だと
///   `n - l`が`usize`でアンダーフローする。
///
/// # Panics
/// `order.len() != n`または`lags > n`のとき（debugビルド）。
pub(crate) fn hac_meat(
    n: usize,
    k: usize,
    lags: usize,
    order: &[usize],
    score: impl Fn(usize, usize) -> f64,
) -> Mat<f64> {
    kernel_meat(n, k, HacKernel::Bartlett, lags as f64, order, score)
}

/// [`hac_meat`]の重みをカーネル`kernel`にしたmeat: `Ŝ = Ŝ₀ + Σ_{l=1}^{max_lag} w_l (Ŝ_l + Ŝ_l')`。
///
/// `w_l`と`max_lag`は[`HacKernel::weight`]・[`HacKernel::max_lag`]が決める（Bartlett・Parzenは
/// `bandwidth`まで、QSは全ラグ`n - 1`まで）。前提は[`hac_meat`]と同じで、
/// `lags`を`bandwidth`に読み替える（Bartlett・Parzenは整数値）。
///
/// Bartlett・Parzenはラグごとに`k×k`の積を作る（`O(n L k²)`）。QSは打ち切りが無くこの形だと
/// `O(n² k²)`になるので、全ラグをまとめて足す[`add_all_lags`]を使う（`O(n² k + n k²)`）。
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
/// `u_t = Σ_{s<t} w_{t-s} x_s`を行に並べた`U = W X`を作れば、足す和は`X'U + U'X`になる。
/// `W`（n×n、`W[t,s] = w_{t-s}`、`s >= t`は0）は持たず、`b×b`のタイルに区切る。`W`はToeplitzで、
/// ブロックのずれ`d = i - j`が同じタイルは同じ行列なので、ずれごとに1回作り、全ての`j`で
/// `U_{j+d} += W_d X_j`に使う。追加のメモリは`U`（n×k）・重み（n）・タイル1枚。
/// 行列積は[`hac_meat`]と同じ理由で`Par::Seq`。
fn add_all_lags(s_hat: &mut Mat<f64>, xe: &Mat<f64>, weight: impl Fn(usize) -> f64) {
    let (n, k) = (xe.nrows(), xe.ncols());
    // ラグ0は`Ŝ₀`として足し済みなので、重み0にする。
    let weights: Vec<f64> = std::iter::once(0.0).chain((1..n).map(weight)).collect();
    let b = ALL_LAGS_TILE_ROWS.min(n);
    let n_blocks = n.div_ceil(b);
    let mut tile = Mat::<f64>::zeros(b, b);
    let mut u = Mat::<f64>::zeros(n, k);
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
                xe.as_ref().subrows(first_col, cols),
                1.0,
                Par::Seq,
            );
        }
    }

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

/// Newey-West HACの係数分散共分散行列: `(X'X)⁻¹Ŝ(X'X)⁻¹`（k×k）。スコアは`s_i = ε̂_i x_i`
/// （`docs/spec/ols-spec.md`「標準誤差」のHAC）。
pub(crate) fn hac_cov_params(
    x: &Mat<f64>,
    residuals: &Mat<f64>,
    xtx_inv: &Mat<f64>,
    lags: usize,
    order: &[usize],
) -> Mat<f64> {
    let meat = hac_meat(x.nrows(), x.ncols(), lags, order, |i, a| {
        (*residuals.get(i, 0)) * (*x.get(i, a))
    });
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
mod tests {
    use super::*;

    fn matrix(rows: &[&[f64]]) -> Mat<f64> {
        Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
    }

    fn assert_matrix_close(actual: &Mat<f64>, expected: &Mat<f64>, tol: f64) {
        assert_eq!(actual.nrows(), expected.nrows());
        assert_eq!(actual.ncols(), expected.ncols());
        for i in 0..actual.nrows() {
            for j in 0..actual.ncols() {
                let (a, e) = (*actual.get(i, j), *expected.get(i, j));
                assert!(
                    (a - e).abs() <= tol * e.abs().max(1.0),
                    "[{i},{j}]: {a} vs {e}"
                );
            }
        }
    }

    /// QSの全ラグ和（重みのタイルでまとめて足す）が、定義式の二重和
    /// `Σ_t Σ_s w_{|t-s|} x_t x_s'`と一致する。`n`はタイルが1枚で済む長さと、行数の境界の前後・
    /// 末尾のタイルが端数になる長さ。
    #[test]
    fn quadratic_spectral_meat_matches_the_double_sum_across_tile_boundaries() {
        let b = ALL_LAGS_TILE_ROWS;
        // `k`は2のほか、列が1本・0本の退化も通す。
        for (n, k) in [1, 2, 5, b - 1, b, b + 1, 2 * b, 2 * b + 1, 3 * b + 7]
            .map(|n| (n, 2))
            .into_iter()
            .chain([(b + 1, 1), (b + 1, 0)])
        {
            let x = Mat::from_fn(n, k, |i, a| ((i * i + 3 * i + 7 * a) as f64 * 0.37).sin());
            // 時系列順は行順と違う置換（逆順だと二重和が変わらず、順序の使い忘れを検出できない）。
            let order: Vec<usize> = (0..n).map(|t| (t * 1009) % n).collect();
            let scale: f64 = (0..n)
                .flat_map(|i| (0..k).map(move |a| (i, a)))
                .map(|(i, a)| x.get(i, a).powi(2))
                .sum();
            let longest = (n - 1) as f64;
            for bandwidth in [0.0, 0.5_f64.min(longest), 4.0_f64.min(longest), longest] {
                let weight = |lag: usize| match lag {
                    0 => 1.0,
                    _ if bandwidth == 0.0 => 0.0,
                    _ => HacKernel::QuadraticSpectral.weight(lag, bandwidth),
                };
                let expected = Mat::from_fn(k, k, |i, j| {
                    (0..n)
                        .flat_map(|t| (0..n).map(move |s| (t, s)))
                        .map(|(t, s)| {
                            weight(t.abs_diff(s)) * x.get(order[t], i) * x.get(order[s], j)
                        })
                        .sum()
                });
                let meat = kernel_meat(
                    n,
                    k,
                    HacKernel::QuadraticSpectral,
                    bandwidth,
                    &order,
                    |i, a| *x.get(i, a),
                );
                for i in 0..k {
                    for j in 0..k {
                        let (got, want): (f64, f64) = (*meat.get(i, j), *expected.get(i, j));
                        assert!(
                            (got - want).abs() <= 1e-12 * scale,
                            "n={n} bandwidth={bandwidth} [{i},{j}]: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// 切片なし・1説明変数の最小例。`x = [1, 2, 3]`、残差 `e = [1, -1, 2]`。
    fn single_regressor_case() -> (Mat<f64>, Mat<f64>, Mat<f64>) {
        let x = matrix(&[&[1.0], &[2.0], &[3.0]]);
        let residuals = matrix(&[&[1.0], &[-1.0], &[2.0]]);
        let xtx_inv = xtx_inverse(&x).unwrap();
        (x, residuals, xtx_inv)
    }

    #[test]
    fn xtx_inverse_returns_the_inverse_gram_matrix() {
        let x = matrix(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 3.0], &[1.0, 4.0]]);
        let inv = xtx_inverse(&x).unwrap();

        let identity = &(x.transpose() * &x) * &inv;
        assert_matrix_close(&identity, &Mat::<f64>::identity(2, 2), 1e-12);
    }

    #[test]
    fn leverages_match_the_simple_regression_closed_form() {
        // 単回帰（切片＋1変数）では h_i = 1/n + (x_i - x̄)² / Sxx。x̄=2, Sxx=10, n=4。
        let x = matrix(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 3.0], &[1.0, 4.0]]);
        let h = leverages(&x, &xtx_inverse(&x).unwrap());

        let expected = [0.65, 0.35, 0.35, 0.65];
        for (a, e) in h.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{a} vs {e}");
        }
        assert!(
            (h.iter().sum::<f64>() - 2.0).abs() < 1e-12,
            "trace of the hat matrix is k"
        );
    }

    #[test]
    fn xtx_inverse_rejects_a_zero_matrix() {
        assert_eq!(
            xtx_inverse(&Mat::<f64>::zeros(3, 2)).unwrap_err(),
            RankDeficient::GramMatrix
        );
    }

    #[test]
    fn time_ordering_sorts_ascending_and_keeps_nan_last_without_panicking() {
        assert_eq!(time_ordering(&[3.0, 1.0, 2.0], 3), vec![1, 2, 0]);
        // NaNは`engine_pybind`で弾かれるが、`engine`単体でもパニックしない（最後に並ぶ）。
        assert_eq!(time_ordering(&[2.0, f64::NAN, 1.0], 3), vec![2, 0, 1]);
    }

    #[test]
    fn hc_cov_params_matches_the_sandwich_with_variant_specific_weights() {
        let (x, residuals, xtx_inv) = single_regressor_case();
        let (n, k) = (3.0_f64, 1.0_f64);
        let inv = *xtx_inv.get(0, 0);

        // Ψ̂ = Σ_i w_i e_i² x_i²。w_i は HC0: 1、HC1: n/(n-k)、HC2: 1/(1-h)、HC3: 1/(1-h)²。
        let psi = |weight: &dyn Fn(f64) -> f64| -> f64 {
            (0..3)
                .map(|i| {
                    let (xi, ei) = (*x.get(i, 0), *residuals.get(i, 0));
                    let h = xi * xi * inv;
                    weight(h) * ei * ei * xi * xi
                })
                .sum()
        };
        let cases: [(HcVariant, f64); 4] = [
            (HcVariant::Hc0, psi(&|_| 1.0)),
            (HcVariant::Hc1, psi(&|_| n / (n - k))),
            (HcVariant::Hc2, psi(&|h| 1.0 / (1.0 - h))),
            (HcVariant::Hc3, psi(&|h| 1.0 / ((1.0 - h) * (1.0 - h)))),
        ];
        for (variant, psi_hat) in cases {
            let cov = hc_cov_params(&x, &residuals, &xtx_inv, variant).unwrap();
            let expected = inv * psi_hat * inv;
            assert!(
                (*cov.get(0, 0) - expected).abs() < 1e-12 * expected.abs(),
                "{variant:?}: {} vs {expected}",
                *cov.get(0, 0)
            );
        }
    }

    #[test]
    fn hc_scales_rejects_rows_with_unit_leverage_and_reports_the_count_and_first_row() {
        let resid = |_: usize| 1.0;
        // ちょうど1・丸めで1のすぐ下・丸めで1を超えた行・NaN・無限大は、いずれも定義できない。
        let h = [
            0.2,
            1.0,
            1.0 - 2.2e-16,
            1.0 + 1e-15,
            f64::NAN,
            f64::INFINITY,
            0.5,
        ];
        for scale in [HcScale::Hc2 { leverage: &h }, HcScale::Hc3 { leverage: &h }] {
            assert_eq!(
                hc_scales(7, resid, scale).unwrap_err(),
                CommonError::UnitLeverage {
                    n_affected: 5,
                    first_row: 1
                }
            );
        }
    }

    #[test]
    fn hc_scales_treats_one_minus_h_at_the_tolerance_as_undefined_and_just_above_as_defined() {
        let resid = |_: usize| 1.0;
        // `<=`の境界。`1 - h`が閾値ちょうどになる`h`（`h = 1 - tol`の丸め）は、計算した`1 - h`が閾値以下か
        // 直上かが丸めで決まるので、確実に下側・上側になる値で挟む。
        let at_or_below = [1.0 - UNIT_LEVERAGE_TOLERANCE * 0.5];
        let above = [1.0 - UNIT_LEVERAGE_TOLERANCE * 1.5];
        for make in [
            |h| HcScale::Hc2 { leverage: h },
            |h| HcScale::Hc3 { leverage: h },
        ] {
            assert_eq!(
                hc_scales(1, resid, make(&at_or_below)).unwrap_err(),
                CommonError::UnitLeverage {
                    n_affected: 1,
                    first_row: 0
                }
            );
            assert!(hc_scales(1, resid, make(&above)).is_ok());
        }
        // 負のレバレッジ（丸めノイズ）は`1 - h > 1`なので通る。
        assert!(
            hc_scales(
                1,
                resid,
                HcScale::Hc2 {
                    leverage: &[-1e-12]
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn hc_scales_rejects_negative_infinity_like_every_other_non_finite_leverage() {
        let resid = |_: usize| 1.0;
        let h = [f64::NEG_INFINITY, f64::INFINITY, f64::NAN];
        assert_eq!(
            hc_scales(3, resid, HcScale::Hc3 { leverage: &h }).unwrap_err(),
            CommonError::UnitLeverage {
                n_affected: 3,
                first_row: 0
            }
        );
    }

    #[test]
    fn hc_scales_accepts_leverage_just_beyond_the_tolerance_and_ignores_it_for_hc0_and_hc1() {
        let resid = |_: usize| 1.0;
        // `1 - h`が閾値の2倍なら定義できる（本当に1に近い行は`ε̂_i`も小さく、HC3は定義される）。
        let near = [0.5, 1.0 - 2.0 * UNIT_LEVERAGE_TOLERANCE];
        assert!(hc_scales(2, resid, HcScale::Hc2 { leverage: &near }).is_ok());
        let hc3 = hc_scales(2, resid, HcScale::Hc3 { leverage: &near }).unwrap();
        assert!((hc3[1] - 1.0 / (2.0 * UNIT_LEVERAGE_TOLERANCE)).abs() < 1e-3 * hc3[1]);
        // HC0・HC1はレバレッジを使わないので、レバレッジが1の行があっても失敗しない。
        assert!(hc_scales(2, resid, HcScale::Hc0).is_ok());
        assert!(hc_scales(2, resid, HcScale::Hc1 { factor: 1.5 }).is_ok());
    }

    #[test]
    fn hc_cov_params_rejects_hc2_and_hc3_for_a_regressor_that_is_nonzero_in_one_row() {
        // 1行だけが1のダミー列は、その行のレバレッジがちょうど1（丸めでは1のすぐ下）になる。
        let n = 8;
        let x = Mat::from_fn(n, 2, |i, j| match j {
            0 => 1.0,
            _ => f64::from(i == 3),
        });
        let residuals = Mat::from_fn(n, 1, |i, _| [0.3, -0.2, 0.5, 0.0, -0.4, 0.1, 0.2, -0.5][i]);
        let xtx_inv = xtx_inverse(&x).unwrap();
        for variant in [HcVariant::Hc2, HcVariant::Hc3] {
            assert_eq!(
                hc_cov_params(&x, &residuals, &xtx_inv, variant).unwrap_err(),
                CommonError::UnitLeverage {
                    n_affected: 1,
                    first_row: 3
                },
                "{variant:?}"
            );
        }
        for variant in [HcVariant::Hc0, HcVariant::Hc1] {
            assert!(hc_cov_params(&x, &residuals, &xtx_inv, variant).is_ok());
        }
    }

    #[test]
    fn hc_scales_applies_the_factor_and_the_leverage_to_each_residual() {
        let resid = |i: usize| [2.0, -1.0, 0.5][i];
        let h = [0.0, 0.75, 0.5];
        assert_eq!(
            hc_scales(3, resid, HcScale::Hc0).unwrap(),
            vec![2.0, -1.0, 0.5]
        );
        assert_eq!(
            hc_scales(3, resid, HcScale::Hc1 { factor: 1.5 }).unwrap(),
            vec![3.0, -1.5, 0.75]
        );
        let hc2 = hc_scales(3, resid, HcScale::Hc2 { leverage: &h }).unwrap();
        let hc3 = hc_scales(3, resid, HcScale::Hc3 { leverage: &h }).unwrap();
        for i in 0..3 {
            let e = resid(i);
            assert!((hc2[i] - e / (1.0 - h[i]).sqrt()).abs() < 1e-15);
            assert!((hc3[i] - e / (1.0 - h[i])).abs() < 1e-15);
        }
    }

    #[test]
    fn hc_meat_is_the_sum_of_squared_scales_times_row_outer_products() {
        // 設計行列の代わりに2列の`Z`を渡す場合（GMMのモーメント条件の分散共分散行列）と同じ形。
        let z = matrix(&[&[1.0, 2.0], &[0.5, -1.0], &[-2.0, 3.0]]);
        let scales = [2.0, -1.0, 0.5];
        let meat = hc_meat(&z, &scales);
        for a in 0..2 {
            for b in 0..2 {
                let expected: f64 = (0..3)
                    .map(|i| scales[i] * scales[i] * *z.get(i, a) * *z.get(i, b))
                    .sum();
                assert!((*meat.get(a, b) - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    #[should_panic(expected = "one value per row")]
    fn hc_meat_rejects_row_scales_of_the_wrong_length_in_debug_builds() {
        let z = matrix(&[&[1.0], &[2.0], &[3.0]]);
        hc_meat(&z, &[1.0, 1.0]);
    }

    #[test]
    fn default_hac_lags_follows_the_floor_4_m_over_100_to_2_9_rule() {
        // floor(4*(m/100)^(2/9)): m=100 → 4、m=5 → 2.06 → 2、m=1000 → 6.67 → 6、m=1 → 1.44 → 1。
        assert_eq!(default_hac_lags(100), 4);
        assert_eq!(default_hac_lags(5), 2);
        assert_eq!(default_hac_lags(1000), 6);
        assert_eq!(default_hac_lags(1), 1);
    }

    #[test]
    fn resolve_hac_lags_accepts_explicit_lags_in_zero_to_n_minus_one() {
        assert_eq!(resolve_hac_lags(Some(0), 5), Ok(0));
        assert_eq!(resolve_hac_lags(Some(4), 5), Ok(4));
    }

    #[test]
    fn resolve_hac_lags_uses_the_default_rule_when_lags_is_none() {
        assert_eq!(resolve_hac_lags(None, 100), Ok(4));
    }

    #[test]
    fn resolve_hac_lags_rejects_negative_and_n_or_larger_lags() {
        assert_eq!(
            resolve_hac_lags(Some(-1), 5),
            Err(CommonError::InvalidHacLags { hac_lags: -1, n: 5 })
        );
        assert_eq!(
            resolve_hac_lags(Some(5), 5),
            Err(CommonError::InvalidHacLags { hac_lags: 5, n: 5 })
        );
    }

    #[test]
    fn hac_with_zero_lags_equals_the_hc0_covariance() {
        let (x, residuals, xtx_inv) = single_regressor_case();
        let order = time_ordering(&[0.0, 1.0, 2.0], 3);

        let hac = hac_cov_params(&x, &residuals, &xtx_inv, 0, &order);
        let hc0 = hc_cov_params(&x, &residuals, &xtx_inv, HcVariant::Hc0).unwrap();

        assert_matrix_close(&hac, &hc0, 1e-14);
    }

    #[test]
    fn hac_meat_adds_bartlett_weighted_autocovariances() {
        // 1変数・スコア s = [1, 2, 3]（時系列順）、lags=1: Ŝ₀ = 14、Ŝ₁ = s₂s₁ + s₃s₂ = 2 + 6 = 8、
        // w₁ = 1 - 1/2 = 0.5 → Ŝ = 14 + 0.5 × (8 + 8) = 22。
        let s = [1.0, 2.0, 3.0];
        let meat = hac_meat(3, 1, 1, &[0, 1, 2], |i, _| s[i]);
        assert!((*meat.get(0, 0) - 22.0).abs() < 1e-12);

        // 並べ替え順を逆にしても、自己共分散は対称なため同じ値になる。
        let reversed = hac_meat(3, 1, 1, &[2, 1, 0], |i, _| s[i]);
        assert!((*reversed.get(0, 0) - 22.0).abs() < 1e-12);
    }

    fn codes(ids: &[&str]) -> GroupCodes {
        let ids: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
        GroupCodes::from_labels(&ids)
    }

    #[test]
    fn cluster_meat_sums_scores_within_clusters_before_taking_outer_products() {
        // クラスター a = {行0, 行2}、b = {行1}。スコア s = [1, 2, 3] → S_a = 4、S_b = 2。
        let groups = codes(&["a", "b", "a"]);
        let s = [1.0, 2.0, 3.0];

        let (meat, n_groups) = cluster_meat(&groups, 1, |i, _| s[i]);

        assert_eq!(n_groups, 2);
        assert!((*meat.get(0, 0) - (16.0 + 4.0)).abs() < 1e-12);
    }

    #[test]
    fn cluster_meat_handles_zero_columns_and_a_single_row_per_cluster() {
        // 列数0（スコアが無い）でもパニックせず0×0の行列とクラスター数を返す。
        let groups = codes(&["a", "b", "a"]);
        let (meat, n_groups) = cluster_meat(&groups, 0, |_, _| unreachable!());
        assert_eq!((meat.nrows(), meat.ncols(), n_groups), (0, 0, 2));

        // クラスターが全て1行（G = n）なら、行ごとのスコアの外積の和になる。
        let singles = codes(&["x", "y", "z"]);
        let (meat, n_groups) = cluster_meat(&singles, 2, |i, a| (i + 1) as f64 * (a + 1) as f64);
        assert_eq!(n_groups, 3);
        // s_i = (i+1)·[1, 2] → Σ (i+1)² · [[1, 2], [2, 4]] = 14 · [[1, 2], [2, 4]]
        assert_eq!(*meat.get(0, 0), 14.0);
        assert_eq!(*meat.get(0, 1), 28.0);
        assert_eq!(*meat.get(1, 1), 56.0);
    }

    #[test]
    fn cluster_meat_with_one_observation_per_cluster_equals_the_hc0_outer_product() {
        let (x, residuals, _) = single_regressor_case();
        let groups = codes(&["g0", "g1", "g2"]);

        let (meat, n_groups) =
            cluster_meat(&groups, 1, |i, a| (*residuals.get(i, 0)) * (*x.get(i, a)));

        let outer: f64 = (0..3)
            .map(|i| ((*residuals.get(i, 0)) * (*x.get(i, 0))).powi(2))
            .sum();
        assert_eq!(n_groups, 3);
        assert!((*meat.get(0, 0) - outer).abs() < 1e-12);
    }

    #[test]
    fn cluster_correction_is_the_stata_small_sample_factor() {
        // G/(G-1) * (n-1)/(n-k) = (4/3) * (9/7)
        let expected = (4.0 / 3.0) * (9.0 / 7.0);
        assert!((cluster_correction(4, 10, 3) - expected).abs() < 1e-15);
    }

    #[test]
    fn cluster_cov_params_applies_the_correction_to_the_sandwich() {
        let (x, residuals, xtx_inv) = single_regressor_case();
        let groups = codes(&["a", "b", "a"]);

        let cov = cluster_cov_params(&x, &residuals, &xtx_inv, &groups);

        // S_a = e₀x₀ + e₂x₂ = 1 + 6 = 7、S_b = e₁x₁ = -2 → Ŝ = 49 + 4 = 53。
        let inv = *xtx_inv.get(0, 0);
        let expected = cluster_correction(2, 3, 1) * inv * 53.0 * inv;
        assert!((*cov.get(0, 0) - expected).abs() < 1e-12 * expected);
    }

    /// 旧実装（`String`ラベルの`BTreeMap`で集計）をそのまま残した独立なoracle。
    /// `GroupCodes`のコード順（辞書順）・グループ内の観測順が、旧実装とビット単位で同じ
    /// 加算順になることを固定する。
    fn btree_cluster_meat(
        labels: &[String],
        k: usize,
        score: impl Fn(usize, usize) -> f64,
    ) -> (Mat<f64>, usize) {
        let mut indices: std::collections::BTreeMap<&str, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, label) in labels.iter().enumerate() {
            indices.entry(label.as_str()).or_default().push(i);
        }
        let mut s_hat = Mat::<f64>::zeros(k, k);
        for rows in indices.values() {
            let mut s_g = vec![0.0_f64; k];
            for &i in rows {
                for (a, s_g_a) in s_g.iter_mut().enumerate() {
                    *s_g_a += score(i, a);
                }
            }
            for a in 0..k {
                for b in 0..k {
                    *s_hat.get_mut(a, b) += s_g[a] * s_g[b];
                }
            }
        }
        (s_hat, indices.len())
    }

    #[test]
    fn cluster_meat_is_bit_identical_to_the_string_keyed_btreemap_implementation() {
        // 数値文字列のラベル（"10" < "9" の辞書順）で、加算順の違いがあれば丸め誤差として表れる
        // ようにする。クラスター数（1、少数、多数、全行が別クラスター）・列数・行の並び
        // （ランダム／クラスターごとに整列）を変えて確かめる。
        let n = 400;
        // (ラベルの種類数, 列数, ラベルを整列するか)。種類数 n は全行が別クラスター（G = n）。
        for (n_labels, k, sorted) in [
            (37, 3, false),
            (1, 3, false),
            (5, 1, false),
            (150, 8, false),
            (n, 3, false),
            (37, 3, true),
            (n, 2, true),
        ] {
            let mut state = 0x2545_F491_4F6C_DD1D_u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut ids: Vec<usize> = (0..n).map(|_| next() as usize % n_labels).collect();
            if sorted {
                ids.sort_unstable();
            }
            let labels: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
            let scores: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    (0..k)
                        .map(|_| (next() >> 11) as f64 / (1u64 << 53) as f64 * 1e3 - 5e2)
                        .collect()
                })
                .collect();
            let score = |i: usize, a: usize| scores[i][a];

            let (expected, expected_groups) = btree_cluster_meat(&labels, k, score);
            let (actual, actual_groups) = cluster_meat(&GroupCodes::from_labels(&labels), k, score);
            let (actual_keyless, _) =
                cluster_meat(&GroupCodes::from_labels_without_keys(&labels), k, score);

            let case = format!("labels={n_labels} k={k} sorted={sorted}");
            assert_eq!(actual_groups, expected_groups, "{case}");
            for a in 0..k {
                for b in 0..k {
                    assert_eq!(
                        actual.get(a, b).to_bits(),
                        expected.get(a, b).to_bits(),
                        "{case}"
                    );
                    assert_eq!(
                        actual_keyless.get(a, b).to_bits(),
                        expected.get(a, b).to_bits(),
                        "{case}"
                    );
                }
            }
        }
    }
}
