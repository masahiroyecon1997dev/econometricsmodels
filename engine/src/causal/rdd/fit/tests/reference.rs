//! R `rdrobust` 4.1.4の値との照合。
//!
//! 参照値は、`test_support`と同じ式で作ったデータに次を当てて得た
//! （行は`coef`の1行目と3行目、標準誤差・p値・信頼区間も同じ行）。
//!
//! ```r
//! rdrobust(y, x, c = cutoff, h = h, b = b, p = p, q = p + 1, kernel = kernel, vce = vce)
//! ```
//!
//! データ（`tied`は同じ値を作る版）は次のとおり。
//!
//! ```r
//! i <- 0:159
//! x <- 2 * ((i * 0.6180339887498949) %% 1) - 1
//! noise <- (i * 0.7548776662466927) %% 1 - 0.5
//! y <- 0.5 + 1.2 * x + 0.8 * x * x - 1.5 * x * x * x + (x >= 0.1) + 0.6 * noise * (1 + abs(x))
//! tied <- floor(x * 20) / 20
//! dyadic <- floor(x * 64) / 64       # 閾値0.125からの距離が帯域幅ちょうどの行がある
//! keep <- abs(x - 0.1) >= 0.15       # 閾値の近くの行を除く
//! ```
//!
//! 名前が`AUTO_`で始まる参照値は、`h`と`b`を渡さずに（`mserd`の自動選択で）得た。データは次も使う。
//!
//! ```r
//! k <- i %% 3 + 1
//! side <- ifelse(i %% 2 == 0, 1, -1)
//! clustered <- ifelse(i %% 5 == 0, x, 0.1 + side * 0.01 * k)  # 閾値の近くに同じ値が集まる
//! skewed <- (x * x * x)[1:157]                                # 標準偏差より四分位範囲が小さい
//! coarse <- floor(x * 6) / 6                                  # 片側の異なる値が10に満たない
//! mostly <- ifelse(i %% 5 == 0, x, 0.15)                      # 四分位範囲が0
//! y_flat <- ifelse(x >= 0.1, y, 2)                            # 閾値の下の`y`が一定
//! # 閾値の近くの左が疎で、左の100行のうち`k`行が同じ値の重複
//! left <- c(0.08, 0.05, 0.01, -0.04, -0.1, -0.5 - 0.4 * (((5:99) * 0.6180339887498949) %% 1))
//! left[5 + seq_len(k)] <- left[5 + k + seq_len(k)]
//! right <- 0.1 + 0.9 * (((0:299) * 0.7548776662466927) %% 1)
//! ```
//!
//! 最後のデータの`y`は、上と同じ式に`noise <- (j * 0.5698402909980532) %% 1 - 0.5`（`j`は行の番号、
//! 0始まり）を入れる。
//!
//! ```r
//! ```
//!
//! `treated_side = Below`の参照値は、`running`と閾値の符号を反転して得た（左右の数は入れ替える）。

use crate::causal::rdd::test_support::{
    Data, Settings, clustered_data, coarse_data, data, donut_data, dyadic_data, fit,
    flat_side_data, mostly_one_value_data, skewed_data, sparse_data, tied_data,
};
use crate::causal::rdd::{BandwidthMethod, CovType, Kernel, PolynomialOrder, TreatedSide};

/// 各要素は順に`conventional`・`robust`の行、または閾値の`left`・`right`。
struct Expected {
    estimate: [f64; 2],
    std_error: [f64; 2],
    p_value: [f64; 2],
    conf_low: [f64; 2],
    conf_high: [f64; 2],
    /// `bandwidth`・`bias_bandwidth`。
    bandwidths: [f64; 2],
    n_obs: [usize; 2],
    n_effective: [usize; 2],
    n_unique: [usize; 2],
}

const NN: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.11540919413968566, 0.13957004320019867],
    p_value: [2.4729969409415674e-20, 2.1304732420839856e-13],
    conf_low: [0.8401429538147143, 0.7509397166743864],
    conf_high: [1.292538681811864, 1.2980442326605641],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC0: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.09706147448965215, 0.11437015178686424],
    p_value: [4.450756386811928e-28, 3.315613438613163e-19],
    conf_low: [0.8761038235272178, 0.8003305962588421],
    conf_high: [1.2565778120993605, 1.2486533530761084],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC1: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10025898853858325, 0.11816581977882903],
    p_value: [2.0294221878166504e-26, 4.323029367519438e-18],
    conf_low: [0.869836811151252, 0.7928912236973196],
    conf_high: [1.2628448244753263, 1.2560927256376309],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC2: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.10342606719846663, 0.12317740073717222],
    p_value: [6.338601522771465e-25, 9.006016716815725e-17],
    conf_low: [0.8636294510416751, 0.7830687055133603],
    conf_high: [1.2690521845849032, 1.2659152438215902],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const HC3: Expected = Expected {
    estimate: [1.0663408178132892, 1.0244919746674752],
    std_error: [0.11036073795098261, 0.13303600021992845],
    p_value: [4.358770141274975e-22, 1.351506243569356e-14],
    conf_low: [0.8500377461221006, 0.7637462055891528],
    conf_high: [1.2826438895044778, 1.2852377437457976],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const WIDE_H_NN: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.09596275192089103, 0.23929859306234003],
    p_value: [1.6658531304443153e-31, 0.00011087110793542934],
    conf_low: [0.9324981523250224, 0.45598721025847766],
    conf_high: [1.308665227569619, 1.3940204581650633],
    bandwidths: [0.6, 0.4],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const WIDE_H_HC1: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.08495048839483582, 0.19519116012191404],
    p_value: [9.886814326952846e-40, 2.1481391405853586e-06],
    conf_low: [0.9540817922243546, 0.5424361902722282],
    conf_high: [1.2870815876702866, 1.3075714781513126],
    bandwidths: [0.6, 0.4],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const WIDE_H_HC3: Expected = Expected {
    estimate: [1.1205816899473207, 0.9250038342117705],
    std_error: [0.09025177378776593, 0.23563024051733214],
    p_value: [2.1353251774221238e-35, 8.649282801474378e-05],
    conf_low: [0.9436914637824434, 0.463177049129289],
    conf_high: [1.297471916112198, 1.3868306192942519],
    bandwidths: [0.6, 0.4],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const EPANECHNIKOV: Expected = Expected {
    estimate: [1.0799209634825204, 1.0362187933312281],
    std_error: [0.1129232841385339, 0.13927294859804995],
    p_value: [1.1404373504972193e-21, 1.00531877941807e-13],
    conf_low: [0.8585953935550109, 0.7632488300583521],
    conf_high: [1.30124653341003, 1.309188756604104],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const UNIFORM: Expected = Expected {
    estimate: [1.0835671370889837, 1.0434652702192864],
    std_error: [0.10768817503015393, 0.13958600648406644],
    p_value: [8.12622028531793e-24, 7.69524419836521e-14],
    conf_low: [0.8725021924690365, 0.7698817247647418],
    conf_high: [1.294632081708931, 1.317048815673831],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const QUADRATIC_NN: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.1379584116847358, 0.15838913460663004],
    p_value: [1.1306491591985943e-13, 1.3511158876057642e-10],
    conf_low: [0.7539016014711117, 0.7066278393400274],
    conf_high: [1.2946886380039755, 1.3275018380829504],
    bandwidths: [0.6, 0.8],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const QUADRATIC_HC2: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.12180604971713255, 0.1411837575204519],
    p_value: [4.127101763866046e-17, 5.854115326831393e-13],
    conf_low: [0.7855596491928687, 0.7403497587693673],
    conf_high: [1.2630305902822185, 1.2937799186536105],
    bandwidths: [0.6, 0.8],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const TIED_NN: Expected = Expected {
    estimate: [1.0558975581302366, 1.0013690972485974],
    std_error: [0.1259178445662515, 0.16237604467030378],
    p_value: [5.046467057261745e-17, 6.960851601352172e-10],
    conf_low: [0.8091031177694712, 0.683117897742735],
    conf_high: [1.302691998491002, 1.3196202967544597],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [27, 33],
    n_unique: [22, 18],
};

const TIED_HC0: Expected = Expected {
    estimate: [1.0558975581302366, 1.0013690972485974],
    std_error: [0.11357065023326152, 0.14606094947206325],
    p_value: [1.440912817202737e-20, 7.089945368444786e-12],
    conf_low: [0.8333031739722485, 0.7150948967356288],
    conf_high: [1.2784919422882246, 1.287643297761566],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [27, 33],
    n_unique: [22, 18],
};

const BELOW_NN: Expected = Expected {
    estimate: [-1.0663408178132916, -1.024491974667477],
    std_error: [0.11540919413968549, 0.13957004320019836],
    p_value: [2.472996940940746e-20, 2.1304732420835332e-13],
    conf_low: [-1.2925386818118663, -1.2980442326605652],
    conf_high: [-0.840142953814717, -0.7509397166743887],
    bandwidths: [0.4, 0.6],
    n_obs: [88, 72],
    n_effective: [31, 33],
    n_unique: [88, 72],
};

const BELOW_TIED_HC1: Expected = Expected {
    estimate: [-0.40278649849692383, -0.265802819007531],
    std_error: [0.19305369981802778, 0.19289997245374121],
    p_value: [0.03694275230270074, 0.1682246454134641],
    conf_low: [-0.7811647972224649, -0.6438798176356322],
    conf_high: [-0.0244081997713827, 0.11227417962057024],
    bandwidths: [0.4, 0.6],
    n_obs: [92, 68],
    n_effective: [31, 29],
    n_unique: [23, 17],
};

const BELOW_TIED_NN: Expected = Expected {
    estimate: [-0.40278649849692383, -0.265802819007531],
    std_error: [0.12716060858405662, 0.15343040627097382],
    p_value: [0.0015373379285043918, 0.08320238749671306],
    conf_low: [-0.6520167115738695, -0.5665208894319881],
    conf_high: [-0.15355628541997807, 0.034915251416926085],
    bandwidths: [0.4, 0.6],
    n_obs: [92, 68],
    n_effective: [31, 29],
    n_unique: [23, 17],
};

const QUADRATIC_HC1: Expected = Expected {
    estimate: [1.0242951197375436, 1.017064838711489],
    std_error: [0.11655717821506595, 0.13340009520005713],
    p_value: [1.5235483670452427e-18, 2.4561187407672902e-14],
    conf_low: [0.7958472482963979, 0.7556054565851624],
    conf_high: [1.2527429911786894, 1.2785242208378154],
    bandwidths: [0.6, 0.8],
    n_obs: [88, 72],
    n_effective: [47, 48],
    n_unique: [88, 72],
};

const EDGE_UNIFORM_NN: Expected = Expected {
    estimate: [0.5071883405996431, 0.4097743769131843],
    std_error: [0.17844165304671897, 0.20307269665290864],
    p_value: [0.00447864651043718, 0.04360476396546161],
    conf_low: [0.15744912728628202, 0.011759205230055858],
    conf_high: [0.8569275539130042, 0.8077895485963127],
    bandwidths: [0.25, 0.5],
    n_obs: [91, 69],
    n_effective: [20, 21],
    n_unique: [71, 54],
};

const EDGE_UNIFORM_HC1: Expected = Expected {
    estimate: [0.5071883405996431, 0.4097743769131843],
    std_error: [0.22967509813505396, 0.24083917176689526],
    p_value: [0.027224331460625938, 0.0888596347403642],
    conf_low: [0.057033420109234956, -0.062261725816386115],
    conf_high: [0.9573432610900513, 0.8818104796427547],
    bandwidths: [0.25, 0.5],
    n_obs: [91, 69],
    n_effective: [20, 21],
    n_unique: [71, 54],
};

const DONUT_NN: Expected = Expected {
    estimate: [1.1123545124046323, 1.3196247631723974],
    std_error: [0.5537889401145346, 0.9080274453371427],
    p_value: [0.04457687915477064, 0.1461439992663537],
    conf_low: [0.026948134743535856, -0.4600763266623147],
    conf_high: [2.197760890065729, 3.0993258530071097],
    bandwidths: [0.6, 0.8],
    n_obs: [77, 59],
    n_effective: [36, 35],
    n_unique: [77, 59],
};

const DONUT_HC0: Expected = Expected {
    estimate: [1.1123545124046323, 1.3196247631723974],
    std_error: [0.46970882907391204, 0.7718313270081604],
    p_value: [0.017875892419848598, 0.087315431765991],
    conf_low: [0.1917421241992847, -0.19313683990335373],
    conf_high: [2.03296690060998, 2.8323863662481488],
    bandwidths: [0.6, 0.8],
    n_obs: [77, 59],
    n_effective: [36, 35],
    n_unique: [77, 59],
};

const AUTO_NN: Expected = Expected {
    estimate: [1.0304367844280087, 0.99395138674934],
    std_error: [0.13258211762101366, 0.15508931901431552],
    p_value: [7.721704186570994e-15, 1.46576696462461e-10],
    conf_low: [0.7705806088967687, 0.6899819070944386],
    conf_high: [1.2902929599592485, 1.2979208664042414],
    bandwidths: [0.29363367529467754, 0.48096305411643975],
    n_obs: [88, 72],
    n_effective: [23, 24],
    n_unique: [88, 72],
};

const AUTO_HC0: Expected = Expected {
    estimate: [1.0270926918740417, 0.9954641676029599],
    std_error: [0.11090644342386709, 0.12701538727699518],
    p_value: [2.027297298300603e-20, 4.601506036049427e-15],
    conf_low: [0.8097200571098332, 0.7465185830576424],
    conf_high: [1.2444653266382504, 1.2444097521482773],
    bandwidths: [0.27996051077550216, 0.453680670136733],
    n_obs: [88, 72],
    n_effective: [22, 23],
    n_unique: [88, 72],
};

const AUTO_HC1: Expected = Expected {
    estimate: [1.027669051025426, 0.9953632234947056],
    std_error: [0.11583008740542468, 0.1318479707298704],
    p_value: [7.170733056423061e-19, 4.375187728217452e-14],
    conf_low: [0.8006462513846673, 0.7369459494294686],
    conf_high: [1.2546918506661848, 1.2537804975599427],
    bandwidths: [0.2824098550325141, 0.4601059716972068],
    n_obs: [88, 72],
    n_effective: [22, 23],
    n_unique: [88, 72],
};

const AUTO_HC2: Expected = Expected {
    estimate: [1.0281119385456698, 0.9953037658980031],
    std_error: [0.1206638324990656, 0.13892620691168014],
    p_value: [1.589142492546014e-17, 7.820662207472187e-13],
    conf_low: [0.7916151726109276, 0.7230134038423506],
    conf_high: [1.2646087044804122, 1.2675941279536556],
    bandwidths: [0.2840908091143958, 0.4638407520623438],
    n_obs: [88, 72],
    n_effective: [23, 24],
    n_unique: [88, 72],
};

const AUTO_HC3: Expected = Expected {
    estimate: [1.0292221678481237, 0.99428610433147],
    std_error: [0.13105773399989956, 0.151399250088106],
    p_value: [4.055647452922015e-15, 5.123164809456877e-11],
    conf_low: [0.7723537293128901, 0.6975490268724097],
    conf_high: [1.2860906063833573, 1.2910231817905302],
    bandwidths: [0.288293375916301, 0.47554650422372335],
    n_obs: [88, 72],
    n_effective: [23, 24],
    n_unique: [88, 72],
};

const AUTO_EPANECHNIKOV: Expected = Expected {
    estimate: [1.0413839988933526, 1.0113520312903748],
    std_error: [0.13464605005485134, 0.15820722050480363],
    p_value: [1.0402790070158938e-14, 1.6311174273165671e-10],
    conf_low: [0.7774825901252667, 0.701271577006773],
    conf_high: [1.3052854076614386, 1.3214324855739765],
    bandwidths: [0.27239705165558037, 0.4552308203125936],
    n_obs: [88, 72],
    n_effective: [21, 22],
    n_unique: [88, 72],
};

const AUTO_UNIFORM: Expected = Expected {
    estimate: [1.0247395905987253, 1.0141413739164105],
    std_error: [0.14147211847220148, 0.16745193817348006],
    p_value: [4.3756369538205115e-13, 1.3927675377318784e-09],
    conf_low: [0.7474593335766269, 0.6859416059549618],
    conf_high: [1.3020198476208238, 1.342341141877859],
    bandwidths: [0.217313119335511, 0.38763159739887554],
    n_obs: [88, 72],
    n_effective: [17, 19],
    n_unique: [88, 72],
};

const AUTO_QUADRATIC_NN: Expected = Expected {
    estimate: [0.9717761706602559, 0.9481939757005557],
    std_error: [0.16732038075166528, 0.18957425365245403],
    p_value: [6.32700143225446e-09, 5.682630160704616e-07],
    conf_low: [0.6438342505074631, 0.576635266145685],
    conf_high: [1.2997180908130486, 1.3197526852554264],
    bandwidths: [0.38546965438413605, 0.5315826945535513],
    n_obs: [88, 72],
    n_effective: [30, 32],
    n_unique: [88, 72],
};

const AUTO_QUADRATIC_HC2: Expected = Expected {
    estimate: [0.9662335607730066, 0.9460139047685399],
    std_error: [0.14529530544097569, 0.16411656121393356],
    p_value: [2.928220532061269e-11, 8.200689555016466e-09],
    conf_low: [0.6814599949859478, 0.624351355522667],
    conf_high: [1.2510071265600655, 1.2676764540144128],
    bandwidths: [0.37927622551396895, 0.5201627208893355],
    n_obs: [88, 72],
    n_effective: [30, 31],
    n_unique: [88, 72],
};

const AUTO_TIED_NN: Expected = Expected {
    estimate: [1.0385311009357172, 1.003333582965591],
    std_error: [0.14538977794744012, 0.178295771617497],
    p_value: [9.126116787383408e-13, 1.8299398576851786e-08],
    conf_low: [0.7535723724384589, 0.6538802919995181],
    conf_high: [1.3234898294329756, 1.3527868739316637],
    bandwidths: [0.31480672247356023, 0.5484885602509129],
    n_obs: [88, 72],
    n_effective: [24, 29],
    n_unique: [22, 18],
};

const AUTO_TIED_HC0: Expected = Expected {
    estimate: [1.0386546805679888, 1.0036663101533643],
    std_error: [0.1304838865102958, 0.160040117568027],
    p_value: [1.7200791239500463e-15, 3.579494226330854e-10],
    conf_low: [0.7829109624449972, 0.6899934436384754],
    conf_high: [1.2943983986909804, 1.3173391766682532],
    bandwidths: [0.31381487425449733, 0.5429171914466655],
    n_obs: [88, 72],
    n_effective: [24, 29],
    n_unique: [22, 18],
};

const AUTO_BELOW_NN: Expected = Expected {
    estimate: [-1.03043678442797, -0.9939513867492955],
    std_error: [0.13258211762104627, 0.15508931901435563],
    p_value: [7.72170418670536e-15, 1.4657669646432988e-10],
    conf_low: [-1.2902929599592738, -1.2979208664042754],
    conf_high: [-0.7705806088966661, -0.6899819070943156],
    bandwidths: [0.2936336752945075, 0.48096305411618223],
    n_obs: [88, 72],
    n_effective: [23, 24],
    n_unique: [88, 72],
};

const AUTO_CLUSTERED_NN: Expected = Expected {
    estimate: [0.9667480787991535, 0.9722503033806162],
    std_error: [0.0453048508225852, 0.05640717949727705],
    p_value: [4.9621998164572446e-101, 1.418620063737761e-66],
    conf_low: [0.8779522028619267, 0.8616942630964671],
    conf_high: [1.0555439547363803, 1.0828063436647655],
    bandwidths: [0.32185661698900153, 0.5246396640338109],
    n_obs: [83, 77],
    n_effective: [70, 68],
    n_unique: [22, 16],
};

const AUTO_CLUSTERED_HC1: Expected = Expected {
    estimate: [0.9675371236150714, 0.9702651704046193],
    std_error: [0.042086307144202154, 0.052361016320099055],
    p_value: [5.956547943602227e-117, 1.1763642038755151e-76],
    conf_low: [0.8850494773701444, 0.8676394642233112],
    conf_high: [1.0500247698599983, 1.0728908765859275],
    bandwidths: [0.32581075522312186, 0.5006074747279624],
    n_obs: [83, 77],
    n_effective: [70, 68],
    n_unique: [22, 16],
};

const AUTO_SKEWED_NN: Expected = Expected {
    estimate: [1.017081870840697, 1.0233201522106794],
    std_error: [0.0535363318319226, 0.0585242757057302],
    p_value: [1.7725391191656388e-80, 1.8512167279433931e-68],
    conf_low: [0.9121525885857434, 0.9086146796061558],
    conf_high: [1.1220111530956505, 1.138025624815203],
    bandwidths: [0.2958501125303838, 0.39101179543714154],
    n_obs: [79, 78],
    n_effective: [53, 52],
    n_unique: [79, 78],
};

const AUTO_SKEWED_HC0: Expected = Expected {
    estimate: [1.0180055022991028, 1.0246252358599166],
    std_error: [0.04779997301074591, 0.0523980297825659],
    p_value: [1.2051725257961404e-100, 3.7656609174027836e-85],
    conf_low: [0.9243192767360542, 0.9219269846252304],
    conf_high: [1.1116917278621514, 1.127323487094603],
    bandwidths: [0.28682900897415053, 0.37648070054702143],
    n_obs: [79, 78],
    n_effective: [53, 51],
    n_unique: [79, 78],
};

const AUTO_SHARE_19: Expected = Expected {
    estimate: [1.2323398577463123, 1.2023036680872785],
    std_error: [0.13373305881632633, 0.14562638385632032],
    p_value: [3.1150140177490367e-20, 1.5052961553697675e-16],
    conf_low: [0.970227878923936, 0.9168812005300856],
    conf_high: [1.4944518365686885, 1.4877261356444715],
    bandwidths: [0.5126590252475628, 0.7460635105613441],
    n_obs: [100, 300],
    n_effective: [5, 171],
    n_unique: [81, 300],
};

const AUTO_SHARE_20: Expected = Expected {
    estimate: [1.2325634990697192, 1.2046602384795162],
    std_error: [0.13370759881534672, 0.14381921680501683],
    p_value: [3.017057705873814e-20, 5.4658454061239756e-17],
    conf_low: [0.9705014209323093, 0.9227797532569255],
    conf_high: [1.494625577207129, 1.4865407237021069],
    bandwidths: [0.5181353913113885, 0.7409735168980159],
    n_obs: [100, 300],
    n_effective: [5, 173],
    n_unique: [80, 300],
};

const AUTO_SHARE_21: Expected = Expected {
    estimate: [1.3148219229214604, 1.3969824326756002],
    std_error: [0.12119027469842612, 0.13010952253339902],
    p_value: [2.010986284993255e-27, 6.82453601355396e-27],
    conf_low: [1.0772933492360295, 1.1419724544644354],
    conf_high: [1.5523504966068913, 1.651992410886765],
    bandwidths: [0.16824930899326238, 0.5946671443514706],
    n_obs: [100, 300],
    n_effective: [4, 58],
    n_unique: [79, 300],
};

const AUTO_COARSE_NN: Expected = Expected {
    estimate: [0.21431528615695816, 0.019190513749639315],
    std_error: [0.29443611862143504, 0.35279670198198204],
    p_value: [0.46668470977207704, 0.9566201526719025],
    conf_low: [-0.3627689020888175, -0.672278315999556],
    conf_high: [0.7913994744027338, 0.7106593434988346],
    bandwidths: [0.36827467727456475, 0.6513437049885105],
    n_obs: [94, 66],
    n_effective: [26, 27],
    n_unique: [7, 5],
};

const AUTO_COARSE_HC1: Expected = Expected {
    estimate: [0.2143152861569635, 0.018279069431523576],
    std_error: [0.2944612479524272, 0.3497373316717083],
    p_value: [0.4667227389457344, 0.9583174322547349],
    conf_low: [-0.3628181546725123, -0.667193504694164],
    conf_high: [0.7914487269864393, 0.7037516435572112],
    bandwidths: [0.38054572576264006, 0.6489859363434697],
    n_obs: [94, 66],
    n_effective: [26, 27],
    n_unique: [7, 5],
};

const AUTO_MOSTLY_ONE_VALUE: Expected = Expected {
    estimate: [0.9901434678007471, 0.9733011734368893],
    std_error: [0.1493053401818504, 0.2062158801290329],
    p_value: [3.3191415752407815e-11, 2.3605715531446456e-06],
    conf_low: [0.6975103783448194, 0.5691254753437558],
    conf_high: [1.2827765572566747, 1.3774768715300227],
    bandwidths: [0.27016181869168776, 0.41452867817569367],
    n_obs: [19, 141],
    n_effective: [6, 131],
    n_unique: [19, 14],
};

const AUTO_FLAT_SIDE: Expected = Expected {
    estimate: [-0.30668948035332777, -0.3158742798717218],
    std_error: [0.07832038544330498, 0.09237222810378148],
    p_value: [9.009292871463314e-05, 0.0006271774780680338],
    conf_low: [-0.4601946150775006, -0.49692052012685206],
    conf_high: [-0.15318434562915492, -0.1348280396165915],
    bandwidths: [0.2562857260193854, 0.3844420529044686],
    n_obs: [88, 72],
    n_effective: [19, 21],
    n_unique: [88, 72],
};

const AUTO_EDGE_NN: Expected = Expected {
    estimate: [0.44727699021544254, 0.6486083531888829],
    std_error: [0.199497713345403, 0.21630169447011913],
    p_value: [0.024960362559572905, 0.002711980644071703],
    conf_low: [0.05626865706035705, 0.22466482223246292],
    conf_high: [0.8382853233705281, 1.0725518841453028],
    bandwidths: [0.1915210093887909, 0.27939960698545396],
    n_obs: [144, 16],
    n_effective: [14, 15],
    n_unique: [144, 16],
};

const AUTO_EDGE_HC2: Expected = Expected {
    estimate: [0.43927992043916575, 0.8773694697730687],
    std_error: [0.24890729145605028, 0.581231466954906],
    p_value: [0.077591756661069, 0.13117080469603232],
    conf_low: [-0.048569406304107, -0.2618232721399294],
    conf_high: [0.9271292471824385, 2.016562211686067],
    bandwidths: [0.2017554008695637, 0.2931819472844908],
    n_obs: [153, 7],
    n_effective: [17, 7],
    n_unique: [153, 7],
};

const AUTO_BELOW_TIED_HC1: Expected = Expected {
    estimate: [-0.1953026809796219, -0.11084281990598499],
    std_error: [0.18963658004841885, 0.19531195528260867],
    p_value: [0.3030669347322138, 0.5703631018020765],
    conf_low: [-0.5669835480258698, -0.49364721800999545],
    conf_high: [0.17637818606662597, 0.27196157819802547],
    bandwidths: [0.24932873097519154, 0.4406467216887789],
    n_obs: [92, 68],
    n_effective: [20, 17],
    n_unique: [23, 17],
};

const AUTO_OUTLIER_HC0: Expected = Expected {
    estimate: [1.0816053117014808, 1.042172760265815],
    std_error: [0.11713785410298164, 0.12991706292982708],
    p_value: [2.616601134748114e-20, 1.0418016749678718e-15],
    conf_low: [0.8520193364333294, 0.7875399959461302],
    conf_high: [1.311191286969632, 1.2968055245855],
    bandwidths: [0.2342369224138662, 0.45483910311840786],
    n_obs: [88, 73],
    n_effective: [18, 20],
    n_unique: [88, 73],
};

const AUTO_OUTLIER_NN: Expected = Expected {
    estimate: [1.0986793299006947, 1.0691451790926862],
    std_error: [0.13458371688262485, 0.15825935327147],
    p_value: [3.253506762156401e-16, 1.421939572180624e-11],
    conf_low: [0.8349000919052149, 0.758962546464004],
    conf_high: [1.3624585678961747, 1.3793278117213685],
    bandwidths: [0.24132970827135553, 0.44740681273091926],
    n_obs: [88, 73],
    n_effective: [19, 21],
    n_unique: [88, 73],
};

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-8 * expected.abs(),
        "{label}: {actual:e} vs {expected:e}"
    );
}

fn check(data: &Data, settings: Settings, expected: &Expected) {
    let result = fit(data, settings).expect("the reference case is estimable");
    for (i, row) in [result.conventional(), result.robust()].iter().enumerate() {
        assert_close(row.estimate, expected.estimate[i], "estimate");
        assert_close(row.std_error, expected.std_error[i], "std_error");
        assert_close(row.inference.p_value, expected.p_value[i], "p_value");
        assert_close(row.inference.conf_low, expected.conf_low[i], "conf_low");
        assert_close(row.inference.conf_high, expected.conf_high[i], "conf_high");
    }
    let bandwidths = result.bandwidths();
    assert_close(bandwidths.bandwidth(), expected.bandwidths[0], "bandwidth");
    assert_close(
        bandwidths.bias_bandwidth(),
        expected.bandwidths[1],
        "bias_bandwidth",
    );
    for (actual, expected) in [
        (result.n_obs_by_side(), expected.n_obs),
        (result.n_effective(), expected.n_effective),
        (result.n_unique(), expected.n_unique),
    ] {
        assert_eq!([actual.left, actual.right], expected);
    }
}

fn with_cov(cov_type: CovType) -> Settings {
    Settings {
        cov_type,
        ..Settings::default()
    }
}

/// `h > b`（窓が`h`で決まり、ロバスト行の残差は`b`の外へ外挿した値を含む）。
fn wide_h(cov_type: CovType) -> Settings {
    Settings {
        bandwidth: 0.6,
        bias_bandwidth: 0.4,
        cov_type,
        ..Settings::default()
    }
}

fn quadratic(cov_type: CovType) -> Settings {
    Settings {
        order: PolynomialOrder::Quadratic,
        bandwidth: 0.6,
        bias_bandwidth: 0.8,
        cov_type,
        ..Settings::default()
    }
}

fn below(cov_type: CovType) -> Settings {
    Settings {
        treated_side: TreatedSide::Below,
        cov_type,
        ..Settings::default()
    }
}

#[test]
fn nearest_neighbor_variance_matches_rdrobust() {
    check(&data(), Settings::default(), &NN);
}

#[test]
fn heteroskedasticity_robust_variances_match_rdrobust() {
    for (cov_type, expected) in [
        (CovType::Hc0, &HC0),
        (CovType::Hc1, &HC1),
        (CovType::Hc2, &HC2),
        (CovType::Hc3, &HC3),
    ] {
        check(&data(), with_cov(cov_type), expected);
    }
}

#[test]
fn a_bandwidth_wider_than_the_bias_bandwidth_matches_rdrobust() {
    check(&data(), wide_h(CovType::Nn), &WIDE_H_NN);
    check(&data(), wide_h(CovType::Hc1), &WIDE_H_HC1);
    check(&data(), wide_h(CovType::Hc3), &WIDE_H_HC3);
}

#[test]
fn the_other_kernels_match_rdrobust() {
    for (kernel, expected) in [
        (Kernel::Epanechnikov, &EPANECHNIKOV),
        (Kernel::Uniform, &UNIFORM),
    ] {
        let settings = Settings {
            kernel,
            ..Settings::default()
        };
        check(&data(), settings, expected);
    }
}

#[test]
fn local_quadratic_matches_rdrobust() {
    check(&data(), quadratic(CovType::Nn), &QUADRATIC_NN);
    check(&data(), quadratic(CovType::Hc1), &QUADRATIC_HC1);
    check(&data(), quadratic(CovType::Hc2), &QUADRATIC_HC2);
}

#[test]
fn tied_values_of_the_running_variable_match_rdrobust() {
    check(&tied_data(), Settings::default(), &TIED_NN);
    check(&tied_data(), with_cov(CovType::Hc0), &TIED_HC0);
}

/// 閾値ちょうどの観測（4行）が左の処置側に入る。
#[test]
fn treatment_below_the_cutoff_matches_the_mirrored_design() {
    check(&data(), below(CovType::Nn), &BELOW_NN);
    check(&tied_data(), below(CovType::Hc1), &BELOW_TIED_HC1);
    check(&tied_data(), below(CovType::Nn), &BELOW_TIED_NN);
}

/// `uniform`は帯域幅ちょうどの距離の観測を含む（2進で表せる値なので、丸めで出入りしない）。
#[test]
fn observations_exactly_at_the_bandwidths_match_rdrobust() {
    for (cov_type, expected) in [
        (CovType::Nn, &EDGE_UNIFORM_NN),
        (CovType::Hc1, &EDGE_UNIFORM_HC1),
    ] {
        let settings = Settings {
            cutoff: 0.125,
            bandwidth: 0.25,
            bias_bandwidth: 0.5,
            kernel: Kernel::Uniform,
            cov_type,
            ..Settings::default()
        };
        check(&dyadic_data(), settings, expected);
    }
}

/// 閾値の近くに観測が無いと、切片は外挿になり当てはめの条件が悪くなる。
#[test]
fn a_gap_around_the_cutoff_matches_rdrobust() {
    check(&donut_data(), quadratic(CovType::Nn), &DONUT_NN);
    check(&donut_data(), quadratic(CovType::Hc0), &DONUT_HC0);
}

fn automatic(cov_type: CovType) -> Settings {
    Settings {
        automatic: true,
        cov_type,
        ..Settings::default()
    }
}

#[test]
fn the_selected_bandwidths_match_rdrobust_for_each_variance() {
    for (cov_type, expected) in [
        (CovType::Nn, &AUTO_NN),
        (CovType::Hc0, &AUTO_HC0),
        (CovType::Hc1, &AUTO_HC1),
        (CovType::Hc2, &AUTO_HC2),
        (CovType::Hc3, &AUTO_HC3),
    ] {
        check(&data(), automatic(cov_type), expected);
    }
    let result = fit(&data(), automatic(CovType::Nn)).unwrap();
    assert_eq!(result.bandwidth_method(), BandwidthMethod::Mserd);
    let manual = fit(&data(), Settings::default()).unwrap();
    assert_eq!(manual.bandwidth_method(), BandwidthMethod::Manual);
}

#[test]
fn the_selected_bandwidths_match_rdrobust_for_each_kernel_and_order() {
    for (kernel, expected) in [
        (Kernel::Epanechnikov, &AUTO_EPANECHNIKOV),
        (Kernel::Uniform, &AUTO_UNIFORM),
    ] {
        let settings = Settings {
            kernel,
            ..automatic(CovType::Nn)
        };
        check(&data(), settings, expected);
    }
    for (cov_type, expected) in [
        (CovType::Nn, &AUTO_QUADRATIC_NN),
        (CovType::Hc2, &AUTO_QUADRATIC_HC2),
    ] {
        let settings = Settings {
            order: PolynomialOrder::Quadratic,
            ..automatic(cov_type)
        };
        check(&data(), settings, expected);
    }
    check(&tied_data(), automatic(CovType::Nn), &AUTO_TIED_NN);
    check(&tied_data(), automatic(CovType::Hc0), &AUTO_TIED_HC0);
    let below = Settings {
        treated_side: TreatedSide::Below,
        ..automatic(CovType::Nn)
    };
    check(&data(), below, &AUTO_BELOW_NN);
}

/// 同じ値が多いと、`c`と`d`の窓は各側の10番目に近い異なる値まで広がる。
#[test]
fn heavy_mass_points_widen_the_preliminary_windows_as_rdrobust_does() {
    let data = clustered_data();
    check(&data, automatic(CovType::Nn), &AUTO_CLUSTERED_NN);
    check(&data, automatic(CovType::Hc1), &AUTO_CLUSTERED_HC1);
}

/// 裾が重いと経験則は四分位範囲を使う（分位点の定義が効く）。
#[test]
fn a_skewed_running_variable_uses_the_interquartile_range_as_rdrobust_does() {
    for (cov_type, expected) in [
        (CovType::Nn, &AUTO_SKEWED_NN),
        (CovType::Hc0, &AUTO_SKEWED_HC0),
    ] {
        let settings = Settings {
            cutoff: 0.0,
            ..automatic(cov_type)
        };
        check(&skewed_data(), settings, expected);
    }
}

/// 左の同じ値の割合が0.19・0.20では`c`と`d`の窓を広げず、0.21では広げる（0.20は丸めで0.2に
/// わずかに足りない）。片側だけの重複でも効く。
#[test]
fn the_share_of_tied_values_switches_the_wider_preliminary_windows_as_rdrobust_does() {
    for (k, expected) in [
        (19, &AUTO_SHARE_19),
        (20, &AUTO_SHARE_20),
        (21, &AUTO_SHARE_21),
    ] {
        check(&sparse_data(k), automatic(CovType::Hc0), expected);
    }
}

#[test]
fn few_distinct_values_and_a_zero_interquartile_range_match_rdrobust() {
    check(&coarse_data(), automatic(CovType::Nn), &AUTO_COARSE_NN);
    check(&coarse_data(), automatic(CovType::Hc1), &AUTO_COARSE_HC1);
    check(
        &mostly_one_value_data(),
        automatic(CovType::Nn),
        &AUTO_MOSTLY_ONE_VALUE,
    );
}

/// 片側だけ残差が0でも、推定できる。
#[test]
fn a_constant_outcome_on_one_side_is_selected_as_rdrobust_does() {
    check(&flat_side_data(), automatic(CovType::Hc0), &AUTO_FLAT_SIDE);
}

/// 閾値が値域の端に寄り、片側の観測が少ない。
#[test]
fn a_cutoff_near_the_edge_matches_rdrobust() {
    for (cutoff, cov_type, expected) in [
        (0.8, CovType::Nn, &AUTO_EDGE_NN),
        (0.9, CovType::Hc2, &AUTO_EDGE_HC2),
    ] {
        let settings = Settings {
            cutoff,
            ..automatic(cov_type)
        };
        check(&data(), settings, expected);
    }
    let below = Settings {
        treated_side: TreatedSide::Below,
        ..automatic(CovType::Hc1)
    };
    check(&tied_data(), below, &AUTO_BELOW_TIED_HC1);
}

/// `running`に外れ値が1つあると、全体の当てはめは手動指定の条件数の上限を超えるが、`rdrobust`と
/// 同じ値を選ぶ。
#[test]
fn an_outlier_in_the_running_variable_matches_rdrobust() {
    let mut data = data();
    data.running.push(1000.0);
    data.y.push(3.0);
    for (cov_type, expected) in [
        (CovType::Hc0, &AUTO_OUTLIER_HC0),
        (CovType::Nn, &AUTO_OUTLIER_NN),
    ] {
        let settings = Settings {
            kernel: Kernel::Uniform,
            ..automatic(cov_type)
        };
        check(&data, settings, expected);
    }
}
