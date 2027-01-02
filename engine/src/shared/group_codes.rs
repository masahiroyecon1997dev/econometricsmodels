//! グループ識別子（クラスター列・パネルのentity/time列）の整数コード化。
//!
//! クラスターロバスト分散・FE/REのwithin変換等、「行がどのグループに属するか」を引く処理は
//! `String`をキーにしたハッシュ表・`BTreeMap`で毎回引き直すと遅い（`GroupCodes`のdoc参照）。
//! 一度だけ整数コードに変換し、以降はコードで配列を直接引く。クラスター列・パネルのentity/timeは
//! 呼び出し側（`engine_pybind`）が、行ごとの`String`を作らずにコード化して`CovType::Cluster`・
//! `FeInput`/`ReInput`・`TimeKeys`に渡す（ラベルの`String`列から作る簡便版は、構築時に同じ
//! コードに変換する）。コードの順序は`BTreeMap<&str, _>`の反復順（キーの辞書順）と同じで、
//! グループ間の加算順（`Σ_g S_g S_g'`）が変わらないため、結果はビット単位で同じになる。

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::shared::error::CommonError;

/// グループ識別子（クラスター列・パネルのentity/time列等、同一性だけが意味を持つ`String`列）を、
/// 整数コードに一度だけ変換したもの。
///
/// within変換・準偏差変換・グループ平均・クラスター/DKの集計は、行ごとに「どのグループか」を
/// 引く処理を列ごと・統計量ごとに繰り返す。`String`をキーにしたハッシュ表・`BTreeMap`で毎回
/// 引き直すと、大標本（n=1,000,000・エンティティ166,666）では1列あたり約0.2秒かかり、FE/REの
/// 計算時間の大半を占めていた（QR分解よりはるかに重い）。`FeInput`/`ReInput`の構築時、または
/// クラスター列を`CovType::Cluster`等に渡す時点で一度だけコード化して保持し、以降はコードで
/// 配列を直接引く（1列あたり数ms）。
///
/// **コードの順序は、`from_labels`ではキーの辞書順（`String`の`Ord`、旧実装の
/// `BTreeMap<&str, _>`の反復順と同じ）にする**。グループ間の加算順（クラスターの
/// `Σ_g S_g S_g'`等）・between回帰の行順を旧実装と同じに保ち、結果をビット単位で
/// 変えないため。時点だけは、DKの時系列順序が値の順序で決まる必要があるため、
/// `TimeKeys`が`from_labels_ordered`/`from_factorized_ordered`で値の順序のコードを振る
/// （`TimeKeys`のdoc参照）。
/// グループ内の行は観測順に積む（`group_indices`の安定な計数ソート）。
///
/// クラスター列は`CovType::Cluster { groups }`・`WeightType::Cluster { groups }`・
/// `FeCovType::Cluster`/`ReCovType::Cluster`が`Option<GroupCodes>`で受け取る（同じ型で揃える）。
/// 構築は[`Self::from_labels`]/[`Self::from_labels_without_keys`]（ラベルの`String`列から）と
/// [`Self::from_factorized`]/[`Self::from_factorized_without_keys`]（呼び出し側が行ごとの
/// `String`を作らずに振った仮コードから。`engine_pybind`はこちら）が公開で、コードの参照・
/// 集計用の読み出し口は`engine`内部専用（`pub(crate)`）。
///
/// パネルの`FeInput`/`ReInput`のentity（`from_group_codes`、キー付き）と`TimeKeys`
/// （`*_factorized`）も、同じ型のコードで受け取る。ラベルの`String`列から作る簡便版
/// （`from_columns`/`from_columns_ordered`・`TimeKeys::lexicographic`等）は、内部でこの型に
/// 変換して渡す。
///
/// # 公開型としての約束事
/// - **コードの行数は、渡す先のデータの行数`n`と一致させる。** 食い違うコードは、各`fit()`が
///   クラスター数の検証（`validate_cluster_groups`）で`CommonError::ClusterDimensionMismatch`
///   にする（集計には進まない）。
/// - **キーの有無は構築方法で決まる。** `from_labels_without_keys`・
///   `from_factorized_without_keys`で作ったコードは`keys()`を呼べない（panicする）。
///   `CovType::Cluster`等のクラスター用の`groups`はキー無しで渡されうるので、クラスターの
///   検証・集計は`keys()`を使わない。`keys()`が要る処理（パネルのentity/time、固定効果のキー）は、
///   キー付きのコンストラクタ（`from_labels`/`from_labels_ordered`/`from_factorized`/
///   `from_factorized_ordered`）で作ったコードだけに使う。
/// - **等価性（`==`）は`codes`と`counts`だけで判定し、キーの有無・内容は見ない。** キーは
///   メタ情報で、同じ行ごとの割り当てなら`from_labels`と`from_labels_without_keys`のコードは
///   等しい（`CovType`等の`PartialEq`もこれを引き継ぐ）。
#[derive(Debug, Clone)]
pub struct GroupCodes {
    /// 各行のグループコード（長さ`n`、値は`0..n_groups`）。
    codes: Vec<usize>,
    /// グループごとの観測数（長さ`n_groups`、コード順）。
    counts: Vec<usize>,
    /// グループのキー（長さ`n_groups`、コード順）。`from_labels_without_keys`・
    /// `from_factorized_without_keys`で作ったコードは
    /// `None`（クラスターの検証・集計はコードと観測数だけを使い、キーの`String`を
    /// `n_groups`個確保する無駄を省く）。
    keys: Option<Vec<String>>,
}

impl PartialEq for GroupCodes {
    /// `codes`と`counts`だけを比べる（キーの有無・内容は見ない。型のdoc参照）。`counts`は
    /// `codes`から決まるが、同時に比べて不整合なコードを等しいとみなさない。
    fn eq(&self, other: &Self) -> bool {
        self.codes == other.codes && self.counts == other.counts
    }
}

impl Eq for GroupCodes {}

impl GroupCodes {
    /// 各行のラベル`labels`を辞書順の整数コードに変換する。ハッシュは`labels`全体に1回、
    /// ソートはユニークなキー（`n_groups`個）にだけ行う。
    pub fn from_labels(labels: &[String]) -> Self {
        Self::build(labels, |_, _| Ordering::Equal, true)
    }

    /// [`Self::from_labels`]と同じコード・観測数・グループ内の行順で、グループのキー（`keys`）だけ
    /// 作らない。クラスターロバスト分散のように、検証（クラスター数）と集計（コードによる足し込み）に
    /// コードと観測数しか使わない呼び出し向け（グループ数が多いときの`String`の確保を省く）。
    /// `keys()`は呼べない（`engine`内部の読み出し口で、キー無しのコードに呼ぶとpanicする）。
    pub fn from_labels_without_keys(labels: &[String]) -> Self {
        Self::build(labels, |_, _| Ordering::Equal, false)
    }

    /// `ids`を整数コードに変換する。コードの順序は`compare_rows`（各キーが最初に現れた行の
    /// インデックス2つを比べる）で決め、同順位は`String`の辞書順で決める。`from_labels`は
    /// `compare_rows`が常に`Equal`の場合（辞書順のみ）にあたる。
    ///
    /// 同じキーの行は同じ順序づけの値を持つこと（`TimeKeys`の各コンストラクタが保証する）。
    /// 異なるキーが同順位になるのは、値としては等しい別表記（浮動小数点の`0.0`と`-0.0`等）
    /// だけで、その2つの順序はキーの辞書順で行の並びに依らず決まる。
    pub(crate) fn from_labels_ordered(
        ids: &[String],
        compare_rows: impl Fn(usize, usize) -> Ordering,
    ) -> Self {
        Self::build(ids, compare_rows, true)
    }

    /// 各行がどの「仮グループ」に属するか（`codes`、値は`0..labels.len()`）と、仮グループごとの
    /// ラベルの文字列表現（`labels`）から、[`Self::from_labels_without_keys`]と同じコードを作る。
    /// 行ごとの`String`を作らずにコード化したい呼び出し側（`engine_pybind`が整数列を
    /// そのままハッシュして仮コードを振る場合等）向け。
    ///
    /// 仮コードの振り方は呼び出し側の自由（出現順でなくてよい）。コードの順序はここで`labels`の
    /// 辞書順（`from_labels`と同じ規則。順序の規則はこの型だけが持つ）に振り直し、同じ文字列に
    /// なる仮グループは1つのグループにまとめる（ラベルの文字列表現が値の同一性と一対一でない
    /// 型でも、`from_labels`と同じグルーピングになる）。
    ///
    /// # Errors
    /// `codes`に`labels.len()`以上の値がある、または使われていない仮コードがある場合
    /// （呼び出し側の実装誤り。`CommonError::Internal`）。
    pub fn from_factorized_without_keys(
        codes: Vec<usize>,
        labels: &[&str],
    ) -> Result<Self, CommonError> {
        Self::from_factorized_with(codes, labels, |_, _| Ordering::Equal, false)
    }

    /// [`Self::from_factorized_without_keys`]と同じだが、グループのキー（`keys()`）も作る。
    /// パネルのentityのように、固定効果のキーとしてラベルが要る列向け。
    ///
    /// # Errors
    /// `from_factorized_without_keys`と同じ。
    pub fn from_factorized(codes: Vec<usize>, labels: &[&str]) -> Result<Self, CommonError> {
        Self::from_factorized_with(codes, labels, |_, _| Ordering::Equal, true)
    }

    /// [`Self::from_factorized`]で、コードの順序を`compare_provisional`（2つの仮コードを比べる。
    /// 同順位は`labels`の辞書順）で決める版。`TimeKeys`のように、時点の順序が値の順序で
    /// 決まる列向け（`from_labels_ordered`の仮コード版）。同じ`labels`の仮コード同士は
    /// `Equal`にすること（併合は並べ替え後に隣り合うことを使う）。
    ///
    /// # Errors
    /// `from_factorized_without_keys`と同じ。加えて、同じラベルの仮コード同士を`Equal`にしない
    /// 比較関数で、併合されずにキーが重複した場合も`Err`にする。
    pub(crate) fn from_factorized_ordered(
        codes: Vec<usize>,
        labels: &[&str],
        compare_provisional: impl Fn(usize, usize) -> Ordering,
    ) -> Result<Self, CommonError> {
        Self::from_factorized_with(codes, labels, compare_provisional, true)
    }

    fn from_factorized_with(
        codes: Vec<usize>,
        labels: &[&str],
        compare_provisional: impl Fn(usize, usize) -> Ordering,
        with_keys: bool,
    ) -> Result<Self, CommonError> {
        let mut used = vec![false; labels.len()];
        for &c in &codes {
            match used.get_mut(c) {
                Some(slot) => *slot = true,
                None => {
                    return Err(CommonError::internal(format!(
                        "group code {c} is out of range for {} labels",
                        labels.len()
                    )));
                }
            }
        }
        if let Some(unused) = used.iter().position(|&u| !u) {
            return Err(CommonError::internal(format!(
                "group code {unused} is never used by any row"
            )));
        }
        let result = Self::finish(codes, labels, compare_provisional, with_keys);
        // 同じラベルの仮グループは併合されるはずだが、`compare_provisional`が同じラベルの仮コードに
        // `Equal`を返さないと、並べ替え後に隣り合わず重複したキーが残る（呼び出し側の契約違反）。
        // キーの重複は固定効果のキー衝突などに化けるため、黙って受け入れずにここで弾く。
        if let Some(keys) = &result.keys {
            let mut seen: std::collections::HashSet<&str> =
                std::collections::HashSet::with_capacity(keys.len());
            if let Some(duplicate) = keys.iter().find(|k| !seen.insert(k.as_str())) {
                return Err(CommonError::internal(format!(
                    "group label '{duplicate}' appears in more than one group; provisional \
                     groups with the same label must compare as equal"
                )));
            }
        }
        Ok(result)
    }

    /// キー（`keys()`）を持つか。キー無しのコード（`*_without_keys`で作ったもの）では`false`。
    pub fn has_keys(&self) -> bool {
        self.keys.is_some()
    }

    fn build(
        ids: &[String],
        compare_rows: impl Fn(usize, usize) -> Ordering,
        with_keys: bool,
    ) -> Self {
        // 1. 出現順の仮コード（ハッシュ1回/行）。キーごとに最初に現れた行も控える。
        let mut first_seen: HashMap<&str, usize> = HashMap::new();
        let mut unique: Vec<&str> = Vec::new();
        let mut first_row: Vec<usize> = Vec::new();
        let codes: Vec<usize> = ids
            .iter()
            .enumerate()
            .map(|(row, id)| {
                *first_seen.entry(id.as_str()).or_insert_with(|| {
                    unique.push(id.as_str());
                    first_row.push(row);
                    unique.len() - 1
                })
            })
            .collect();

        Self::finish(
            codes,
            &unique,
            |a, b| compare_rows(first_row[a], first_row[b]),
            with_keys,
        )
    }

    /// 仮コード（`codes`、値は`0..labels.len()`で全て使われている）を、`compare_provisional`
    /// （2つの仮コードを比べる。同順位は`labels`の辞書順）で決めた順序のコードに置き換える。
    /// 同じ`labels`を持つ仮コードは1つのグループにまとめる（並べ替え後に隣り合うことを使う。
    /// `compare_provisional`が、同じラベルの仮コード同士を`Equal`にすること。`build`はラベルが
    /// 一意なので併合は起きず、`from_factorized_without_keys`は常に`Equal`を渡す）。
    fn finish(
        mut codes: Vec<usize>,
        labels: &[&str],
        compare_provisional: impl Fn(usize, usize) -> Ordering,
        with_keys: bool,
    ) -> Self {
        // 2. ユニークなキーだけを並べ、仮コード→順序づけコードの対応を作る。
        let mut order: Vec<usize> = (0..labels.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            compare_provisional(a, b).then_with(|| labels[a].cmp(labels[b]))
        });
        let mut rank = vec![0; labels.len()];
        let mut keys: Vec<&str> = Vec::new();
        for (pos, &provisional_code) in order.iter().enumerate() {
            // 同じラベルは並べ替え後に隣り合うので、直前と同じなら同じグループ。
            if pos > 0 && labels[order[pos - 1]] == labels[provisional_code] {
                rank[provisional_code] = keys.len() - 1;
            } else {
                rank[provisional_code] = keys.len();
                keys.push(labels[provisional_code]);
            }
        }

        // 仮コードをその場で順序づけコードに置き換える（別の`Vec`を確保しない）。
        for c in &mut codes {
            *c = rank[*c];
        }
        let mut counts = vec![0; keys.len()];
        for &c in &codes {
            counts[c] += 1;
        }
        let keys = with_keys.then(|| keys.iter().map(|k| k.to_string()).collect());
        Self {
            codes,
            counts,
            keys,
        }
    }

    /// `rows`の行だけを取り出した、キー無しのコード（コードの順序は保つ）。行を個体ごとの
    /// 代表行に絞る（個体内で一定のクラスターを個体単位にする）ために使う。
    ///
    /// `rows`はどのグループも1行以上含むこと（含まないグループは観測数0で残る）。
    pub(crate) fn select_rows(&self, rows: &[usize]) -> Self {
        let codes: Vec<usize> = rows.iter().map(|&row| self.codes[row]).collect();
        let mut counts = vec![0; self.n_groups()];
        for &code in &codes {
            counts[code] += 1;
        }
        Self {
            codes,
            counts,
            keys: None,
        }
    }

    /// `rows`の行だけを取り出し、`rows`に現れないグループを詰めた、キー無しのコード
    /// （コードの順序は保つ）。窓の中のクラスターのように、部分標本のグループ数が要る場合に使う。
    pub(crate) fn compact_rows(&self, rows: impl IntoIterator<Item = usize>) -> Self {
        let mut codes: Vec<usize> = rows.into_iter().map(|row| self.codes[row]).collect();
        let mut present = vec![0_usize; self.n_groups()];
        for &code in &codes {
            present[code] += 1;
        }
        // 元のコード順に、現れるグループだけへ0から番号を振る。
        let mut rank = vec![0_usize; present.len()];
        let mut counts = Vec::new();
        for (code, &count) in present.iter().enumerate() {
            if count > 0 {
                rank[code] = counts.len();
                counts.push(count);
            }
        }
        for code in &mut codes {
            *code = rank[*code];
        }
        Self {
            codes,
            counts,
            keys: None,
        }
    }

    /// 各行のグループコード（長さ`n`）。
    pub(crate) fn codes(&self) -> &[usize] {
        &self.codes
    }

    /// グループごとの観測数（コード順）。
    pub(crate) fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// グループのキー（コード順）。
    ///
    /// # Panics
    /// [`Self::from_labels_without_keys`]・[`Self::from_factorized_without_keys`]で作ったコードでは
    /// 呼べない（キーを作っていない）。
    /// どのコンストラクタを使うかは呼び出し側が決める内部契約で、入力データには依らない。
    /// クラスター用の`groups`は外部から渡されるためキー無しのことがある。クラスターの検証・
    /// 集計ではこのメソッドを呼ばないこと（型のdoc参照）。
    pub(crate) fn keys(&self) -> &[String] {
        self.keys
            .as_deref()
            .expect("keys are not built for codes made by a *_without_keys constructor")
    }

    /// ユニークなグループ数。
    pub(crate) fn n_groups(&self) -> usize {
        self.counts.len()
    }

    /// 行数`n`。
    pub(crate) fn nobs(&self) -> usize {
        self.codes.len()
    }

    /// グループごとの行インデックス（コード順、グループ内は観測順）。旧実装の
    /// `String`キーの`BTreeMap`でまとめたもの（キー順＝辞書順、グループ内は観測順）と同じ
    /// 順序・同じ中身を、計数ソートで`O(n)`で作る。
    pub(crate) fn group_indices(&self) -> GroupIndices {
        let mut offsets = Vec::with_capacity(self.counts.len() + 1);
        offsets.push(0);
        for &count in &self.counts {
            offsets.push(offsets[offsets.len() - 1] + count);
        }
        let mut next = offsets[..self.counts.len()].to_vec();
        let mut indices = vec![0; self.codes.len()];
        for (i, &c) in self.codes.iter().enumerate() {
            indices[next[c]] = i;
            next[c] += 1;
        }
        GroupIndices { offsets, indices }
    }
}

/// `GroupCodes::group_indices`の結果（CSR形式: グループ`g`の行は
/// `indices[offsets[g]..offsets[g+1]]`）。グループごとに`Vec`を確保しないため、グループ数が
/// 多い（エンティティ166,666等）ときも確保は2回で済む。
pub(crate) struct GroupIndices {
    offsets: Vec<usize>,
    indices: Vec<usize>,
}

impl GroupIndices {
    /// グループ`g`の行インデックス（観測順）。
    pub(crate) fn rows(&self, g: usize) -> &[usize] {
        &self.indices[self.offsets[g]..self.offsets[g + 1]]
    }

    /// グループごとの行インデックスをコード順に返す。
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[usize]> {
        self.offsets.windows(2).map(|w| &self.indices[w[0]..w[1]])
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// `ids`の値ごとに観測インデックスをまとめる（`BTreeMap`のキー＝`ids`の辞書順）。
    /// `GroupCodes`導入前の実装で、`GroupCodes`のコード順・グループ内の観測順が
    /// これと一致することを確かめるテストのオラクルとしてだけ残している。
    fn group_indices_by_key(ids: &[String]) -> BTreeMap<&str, Vec<usize>> {
        let mut indices: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, id) in ids.iter().enumerate() {
            indices.entry(id.as_str()).or_default().push(i);
        }
        indices
    }

    /// `["a", "a", "b", "b", "b"]`のようなラベル列から整数コードを作るヘルパ。
    fn entities(ids: &[&str]) -> GroupCodes {
        let ids: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
        GroupCodes::from_labels(&ids)
    }

    #[test]
    fn group_codes_without_keys_has_the_same_codes_counts_and_row_order_as_keyed() {
        let ids: Vec<String> = ["b", "10", "a", "9", "b", "10", "a", "a"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let keyed = GroupCodes::from_labels(&ids);
        let keyless = GroupCodes::from_labels_without_keys(&ids);

        assert_eq!(keyless.codes(), keyed.codes());
        assert_eq!(keyless.counts(), keyed.counts());
        assert_eq!(keyless.n_groups(), keyed.n_groups());
        assert_eq!(keyless.nobs(), keyed.nobs());
        let rows = |c: &GroupCodes| -> Vec<Vec<usize>> {
            c.group_indices().iter().map(<[usize]>::to_vec).collect()
        };
        assert_eq!(rows(&keyless), rows(&keyed));
    }

    #[test]
    fn group_codes_equality_ignores_keys_but_not_codes() {
        let ids: Vec<String> = ["b", "a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let keyed = GroupCodes::from_labels(&ids);
        let keyless = GroupCodes::from_labels_without_keys(&ids);
        assert_eq!(keyed, keyless);
        assert_eq!(keyless, keyed);

        // 同じグループ数・観測数でも、行ごとの割り当てが違えば等しくない。
        let other: Vec<String> = ["a", "a", "b", "c"].iter().map(|s| s.to_string()).collect();
        assert_ne!(keyed, GroupCodes::from_labels(&other));
        assert_ne!(keyless, GroupCodes::from_labels_without_keys(&other));
    }

    #[test]
    #[should_panic(expected = "keys are not built")]
    fn group_codes_without_keys_panics_when_keys_are_requested() {
        let ids = vec!["a".to_string(), "b".to_string()];
        let _ = GroupCodes::from_labels_without_keys(&ids).keys();
    }

    #[test]
    fn group_codes_assigns_codes_in_key_order_not_appearance_order() {
        // 出現順は "b", "a", "c" だが、コードは辞書順（旧`BTreeMap`の反復順）に振る。
        let codes = entities(&["b", "a", "b", "c", "a", "b"]);
        assert_eq!(codes.keys(), ["a", "b", "c"]);
        assert_eq!(codes.codes(), [1, 0, 1, 2, 0, 1]);
        assert_eq!(codes.counts(), [2, 3, 1]);
        assert_eq!(codes.n_groups(), 3);
        assert_eq!(codes.nobs(), 6);
    }

    #[test]
    fn group_codes_uses_string_byte_order_like_btreemap() {
        // 数値文字列も`String`の辞書順（"10" < "9"）。DKの時系列順序の規約と同じ。
        let ids: Vec<String> = ["9", "10", "2"].iter().map(|s| s.to_string()).collect();
        let codes = GroupCodes::from_labels(&ids);
        let btree_order: Vec<&str> = group_indices_by_key(&ids).keys().copied().collect();
        assert_eq!(codes.keys(), btree_order.as_slice());
    }

    mod group_codes_proptests {
        use crate::shared::test_timeout::proptest_config;
        use proptest::collection;
        use proptest::prelude::*;

        use super::*;

        /// ASCII・数値文字列（`"10" < "9"`の辞書順）・マルチバイト（UTF-8のバイト順と
        /// コードポイント順が一致する）・空文字列を混ぜたラベル。
        fn label() -> impl Strategy<Value = String> {
            prop_oneof![
                "[a-cA-C]{1,3}",
                (0u32..120).prop_map(|n| n.to_string()),
                prop::sample::select(vec![
                    "東京", "大阪", "京都", "é", "e", "z", "Z", "", "😀", "ab"
                ])
                .prop_map(String::from),
            ]
        }

        proptest! {
            #![proptest_config(proptest_config(256))]

            /// `GroupCodes`が、旧実装（`String`キーの`BTreeMap`）と同じキー順・同じ観測数・
            /// 同じグループ内の観測順になる。コードは各行のキーに対応する。
            #[test]
            fn group_codes_agree_with_btreemap_grouping(
                ids in collection::vec(label(), 1..80),
            ) {
                let codes = GroupCodes::from_labels(&ids);
                let oracle = group_indices_by_key(&ids);

                let oracle_keys: Vec<&str> = oracle.keys().copied().collect();
                prop_assert_eq!(codes.keys(), oracle_keys.as_slice());
                prop_assert_eq!(codes.nobs(), ids.len());
                prop_assert_eq!(codes.n_groups(), oracle.len());
                for (i, id) in ids.iter().enumerate() {
                    prop_assert_eq!(&codes.keys()[codes.codes()[i]], id);
                }
                let expected_counts: Vec<usize> = oracle.values().map(Vec::len).collect();
                prop_assert_eq!(codes.counts(), expected_counts.as_slice());
                let actual: Vec<Vec<usize>> =
                    codes.group_indices().iter().map(<[usize]>::to_vec).collect();
                let expected: Vec<Vec<usize>> = oracle.into_values().collect();
                prop_assert_eq!(actual, expected);
            }

            /// 仮コードを出現順と逆の順序で振っても、同じラベルを2つの仮グループに割っても
            /// （`split`）、`from_factorized_without_keys`は`from_labels_without_keys`と同じコードになる。
            #[test]
            fn factorized_codes_agree_with_from_labels(
                ids in collection::vec(label(), 1..80),
                split in any::<bool>(),
            ) {
                // 仮グループのキーは`(ラベル, 行の偶奇)`（`split=false`なら偶奇は常に0）。
                let provisional_key = |row: usize| (ids[row].as_str(), if split { row % 2 } else { 0 });
                let mut unique: Vec<(&str, usize)> = Vec::new();
                for row in (0..ids.len()).rev() {
                    let key = provisional_key(row);
                    if !unique.contains(&key) {
                        unique.push(key);
                    }
                }
                let codes: Vec<usize> = (0..ids.len())
                    .map(|row| unique.iter().position(|k| *k == provisional_key(row)).unwrap())
                    .collect();
                let labels: Vec<&str> = unique.iter().map(|(label, _)| *label).collect();

                let actual = GroupCodes::from_factorized_without_keys(codes, &labels).unwrap();
                prop_assert_eq!(actual, GroupCodes::from_labels_without_keys(&ids));
            }
        }
    }

    #[test]
    fn from_factorized_merges_provisional_groups_with_the_same_label() {
        // 仮コード0と2が同じラベル"b"（文字列表現が値の同一性と一対一でない型の想定）。
        let codes = GroupCodes::from_factorized_without_keys(vec![0, 1, 2, 1, 0], &["b", "a", "b"])
            .unwrap();
        let ids: Vec<String> = ["b", "a", "b", "a", "b"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(codes, GroupCodes::from_labels_without_keys(&ids));
        assert_eq!(codes.n_groups(), 2);
    }

    #[test]
    fn from_factorized_builds_keys_and_matches_from_labels() {
        // 仮コードは出現順でなくてよい（"b"=0, "a"=1, "c"=2）。
        let ids: Vec<String> = ["a", "b", "a", "c", "b"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let factorized =
            GroupCodes::from_factorized(vec![1, 0, 1, 2, 0], &["b", "a", "c"]).unwrap();
        let from_labels = GroupCodes::from_labels(&ids);
        assert!(factorized.has_keys());
        assert_eq!(factorized, from_labels);
        assert_eq!(factorized.keys(), from_labels.keys());
        assert!(
            !GroupCodes::from_factorized_without_keys(vec![0], &["a"])
                .unwrap()
                .has_keys()
        );
    }

    #[test]
    fn from_factorized_rejects_out_of_range_and_unused_codes() {
        assert!(matches!(
            GroupCodes::from_factorized_without_keys(vec![0, 2], &["a", "b"]),
            Err(CommonError::Internal { .. })
        ));
        assert!(matches!(
            GroupCodes::from_factorized_without_keys(vec![0, 0], &["a", "b"]),
            Err(CommonError::Internal { .. })
        ));
        let empty = GroupCodes::from_factorized_without_keys(vec![], &[]).unwrap();
        assert_eq!(empty.nobs(), 0);
    }

    #[test]
    fn group_indices_matches_group_indices_by_key() {
        // コード順・グループ内の観測順とも旧実装の`group_indices_by_key`と同じ。
        let ids: Vec<String> = ["b", "a", "b", "c", "a", "b"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let expected: Vec<Vec<usize>> = group_indices_by_key(&ids).into_values().collect();
        let actual: Vec<Vec<usize>> = GroupCodes::from_labels(&ids)
            .group_indices()
            .iter()
            .map(<[usize]>::to_vec)
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn compact_rows_drops_the_absent_groups_and_keeps_the_code_order() {
        let labels: Vec<String> = ["c", "a", "b", "a", "c", "d"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let codes = GroupCodes::from_labels(&labels);

        let subset = codes.compact_rows([4, 5, 0, 2]);

        // 元のコードは`a, b, c, d` = 0..4。`a`が落ち、`b, c, d`が0..3になる。
        assert_eq!(subset.codes(), [1, 2, 1, 0]);
        assert_eq!(subset.counts(), [1, 2, 1]);
        assert_eq!(codes.compact_rows([]).n_groups(), 0);
    }

    #[test]
    fn group_codes_handles_empty_input() {
        let codes = GroupCodes::from_labels(&[]);
        assert_eq!(codes.n_groups(), 0);
        assert_eq!(codes.nobs(), 0);
        assert_eq!(codes.group_indices().iter().count(), 0);
    }
}
