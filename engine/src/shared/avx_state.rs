//! AVXレジスタの上位（YMMの上位128bit以上）を使用中のまま残さないための掃除。
//!
//! faerの行列積は、ある大きさ（`M·N·K > 4096`）以上でアセンブリのカーネル（`private-gemm-x86`）を
//! 通り、`vzeroupper`を呼ばずに戻る。上位が使用中のままSSE命令（このクレートのスカラーの浮動小数点
//! 演算と`exp`等）を実行すると、CPUによっては大幅に遅くなる（Intel Core 7 150Uで、多項ロジットの
//! `fit`全体が2〜6倍）。結果の値は変わらない。
//!
//! 状態は次に`vzeroupper`が実行されるまでスレッドに残るので、行列積の後にスカラーのループが続く箇所で
//! [`clear_upper_avx_state`]を呼ぶ。

/// AVXレジスタの上位を初期状態に戻す（`vzeroupper`）。AVXの無いCPU・x86_64以外では何もしない。
#[inline]
pub(crate) fn clear_upper_avx_state() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVXがあることを確かめた。`vzeroupper`はレジスタの上位を0にするだけで、AVXを
        // 有効にしないベースラインのビルドでは、ここをまたいで上位に値を持つコードは無い。
        unsafe { vzeroupper() }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn vzeroupper() {
    std::arch::x86_64::_mm256_zeroupper();
}

/// テスト用: 上位が使用中かをCPUに問い合わせる。
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) mod detect {
    use std::arch::x86_64::{__cpuid_count, _mm256_zeroupper, _xgetbv};

    /// この環境で状態を判定できることの証明（[`Detector::new`]でだけ作れる）。
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct Detector(());

    impl Detector {
        /// `XGETBV(1)`が無いCPUや、`vzeroupper`の後も使用中と返すCPU・仮想環境では`None`で、
        /// 状態を見るテストは何も検査せずに終わる。
        pub(crate) fn new() -> Option<Self> {
            if !std::arch::is_x86_feature_detected!("avx") || __cpuid_count(0xD, 1).eax & 0b100 == 0
            {
                return None;
            }
            let detector = Self(());
            detector.make_upper_state_dirty();
            let dirty = detector.upper_state_in_use();
            // SAFETY: AVXがあることは上で確かめた。
            unsafe { _mm256_zeroupper() };
            (dirty && !detector.upper_state_in_use()).then_some(detector)
        }

        /// 上位が使用中か（`XGETBV(1)`の`XINUSE`のbit 2）。
        pub(crate) fn upper_state_in_use(self) -> bool {
            // SAFETY: `new`が`XGETBV(1)`を使えることを確かめている。
            unsafe { _xgetbv(1) & 0b100 != 0 }
        }

        /// 上位を使用中にする。コンパイラが`vzeroupper`を足さないようにアセンブリで書く。
        pub(crate) fn make_upper_state_dirty(self) {
            // SAFETY: `new`がAVXのあることを確かめている。
            unsafe {
                std::arch::asm!(
                    "vcmpps ymm0, ymm0, ymm0, 15",
                    out("ymm0") _,
                    options(nostack)
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn clear_upper_avx_state_resets_a_dirty_state() {
        use super::{clear_upper_avx_state, detect::Detector};

        let Some(detector) = Detector::new() else {
            return;
        };
        detector.make_upper_state_dirty();
        assert!(detector.upper_state_in_use());
        clear_upper_avx_state();
        assert!(!detector.upper_state_in_use());
    }
}
