//! HAC型のカーネルのオプション（`hac_kernel`・`dk_kernel`）の文字列と[`HacKernel`]の対応。

use engine::shared::kernel::HacKernel;
use pyo3::PyResult;

use crate::shared::option_values::parse_choice;

/// 受け付ける値。
pub(crate) const KERNEL_CHOICES: &[(&str, HacKernel)] = &[
    ("bartlett", HacKernel::Bartlett),
    ("parzen", HacKernel::Parzen),
    ("qs", HacKernel::QuadraticSpectral),
];

/// `option`（`hac_kernel`・`dk_kernel`）の文字列（大文字小文字を区別しない）を[`HacKernel`]にする。
/// 未指定はBartlett。DataFrameは見ない。`cov_type`で使われるかどうかは呼び出し側が検査する。
///
/// # Errors
/// 既知の値のいずれでもない場合は`ValidationError`。
pub(crate) fn parse_kernel(option: &'static str, value: Option<&str>) -> PyResult<HacKernel> {
    match value {
        Some(value) => parse_choice(option, value, KERNEL_CHOICES),
        None => Ok(HacKernel::Bartlett),
    }
}

/// `*Result.hac_kernel_used`・`dk_kernel_used`に格納する正規形の名前（オプションの値と同じ）。
pub(crate) fn kernel_name(kernel: HacKernel) -> &'static str {
    match kernel {
        HacKernel::Bartlett => "bartlett",
        HacKernel::Parzen => "parzen",
        HacKernel::QuadraticSpectral => "qs",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_kernel_defaults_to_bartlett_and_round_trips_the_names() {
        assert!(matches!(
            parse_kernel("hac_kernel", None),
            Ok(HacKernel::Bartlett)
        ));
        for (name, kernel) in KERNEL_CHOICES {
            let parsed = parse_kernel("hac_kernel", Some(&name.to_uppercase()));
            assert!(matches!(parsed, Ok(k) if k == *kernel));
            assert_eq!(kernel_name(*kernel), *name);
        }
        for value in ["", "newey-west", "quadratic_spectral"] {
            assert!(
                parse_kernel("hac_kernel", Some(value)).is_err(),
                "{value:?}"
            );
        }
    }
}
