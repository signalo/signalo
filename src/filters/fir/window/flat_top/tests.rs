// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

// Window test fixtures index by sample number and FFT bin, so integral-to-float
// conversions are inherent to the reference implementations.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

#[cfg(any(feature = "libm", feature = "std"))]
use alloc::vec::Vec;

use approx::assert_abs_diff_eq;

use super::*;

use crate::window_behavior_tests;

/// Numeric test fixture for smoke tests.
#[cfg(any(feature = "libm", feature = "std"))]
fn numeric_fixture() -> Vec<f32> {
    alloc::vec![
        0.0, 1.0, 7.0, 2.0, 5.0, 8.0, 16.0, 3.0, 19.0, 6.0, 14.0, 9.0, 9.0, 17.0, 17.0, 4.0, 12.0,
        20.0, 20.0, 7.0, 7.0, 15.0, 15.0, 10.0, 23.0, 10.0, 111.0, 18.0, 18.0, 18.0, 106.0, 5.0,
        26.0, 13.0, 13.0, 21.0, 21.0, 21.0, 34.0, 8.0, 109.0, 8.0, 29.0, 16.0, 16.0, 16.0, 104.0,
        11.0, 24.0, 24.0,
    ]
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn smoke() {
    const N: usize = 8;
    let config = Config::<[f32; N]>::new();
    let mut window = FlatTopArray::<f32, N>::with_config(config.clone());
    let input = numeric_fixture();
    let expected: Vec<f32> = input
        .iter()
        .enumerate()
        .map(|(i, &x)| x * config.weights[i % N])
        .collect();
    let output: Vec<_> = input.iter().map(|&x| window.filter(x)).collect();
    assert_abs_diff_eq!(output.as_slice(), expected.as_slice(), epsilon = 1e-5);
}

window_behavior_tests!(
    FlatTopArray::<f32, N>::with_config(Config::<[f32; N]>::new()),
    FlatTopArray::<f32, 0>::with_config(Config {
        weights: [0.0f32; 0],
    }),
    "window size N must be > 0"
);

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn endpoints() {
    const N: usize = 8;
    let config = Config::<[f32; N]>::new();
    let mut window = FlatTopArray::<f32, N>::with_config(config.clone());

    let input: Vec<f32> = (0..N as u32).map(|i| i as f32).collect();
    let output: Vec<_> = input.iter().map(|&x| window.filter(x)).collect();

    assert_abs_diff_eq!(output[0], input[0] * config.weights[0], epsilon = 1e-5);
    assert_abs_diff_eq!(
        output[N - 1],
        input[N - 1] * config.weights[N - 1],
        epsilon = 1e-5
    );
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn config_new() {
    const N: usize = 8;
    let config = Config::<[f32; N]>::new();
    let n_minus_1 = (N - 1) as f32;
    let two_pi = 2.0 * core::f32::consts::PI;
    for k in 0..N {
        let alpha = two_pi * k as f32 / n_minus_1;
        let expected = 0.215_578_95 - 0.416_631_58 * alpha.cos()
            + 0.277_263_16 * (2.0 * alpha).cos()
            - 0.083_578_947 * (3.0 * alpha).cos()
            + 0.006_947_368 * (4.0 * alpha).cos();
        assert_abs_diff_eq!(config.weights[k], expected, epsilon = 1e-5);
    }
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn sidelobe_attenuation() {
    const N: usize = 64;
    const ZP: usize = 8;
    const L: usize = N * ZP;

    let config = Config::<[f64; N]>::new();
    let weights = &config.weights;

    let two_pi = core::f64::consts::PI * 2.0;
    let mut magnitude = [0.0_f64; L / 2];
    for (bin, magnitude_bin) in magnitude.iter_mut().enumerate().take(L / 2) {
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, weight) in weights.iter().enumerate().take(N) {
            let theta = two_pi * bin as f64 * k as f64 / L as f64;
            re += weight * theta.cos();
            im += weight * -(theta.sin());
        }
        *magnitude_bin = (re * re + im * im).sqrt();
    }

    let main_peak = magnitude[0];

    let first_null = 5 * L / N;
    let mut side_peak = 0.0_f64;
    for &value in &magnitude[(first_null + 1)..] {
        if value > side_peak {
            side_peak = value;
        }
    }

    let sidelobe_db = 20.0 * (side_peak / main_peak).log10();
    let documented = -88.0;

    assert!(
        (sidelobe_db - documented).abs() < 3.0,
        "Sidelobe {sidelobe_db} dB not within ±3 dB of documented {documented} dB"
    );
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn n_eq_1() {
    let config = Config::<[f32; 1]>::new();
    assert_abs_diff_eq!(config.weights[0], 1.0, epsilon = 1e-7);
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn flat_top_parity_with_windowed_sinc() {
    use crate::filters::util::window::flat_top;

    const N: usize = 33;
    let config = Config::<[f64; N]>::new();
    let win_fn = flat_top::<f64>;

    for k in 0..N {
        let expected = win_fn(k, N);
        let got = config.weights[k];
        assert_abs_diff_eq!(got, expected, epsilon = 1e-12);
    }
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
fn flat_top_parity_with_windowed_sinc_n2() {
    use crate::filters::util::window::flat_top;

    const N: usize = 2;
    let config = Config::<[f64; N]>::new();
    let win_fn = flat_top::<f64>;

    for k in 0..N {
        let expected = win_fn(k, N);
        let got = config.weights[k];
        assert_abs_diff_eq!(got, expected, epsilon = 1e-12);
    }
}

#[cfg(any(feature = "libm", feature = "std"))]
#[test]
#[should_panic(expected = "window size N must be > 0")]
fn config_new_n0_panics() {
    let _ = Config::<[f64; 0]>::new();
}
