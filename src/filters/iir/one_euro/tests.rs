// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use alloc::vec::Vec;

use approx::assert_abs_diff_eq;

use super::*;
use crate::filters::iir::exp::mean::{Config as MeanConfig, Mean};
use crate::util::test_fixtures::collatz;

fn reference_config() -> Config<f64> {
    Config {
        sample_rate: 120.0,
        min_cutoff: 1.0,
        beta: 0.1,
        derivative_cutoff: 1.0,
    }
}

fn reference_config_f32() -> Config<f32> {
    Config {
        sample_rate: 120.0,
        min_cutoff: 1.0,
        beta: 0.1,
        derivative_cutoff: 1.0,
    }
}

fn run<T: FloatCore + FloatConst>(filter: &mut OneEuro<T>, inputs: &[T]) -> Vec<T> {
    inputs.iter().map(|&input| filter.filter(input)).collect()
}

fn collatz_f64() -> Vec<f64> {
    collatz().into_iter().map(f64::from).collect()
}

#[test]
fn f64_outputs_and_derivatives_match_reference_values() {
    let mut filter = OneEuro::<f64>::with_config(reference_config());
    let inputs = [0.0, 1.0, 1.0, 1.0];
    let expected_outputs = [
        0.0,
        0.077_168_715_315_289_86,
        0.169_305_714_544_467_13,
        0.267_446_777_304_743_03,
    ];
    let expected_derivatives = [
        0.0,
        5.970_567_142_628_798_5,
        11.183_329_355_785_263,
        15.586_621_872_121_846,
    ];

    for (index, &input) in inputs.iter().enumerate() {
        let output = filter.filter(input);

        assert_abs_diff_eq!(output, expected_outputs[index], epsilon = 1e-12);
        assert_abs_diff_eq!(
            filter.state_mut().derivative,
            expected_derivatives[index],
            epsilon = 1e-9
        );
    }
}

#[test]
fn f32_outputs_match_reference_values() {
    let mut filter = OneEuro::<f32>::with_config(reference_config_f32());

    let outputs = run(&mut filter, &[0.0_f32, 1.0, 1.0, 1.0]);

    let expected = [0.0_f32, 0.077_168_72, 0.169_305_71, 0.267_446_8];
    assert_abs_diff_eq!(outputs.as_slice(), &expected[..], epsilon = 1e-5);
}

#[test]
fn first_sample_passes_through_with_zero_derivative() {
    for input in [0.0, -3.5, 1e6] {
        let mut filter = OneEuro::<f64>::with_config(reference_config());

        let output = filter.filter(input);

        assert_abs_diff_eq!(output, input, epsilon = 0.0);
        let value = filter.state_mut().value;
        assert!(value.is_some());
        assert_abs_diff_eq!(value.unwrap_or(f64::NAN), input, epsilon = 0.0);
        assert_abs_diff_eq!(filter.state_mut().derivative, 0.0, epsilon = 0.0);
    }
}

#[test]
fn constant_input_is_preserved() {
    for constant in [0.0, 0.1, -42.0] {
        let mut filter = OneEuro::<f64>::with_config(reference_config());

        assert_abs_diff_eq!(filter.filter(constant), constant, epsilon = 0.0);

        for _ in 1..1000 {
            assert_abs_diff_eq!(filter.filter(constant), constant, epsilon = 1e-12);
        }
    }
}

#[test]
fn zero_beta_matches_exponential_mean() {
    let mut filter = OneEuro::<f32>::with_config(Config {
        sample_rate: 120.0,
        min_cutoff: 1.0,
        beta: 0.0,
        derivative_cutoff: 1.0,
    });
    // s / (s + 1) with s = 2 * pi / 120.
    let mut mean = Mean::with_config(MeanConfig {
        inverse_width: 0.049_754_73_f32,
    });
    let inputs = collatz();

    let outputs = run(&mut filter, &inputs);

    let expected: Vec<f32> = inputs.iter().map(|&input| mean.filter(input)).collect();
    assert_abs_diff_eq!(outputs.as_slice(), expected.as_slice(), epsilon = 1e-4);
}

#[test]
fn positive_beta_reduces_lag_on_ramp() {
    let ramp: Vec<f64> = (0..120_u32).map(|k| 0.1 * f64::from(k)).collect();
    let mean_absolute_error = |beta| {
        let mut filter = OneEuro::<f64>::with_config(Config {
            beta,
            ..reference_config()
        });
        let outputs = run(&mut filter, &ramp);
        let total: f64 = outputs
            .iter()
            .zip(&ramp)
            .map(|(output, input)| (output - input).abs())
            .sum();

        total / f64::from(120_u32)
    };

    // A small `beta` keeps the cutoff positive even if its term had the wrong sign.
    assert!(mean_absolute_error(0.001) < mean_absolute_error(0.0));
}

#[test]
fn each_output_lies_between_previous_output_and_input() {
    let inputs = collatz_f64();

    for (min_cutoff, beta) in [(1.0, 0.0), (1.0, 0.1), (1.0, 10.0), (0.5, 0.1)] {
        let mut filter = OneEuro::<f64>::with_config(Config {
            min_cutoff,
            beta,
            ..reference_config()
        });

        let outputs = run(&mut filter, &inputs);

        for (index, (&input, pair)) in inputs.iter().skip(1).zip(outputs.windows(2)).enumerate() {
            let (previous, output) = (pair[0], pair[1]);

            assert!(
                previous.min(input) - 1e-9 <= output && output <= previous.max(input) + 1e-9,
                "output {output} at index {} leaves [{previous}, {input}]",
                index + 1
            );
        }
    }
}

#[test]
fn negated_input_gives_negated_output() {
    let inputs = collatz();
    let negated_inputs: Vec<f32> = inputs.iter().map(|&input| -input).collect();

    let outputs = run(
        &mut OneEuro::<f32>::with_config(reference_config_f32()),
        &inputs,
    );
    let negated_outputs = run(
        &mut OneEuro::<f32>::with_config(reference_config_f32()),
        &negated_inputs,
    );

    let expected: Vec<f32> = outputs.iter().map(|&output| -output).collect();
    assert_abs_diff_eq!(
        negated_outputs.as_slice(),
        expected.as_slice(),
        epsilon = 1e-6
    );
}

#[test]
fn split_and_slice_processing_match_per_sample_filtering() {
    let inputs = collatz_f64();
    let expected = run(&mut OneEuro::with_config(reference_config()), &inputs);

    let mut split_filter = OneEuro::with_config(reference_config());
    let mut split = run(&mut split_filter, &inputs[..17]);
    split.extend(run(&mut split_filter, &inputs[17..]));

    let mut buffer = [0.0; 50];
    let written = OneEuro::with_config(reference_config()).filter_slice(&inputs, &mut buffer);

    assert_abs_diff_eq!(split.as_slice(), expected.as_slice(), epsilon = 0.0);
    assert_eq!(written, 50);
    assert_abs_diff_eq!(&buffer[..], expected.as_slice(), epsilon = 0.0);

    // Matching sequences cannot show that the stored value follows the output.
    let stored = split_filter.state_mut().value.unwrap_or(f64::NAN);
    assert_abs_diff_eq!(stored, expected[49], epsilon = 0.0);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "sample_rate must be finite and positive")]
fn with_config_panics_on_zero_sample_rate() {
    let _ = OneEuro::<f64>::with_config(Config {
        sample_rate: 0.0,
        ..reference_config()
    });
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "sample_rate must be finite and positive")]
fn with_config_panics_on_nan_sample_rate() {
    let _ = OneEuro::<f64>::with_config(Config {
        sample_rate: f64::NAN,
        ..reference_config()
    });
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "min_cutoff must be finite and positive")]
fn with_config_panics_on_zero_min_cutoff() {
    let _ = OneEuro::<f64>::with_config(Config {
        min_cutoff: 0.0,
        ..reference_config()
    });
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "beta must be finite and non-negative")]
fn with_config_panics_on_negative_beta() {
    let _ = OneEuro::<f64>::with_config(Config {
        beta: -1.0,
        ..reference_config()
    });
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "derivative_cutoff must be finite and positive")]
fn with_config_panics_on_negative_derivative_cutoff() {
    let _ = OneEuro::<f64>::with_config(Config {
        derivative_cutoff: -1.0,
        ..reference_config()
    });
}

#[test]
fn reset_restarts_from_first_sample() {
    let inputs = collatz_f64();
    let expected = run(&mut OneEuro::with_config(reference_config()), &inputs);
    let mut filter = OneEuro::with_config(reference_config());
    run(&mut filter, &inputs);

    let mut filter = filter.reset();
    let outputs = run(&mut filter, &inputs);

    assert_abs_diff_eq!(outputs.as_slice(), expected.as_slice(), epsilon = 0.0);
}

#[cfg(feature = "derive")]
#[test]
fn reset_mut_restarts_from_first_sample() {
    let inputs = collatz_f64();
    let expected = run(&mut OneEuro::with_config(reference_config()), &inputs);
    let mut filter = OneEuro::with_config(reference_config());
    run(&mut filter, &inputs);

    filter.reset_mut();
    let outputs = run(&mut filter, &inputs);

    assert_abs_diff_eq!(outputs.as_slice(), expected.as_slice(), epsilon = 0.0);
}

#[test]
fn guts_round_trip_continues_sequence() {
    // Unequal cutoffs expose a rebuild that confuses one cutoff with the other.
    let config = Config {
        derivative_cutoff: 4.0,
        ..reference_config()
    };
    let inputs = collatz_f64();
    let expected = run(&mut OneEuro::with_config(config.clone()), &inputs);
    let mut filter = OneEuro::with_config(config);
    let mut outputs = run(&mut filter, &inputs[..25]);

    let mut rebuilt = OneEuro::from_guts(filter.into_guts());
    outputs.extend(run(&mut rebuilt, &inputs[25..]));

    assert_abs_diff_eq!(outputs.as_slice(), expected.as_slice(), epsilon = 0.0);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "beta must be finite and non-negative")]
fn from_guts_panics_on_negative_beta() {
    let config = Config {
        beta: -1.0,
        ..reference_config()
    };
    let state = State {
        value: None,
        derivative: 0.0,
    };

    let _ = OneEuro::<f64>::from_guts((config, state));
}

#[test]
fn first_sample_after_inconsistent_state_clears_derivative() {
    let state = State {
        value: None,
        derivative: 5.0,
    };
    let mut filter = OneEuro::<f64>::from_guts((reference_config(), state));

    let output = filter.filter(2.0);

    assert_abs_diff_eq!(output, 2.0, epsilon = 0.0);
    assert_abs_diff_eq!(filter.state_mut().derivative, 0.0, epsilon = 0.0);
}

#[test]
fn nan_input_persists_until_reset() {
    let mut filter = OneEuro::<f64>::with_config(reference_config());

    let outputs = run(&mut filter, &[0.0, f64::NAN, 1.0]);

    assert!(outputs[1].is_nan());
    assert!(outputs[2].is_nan());

    let mut filter = filter.reset();

    assert_abs_diff_eq!(filter.filter(1.0), 1.0, epsilon = 0.0);
}
