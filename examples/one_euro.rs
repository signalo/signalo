// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! [`OneEuro`] compared with an exponential moving average ([`Mean`]) on a noisy
//! signal that holds, ramps up, holds, ramps back down, and holds again.
//!
//! Both filters share the same cutoff frequency at rest. Jitter is measured on the first
//! hold, once the filters have settled, and lag on both ramps.
//!
//! Run with `cargo run --example one_euro`.
//!
//! [`OneEuro`]: signalo::filters::iir::one_euro::OneEuro
//! [`Mean`]: signalo::filters::iir::exp::mean::Mean

use core::f32::consts::PI;
use core::ops::Range;

use signalo::filters::iir::exp::mean::{Config as MeanConfig, Mean};
use signalo::filters::iir::one_euro::{Config as OneEuroConfig, OneEuro};
use signalo::sources::noise::Noise;
use signalo::traits::{Filter, Source, WithConfig};

/// The rate at which the signal is sampled, in Hz.
const SAMPLE_RATE: f32 = 120.0;

/// Number of samples of each of the three constant segments.
const HOLD: usize = 120;

/// Number of samples of each of the two ramps between the constant segments.
const RAMP: usize = 30;

/// Peak-to-peak amplitude of the additive noise, in signal units.
const JITTER: f32 = 0.1;

/// Seed of the noise source, fixed so that every run sees the same signal.
const SEED: u32 = 1;

/// Cutoff frequency of both filters while the signal is at rest, in Hz.
const MIN_CUTOFF: f32 = 1.0;

/// Increase of the One Euro filter's cutoff frequency per unit of signal speed.
const BETA: f32 = 1.0;

/// Cutoff frequency of the One Euro filter's speed estimate, in Hz.
const DERIVATIVE_CUTOFF: f32 = 1.0;

/// The noise-free signal: a hold at zero, a linear ramp to one, a hold there, a linear
/// ramp back to zero, and a final hold.
fn clean_signal() -> Vec<f32> {
    let rest = core::iter::repeat_n(0.0, HOLD);
    let ramp = (0..RAMP).map(|step| (step + 1) as f32 / RAMP as f32);
    let arrival = core::iter::repeat_n(1.0, HOLD);

    let descent = (0..RAMP).map(|step| 1.0 - (step + 1) as f32 / RAMP as f32);
    let final_rest = core::iter::repeat_n(0.0, HOLD);

    rest.chain(ramp)
        .chain(arrival)
        .chain(descent)
        .chain(final_rest)
        .collect()
}

/// The clean signal with uniform noise of [`JITTER`] peak-to-peak added to it.
fn noisy_signal(clean: &[f32]) -> Vec<f32> {
    let mut noise = Noise::new(SEED);

    clean
        .iter()
        .map(|value| {
            let sample = noise.source().expect("noise is unbounded");
            // Maps the full `u32` range onto a unit interval.
            let uniform = sample as f32 / 4_294_967_296.0;

            value + (uniform - 0.5) * JITTER
        })
        .collect()
}

/// Root mean square of the deviation of `outputs` from `clean` over `range`.
fn rms(outputs: &[f32], clean: &[f32], range: Range<usize>) -> f32 {
    let count = range.len() as f32;
    let sum: f32 = range
        .map(|index| (outputs[index] - clean[index]).powi(2))
        .sum();

    (sum / count).sqrt()
}

/// Mean absolute deviation of `outputs` from `clean` over `range`.
fn mean_absolute_error(outputs: &[f32], clean: &[f32], range: Range<usize>) -> f32 {
    let count = range.len() as f32;
    let sum: f32 = range
        .map(|index| (outputs[index] - clean[index]).abs())
        .sum();

    sum / count
}

fn main() {
    let clean = clean_signal();
    let noisy = noisy_signal(&clean);

    let mut one_euro = OneEuro::with_config(OneEuroConfig {
        sample_rate: SAMPLE_RATE,
        min_cutoff: MIN_CUTOFF,
        beta: BETA,
        derivative_cutoff: DERIVATIVE_CUTOFF,
    });

    // The smoothing factor that gives `Mean` the One Euro filter's cutoff at rest.
    let scaled_cutoff = 2.0 * PI * MIN_CUTOFF / SAMPLE_RATE;
    let mut mean = Mean::with_config(MeanConfig {
        inverse_width: scaled_cutoff / (scaled_cutoff + 1.0),
    });

    let mean_outputs: Vec<f32> = noisy.iter().map(|&input| mean.filter(input)).collect();
    let one_euro_outputs: Vec<f32> = noisy.iter().map(|&input| one_euro.filter(input)).collect();

    // Jitter skips the first half of the hold, where the filters are still settling.
    let measure = |name: &str, outputs: &[f32]| {
        let jitter = rms(outputs, &clean, HOLD / 2..HOLD);
        let rising = mean_absolute_error(outputs, &clean, HOLD..HOLD + RAMP);
        let falling_start = 2 * HOLD + RAMP;
        let falling = mean_absolute_error(outputs, &clean, falling_start..falling_start + RAMP);
        // Both ramps have the same length, so this is the mean over all their samples.
        let lag = 0.5 * (rising + falling);

        println!("{:<8} jitter = {:.5}, lag = {:.5}", name, jitter, lag);

        (jitter, lag)
    };

    let (raw_jitter, _) = measure("raw", &noisy);
    let (mean_jitter, mean_lag) = measure("mean", &mean_outputs);
    let (one_euro_jitter, one_euro_lag) = measure("one_euro", &one_euro_outputs);

    assert!(
        one_euro_lag <= 0.5 * mean_lag,
        "the One Euro filter lags at most half as much as the moving average on the ramps"
    );
    assert!(
        one_euro_jitter <= 1.25 * mean_jitter,
        "the One Euro filter smooths about as well as the moving average at rest"
    );
    assert!(
        one_euro_jitter <= 0.25 * raw_jitter,
        "the One Euro filter removes most of the raw jitter"
    );
}
