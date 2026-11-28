// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A speed-adaptive first-order low-pass filter, the "One Euro" filter.
//!
//! [`OneEuro`] smooths a signal sampled at a constant rate and raises its cutoff frequency
//! as the signal moves faster. This suppresses jitter while the signal is at rest and limits
//! lag while it is in motion, which suits noisy interactive and sensor input.
//!
//! The algorithm is described in Casiez, Roussel, Vogel, 1 Euro Filter: A Simple Speed-based
//! Low-pass Filter for Noisy Input in Interactive Systems, CHI '12,
//! DOI 10.1145/2207676.2208639.
//!
//! # Equations
//!
//! For each input `x`, with `previous` being the previous output:
//!
//! ```plain
//! dx         = (x - previous) * sample_rate
//! derivative = a_d * dx + (1 - a_d) * derivative
//! cutoff     = min_cutoff + beta * |derivative|
//! alpha      = s / (s + 1),    s = 2 * pi * cutoff / sample_rate
//! y          = alpha * x + (1 - alpha) * previous
//! ```
//!
//! `a_d` is `alpha` evaluated with `derivative_cutoff` in place of `cutoff`.
//! The first sample passes through unchanged and sets `derivative` to `0`.
//! The speed `dx` is measured from the previous filtered value rather than the previous input.
//!
//! # Comparison with other filters
//!
//! [`Mean`](super::exp::mean::Mean) applies a fixed amount of smoothing, so a single setting
//! leaves it either jittery at rest or laggy in motion.
//! [`alpha_beta`](crate::filters::estimate::alpha_beta) and
//! [`kalman`](crate::filters::estimate::kalman) need a motion or noise model of the signal,
//! while [`OneEuro`] needs none.
//!
//! # Tuning
//!
//! 1. Set `beta` to `0` and lower `min_cutoff` until the jitter at rest is acceptable.
//! 2. Raise `beta` until the lag during fast motion is acceptable.
//!
//! The useful range of `beta` depends on the units of the signal.
//!
//! # Multiple axes
//!
//! A filter processes one scalar signal. Use one filter per axis for multi-axis input,
//! such as a pointer position.
//!
//! # Examples
//!
//! A constant signal passes through unchanged, up to rounding:
//!
//! ```
//! use signalo::filters::iir::one_euro::{Config, OneEuro};
//! use signalo::traits::{Filter, WithConfig};
//!
//! let mut filter = OneEuro::<f64>::with_config(Config {
//!     sample_rate: 120.0,
//!     min_cutoff: 1.0,
//!     beta: 0.1,
//!     derivative_cutoff: 1.0,
//! });
//!
//! for _ in 0..10 {
//!     let output = filter.filter(0.5);
//!     assert!((output - 0.5).abs() < 1e-6);
//! }
//! ```

use num_traits::float::{FloatConst, FloatCore};

use crate::traits::{
    guts::{FromGuts, HasGuts, IntoGuts},
    Config as ConfigTrait, ConfigClone, ConfigRef, Filter, Reset, State as StateTrait, StateMut,
    WithConfig,
};

#[cfg(feature = "derive")]
use crate::traits::ResetMut;

/// The One Euro filter's configuration.
#[derive(Clone, Debug)]
pub struct Config<T> {
    /// The rate at which samples arrive, in Hz.
    ///
    /// Must be finite and positive.
    pub sample_rate: T,
    /// The cutoff frequency while the signal is at rest, in Hz.
    ///
    /// Lower it to reduce jitter at rest.
    ///
    /// Must be finite and positive.
    pub min_cutoff: T,
    /// The increase of the cutoff frequency, in Hz per unit of absolute signal speed
    /// (signal units per second).
    ///
    /// Raise it to reduce lag in motion.
    ///
    /// Must be finite and non-negative.
    pub beta: T,
    /// The cutoff frequency of the low-pass filter applied to the speed estimate, in Hz.
    ///
    /// The paper uses 1 Hz.
    ///
    /// Must be finite and positive.
    pub derivative_cutoff: T,
}

/// The One Euro filter's internal state.
///
/// Non-finite values supplied through [`FromGuts::from_guts`] or the [`StateMut`] trait
/// are accepted and propagate like non-finite input. The exception is a `derivative`
/// paired with a `value` of `None`: the first sample overwrites it with zero.
#[derive(Clone, Debug)]
pub struct State<T> {
    /// The previous filtered value, `None` before the first sample.
    pub value: Option<T>,
    /// The low-pass filtered rate of change, in signal units per second.
    pub derivative: T,
}

/// A speed-adaptive first-order low-pass filter (the "One Euro" filter).
///
/// Inputs are not checked. A `NaN` or infinite input propagates into the output and the
/// state, and every later output is non-finite until [`Reset::reset`]. An infinite first
/// sample is returned as is; an infinite input at any later point yields `NaN`.
///
/// # Complexity
///
/// - **Time per sample:** O(1); fixed number of arithmetic operations with one division.
/// - **Space:** O(1); stores the configuration, two derived coefficients, an `Option<T>`,
///   and the speed estimate.
///
/// # Examples
///
/// ```
/// use signalo::filters::iir::one_euro::{Config, OneEuro};
/// use signalo::traits::{Filter, WithConfig};
///
/// let mut filter = OneEuro::<f64>::with_config(Config {
///     sample_rate: 120.0,
///     min_cutoff: 1.0,
///     beta: 0.1,
///     derivative_cutoff: 1.0,
/// });
///
/// // The first sample passes through.
/// let first = filter.filter(0.0);
/// assert!((first - 0.0).abs() < 1e-12);
///
/// // A step is followed gradually.
/// let second = filter.filter(1.0);
/// assert!((second - 0.077_168_715_315_289_86).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct OneEuro<T> {
    config: Config<T>,
    coefficients: Coefficients<T>,
    state: State<T>,
}

/// The values derived from a [`Config`] that stay constant across samples.
#[derive(Clone, Debug)]
struct Coefficients<T> {
    /// Converts a cutoff in Hz to radians per sample (`2 * pi / sample_rate`).
    cutoff_scale: T,
    /// The smoothing factor of the speed estimate's low-pass filter.
    derivative_alpha: T,
}

impl<T: FloatCore + FloatConst> Coefficients<T> {
    fn new(config: &Config<T>) -> Self {
        let Config {
            sample_rate,
            min_cutoff,
            beta,
            derivative_cutoff,
        } = *config;
        let zero = T::zero();

        debug_assert!(
            sample_rate.is_finite() && sample_rate > zero,
            "sample_rate must be finite and positive"
        );
        debug_assert!(
            min_cutoff.is_finite() && min_cutoff > zero,
            "min_cutoff must be finite and positive"
        );
        debug_assert!(
            beta.is_finite() && beta >= zero,
            "beta must be finite and non-negative"
        );
        debug_assert!(
            derivative_cutoff.is_finite() && derivative_cutoff > zero,
            "derivative_cutoff must be finite and positive"
        );

        let two = T::one() + T::one();
        let pi = T::PI();

        let cutoff_scale = two * pi / sample_rate;
        let derivative_alpha = smoothing_factor(derivative_cutoff, cutoff_scale);

        Self {
            cutoff_scale,
            derivative_alpha,
        }
    }
}

/// The smoothing factor of a first-order low-pass filter with a cutoff of `cutoff` Hz.
#[inline]
fn smoothing_factor<T: FloatCore>(cutoff: T, cutoff_scale: T) -> T {
    let scaled_cutoff = cutoff * cutoff_scale;

    scaled_cutoff / (scaled_cutoff + T::one())
}

impl<T> ConfigTrait for OneEuro<T> {
    type Config = Config<T>;
}

impl<T> StateTrait for OneEuro<T> {
    type State = State<T>;
}

impl<T: FloatCore + FloatConst> WithConfig for OneEuro<T> {
    type Output = Self;

    /// Create a filter that has not yet seen any sample.
    ///
    /// # Panics
    ///
    /// Debug builds panic when any [`Config`] field violates its documented requirement.
    /// Release builds perform no check: an invalid configuration is a logic error, and the
    /// outputs are unspecified but memory-safe.
    fn with_config(config: Self::Config) -> Self::Output {
        let coefficients = Coefficients::new(&config);
        let state = State {
            value: None,
            derivative: T::zero(),
        };

        Self {
            config,
            coefficients,
            state,
        }
    }
}

impl<T> ConfigRef for OneEuro<T> {
    fn config_ref(&self) -> &Self::Config {
        &self.config
    }
}

impl<T> ConfigClone for OneEuro<T>
where
    Config<T>: Clone,
{
    fn config(&self) -> Self::Config {
        self.config.clone()
    }
}

impl<T> StateMut for OneEuro<T> {
    fn state_mut(&mut self) -> &mut Self::State {
        &mut self.state
    }
}

impl<T> HasGuts for OneEuro<T> {
    type Guts = (Config<T>, State<T>);
}

impl<T: FloatCore + FloatConst> FromGuts for OneEuro<T> {
    /// Assemble a filter from a configuration and a state.
    ///
    /// The state is taken as is.
    ///
    /// # Panics
    ///
    /// Debug builds panic when any [`Config`] field violates its documented requirement.
    /// Release builds perform no check.
    fn from_guts(guts: Self::Guts) -> Self {
        let (config, state) = guts;
        // The coefficients are a cache of the configuration, so they are always derived from it.
        let coefficients = Coefficients::new(&config);

        Self {
            config,
            coefficients,
            state,
        }
    }
}

impl<T> IntoGuts for OneEuro<T> {
    fn into_guts(self) -> Self::Guts {
        (self.config, self.state)
    }
}

impl<T: FloatCore + FloatConst> Reset for OneEuro<T> {
    fn reset(self) -> Self {
        Self::with_config(self.config)
    }
}

#[cfg(feature = "derive")]
impl<T> ResetMut for OneEuro<T> where Self: Reset {}

impl<T: FloatCore + FloatConst> Filter<T> for OneEuro<T> {
    type Output = T;

    fn filter(&mut self, input: T) -> Self::Output {
        let Some(previous) = self.state.value else {
            self.state.derivative = T::zero();
            self.state.value = Some(input);

            return input;
        };

        // The speed is measured against the previous filtered value, not the previous input.
        let raw_derivative = (input - previous) * self.config.sample_rate;
        let derivative_alpha = self.coefficients.derivative_alpha;
        let derivative = derivative_alpha * raw_derivative
            + (T::one() - derivative_alpha) * self.state.derivative;

        let cutoff = self.config.min_cutoff + self.config.beta * derivative.abs();
        let alpha = smoothing_factor(cutoff, self.coefficients.cutoff_scale);
        let filtered = alpha * input + (T::one() - alpha) * previous;

        self.state.derivative = derivative;
        self.state.value = Some(filtered);

        filtered
    }
}

#[cfg(test)]
mod tests;
