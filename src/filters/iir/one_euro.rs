// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A speed-adaptive first-order low-pass filter, the "One Euro" filter.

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
    /// Must be finite and positive.
    pub min_cutoff: T,
    /// The increase of the cutoff frequency, in Hz per unit of absolute signal speed
    /// (signal units per second).
    ///
    /// Must be finite and non-negative.
    pub beta: T,
    /// The cutoff frequency of the low-pass filter applied to the speed estimate, in Hz.
    ///
    /// Must be finite and positive.
    pub derivative_cutoff: T,
}

/// The One Euro filter's internal state.
#[derive(Clone, Debug)]
pub struct State<T> {
    /// The previous filtered value, `None` before the first sample.
    pub value: Option<T>,
    /// The low-pass filtered rate of change, in signal units per second.
    pub derivative: T,
}

/// A speed-adaptive first-order low-pass filter (the "One Euro" filter).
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
