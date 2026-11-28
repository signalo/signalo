![jumbotron](./jumbotron.png)

# signalo

## Synopsis

A DSP toolbox with focus on embedded environments.

Signalo provides the **basic building-blocks** for **low-level real-time filtering pipelines**,  
based on zero-cost, zero-allocation abstractions, which can be **assembled via composition**.

## About

Signalo basically consists of five basic traits and implementations thereof:

- `Source<T>`: `() -> T`
- `Filter<T>`: `T -> U`
- `MultirateFilter<T>`: `(&[T], &mut [U]) -> (usize, usize)`
- `Sink<T>`: `T -> ()`
- `Finalize`: `() -> U`

Roughly signalo's traits are equivalent in semantics to the following stdlib APIs:

- `Source<…>` ≈ `core::iter::Iterator<…>`
- `Filter<…>` ≈ `core::iter::Map<…>`
- `Sink<…> + Finalize` ≈ `Iterator::fold(…)`
- `Filter<…> + Finalize` ≈ `core::iter::Scan<…>`

`MultirateFilter<T>` has no direct stdlib iterator equivalent because input
and output progress can differ on each call.

Types implementing `Finalize` usually also implement either `Filter<T>` or `Sink<T>`.

Signalo provides the **basic building-blocks** for **low-level real-time filtering pipelines**,
which can be **assembled via composition** either manually or through the use of pipes.

## Features

This crate can be used without the standard library (`#![no_std]`) by disabling the default std feature. Use this in `Cargo.toml`:

```toml
[dependencies.signalo]
version = <VERSION>
default-features = false
# features = ["libm"] # <- Uncomment if you wish to use float math functions without `std`
```

## Examples

Each example is a standalone binary assembled from manual `Source`/`Filter`/`Sink` composition, and can be run with `cargo run --example <name>`:

| Example | Demonstrates | Features |
|---|---|---|
| `audio_synth` | Two oscillators, arithmetic mixing, envelope, peak hold | `alloc` |
| `outlier_removal` | Hampel filter, spike removal, integrating sink | `alloc` |
| `heartbeat` | Cyclic source, peak detection, R-wave level discrimination | `alloc` |
| `wavelet` | Daubechies analysis and synthesis, impulse reconstruction | `alloc` |
| `custom_filter` | Custom `Filter` implementation, step input | `alloc` |
| `ddc` | NCO mixing, low-pass filtering, decimation | `complex` |
| `rrc_pulse_shaping` | Root-raised-cosine taps, polyphase interpolation | `default` |
| `one_euro` | Noise source, One Euro filter vs. exponential moving average, jitter and lag | `default` |

```sh
cargo run --example audio_synth --features alloc
cargo run --example ddc --features complex
```

## Versioning

We use [SemVer](http://semver.org/) for versioning. For the versions available, see the [tags on this repository](https://github.com/signalo/signalo/tags).

## License

This project is licensed under the [**MPL-2.0**](https://www.tldrlegal.com/l/mpl-2.0) – see the [LICENSE.md](LICENSE.md) file for details.

## Contributing

Please read [CONTRIBUTING.md](../CONTRIBUTING.md) for details on our [code of conduct](https://www.rust-lang.org/conduct.html), and the process for submitting pull requests to us.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you to the licensor shall be under the terms and conditions of this license, without any additional terms or conditions. Notwithstanding the above, nothing herein shall supersede or modify the terms of any separate license agreement you may have executed with licensor regarding such contributions.
