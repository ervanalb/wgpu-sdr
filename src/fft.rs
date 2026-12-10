//! In-house FFT planning for complex transforms.
//!
//! Power-of-two lengths use a Stockham autosort radix-4/2 decimation-in-frequency
//! pipeline. A plan decomposes an `N`-point transform into a sequence of
//! radix-4 stages, followed by a single radix-2 stage when `log2(N)` is odd.
//! Every stage reads one buffer and writes another, so no bit-reversal pass
//! and no inter-stage barriers are required.
//!
//! Arbitrary lengths use [`BluesteinPlan`], which turns an `n`-point DFT into
//! a power-of-two convolution evaluated with the same Stockham stages. Both
//! paths are planned on the host; [`crate::kernels`] turns the plans into WGSL.
//!
//! # Layout
//!
//! Complex samples are interleaved as `[re, im, re, im, ...]` `f32`s. A plan
//! for length `N` also produces a twiddle table of `N` complex values
//! `exp(-2*pi*i*j/N)` with the same interleaved layout.

use std::f64::consts::TAU;

use num_complex::Complex;

use crate::error::{Error, Result};

/// Radix of a Stockham FFT stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Radix {
    /// Four-point butterflies.
    Four,
    /// Two-point butterflies.
    Two,
}

impl Radix {
    /// Number of butterfly groups processed by one thread for a transform of
    /// length `n`.
    ///
    /// The shader dispatches `ceil(groups / workgroup_size)` workgroups in
    /// `x`; each thread handles exactly one butterfly group.
    pub const fn groups(self, n: u32) -> u32 {
        match self {
            Radix::Four => n / 4,
            Radix::Two => n / 2,
        }
    }
}

/// One stage of a Stockham FFT plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FftStage {
    /// Butterfly radix.
    pub radix: Radix,
    /// Stride parameter for this stage; `p = 4^stage_index`.
    ///
    /// It is baked into the stage shader as the WGSL constant `P` and also
    /// determines the stage's twiddle spacing.
    pub p: u32,
}

impl FftStage {
    /// Number of butterfly groups in this stage for a transform of length `n`.
    pub const fn groups(self, n: u32) -> u32 {
        self.radix.groups(n)
    }
}

/// A complete Stockham FFT plan for one power-of-two transform length.
///
/// Plans are cheap to clone and are usually owned by a processor.
#[derive(Debug, Clone, PartialEq)]
pub struct FftPlan {
    n: u32,
    stages: Vec<FftStage>,
    twiddles: Vec<f32>,
}

impl FftPlan {
    /// Build a plan for an `n`-point complex FFT.
    ///
    /// `n` must be a power of two and at least 2. (A one-point transform has
    /// no meaningful Stockham decomposition and no window of length one, so
    /// processors reject it uniformly.)
    pub fn new(n: u32) -> Result<Self> {
        if n < 2 || !n.is_power_of_two() {
            return Err(Error::InvalidChunkSize {
                chunk_size: n as usize,
                minimum: 2,
            });
        }

        let log2_n = n.trailing_zeros();
        let num_radix4 = log2_n / 2;

        let mut stages = Vec::with_capacity((num_radix4 + 1) as usize);
        for stage in 0..num_radix4 {
            stages.push(FftStage {
                radix: Radix::Four,
                p: 1 << (2 * stage),
            });
        }
        if log2_n % 2 == 1 {
            stages.push(FftStage {
                radix: Radix::Two,
                p: 1 << (2 * num_radix4),
            });
        }

        let mut twiddles = Vec::with_capacity(n as usize * 2);
        for j in 0..n {
            let angle = -TAU * f64::from(j) / f64::from(n);
            twiddles.push(angle.cos() as f32);
            twiddles.push(angle.sin() as f32);
        }

        Ok(Self {
            n,
            stages,
            twiddles,
        })
    }

    /// Transform length.
    pub const fn n(&self) -> u32 {
        self.n
    }

    /// The ordered stages of the plan.
    pub fn stages(&self) -> &[FftStage] {
        &self.stages
    }

    /// Twiddle factors as interleaved complex `f32`s.
    pub fn twiddles(&self) -> &[f32] {
        &self.twiddles
    }
}

/// Direction of a discrete Fourier transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftDirection {
    /// Forward transform, using `exp(-2 pi i n k / N)`.
    Forward,
    /// Inverse transform, using `exp(+2 pi i n k / N)` without the `1 / N`
    /// normalization.
    Inverse,
}

impl FftDirection {
    fn chirp_sign(self) -> f64 {
        match self {
            FftDirection::Forward => -1.0,
            FftDirection::Inverse => 1.0,
        }
    }
}

/// Host-side Bluestein plan for an arbitrary-length DFT.
///
/// Bluestein's algorithm turns an `n`-point DFT into a circular convolution of
/// length `m = next_power_of_two(2n - 1)`, which is evaluated with the
/// in-house power-of-two Stockham FFT. The plan holds the pre- and post-chirp
/// tables and the forward FFT of the convolution kernel; [`crate::kernels`]
/// and processors turn those into GPU passes.
///
/// The [`FftDirection::Inverse`] plan computes the unnormalized inverse
/// transform. That matches the forward STFT's `1 / chunk_size` scaling, so an
/// unnormalized inverse of an STFT frame reconstructs its windowed time
/// samples.
///
/// # GPU layout
///
/// All tables are interleaved complex `f32` arrays:
///
/// - `pre_chirp` has `n` entries and multiplies the zero-padded input,
/// - `post_chirp` has `n` entries, includes the `1 / m` convolution scale, and
///   multiplies the conjugated convolution result,
/// - `kernel_fft` has `m` entries and is the forward FFT of the circular
///   conjugate-chirp kernel, used for the pointwise multiply.
#[derive(Debug, Clone)]
pub struct BluesteinPlan {
    n: u32,
    m: u32,
    direction: FftDirection,
    fft: FftPlan,
    pre_chirp: Vec<f32>,
    post_chirp: Vec<f32>,
    kernel_fft: Vec<f32>,
}

impl BluesteinPlan {
    /// Build a Bluestein plan for an `n`-point DFT.
    ///
    /// `n` must be at least 2. The convolution length is
    /// `next_power_of_two(2n - 1)`.
    pub fn new(n: usize, direction: FftDirection) -> Result<Self> {
        if n < 2 {
            return Err(Error::InvalidTransformLength {
                length: n,
                minimum: 2,
            });
        }
        let doubled = n
            .checked_mul(2)
            .and_then(|value| value.checked_sub(1))
            .ok_or(Error::AddressOverflow {
                what: "Bluestein padding length",
            })?;
        let m = doubled
            .checked_next_power_of_two()
            .ok_or(Error::AddressOverflow {
                what: "Bluestein convolution length",
            })?;
        let n_u32 = u32::try_from(n).map_err(|_| Error::AddressOverflow {
            what: "Bluestein transform length",
        })?;
        let m_u32 = u32::try_from(m).map_err(|_| Error::AddressOverflow {
            what: "Bluestein convolution length",
        })?;
        let fft = FftPlan::new(m_u32)?;

        let sign = direction.chirp_sign();
        let inverse_m = 1.0 / m as f64;
        let period = 2u128 * n as u128;
        let chirp: Vec<Complex<f64>> = (0..n)
            .map(|i| {
                let reduced = (i as u128 * i as u128) % period;
                let angle = sign * std::f64::consts::PI * reduced as f64 / n as f64;
                Complex::new(angle.cos(), angle.sin())
            })
            .collect();

        let pre_chirp = chirp
            .iter()
            .flat_map(|c| [c.re as f32, c.im as f32])
            .collect();
        let post_chirp = chirp
            .iter()
            .flat_map(|c| [(c.re * inverse_m) as f32, (c.im * inverse_m) as f32])
            .collect();

        // Circular conjugate-chirp kernel, mirrored so that the linear
        // convolution of length 2n - 1 fits in m samples.
        let mut kernel = vec![Complex::new(0.0, 0.0); m];
        for (i, c) in chirp.iter().enumerate() {
            let conjugate = c.conj();
            kernel[i] = conjugate;
            if i > 0 {
                kernel[m - i] = conjugate;
            }
        }
        fft_f64(&mut kernel);
        let kernel_fft = kernel
            .iter()
            .flat_map(|c| [c.re as f32, c.im as f32])
            .collect();

        Ok(Self {
            n: n_u32,
            m: m_u32,
            direction,
            fft,
            pre_chirp,
            post_chirp,
            kernel_fft,
        })
    }

    /// Transform length `n`.
    pub const fn n(&self) -> u32 {
        self.n
    }

    /// Convolution length `m`, a power of two.
    pub const fn m(&self) -> u32 {
        self.m
    }

    /// Transform direction.
    pub const fn direction(&self) -> FftDirection {
        self.direction
    }

    /// Power-of-two plan for the internal `m`-point FFTs.
    pub fn fft_plan(&self) -> &FftPlan {
        &self.fft
    }

    /// Pre-chirp table: `n` interleaved complex `f32`s.
    pub fn pre_chirp(&self) -> &[f32] {
        &self.pre_chirp
    }

    /// Post-chirp table, including the `1 / m` convolution scale: `n`
    /// interleaved complex `f32`s.
    pub fn post_chirp(&self) -> &[f32] {
        &self.post_chirp
    }

    /// Forward FFT of the convolution kernel: `m` interleaved complex `f32`s.
    pub fn kernel_fft(&self) -> &[f32] {
        &self.kernel_fft
    }
}

/// In-place forward FFT of a power-of-two length in `f64`.
///
/// This exists to precompute Bluestein tables with independent, higher
/// precision arithmetic. GPU work uses the Stockham stage kernels.
fn fft_f64(buffer: &mut [Complex<f64>]) {
    let n = buffer.len();
    debug_assert!(n.is_power_of_two());
    if n < 2 {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buffer.swap(i, j);
        }
    }

    let mut len = 2;
    while len <= n {
        let angle = -TAU / len as f64;
        let step = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = buffer[start + k];
                let v = buffer[start + k + len / 2] * w;
                buffer[start + k] = u + v;
                buffer[start + k + len / 2] = u - v;
                w *= step;
            }
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    use std::f64::consts::TAU;

    fn stockham(plan: &FftPlan, input: &[f32]) -> Vec<f32> {
        let n = plan.n() as usize;
        assert_eq!(input.len(), n * 2);
        let mut src = input.to_vec();
        let mut dst = vec![0.0f32; n * 2];
        let tw = plan.twiddles();

        for stage in plan.stages() {
            let p = stage.p as usize;
            let quarter_n = n / 4;
            let half_n = n / 2;
            match stage.radix {
                Radix::Four => {
                    let stride = quarter_n / p;
                    for tid in 0..quarter_n {
                        let k = tid % p;
                        let j = tid / p;
                        let i0 = j * p + k;
                        let i1 = i0 + quarter_n;
                        let i2 = i1 + quarter_n;
                        let i3 = i2 + quarter_n;
                        let load = |i: usize| (src[2 * i], src[2 * i + 1]);
                        let (x0r, x0i) = load(i0);
                        let (x1r, x1i) = load(i1);
                        let (x2r, x2i) = load(i2);
                        let (x3r, x3i) = load(i3);
                        let tw1 = k * stride;
                        let tw2 = 2 * tw1;
                        let tw3 = 3 * tw1;
                        let mul = |ar: f32, ai: f32, j: usize| {
                            let c = tw[2 * j];
                            let s = tw[2 * j + 1];
                            (ar * c - ai * s, ar * s + ai * c)
                        };
                        let (x1r, x1i) = mul(x1r, x1i, tw1);
                        let (x2r, x2i) = mul(x2r, x2i, tw2);
                        let (x3r, x3i) = mul(x3r, x3i, tw3);
                        let s02r = x0r + x2r;
                        let s02i = x0i + x2i;
                        let d02r = x0r - x2r;
                        let d02i = x0i - x2i;
                        let s13r = x1r + x3r;
                        let s13i = x1i + x3i;
                        let d13r = x1r - x3r;
                        let d13i = x1i - x3i;
                        let y0 = (s02r + s13r, s02i + s13i);
                        let y1 = (d02r + d13i, d02i - d13r);
                        let y2 = (s02r - s13r, s02i - s13i);
                        let y3 = (d02r - d13i, d02i + d13r);
                        let d_base = j * 4 * p + k;
                        for (offset, (re, im)) in [(0, y0), (p, y1), (2 * p, y2), (3 * p, y3)] {
                            dst[2 * (d_base + offset)] = re;
                            dst[2 * (d_base + offset) + 1] = im;
                        }
                    }
                }
                Radix::Two => {
                    let stride = half_n / p;
                    for tid in 0..half_n {
                        let k = tid % p;
                        let j = tid / p;
                        let i0 = j * p + k;
                        let i1 = i0 + half_n;
                        let x0r = src[2 * i0];
                        let x0i = src[2 * i0 + 1];
                        let x1r = src[2 * i1];
                        let x1i = src[2 * i1 + 1];
                        let tw_index = k * stride;
                        let c = tw[2 * tw_index];
                        let s = tw[2 * tw_index + 1];
                        let tr = x1r * c - x1i * s;
                        let ti = x1r * s + x1i * c;
                        let d_base = j * 2 * p + k;
                        dst[2 * d_base] = x0r + tr;
                        dst[2 * d_base + 1] = x0i + ti;
                        dst[2 * (d_base + p)] = x0r - tr;
                        dst[2 * (d_base + p) + 1] = x0i - ti;
                    }
                }
            }
            std::mem::swap(&mut src, &mut dst);
        }
        src
    }

    #[test]
    fn plans_are_well_formed() {
        for log2 in 1..=12u32 {
            let n = 1u32 << log2;
            let plan = FftPlan::new(n).unwrap();
            let expected = (log2 / 2 + log2 % 2) as usize;
            assert_eq!(plan.stages().len(), expected, "n = {n}");
            assert_eq!(plan.twiddles().len(), n as usize * 2);

            // Radix-4 stages come first with p = 1, 4, 16, ...; the optional
            // radix-2 stage finishes the transform.
            let mut expected_p = 1;
            for stage in plan.stages() {
                assert_eq!(stage.p, expected_p, "n = {n}");
                expected_p *= if stage.radix == Radix::Four { 4 } else { 2 };
            }
            assert_eq!(
                plan.stages().last().unwrap().radix == Radix::Two,
                log2 % 2 == 1
            );

            // Every stage's group count must exactly tile the data.
            for stage in plan.stages() {
                let groups = stage.groups(n) as u64;
                let per_group = match stage.radix {
                    Radix::Four => 4,
                    Radix::Two => 2,
                };
                assert_eq!(groups * per_group, n as u64, "n = {n}");
            }
        }
    }

    #[test]
    fn rejects_invalid_sizes() {
        assert!(FftPlan::new(0).is_err());
        assert!(FftPlan::new(1).is_err());
        assert!(FftPlan::new(3).is_err());
        assert!(FftPlan::new(6).is_err());
    }

    #[test]
    fn stockham_matches_rustfft() {
        let mut planner = FftPlanner::<f64>::new();
        for log2 in 1..=9u32 {
            let n = 1u32 << log2;
            let plan = FftPlan::new(n).unwrap();
            let input: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let t = i as f64;
                    [((0.7 * t).sin()) as f32, (0.31 * t * t).cos() as f32]
                })
                .collect();

            let mut expected: Vec<Complex<f64>> = input
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Complex::new(pair[0] as f64, pair[1] as f64))
                .collect();
            planner.plan_fft_forward(n as usize).process(&mut expected);

            let actual = stockham(&plan, &input);
            for (i, expected) in expected.iter().enumerate() {
                assert!(
                    (actual[2 * i] as f64 - expected.re).abs() < 1e-4,
                    "n = {n}, sample {i} real: got {}, expected {}",
                    actual[2 * i],
                    expected.re
                );
                assert!(
                    (actual[2 * i + 1] as f64 - expected.im).abs() < 1e-4,
                    "n = {n}, sample {i} imag: got {}, expected {}",
                    actual[2 * i + 1],
                    expected.im
                );
            }
        }
    }

    #[test]
    fn twiddles_match_the_definition() {
        let plan = FftPlan::new(64).unwrap();
        for j in 0..64usize {
            let angle = -TAU * j as f64 / 64.0;
            assert!((plan.twiddles()[2 * j] - angle.cos() as f32).abs() < 1e-6);
            assert!((plan.twiddles()[2 * j + 1] - angle.sin() as f32).abs() < 1e-6);
        }
    }

    fn deinterleave(values: &[f32]) -> Vec<Complex<f64>> {
        values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Complex::new(pair[0] as f64, pair[1] as f64))
            .collect()
    }

    /// Execute the same convolution the GPU kernels perform, using the plan's
    /// tables and a host power-of-two FFT.
    fn bluestein_from_tables(plan: &BluesteinPlan, input: &[Complex<f64>]) -> Vec<Complex<f64>> {
        let n = plan.n() as usize;
        let m = plan.m() as usize;
        assert_eq!(input.len(), n);
        let pre = deinterleave(plan.pre_chirp());
        let post = deinterleave(plan.post_chirp());
        let kernel = deinterleave(plan.kernel_fft());

        let mut work = vec![Complex::new(0.0, 0.0); m];
        for i in 0..n {
            work[i] = input[i] * pre[i];
        }
        fft_f64(&mut work);
        for i in 0..m {
            work[i] = (work[i] * kernel[i]).conj();
        }
        fft_f64(&mut work);
        (0..n).map(|i| work[i].conj() * post[i]).collect()
    }

    #[test]
    fn bluestein_matches_the_direct_dft() {
        let lengths = [2usize, 3, 4, 5, 7, 8, 9, 16, 17, 31, 64, 100, 127, 150, 255];
        for n in lengths {
            for direction in [FftDirection::Forward, FftDirection::Inverse] {
                let plan = BluesteinPlan::new(n, direction).unwrap();
                assert_eq!(plan.n() as usize, n);
                assert_eq!(plan.m() as usize, (2 * n - 1).next_power_of_two());

                let input: Vec<Complex<f64>> = (0..n)
                    .map(|i| {
                        let t = i as f64;
                        Complex::new((0.7 * t).sin(), (0.31 * t * t).cos())
                    })
                    .collect();

                let mut planner = FftPlanner::<f64>::new();
                let mut expected = input.clone();
                match direction {
                    FftDirection::Forward => planner.plan_fft_forward(n).process(&mut expected),
                    FftDirection::Inverse => planner.plan_fft_inverse(n).process(&mut expected),
                }

                let actual = bluestein_from_tables(&plan, &input);
                for (k, (a, e)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a.re - e.re).abs() < 1e-3 && (a.im - e.im).abs() < 1e-3,
                        "n = {n}, {direction:?}, sample {k}: got {a}, expected {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn bluestein_rejects_short_lengths() {
        assert!(BluesteinPlan::new(0, FftDirection::Forward).is_err());
        assert!(BluesteinPlan::new(1, FftDirection::Forward).is_err());
    }
}
