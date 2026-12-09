//! In-house FFT planning for power-of-two complex transforms.
//!
//! The GPU FFT is a Stockham autosort radix-4/2 decimation-in-frequency
//! pipeline. A plan decomposes an `N`-point transform into a sequence of
//! radix-4 stages, followed by a single radix-2 stage when `log2(N)` is odd.
//! Every stage reads one buffer and writes another, so no bit-reversal pass
//! and no inter-stage barriers are required.
//!
//! The plan is independent of the shader templating layer; [`crate::kernels`]
//! turns it into WGSL.
//!
//! # Layout
//!
//! Complex samples are interleaved as `[re, im, re, im, ...]` `f32`s. A plan
//! for length `N` also produces a twiddle table of `N` complex values
//! `exp(-2*pi*i*j/N)` with the same interleaved layout.

use std::f64::consts::TAU;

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
    /// It is passed to the stage shader's uniform block and also determines
    /// the stage's twiddle spacing.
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

    /// `log2(n)`.
    pub fn log2_n(&self) -> u32 {
        self.n.trailing_zeros()
    }

    /// The ordered stages of the plan.
    pub fn stages(&self) -> &[FftStage] {
        &self.stages
    }

    /// Twiddle factors as interleaved complex `f32`s.
    pub fn twiddles(&self) -> &[f32] {
        &self.twiddles
    }

    /// Whether the final stage is radix-2 because `log2(n)` is odd.
    pub fn ends_with_radix2(&self) -> bool {
        self.stages.last().is_some_and(|stage| stage.radix == Radix::Two)
    }
}

/// A straightforward `O(n^2)` forward DFT used by tests and as a reference.
///
/// Input and output are interleaved complex `f32` pairs. This is intentionally
/// slow: it exists so that GPU results can be checked against the definition
/// of the transform.
#[doc(hidden)]
pub fn dft_reference(input: &[f32]) -> Vec<f32> {
    let n = input.len() / 2;
    let mut out = vec![0.0f32; n * 2];
    for k in 0..n {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for t in 0..n {
            let angle = -TAU * (k as f64) * (t as f64) / (n as f64);
            let (sin, cos) = angle.sin_cos();
            let xr = input[2 * t] as f64;
            let xi = input[2 * t + 1] as f64;
            re += xr * cos - xi * sin;
            im += xr * sin + xi * cos;
        }
        out[2 * k] = re as f32;
        out[2 * k + 1] = im as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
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
                        for (offset, (re, im)) in
                            [(0, y0), (p, y1), (2 * p, y2), (3 * p, y3)]
                        {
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
            assert_eq!(plan.ends_with_radix2(), log2 % 2 == 1);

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
    fn stockham_matches_the_dft_definition() {
        for log2 in 1..=9u32 {
            let n = 1u32 << log2;
            let plan = FftPlan::new(n).unwrap();
            let input: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let t = i as f64;
                    [((0.7 * t).sin()) as f32, (0.31 * t * t).cos() as f32]
                })
                .collect();
            let actual = stockham(&plan, &input);
            let expected = dft_reference(&input);
            for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - e).abs() < 1e-4,
                    "n = {n}, sample {i}: got {a}, expected {e}"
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
}
