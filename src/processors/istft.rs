//! Inverse STFT processor.
//!
//! [`Istft`] converts a stream of complex spectra (typically the output of
//! [`Stft`](super::Stft)) into a complex-baseband time signal at a reduced
//! sample rate. It selects a contiguous bin range, inverse-transforms each row
//! with Bluestein's algorithm, overlap-adds adjacent rows, optionally applies a
//! frequency shift and cubic resampling, and repacks the stream into fixed-size
//! output rows.
//!
//! # Definition
//!
//! Construction parameters:
//!
//! - `start_bin`: first selected bin in the input's DC-centered order (bin `0`
//!   is the most negative frequency, `input_width / 2` is DC),
//! - `n_bins` (`N`): number of selected bins,
//! - `left_pad` (`L`) and `right_pad` (`R`): zeros before and after the band,
//! - `output_chunk` (`M`): complex samples per output row.
//!
//! The synthesis length is `K = L + N + R` and must be even. Each input row is
//! processed by:
//!
//! 1. building a length-`K` spectrum with the selected bins at offset `L` and
//!    zeros elsewhere,
//! 2. rotating left by `K / 2` to undo the STFT's DC centering,
//! 3. computing the unnormalized inverse DFT with an `f64`-planned Bluestein
//!    transform ([`crate::fft::BluesteinPlan`]),
//! 4. overlap-adding pairs of rows into one `K`-sample chunk.
//!
//! The band center sits at bin `(L - K / 2) mod K`, so `L = R` centers it at DC
//! and `L - R` shifts its center.
//!
//! # Sample rate
//!
//! If the input rows are `C`-bin STFT frames produced with hop `C / 2`, the
//! output stream runs at `(K / C)` times the original sample rate. Choosing
//! `K < C` decimates; choosing `K > C` interpolates. The selected bins fill
//! the new band contiguously, so their relative frequencies are preserved at
//! the new rate.
//!
//! # Frequency shift
//!
//! `omega` (radians per output sample) multiplies the stream by
//! `exp(j * omega * n)`, where `n` counts output samples across calls. The CPU
//! retains the phase of the next sample as an `f64` angle; each call builds its
//! starting phasor and advances the angle by `omega` times the number of
//! samples produced. The kernel evaluates each sample's phasor from a
//! fixed-point cycle increment. The multiply is fused into the overlap kernel,
//! or into the resampler when `rate != 1`. `omega = 0` compiles it out.
//!
//! # Resampling
//!
//! `rate` resamples the stream with a Catmull-Rom cubic at positions
//! `m * rate`: `rate > 1` lowers the output rate, `rate < 1` raises it, and
//! `rate = 1` compiles the stage out. It runs after the overlap-add and the
//! frequency shift. The CPU retains the `f64` position of the next output and
//! the previous three stream samples; the kernel evaluates each position as
//! `phi + m * rate` in `f32` and counts outputs from zero each call.
//!
//! # Streaming state
//!
//! An instance tracks one stream and requires an even number of input rows per
//! call. Its persistent state is:
//!
//! - `(s, d)`: the pending first half of the next output chunk and the previous
//!   row's second half, `K / 2` samples each,
//! - a remainder of fewer than `M` samples from output repacking,
//! - the frequency-shift phase, and
//! - the resampling position and three-sample history.
//!
//! With full-band input and `M = K`, the output is delayed by one chunk: the
//! first chunk is the STFT's implicit silence prefix and the last input chunk
//! is still pending. [`Istft::reset_state`] starts a new stream.
//!
//! # Output
//!
//! The stream is repacked into complete `M`-sample rows. Full rows are written
//! to the caller's output; the trailing partial row is retained and prepended
//! to the next call's stream. [`Istft::output_chunks`] and
//! [`Istft::output_size`] account for the remainder. The output buffer is
//! assembled with buffer-to-buffer copies, so it needs
//! [`COPY_DST`](wgpu::BufferUsages::COPY_DST) but not `STORAGE`. The two
//! scratch buffers are shader-bound and copied from, so each needs `STORAGE`
//! and [`COPY_SRC`](wgpu::BufferUsages::COPY_SRC).

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::fft::{BluesteinPlan, FftDirection};
use crate::kernels::CMUL_WGSL;
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// An inverse STFT processor.
///
/// Input rows hold complex `f32` spectra in DC-centered order (the layout
/// produced by [`Stft`](super::Stft)); output rows hold complex `f32` time
/// samples. See the [module documentation](self) for the transform and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct Istft {
    /// First bin after the selected range (`start_bin + n_bins`).
    end_bin: u32,
    /// Synthesis transform length `L + N + R`.
    length: u32,
    output_chunk: u32,
    /// Power-of-two convolution length used by Bluestein's algorithm.
    padded_fft_length: u32,

    pre_chirp: wgpu::Buffer,
    post_chirp: wgpu::Buffer,
    kernel_fft: wgpu::Buffer,
    twiddles: wgpu::Buffer,

    prepare_layout: wgpu::BindGroupLayout,
    fft_layout: wgpu::BindGroupLayout,
    multiply_layout: wgpu::BindGroupLayout,
    postprocess_layout: wgpu::BindGroupLayout,
    overlap_layout: wgpu::BindGroupLayout,

    prepare_pipeline: wgpu::ComputePipeline,
    multiply_pipeline: wgpu::ComputePipeline,
    postprocess_pipeline: wgpu::ComputePipeline,
    overlap_pipeline: wgpu::ComputePipeline,
    fft_stages: Vec<shared::StagePipeline>,

    /// Ping-pong overlap state chunks `(s, d)`: the first pair reads the
    /// active buffer while the last pair writes the other one.
    overlap: [wgpu::Buffer; 2],
    /// Index of the active buffer in the overlap-state ping-pong pair.
    overlap_active: usize,
    /// Optional output frequency shift; absent when `omega == 0`.
    shift: Option<ShiftState>,
    /// Optional cubic resampler; absent when `rate == 1`.
    resample: Option<shared::Resampler>,
    /// Output remainder of fewer than `M` samples.
    remainder: wgpu::Buffer,
    /// Number of valid samples in `remainder`.
    ///
    /// `encode` updates this after each call; `output_chunks` reads it to
    /// report exact output sizes.
    carry_len: u32,

    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
}

/// GPU and CPU state for the optional output frequency shift.
#[derive(Debug)]
struct ShiftState {
    /// Phase in radians of the next output sample, reduced to `[0, 2*pi)`.
    ///
    /// Each call uploads `exp(j * phase)` as its starting phasor and advances
    /// the phase by `omega * samples_produced`.
    phase: f64,
    /// Frequency shift in radians per output sample.
    omega: f64,
    /// Overlap-add kernel with the phasor multiply fused in. Present only when
    /// there is no resampler; otherwise the shift is fused into the resampler.
    overlap: Option<ShiftOverlap>,
}

#[derive(Debug)]
struct ShiftOverlap {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Fixed-point phase increment for the output frequency shift.
///
/// The phase after `n` samples is `2*pi * fract(cycles_per_sample * n)`. The
/// increment is split into an integer part `step / 2^32` and a small `residual`
/// so the GPU evaluates the phase with a 32-bit wrapping multiply.
#[derive(Debug, Clone, Copy)]
struct ShiftPhase {
    step: u32,
    residual: f32,
}

/// Split `omega` (radians per sample) into a fixed-point phase increment.
fn shift_phase(omega: f32) -> ShiftPhase {
    const SCALE: f64 = 4_294_967_296.0; // 2^32
    let cycles = f64::from(omega) / std::f64::consts::TAU;
    let fractional = cycles - cycles.floor();
    let scaled = fractional * SCALE;
    let floor = scaled.floor();
    let step = (floor as u64 & 0xffff_ffff) as u32;
    let residual = ((scaled - floor) / SCALE) as f32;
    ShiftPhase { step, residual }
}

impl Istft {
    /// Build an inverse STFT processor.
    ///
    /// `start_bin` and `n_bins` select a contiguous, non-wrapping range of
    /// input bins in DC-centered order. `left_pad + n_bins + right_pad` is the
    /// synthesis transform length and must be even and at least 2.
    /// `output_chunk` must be non-zero.
    ///
    /// `omega` is an optional output frequency shift in radians per output
    /// sample: when non-zero, the output stream is multiplied by
    /// `exp(j * omega * n)`, where `n` counts output samples across calls.
    /// Passing `0.0` compiles the shift out entirely.
    ///
    /// `rate` resamples the output by cubic interpolation at a period of
    /// `rate` input samples: `rate > 1` lowers the output rate and `rate < 1`
    /// raises it. Passing `1.0` compiles the resampler out entirely.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        start_bin: usize,
        n_bins: usize,
        left_pad: usize,
        right_pad: usize,
        output_chunk: usize,
        omega: f32,
        rate: f64,
    ) -> Result<Self> {
        if !omega.is_finite() {
            return Err(Error::InvalidParameter {
                name: "omega",
                reason: "must be finite",
            });
        }
        let start_bin_u32 = u32::try_from(start_bin).map_err(|_| Error::InvalidParameter {
            name: "start_bin",
            reason: "must fit in 32 bits",
        })?;
        let n_bins_u32 = u32::try_from(n_bins).map_err(|_| Error::InvalidParameter {
            name: "n_bins",
            reason: "must fit in 32 bits",
        })?;
        let left_u32 = u32::try_from(left_pad).map_err(|_| Error::InvalidParameter {
            name: "left_pad",
            reason: "must fit in 32 bits",
        })?;
        let output_chunk = u32::try_from(output_chunk).map_err(|_| Error::InvalidParameter {
            name: "output_chunk",
            reason: "must fit in 32 bits",
        })?;
        if output_chunk == 0 {
            return Err(Error::InvalidParameter {
                name: "output_chunk",
                reason: "must be non-zero",
            });
        }
        let end_bin = start_bin_u32
            .checked_add(n_bins_u32)
            .ok_or(Error::AddressOverflow {
                what: "selected bin range",
            })?;

        let length_usize = left_pad
            .checked_add(n_bins)
            .and_then(|value| value.checked_add(right_pad))
            .ok_or(Error::AddressOverflow {
                what: "inverse STFT transform length",
            })?;
        if !length_usize.is_multiple_of(2) {
            return Err(Error::InvalidParameter {
                name: "left_pad + n_bins + right_pad",
                reason: "must be even",
            });
        }

        let plan = BluesteinPlan::new(length_usize, FftDirection::Inverse)?;
        let length = plan.n();
        let padded_fft_length = plan.m();

        let limits = shared::device_limits(device, plan.fft_plan(), padded_fft_length)?;
        let widest = padded_fft_length.div_ceil(WORKGROUP_SIZE);
        if widest > limits.max_frames {
            return Err(Error::ChunkTooLarge {
                chunk_size: padded_fft_length,
                workgroups: widest,
                workgroup_size: WORKGROUP_SIZE,
                maximum: limits.max_frames,
            });
        }

        let pre_chirp = shared::storage_buffer(
            device,
            "wgpu-sdr istft pre-chirp",
            bytemuck::cast_slice(plan.pre_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let post_chirp = shared::storage_buffer(
            device,
            "wgpu-sdr istft post-chirp",
            bytemuck::cast_slice(plan.post_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let kernel_fft = shared::storage_buffer(
            device,
            "wgpu-sdr istft kernel fft",
            bytemuck::cast_slice(plan.kernel_fft()),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddles = shared::storage_buffer(
            device,
            "wgpu-sdr istft twiddles",
            bytemuck::cast_slice(plan.fft_plan().twiddles()),
            wgpu::BufferUsages::STORAGE,
        );

        // Overlap state is one contiguous chunk `(s, d)`: the pending output
        // first half followed by the previous row's second half. Two buffers
        // are ping-ponged so the first pair can read the old state while the
        // last pair writes the next one.
        let overlap_bytes = u64::from(length) * COMPLEX_F32_BYTES;
        let overlap = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("wgpu-sdr istft overlap {index}"),
                &vec![0u8; overlap_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        // The remainder is always shorter than one output chunk and is
        // assembled and consumed with buffer-to-buffer copies.
        let carry_bytes = u64::from(output_chunk.saturating_sub(1)).max(1) * COMPLEX_F32_BYTES;
        let remainder = shared::storage_buffer(
            device,
            "wgpu-sdr istft remainder",
            &vec![0u8; carry_bytes as usize],
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let prepare_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr istft prepare bind group layout",
            &[read, read, write],
        );
        let fft_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr istft fft bind group layout",
            &[read, write, read],
        );
        let multiply_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr istft multiply bind group layout",
            &[read, read, write],
        );
        let postprocess_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr istft postprocess bind group layout",
            &[read, read, write],
        );
        let overlap_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr istft overlap bind group layout",
            &[read, write, read, write],
        );

        let prepare_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr istft prepare pipeline layout",
            &prepare_layout,
        );
        let fft_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr istft fft pipeline layout",
            &fft_layout,
        );
        let multiply_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr istft multiply pipeline layout",
            &multiply_layout,
        );
        let postprocess_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr istft postprocess pipeline layout",
            &postprocess_layout,
        );
        let overlap_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr istft overlap pipeline layout",
            &overlap_layout,
        );

        let prepare_pipeline = shared::create_pipeline(
            device,
            &prepare_pl,
            &prepare_shader(
                length,
                padded_fft_length,
                left_u32,
                n_bins_u32,
                start_bin_u32,
            ),
            "wgpu-sdr istft prepare",
        );
        let multiply_pipeline = shared::create_pipeline(
            device,
            &multiply_pl,
            &shared::bluestein_multiply_shader(padded_fft_length, WORKGROUP_SIZE),
            "wgpu-sdr istft multiply",
        );
        let postprocess_pipeline = shared::create_pipeline(
            device,
            &postprocess_pl,
            &postprocess_shader(length, padded_fft_length),
            "wgpu-sdr istft postprocess",
        );
        let overlap_pipeline = shared::create_pipeline(
            device,
            &overlap_pl,
            &overlap_shader(length),
            "wgpu-sdr istft overlap",
        );
        // The frequency shift is fused into the overlap kernel only when there
        // is no resampler; otherwise the resampler applies it.
        let shift = if omega == 0.0 {
            None
        } else {
            let overlap = if rate == 1.0 {
                let phase = shift_phase(omega);
                let layout = shared::create_bind_group_layout(
                    device,
                    "wgpu-sdr istft shifted overlap bind group layout",
                    &[read, write, read, write, read],
                );
                let pipeline_layout = shared::create_pipeline_layout(
                    device,
                    "wgpu-sdr istft shifted overlap pipeline layout",
                    &layout,
                );
                let pipeline = shared::create_pipeline(
                    device,
                    &pipeline_layout,
                    &overlap_shader_shifted(length, phase.step, phase.residual),
                    "wgpu-sdr istft shifted overlap",
                );
                Some(ShiftOverlap { layout, pipeline })
            } else {
                None
            };
            Some(ShiftState {
                phase: 0.0,
                omega: f64::from(omega),
                overlap,
            })
        };
        let shift_split = shift_phase(omega);
        let resample = shared::Resampler::new(
            device,
            true,
            omega != 0.0,
            rate,
            shift_split.step,
            shift_split.residual,
        )?;
        let fft_stages = shared::build_plain_stage_pipelines(
            device,
            &fft_pl,
            plan.fft_plan(),
            padded_fft_length,
            "wgpu-sdr istft fft",
        );

        Ok(Self {
            end_bin,
            length,
            output_chunk,
            padded_fft_length,
            pre_chirp,
            post_chirp,
            kernel_fft,
            twiddles,
            prepare_layout,
            fft_layout,
            multiply_layout,
            postprocess_layout,
            overlap_layout,
            prepare_pipeline,
            multiply_pipeline,
            postprocess_pipeline,
            overlap_pipeline,
            fft_stages,
            overlap,
            overlap_active: 0,
            shift,
            resample,
            remainder,
            carry_len: 0,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Output row length `M`.
    pub fn output_chunk(&self) -> u32 {
        self.output_chunk
    }

    /// Number of full output rows produced by `input_rows` input rows.
    ///
    /// `input_rows` must be even. Each pair of rows produces one `K`-sample
    /// chunk before any resampling. Accounts for the persistent remainder and
    /// resampling phase, which `encode` updates; query this immediately before
    /// `encode`. When `rate == 1` this is exactly the pre-resampling count.
    pub fn output_chunks(&self, input_rows: u64) -> u64 {
        let produced = self.resampled_len(input_rows);
        let total = u64::from(self.carry_len).saturating_add(produced);
        total / u64::from(self.output_chunk)
    }

    /// Samples entering the repacker for `input_rows` input rows, after the
    /// optional resampler.
    fn resampled_len(&self, input_rows: u64) -> u64 {
        let length = (input_rows / 2).saturating_mul(u64::from(self.length));
        match &self.resample {
            Some(resample) => resample.resampled_len(length),
            None => length,
        }
    }

    /// Bytes produced by `input_rows` input rows.
    pub fn output_size(&self, input_rows: u64) -> u64 {
        self.output_chunks(input_rows)
            .saturating_mul(u64::from(self.output_chunk))
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Scratch bytes required **per scratch buffer** to process `input_rows`
    /// input rows.
    ///
    /// [`encode`](Self::encode) takes two such buffers. Each holds one
    /// Bluestein working array of `padded_fft_length` complex samples per input
    /// row; when `rate != 1` it must additionally hold the resampled output,
    /// and the returned size is the larger requirement. Both are zero for zero
    /// rows and may be shared with other processors.
    pub fn scratch_size(&self, input_rows: u64) -> u64 {
        let fft_bytes = input_rows
            .saturating_mul(u64::from(self.padded_fft_length))
            .saturating_mul(COMPLEX_F32_BYTES);
        let resampled_bytes = match &self.resample {
            Some(resample) => {
                let length = (input_rows / 2).saturating_mul(u64::from(self.length));
                resample
                    .max_resampled_len(length)
                    .saturating_mul(COMPLEX_F32_BYTES)
            }
            None => 0,
        };
        fft_bytes.max(resampled_bytes)
    }

    /// Zero the overlap, remainder, frequency-shift, and resampling state so
    /// the next call starts a new stream.
    ///
    /// Records clears into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Istft::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.overlap[0], 0, None);
        encoder.clear_buffer(&self.overlap[1], 0, None);
        encoder.clear_buffer(&self.remainder, 0, None);
        if let Some(shift) = &mut self.shift {
            shift.phase = 0.0;
        }
        if let Some(resample) = &mut self.resample {
            resample.reset(encoder);
        }
        self.overlap_active = 0;
        self.carry_len = 0;
    }

    /// Record the inverse STFT into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` spectra shaped
    /// `[rows, width, 1]`, in DC-centered bin order. `width` must be at least
    /// `start_bin + n_bins`. `output` is a typed slice of complex `f32` time
    /// samples shaped `[output_chunks(rows), output_chunk, 1]`. `scratch`
    /// holds two distinct raw slices, each at least
    /// [`Self::scratch_size`] bytes.
    ///
    /// The caller's buffers must not alias one another. Input needs
    /// [`STORAGE`](wgpu::BufferUsages::STORAGE); both scratch buffers need
    /// `STORAGE` and [`COPY_SRC`](wgpu::BufferUsages::COPY_SRC); output needs
    /// [`COPY_DST`](wgpu::BufferUsages::COPY_DST) (it is never shader-bound).
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment).
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` rows per call,
    /// and the number of rows must be even (the overlap-add consumes pairs).
    /// Nothing is submitted; the caller finishes and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        scratch: [wgpu::BufferSlice<'_>; 2],
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let width = input_shape[1];
        if input_shape[2] != 1 || width == 0 || width < u64::from(self.end_bin) {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, input_width >= start_bin + n_bins, 1]",
                actual: input_shape,
            });
        }

        let rows = input_shape[0];
        if rows == 0 {
            return Ok(());
        }
        if !rows.is_multiple_of(2) {
            return Err(Error::OddRowCount { rows });
        }
        if rows > u64::from(self.max_frames) {
            return Err(Error::TooManyFrames {
                frames: rows,
                maximum: self.max_frames,
            });
        }
        let pairs = rows / 2;

        let expected_chunks = self.output_chunks(rows);
        let output_shape = output.shape();
        if output_shape != [expected_chunks, u64::from(self.output_chunk), 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[output_chunks(input_rows), output_chunk, 1]",
                actual: output_shape,
            });
        }

        let input_bytes = rows
            .checked_mul(width)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let input_samples = rows.checked_mul(width).ok_or(Error::AddressOverflow {
            what: "input sample count",
        })?;
        let input_stream_len =
            pairs
                .checked_mul(u64::from(self.length))
                .ok_or(Error::AddressOverflow {
                    what: "stream sample count",
                })?;
        let resample_count = self.resampled_len(rows);
        if self.resample.is_some() && input_stream_len > i32::MAX as u64 {
            return Err(Error::AddressOverflow {
                what: "stream sample count",
            });
        }
        let input_stream_len_u32 =
            u32::try_from(input_stream_len).map_err(|_| Error::AddressOverflow {
                what: "stream sample count",
            })?;
        let resample_count_u32 =
            u32::try_from(resample_count).map_err(|_| Error::AddressOverflow {
                what: "resampled sample count",
            })?;
        let fft_bytes = rows
            .checked_mul(u64::from(self.padded_fft_length))
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "scratch byte length",
            })?;
        let resampled_bytes =
            resample_count
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "resampled byte length",
                })?;
        let scratch_bytes = fft_bytes.max(resampled_bytes);
        let required_output = expected_chunks
            .checked_mul(u64::from(self.output_chunk))
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        if scratch[0].buffer() == scratch[1].buffer() {
            return Err(Error::ScratchBuffersAlias);
        }
        for (name, slice) in [("scratch[0]", &scratch[0]), ("scratch[1]", &scratch[1])] {
            self.check_bindable(name, slice, scratch_bytes)?;
            if !slice
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_SRC)
            {
                return Err(Error::MissingBufferUsage {
                    name,
                    required: wgpu::BufferUsages::COPY_SRC,
                    actual: slice.buffer().usage(),
                });
            }
            if slice.size() < scratch_bytes {
                return Err(Error::BufferSliceTooSmall {
                    name,
                    required: scratch_bytes,
                    actual: slice.size(),
                });
            }
        }
        if expected_chunks > 0 {
            // The output is assembled with buffer-to-buffer copies, never
            // bound to a shader, so it needs `COPY_DST` rather than `STORAGE`.
            if output.offset() % self.buffer_alignment != 0 {
                return Err(Error::MisalignedBufferSlice {
                    name: "output",
                    offset: output.offset(),
                    alignment: self.buffer_alignment,
                });
            }
            if !output
                .buffer()
                .usage()
                .contains(wgpu::BufferUsages::COPY_DST)
            {
                return Err(Error::MissingBufferUsage {
                    name: "output",
                    required: wgpu::BufferUsages::COPY_DST,
                    actual: output.buffer().usage(),
                });
            }
            if output.size() < required_output {
                return Err(Error::BufferSliceTooSmall {
                    name: "output",
                    required: required_output,
                    actual: output.size(),
                });
            }
        }

        // The Bluestein kernels index rows of `padded_fft_length` complex
        // samples; the prepare kernel uses `arrayLength` for the row stride.
        if input_samples > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input sample index",
            });
        }
        let max_index = rows
            .checked_mul(u64::from(self.padded_fft_length))
            .and_then(|count| count.checked_mul(2))
            .ok_or(Error::AddressOverflow {
                what: "transform sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "transform sample index",
            });
        }

        let input_binding = shared::bind_slice(&input, input_bytes);
        let scratch_bindings = [
            shared::bind_slice(&scratch[0], scratch_bytes),
            shared::bind_slice(&scratch[1], scratch_bytes),
        ];
        let rows_u32 = rows as u32;
        let pairs_u32 = pairs as u32;
        let widest = self.padded_fft_length.div_ceil(WORKGROUP_SIZE);
        // An alternating chain of `s` stages starting in buffer `r` ends in
        // `r ^ (s % 2)`. The prepare pass writes buffer 0; the multiply writes
        // the other buffer; the second chain therefore always ends in buffer 1.
        let first_result = self.fft_stages.len() % 2;

        let active_overlap = self.overlap_active;
        let next_overlap = 1 - active_overlap;

        // Each call writes its starting phasor into its own buffer, so several
        // encodes recorded into one submission keep independent values. When
        // the resampler is present, the phasor travels in its parameter buffer.
        let start_phasor = self
            .shift
            .as_ref()
            .map(|shift| [shift.phase.cos() as f32, shift.phase.sin() as f32]);
        let shift_phasor = if self
            .shift
            .as_ref()
            .is_some_and(|shift| shift.overlap.is_some())
        {
            start_phasor.map(|phasor| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("wgpu-sdr istft shift phasor"),
                    contents: bytemuck::cast_slice(&phasor),
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
        } else {
            None
        };
        let resample_params = self.resample.as_ref().map(|resample| {
            resample.params_buffer(
                device,
                input_stream_len_u32,
                resample_count_u32,
                start_phasor.unwrap_or([1.0, 0.0]),
            )
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr istft"),
                timestamp_writes: None,
            });

            // Select bins, unshift, pre-chirp, and zero-pad into buffer 0.
            let prepare = shared::create_bind_group(
                device,
                &self.prepare_layout,
                "wgpu-sdr istft prepare",
                &[
                    wgpu::BindingResource::Buffer(input_binding),
                    self.pre_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                ],
            );
            pass.set_pipeline(&self.prepare_pipeline);
            pass.set_bind_group(0, &prepare, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // First power-of-two convolution FFT, starting in buffer 0.
            shared::dispatch_fft_chain(
                &mut pass,
                device,
                &self.fft_layout,
                &self.twiddles,
                &self.fft_stages,
                &scratch_bindings,
                0,
                rows_u32,
            );
            let multiplied = 1 - first_result;
            let multiply = shared::create_bind_group(
                device,
                &self.multiply_layout,
                "wgpu-sdr istft multiply",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[first_result].clone()),
                    self.kernel_fft.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[multiplied].clone()),
                ],
            );
            pass.set_pipeline(&self.multiply_pipeline);
            pass.set_bind_group(0, &multiply, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // Second FFT, then post-chirp and extract the K time samples into
            // buffer 0.
            shared::dispatch_fft_chain(
                &mut pass,
                device,
                &self.fft_layout,
                &self.twiddles,
                &self.fft_stages,
                &scratch_bindings,
                multiplied,
                rows_u32,
            );
            let postprocess = shared::create_bind_group(
                device,
                &self.postprocess_layout,
                "wgpu-sdr istft postprocess",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                    self.post_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                ],
            );
            pass.set_pipeline(&self.postprocess_pipeline);
            pass.set_bind_group(0, &postprocess, &[]);
            pass.dispatch_workgroups(self.length.div_ceil(WORKGROUP_SIZE), rows_u32, 1);

            // Pairwise 50% overlap-add from the time rows in buffer 0 into the
            // stream in buffer 1. The last pair writes the next call's state
            // into the other ping-pong buffer. When a frequency shift is
            // configured, the same kernel also multiplies each stream sample by
            // the call's starting phasor and a within-call phase ramp.
            let overlap_size = (self.length / 2).div_ceil(WORKGROUP_SIZE);
            let shifted = self.shift.as_ref().and_then(|shift| shift.overlap.as_ref());
            if let (Some(shift), Some(phasor)) = (shifted, &shift_phasor) {
                let overlap = shared::create_bind_group(
                    device,
                    &shift.layout,
                    "wgpu-sdr istft shifted overlap",
                    &[
                        wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                        wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                        self.overlap[active_overlap].as_entire_binding(),
                        self.overlap[next_overlap].as_entire_binding(),
                        phasor.as_entire_binding(),
                    ],
                );
                pass.set_pipeline(&shift.pipeline);
                pass.set_bind_group(0, &overlap, &[]);
            } else {
                let overlap = shared::create_bind_group(
                    device,
                    &self.overlap_layout,
                    "wgpu-sdr istft overlap",
                    &[
                        wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                        wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                        self.overlap[active_overlap].as_entire_binding(),
                        self.overlap[next_overlap].as_entire_binding(),
                    ],
                );
                pass.set_pipeline(&self.overlap_pipeline);
                pass.set_bind_group(0, &overlap, &[]);
            }
            pass.dispatch_workgroups(overlap_size, pairs_u32, 1);

            // Cubic-resample the stream into the other scratch buffer. At
            // least one workgroup runs even when no output sample fits, because
            // the tail is still saved for the next call.
            if let (Some(resample), Some(params)) = (&self.resample, &resample_params) {
                let bind = resample.bind_group(
                    device,
                    shared::bind_slice(&scratch[1], scratch_bytes),
                    shared::bind_slice(&scratch[0], scratch_bytes),
                    params,
                );
                pass.set_pipeline(resample.pipeline());
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(shared::Resampler::workgroups(resample_count_u32), 1, 1);
            }
        }
        self.overlap_active = next_overlap;
        if let Some(resample) = &mut self.resample {
            resample.advance(resample_count, input_stream_len);
        }
        if let Some(shift) = &mut self.shift {
            shift.phase = (shift.phase + shift.omega * input_stream_len as f64)
                .rem_euclid(std::f64::consts::TAU);
        }

        // Repack the reduced stream into full M-sample output rows. With the
        // resampler present the stream is the contents of the other scratch
        // buffer.
        let stream_source = if self.resample.is_some() {
            &scratch[0]
        } else {
            &scratch[1]
        };
        let carried = u64::from(self.carry_len);
        debug_assert_eq!(
            (carried + resample_count) / u64::from(self.output_chunk),
            expected_chunks
        );
        self.carry_len = shared::repack_stream(
            encoder,
            stream_source.buffer(),
            stream_source.offset(),
            COMPLEX_F32_BYTES,
            &self.remainder,
            output.buffer(),
            output.offset(),
            carried,
            resample_count,
            u64::from(self.output_chunk),
        );

        Ok(())
    }

    fn check_bindable(
        &self,
        name: &'static str,
        slice: &wgpu::BufferSlice<'_>,
        bound_size: u64,
    ) -> Result<()> {
        shared::check_bindable(
            name,
            slice,
            bound_size,
            self.buffer_alignment,
            self.max_binding_size,
        )
    }
}

/// WGSL for bin selection, DC-shift removal, pre-chirp, and zero padding.
fn prepare_shader(k: u32, padded: u32, left: u32, n_bins: u32, start: u32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> pre_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> prepared: array<vec2<f32>>;

const K: u32 = {k}u;
const PADDED: u32 = {padded}u;
const HALF: u32 = {half}u;
const LEFT: u32 = {left}u;
const BIN_COUNT: u32 = {n_bins}u;
const START: u32 = {start}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= PADDED) {{ return; }}

    let out_base = row * PADDED;
    if (index >= K) {{
        prepared[out_base + index] = vec2<f32>(0.0, 0.0);
        return;
    }}

    // Undo the input's DC-centered bin shift: padded[(index + HALF) % K].
    let padded_index = (index + HALF) % K;
    var value = vec2<f32>(0.0, 0.0);
    if (padded_index >= LEFT && padded_index < LEFT + BIN_COUNT) {{
        // `input` is [rows, width, 1] and `groups.y` is the row count.
        let row_stride = arrayLength(&input) / groups.y;
        let bin = START + (padded_index - LEFT);
        value = input[row * row_stride + bin];
    }}
    let chirp = pre_chirp[index];
    prepared[out_base + index] = cmul(value, chirp);
}}
"#,
        k = k,
        padded = padded,
        half = half,
        left = left,
        n_bins = n_bins,
        start = start,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the post-chirp and extraction of the `K` time samples.
fn postprocess_shader(k: u32, padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> post_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2<f32>>;

const K: u32 = {k}u;
const PADDED: u32 = {padded}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= K) {{ return; }}

    let value = spectrum[row * PADDED + index];
    // conj(value) * post_chirp
    let conjugated = vec2<f32>(value.x, -value.y);
    output[row * K + index] = cmul(conjugated, post_chirp[index]);
}}
"#,
        k = k,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the pairwise 50% overlap-add reduce.
///
/// Each workgroup row handles one pair of IFFT rows and emits one `K`-sample
/// chunk. `previous` holds the old `(s, d)` and `next` receives the new one;
/// they are distinct ping-pong buffers, so the first pair can read while the
/// last pair writes.
fn overlap_shader(k: u32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> time: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> stream: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> previous: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> next: array<vec2<f32>>;

const K: u32 = {k}u;
const HALF: u32 = {half}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.x;
    let pair = gid.y;
    if (index >= HALF) {{ return; }}
    let pairs = groups.y;

    let row0 = pair * 2u;
    let row1 = row0 + 1u;
    let a0 = time[row0 * K + index];
    let b0 = time[row0 * K + HALF + index];
    let a1 = time[row1 * K + index];
    let b1 = time[row1 * K + HALF + index];

    var pending: vec2<f32>;
    var overlap: vec2<f32>;
    if (pair == 0u) {{
        pending = previous[index];
        overlap = previous[HALF + index];
    }} else {{
        let earlier_row = row0 - 2u;
        let middle_row = row0 - 1u;
        pending = time[earlier_row * K + HALF + index] + time[middle_row * K + index];
        overlap = time[middle_row * K + HALF + index];
    }}

    // Chunk first half is the one-half-chunk-delayed reconstructed sample; the
    // second half completes from the previous overlap and the current row.
    stream[pair * K + index] = pending;
    stream[pair * K + HALF + index] = overlap + a0;

    if (pair == pairs - 1u) {{
        next[index] = b0 + a1;
        next[HALF + index] = b1;
    }}
}}
"#,
        k = k,
        half = half,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the pairwise overlap-add with an output frequency shift fused in.
///
/// Each emitted stream sample is multiplied by
/// `start_phasor * exp(j * omega * m)`, where `m` is the sample's index within
/// this call (starting at zero) and `start_phasor` carries the accumulated
/// phase from earlier calls. The within-call ramp uses a fixed-point increment,
/// so no `f32` phasor is accumulated from sample to sample. The CPU advances
/// the starting phase once per call in `f64`.
fn overlap_shader_shifted(k: u32, step: u32, residual: f32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> time: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> stream: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> previous: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> next: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> start: array<vec2<f32>>;

const K: u32 = {k}u;
const HALF: u32 = {half}u;
const STEP: u32 = {step}u;
const RESIDUAL: f32 = {residual:?};
const INV_2_32: f32 = 2.3283064365386963e-10;
const TAU: f32 = 6.2831855;

{cmul}

// e^(j * omega * m) for a within-call sample index `m`. The increment is
// `STEP / 2^32 + RESIDUAL` cycles per sample; the wrapping multiply gives the
// fractional cycle count.
fn ramp_phasor(m: u32) -> vec2<f32> {{
    let product = STEP * m;
    let cycles = fract(f32(product) * INV_2_32 + RESIDUAL * f32(m));
    let angle = TAU * cycles;
    return vec2<f32>(cos(angle), sin(angle));
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.x;
    let pair = gid.y;
    if (index >= HALF) {{ return; }}
    let pairs = groups.y;

    let row0 = pair * 2u;
    let row1 = row0 + 1u;
    let a0 = time[row0 * K + index];
    let b0 = time[row0 * K + HALF + index];
    let a1 = time[row1 * K + index];
    let b1 = time[row1 * K + HALF + index];

    var pending: vec2<f32>;
    var overlap: vec2<f32>;
    if (pair == 0u) {{
        pending = previous[index];
        overlap = previous[HALF + index];
    }} else {{
        let earlier_row = row0 - 2u;
        let middle_row = row0 - 1u;
        pending = time[earlier_row * K + HALF + index] + time[middle_row * K + index];
        overlap = time[middle_row * K + HALF + index];
    }}

    let base = start[0];
    let first = cmul(base, ramp_phasor(pair * K + index));
    let second = cmul(base, ramp_phasor(pair * K + HALF + index));
    stream[pair * K + index] = cmul(pending, first);
    stream[pair * K + HALF + index] = cmul(overlap + a0, second);

    if (pair == pairs - 1u) {{
        next[index] = b0 + a1;
        next[HALF + index] = b1;
    }}
}}
"#,
        k = k,
        half = half,
        step = step,
        residual = residual,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::BluesteinPlan;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "inverse STFT shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "inverse STFT shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for k in [2usize, 3, 4, 10, 34, 100, 201, 512, 1000] {
            let plan = BluesteinPlan::new(k, FftDirection::Inverse).unwrap();
            let padded = plan.m();
            let half = k as u32 / 2;
            let left = half / 2;
            let n_bins = 1;
            validate(&prepare_shader(k as u32, padded, left, n_bins, 3));
            validate(&shared::bluestein_multiply_shader(padded, WORKGROUP_SIZE));
            validate(&postprocess_shader(k as u32, padded));
            validate(&overlap_shader(k as u32));
            validate(&overlap_shader_shifted(
                k as u32,
                shift_phase(0.123).step,
                shift_phase(0.123).residual,
            ));
            for rate in [0.5f64, 1.3, 2.5] {
                let shift = shift_phase(0.123);
                validate(&shared::resample_shader(
                    true,
                    false,
                    rate as f32,
                    shift.step,
                    shift.residual,
                    WORKGROUP_SIZE,
                ));
                validate(&shared::resample_shader(
                    true,
                    true,
                    rate as f32,
                    shift.step,
                    shift.residual,
                    WORKGROUP_SIZE,
                ));
            }

            for stage in plan.fft_plan().stages() {
                validate(&crate::kernels::render_plain_stage(
                    stage.radix,
                    padded,
                    WORKGROUP_SIZE,
                    stage.p,
                ));
            }
        }
    }
}
