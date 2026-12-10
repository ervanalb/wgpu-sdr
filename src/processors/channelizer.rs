//! Channelizer processor.
//!
//! [`Channelizer`] converts a stream of complex spectra (typically the output
//! of [`Stft`](super::Stft)) back into a time-domain, complex-baseband signal
//! at a reduced sample rate. It selects a contiguous range of bins, places
//! them in a larger zero-padded spectrum, undoes the STFT's DC-centering,
//! inverse-transforms each row with Bluestein's algorithm, overlap-adds
//! adjacent rows, and repacks the resulting stream into fixed-size output
//! chunks.
//!
//! # Definition
//!
//! Construction parameters:
//!
//! - `start_bin`: first selected bin, in the input's DC-centered bin order
//!   (bin `0` is the most negative frequency, bin `input_width / 2` is DC),
//! - `n_bins` (`N`): number of selected bins,
//! - `left_pad` (`L`) and `right_pad` (`R`): zeros placed before and after the
//!   selected bins,
//! - `output_chunk` (`M`): number of complex samples per output row.
//!
//! The synthesis transform length is `K = L + N + R` and must be even. For
//! each input row the processor:
//!
//! 1. builds a length-`K` spectrum with the selected bins at offset `L` and
//!    zeros elsewhere,
//! 2. undoes the DC-centered shift by rotating the array left by `K / 2`:
//!    `natural[i] = padded[(i + K / 2) mod K]`,
//! 3. computes the unnormalized inverse DFT of `natural` with an `f64`-planned
//!    Bluestein transform ([`crate::fft::BluesteinPlan`]); the forward STFT's
//!    `1 / chunk_size` scale is what makes this reconstruct windowed time
//!    samples,
//! 4. overlap-adds pairs of rows into one `K`-sample output chunk. The number
//!    of input rows must be even. The persistent state holds three logical
//!    half-chunks: the first half of the next output chunk (a sum of two
//!    windowed contributions) and the previous row's second half (the known
//!    contribution to the next chunk's second half). Stored as two
//!    `K / 2`-sample values `(s, d)`, this delays the stream by one half-chunk
//!    and makes each pair of rows produce exactly one `K`-sample chunk.
//!
//! After the rotation, the selected band starts at bin
//! `(L - K / 2) mod K`, so `L = R` centers it at DC, while `L - R` shifts its
//! center. Each pair of input rows yields `K` non-overlapping time samples.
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
//! An optional output frequency shift multiplies the emitted stream by
//! `exp(j * omega * n)`, where `omega` is a construction-time parameter in
//! radians per output sample and `n` counts output samples across calls. The
//! multiply is fused into the overlap-add kernel.
//!
//! The phase state is held on the CPU as an `f64` angle: each call uploads its
//! starting phasor (a few bytes) and, after recording, advances the angle by
//! `omega` times the number of samples produced, keeping it reduced modulo
//! `2*pi`. The kernel counts samples from zero within the call and evaluates
//! the ramp with a fixed-point cycle increment, so no `f32` phasor is
//! accumulated sample by sample. This avoids drift and has no total stream
//! length limit. Passing `omega = 0` compiles the shift out entirely.
//!
//! # Resampling
//!
//! An optional rate factor `rate` resamples the shifted output before it is
//! repacked. The stream is interpolated with a Catmull-Rom cubic at positions
//! `m * rate`, so `rate > 1` lowers the output rate and `rate < 1` raises it;
//! `rate = 1` compiles the resampler out entirely. The stage runs after the
//! overlap-add and the frequency shift.
//!
//! As with the shift, no `f32` position is accumulated: the CPU keeps the
//! `f64` position of the next output sample and the last three stream samples
//! in a small history buffer, and the kernel counts outputs from zero within
//! the call. Each position is evaluated as `phi + m * rate` in `f32`; chunks
//! are small enough for this to be accurate, and the spline is continuous
//! across index knots. This keeps the phase exact across calls and lets cubic
//! windows cross call boundaries.
//!
//! # Streaming state
//!
//! An instance tracks one stream and requires an even number of input rows per
//! call. It owns two persistent states:
//!
//! - `(s, d)`: the pending output half-chunk and the previous row's second
//!   half, each `K / 2` samples and stored contiguously in one `K`-sample
//!   buffer, and
//! - a remainder of fewer than `M` samples left over from the previous call's
//!   output repacking.
//!
//! For full-band input with `M = K`, the output is delayed by exactly one
//! chunk: the first output chunk is the STFT's implicit silence prefix and the
//! last input chunk is still pending. Call [`Channelizer::reset_state`] to
//! start a new stream.
//!
//! # Output
//!
//! The overlap-added stream is repacked into complete `M`-sample rows. Full
//! rows are written to the caller's output; the final partial row is kept in
//! the persistent remainder buffer and prepended to the next call's stream.
//! If the old remainder plus the new stream is shorter than one chunk, the
//! stream is appended in place after the old remainder; otherwise the old
//! remainder is copied into the first output row before the remainder buffer
//! is refilled. [`Channelizer::output_chunks`] and
//! [`Channelizer::output_size`] account for the remainder. The caller's output
//! buffer is assembled from the GPU stream with buffer-to-buffer copies, so it
//! needs [`COPY_DST`](wgpu::BufferUsages::COPY_DST); it is never bound to a
//! shader and does not need `STORAGE`. The two scratch buffers are shader-bound
//! and copied from, so each needs `STORAGE` and
//! [`COPY_SRC`](wgpu::BufferUsages::COPY_SRC).

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::fft::{BluesteinPlan, FftDirection};
use crate::kernels::CMUL_WGSL;
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// A channelizer processor.
///
/// Input rows hold complex `f32` spectra in DC-centered order (the layout
/// produced by [`Stft`](super::Stft)); output rows hold complex `f32` time
/// samples. See the [module documentation](self) for the transform and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct Channelizer {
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
    resample: Option<ResampleState>,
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
    layout: wgpu::BindGroupLayout,
    /// Overlap-add kernel with the phasor multiply fused in.
    pipeline: wgpu::ComputePipeline,
    /// Phase in radians of the next output sample, reduced to `[0, 2*pi)`.
    ///
    /// This is CPU `f64` state; each call uploads `exp(j * phase)` as its
    /// starting phasor and advances the phase by `omega * samples_produced`.
    phase: f64,
    /// Frequency shift in radians per output sample.
    omega: f64,
}

/// Fixed-point phase increment for the output frequency shift.
///
/// The phase after `n` samples is `2*pi * fract(cycles_per_sample * n)`. The
/// increment is split into an integer part `step / 2^32` and a small `residual`
/// so the GPU can evaluate the phase with a 32-bit wrapping multiply instead of
/// accumulating an `f32` phasor sample by sample.
#[derive(Debug, Clone, Copy)]
struct ShiftPhase {
    step: u32,
    residual: f32,
}

/// GPU and CPU state for the cubic resampler.
#[derive(Debug)]
struct ResampleState {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Ping-pong history of the last `RESAMPLE_HISTORY` stream samples.
    history: [wgpu::Buffer; 2],
    active: usize,
    /// Position of the next output, in input samples, relative to the next
    /// call's first new sample.
    phase: f64,
    /// Output period in input samples.
    rate: f64,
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

impl Channelizer {
    /// Build a channelizer.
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
                what: "channelizer transform length",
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
            "wgpu-sdr channelizer pre-chirp",
            bytemuck::cast_slice(plan.pre_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let post_chirp = shared::storage_buffer(
            device,
            "wgpu-sdr channelizer post-chirp",
            bytemuck::cast_slice(plan.post_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let kernel_fft = shared::storage_buffer(
            device,
            "wgpu-sdr channelizer kernel fft",
            bytemuck::cast_slice(plan.kernel_fft()),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddles = shared::storage_buffer(
            device,
            "wgpu-sdr channelizer twiddles",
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
                &format!("wgpu-sdr channelizer overlap {index}"),
                &vec![0u8; overlap_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        // The remainder is always shorter than one output chunk and is
        // assembled and consumed with buffer-to-buffer copies.
        let carry_bytes = u64::from(output_chunk.saturating_sub(1)).max(1) * COMPLEX_F32_BYTES;
        let remainder = shared::storage_buffer(
            device,
            "wgpu-sdr channelizer remainder",
            &vec![0u8; carry_bytes as usize],
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let prepare_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer prepare bind group layout",
            &[read, read, write],
        );
        let fft_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer fft bind group layout",
            &[read, write, read],
        );
        let multiply_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer multiply bind group layout",
            &[read, read, write],
        );
        let postprocess_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer postprocess bind group layout",
            &[read, read, write],
        );
        let overlap_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer overlap bind group layout",
            &[read, write, read, write],
        );

        let prepare_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer prepare pipeline layout",
            &prepare_layout,
        );
        let fft_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer fft pipeline layout",
            &fft_layout,
        );
        let multiply_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer multiply pipeline layout",
            &multiply_layout,
        );
        let postprocess_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer postprocess pipeline layout",
            &postprocess_layout,
        );
        let overlap_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer overlap pipeline layout",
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
            "wgpu-sdr channelizer prepare",
        );
        let multiply_pipeline = shared::create_pipeline(
            device,
            &multiply_pl,
            &shared::bluestein_multiply_shader(padded_fft_length, WORKGROUP_SIZE),
            "wgpu-sdr channelizer multiply",
        );
        let postprocess_pipeline = shared::create_pipeline(
            device,
            &postprocess_pl,
            &postprocess_shader(length, padded_fft_length),
            "wgpu-sdr channelizer postprocess",
        );
        let overlap_pipeline = shared::create_pipeline(
            device,
            &overlap_pl,
            &overlap_shader(length),
            "wgpu-sdr channelizer overlap",
        );
        // The frequency shift is fused into a second overlap-add variant and
        // compiled only when it is requested.
        let shift = if omega == 0.0 {
            None
        } else {
            let phase = shift_phase(omega);
            let layout = shared::create_bind_group_layout(
                device,
                "wgpu-sdr channelizer shifted overlap bind group layout",
                &[read, write, read, write, read],
            );
            let pipeline_layout = shared::create_pipeline_layout(
                device,
                "wgpu-sdr channelizer shifted overlap pipeline layout",
                &layout,
            );
            let pipeline = shared::create_pipeline(
                device,
                &pipeline_layout,
                &overlap_shader_shifted(length, phase.step, phase.residual),
                "wgpu-sdr channelizer shifted overlap",
            );
            Some(ShiftState {
                layout,
                pipeline,
                phase: 0.0,
                omega: f64::from(omega),
            })
        };
        // The cubic resampler is a separate pass after overlap-add unless the
        // rate is exactly one. When a frequency shift is present, it is folded
        // into this pass instead of the overlap kernel.
        let resample = if rate == 1.0 {
            None
        } else {
            shared::validate_rate(rate)?;
            let shift_split = shift_phase(omega);
            let history_bytes = u64::from(shared::RESAMPLE_HISTORY) * COMPLEX_F32_BYTES;
            let history = std::array::from_fn(|index| {
                shared::storage_buffer(
                    device,
                    &format!("wgpu-sdr channelizer resample history {index}"),
                    &vec![0u8; history_bytes as usize],
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                )
            });
            let layout = shared::create_bind_group_layout(
                device,
                "wgpu-sdr channelizer resample bind group layout",
                &[read, read, write, write, read],
            );
            let pipeline_layout = shared::create_pipeline_layout(
                device,
                "wgpu-sdr channelizer resample pipeline layout",
                &layout,
            );
            let pipeline = shared::create_pipeline(
                device,
                &pipeline_layout,
                &shared::resample_shader(
                    true,
                    omega != 0.0,
                    rate as f32,
                    shift_split.step,
                    shift_split.residual,
                    WORKGROUP_SIZE,
                ),
                "wgpu-sdr channelizer resample",
            );
            Some(ResampleState {
                layout,
                pipeline,
                history,
                active: 0,
                phase: 0.0,
                rate,
            })
        };
        let fft_stages = shared::build_plain_stage_pipelines(
            device,
            &fft_pl,
            plan.fft_plan(),
            padded_fft_length,
            "wgpu-sdr channelizer fft",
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
            Some(resample) => shared::resampled_count(length, resample.rate, resample.phase),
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
                shared::max_resampled_count(length, resample.rate).saturating_mul(COMPLEX_F32_BYTES)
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
    /// [`Channelizer::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.overlap[0], 0, None);
        encoder.clear_buffer(&self.overlap[1], 0, None);
        encoder.clear_buffer(&self.remainder, 0, None);
        if let Some(shift) = &mut self.shift {
            shift.phase = 0.0;
        }
        if let Some(resample) = &mut self.resample {
            encoder.clear_buffer(&resample.history[0], 0, None);
            encoder.clear_buffer(&resample.history[1], 0, None);
            resample.active = 0;
            resample.phase = 0.0;
        }
        self.overlap_active = 0;
        self.carry_len = 0;
    }

    /// Record the channelizer into `encoder`.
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

        // The starting phasor for this call comes from the CPU `f64` phase.
        // It is put in a tiny per-call buffer rather than a shared one so that
        // several encodes recorded into one submission each keep their own
        // value; a queue write to a shared buffer would be ordered ahead of
        // earlier recorded passes. When the resampler is present it carries the
        // phasor in its own parameter buffer instead.
        let start_phasor = self
            .shift
            .as_ref()
            .map(|shift| [shift.phase.cos() as f32, shift.phase.sin() as f32]);
        let shift_phasor = if self.resample.is_none() {
            start_phasor.map(|phasor| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("wgpu-sdr channelizer shift phasor"),
                    contents: bytemuck::cast_slice(&phasor),
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
        } else {
            None
        };
        let resample_params = self.resample.as_ref().map(|resample| {
            let params = shared::ResampleParams {
                phasor: start_phasor.unwrap_or([1.0, 0.0]),
                phi: resample.phase as f32,
                count: resample_count_u32,
                length: input_stream_len_u32,
                pad: 0,
            };
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("wgpu-sdr channelizer resample params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::STORAGE,
            })
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr channelizer"),
                timestamp_writes: None,
            });

            // Select bins, unshift, pre-chirp, and zero-pad into buffer 0.
            let prepare = self.bind_group(
                device,
                &self.prepare_layout,
                "wgpu-sdr channelizer prepare",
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
            self.dispatch_fft_chain(&mut pass, device, &scratch_bindings, 0, rows_u32);
            let multiplied = 1 - first_result;
            let multiply = self.bind_group(
                device,
                &self.multiply_layout,
                "wgpu-sdr channelizer multiply",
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
            self.dispatch_fft_chain(&mut pass, device, &scratch_bindings, multiplied, rows_u32);
            let postprocess = self.bind_group(
                device,
                &self.postprocess_layout,
                "wgpu-sdr channelizer postprocess",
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
            if let (Some(shift), Some(phasor)) = (&self.shift, &shift_phasor) {
                let overlap = self.bind_group(
                    device,
                    &shift.layout,
                    "wgpu-sdr channelizer shifted overlap",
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
                let overlap = self.bind_group(
                    device,
                    &self.overlap_layout,
                    "wgpu-sdr channelizer overlap",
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
                let bind = self.bind_group(
                    device,
                    &resample.layout,
                    "wgpu-sdr channelizer resample",
                    &[
                        wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                        resample.history[resample.active].as_entire_binding(),
                        resample.history[1 - resample.active].as_entire_binding(),
                        wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                        params.as_entire_binding(),
                    ],
                );
                pass.set_pipeline(&resample.pipeline);
                pass.set_bind_group(0, &bind, &[]);
                let workgroups = u64::from(resample_count_u32)
                    .div_ceil(u64::from(WORKGROUP_SIZE))
                    .max(1) as u32;
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        self.overlap_active = next_overlap;
        if let Some(resample) = &mut self.resample {
            // Position of the next output relative to the next call's stream.
            resample.phase += resample_count as f64 * resample.rate - input_stream_len as f64;
            resample.active = 1 - resample.active;
        }
        if let Some(shift) = &mut self.shift {
            shift.phase = (shift.phase + shift.omega * input_stream_len as f64)
                .rem_euclid(std::f64::consts::TAU);
        }

        // Repack the reduced stream into full M-sample output rows. When the
        // old remainder plus this call's stream is shorter than one chunk, the
        // old remainder stays in place and the stream is appended after it.
        // Otherwise the old remainder is copied into the first output row
        // before the remainder buffer is overwritten. With the resampler
        // present the stream is the contents of the other scratch buffer.
        let stream_source = if self.resample.is_some() {
            &scratch[0]
        } else {
            &scratch[1]
        };
        let stream_offset = stream_source.offset();
        let carried = u64::from(self.carry_len);
        let produced = resample_count;
        let total = carried + produced;
        let chunk = u64::from(self.output_chunk);
        let chunks = total / chunk;
        let split = chunks * chunk;
        let remainder_len = total - split;
        debug_assert_eq!(chunks, expected_chunks);

        if chunks == 0 {
            copy_bytes(
                encoder,
                stream_source.buffer(),
                stream_offset,
                &self.remainder,
                carried * COMPLEX_F32_BYTES,
                produced * COMPLEX_F32_BYTES,
            );
        } else {
            let output_buffer = output.buffer();
            let output_offset = output.offset();

            // The first chunk starts with the old remainder.
            copy_bytes(
                encoder,
                &self.remainder,
                0,
                output_buffer,
                output_offset,
                carried * COMPLEX_F32_BYTES,
            );

            // The rest of the full chunks come from the new stream.
            let stream_into_output = split - carried;
            copy_bytes(
                encoder,
                stream_source.buffer(),
                stream_offset,
                output_buffer,
                output_offset + carried * COMPLEX_F32_BYTES,
                stream_into_output * COMPLEX_F32_BYTES,
            );

            // The trailing partial chunk replaces the remainder. This copy is
            // ordered after the old remainder was read above.
            let stream_tail = produced - stream_into_output;
            copy_bytes(
                encoder,
                stream_source.buffer(),
                stream_offset + stream_into_output * COMPLEX_F32_BYTES,
                &self.remainder,
                0,
                stream_tail * COMPLEX_F32_BYTES,
            );
        }

        self.carry_len = remainder_len as u32;

        Ok(())
    }

    /// Dispatch every stage of the power-of-two FFT starting in `start`.
    fn dispatch_fft_chain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        buffers: &[wgpu::BufferBinding<'_>; 2],
        start: usize,
        rows: u32,
    ) {
        let mut source = start;
        for stage in &self.fft_stages {
            let destination = 1 - source;
            let bind_group = self.bind_group(
                device,
                &self.fft_layout,
                "wgpu-sdr channelizer fft",
                &[
                    wgpu::BindingResource::Buffer(buffers[source].clone()),
                    wgpu::BindingResource::Buffer(buffers[destination].clone()),
                    self.twiddles.as_entire_binding(),
                ],
            );
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, rows, 1);
            source = destination;
        }
    }

    fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        resources: &[wgpu::BindingResource<'_>],
    ) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = resources
            .iter()
            .enumerate()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: resource.clone(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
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

/// Copy `bytes` between buffers, skipping empty copies.
fn copy_bytes(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_offset: u64,
    destination: &wgpu::Buffer,
    destination_offset: u64,
    bytes: u64,
) {
    if bytes == 0 {
        return;
    }
    debug_assert_eq!(source_offset % 4, 0);
    debug_assert_eq!(destination_offset % 4, 0);
    debug_assert_eq!(bytes % 4, 0);
    encoder.copy_buffer_to_buffer(
        source,
        source_offset,
        destination,
        destination_offset,
        bytes,
    );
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

// e^(j * omega * m) for a within-call sample index `m`. The fixed-point
// increment is `STEP / 2^32 + RESIDUAL` cycles per sample; the wrapping
// multiply yields the fractional cycle count without accumulating rounding
// error.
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
                "channelizer shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "channelizer shader failed validation:\n{}\n--- source ---\n{source}",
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
