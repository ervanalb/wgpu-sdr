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
//! shader and does not need `STORAGE`. Scratch is shader-bound and copied from,
//! so it needs `STORAGE` and [`COPY_SRC`](wgpu::BufferUsages::COPY_SRC).

use std::cell::Cell;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::fft::{BluesteinPlan, FftDirection};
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
    start_bin: u32,
    n_bins: u32,
    left_pad: u32,
    right_pad: u32,
    /// First bin after the selected range (`start_bin + n_bins`).
    end_bin: u32,
    /// Synthesis transform length `L + N + R`.
    length: u32,
    half_length: u32,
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
    state_layout: wgpu::BindGroupLayout,

    prepare_pipeline: wgpu::ComputePipeline,
    multiply_pipeline: wgpu::ComputePipeline,
    postprocess_pipeline: wgpu::ComputePipeline,
    overlap_pipeline: wgpu::ComputePipeline,
    state_pipeline: wgpu::ComputePipeline,
    fft_stages: Vec<shared::StagePipeline>,

    /// One chunk of overlap state `(s, d)`, read by the first row pair and
    /// replaced by the state-update pass.
    overlap: wgpu::Buffer,
    /// Output remainder of fewer than `M` samples.
    remainder: wgpu::Buffer,
    carry_len: Cell<u32>,

    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
}

impl Channelizer {
    /// Build a channelizer.
    ///
    /// `start_bin` and `n_bins` select a contiguous, non-wrapping range of
    /// input bins in DC-centered order. `left_pad + n_bins + right_pad` is the
    /// synthesis transform length and must be even and at least 2.
    /// `output_chunk` must be non-zero.
    pub fn new(
        device: &wgpu::Device,
        start_bin: usize,
        n_bins: usize,
        left_pad: usize,
        right_pad: usize,
        output_chunk: usize,
    ) -> Result<Self> {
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
        let right_u32 = u32::try_from(right_pad).map_err(|_| Error::InvalidParameter {
            name: "right_pad",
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
        if length_usize < 2 || !length_usize.is_multiple_of(2) {
            return Err(Error::InvalidParameter {
                name: "left_pad + n_bins + right_pad",
                reason: "must be an even number of at least 2",
            });
        }

        let plan = BluesteinPlan::new(length_usize, FftDirection::Inverse)?;
        let length = plan.n();
        let half_length = length / 2;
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
        // first half followed by the previous row's second half.
        let overlap_bytes = u64::from(length) * COMPLEX_F32_BYTES;
        let overlap = shared::storage_buffer(
            device,
            "wgpu-sdr channelizer overlap state",
            &vec![0u8; overlap_bytes as usize],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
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
            &[write, write, read, read, write],
        );
        let multiply_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer multiply bind group layout",
            &[write, read, write],
        );
        let postprocess_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer postprocess bind group layout",
            &[write, read, write],
        );
        let overlap_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer overlap bind group layout",
            &[write, write, read],
        );
        let state_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr channelizer state bind group layout",
            &[read, write],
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
        let state_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr channelizer state pipeline layout",
            &state_layout,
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
            &multiply_shader(padded_fft_length),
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
        let state_pipeline = shared::create_pipeline(
            device,
            &state_pl,
            &state_shader(length, padded_fft_length),
            "wgpu-sdr channelizer state update",
        );
        let fft_stages = shared::build_plain_stage_pipelines(
            device,
            &fft_pl,
            plan.fft_plan(),
            padded_fft_length,
            "read_write",
            "wgpu-sdr channelizer fft",
        );

        Ok(Self {
            start_bin: start_bin_u32,
            n_bins: n_bins_u32,
            left_pad: left_u32,
            right_pad: right_u32,
            end_bin,
            length,
            half_length,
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
            state_layout,
            prepare_pipeline,
            multiply_pipeline,
            postprocess_pipeline,
            overlap_pipeline,
            state_pipeline,
            fft_stages,
            overlap,
            remainder,
            carry_len: Cell::new(0),
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Synthesis transform length `K = left_pad + n_bins + right_pad`.
    pub fn transform_length(&self) -> u32 {
        self.length
    }

    /// Power-of-two convolution length used internally by Bluestein's
    /// algorithm.
    pub fn padded_fft_length(&self) -> u32 {
        self.padded_fft_length
    }

    /// Selected bin range `[start_bin, end_bin)`.
    pub fn bin_range(&self) -> (u32, u32) {
        (self.start_bin, self.end_bin)
    }

    /// Number of selected bins `N`.
    pub fn selected_bins(&self) -> u32 {
        self.n_bins
    }

    /// Left and right zero padding `(L, R)`.
    pub fn padding(&self) -> (u32, u32) {
        (self.left_pad, self.right_pad)
    }

    /// Output row length `M`.
    pub fn output_chunk(&self) -> u32 {
        self.output_chunk
    }

    /// Number of full output rows produced by `input_rows` input rows.
    ///
    /// `input_rows` must be even. Every pair of rows produces one
    /// `transform_length()`-sample chunk, so `M == transform_length()` yields
    /// exactly `input_rows / 2` output rows. Accounts for the persistent
    /// remainder from earlier calls.
    pub fn output_chunks(&self, input_rows: u64) -> u64 {
        let produced = (input_rows / 2).saturating_mul(u64::from(self.length));
        let total = u64::from(self.carry_len.get()).saturating_add(produced);
        total / u64::from(self.output_chunk)
    }

    /// Bytes produced by `input_rows` input rows.
    pub fn output_size(&self, input_rows: u64) -> u64 {
        self.output_chunks(input_rows)
            .saturating_mul(u64::from(self.output_chunk))
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Scratch bytes required to process `input_rows` input rows.
    ///
    /// Scratch holds two Bluestein working buffers of
    /// [`padded_fft_length`](Self::padded_fft_length) complex samples per input
    /// row. It is zero for zero rows and may be shared with other processors.
    pub fn scratch_size(&self, input_rows: u64) -> u64 {
        if input_rows == 0 {
            return 0;
        }
        let region = input_rows
            .saturating_mul(u64::from(self.padded_fft_length))
            .saturating_mul(COMPLEX_F32_BYTES);
        region.saturating_add(align_up(region, self.buffer_alignment))
    }

    /// Zero the overlap and remainder state so the next call starts a new
    /// stream.
    ///
    /// Records clears into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Channelizer::encode`].
    pub fn reset_state(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.overlap, 0, None);
        encoder.clear_buffer(&self.remainder, 0, None);
        self.carry_len.set(0);
    }

    /// Record the channelizer into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` spectra shaped
    /// `[rows, width, 1]`, in DC-centered bin order. `width` must be at least
    /// `start_bin + n_bins`. `output` is a typed slice of complex `f32` time
    /// samples shaped `[output_chunks(rows), output_chunk, 1]`. `scratch` is a
    /// raw slice of at least [`Self::scratch_size`] bytes.
    ///
    /// The caller's buffers must not alias one another. Input needs
    /// [`STORAGE`](wgpu::BufferUsages::STORAGE); scratch needs `STORAGE` and
    /// [`COPY_SRC`](wgpu::BufferUsages::COPY_SRC); output needs
    /// [`COPY_DST`](wgpu::BufferUsages::COPY_DST) (it is never shader-bound).
    /// Slice byte offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment).
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` rows per call,
    /// and the number of rows must be even (the overlap-add consumes pairs).
    /// Nothing is submitted; the caller finishes and submits the encoder.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        scratch: wgpu::BufferSlice<'_>,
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
        let region_bytes = rows
            .checked_mul(u64::from(self.padded_fft_length))
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "scratch region byte length",
            })?;
        let stride = align_up(region_bytes, self.buffer_alignment);
        let required_scratch = stride
            .checked_add(region_bytes)
            .ok_or(Error::AddressOverflow {
                what: "scratch byte length",
            })?;
        let required_output = expected_chunks
            .checked_mul(u64::from(self.output_chunk))
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("scratch", &scratch, region_bytes)?;
        if !scratch
            .buffer()
            .usage()
            .contains(wgpu::BufferUsages::COPY_SRC)
        {
            return Err(Error::MissingBufferUsage {
                name: "scratch",
                required: wgpu::BufferUsages::COPY_SRC,
                actual: scratch.buffer().usage(),
            });
        }
        if scratch.size() < required_scratch {
            return Err(Error::BufferSliceTooSmall {
                name: "scratch",
                required: required_scratch,
                actual: scratch.size(),
            });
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

        let region0_slice = scratch.slice(0..region_bytes);
        let region1_slice = scratch.slice(stride..stride + region_bytes);
        let input_binding = shared::bind_slice(&input, input_bytes);
        let regions = [
            shared::bind_slice(&region0_slice, region_bytes),
            shared::bind_slice(&region1_slice, region_bytes),
        ];
        let rows_u32 = rows as u32;
        let pairs_u32 = pairs as u32;
        let widest = self.padded_fft_length.div_ceil(WORKGROUP_SIZE);

        let stream_region;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr channelizer"),
                timestamp_writes: None,
            });

            // Select bins, unshift, pre-chirp, and zero-pad.
            let prepare = self.bind_group(
                device,
                &self.prepare_layout,
                "wgpu-sdr channelizer prepare",
                &[
                    wgpu::BindingResource::Buffer(input_binding),
                    self.pre_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(regions[0].clone()),
                ],
            );
            pass.set_pipeline(&self.prepare_pipeline);
            pass.set_bind_group(0, &prepare, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // First power-of-two convolution FFT.
            let first = self.dispatch_fft_chain(&mut pass, device, &regions, 0, rows_u32);
            let multiplied = 1 - first;
            let multiply = self.bind_group(
                device,
                &self.multiply_layout,
                "wgpu-sdr channelizer multiply",
                &[
                    wgpu::BindingResource::Buffer(regions[first].clone()),
                    self.kernel_fft.as_entire_binding(),
                    wgpu::BindingResource::Buffer(regions[multiplied].clone()),
                ],
            );
            pass.set_pipeline(&self.multiply_pipeline);
            pass.set_bind_group(0, &multiply, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // Second FFT, then post-chirp and extract the K time samples.
            let second = self.dispatch_fft_chain(&mut pass, device, &regions, multiplied, rows_u32);
            let time_region = 1 - second;
            let postprocess = self.bind_group(
                device,
                &self.postprocess_layout,
                "wgpu-sdr channelizer postprocess",
                &[
                    wgpu::BindingResource::Buffer(regions[second].clone()),
                    self.post_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(regions[time_region].clone()),
                ],
            );
            pass.set_pipeline(&self.postprocess_pipeline);
            pass.set_bind_group(0, &postprocess, &[]);
            pass.dispatch_workgroups(self.length.div_ceil(WORKGROUP_SIZE), rows_u32, 1);

            // Pairwise 50% overlap-add. Each pair emits one K-sample chunk.
            stream_region = 1 - time_region;
            let overlap = self.bind_group(
                device,
                &self.overlap_layout,
                "wgpu-sdr channelizer overlap",
                &[
                    wgpu::BindingResource::Buffer(regions[time_region].clone()),
                    wgpu::BindingResource::Buffer(regions[stream_region].clone()),
                    self.overlap.as_entire_binding(),
                ],
            );
            pass.set_pipeline(&self.overlap_pipeline);
            pass.set_bind_group(0, &overlap, &[]);
            pass.dispatch_workgroups(self.half_length.div_ceil(WORKGROUP_SIZE), pairs_u32, 1);

            // Replace (s, d) with the last row pair's next state. This is a
            // separate dispatch so the first pair can read the old state while
            // the last pair provides the new one without a ping-pong buffer.
            let state = self.bind_group(
                device,
                &self.state_layout,
                "wgpu-sdr channelizer state",
                &[
                    wgpu::BindingResource::Buffer(regions[time_region].clone()),
                    self.overlap.as_entire_binding(),
                ],
            );
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state, &[]);
            pass.dispatch_workgroups(self.half_length.div_ceil(WORKGROUP_SIZE), 1, 1);
        }

        // Repack the reduced stream into full M-sample output rows. When the
        // old remainder plus this call's stream is shorter than one chunk, the
        // old remainder stays in place and the stream is appended after it.
        // Otherwise the old remainder is copied into the first output row
        // before the remainder buffer is overwritten.
        let stream_offset = scratch.offset() + if stream_region == 0 { 0 } else { stride };
        let carried = u64::from(self.carry_len.get());
        let produced = pairs.saturating_mul(u64::from(self.length));
        let total = carried + produced;
        let chunk = u64::from(self.output_chunk);
        let chunks = total / chunk;
        let split = chunks * chunk;
        let remainder_len = total - split;
        debug_assert_eq!(chunks, expected_chunks);

        if chunks == 0 {
            copy_bytes(
                encoder,
                scratch.buffer(),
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
                scratch.buffer(),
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
                scratch.buffer(),
                stream_offset + stream_into_output * COMPLEX_F32_BYTES,
                &self.remainder,
                0,
                stream_tail * COMPLEX_F32_BYTES,
            );
        }

        self.carry_len.set(remainder_len as u32);

        Ok(())
    }

    /// Dispatch every stage of the power-of-two FFT starting in `start` and
    /// return the region holding the result.
    fn dispatch_fft_chain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        regions: &[wgpu::BufferBinding<'_>; 2],
        start: usize,
        rows: u32,
    ) -> usize {
        let mut source = start;
        for stage in &self.fft_stages {
            let destination = 1 - source;
            let bind_group = self.bind_group(
                device,
                &self.fft_layout,
                "wgpu-sdr channelizer fft",
                &[
                    wgpu::BindingResource::Buffer(regions[source].clone()),
                    wgpu::BindingResource::Buffer(regions[destination].clone()),
                    self.twiddles.as_entire_binding(),
                    // The plain stage does not read these two, but its bind
                    // group layout still declares them.
                    self.pre_chirp.as_entire_binding(),
                    self.overlap.as_entire_binding(),
                ],
            );
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, rows, 1);
            source = destination;
        }
        source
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

/// Round `value` up to a multiple of `alignment`.
fn align_up(value: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    value.div_ceil(alignment).saturating_mul(alignment)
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
        let row_stride = arrayLength(&input) / groups.y;
        let bin = START + (padded_index - LEFT);
        value = input[row * row_stride + bin];
    }}
    let chirp = pre_chirp[index];
    prepared[out_base + index] = vec2<f32>(
        value.x * chirp.x - value.y * chirp.y,
        value.x * chirp.y + value.y * chirp.x,
    );
}}
"#,
        k = k,
        padded = padded,
        half = half,
        left = left,
        n_bins = n_bins,
        start = start,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the pointwise conjugate multiply in Bluestein's convolution.
fn multiply_shader(padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> kernel: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<f32>>;

const PADDED: u32 = {padded}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= PADDED) {{ return; }}

    let position = row * PADDED + index;
    let a = spectrum[position];
    let b = kernel[index];
    let real = a.x * b.x - a.y * b.y;
    let imaginary = a.x * b.y + a.y * b.x;
    result[position] = vec2<f32>(real, -imaginary);
}}
"#,
        padded = padded,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the post-chirp and extraction of the `K` time samples.
fn postprocess_shader(k: u32, padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> post_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec2<f32>>;

const K: u32 = {k}u;
const PADDED: u32 = {padded}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= K) {{ return; }}

    let value = spectrum[row * PADDED + index];
    let chirp = post_chirp[index];
    let real = value.x * chirp.x + value.y * chirp.y;
    let imaginary = value.x * chirp.y - value.y * chirp.x;
    output[row * K + index] = vec2<f32>(real, imaginary);
}}
"#,
        k = k,
        padded = padded,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the pairwise 50% overlap-add reduce.
///
/// Each workgroup row handles one pair of IFFT rows and emits one `K`-sample
/// chunk. `state` holds `(s, d)`: the pending output first half and the
/// previous row's second half, each `HALF` samples.
fn overlap_shader(k: u32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read_write> time: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> stream: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> state: array<vec2<f32>>;

const K: u32 = {k}u;
const HALF: u32 = {half}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let pair = gid.y;
    if (index >= HALF) {{ return; }}

    let row0 = pair * 2u;
    let row1 = row0 + 1u;
    let a0 = time[row0 * K + index];

    var pending: vec2<f32>;
    var overlap: vec2<f32>;
    if (pair == 0u) {{
        pending = state[index];
        overlap = state[HALF + index];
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
}}
"#,
        k = k,
        half = half,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL that replaces the overlap state `(s, d)` with the pending values from
/// the last two time rows.
///
/// The number of rows is recovered from the bound time region's length.
fn state_shader(k: u32, padded: u32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> time: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> state: array<vec2<f32>>;

const K: u32 = {k}u;
const HALF: u32 = {half}u;
const PADDED: u32 = {padded}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    if (index >= HALF) {{ return; }}

    let rows = arrayLength(&time) / PADDED;
    let last = rows - 1u;
    let before = last - 1u;
    state[index] = time[before * K + HALF + index] + time[last * K + index];
    state[HALF + index] = time[last * K + HALF + index];
}}
"#,
        k = k,
        half = half,
        padded = padded,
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
            validate(&multiply_shader(padded));
            validate(&postprocess_shader(k as u32, padded));
            validate(&overlap_shader(k as u32));
            validate(&state_shader(k as u32, padded));

            for stage in plan.fft_plan().stages() {
                validate(&shared::plain_stage_shader(padded, stage, "read_write"));
            }
        }
    }
}
