//! Real-output inverse STFT processor.
//!
//! [`RealIstft`] turns one-sided complex spectra (typically the output of
//! [`RealStft`](super::RealStft)) into real `f32` time samples: it selects a bin
//! range and overlap-adds adjacent rows.
//!
//! Bins are addressed in natural one-sided order (`0` is DC). The padding
//! describes the one-sided synthesis lattice: `S = left_pad + n_bins +
//! right_pad` is the number of non-redundant bins, and each pair of input rows
//! produces `2 * (S - 1)` real samples.
//!
//! # Complex-to-real transform
//!
//! The selected bins are copied into a length-`S` one-sided synthesis spectrum
//! at offset `left_pad`, zero elsewhere. That spectrum is extended to the full
//! conjugate-symmetric length-`K = 2 * (S - 1)` spectrum and inverse
//! transformed; the real part is the output. For a one-sided spectrum of a real
//! signal this is the exact real inverse transform.
//!
//! The transform is evaluated with a length-`S - 1` complex inverse FFT:
//! even/odd output samples are packed into one complex sequence, transformed,
//! and unpacked. `S` must be at least 3.
//!
//! # Resampling
//!
//! `rate` resamples the stream with a Catmull-Rom cubic at positions
//! `m * rate`: `rate > 1` lowers the output rate, `rate < 1` raises it, and
//! `rate = 1` compiles the stage out. It runs after the overlap-add. The CPU
//! retains the `f64` position of the next output and the previous three stream
//! samples; the kernel evaluates each position as `phi + m * rate` in `f32` and
//! counts outputs from zero each call.
//!
//! # Streaming state
//!
//! As with [`Istft`](super::Istft), an instance tracks one stream and requires
//! an even number of input rows per call. It owns the pending overlap
//! half-chunk, the previous row's second half, a real output remainder, and the
//! resampling position and history; [`RealIstft::reset_state`] starts a new
//! stream. Because the remainder and resampling phase change `output_chunks`,
//! query [`RealIstft::output_size`] immediately before `encode`.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::fft::{BluesteinPlan, FftDirection};
use crate::kernels::CMUL_WGSL;
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Bytes per real `f32` sample.
const F32_BYTES: u64 = 4;

/// A complex-to-real inverse STFT processor.
///
/// See the [module documentation](self) for the transform and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct RealIstft {
    /// First bin after the selected range (`start_bin + n_bins`).
    end_bin: u32,
    /// Time-domain samples produced per pair of input rows, `2 * (S - 1)`
    /// where `S` is the one-sided synthesis length.
    length: u32,
    /// Half the synthesis length, the complex inverse transform's size.
    half: u32,
    /// One-sided synthesis length `S = left_pad + n_bins + right_pad`.
    one_sided: u32,
    output_chunk: u32,
    /// Power-of-two convolution length used by Bluestein's algorithm.
    padded_fft_length: u32,

    pre_chirp: wgpu::Buffer,
    post_chirp: wgpu::Buffer,
    kernel_fft: wgpu::Buffer,
    twiddles: wgpu::Buffer,

    prepare_layout: wgpu::BindGroupLayout,
    pack_layout: wgpu::BindGroupLayout,
    fft_layout: wgpu::BindGroupLayout,
    multiply_layout: wgpu::BindGroupLayout,
    postprocess_layout: wgpu::BindGroupLayout,
    overlap_layout: wgpu::BindGroupLayout,

    prepare_pipeline: wgpu::ComputePipeline,
    pack_pipeline: wgpu::ComputePipeline,
    multiply_pipeline: wgpu::ComputePipeline,
    postprocess_pipeline: wgpu::ComputePipeline,
    overlap_pipeline: wgpu::ComputePipeline,
    fft_stages: Vec<shared::StagePipeline>,

    /// Ping-pong overlap state: the pending output first half followed by the
    /// previous row's second half, `length` real samples each pair.
    overlap: [wgpu::Buffer; 2],
    /// Index of the active buffer in the overlap-state ping-pong pair.
    overlap_active: usize,
    /// Optional cubic resampler; absent when `rate == 1`.
    resample: Option<shared::Resampler>,
    /// Output remainder of fewer than `output_chunk` real samples.
    remainder: wgpu::Buffer,
    /// Number of valid samples in `remainder`.
    carry_len: u32,

    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
}

impl RealIstft {
    /// Build a real inverse STFT processor.
    ///
    /// `start_bin` and `n_bins` select a contiguous, non-wrapping range of
    /// bins from the input's one-sided, natural-order spectrum (`0` is DC).
    /// `left_pad + n_bins + right_pad` is the one-sided synthesis length `S`
    /// and must be at least 3; each pair of input rows then yields `2 * (S -
    /// 1)` real samples. `output_chunk` must be non-zero.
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
        rate: f64,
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

        let one_sided_usize = left_pad
            .checked_add(n_bins)
            .and_then(|value| value.checked_add(right_pad))
            .ok_or(Error::AddressOverflow {
                what: "istft one-sided length",
            })?;
        if one_sided_usize < 3 {
            return Err(Error::InvalidParameter {
                name: "left_pad + n_bins + right_pad",
                reason: "must be at least 3",
            });
        }
        let half_usize = one_sided_usize - 1;

        // The real inverse uses a complex transform of half the time length.
        let plan = BluesteinPlan::new(half_usize, FftDirection::Inverse)?;
        let half = plan.n();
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
            "wgpu-sdr real istft pre-chirp",
            bytemuck::cast_slice(plan.pre_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let post_chirp = shared::storage_buffer(
            device,
            "wgpu-sdr real istft post-chirp",
            bytemuck::cast_slice(plan.post_chirp()),
            wgpu::BufferUsages::STORAGE,
        );
        let kernel_fft = shared::storage_buffer(
            device,
            "wgpu-sdr real istft kernel fft",
            bytemuck::cast_slice(plan.kernel_fft()),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddles = shared::storage_buffer(
            device,
            "wgpu-sdr real istft twiddles",
            bytemuck::cast_slice(plan.fft_plan().twiddles()),
            wgpu::BufferUsages::STORAGE,
        );

        let overlap_bytes = u64::from(half) * 2 * F32_BYTES;
        let overlap = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("wgpu-sdr real istft overlap {index}"),
                &vec![0u8; overlap_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let carry_bytes = u64::from(output_chunk.saturating_sub(1)).max(1) * F32_BYTES;
        let remainder = shared::storage_buffer(
            device,
            "wgpu-sdr real istft remainder",
            &vec![0u8; carry_bytes as usize],
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let prepare_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft prepare bind group layout",
            &[read, write],
        );
        let pack_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft pack bind group layout",
            &[read, read, write],
        );
        let fft_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft fft bind group layout",
            &[read, write, read],
        );
        let multiply_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft multiply bind group layout",
            &[read, read, write],
        );
        let postprocess_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft postprocess bind group layout",
            &[read, read, write],
        );
        let overlap_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real istft overlap bind group layout",
            &[read, write, read, write],
        );

        let prepare_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft prepare pipeline layout",
            &prepare_layout,
        );
        let pack_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft pack pipeline layout",
            &pack_layout,
        );
        let fft_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft fft pipeline layout",
            &fft_layout,
        );
        let multiply_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft multiply pipeline layout",
            &multiply_layout,
        );
        let postprocess_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft postprocess pipeline layout",
            &postprocess_layout,
        );
        let overlap_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real istft overlap pipeline layout",
            &overlap_layout,
        );

        let length = half * 2;
        let one_sided = half + 1;
        let prepare_pipeline = shared::create_pipeline(
            device,
            &prepare_pl,
            &prepare_shader(
                one_sided,
                padded_fft_length,
                left_u32,
                n_bins_u32,
                start_bin_u32,
            ),
            "wgpu-sdr real istft prepare",
        );
        let pack_pipeline = shared::create_pipeline(
            device,
            &pack_pl,
            &pack_shader(half, padded_fft_length),
            "wgpu-sdr real istft pack",
        );
        let multiply_pipeline = shared::create_pipeline(
            device,
            &multiply_pl,
            &shared::bluestein_multiply_shader(padded_fft_length, WORKGROUP_SIZE),
            "wgpu-sdr real istft multiply",
        );
        let postprocess_pipeline = shared::create_pipeline(
            device,
            &postprocess_pl,
            &postprocess_shader(length, half, padded_fft_length),
            "wgpu-sdr real istft postprocess",
        );
        let overlap_pipeline = shared::create_pipeline(
            device,
            &overlap_pl,
            &overlap_shader(length),
            "wgpu-sdr real istft overlap",
        );
        let resample = shared::Resampler::new(device, false, false, rate, 0, 0.0)?;
        let fft_stages = shared::build_plain_stage_pipelines(
            device,
            &fft_pl,
            plan.fft_plan(),
            padded_fft_length,
            "wgpu-sdr real istft fft",
        );

        Ok(Self {
            end_bin,
            length,
            half,
            one_sided,
            output_chunk,
            padded_fft_length,
            pre_chirp,
            post_chirp,
            kernel_fft,
            twiddles,
            prepare_layout,
            pack_layout,
            fft_layout,
            multiply_layout,
            postprocess_layout,
            overlap_layout,
            prepare_pipeline,
            pack_pipeline,
            multiply_pipeline,
            postprocess_pipeline,
            overlap_pipeline,
            fft_stages,
            overlap,
            overlap_active: 0,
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
            .saturating_mul(F32_BYTES)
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
                resample.max_resampled_len(length).saturating_mul(F32_BYTES)
            }
            None => 0,
        };
        fft_bytes.max(resampled_bytes)
    }

    /// Zero the overlap, remainder, and resampling state so the next call
    /// starts a new stream.
    ///
    /// Records clears into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`RealIstft::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.overlap[0], 0, None);
        encoder.clear_buffer(&self.overlap[1], 0, None);
        encoder.clear_buffer(&self.remainder, 0, None);
        if let Some(resample) = &mut self.resample {
            resample.reset(encoder);
        }
        self.overlap_active = 0;
        self.carry_len = 0;
    }

    /// Record the istft into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` spectra shaped
    /// `[rows, width, 1]`, in natural one-sided bin order (`0` is DC).
    /// `width` must be at least `start_bin + n_bins`. Missing bins above
    /// `width` are treated as zero. `output` is a typed slice of real `f32`
    /// samples shaped `[output_chunks(rows), output_chunk, 1]`. `scratch` holds
    /// two distinct raw slices, each at least [`Self::scratch_size`] bytes.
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
    /// and the number of rows must be even. Nothing is submitted.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, f32>,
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
                .checked_mul(F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "resampled byte length",
                })?;
        let scratch_bytes = fft_bytes.max(resampled_bytes);
        let required_output = expected_chunks
            .checked_mul(u64::from(self.output_chunk))
            .and_then(|count| count.checked_mul(F32_BYTES))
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

        let active_overlap = self.overlap_active;
        let next_overlap = 1 - active_overlap;

        // Per-call resampler parameters live in a tiny buffer created from CPU
        // state, keeping batched encodes independent.
        let resample_params = self.resample.as_ref().map(|resample| {
            resample.params_buffer(device, input_stream_len_u32, resample_count_u32, [1.0, 0.0])
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr real istft"),
                timestamp_writes: None,
            });

            // Select bins and zero-pad into scratch 0 as the one-sided
            // synthesis spectrum Y.
            let prepare = shared::create_bind_group(
                device,
                &self.prepare_layout,
                "wgpu-sdr real istft prepare",
                &[
                    wgpu::BindingResource::Buffer(input_binding),
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                ],
            );
            pass.set_pipeline(&self.prepare_pipeline);
            pass.set_bind_group(0, &prepare, &[]);
            pass.dispatch_workgroups(
                u64::from(self.one_sided).div_ceil(u64::from(WORKGROUP_SIZE)) as u32,
                rows_u32,
                1,
            );

            // Build the half-length complex inverse input G from the one-sided
            // spectrum and apply the Bluestein pre-chirp.
            let pack = shared::create_bind_group(
                device,
                &self.pack_layout,
                "wgpu-sdr real istft pack",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                    self.pre_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                ],
            );
            pass.set_pipeline(&self.pack_pipeline);
            pass.set_bind_group(0, &pack, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // Bluestein convolution of length K / 2, starting in scratch 1.
            shared::dispatch_fft_chain(
                &mut pass,
                device,
                &self.fft_layout,
                &self.twiddles,
                &self.fft_stages,
                &scratch_bindings,
                1,
                rows_u32,
            );
            let parity = self.fft_stages.len() % 2;
            let first_result = 1 ^ parity;
            let multiplied = 1 - first_result;
            let multiply = shared::create_bind_group(
                device,
                &self.multiply_layout,
                "wgpu-sdr real istft multiply",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[first_result].clone()),
                    self.kernel_fft.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[multiplied].clone()),
                ],
            );
            pass.set_pipeline(&self.multiply_pipeline);
            pass.set_bind_group(0, &multiply, &[]);
            pass.dispatch_workgroups(widest, rows_u32, 1);

            // Second FFT, ending in scratch 0.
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

            // Unpack the half-length inverse into K real time samples in
            // scratch 1.
            let postprocess = shared::create_bind_group(
                device,
                &self.postprocess_layout,
                "wgpu-sdr real istft postprocess",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                    self.post_chirp.as_entire_binding(),
                    wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                ],
            );
            pass.set_pipeline(&self.postprocess_pipeline);
            pass.set_bind_group(0, &postprocess, &[]);
            pass.dispatch_workgroups(
                u64::from(self.half).div_ceil(u64::from(WORKGROUP_SIZE)) as u32,
                rows_u32,
                1,
            );

            // Pairwise 50% overlap-add of the real time rows into the stream in
            // scratch 0. The last pair writes the next call's state.
            let overlap = shared::create_bind_group(
                device,
                &self.overlap_layout,
                "wgpu-sdr real istft overlap",
                &[
                    wgpu::BindingResource::Buffer(scratch_bindings[1].clone()),
                    wgpu::BindingResource::Buffer(scratch_bindings[0].clone()),
                    self.overlap[active_overlap].as_entire_binding(),
                    self.overlap[next_overlap].as_entire_binding(),
                ],
            );
            pass.set_pipeline(&self.overlap_pipeline);
            pass.set_bind_group(0, &overlap, &[]);
            pass.dispatch_workgroups(
                u64::from(self.half).div_ceil(u64::from(WORKGROUP_SIZE)) as u32,
                pairs_u32,
                1,
            );

            // Cubic-resample the stream into the other scratch buffer. At
            // least one workgroup runs even when no output sample fits, because
            // the tail is still saved for the next call.
            if let (Some(resample), Some(params)) = (&self.resample, &resample_params) {
                let bind = resample.bind_group(
                    device,
                    shared::bind_slice(&scratch[0], scratch_bytes),
                    shared::bind_slice(&scratch[1], scratch_bytes),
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

        // Repack the reduced real stream into full output rows. With the
        // resampler present the stream is in the other scratch buffer.
        let stream_source = if self.resample.is_some() {
            &scratch[1]
        } else {
            &scratch[0]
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
            F32_BYTES,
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

/// WGSL for bin selection and zero padding into the one-sided natural-order
/// synthesis spectrum `Y`.
fn prepare_shader(one_sided: u32, padded: u32, left: u32, n_bins: u32, start: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> prepared: array<vec2<f32>>;

const ONE_SIDED: u32 = {one_sided}u;
const PADDED: u32 = {padded}u;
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
    if (index >= ONE_SIDED) {{ return; }}

    // The input is already in natural one-sided order, so no shift is undone.
    var value = vec2<f32>(0.0, 0.0);
    if (index >= LEFT && index < LEFT + BIN_COUNT) {{
        let row_stride = arrayLength(&input) / groups.y;
        let bin = START + (index - LEFT);
        value = input[row * row_stride + bin];
    }}
    prepared[row * PADDED + index] = value;
}}
"#,
        one_sided = one_sided,
        padded = padded,
        left = left,
        n_bins = n_bins,
        start = start,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL that forms the half-length complex inverse input `G` from the
/// one-sided spectrum `Y`, then applies the Bluestein pre-chirp.
fn pack_shader(half: u32, padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> prepared: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> pre_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> work: array<vec2<f32>>;

const HALF: u32 = {half}u;
const PADDED: u32 = {padded}u;
const PI: f32 = 3.141592653589793;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= PADDED) {{ return; }}

    let out_base = row * PADDED;
    if (index >= HALF) {{
        work[out_base + index] = vec2<f32>(0.0, 0.0);
        return;
    }}

    let row_base = row * PADDED;
    var even: vec2<f32>;
    var odd: vec2<f32>;
    if (index == 0u) {{
        // DC and Nyquist are self-conjugate, so only their real parts
        // contribute to a real output.
        let y0 = prepared[row_base].x;
        let yh = prepared[row_base + HALF].x;
        even = vec2<f32>(y0 + yh, 0.0);
        odd = vec2<f32>(y0 - yh, 0.0);
    }} else {{
        // The Hermitian partner of bin index is bin HALF - index.
        let low = prepared[row_base + index];
        let partner = prepared[row_base + HALF - index];
        let conjugated = vec2<f32>(partner.x, -partner.y);
        even = low + conjugated;
        let angle = PI * f32(index) / f32(HALF);
        let twiddle = vec2<f32>(cos(angle), sin(angle));
        odd = cmul(low - conjugated, twiddle);
    }}

    // G = even + i * odd.
    let g = even + vec2<f32>(-odd.y, odd.x);
    work[out_base + index] = cmul(g, pre_chirp[index]);
}}
"#,
        half = half,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the post-chirp and unpacking of the half-length inverse into `K`
/// real time samples.
fn postprocess_shader(k: u32, half: u32, padded: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> post_chirp: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> time: array<f32>;

const K: u32 = {k}u;
const HALF: u32 = {half}u;
const PADDED: u32 = {padded}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= HALF) {{ return; }}

    let value = spectrum[row * PADDED + index];
    let sample = cmul(vec2<f32>(value.x, -value.y), post_chirp[index]);

    // The Bluestein inverse computes the packed even/odd sequence directly:
    // g[index] = time[2*index] + i * time[2*index + 1].
    let base = row * K + 2u * index;
    time[base] = sample.x;
    time[base + 1u] = sample.y;
}}
"#,
        k = k,
        half = half,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL for the pairwise 50% overlap-add of real time rows.
fn overlap_shader(k: u32) -> String {
    let half = k / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> time: array<f32>;
@group(0) @binding(1) var<storage, read_write> stream: array<f32>;
@group(0) @binding(2) var<storage, read> previous: array<f32>;
@group(0) @binding(3) var<storage, read_write> next: array<f32>;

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

    var pending: f32;
    var overlap: f32;
    if (pair == 0u) {{
        pending = previous[index];
        overlap = previous[HALF + index];
    }} else {{
        let earlier_row = row0 - 2u;
        let middle_row = row0 - 1u;
        pending = time[earlier_row * K + HALF + index] + time[middle_row * K + index];
        overlap = time[middle_row * K + HALF + index];
    }}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "real inverse STFT shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "real inverse STFT shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for one_sided in [3usize, 4, 6, 18, 51, 101, 257, 501] {
            let half = (one_sided - 1) as u32;
            let k = half * 2;
            let plan = BluesteinPlan::new(half as usize, FftDirection::Inverse).unwrap();
            let padded = plan.m();
            let left = half / 2;
            validate(&prepare_shader(one_sided as u32, padded, left, 1, 3));
            validate(&pack_shader(half, padded));
            validate(&postprocess_shader(k, half, padded));
            validate(&overlap_shader(k));
            validate(&shared::bluestein_multiply_shader(padded, WORKGROUP_SIZE));
            for rate in [0.5f64, 1.3, 2.5] {
                validate(&shared::resample_shader(
                    false,
                    false,
                    rate as f32,
                    0,
                    0.0,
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
