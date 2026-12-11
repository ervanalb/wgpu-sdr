//! Short-time Fourier transform processor.
//!
//! [`Stft`] turns a stream of complex samples into overlapping, windowed,
//! DC-centered spectra. It is generic over the input sample format: complex
//! `i8` samples (two bytes per sample, interleaved) are divided by 128 and
//! thus normalized to `[-1, 1)` while complex `f32` samples pass through
//! unchanged. Output is always complex `f32`.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{Stft, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // A 1024-point transform over complex f32 input.
//! let mut stft = Stft::<f32>::new(device, 1024)?;
//! let chunks = input.size() / stft.chunk_bytes();
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft output"),
//!     size: stft.output_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("stft scratch"),
//!     size: stft.scratch_size(chunks),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! stft.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
//!     scratch.slice(..),
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! # Frames
//!
//! The transform processes the input in contiguous *chunks* of `chunk_size`
//! samples. Chunks overlap by 50%, with the first frame implicitly prefixed by
//! silence. For `N` input chunks the processor emits exactly `2 * N` output
//! frames:
//!
//! ```text
//! input:    A B | C D
//! frames:  0 A | A B | B C | C D
//! ```
//!
//! (Here `A`, `B`, ... are half-chunks.) The second half of the last input
//! chunk is kept in a persistent state buffer, so a subsequent call on the
//! next part of the stream continues the overlap rather than restarting from
//! silence. Call [`Stft::reset_state`] to begin a new stream.
//!
//! A processor instance tracks exactly one stream. Interleaving calls for
//! independent streams on one instance would mix their overlap state, so use
//! one instance per stream.
//!
//! Every frame is multiplied by the periodic Hann window
//! `w[n] = 0.5 - 0.5 cos(2 pi n / chunk_size)`, transformed with the in-house
//! Stockham FFT (see [`crate::fft`]), shifted so that DC is in the center bin,
//! and scaled by `1 / chunk_size`.
//!
//! # Fusion
//!
//! The pipeline has no standalone windowing, shifting, or scaling passes. The
//! first FFT stage reads the input through a fused overlap-assembly and Hann
//! window function, and the last stage writes through a fused frequency-shift
//! and scale function. Intermediate stages simply ping-pong between the
//! caller's scratch and output buffers.
//!
//! # Output layout
//!
//! Output frames are packed back-to-back, each `chunk_size` complex `f32`
//! samples in interleaved `[re, im, ...]` order. Frame `f`, bin `k` therefore
//! lives at `(f * chunk_size + k) * 2` `f32`s into the output slice.
//!
//! # Buffer contract
//!
//! For `n` input chunks, with `sample_bytes` equal to `2` for `i8` input and
//! `8` for `f32` input:
//!
//! | buffer  | shape                   | bytes                                            |
//! |---------|-------------------------|--------------------------------------------------|
//! | input   | `[n, chunk_size, 1]`    | `n * chunk_size * sample_bytes`                  |
//! | output  | `[2 * n, chunk_size, 1]`| `2 * n * chunk_size * 8`                         |
//! | scratch | raw                     | [`Stft::scratch_size`]`(n)` (zero for sizes 2, 4)|
//!
//! All underlying buffers need [`STORAGE`](wgpu::BufferUsages::STORAGE)
//! usage. Only the region described by each typed slice's shape is used, so
//! backing buffers may be larger.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, InputKind, SHIFTED_STORE_DEFINITION, WORKGROUP_SIZE};

/// A complex short-time Fourier transform processor.
///
/// `T` is the input scalar type: `f32` or `i8`. Input buffers hold
/// [`Complex<T>`] samples; output buffers always hold `Complex<f32>`. Use
/// `Stft::<f32>::new` or `Stft::<i8>::new`.
///
/// See the [module documentation](self) for the transform's definition, an
/// example, and the buffer contract, and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct Stft<T> {
    chunk_size: u32,
    chunk_bytes: u64,
    window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    stages: Vec<StftStage>,
    state_pipeline: wgpu::ComputePipeline,
    /// Workgroups in the state-update dispatch (fixed by the chunk size).
    state_workgroups: u32,
    /// Required alignment of caller slice offsets for storage bindings.
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

#[derive(Debug)]
struct StftStage {
    pipeline: wgpu::ComputePipeline,
    workgroups: u32,
    dest_is_output: bool,
}

impl<T> Stft<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let (chunk_size, plan) = shared::plan(chunk_size)?;
        let limits = shared::device_limits(device, &plan, chunk_size)?;

        // A periodic Hann window is the natural choice for overlapping STFT
        // frames: w[n] = 0.5 - 0.5*cos(2*pi*n/N).
        let window = shared::hann_window(chunk_size);

        let window_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr stft window",
            bytemuck::cast_slice(&window),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddle_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr stft twiddles",
            bytemuck::cast_slice(plan.twiddles()),
            wgpu::BufferUsages::STORAGE,
        );
        let state_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr stft overlap state",
            &vec![0u8; chunk_size as usize * 4],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr stft bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr stft pipeline layout",
            &bind_group_layout,
        );

        let stage_count = plan.stages().len();
        let built = shared::build_stage_pipelines(
            device,
            &pipeline_layout,
            &plan,
            chunk_size,
            input,
            SHIFTED_STORE_DEFINITION,
            "store_shifted",
            "wgpu-sdr stft",
        );
        let stages = built
            .into_iter()
            .enumerate()
            .map(|(index, stage)| {
                // Alternate destinations so that the last stage always lands
                // in the caller's output buffer. The output buffer doubles as
                // inter-stage storage when there is an odd number of stages.
                StftStage {
                    pipeline: stage.pipeline,
                    workgroups: stage.workgroups,
                    dest_is_output: (stage_count - 1 - index) % 2 == 0,
                }
            })
            .collect();

        let state_source = shared::state_shader(chunk_size, WORKGROUP_SIZE, input);
        let state_pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &state_source,
            "wgpu-sdr stft state update",
        );

        Ok(Self {
            chunk_size,
            chunk_bytes: u64::from(chunk_size) * input.sample_bytes,
            window: window_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            bind_group_layout,
            stages,
            state_pipeline,
            state_workgroups: limits.state_workgroups,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
            _input: PhantomData,
        })
    }

    /// Bytes consumed by one input chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    /// Bytes produced by `input_chunks` chunks of input.
    pub fn output_size(&self, input_chunks: u64) -> u64 {
        input_chunks
            .saturating_mul(2)
            .saturating_mul(u64::from(self.chunk_size))
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Scratch bytes required to process `input_chunks` chunks of input.
    ///
    /// A single-stage plan (chunk sizes 2 and 4) needs no scratch and returns
    /// zero. Scratch is used only as inter-stage storage and never holds
    /// meaningful data after a run, so it may be shared with other processors.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        if self.stages.len() <= 1 {
            0
        } else {
            self.output_size(input_chunks)
        }
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Stft::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the STFT into `encoder`.
    ///
    /// `input` is a typed slice of complex samples in the processor's input
    /// format, shaped `[chunks, chunk_size, 1]`. `output` is a typed slice of
    /// complex `f32` samples, shaped `[2 * chunks, chunk_size, 1]` (see the
    /// [module documentation](self) for the frame layout). `scratch` is a raw
    /// slice and must be at least [`Self::scratch_size`] bytes when the plan
    /// has more than one stage. All underlying buffers must be created with
    /// [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Only the region described by each typed slice's shape is used; the
    /// backing slices may be larger. The slices must not alias one another;
    /// the transform is not in-place. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within
    /// the device's maximum storage-buffer binding size.
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` chunks (65535
    /// on baseline WebGPU), because the frame index is carried in the
    /// dispatch's `y` dimension; split longer inputs into several calls.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this processor was constructed with; it is
    /// used only to create the per-call bind groups and is not retained.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        let chunk_samples = u64::from(self.chunk_size);
        let input_shape = input.shape();
        if input_shape[1] != chunk_samples || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[chunks, chunk_size, 1]",
                actual: input_shape,
            });
        }

        let chunks = input_shape[0];
        if chunks == 0 {
            return Ok(());
        }

        let frames = chunks.checked_mul(2).ok_or(Error::AddressOverflow {
            what: "frame count",
        })?;
        if frames > u64::from(self.max_frames) {
            return Err(Error::TooManyFrames {
                frames,
                maximum: self.max_frames,
            });
        }

        let output_shape = output.shape();
        if output_shape != [frames, chunk_samples, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[2 * chunks, chunk_size, 1]",
                actual: output_shape,
            });
        }

        // The typed-slice invariant guarantees that the backing slices hold at
        // least these many bytes, so the shapes are the only length contract.
        let input_bytes = chunks
            .checked_mul(self.chunk_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let required_output = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;
        let use_scratch = self.stages.len() > 1;
        let required_scratch = self.scratch_size(chunks);

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, required_output)?;
        if use_scratch {
            self.check_bindable("scratch", &scratch, required_scratch)?;
            if scratch.size() < required_scratch {
                return Err(Error::BufferSliceTooSmall {
                    name: "scratch",
                    required: required_scratch,
                    actual: scratch.size(),
                });
            }
        }

        // Shader indices are relative to the bound slice, so the only 32-bit
        // limit is the total scalar count of the largest frame set.
        let max_index = frames
            .checked_mul(u64::from(self.chunk_size))
            .and_then(|count| count.checked_mul(2))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let bind_groups = self.build_bind_groups(
            device,
            &input,
            &output,
            &scratch,
            input_bytes,
            required_output,
        );
        let state_bind_group =
            self.build_state_bind_group(device, &input, &output, input_bytes, required_output);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr stft"),
                timestamp_writes: None,
            });
            for (stage, bind_group) in self.stages.iter().zip(&bind_groups) {
                pass.set_pipeline(&stage.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(stage.workgroups, frames as u32, 1);
            }

            // Save the second half of the last chunk for the next call.
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }

        Ok(())
    }

    fn build_bind_groups(
        &self,
        device: &wgpu::Device,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        scratch: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> Vec<wgpu::BindGroup> {
        let mut bind_groups = Vec::with_capacity(self.stages.len());
        let mut source = shared::bind_slice(input, input_size);
        for stage in &self.stages {
            let destination = if stage.dest_is_output {
                shared::bind_slice(output, dest_size)
            } else {
                shared::bind_slice(scratch, dest_size)
            };
            bind_groups.push(self.create_bind_group(device, source.clone(), destination.clone()));
            source = destination;
        }
        bind_groups
    }

    fn build_state_bind_group(
        &self,
        device: &wgpu::Device,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> wgpu::BindGroup {
        self.create_bind_group(
            device,
            shared::bind_slice(input, input_size),
            shared::bind_slice(output, dest_size),
        )
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr stft bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(destination),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.twiddles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
                },
            ],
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

impl Stft<f32> {
    /// Build an STFT processor for complex `f32` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::F32_INPUT)
    }
}

impl Stft<i8> {
    /// Build an STFT processor for complex `i8` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::I8_INPUT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "STFT shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "STFT shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    fn stft_stage(
        chunk: u32,
        index: usize,
        count: usize,
        stage: &crate::fft::FftStage,
        input: InputKind,
    ) -> String {
        shared::stage_shader(
            chunk,
            WORKGROUP_SIZE,
            index,
            count,
            stage,
            input,
            SHIFTED_STORE_DEFINITION,
            "store_shifted",
        )
    }

    #[test]
    fn every_generated_shader_validates() {
        for log2 in 1..=12u32 {
            let chunk = 1u32 << log2;
            let plan = FftPlan::new(chunk).unwrap();
            let count = plan.stages().len();

            for (index, stage) in plan.stages().iter().enumerate() {
                validate(&stft_stage(chunk, index, count, stage, shared::F32_INPUT));
                validate(&stft_stage(chunk, index, count, stage, shared::I8_INPUT));
            }
            validate(&shared::state_shader(
                chunk,
                WORKGROUP_SIZE,
                shared::F32_INPUT,
            ));
            validate(&shared::state_shader(
                chunk,
                WORKGROUP_SIZE,
                shared::I8_INPUT,
            ));
        }
    }

    #[test]
    fn fusions_are_attached_to_the_right_stages() {
        let chunk = 256;
        let plan = FftPlan::new(chunk).unwrap();
        let stages = plan.stages();
        assert!(stages.len() > 2, "test needs at least three stages");

        let first = stft_stage(chunk, 0, stages.len(), &stages[0], shared::F32_INPUT);
        assert!(first.contains("fn load_frame"));
        assert!(!first.contains("fn store_shifted"));

        let middle = stft_stage(chunk, 1, stages.len(), &stages[1], shared::F32_INPUT);
        assert!(!middle.contains("fn load_frame"));
        assert!(!middle.contains("fn store_shifted"));

        let last = stft_stage(
            chunk,
            stages.len() - 1,
            stages.len(),
            &stages[stages.len() - 1],
            shared::F32_INPUT,
        );
        assert!(!last.contains("fn load_frame"));
        assert!(last.contains("fn store_shifted"));
    }
}
