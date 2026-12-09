//! Short-time Fourier transform processor.
//!
//! [`Stft`] turns a stream of complex samples into overlapping, windowed,
//! DC-centered spectra. It is generic over the input sample format: complex
//! `i8` samples (two bytes per sample, interleaved) are divided by 128 and
//! thus normalized to `[-1, 1)` while complex `f32` samples pass through
//! unchanged. Output is always complex `f32`.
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

use std::marker::PhantomData;
use std::num::NonZeroU64;

use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::fft::{FftPlan, FftStage};
use crate::kernels::{
    IoFusion, PLAIN_LOAD, PLAIN_LOAD_FN, PLAIN_STORE, PLAIN_STORE_FN, SRC_TYPE_F32, SRC_TYPE_I8,
    StageOptions, StateUpdateOptions, render_stage, render_state_update,
};

/// Bytes per `f32` scalar.
const F32_BYTES: u64 = 4;

/// Bytes per complex `f32` sample.
const COMPLEX_F32_BYTES: u64 = 2 * F32_BYTES;

/// Default compute workgroup size.
const DEFAULT_WORKGROUP: u32 = 64;

/// Marker for processors whose input is complex `f32`.
///
/// Used as the type parameter of [`Stft`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ComplexF32;

/// Marker for processors whose input is complex `i8`.
///
/// The samples are interleaved signed bytes (`re`, `im`) normalized to
/// `[-1, 1)` by dividing by 128. Used as the type parameter of [`Stft`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ComplexI8;

mod sealed {
    pub trait Sealed {}
}

/// Input sample formats accepted by [`Stft`].
///
/// This trait is sealed: the processor is defined for complex `i8`
/// ([`ComplexI8`]) and complex `f32` ([`ComplexF32`]) only.
pub trait StftInput: sealed::Sealed {
    /// Bytes per complex sample in the input buffer.
    const SAMPLE_BYTES: u64;
    /// WGSL type of the shader's read-only input binding.
    const SRC_WGSL_TYPE: &'static str;
    /// WGSL function that reads one complex sample relative to the start of
    /// the bound source slice.
    #[doc(hidden)]
    const READER_WGSL: &'static str;
    /// WGSL expression for the number of complex samples in the bound source
    /// slice.
    #[doc(hidden)]
    const TOTAL_SAMPLES_WGSL: &'static str;
}

impl sealed::Sealed for ComplexF32 {}

impl StftInput for ComplexF32 {
    const SAMPLE_BYTES: u64 = COMPLEX_F32_BYTES;
    const SRC_WGSL_TYPE: &'static str = SRC_TYPE_F32;

    const READER_WGSL: &'static str = r#"
fn read_input_sample(sample: u32) -> vec2<f32> {
    let base = sample * 2u;
    return vec2<f32>(src[base], src[base + 1u]);
}
"#;

    const TOTAL_SAMPLES_WGSL: &'static str = "arrayLength(&src) / 2u";
}

impl sealed::Sealed for ComplexI8 {}

impl StftInput for ComplexI8 {
    const SAMPLE_BYTES: u64 = 2;
    const SRC_WGSL_TYPE: &'static str = SRC_TYPE_I8;

    const READER_WGSL: &'static str = r#"
fn read_input_byte(byte: u32) -> f32 {
    let word = src[byte >> 2u];
    let shift = (byte & 3u) * 8u;
    let raw = (word >> shift) & 0xffu;
    return f32(bitcast<i32>(raw << 24u) >> 24u) * (1.0 / 128.0);
}

fn read_input_sample(sample: u32) -> vec2<f32> {
    let byte = sample << 1u;
    return vec2<f32>(read_input_byte(byte), read_input_byte(byte + 1u));
}
"#;

    const TOTAL_SAMPLES_WGSL: &'static str = "arrayLength(&src) * 2u";
}

/// WGSL fragment that assembles one windowed sample of an output frame.
///
/// Indices are relative to the bound input slice. `state` holds the second
/// half of the previous call's last chunk; `window` holds the Hann window.
const STFT_LOAD_DEFINITION: &str = r#"
fn load_frame(frame: u32, index: u32) -> vec2<f32> {
    let half = N >> 1u;
    let chunk = frame >> 1u;
    var value: vec2<f32>;
    if ((frame & 1u) == 1u) {
        value = read_input_sample(chunk * N + index);
    } else if (index < half) {
        if (chunk == 0u) {
            value = state[index];
        } else {
            value = read_input_sample(chunk * N - half + index);
        }
    } else {
        value = read_input_sample(chunk * N + index - half);
    }
    return value * window[index];
}
"#;

/// WGSL fragment that writes one FFT output sample with the DC shift and the
/// `1 / N` scale fused into the store.
const STFT_STORE_DEFINITION: &str = r#"
fn store_shifted(frame: u32, index: u32, value: vec2<f32>) {
    let shifted = (index + (N >> 1u)) & (N - 1u);
    let base = frame * N * 2u + shifted * 2u;
    dst[base] = value.x / f32(N);
    dst[base + 1u] = value.y / f32(N);
}
"#;

/// Options for constructing an [`Stft`] processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StftOptions {
    /// Compute workgroup size in the `x` dimension.
    ///
    /// Only affects scheduling: shaders use no workgroup memory.
    pub workgroup_size: u32,
}

impl Default for StftOptions {
    fn default() -> Self {
        Self {
            workgroup_size: DEFAULT_WORKGROUP,
        }
    }
}

/// A complex short-time Fourier transform processor.
///
/// See the [module documentation](self) for the transform's definition and
/// the [processor conventions](crate::processors) for the shared API shape.
///
/// # Example
///
/// ```no_run
/// use wgpu_sdr::{ComplexI8, Stft};
///
/// # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
/// let stft = Stft::<ComplexI8>::new(device, 512)?;
/// let chunks = input.size() as usize / stft.chunk_bytes() as usize;
/// let output = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("stft output"),
///     size: stft.output_size(chunks as u64),
///     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
///     mapped_at_creation: false,
/// });
/// let scratch = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("stft scratch"),
///     size: stft.scratch_size(chunks as u64),
///     usage: wgpu::BufferUsages::STORAGE,
///     mapped_at_creation: false,
/// });
///
/// let mut encoder = device.create_command_encoder(&Default::default());
/// stft.encode(input.slice(..), output.slice(..), scratch.slice(..), &mut encoder)?;
/// queue.submit([encoder.finish()]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Stft<S: StftInput> {
    device: wgpu::Device,
    plan: FftPlan,
    chunk_size: u32,
    workgroup_size: u32,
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
    _input: PhantomData<S>,
}

/// A short-time Fourier transform over complex `i8` input.
pub type StftI8 = Stft<ComplexI8>;

/// A short-time Fourier transform over complex `f32` input.
pub type StftF32 = Stft<ComplexF32>;

#[derive(Debug)]
struct StftStage {
    pipeline: wgpu::ComputePipeline,
    workgroups: u32,
    dest_is_output: bool,
}

impl<S: StftInput> Stft<S> {
    /// The default workgroup size used by [`Stft::new`].
    pub const DEFAULT_WORKGROUP_SIZE: u32 = DEFAULT_WORKGROUP;

    /// Build an STFT processor with the default options.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::with_options(device, chunk_size, StftOptions::default())
    }

    /// Build an STFT processor with explicit options.
    pub fn with_options(
        device: &wgpu::Device,
        chunk_size: usize,
        options: StftOptions,
    ) -> Result<Self> {
        let chunk_size = u32::try_from(chunk_size).map_err(|_| Error::InvalidChunkSize {
            chunk_size,
            minimum: 2,
        })?;
        let plan = FftPlan::new(chunk_size)?;

        let limits = device.limits();
        let max_workgroup_size = limits
            .max_compute_invocations_per_workgroup
            .min(limits.max_compute_workgroup_size_x);
        if options.workgroup_size == 0 || options.workgroup_size > max_workgroup_size {
            return Err(Error::InvalidWorkgroupSize {
                workgroup_size: options.workgroup_size,
                maximum: max_workgroup_size,
            });
        }

        let widest_groups = plan
            .stages()
            .iter()
            .map(|stage| stage.groups(chunk_size))
            .max()
            .unwrap_or(0);
        let widest_workgroups = widest_groups.div_ceil(options.workgroup_size);
        if widest_workgroups > limits.max_compute_workgroups_per_dimension {
            return Err(Error::ChunkTooLarge {
                chunk_size,
                workgroups: widest_workgroups,
                workgroup_size: options.workgroup_size,
                maximum: limits.max_compute_workgroups_per_dimension,
            });
        }

        // A periodic Hann window is the natural choice for overlapping STFT
        // frames: w[n] = 0.5 - 0.5*cos(2*pi*n/N).
        let window: Vec<f32> = (0..chunk_size)
            .map(|n| {
                let phase = std::f64::consts::TAU * f64::from(n) / f64::from(chunk_size);
                (0.5 - 0.5 * phase.cos()) as f32
            })
            .collect();

        let window_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wgpu-sdr stft window"),
            contents: bytemuck::cast_slice(&window),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let twiddle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wgpu-sdr stft twiddles"),
            contents: bytemuck::cast_slice(plan.twiddles()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let state_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wgpu-sdr stft overlap state"),
            contents: &vec![0u8; chunk_size as usize * 4],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let bind_group_layout = create_bind_group_layout(device);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wgpu-sdr stft pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let stage_count = plan.stages().len();
        let mut stages = Vec::with_capacity(stage_count);
        for (index, stage) in plan.stages().iter().enumerate() {
            let source = stage_shader::<S>(
                chunk_size,
                options.workgroup_size,
                index,
                stage_count,
                stage,
            );
            let pipeline = create_pipeline(
                device,
                &pipeline_layout,
                &source,
                &format!("wgpu-sdr stft stage {index}"),
            );
            // Alternate destinations so that the last stage always lands in
            // the caller's output buffer. The output buffer doubles as
            // inter-stage storage when there is an odd number of stages.
            let dest_is_output = (stage_count - 1 - index) % 2 == 0;
            stages.push(StftStage {
                pipeline,
                workgroups: stage.groups(chunk_size).div_ceil(options.workgroup_size),
                dest_is_output,
            });
        }

        let state_source = state_shader::<S>(chunk_size, options.workgroup_size);
        let state_pipeline = create_pipeline(
            device,
            &pipeline_layout,
            &state_source,
            "wgpu-sdr stft state update",
        );

        Ok(Self {
            device: device.clone(),
            plan,
            chunk_size,
            workgroup_size: options.workgroup_size,
            window: window_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            bind_group_layout,
            stages,
            state_pipeline,
            state_workgroups: (chunk_size / 2).div_ceil(options.workgroup_size),
            buffer_alignment: u64::from(limits.min_storage_buffer_offset_alignment),
            max_frames: limits.max_compute_workgroups_per_dimension,
            max_binding_size: limits.max_storage_buffer_binding_size,
            _input: PhantomData,
        })
    }

    /// Transform length, in complex samples.
    pub fn chunk_size(&self) -> u32 {
        self.chunk_size
    }

    /// Configured compute workgroup size.
    pub fn workgroup_size(&self) -> u32 {
        self.workgroup_size
    }

    /// The FFT plan used by this processor.
    pub fn plan(&self) -> &FftPlan {
        &self.plan
    }

    /// Bytes consumed by one input chunk.
    pub fn chunk_bytes(&self) -> u64 {
        u64::from(self.chunk_size) * S::SAMPLE_BYTES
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

    /// The persistent Hann window buffer, for inspection or reuse.
    pub fn window(&self) -> &wgpu::Buffer {
        &self.window
    }

    /// The persistent FFT twiddle-factor buffer.
    pub fn twiddles(&self) -> &wgpu::Buffer {
        &self.twiddles
    }

    /// The persistent overlap-state buffer (the second half of the previous
    /// call's last chunk).
    pub fn state(&self) -> &wgpu::Buffer {
        &self.state
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`Stft::encode`].
    pub fn reset_state(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the STFT into `encoder`.
    ///
    /// `input` is read-only and must contain a whole number of chunks.
    /// `output` receives `2 * chunks` frames of complex `f32` (see the
    /// [module documentation](self) for the layout). `scratch` must be at
    /// least [`Self::scratch_size`] bytes when the plan has more than one
    /// stage. All three slices must describe buffers created with
    /// [`wgpu::BufferUsages::STORAGE`].
    ///
    /// The slices must not alias one another; the transform is not in-place.
    /// Slice byte offsets must be aligned to the device's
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
    pub fn encode(
        &self,
        input: wgpu::BufferSlice<'_>,
        output: wgpu::BufferSlice<'_>,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let chunk_bytes = self.chunk_bytes();
        let input_size = input.size();
        if input_size % chunk_bytes != 0 {
            return Err(Error::InputSizeNotMultiple {
                size: input_size,
                sample_bytes: S::SAMPLE_BYTES,
                chunk_bytes,
            });
        }

        let chunks = input_size / chunk_bytes;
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

        let required_output = self.output_size(chunks);
        let use_scratch = self.stages.len() > 1;
        let required_scratch = self.scratch_size(chunks);

        self.check_slice("input", &input, input_size)?;
        self.check_slice("output", &output, required_output)?;
        if use_scratch {
            self.check_slice("scratch", &scratch, required_scratch)?;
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

        let bind_groups =
            self.build_bind_groups(&input, &output, &scratch, input_size, required_output);
        let state_bind_group =
            self.build_state_bind_group(&input, &output, input_size, required_output);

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
        drop(pass);

        Ok(())
    }

    fn build_bind_groups(
        &self,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        scratch: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> Vec<wgpu::BindGroup> {
        let mut bind_groups = Vec::with_capacity(self.stages.len());
        let mut source = bind_slice(input, input_size);
        for stage in &self.stages {
            let destination = if stage.dest_is_output {
                bind_slice(output, dest_size)
            } else {
                bind_slice(scratch, dest_size)
            };
            bind_groups.push(self.create_bind_group(source.clone(), destination.clone()));
            source = destination;
        }
        bind_groups
    }

    fn build_state_bind_group(
        &self,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        input_size: u64,
        dest_size: u64,
    ) -> wgpu::BindGroup {
        self.create_bind_group(bind_slice(input, input_size), bind_slice(output, dest_size))
    }

    fn create_bind_group(
        &self,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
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

    fn check_slice(
        &self,
        name: &'static str,
        slice: &wgpu::BufferSlice<'_>,
        required: u64,
    ) -> Result<()> {
        if slice.offset() % self.buffer_alignment != 0 {
            return Err(Error::MisalignedBufferSlice {
                name,
                offset: slice.offset(),
                alignment: self.buffer_alignment,
            });
        }
        if slice.size() < required {
            return Err(Error::BufferSliceTooSmall {
                name,
                required,
                actual: slice.size(),
            });
        }
        let usage = slice.buffer().usage();
        if !usage.contains(wgpu::BufferUsages::STORAGE) {
            return Err(Error::MissingBufferUsage {
                name,
                required: wgpu::BufferUsages::STORAGE,
                actual: usage,
            });
        }
        if required > self.max_binding_size {
            return Err(Error::BufferTooLarge {
                name,
                size: required,
                maximum: self.max_binding_size,
            });
        }
        Ok(())
    }
}

/// Bind a caller slice's exact region, with an explicit length.
fn bind_slice<'a>(slice: &wgpu::BufferSlice<'a>, size: u64) -> wgpu::BufferBinding<'a> {
    wgpu::BufferBinding {
        buffer: slice.buffer(),
        offset: slice.offset(),
        size: NonZeroU64::new(size),
    }
}

/// Render the WGSL for one STFT stage.
///
/// The first stage fuses overlap assembly, input conversion, and the Hann
/// window into its loader. The last stage fuses the DC shift and `1/N` scale
/// into its store. Intermediate stages use plain buffered I/O.
fn stage_shader<S: StftInput>(
    chunk_size: u32,
    workgroup_size: u32,
    index: usize,
    stage_count: usize,
    stage: &FftStage,
) -> String {
    let first = index == 0;
    let last = index + 1 == stage_count;

    let mut definitions = String::new();
    let (load_fn, src_type) = if first {
        definitions.push_str(S::READER_WGSL);
        definitions.push('\n');
        definitions.push_str(STFT_LOAD_DEFINITION);
        ("load_frame", S::SRC_WGSL_TYPE)
    } else {
        definitions.push_str(PLAIN_LOAD);
        (PLAIN_LOAD_FN, SRC_TYPE_F32)
    };
    definitions.push('\n');

    let store_fn = if last {
        definitions.push_str(STFT_STORE_DEFINITION);
        "store_shifted"
    } else {
        definitions.push_str(PLAIN_STORE);
        PLAIN_STORE_FN
    };

    let fusion = IoFusion {
        definitions,
        load: load_fn.to_owned(),
        store: store_fn.to_owned(),
        prologue: String::new(),
        epilogue: String::new(),
    };
    render_stage(
        stage.radix,
        &StageOptions {
            chunk_size,
            workgroup_size,
            p: stage.p,
            src_type,
            fusion: &fusion,
        },
    )
}

/// Render the WGSL that persists the last half-chunk for the next call.
fn state_shader<S: StftInput>(chunk_size: u32, workgroup_size: u32) -> String {
    render_state_update(&StateUpdateOptions {
        chunk_size,
        workgroup_size,
        src_type: S::SRC_WGSL_TYPE,
        read_definition: S::READER_WGSL,
        read_fn: "read_input_sample",
        total_samples_expression: S::TOTAL_SAMPLES_WGSL,
        prologue: "",
        epilogue: "",
    })
}

fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("wgpu-sdr stft bind group layout"),
        entries: &[
            buffer(0, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer(1, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer(4, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    source: &str,
    label: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn every_generated_shader_validates() {
        for log2 in 1..=12u32 {
            let chunk = 1u32 << log2;
            let plan = FftPlan::new(chunk).unwrap();
            let count = plan.stages().len();

            for (index, stage) in plan.stages().iter().enumerate() {
                validate(&stage_shader::<ComplexF32>(chunk, 64, index, count, stage));
                validate(&stage_shader::<ComplexI8>(chunk, 64, index, count, stage));
            }
            validate(&state_shader::<ComplexF32>(chunk, 64));
            validate(&state_shader::<ComplexI8>(chunk, 64));
        }
    }

    #[test]
    fn fusions_are_attached_to_the_right_stages() {
        let chunk = 256;
        let plan = FftPlan::new(chunk).unwrap();
        let stages = plan.stages();
        assert!(stages.len() > 2, "test needs at least three stages");

        let first = stage_shader::<ComplexF32>(chunk, 64, 0, stages.len(), &stages[0]);
        assert!(first.contains("fn load_frame"));
        assert!(!first.contains("fn store_shifted"));

        let middle = stage_shader::<ComplexF32>(chunk, 64, 1, stages.len(), &stages[1]);
        assert!(!middle.contains("fn load_frame"));
        assert!(!middle.contains("fn store_shifted"));

        let last = stage_shader::<ComplexF32>(
            chunk,
            64,
            stages.len() - 1,
            stages.len(),
            &stages[stages.len() - 1],
        );
        assert!(!last.contains("fn load_frame"));
        assert!(last.contains("fn store_shifted"));
    }
}
