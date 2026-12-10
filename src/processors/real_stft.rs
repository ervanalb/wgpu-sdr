//! Real-input short-time Fourier transform processor.
//!
//! [`RealStft`] is the real-input counterpart of [`Stft`](super::Stft): it
//! takes a stream of real `f32` samples, applies the same 50%-overlap framing,
//! periodic Hann window, DC-centered bin layout, and `1 / chunk_size` scaling,
//! and emits complex `f32` spectra. Output shape and layout match
//! `Stft::<f32>` exactly for a real stream, so the two are interchangeable and
//! the result can feed [`Channelizer`](super::Channelizer) or
//! [`RealChannelizer`](super::RealChannelizer).
//!
//! # Real transform
//!
//! Each length-`N` real frame is transformed with a length-`N / 2` complex FFT:
//! even and odd windowed samples are packed into one complex sample
//! `x[2i] + i x[2i+1]`, transformed, and expanded by a post-processing pass
//! using the standard two-real-sequences decomposition. The conjugate-symmetric
//! second half of each spectrum is filled by symmetry, so the full `N`-bin
//! output is produced from half-length FFT work.
//!
//! `chunk_size` must be a power of two and at least 4.
//!
//! # Frames and streaming
//!
//! Framing and persistent overlap state are identical to [`Stft`](super::Stft):
//! for `N` input chunks the processor emits `2 * N` frames, the first frame is
//! prefixed by silence, and the second half of the last chunk is kept for the
//! next call. Call [`RealStft::reset_state`] to begin a new stream.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::fft::FftPlan;
use crate::kernels::render_real_stage;
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Bytes per real `f32` sample.
const F32_BYTES: u64 = 4;

/// A real-input short-time Fourier transform processor.
///
/// The input is real `f32`; the output is complex `f32`. See the
/// [module documentation](self) for the transform and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct RealStft {
    /// Full real frame length `N`.
    chunk_size: u32,
    /// Complex transform length `N / 2`.
    transform_size: u32,
    chunk_bytes: u64,
    window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    stage_layout: wgpu::BindGroupLayout,
    simple_layout: wgpu::BindGroupLayout,
    stages: Vec<RealStage>,
    postprocess_pipeline: wgpu::ComputePipeline,
    state_pipeline: wgpu::ComputePipeline,
    state_workgroups: u32,
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
}

#[derive(Debug)]
struct RealStage {
    pipeline: wgpu::ComputePipeline,
    workgroups: u32,
    /// Whether the final buffer of this stage is the scratch buffer rather than
    /// the caller's output.
    dest_is_scratch: bool,
}

/// Validate a requested real frame length.
fn checked_chunk_size(chunk_size: usize) -> Result<u32> {
    let value = u32::try_from(chunk_size).map_err(|_| Error::InvalidChunkSize {
        chunk_size,
        minimum: 4,
    })?;
    if value < 4 || !value.is_power_of_two() {
        return Err(Error::InvalidChunkSize {
            chunk_size,
            minimum: 4,
        });
    }
    Ok(value)
}

impl RealStft {
    /// Build a real STFT processor.
    ///
    /// `chunk_size` must be a power of two and at least 4.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        let chunk_size = checked_chunk_size(chunk_size)?;
        let transform_size = chunk_size / 2;
        let plan = FftPlan::new(transform_size)?;
        let limits = shared::device_limits(device, &plan, transform_size)?;

        let window = shared::hann_window(chunk_size);
        let window_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr real stft window",
            bytemuck::cast_slice(&window),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddle_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr real stft twiddles",
            bytemuck::cast_slice(plan.twiddles()),
            wgpu::BufferUsages::STORAGE,
        );
        // The overlap state is the second half of the previous chunk: N / 2
        // real samples.
        let state_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr real stft overlap state",
            &vec![0u8; transform_size as usize * F32_BYTES as usize],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let stage_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real stft bind group layout",
            &[read, write, read, read, write],
        );
        let simple_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr real stft simple bind group layout",
            &[read, write],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real stft pipeline layout",
            &stage_layout,
        );
        let simple_pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr real stft simple pipeline layout",
            &simple_layout,
        );

        let stage_count = plan.stages().len();
        let stages = plan
            .stages()
            .iter()
            .enumerate()
            .map(|(index, stage)| {
                let source =
                    render_real_stage(stage.radix, chunk_size, WORKGROUP_SIZE, stage.p, index == 0);
                RealStage {
                    pipeline: shared::create_pipeline(
                        device,
                        &pipeline_layout,
                        &source,
                        &format!("wgpu-sdr real stft stage {index}"),
                    ),
                    workgroups: stage.groups(transform_size).div_ceil(WORKGROUP_SIZE),
                    // The last stage must leave the packed half-spectrum in
                    // scratch, because the post-processing pass reads it from
                    // there and writes the full spectrum to the output.
                    dest_is_scratch: (stage_count - 1 - index) % 2 == 0,
                }
            })
            .collect();

        let state_workgroups = transform_size.div_ceil(WORKGROUP_SIZE);
        if state_workgroups > limits.max_frames {
            return Err(Error::ChunkTooLarge {
                chunk_size,
                workgroups: state_workgroups,
                workgroup_size: WORKGROUP_SIZE,
                maximum: limits.max_frames,
            });
        }

        let postprocess_pipeline = shared::create_pipeline(
            device,
            &simple_pipeline_layout,
            &postprocess_shader(chunk_size),
            "wgpu-sdr real stft postprocess",
        );
        let state_pipeline = shared::create_pipeline(
            device,
            &simple_pipeline_layout,
            &shared::real_state_shader(chunk_size, WORKGROUP_SIZE),
            "wgpu-sdr real stft state update",
        );

        Ok(Self {
            chunk_size,
            transform_size,
            chunk_bytes: u64::from(chunk_size) * F32_BYTES,
            window: window_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            stage_layout,
            simple_layout,
            stages,
            postprocess_pipeline,
            state_pipeline,
            state_workgroups,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Bytes consumed by one real input chunk.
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
    /// The scratch buffer holds each frame's packed half-spectrum (the result
    /// of the length-`N / 2` FFT). It is always required and is never read
    /// before being written, so it may be shared with other processors.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        input_chunks
            .saturating_mul(2)
            .saturating_mul(u64::from(self.transform_size))
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`RealStft::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the real STFT into `encoder`.
    ///
    /// `input` is a typed slice of real `f32` samples shaped
    /// `[chunks, chunk_size, 1]`. `output` is a typed slice of complex `f32`
    /// samples shaped `[2 * chunks, chunk_size, 1]`, with the same DC-centered
    /// layout and scaling as [`Stft`](super::Stft). `scratch` is a raw slice of
    /// at least [`Self::scratch_size`] bytes. All underlying buffers must be
    /// created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Only the region described by each typed slice's shape is used; the
    /// backing slices may be larger. The slices must not alias. Slice byte
    /// offsets must be aligned to the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within the
    /// device's maximum storage-buffer binding size.
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` chunks per call;
    /// split longer inputs into several calls. Nothing is submitted.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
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
        let stage_bytes = frames
            .checked_mul(u64::from(self.transform_size))
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "scratch byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, required_output)?;
        self.check_bindable("scratch", &scratch, stage_bytes)?;
        if scratch.size() < stage_bytes {
            return Err(Error::BufferSliceTooSmall {
                name: "scratch",
                required: stage_bytes,
                actual: scratch.size(),
            });
        }

        let max_index = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(2))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        // The real input is bound to the first stage; every later source and
        // every destination is a packed half-spectrum, using the stage's
        // `N = chunk_size / 2` frame stride.
        let stage_bind_groups = self.build_stage_bind_groups(
            device,
            &input,
            &output,
            &scratch,
            input_bytes,
            stage_bytes,
        );
        let postprocess = self.create_bind_group(
            device,
            "wgpu-sdr real stft postprocess",
            shared::bind_slice(&scratch, stage_bytes),
            wgpu::BindingResource::Buffer(shared::bind_slice(&output, required_output)),
        );
        let state_bind_group = self.create_bind_group(
            device,
            "wgpu-sdr real stft state",
            shared::bind_slice(&input, input_bytes),
            self.state.as_entire_binding(),
        );

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr real stft"),
                timestamp_writes: None,
            });
            for (stage, bind_group) in self.stages.iter().zip(&stage_bind_groups) {
                pass.set_pipeline(&stage.pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(stage.workgroups, frames as u32, 1);
            }

            // Expand each packed half-spectrum into the full N-bin, shifted,
            // scaled spectrum.
            pass.set_pipeline(&self.postprocess_pipeline);
            pass.set_bind_group(0, &postprocess, &[]);
            pass.dispatch_workgroups(
                self.transform_size.div_ceil(WORKGROUP_SIZE),
                frames as u32,
                1,
            );

            // Save the second half of the last chunk for the next call.
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }

        Ok(())
    }

    fn build_stage_bind_groups(
        &self,
        device: &wgpu::Device,
        input: &wgpu::BufferSlice<'_>,
        output: &wgpu::BufferSlice<'_>,
        scratch: &wgpu::BufferSlice<'_>,
        input_size: u64,
        stage_size: u64,
    ) -> Vec<wgpu::BindGroup> {
        let mut bind_groups = Vec::with_capacity(self.stages.len());
        let mut source = shared::bind_slice(input, input_size);
        for stage in &self.stages {
            let destination = if stage.dest_is_scratch {
                shared::bind_slice(scratch, stage_size)
            } else {
                shared::bind_slice(output, stage_size)
            };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("wgpu-sdr real stft bind group"),
                layout: &self.stage_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(source.clone()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(destination.clone()),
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
            });
            bind_groups.push(bind_group);
            source = destination;
        }
        bind_groups
    }

    fn create_bind_group(
        &self,
        device: &wgpu::Device,
        label: &str,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BindingResource<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.simple_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: destination,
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

/// WGSL that expands one packed half-spectrum into the full, DC-shifted,
/// `1 / N`-scaled spectrum.
fn postprocess_shader(chunk_size: u32) -> String {
    let half = chunk_size / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

const HALF: u32 = {half}u;
const FULL: u32 = {chunk_size}u;
const PI: f32 = 3.141592653589793;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let frame = gid.y;
    if (index >= HALF) {{ return; }}

    let base = frame * HALF;
    let zk = spectrum[base + index];
    let zm = spectrum[base + (HALF - index) % HALF];

    // Even/odd decomposition of one real length-FULL transform from the
    // length-HALF complex FFT of the packed samples.
    let even = 0.5 * vec2<f32>(zk.x + zm.x, zk.y - zm.y);
    let odd = 0.5 * vec2<f32>(zk.y + zm.y, -(zk.x - zm.x));

    let angle = -PI * f32(index) / f32(HALF);
    let twiddle = vec2<f32>(cos(angle), sin(angle));
    let value = even + cmul(twiddle, odd);

    let out_base = frame * FULL * 2u;
    let shifted = (index + HALF) % FULL;
    output[out_base + shifted * 2u] = value.x / f32(FULL);
    output[out_base + shifted * 2u + 1u] = value.y / f32(FULL);

    if (index == 0u) {{
        // Natural bin HALF (Nyquist) maps to shifted bin 0.
        let nyquist = even - odd;
        output[out_base] = nyquist.x / f32(FULL);
        output[out_base + 1u] = nyquist.y / f32(FULL);
    }} else {{
        // Natural bin FULL - index is the conjugate of bin index; it maps to
        // shifted bin HALF - index.
        let conj_shift = HALF - index;
        output[out_base + conj_shift * 2u] = value.x / f32(FULL);
        output[out_base + conj_shift * 2u + 1u] = -value.y / f32(FULL);
    }}
}}
"#,
        half = half,
        chunk_size = chunk_size,
        cmul = crate::kernels::CMUL_WGSL,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "real stft shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "real stft shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for frame in [4u32, 8, 16, 32, 64, 128, 1024] {
            validate(&postprocess_shader(frame));
            validate(&shared::real_state_shader(frame, WORKGROUP_SIZE));
        }
    }

    #[test]
    fn rejects_too_small_chunk_sizes() {
        assert!(matches!(
            checked_chunk_size(2),
            Err(Error::InvalidChunkSize { minimum: 4, .. })
        ));
        assert!(matches!(
            checked_chunk_size(3),
            Err(Error::InvalidChunkSize { minimum: 4, .. })
        ));
        assert_eq!(checked_chunk_size(4).unwrap(), 4);
        assert_eq!(checked_chunk_size(1024).unwrap(), 1024);
    }
}
