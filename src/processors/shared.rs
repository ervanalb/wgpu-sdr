//! Building blocks shared by the processors.
//!
//! These are plain functions and small value types, not a trait hierarchy:
//! each processor owns its own GPU resources and `encode` logic, but the
//! FFT-stage rendering, overlap-state plumbing, window construction, and
//! buffer validation are identical, so they live here once.

use std::num::NonZeroU64;

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::fft::{FftPlan, FftStage};
use crate::kernels::{
    CMUL_WGSL, IoFusion, PLAIN_LOAD, PLAIN_LOAD_FN, PLAIN_STORE, PLAIN_STORE_FN, SRC_TYPE_F32,
    SRC_TYPE_I8, StageOptions, StateUpdateOptions, render_plain_stage, render_stage,
    render_state_update,
};
use crate::slice::TypedElement;

/// Bytes per complex `f32` sample.
pub(crate) const COMPLEX_F32_BYTES: u64 = <Complex<f32> as TypedElement>::BYTE_SIZE;

/// Default compute workgroup size.
pub(crate) const WORKGROUP_SIZE: u32 = 64;

/// WGSL and layout details for one input sample format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InputKind {
    /// Bytes per complex sample.
    pub(crate) sample_bytes: u64,
    /// WGSL type of the read-only source binding.
    pub(crate) src_wgsl_type: &'static str,
    /// WGSL functions that read a complex sample.
    pub(crate) reader_wgsl: &'static str,
    /// WGSL expression for the number of complex samples in the binding.
    pub(crate) total_samples_wgsl: &'static str,
}

const F32_READER_WGSL: &str = r#"
fn read_input_sample(sample: u32) -> vec2<f32> {
    let base = sample * 2u;
    return vec2<f32>(src[base], src[base + 1u]);
}
"#;

const I8_READER_WGSL: &str = r#"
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

/// Complex `f32` input.
pub(crate) const F32_INPUT: InputKind = InputKind {
    sample_bytes: <Complex<f32> as TypedElement>::BYTE_SIZE,
    src_wgsl_type: SRC_TYPE_F32,
    reader_wgsl: F32_READER_WGSL,
    total_samples_wgsl: "arrayLength(&src) / 2u",
};

/// Complex `i8` input.
pub(crate) const I8_INPUT: InputKind = InputKind {
    sample_bytes: <Complex<i8> as TypedElement>::BYTE_SIZE,
    src_wgsl_type: SRC_TYPE_I8,
    reader_wgsl: I8_READER_WGSL,
    total_samples_wgsl: "arrayLength(&src) * 2u",
};

/// WGSL fragment that assembles one windowed sample of an output frame.
///
/// Indices are relative to the bound input slice. `state` holds the second
/// half of the previous call's last chunk; `window` holds the window that the
/// stage applies.
pub(crate) const FRAME_LOAD_DEFINITION: &str = r#"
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
pub(crate) const SHIFTED_STORE_DEFINITION: &str = r#"
fn store_shifted(frame: u32, index: u32, value: vec2<f32>) {
    let shifted = (index + (N >> 1u)) & (N - 1u);
    let base = frame * N * 2u + shifted * 2u;
    dst[base] = value.x / f32(N);
    dst[base + 1u] = value.y / f32(N);
}
"#;

/// Validate a requested chunk size and build its FFT plan.
pub(crate) fn plan(chunk_size: usize) -> Result<(u32, FftPlan)> {
    let chunk_size = u32::try_from(chunk_size).map_err(|_| Error::InvalidChunkSize {
        chunk_size,
        minimum: 2,
    })?;
    let plan = FftPlan::new(chunk_size)?;
    Ok((chunk_size, plan))
}

/// Device limits a processor needs at construction time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeviceLimits {
    /// Required alignment of caller slice offsets for storage bindings.
    pub(crate) buffer_alignment: u64,
    /// Largest number of frames a single dispatch may address.
    pub(crate) max_frames: u32,
    /// Largest storage-buffer binding the device accepts.
    pub(crate) max_binding_size: u64,
    /// Workgroups in the overlap-state update dispatch.
    pub(crate) state_workgroups: u32,
}

/// Check the device's dispatch limits and return the limits processors store.
pub(crate) fn device_limits(
    device: &wgpu::Device,
    plan: &FftPlan,
    chunk_size: u32,
) -> Result<DeviceLimits> {
    let limits = device.limits();
    let max_workgroup_size = limits
        .max_compute_invocations_per_workgroup
        .min(limits.max_compute_workgroup_size_x);
    if WORKGROUP_SIZE > max_workgroup_size {
        return Err(Error::InvalidWorkgroupSize {
            workgroup_size: WORKGROUP_SIZE,
            maximum: max_workgroup_size,
        });
    }

    let widest_groups = plan
        .stages()
        .iter()
        .map(|stage| stage.groups(chunk_size))
        .max()
        .unwrap_or(0);
    let widest_workgroups = widest_groups.div_ceil(WORKGROUP_SIZE);
    if widest_workgroups > limits.max_compute_workgroups_per_dimension {
        return Err(Error::ChunkTooLarge {
            chunk_size,
            workgroups: widest_workgroups,
            workgroup_size: WORKGROUP_SIZE,
            maximum: limits.max_compute_workgroups_per_dimension,
        });
    }

    Ok(DeviceLimits {
        buffer_alignment: u64::from(limits.min_storage_buffer_offset_alignment),
        max_frames: limits.max_compute_workgroups_per_dimension,
        max_binding_size: limits.max_storage_buffer_binding_size,
        state_workgroups: (chunk_size / 2).div_ceil(WORKGROUP_SIZE),
    })
}

/// The periodic Hann window `w[n] = 0.5 - 0.5 cos(2 pi n / N)`.
pub(crate) fn hann_window(chunk_size: u32) -> Vec<f32> {
    (0..chunk_size)
        .map(|n| {
            let phase = std::f64::consts::TAU * f64::from(n) / f64::from(chunk_size);
            (0.5 - 0.5 * phase.cos()) as f32
        })
        .collect()
}

/// Device limits needed by processors that do not plan an FFT.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelLimits {
    /// Required alignment of caller slice offsets for storage bindings.
    pub(crate) buffer_alignment: u64,
    /// Largest number of workgroups a single dispatch dimension accepts.
    pub(crate) max_workgroups: u32,
    /// Largest storage-buffer binding the device accepts.
    pub(crate) max_binding_size: u64,
}

/// Check the device's fixed workgroup size and return the limits a simple
/// (non-FFT) processor stores.
pub(crate) fn kernel_limits(device: &wgpu::Device) -> Result<KernelLimits> {
    let limits = device.limits();
    let max_workgroup_size = limits
        .max_compute_invocations_per_workgroup
        .min(limits.max_compute_workgroup_size_x);
    if WORKGROUP_SIZE > max_workgroup_size {
        return Err(Error::InvalidWorkgroupSize {
            workgroup_size: WORKGROUP_SIZE,
            maximum: max_workgroup_size,
        });
    }
    Ok(KernelLimits {
        buffer_alignment: u64::from(limits.min_storage_buffer_offset_alignment),
        max_workgroups: limits.max_compute_workgroups_per_dimension,
        max_binding_size: limits.max_storage_buffer_binding_size,
    })
}

/// Lay `workgroups` workgroups out across the `x` and `y` dispatch
/// dimensions.
///
/// Each dimension can address at most `maximum` workgroups, so large
/// dispatches are split into several `y` rows. The shaders linearize with
/// `workgroup_id.y * num_workgroups.x + workgroup_id.x`.
pub(crate) fn split_dispatch(workgroups: u64, maximum: u32) -> Result<(u32, u32)> {
    let maximum = u64::from(maximum);
    let x = workgroups.min(maximum).max(1);
    let y = workgroups.div_ceil(x);
    if y > maximum || x * y > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "dispatch size",
        });
    }
    Ok((x as u32, y as u32))
}

/// Number of input samples of history retained by the cubic resampler.
///
/// A cubic window at a position `t` reads samples `floor(t) - 1` through
/// `floor(t) + 2`. The first output after a call boundary can be as early as
/// `t = -2` relative to the new stream, so indices down to `-3` are needed.
const RESAMPLE_HISTORY: u32 = 3;

/// Per-call parameters for the cubic resampler.
///
/// The layout matches the WGSL `Params` struct in [`resample_shader`].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResampleParams {
    /// Starting phasor, `exp(j * phase)` of the frequency shift.
    pub(crate) phasor: [f32; 2],
    /// Position of the first output relative to the first new input sample.
    pub(crate) phi: f32,
    /// Number of output samples to produce.
    pub(crate) count: u32,
    /// Number of new input samples available this call.
    pub(crate) length: u32,
}

/// Validate a rate factor.
fn validate_rate(rate: f64) -> Result<()> {
    if !rate.is_finite() || rate <= 0.0 || rate >= f64::from(i32::MAX) {
        return Err(Error::InvalidParameter {
            name: "rate",
            reason: "must be finite, positive, and less than 2^31",
        });
    }
    Ok(())
}

/// Number of output samples produced from `length` new input samples.
///
/// `phase` is the position, in input samples, of the next output relative to
/// the first new input sample. Positions are emitted while `t < length - 2`, so
/// the four-point cubic window stays inside the available input.
fn resampled_count(length: u64, rate: f64, phase: f64) -> u64 {
    let limit = length as f64 - 2.0;
    if phase >= limit {
        0
    } else {
        ((limit - phase) / rate).ceil().max(0.0) as u64
    }
}

/// Conservative upper bound on [`resampled_count`] over all phases.
fn max_resampled_count(length: u64, rate: f64) -> u64 {
    if length == 0 {
        0
    } else {
        (length as f64 / rate).ceil().max(0.0) as u64
    }
}

/// Render the cubic resampler kernel.
///
/// The kernel samples `stream` at positions `phi + m * rate` for
/// `m < params.count`, using a Catmull-Rom cubic through four neighboring
/// samples. `history_previous` holds the last [`RESAMPLE_HISTORY`] samples of
/// earlier calls; `history_next` receives this call's tail.
///
/// When `complex` is true the samples are `vec2<f32>`; otherwise `f32`. When
/// `shifted` is true (complex only) each new stream sample is first multiplied
/// by `exp(j * omega * n)`, fusing the frequency shift into the resampler.
pub(crate) fn resample_shader(
    complex: bool,
    shifted: bool,
    rate: f32,
    shift_step: u32,
    shift_residual: f32,
    workgroup_size: u32,
) -> String {
    debug_assert!(!shifted || complex);
    let sample = if complex { "vec2<f32>" } else { "f32" };
    let (definitions, shift_tap) = if shifted {
        (
            format!(
                r#"{cmul}

fn ramp_phasor(m: u32) -> vec2<f32> {{
    let product = SHIFT_STEP * m;
    let cycles = fract(f32(product) * INV_2_32 + SHIFT_RESIDUAL * f32(m));
    let angle = TAU * cycles;
    return vec2<f32>(cos(angle), sin(angle));
}}"#,
                cmul = CMUL_WGSL,
            ),
            "return cmul(stream[g], cmul(vec2<f32>(params.phasor_re, params.phasor_im), ramp_phasor(g)));",
        )
    } else {
        (String::new(), "return stream[g];")
    };

    format!(
        r#"
struct Params {{
    phasor_re: f32,
    phasor_im: f32,
    phi: f32,
    count: u32,
    length: u32,
}};

@group(0) @binding(0) var<storage, read> stream: array<{sample}>;
@group(0) @binding(1) var<storage, read> history_previous: array<{sample}>;
@group(0) @binding(2) var<storage, read_write> history_next: array<{sample}>;
@group(0) @binding(3) var<storage, read_write> resampled: array<{sample}>;
@group(0) @binding(4) var<storage, read> params: Params;

const HISTORY: u32 = {history}u;
const RATE: f32 = {rate:?};
// Separate fixed-point increment for the optional frequency-shift ramp.
const SHIFT_STEP: u32 = {shift_step}u;
const SHIFT_RESIDUAL: f32 = {shift_residual:?};
const INV_2_32: f32 = 2.3283064365386963e-10;
const TAU: f32 = 6.2831855;

{definitions}

fn tap(q: u32) -> {sample} {{
    if (q < HISTORY) {{
        return history_previous[q];
    }}
    let g = q - HISTORY;
    {shift_tap}
}}

fn cubic(p0: {sample}, p1: {sample}, p2: {sample}, p3: {sample}, f: f32) -> {sample} {{
    let f2 = f * f;
    let f3 = f2 * f;
    return 0.5 * (2.0 * p1
        + (-p0 + p2) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3);
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let m = gid.x;

    if (m < params.count) {{
        // Position of this output in the stream.
        let position = params.phi + f32(m) * RATE;
        let floor_position = floor(position);
        let fraction = position - floor_position;
        var tap_index = i32(floor_position) + i32(HISTORY);
        tap_index = clamp(tap_index, 1, i32(params.length));
        let index = u32(tap_index);

        resampled[m] = cubic(
            tap(index - 1u),
            tap(index),
            tap(index + 1u),
            tap(index + 2u),
            fraction,
        );
    }}

    // Keep the tail for the next call's interpolation window.
    if (m == 0u) {{
        for (var k = 0u; k < HISTORY; k = k + 1u) {{
            let g = i32(params.length) - i32(HISTORY) + i32(k);
            if (g < 0) {{
                history_next[k] = history_previous[u32(i32(HISTORY) + g)];
            }} else {{
                history_next[k] = tap(u32(g) + HISTORY);
            }}
        }}
    }}
}}
"#,
        sample = sample,
        history = RESAMPLE_HISTORY,
        rate = rate,
        shift_step = shift_step,
        shift_residual = shift_residual,
        definitions = definitions,
        shift_tap = shift_tap,
        workgroup_size = workgroup_size,
    )
}

/// Create a bind group whose bindings are numbered `0..` from `resources`.
pub(crate) fn create_bind_group(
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

/// Copy `bytes` between buffers, skipping empty copies.
pub(crate) fn copy_bytes(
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

/// Repack a produced stream into fixed-size output rows.
///
/// The old remainder is prepended to the stream; full rows are written to the
/// output, and the trailing partial row replaces the remainder. Returns the new
/// remainder length in samples.
#[allow(clippy::too_many_arguments)]
pub(crate) fn repack_stream(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    source_offset: u64,
    element_bytes: u64,
    remainder: &wgpu::Buffer,
    output: &wgpu::Buffer,
    output_offset: u64,
    carried: u64,
    produced: u64,
    output_chunk: u64,
) -> u32 {
    let total = carried + produced;
    let split = (total / output_chunk) * output_chunk;
    let remainder_len = total - split;

    if split == 0 {
        copy_bytes(
            encoder,
            source,
            source_offset,
            remainder,
            carried * element_bytes,
            produced * element_bytes,
        );
    } else {
        copy_bytes(
            encoder,
            remainder,
            0,
            output,
            output_offset,
            carried * element_bytes,
        );
        let into_output = split - carried;
        copy_bytes(
            encoder,
            source,
            source_offset,
            output,
            output_offset + carried * element_bytes,
            into_output * element_bytes,
        );
        copy_bytes(
            encoder,
            source,
            source_offset + into_output * element_bytes,
            remainder,
            0,
            (produced - into_output) * element_bytes,
        );
    }

    remainder_len as u32
}

/// Dispatch every stage of a two-buffer FFT chain starting in `start`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_fft_chain(
    pass: &mut wgpu::ComputePass<'_>,
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    twiddles: &wgpu::Buffer,
    stages: &[StagePipeline],
    buffers: &[wgpu::BufferBinding<'_>; 2],
    start: usize,
    rows: u32,
) {
    let mut source = start;
    for stage in stages {
        let destination = 1 - source;
        let bind_group = create_bind_group(
            device,
            layout,
            "wgpu-sdr fft stage",
            &[
                wgpu::BindingResource::Buffer(buffers[source].clone()),
                wgpu::BindingResource::Buffer(buffers[destination].clone()),
                twiddles.as_entire_binding(),
            ],
        );
        pass.set_pipeline(&stage.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(stage.workgroups, rows, 1);
        source = destination;
    }
}

/// Cubic resampler shared by the inverse-STFT processors.
#[derive(Debug)]
pub(crate) struct Resampler {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Ping-pong history of the last [`RESAMPLE_HISTORY`] stream samples.
    history: [wgpu::Buffer; 2],
    active: usize,
    /// Position of the next output, in input samples, relative to the next
    /// call's first new sample.
    phase: f64,
    /// Output period in input samples.
    rate: f64,
}

impl Resampler {
    /// Build a resampler, or `None` when `rate == 1`.
    ///
    /// `complex` selects `vec2<f32>` samples; `shifted` compiles in the
    /// frequency-shift multiply.
    pub(crate) fn new(
        device: &wgpu::Device,
        complex: bool,
        shifted: bool,
        rate: f64,
        shift_step: u32,
        shift_residual: f32,
    ) -> Result<Option<Self>> {
        if rate == 1.0 {
            return Ok(None);
        }
        validate_rate(rate)?;

        let sample_bytes = if complex { COMPLEX_F32_BYTES } else { 4 };
        let history_bytes = u64::from(RESAMPLE_HISTORY) * sample_bytes;
        let history = std::array::from_fn(|index| {
            storage_buffer(
                device,
                &format!("wgpu-sdr resampler history {index}"),
                &vec![0u8; history_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = create_bind_group_layout(
            device,
            "wgpu-sdr resampler bind group layout",
            &[read, read, write, write, read],
        );
        let pipeline_layout =
            create_pipeline_layout(device, "wgpu-sdr resampler pipeline layout", &layout);
        let pipeline = create_pipeline(
            device,
            &pipeline_layout,
            &resample_shader(
                complex,
                shifted,
                rate as f32,
                shift_step,
                shift_residual,
                WORKGROUP_SIZE,
            ),
            "wgpu-sdr resampler",
        );

        Ok(Some(Self {
            layout,
            pipeline,
            history,
            active: 0,
            phase: 0.0,
            rate,
        }))
    }

    /// Output samples produced from `length` input samples at the current
    /// phase.
    pub(crate) fn resampled_len(&self, length: u64) -> u64 {
        resampled_count(length, self.rate, self.phase)
    }

    /// Conservative upper bound on [`Self::resampled_len`].
    pub(crate) fn max_resampled_len(&self, length: u64) -> u64 {
        max_resampled_count(length, self.rate)
    }

    /// Build this call's parameter buffer.
    pub(crate) fn params_buffer(
        &self,
        device: &wgpu::Device,
        length: u32,
        count: u32,
        phasor: [f32; 2],
    ) -> wgpu::Buffer {
        let params = ResampleParams {
            phasor,
            phi: self.phase as f32,
            count,
            length,
        };
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wgpu-sdr resampler params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    /// Bind the resampler's inputs for one call.
    pub(crate) fn bind_group(
        &self,
        device: &wgpu::Device,
        stream: wgpu::BufferBinding<'_>,
        resampled: wgpu::BufferBinding<'_>,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        create_bind_group(
            device,
            &self.layout,
            "wgpu-sdr resampler",
            &[
                wgpu::BindingResource::Buffer(stream),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                wgpu::BindingResource::Buffer(resampled),
                params.as_entire_binding(),
            ],
        )
    }

    /// Workgroups needed for `count` outputs; at least one, so the history is
    /// always saved.
    pub(crate) fn workgroups(count: u32) -> u32 {
        u64::from(count).div_ceil(u64::from(WORKGROUP_SIZE)).max(1) as u32
    }

    /// Advance the phase past `count` outputs and swap the history buffers.
    pub(crate) fn advance(&mut self, count: u64, length: u64) {
        self.phase += count as f64 * self.rate - length as f64;
        self.active = 1 - self.active;
    }

    /// Reset the phase and history.
    pub(crate) fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history[0], 0, None);
        encoder.clear_buffer(&self.history[1], 0, None);
        self.active = 0;
        self.phase = 0.0;
    }

    /// The shared compute pipeline.
    pub(crate) fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }
}

/// Create a buffer initialized from raw bytes.
pub(crate) fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage,
    })
}

/// Create a bind-group layout whose bindings are numbered `0..` with the given
/// storage-buffer types.
pub(crate) fn create_bind_group_layout(
    device: &wgpu::Device,
    label: &str,
    bindings: &[wgpu::BufferBindingType],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
        .iter()
        .enumerate()
        .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: *ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// Create a pipeline layout with a single bind group.
pub(crate) fn create_pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    })
}

/// Compile one WGSL compute pipeline.
pub(crate) fn create_pipeline(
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

/// Bind a caller slice's exact region, with an explicit length.
pub(crate) fn bind_slice<'a>(slice: &wgpu::BufferSlice<'a>, size: u64) -> wgpu::BufferBinding<'a> {
    wgpu::BufferBinding {
        buffer: slice.buffer(),
        offset: slice.offset(),
        size: NonZeroU64::new(size),
    }
}

/// Validate a slice's alignment, usage, and binding size.
pub(crate) fn check_bindable(
    name: &'static str,
    slice: &wgpu::BufferSlice<'_>,
    bound_size: u64,
    buffer_alignment: u64,
    max_binding_size: u64,
) -> Result<()> {
    if slice.offset() % buffer_alignment != 0 {
        return Err(Error::MisalignedBufferSlice {
            name,
            offset: slice.offset(),
            alignment: buffer_alignment,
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
    if bound_size > max_binding_size {
        return Err(Error::BufferTooLarge {
            name,
            size: bound_size,
            maximum: max_binding_size,
        });
    }
    Ok(())
}

/// One compiled FFT stage and its dispatch geometry.
#[derive(Debug, Clone)]
pub(crate) struct StagePipeline {
    /// Compiled compute pipeline.
    pub(crate) pipeline: wgpu::ComputePipeline,
    /// Workgroups in the `x` dimension.
    pub(crate) workgroups: u32,
}

/// Render the WGSL for one FFT stage.
///
/// The first stage fuses overlap assembly, input conversion, and windowing
/// into its loader; the last stage uses `store_definition` / `store_function`
/// as its store, and intermediate stages use plain buffered I/O.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_shader(
    chunk_size: u32,
    workgroup_size: u32,
    index: usize,
    stage_count: usize,
    stage: &FftStage,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
) -> String {
    let first = index == 0;
    let last = index + 1 == stage_count;

    let mut definitions = String::new();
    let (load_fn, src_type) = if first {
        definitions.push_str(input.reader_wgsl);
        definitions.push('\n');
        definitions.push_str(FRAME_LOAD_DEFINITION);
        ("load_frame", input.src_wgsl_type)
    } else {
        definitions.push_str(PLAIN_LOAD);
        (PLAIN_LOAD_FN, SRC_TYPE_F32)
    };
    definitions.push('\n');

    let store_fn = if last {
        definitions.push_str(store_definition);
        store_function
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

/// Compile one stage of an FFT plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    chunk_size: u32,
    index: usize,
    stage_count: usize,
    stage: &FftStage,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
    label: &str,
) -> StagePipeline {
    let source = stage_shader(
        chunk_size,
        WORKGROUP_SIZE,
        index,
        stage_count,
        stage,
        input,
        store_definition,
        store_function,
    );
    StagePipeline {
        pipeline: create_pipeline(device, layout, &source, &format!("{label} stage {index}")),
        workgroups: stage.groups(chunk_size).div_ceil(WORKGROUP_SIZE),
    }
}

/// Compile every stage of an FFT plan with the given last-stage store.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    plan: &FftPlan,
    chunk_size: u32,
    input: InputKind,
    store_definition: &str,
    store_function: &str,
    label: &str,
) -> Vec<StagePipeline> {
    let stage_count = plan.stages().len();
    plan.stages()
        .iter()
        .enumerate()
        .map(|(index, stage)| {
            build_stage_pipeline(
                device,
                layout,
                chunk_size,
                index,
                stage_count,
                stage,
                input,
                store_definition,
                store_function,
                label,
            )
        })
        .collect()
}

/// Compile plain buffered FFT stages for a plan.
///
/// The input is expected to be laid out as contiguous `chunk_size`-sample
/// frames, with the frame index in `gid.y`.
pub(crate) fn build_plain_stage_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    plan: &FftPlan,
    chunk_size: u32,
    label: &str,
) -> Vec<StagePipeline> {
    plan.stages()
        .iter()
        .enumerate()
        .map(|(index, stage)| StagePipeline {
            pipeline: create_pipeline(
                device,
                layout,
                &render_plain_stage(stage.radix, chunk_size, WORKGROUP_SIZE, stage.p),
                &format!("{label} stage {index}"),
            ),
            workgroups: stage.groups(chunk_size).div_ceil(WORKGROUP_SIZE),
        })
        .collect()
}

/// WGSL for the pointwise conjugate multiply of a Bluestein convolution.
///
/// Bindings are `[spectrum, kernel, result]`, all complex `vec2<f32>` arrays;
/// the kernel is shared by [`super::Istft`] and [`super::RealIstft`].
pub(crate) fn bluestein_multiply_shader(padded: u32, workgroup_size: u32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> spectrum: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> kernel: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<f32>>;

const PADDED: u32 = {padded}u;

{cmul}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let index = gid.x;
    let row = gid.y;
    if (index >= PADDED) {{ return; }}

    let position = row * PADDED + index;
    let product = cmul(spectrum[position], kernel[index]);
    result[position] = vec2<f32>(product.x, -product.y);
}}
"#,
        padded = padded,
        cmul = CMUL_WGSL,
        workgroup_size = workgroup_size,
    )
}

/// Render the kernel that copies the second half of the last real input chunk
/// into the real overlap-state buffer.
///
/// The source binding is the caller's real input slice and the state binding is
/// the processor's persistent buffer. `frame_size` is the full real frame
/// length, so the half-chunk is `frame_size / 2` samples.
pub(crate) fn real_state_shader(frame_size: u32, workgroup_size: u32) -> String {
    let half = frame_size / 2;
    format!(
        r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;

const HALF: u32 = {half}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let total = arrayLength(&src);
    if (total < HALF) {{ return; }}
    let start = total - HALF;
    let index = gid.x;
    if (index >= HALF) {{ return; }}
    state[index] = src[start + index];
}}
"#,
        half = half,
        workgroup_size = workgroup_size,
    )
}

/// Render the kernel that copies the second half-chunk for the complex STFT.
pub(crate) fn state_shader(chunk_size: u32, workgroup_size: u32, input: InputKind) -> String {
    render_state_update(&StateUpdateOptions {
        chunk_size,
        workgroup_size,
        src_type: input.src_wgsl_type,
        read_definition: input.reader_wgsl,
        read_fn: "read_input_sample",
        total_samples_expression: input.total_samples_wgsl,
        prologue: "",
        epilogue: "",
    })
}
