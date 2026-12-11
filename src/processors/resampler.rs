//! Cubic resampler processors.
//!
//! [`Resampler`] and [`RealResampler`] resample a stream of complex or real
//! `f32` samples at an arbitrary period. Each output sample is a Catmull-Rom
//! cubic interpolation at position `m * rate`, where `rate` is fixed at
//! construction: `rate > 1` lowers the sample rate and `rate < 1` raises it.
//!
//! # Example
//!
//! ```rust,no_run
//! use wgpu_sdr::{Resampler, TypedBufferSlice};
//!
//! # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
//! // 48 kHz -> 44.1 kHz: one output per 48_000 / 44_100 input samples.
//! let mut resampler = Resampler::new(device, 48_000.0 / 44_100.0)?;
//! let input_samples = input.size() / 8; // complex f32
//!
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("resampled"),
//!     size: resampler.output_size(input_samples),
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! resampler.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [input_samples, 1, 1])?,
//!     TypedBufferSlice::new(
//!         output.slice(..),
//!         [resampler.output_len(input_samples), 1, 1],
//!     )?,
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! `RealResampler` is the same processor for real `f32` samples.
//!
//! # Streaming
//!
//! Input may have any three-dimensional shape and is processed as raveled data.
//! Output is a flat one-sided stream shaped `[output_len, 1, 1]`, where
//! [`Resampler::output_len`] gives the number of samples the next call
//! produces. Query it immediately before `encode`.
//!
//! The processor retains the `f64` position of the next output and the previous
//! three input samples. Outputs whose cubic window would extend past the
//! available input are withheld until the next call supplies the missing
//! samples. [`Resampler::flush`] emits those remaining outputs, treating the
//! stream as zero-padded after its end, and finalizes the stream;
//! [`Resampler::reset_state`] starts a new one.
//!
//! `rate` must be finite and positive.
//!
//! # Buffer contract
//!
//! Input and output must not alias, and both need
//! [`STORAGE`](wgpu::BufferUsages::STORAGE) usage.
//!
//! | call        | input shape       | output shape                        |
//! |-------------|-------------------|-------------------------------------|
//! | `encode`    | any               | `[output_len(n), 1, 1]`             |
//! | `flush`     | —                 | `[flush_len(), 1, 1]`               |
//!
//! Input is processed as raveled data, so its shape is only a length contract;
//! `n` is the number of elements (complex for [`Resampler`], real for
//! [`RealResampler`]). Query `output_len`/`flush_len` immediately before the
//! call that consumes them.

use num_complex::Complex;
use wgpu::util::DeviceExt;

use crate::error::{Error, Result};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Number of input samples of history retained for interpolation.
///
/// A cubic window at a position `t` reads samples `floor(t) - 1` through
/// `floor(t) + 2`. The first output after a call boundary can be as early as
/// `t = -2` relative to the new stream, so indices down to `-3` are needed.
const HISTORY: u32 = 3;

/// Zero samples appended after the stream by [`Resampler::flush`].
const FLUSH_ZEROS: u32 = 2;

/// Per-call parameters for the resampler kernel.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Position of the first output relative to the first new input sample.
    phi: f32,
    /// Number of output samples to produce.
    count: u32,
    /// Number of new input samples available.
    length: u32,
}

/// Shared GPU and CPU state behind [`Resampler`] and [`RealResampler`].
#[derive(Debug)]
struct Core {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    /// Ping-pong history of the last [`HISTORY`] stream samples.
    history: [wgpu::Buffer; 2],
    active: usize,
    /// Zero samples used as the input during [`Core::flush_len`] output.
    zeros: wgpu::Buffer,
    /// One-sample destination used when a call produces no output.
    dummy: wgpu::Buffer,
    /// Position of the next output, in input samples, relative to the next
    /// call's first new sample.
    phase: f64,
    /// Output period in input samples.
    rate: f64,
    /// Whether the stream has been flushed.
    finished: bool,
}

impl Core {
    fn new(device: &wgpu::Device, complex: bool, rate: f64) -> Result<Self> {
        if !rate.is_finite() || rate <= 0.0 || rate >= f64::from(i32::MAX) {
            return Err(Error::InvalidParameter {
                name: "rate",
                reason: "must be finite, positive, and less than 2^31",
            });
        }

        let sample_bytes = if complex { COMPLEX_F32_BYTES } else { 4 };
        let history_bytes = u64::from(HISTORY) * sample_bytes;
        let history = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("wgpu-sdr resampler history {index}"),
                &vec![0u8; history_bytes as usize],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });
        let zeros = shared::storage_buffer(
            device,
            "wgpu-sdr resampler zeros",
            &vec![0u8; u64::from(FLUSH_ZEROS) as usize * sample_bytes as usize],
            wgpu::BufferUsages::STORAGE,
        );
        let dummy = shared::storage_buffer(
            device,
            "wgpu-sdr resampler dummy",
            &vec![0u8; sample_bytes as usize],
            wgpu::BufferUsages::STORAGE,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr resampler bind group layout",
            &[read, read, write, write, read],
        );
        let pipeline_layout =
            shared::create_pipeline_layout(device, "wgpu-sdr resampler pipeline layout", &layout);
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &resample_shader(complex, rate as f32),
            "wgpu-sdr resampler",
        );

        Ok(Self {
            layout,
            pipeline,
            history,
            active: 0,
            zeros,
            dummy,
            phase: 0.0,
            rate,
            finished: false,
        })
    }

    /// Outputs produced from `length` new input samples at the current phase.
    fn output_len(&self, length: u64) -> u64 {
        if self.finished {
            return 0;
        }
        let limit = length as f64 - 2.0;
        if self.phase >= limit {
            0
        } else {
            ((limit - self.phase) / self.rate).ceil().max(0.0) as u64
        }
    }

    /// Outputs withheld at the end of the stream.
    fn flush_len(&self) -> u64 {
        if self.finished || self.phase >= 0.0 {
            0
        } else {
            ((-self.phase) / self.rate).ceil().max(0.0) as u64
        }
    }

    fn params_buffer(&self, device: &wgpu::Device, length: u32, count: u32) -> wgpu::Buffer {
        let params = Params {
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

    fn bind_group(
        &self,
        device: &wgpu::Device,
        stream: wgpu::BufferBinding<'_>,
        resampled: wgpu::BindingResource<'_>,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        shared::create_bind_group(
            device,
            &self.layout,
            "wgpu-sdr resampler",
            &[
                wgpu::BindingResource::Buffer(stream),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                resampled,
                params.as_entire_binding(),
            ],
        )
    }

    fn flush_bind_group(
        &self,
        device: &wgpu::Device,
        resampled: wgpu::BindingResource<'_>,
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        shared::create_bind_group(
            device,
            &self.layout,
            "wgpu-sdr resampler flush",
            &[
                self.zeros.as_entire_binding(),
                self.history[self.active].as_entire_binding(),
                self.history[1 - self.active].as_entire_binding(),
                resampled,
                params.as_entire_binding(),
            ],
        )
    }

    fn advance(&mut self, count: u64, length: u64) {
        self.phase += count as f64 * self.rate - length as f64;
        self.active = 1 - self.active;
    }

    fn reset(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.history[0], 0, None);
        encoder.clear_buffer(&self.history[1], 0, None);
        self.active = 0;
        self.phase = 0.0;
        self.finished = false;
    }
}

/// A streaming cubic resampler for complex `f32` samples.
///
/// See the [module documentation](self) for the resampling definition and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct Resampler {
    core: Core,
    limits: shared::KernelLimits,
}

impl Resampler {
    /// Build a complex resampler with output period `rate` input samples.
    pub fn new(device: &wgpu::Device, rate: f64) -> Result<Self> {
        Ok(Self {
            core: Core::new(device, true, rate)?,
            limits: shared::kernel_limits(device)?,
        })
    }

    /// Number of output samples produced by an input of `input_elements`
    /// complex samples.
    pub fn output_len(&self, input_elements: u64) -> u64 {
        self.core.output_len(input_elements)
    }

    /// Bytes produced by an input of `input_elements` complex samples.
    pub fn output_size(&self, input_elements: u64) -> u64 {
        self.output_len(input_elements)
            .saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Number of samples emitted by [`flush`](Self::flush).
    pub fn flush_len(&self) -> u64 {
        self.core.flush_len()
    }

    /// Bytes emitted by [`flush`](Self::flush).
    pub fn flush_size(&self) -> u64 {
        self.flush_len().saturating_mul(COMPLEX_F32_BYTES)
    }

    /// Reset the position and history so the next call starts a new stream.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.core.reset(encoder);
    }

    /// Record a resampling call into `encoder`.
    ///
    /// `input` holds complex `f32` samples of any shape, processed in raveled
    /// order. `output` must be shaped `[output_len(input_elements), 1, 1]`.
    /// Nothing is submitted. Input and output must not alias.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        encode_impl(&mut self.core, &self.limits, device, input, output, encoder)
    }

    /// Emit the withheld end-of-stream outputs and finalize the stream.
    ///
    /// `output` must be shaped `[flush_len(), 1, 1]`. The stream is treated as
    /// zero-padded after its last sample. No further input is accepted until
    /// [`reset_state`](Self::reset_state).
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        output: TypedBufferSlice<'_, Complex<f32>>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        flush_impl(&mut self.core, &self.limits, device, output, encoder)
    }
}

/// A streaming cubic resampler for real `f32` samples.
///
/// See the [module documentation](self) for the resampling definition and the
/// [processor conventions](crate::processors) for the shared API shape.
#[derive(Debug)]
pub struct RealResampler {
    core: Core,
    limits: shared::KernelLimits,
}

impl RealResampler {
    /// Build a real resampler with output period `rate` input samples.
    pub fn new(device: &wgpu::Device, rate: f64) -> Result<Self> {
        Ok(Self {
            core: Core::new(device, false, rate)?,
            limits: shared::kernel_limits(device)?,
        })
    }

    /// Number of output samples produced by `input_elements` real samples.
    pub fn output_len(&self, input_elements: u64) -> u64 {
        self.core.output_len(input_elements)
    }

    /// Bytes produced by `input_elements` real samples.
    pub fn output_size(&self, input_elements: u64) -> u64 {
        self.output_len(input_elements)
            .saturating_mul(core::mem::size_of::<f32>() as u64)
    }

    /// Number of samples emitted by [`flush`](Self::flush).
    pub fn flush_len(&self) -> u64 {
        self.core.flush_len()
    }

    /// Bytes emitted by [`flush`](Self::flush).
    pub fn flush_size(&self) -> u64 {
        self.flush_len()
            .saturating_mul(core::mem::size_of::<f32>() as u64)
    }

    /// Reset the position and history so the next call starts a new stream.
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.core.reset(encoder);
    }

    /// Record a resampling call into `encoder`.
    ///
    /// `input` holds real `f32` samples of any shape, processed in raveled
    /// order. `output` must be shaped `[output_len(input_elements), 1, 1]`.
    /// Nothing is submitted. Input and output must not alias.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, f32>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        encode_impl(&mut self.core, &self.limits, device, input, output, encoder)
    }

    /// Emit the withheld end-of-stream outputs and finalize the stream.
    ///
    /// `output` must be shaped `[flush_len(), 1, 1]`. The stream is treated as
    /// zero-padded after its last sample. No further input is accepted until
    /// [`reset_state`](Self::reset_state).
    pub fn flush(
        &mut self,
        device: &wgpu::Device,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        flush_impl(&mut self.core, &self.limits, device, output, encoder)
    }
}

fn encode_impl<T: TypedElement>(
    core: &mut Core,
    limits: &shared::KernelLimits,
    device: &wgpu::Device,
    input: TypedBufferSlice<'_, T>,
    output: TypedBufferSlice<'_, T>,
    encoder: &mut wgpu::CommandEncoder,
) -> Result<()> {
    if core.finished {
        return Err(Error::StreamFinished);
    }
    let elements = shape_product(input.shape())?;
    if elements == 0 {
        return Ok(());
    }
    if elements > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "input element count",
        });
    }
    let count = core.output_len(elements);
    if count > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "output element count",
        });
    }
    if output.shape() != [count, 1, 1] {
        return Err(Error::InvalidShape {
            name: "output",
            expected: "[output_len(input_elements), 1, 1]",
            actual: output.shape(),
        });
    }

    let input_bytes = elements
        .checked_mul(T::BYTE_SIZE)
        .ok_or(Error::AddressOverflow {
            what: "input byte length",
        })?;
    let output_bytes = count
        .checked_mul(T::BYTE_SIZE)
        .ok_or(Error::AddressOverflow {
            what: "output byte length",
        })?;
    check_bindable(limits, "input", &input, input_bytes)?;
    if count > 0 {
        check_bindable(limits, "output", &output, output_bytes)?;
    }

    let params = core.params_buffer(device, elements as u32, count as u32);
    let resampled = if count > 0 {
        wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes))
    } else {
        core.dummy.as_entire_binding()
    };
    let bind = core.bind_group(
        device,
        shared::bind_slice(&input, input_bytes),
        resampled,
        &params,
    );
    let (x, y) = dispatch(count, limits.max_workgroups)?;
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgpu-sdr resampler"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&core.pipeline);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(x, y, 1);
    core.advance(count, elements);
    Ok(())
}

fn flush_impl<T: TypedElement>(
    core: &mut Core,
    limits: &shared::KernelLimits,
    device: &wgpu::Device,
    output: TypedBufferSlice<'_, T>,
    encoder: &mut wgpu::CommandEncoder,
) -> Result<()> {
    let count = core.flush_len();
    if output.shape() != [count, 1, 1] {
        return Err(Error::InvalidShape {
            name: "output",
            expected: "[flush_len(), 1, 1]",
            actual: output.shape(),
        });
    }
    if count == 0 {
        core.finished = true;
        return Ok(());
    }
    let output_bytes = count
        .checked_mul(T::BYTE_SIZE)
        .ok_or(Error::AddressOverflow {
            what: "output byte length",
        })?;
    check_bindable(limits, "output", &output, output_bytes)?;
    let params = core.params_buffer(device, FLUSH_ZEROS, count as u32);
    let bind = core.flush_bind_group(
        device,
        wgpu::BindingResource::Buffer(shared::bind_slice(&output, output_bytes)),
        &params,
    );
    let (x, y) = dispatch(count, limits.max_workgroups)?;
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("wgpu-sdr resampler flush"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&core.pipeline);
    pass.set_bind_group(0, &bind, &[]);
    pass.dispatch_workgroups(x, y, 1);
    core.finished = true;
    Ok(())
}

fn check_bindable(
    limits: &shared::KernelLimits,
    name: &'static str,
    slice: &wgpu::BufferSlice<'_>,
    bound_size: u64,
) -> Result<()> {
    shared::check_bindable(
        name,
        slice,
        bound_size,
        limits.buffer_alignment,
        limits.max_binding_size,
    )
}

/// Lay out the 1D output index across the two dispatch dimensions.
fn dispatch(count: u64, maximum: u32) -> Result<(u32, u32)> {
    let workgroups = count.div_ceil(u64::from(WORKGROUP_SIZE)).max(1);
    let (x, y) = shared::split_dispatch(workgroups, maximum)?;
    let dispatched = u64::from(x) * u64::from(y) * u64::from(WORKGROUP_SIZE);
    if dispatched > u64::from(u32::MAX) {
        return Err(Error::AddressOverflow {
            what: "output element count",
        });
    }
    Ok((x, y))
}

fn shape_product(shape: [u64; 3]) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::AddressOverflow {
            what: "input element count",
        })
}

/// WGSL for the cubic resampler.
///
/// One thread produces one output sample. `m` counts outputs across the
/// dispatch's two dimensions; the call's start position is `params.phi`.
fn resample_shader(complex: bool, rate: f32) -> String {
    let sample = if complex { "vec2<f32>" } else { "f32" };
    format!(
        r#"
struct Params {{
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

fn tap(q: u32) -> {sample} {{
    if (q < HISTORY) {{
        return history_previous[q];
    }}
    return stream[q - HISTORY];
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
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let m = gid.y * (groups.x * {workgroup_size}u) + gid.x;

    if (m < params.count) {{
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
        history = HISTORY,
        rate = rate,
        workgroup_size = WORKGROUP_SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "resampler shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "resampler shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for rate in [0.1f32, 0.5, 1.0, 1.3, 2.5, 100.0] {
            validate(&resample_shader(true, rate));
            validate(&resample_shader(false, rate));
        }
    }
}
