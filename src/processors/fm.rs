//! FM demodulator processor.
//!
//! [`FmDemodulator`] converts a stream of complex `f32` baseband samples into
//! real `f32` samples by differentiating the signal's phase:
//!
//! ```text
//! y[n] = wrap(arg(x[n]) - arg(x[n-1]) - omega_e) / omega_max
//! ```
//!
//! where `wrap` folds the angle into `[-pi, pi]`. `omega_e` is the tuning error
//! in radians per sample and `omega_max` is the maximum frequency deviation
//! (for example `pi` for full-channel modulation); both are fixed at
//! construction. Subtracting `omega_e` removes a constant carrier offset, and
//! dividing by `omega_max` normalizes the deviation to `[-1, 1]` when the
//! signal stays within the maximum.
//!
//! # Shapes and streaming
//!
//! The input may have any three-dimensional shape and the output must have the
//! same shape; both are processed as plain raveled (row-major) data, so the
//! shape is only a length contract.
//!
//! The processor keeps one scalar of state, `arg(x[n-1])`, so successive calls
//! continue the stream seamlessly. It starts at zero, so the first output uses
//! a previous phase of zero. Call [`FmDemodulator::reset_state`] to begin a
//! new stream.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Bytes per `f32` output element.
const F32_BYTES: u64 = 4;

/// A streaming FM demodulator.
///
/// See the [module documentation](self) for the definition and the
/// [processor conventions](crate::processors) for the shared API shape.
///
/// # Example
///
/// ```no_run
/// use wgpu_sdr::{Complex, FmDemodulator, TypedBufferSlice};
///
/// # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
/// let samples = 4096u64;
/// // Carrier offset of 0.1 rad/sample, full-channel deviation of pi.
/// let mut demod = FmDemodulator::new(device, 0.1, std::f32::consts::PI)?;
/// let output = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("fm output"),
///     size: samples * 4,
///     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
///     mapped_at_creation: false,
/// });
///
/// let mut encoder = device.create_command_encoder(&Default::default());
/// demod.encode(
///     device,
///     TypedBufferSlice::new(input.slice(..), [samples, 1, 1])?,
///     TypedBufferSlice::new(output.slice(..), [samples, 1, 1])?,
///     &mut encoder,
/// )?;
/// queue.submit([encoder.finish()]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct FmDemodulator {
    /// Ping-pong buffers, each holding one `f32`: `arg(x[n-1])`.
    state: [wgpu::Buffer; 2],
    /// Index of the buffer holding the current `arg(x[n-1])`.
    active: usize,

    demod_layout: wgpu::BindGroupLayout,
    state_layout: wgpu::BindGroupLayout,
    demod_pipeline: wgpu::ComputePipeline,
    state_pipeline: wgpu::ComputePipeline,

    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
}

impl FmDemodulator {
    /// Build an FM demodulator.
    ///
    /// `omega_e` is the tuning error and `omega_max` the maximum frequency
    /// deviation, both in radians per sample. Both must be finite and
    /// `omega_max` must be positive.
    pub fn new(device: &wgpu::Device, omega_e: f32, omega_max: f32) -> Result<Self> {
        if !omega_e.is_finite() {
            return Err(Error::InvalidParameter {
                name: "omega_e",
                reason: "must be finite",
            });
        }
        if !omega_max.is_finite() || omega_max <= 0.0 {
            return Err(Error::InvalidParameter {
                name: "omega_max",
                reason: "must be finite and positive",
            });
        }

        let limits = shared::kernel_limits(device)?;

        // State starts at a previous phase of zero.
        let initial = bytemuck::cast_slice(&[0.0f32]);
        let state = std::array::from_fn(|index| {
            shared::storage_buffer(
                device,
                &format!("wgpu-sdr fm state {index}"),
                initial,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
        });

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let demod_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr fm demod bind group layout",
            &[read, read, write],
        );
        let state_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr fm state bind group layout",
            &[read, write],
        );

        let demod_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr fm demod pipeline layout",
            &demod_layout,
        );
        let state_pl = shared::create_pipeline_layout(
            device,
            "wgpu-sdr fm state pipeline layout",
            &state_layout,
        );

        let demod_pipeline = shared::create_pipeline(
            device,
            &demod_pl,
            &demod_shader(omega_e, 1.0 / omega_max),
            "wgpu-sdr fm demod",
        );
        let state_pipeline =
            shared::create_pipeline(device, &state_pl, STATE_SHADER, "wgpu-sdr fm state");

        Ok(Self {
            state,
            active: 0,
            demod_layout,
            state_layout,
            demod_pipeline,
            state_pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Bytes produced for an input of `elements` complex samples.
    pub fn output_size(&self, elements: u64) -> u64 {
        elements.saturating_mul(F32_BYTES)
    }

    /// Reset the retained `arg(x[n-1])` to zero so the next call starts a new
    /// stream.
    ///
    /// Records the reset into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`FmDemodulator::encode`].
    pub fn reset_state(&mut self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state[0], 0, None);
        encoder.clear_buffer(&self.state[1], 0, None);
        self.active = 0;
    }

    /// Record the demodulation into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` samples of any shape and
    /// `output` is a typed slice of `f32` with the same shape. Elements are
    /// processed in raveled order; see the [module documentation](self). Both
    /// backing buffers must be created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Input and output must not alias. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within the
    /// device's maximum storage-buffer binding size.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this processor was constructed with; it is
    /// used only to create the per-call bind groups.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let shape = input.shape();
        if output.shape() != shape {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[same as input]",
                actual: output.shape(),
            });
        }

        let elements = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
            .ok_or(Error::AddressOverflow {
                what: "input element count",
            })?;
        if elements == 0 {
            return Ok(());
        }
        if elements > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }

        let input_bytes =
            elements
                .checked_mul(COMPLEX_F32_BYTES)
                .ok_or(Error::AddressOverflow {
                    what: "input byte length",
                })?;
        let output_bytes = elements
            .checked_mul(F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let workgroups = elements.div_ceil(u64::from(WORKGROUP_SIZE));
        let (x, y) = shared::split_dispatch(workgroups, self.max_workgroups)?;
        // The shader linearizes invocations across the two dispatch dimensions
        // in 32 bits; reject the (very large) inputs where that could wrap.
        let dispatched = u64::from(x)
            .saturating_mul(u64::from(y))
            .saturating_mul(u64::from(WORKGROUP_SIZE));
        if dispatched > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input element count",
            });
        }

        let input_binding = shared::bind_slice(&input, input_bytes);
        let output_binding = shared::bind_slice(&output, output_bytes);
        let active = self.active;
        let next = 1 - active;

        let demod = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr fm demod bind group"),
            layout: &self.demod_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(input_binding.clone()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.state[active].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(output_binding),
                },
            ],
        });
        let state_update = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr fm state bind group"),
            layout: &self.state_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(input_binding),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.state[next].as_entire_binding(),
                },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr fm demod"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.demod_pipeline);
            pass.set_bind_group(0, &demod, &[]);
            pass.dispatch_workgroups(x, y, 1);

            // Save the last sample's argument for the next call. This reads
            // the input and writes the other state buffer, so it does not
            // disturb the bind group above.
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_update, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }

        self.active = next;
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

/// WGSL for phase differentiation.
///
/// The linearization of the invocation id matches [`shared::split_dispatch`]:
/// the `y` index counts `x`-rows of workgroups.
fn demod_shader(omega_e: f32, inv_omega_max: f32) -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

const OMEGA_E: f32 = {omega_e:?};
const INV_OMEGA_MAX: f32 = {inv_omega_max:?};
const TAU: f32 = 6.2831855;

fn wrap_phase(angle: f32) -> f32 {{
    return angle - TAU * round(angle * (1.0 / TAU));
}}

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let index = gid.y * (groups.x * {workgroup_size}u) + gid.x;
    let total = arrayLength(&input);
    if (index >= total) {{
        return;
    }}

    var prev_arg: f32;
    if (index == 0u) {{
        prev_arg = previous[0];
    }} else {{
        let prev = input[index - 1u];
        prev_arg = atan2(prev.y, prev.x);
    }}

    let value = input[index];
    let delta = atan2(value.y, value.x) - prev_arg - OMEGA_E;
    output[index] = wrap_phase(delta) * INV_OMEGA_MAX;
}}
"#,
        omega_e = omega_e,
        inv_omega_max = inv_omega_max,
        workgroup_size = WORKGROUP_SIZE,
    )
}

/// WGSL that stores the last input sample's argument into the state.
const STATE_SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    let total = arrayLength(&input);
    if (total == 0u) {
        return;
    }
    let last = input[total - 1u];
    state[0] = atan2(last.y, last.x);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "fm shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "fm shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shaders_validate() {
        for (omega_e, omega_max) in [
            (0.0f32, std::f32::consts::PI),
            (0.1, std::f32::consts::PI),
            (-0.25, 0.5),
            (1e-7, 1e7),
        ] {
            validate(&demod_shader(omega_e, 1.0 / omega_max));
        }
        validate(STATE_SHADER);
    }
}
