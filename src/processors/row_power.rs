//! Row power-sum processor.
//!
//! [`RowPowerSum`] collapses a two-dimensional block of complex `f32` samples
//! to one real value per row: the sum of the per-sample power
//! `|x|^2 = re^2 + im^2` across that row.
//!
//! Input is a typed slice shaped `[rows, width, 1]` and output is a typed
//! slice of `f32` shaped `[rows, 1, 1]`, so output element `r` is
//! `sum_{c} |input[r, c]|^2`. The processor is stateless and keeps no scratch
//! memory; it is a single dispatch with one workgroup per row.

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::slice::TypedBufferSlice;

use super::shared::{self, COMPLEX_F32_BYTES, WORKGROUP_SIZE};

/// Bytes per `f32` output element.
const F32_BYTES: u64 = 4;

/// A row-wise power-sum processor.
///
/// See the [module documentation](self) for the definition and the
/// [processor conventions](crate::processors) for the shared API shape.
///
/// # Example
///
/// ```no_run
/// use wgpu_sdr::{Complex, RowPowerSum, TypedBufferSlice};
///
/// # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
/// let rows = 8u64;
/// let width = 256u64;
/// let mut power = RowPowerSum::new(device)?;
/// let output = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("row power"),
///     size: rows * 4,
///     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
///     mapped_at_creation: false,
/// });
///
/// let mut encoder = device.create_command_encoder(&Default::default());
/// power.encode(
///     device,
///     TypedBufferSlice::new(input.slice(..), [rows, width, 1])?,
///     TypedBufferSlice::new(output.slice(..), [rows, 1, 1])?,
///     &mut encoder,
/// )?;
/// queue.submit([encoder.finish()]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct RowPowerSum {
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    buffer_alignment: u64,
    max_workgroups: u32,
    max_binding_size: u64,
}

impl RowPowerSum {
    /// Build a row power-sum processor.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        let limits = shared::kernel_limits(device)?;

        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr row power bind group layout",
            &[
                wgpu::BufferBindingType::Storage { read_only: true },
                wgpu::BufferBindingType::Storage { read_only: false },
            ],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr row power pipeline layout",
            &bind_group_layout,
        );
        let pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &power_shader(),
            "wgpu-sdr row power",
        );

        Ok(Self {
            bind_group_layout,
            pipeline,
            buffer_alignment: limits.buffer_alignment,
            max_workgroups: limits.max_workgroups,
            max_binding_size: limits.max_binding_size,
        })
    }

    /// Bytes produced for an output with `rows` rows.
    pub fn output_size(&self, rows: u64) -> u64 {
        rows.saturating_mul(F32_BYTES)
    }

    /// Record the power sum into `encoder`.
    ///
    /// `input` is a typed slice of complex `f32` samples shaped
    /// `[rows, width, 1]` with `width >= 1`. `output` is a typed slice of
    /// `f32` shaped `[rows, 1, 1]` and receives one power sum per row. Both
    /// backing buffers must be created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Input and output must not alias. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within the
    /// device's maximum storage-buffer binding size.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<f32>>,
        output: TypedBufferSlice<'_, f32>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()> {
        let input_shape = input.shape();
        let rows = input_shape[0];
        let width = input_shape[1];
        if input_shape[2] != 1 || width == 0 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[rows, width >= 1, 1]",
                actual: input_shape,
            });
        }
        if output.shape() != [rows, 1, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[rows, 1, 1]",
                actual: output.shape(),
            });
        }
        if rows == 0 {
            return Ok(());
        }

        // The shader derives `width` from the two bound lengths and indexes
        // the raveled input with a 32-bit value, so the total sample count must
        // fit in 32 bits. The row count is bounded by that product.
        let samples = rows.checked_mul(width).ok_or(Error::AddressOverflow {
            what: "input sample count",
        })?;
        if samples > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "input sample count",
            });
        }
        let input_bytes = samples
            .checked_mul(COMPLEX_F32_BYTES)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let output_bytes = rows.checked_mul(F32_BYTES).ok_or(Error::AddressOverflow {
            what: "output byte length",
        })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, output_bytes)?;

        let (x, y) = shared::split_dispatch(rows, self.max_workgroups)?;

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr row power bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(shared::bind_slice(
                        &input,
                        input_bytes,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(shared::bind_slice(
                        &output,
                        output_bytes,
                    )),
                },
            ],
        });

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("wgpu-sdr row power"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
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

/// WGSL for the row power sum.
///
/// One workgroup handles one row. Invocations stride across the row and then
/// reduce their partial sums through workgroup shared memory. The row count is
/// the bound output length and the row width is the bound input length divided
/// by it, so no shape is baked into the shader.
fn power_shader() -> String {
    format!(
        r#"
@group(0) @binding(0) var<storage, read> input: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

var<workgroup> partial: array<f32, {workgroup_size}>;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {{
    let rows = arrayLength(&output);
    if (rows == 0u) {{
        return;
    }}
    let width = arrayLength(&input) / rows;
    let row = workgroup.y * groups.x + workgroup.x;
    if (row >= rows) {{
        return;
    }}

    var sum = 0.0;
    var index = local_index;
    while (index < width) {{
        let value = input[row * width + index];
        sum = sum + value.x * value.x + value.y * value.y;
        index = index + {workgroup_size}u;
    }}
    partial[local_index] = sum;
    workgroupBarrier();

    var stride = {half}u;
    while (stride >= 1u) {{
        if (local_index < stride) {{
            partial[local_index] = partial[local_index] + partial[local_index + stride];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (local_index == 0u) {{
        output[row] = partial[0];
    }}
}}
"#,
        workgroup_size = WORKGROUP_SIZE,
        half = WORKGROUP_SIZE / 2,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "row power shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "row power shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn generated_shader_validates() {
        validate(&power_shader());
    }
}
