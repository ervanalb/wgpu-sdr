//! Templated WGSL compute kernels.
//!
//! This is the lower of the crate's two abstraction layers. Each kernel is a
//! WGSL source template with named slots, rendered through
//! [`crate::template::ShaderTemplate`]. The slots let a caller:
//!
//! - set compile-time parameters (`{{chunk_size}}`, `{{workgroup_size}}`),
//! - inject helper definitions before the kernel (`{{definitions}}`), which
//!   is how operations are *fused*: the STFT's first stage, for example,
//!   replaces the plain buffer reader with a reader that assembles overlapping
//!   frames from the input and the overlap state and applies a Hann window,
//! - inject statements at the start and end of the kernel body
//!   (`{{prologue}}` / `{{epilogue}}`).
//!
//! # Usage
//!
//! ```
//! use wgpu_sdr::kernels::{FftStageKernel, IoFusion, StageOptions, R4_STAGE};
//!
//! let fusion = IoFusion::plain();
//! let source = R4_STAGE
//!     .render(&StageOptions {
//!         chunk_size: 1024,
//!         workgroup_size: 64,
//!         src_type: "array<f32>",
//!         fusion: &fusion,
//!     })
//!     .unwrap();
//! assert!(source.contains("@workgroup_size(64, 1, 1)"));
//! ```
//!
//! The processor layer is the primary API; reach for these kernels when you
//! need to fuse a new operation into the FFT or to derive a new stage.

use crate::fft::Radix;
use crate::template::{TemplateError, TemplateValues, render_named};

/// Read-only storage binding holding the input of a first FFT stage.
///
/// Before rendering, a kernel template's `{{src_type}}` is replaced with the
/// WGSL element type of this binding: `array<f32>` for complex `f32` input or
/// `array<u32>` for packed complex `i8` input.
pub const SRC_TYPE_F32: &str = "array<f32>";
/// See [`SRC_TYPE_F32`].
pub const SRC_TYPE_I8: &str = "array<u32>";

/// Fragment defining `load_src`, which reads a complex sample from the
/// read-only `src` binding.
///
/// The binding must be the caller's source slice itself; slice offsets are
/// resolved by the buffer binding, so `src` must be `array<f32>` and its
/// indices are relative to the start of the slice.
pub const PLAIN_LOAD: &str = r#"
fn load_src(frame: u32, index: u32) -> vec2<f32> {
    let base = frame * N * 2u + index * 2u;
    return vec2<f32>(src[base], src[base + 1u]);
}
"#;

/// Fragment defining `store_dst`, which writes a complex sample to the
/// `read_write` `dst` binding.
///
/// The binding must be the caller's destination slice itself; indices are
/// relative to the start of the slice.
pub const PLAIN_STORE: &str = r#"
fn store_dst(frame: u32, index: u32, value: vec2<f32>) {
    let base = frame * N * 2u + index * 2u;
    dst[base] = value.x;
    dst[base + 1u] = value.y;
}
"#;

/// The name of the plain load function.
pub const PLAIN_LOAD_FN: &str = "load_src";
/// The name of the plain store function.
pub const PLAIN_STORE_FN: &str = "store_dst";

/// WGSL fragments fused into a kernel.
///
/// `definitions` is inserted at module scope, after the standard bindings and
/// helpers but before the entry point. `load` and `store` name functions that
/// must be defined by `definitions` (or by a preceding definition). The
/// signatures are:
///
/// ```wgsl
/// fn load(frame: u32, index: u32) -> vec2<f32>;
/// fn store(frame: u32, index: u32, value: vec2<f32>);
/// ```
///
/// `prologue` and `epilogue` are statements inserted at the beginning and end
/// of the kernel body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoFusion {
    /// Module-scope WGSL inserted before the entry point.
    pub definitions: String,
    /// Name of the input-reader function.
    pub load: String,
    /// Name of the output-writer function.
    pub store: String,
    /// Statements inserted at the start of the kernel body.
    pub prologue: String,
    /// Statements inserted at the end of the kernel body.
    pub epilogue: String,
}

impl IoFusion {
    /// Plain buffered I/O: reads with [`PLAIN_LOAD`], writes with
    /// [`PLAIN_STORE`], no prologue or epilogue.
    pub fn plain() -> Self {
        Self {
            definitions: format!("{PLAIN_LOAD}\n{PLAIN_STORE}"),
            load: PLAIN_LOAD_FN.to_owned(),
            store: PLAIN_STORE_FN.to_owned(),
            prologue: String::new(),
            epilogue: String::new(),
        }
    }
}

impl Default for IoFusion {
    fn default() -> Self {
        Self::plain()
    }
}

/// Options for rendering one FFT stage kernel.
#[derive(Debug, Clone, Copy)]
pub struct StageOptions<'a> {
    /// Transform length; substituted as the WGSL constant `N`.
    pub chunk_size: u32,
    /// Compute workgroup size in the `x` dimension.
    pub workgroup_size: u32,
    /// WGSL type of the read-only `src` binding, [`SRC_TYPE_F32`] or
    /// [`SRC_TYPE_I8`].
    pub src_type: &'a str,
    /// Fused I/O and instrumentation.
    pub fusion: &'a IoFusion,
}

/// A Stockham FFT stage kernel template.
#[derive(Debug, Clone, Copy)]
pub struct FftStageKernel {
    name: &'static str,
    body: &'static str,
    radix: Radix,
}

/// Radix-4 FFT stage kernel.
pub const R4_STAGE: FftStageKernel = FftStageKernel {
    name: "fft_stage_r4",
    body: R4_BODY,
    radix: Radix::Four,
};

/// Radix-2 FFT stage kernel, used as the final stage when `log2(N)` is odd.
pub const R2_STAGE: FftStageKernel = FftStageKernel {
    name: "fft_stage_r2",
    body: R2_BODY,
    radix: Radix::Two,
};

impl FftStageKernel {
    /// Diagnostic name of this kernel.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Butterfly radix.
    pub const fn radix(&self) -> Radix {
        self.radix
    }

    /// Render a complete WGSL module for this stage.
    ///
    /// The generated module expects these bindings, all in group 0:
    ///
    /// | binding | type | contents |
    /// |---------|------|----------|
    /// | 0 | `uniform vec4<u32>` | `z` is the stage parameter `p`; other components are unused |
    /// | 1 | `storage read` | source complex samples (the bound slice itself) |
    /// | 2 | `storage read_write` | destination complex samples (the bound slice itself) |
    /// | 3 | `storage read` | twiddle factors (interleaved complex) |
    /// | 4 | `storage read` | window (interleaved real, may be unused) |
    /// | 5 | `storage read_write` | overlap state (may be unused) |
    ///
    /// `gid.y` is the frame index and `gid.x` selects a butterfly group.
    pub fn render(&self, options: &StageOptions<'_>) -> Result<String, TemplateError> {
        let mut source = String::new();
        source.push_str(COMMON_HEADER);
        source.push_str(self.body);

        let mut values = TemplateValues::new();
        values
            .set("src_type", options.src_type)
            .set("chunk_size", options.chunk_size.to_string())
            .set("workgroup_size", options.workgroup_size.to_string())
            .set("definitions", &options.fusion.definitions)
            .set("load_fn", &options.fusion.load)
            .set("store_fn", &options.fusion.store)
            .set("prologue", &options.fusion.prologue)
            .set("epilogue", &options.fusion.epilogue);

        render_named(self.name, &source, &values)
    }
}

/// Options for rendering the overlap-state update kernel.
#[derive(Debug, Clone, Copy)]
pub struct StateUpdateOptions<'a> {
    /// Transform length; substituted as the WGSL constant `N`.
    pub chunk_size: u32,
    /// Compute workgroup size in the `x` dimension.
    pub workgroup_size: u32,
    /// WGSL type of the read-only `src` binding.
    pub src_type: &'a str,
    /// WGSL defining `read_fn`, which reads one complex sample whose index is
    /// relative to the start of the bound source slice.
    pub read_definition: &'a str,
    /// Name of the reader function defined by `read_definition`.
    pub read_fn: &'a str,
    /// WGSL expression for the number of complex samples in the bound source
    /// slice, for example `arrayLength(&src) / 2u` for interleaved `f32`.
    pub total_samples_expression: &'a str,
    /// Statements inserted at the start of the kernel body.
    pub prologue: &'a str,
    /// Statements inserted at the end of the kernel body.
    pub epilogue: &'a str,
}

/// Render the kernel that copies the second half of the last input chunk into
/// the persistent overlap-state buffer.
///
/// The source binding is the caller's input slice. The kernel derives the
/// slice's length with `arrayLength`, locates the final `N / 2` samples, and
/// writes them to binding 5.
pub fn render_state_update(options: &StateUpdateOptions<'_>) -> Result<String, TemplateError> {
    let mut source = String::new();
    source.push_str(COMMON_HEADER);
    source.push_str(STATE_BODY);

    let mut values = TemplateValues::new();
    values
        .set("src_type", options.src_type)
        .set("chunk_size", options.chunk_size.to_string())
        .set("workgroup_size", options.workgroup_size.to_string())
        .set("definitions", options.read_definition)
        .set("read_fn", options.read_fn)
        .set("total_samples_expression", options.total_samples_expression)
        .set("prologue", options.prologue)
        .set("epilogue", options.epilogue);

    render_named("stft_state_update", &source, &values)
}

const COMMON_HEADER: &str = r#"
// Generated by wgpu-sdr.
@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> src: {{src_type}};
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> twiddles: array<f32>;
@group(0) @binding(4) var<storage, read> window: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<vec2<f32>>;

const N: u32 = {{chunk_size}}u;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

{{definitions}}
"#;

const R4_BODY: &str = r#"
@compute @workgroup_size({{workgroup_size}}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    {{prologue}}
    let frame = gid.y;
    let tid = gid.x;
    let quarter_n = N >> 2u;
    if (tid >= quarter_n) { return; }

    let p = params.z;
    let four_p = p << 2u;
    let k = tid % p;
    let j = tid / p;

    let i0 = j * p + k;
    let i1 = i0 + quarter_n;
    let i2 = i1 + quarter_n;
    let i3 = i2 + quarter_n;

    var x0 = {{load_fn}}(frame, i0);
    var x1 = {{load_fn}}(frame, i1);
    var x2 = {{load_fn}}(frame, i2);
    var x3 = {{load_fn}}(frame, i3);

    let stride = quarter_n / p;
    let tw = k * stride;
    x1 = cmul(vec2<f32>(twiddles[2u * tw], twiddles[2u * tw + 1u]), x1);
    x2 = cmul(vec2<f32>(twiddles[4u * tw], twiddles[4u * tw + 1u]), x2);
    x3 = cmul(vec2<f32>(twiddles[6u * tw], twiddles[6u * tw + 1u]), x3);

    let s02 = x0 + x2;
    let d02 = x0 - x2;
    let s13 = x1 + x3;
    let d13 = x1 - x3;

    let y0 = s02 + s13;
    let y1 = vec2<f32>(d02.x + d13.y, d02.y - d13.x);
    let y2 = s02 - s13;
    let y3 = vec2<f32>(d02.x - d13.y, d02.y + d13.x);

    let d_base = j * four_p + k;
    {{store_fn}}(frame, d_base, y0);
    {{store_fn}}(frame, d_base + p, y1);
    {{store_fn}}(frame, d_base + 2u * p, y2);
    {{store_fn}}(frame, d_base + 3u * p, y3);
    {{epilogue}}
}
"#;

const R2_BODY: &str = r#"
@compute @workgroup_size({{workgroup_size}}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    {{prologue}}
    let frame = gid.y;
    let tid = gid.x;
    let half_n = N >> 1u;
    if (tid >= half_n) { return; }

    let p = params.z;
    let k = tid % p;
    let j = tid / p;

    let i0 = j * p + k;
    let i1 = i0 + half_n;

    var x0 = {{load_fn}}(frame, i0);
    var x1 = {{load_fn}}(frame, i1);

    let stride = half_n / p;
    let tw = k * stride;
    x1 = cmul(vec2<f32>(twiddles[2u * tw], twiddles[2u * tw + 1u]), x1);

    let d_base = j * 2u * p + k;
    {{store_fn}}(frame, d_base, x0 + x1);
    {{store_fn}}(frame, d_base + p, x0 - x1);
    {{epilogue}}
}
"#;

const STATE_BODY: &str = r#"
@compute @workgroup_size({{workgroup_size}}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    {{prologue}}
    let half_n = N >> 1u;
    let total_samples = {{total_samples_expression}};
    if (total_samples < half_n) { return; }
    let start = total_samples - half_n;
    let t = gid.x;
    if (t >= half_n) { return; }
    state[t] = {{read_fn}}(start + t);
    {{epilogue}}
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "WGSL parse failed:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "WGSL validation failed:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn plain_stages_validate() {
        let fusion = IoFusion::plain();
        for n in [2u32, 4, 8, 16, 32, 64, 128, 1024, 8192] {
            let options = StageOptions {
                chunk_size: n,
                workgroup_size: 64,
                src_type: SRC_TYPE_F32,
                fusion: &fusion,
            };
            validate(&R4_STAGE.render(&options).unwrap());
            validate(&R2_STAGE.render(&options).unwrap());
        }
    }

    #[test]
    fn fused_io_validates() {
        let store_shifted = r#"
fn store_shifted(frame: u32, index: u32, value: vec2<f32>) {
    let shifted = (index + (N >> 1u)) & (N - 1u);
    let base = frame * N * 2u + shifted * 2u;
    dst[base] = value.x / f32(N);
    dst[base + 1u] = value.y / f32(N);
}
"#;
        let i8_reader = r#"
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

fn load_frame(frame: u32, index: u32) -> vec2<f32> {
    return read_input_sample(frame * N + index) * window[index];
}
"#;
        let f32_reader = r#"
fn load_frame(frame: u32, index: u32) -> vec2<f32> {
    return load_src(frame, index) * window[index];
}
"#;

        let cases = [
            (
                SRC_TYPE_F32,
                format!("{PLAIN_LOAD}\n{PLAIN_STORE}\n{store_shifted}\n{f32_reader}"),
            ),
            (
                SRC_TYPE_I8,
                format!("{PLAIN_STORE}\n{store_shifted}\n{i8_reader}"),
            ),
        ];

        for (src_type, definitions) in cases {
            let fusion = IoFusion {
                definitions,
                load: "load_frame".to_owned(),
                store: "store_shifted".to_owned(),
                prologue: "// fused prologue".to_owned(),
                epilogue: String::new(),
            };
            for n in [4u32, 64] {
                let options = StageOptions {
                    chunk_size: n,
                    workgroup_size: 32,
                    src_type,
                    fusion: &fusion,
                };
                validate(&R4_STAGE.render(&options).unwrap());
                validate(&R2_STAGE.render(&options).unwrap());
            }
        }
    }

    #[test]
    fn state_update_validates() {
        for (src_type, read_definition, total_samples_expression) in [
            (
                SRC_TYPE_F32,
                r#"
fn read_input_sample(sample: u32) -> vec2<f32> {
    let base = sample * 2u;
    return vec2<f32>(src[base], src[base + 1u]);
}
"#,
                "arrayLength(&src) / 2u",
            ),
            (
                SRC_TYPE_I8,
                r#"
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
"#,
                "arrayLength(&src) * 2u",
            ),
        ] {
            let source = render_state_update(&StateUpdateOptions {
                chunk_size: 64,
                workgroup_size: 64,
                src_type,
                read_definition,
                read_fn: "read_input_sample",
                total_samples_expression,
                prologue: "",
                epilogue: "",
            })
            .unwrap();
            validate(&source);
        }
    }

    #[test]
    fn missing_fragment_is_reported() {
        let fusion = IoFusion {
            definitions: String::new(),
            load: String::new(),
            store: String::new(),
            prologue: String::new(),
            epilogue: String::new(),
        };
        let options = StageOptions {
            chunk_size: 64,
            workgroup_size: 64,
            src_type: SRC_TYPE_F32,
            fusion: &fusion,
        };
        // An empty function name still renders (the template layer has no WGSL
        // knowledge); the error shows up when the shader is compiled. The
        // point of this test is that rendering itself succeeds and the
        // placeholder machinery is driven entirely by options.
        let source = R4_STAGE.render(&options).unwrap();
        assert!(source.contains("var x0 = (frame, i0);"));
    }
}
