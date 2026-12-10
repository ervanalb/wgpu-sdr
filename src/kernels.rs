//! Templated WGSL compute kernels.
//!
//! This is the lower of the crate's two abstraction layers. Each kernel is a
//! WGSL source template assembled with Rust's [`format!`]. The slots let a
//! caller:
//!
//! - set compile-time parameters (`{chunk_size}`, `{workgroup_size}`, `{p}`),
//! - inject helper definitions before the kernel (`{definitions}`), which is
//!   how operations are *fused*: the STFT's first stage, for example, replaces
//!   the plain buffer reader with a reader that assembles overlapping frames
//!   from the input and the overlap state and applies a Hann window,
//! - inject statements at the start and end of the kernel body
//!   (`{prologue}` / `{epilogue}`).
//!
//! WGSL braces in the template literals are doubled (`{{` / `}}`) because they
//! are `format!` strings. Placeholders are compile-time checked by the Rust
//! compiler.
//!
//! # Usage
//!
//! ```
//! use wgpu_sdr::fft::Radix;
//! use wgpu_sdr::kernels::{render_stage, IoFusion, StageOptions};
//!
//! let fusion = IoFusion::plain();
//! let source = render_stage(
//!     Radix::Four,
//!     &StageOptions {
//!         chunk_size: 1024,
//!         workgroup_size: 64,
//!         p: 1,
//!         src_type: "array<f32>",
//!         fusion: &fusion,
//!     },
//! );
//! assert!(source.contains("@workgroup_size(64, 1, 1)"));
//! ```
//!
//! The processor layer is the primary API; reach for these kernels when you
//! need to fuse a new operation into the FFT or to derive a new stage.

use crate::fft::Radix;

/// Read-only storage binding holding the input of a first FFT stage.
///
/// A kernel template's `{src_type}` slot is replaced with the WGSL element
/// type of this binding: `array<f32>` for complex `f32` input or `array<u32>`
/// for packed complex `i8` input.
pub const SRC_TYPE_F32: &str = "array<f32>";
/// See [`SRC_TYPE_F32`].
pub const SRC_TYPE_I8: &str = "array<u32>";

/// WGSL helper that multiplies two complex values stored as `vec2<f32>`.
///
/// WGSL's `*` operator on vectors is component-wise, so complex products must
/// be written explicitly.
pub const CMUL_WGSL: &str = r#"
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
"#;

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

/// Fragment defining the real-input frame loader used by the first stage of a
/// real STFT.
///
/// A real transform of length `N` is computed as a complex transform of length
/// `N / 2` whose complex sample `i` packs the frame samples `2i` and `2i + 1`.
/// The module must define `const FRAME = 2 * N`, a `window` binding of `FRAME`
/// real values, and a `state` binding holding the previous call's last
/// `FRAME / 2` real samples.
const REAL_FRAME_LOAD: &str = r#"
const FRAME_HALF: u32 = FRAME >> 1u;

fn load_real_sample(frame: u32, index: u32) -> f32 {
    let chunk = frame >> 1u;
    var value: f32;
    if ((frame & 1u) == 1u) {
        value = src[chunk * FRAME + index];
    } else if (index < FRAME_HALF) {
        if (chunk == 0u) {
            value = state[index];
        } else {
            value = src[chunk * FRAME - FRAME_HALF + index];
        }
    } else {
        value = src[chunk * FRAME + index - FRAME_HALF];
    }
    return value * window[index];
}

fn load_frame(frame: u32, index: u32) -> vec2<f32> {
    return vec2<f32>(
        load_real_sample(frame, 2u * index),
        load_real_sample(frame, 2u * index + 1u),
    );
}
"#;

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
    /// Stockham stride parameter for this stage (`4^stage_index`).
    ///
    /// Baked into the shader as `const P`, so every stage has a fully static
    /// kernel and no runtime uniforms are needed.
    pub p: u32,
    /// WGSL type of the `src` binding, [`SRC_TYPE_F32`] or [`SRC_TYPE_I8`].
    pub src_type: &'a str,
    /// Fused I/O and instrumentation.
    pub fusion: &'a IoFusion,
}

/// Render a complete WGSL module for one FFT stage.
///
/// The generated module expects these bindings, all in group 0:
///
/// | binding | type | contents |
/// |---------|------|----------|
/// | 0 | `storage read` | source complex samples (the bound slice itself) |
/// | 1 | `storage read_write` | destination complex samples (the bound slice itself) |
/// | 2 | `storage read` | twiddle factors (interleaved complex) |
/// | 3 | `storage read` | window (interleaved real, may be unused) |
/// | 4 | `storage read_write` | overlap state (may be unused) |
///
/// `gid.y` is the frame index and `gid.x` selects a butterfly group. The
/// stage's transform length and stride are compile-time constants.
pub fn render_stage(radix: Radix, options: &StageOptions<'_>) -> String {
    let mut source = header(
        options.src_type,
        options.chunk_size,
        &options.fusion.definitions,
    );
    let body = match radix {
        Radix::Four => r4_body(options),
        Radix::Two => r2_body(options),
    };
    source.push_str(&body);
    source
}

/// Render a plain buffered FFT stage with no fused window or overlap-state
/// bindings.
///
/// Unlike [`render_stage`], the generated module declares only three bindings,
/// all in group 0:
///
/// | binding | type | contents |
/// |---------|------|----------|
/// | 0 | `storage read` | source complex samples |
/// | 1 | `storage read_write` | destination complex samples |
/// | 2 | `storage read` | twiddle factors (interleaved complex) |
///
/// This is the kernel used for the power-of-two convolution steps of a
/// [`crate::fft::BluesteinPlan`], where the source and destination are
/// separate buffers.
pub fn render_plain_stage(radix: Radix, chunk_size: u32, workgroup_size: u32, p: u32) -> String {
    let fusion = IoFusion::plain();
    let options = StageOptions {
        chunk_size,
        workgroup_size,
        p,
        src_type: SRC_TYPE_F32,
        fusion: &fusion,
    };
    let mut source = plain_header(chunk_size, &fusion.definitions);
    let body = match radix {
        Radix::Four => r4_body(&options),
        Radix::Two => r2_body(&options),
    };
    source.push_str(&body);
    source
}

/// Render one stage of a real-input FFT.
///
/// `frame_size` is the real frame length (`N` of the surrounding STFT) and must
/// be even; the transform length is `frame_size / 2`. The first stage packs
/// even and odd windowed real samples into one complex sample and therefore
/// reads the real input slice; later stages read and write interleaved complex
/// samples. Every stage declares five bindings, in group 0:
///
/// | binding | type | contents |
/// |---------|------|----------|
/// | 0 | `storage read` | source: real on the first stage, packed complex after |
/// | 1 | `storage read_write` | destination complex samples |
/// | 2 | `storage read` | twiddle factors (interleaved complex) |
/// | 3 | `storage read` | real window of `frame_size` values |
/// | 4 | `storage read_write` | overlap state of `frame_size / 2` real values |
///
/// The generated module defines `const N` as the transform length and
/// `const FRAME` as the frame length, so the fused loader can address the full
/// real frame while the butterflies operate on the half-length transform.
pub fn render_real_stage(
    radix: Radix,
    frame_size: u32,
    workgroup_size: u32,
    p: u32,
    first: bool,
) -> String {
    debug_assert!(frame_size >= 4 && frame_size.is_power_of_two());
    let transform = frame_size / 2;
    let definitions = if first {
        format!("{REAL_FRAME_LOAD}\n{PLAIN_STORE}")
    } else {
        format!("{PLAIN_LOAD}\n{PLAIN_STORE}")
    };
    let fusion = IoFusion {
        definitions: definitions.clone(),
        load: if first { "load_frame" } else { PLAIN_LOAD_FN }.to_owned(),
        store: PLAIN_STORE_FN.to_owned(),
        prologue: String::new(),
        epilogue: String::new(),
    };
    let options = StageOptions {
        chunk_size: transform,
        workgroup_size,
        p,
        src_type: SRC_TYPE_F32,
        fusion: &fusion,
    };
    let mut source = real_header(frame_size, transform, &definitions);
    let body = match radix {
        Radix::Four => r4_body(&options),
        Radix::Two => r2_body(&options),
    };
    source.push_str(&body);
    source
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
/// writes them to binding 4.
pub fn render_state_update(options: &StateUpdateOptions<'_>) -> String {
    let mut source = header(
        options.src_type,
        options.chunk_size,
        options.read_definition,
    );
    source.push_str(&state_body(options));
    source
}

/// Module prologue shared by all stage and state kernels.
///
/// WGSL braces are doubled because this string is a [`format!`] template.
fn header(src_type: &str, chunk_size: u32, definitions: &str) -> String {
    format!(
        r#"
// Generated by wgpu-sdr.
@group(0) @binding(0) var<storage, read> src: {src_type};
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> twiddles: array<f32>;
@group(0) @binding(3) var<storage, read> window: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<vec2<f32>>;

const N: u32 = {chunk_size}u;

{cmul}

{definitions}
"#,
        cmul = CMUL_WGSL,
    )
}

/// Module prologue for a plain buffered FFT stage.
///
/// WGSL braces are doubled because this string is a [`format!`] template.
fn plain_header(chunk_size: u32, definitions: &str) -> String {
    format!(
        r#"
// Generated by wgpu-sdr.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> twiddles: array<f32>;

const N: u32 = {chunk_size}u;

{cmul}

{definitions}
"#,
        cmul = CMUL_WGSL,
    )
}

/// Module prologue for a real-input FFT stage.
///
/// Declares the full five-binding interface and both the transform length `N`
/// and the real frame length `FRAME`. WGSL braces are doubled because this
/// string is a [`format!`] template.
fn real_header(frame_size: u32, transform: u32, definitions: &str) -> String {
    format!(
        r#"
// Generated by wgpu-sdr.
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> twiddles: array<f32>;
@group(0) @binding(3) var<storage, read> window: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;

const N: u32 = {transform}u;
const FRAME: u32 = {frame_size}u;

{cmul}

{definitions}
"#,
        cmul = CMUL_WGSL,
    )
}

fn r4_body(options: &StageOptions<'_>) -> String {
    format!(
        r#"
const P: u32 = {p}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    {prologue}
    let frame = gid.y;
    let tid = gid.x;
    let quarter_n = N >> 2u;
    if (tid >= quarter_n) {{ return; }}

    let four_p = P << 2u;
    let k = tid % P;
    let j = tid / P;

    let i0 = j * P + k;
    let i1 = i0 + quarter_n;
    let i2 = i1 + quarter_n;
    let i3 = i2 + quarter_n;

    var x0 = {load_fn}(frame, i0);
    var x1 = {load_fn}(frame, i1);
    var x2 = {load_fn}(frame, i2);
    var x3 = {load_fn}(frame, i3);

    let stride = quarter_n / P;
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
    {store_fn}(frame, d_base, y0);
    {store_fn}(frame, d_base + P, y1);
    {store_fn}(frame, d_base + 2u * P, y2);
    {store_fn}(frame, d_base + 3u * P, y3);
    {epilogue}
}}
"#,
        p = options.p,
        workgroup_size = options.workgroup_size,
        prologue = options.fusion.prologue,
        load_fn = options.fusion.load,
        store_fn = options.fusion.store,
        epilogue = options.fusion.epilogue,
    )
}

fn r2_body(options: &StageOptions<'_>) -> String {
    format!(
        r#"
const P: u32 = {p}u;

@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    {prologue}
    let frame = gid.y;
    let tid = gid.x;
    let half_n = N >> 1u;
    if (tid >= half_n) {{ return; }}

    let k = tid % P;
    let j = tid / P;

    let i0 = j * P + k;
    let i1 = i0 + half_n;

    var x0 = {load_fn}(frame, i0);
    var x1 = {load_fn}(frame, i1);

    let stride = half_n / P;
    let tw = k * stride;
    x1 = cmul(vec2<f32>(twiddles[2u * tw], twiddles[2u * tw + 1u]), x1);

    let d_base = j * 2u * P + k;
    {store_fn}(frame, d_base, x0 + x1);
    {store_fn}(frame, d_base + P, x0 - x1);
    {epilogue}
}}
"#,
        p = options.p,
        workgroup_size = options.workgroup_size,
        prologue = options.fusion.prologue,
        load_fn = options.fusion.load,
        store_fn = options.fusion.store,
        epilogue = options.fusion.epilogue,
    )
}

fn state_body(options: &StateUpdateOptions<'_>) -> String {
    format!(
        r#"
@compute @workgroup_size({workgroup_size}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    {prologue}
    let half_n = N >> 1u;
    let total_samples = {total_samples_expression};
    if (total_samples < half_n) {{ return; }}
    let start = total_samples - half_n;
    let t = gid.x;
    if (t >= half_n) {{ return; }}
    state[t] = {read_fn}(start + t);
    {epilogue}
}}
"#,
        workgroup_size = options.workgroup_size,
        prologue = options.prologue,
        total_samples_expression = options.total_samples_expression,
        read_fn = options.read_fn,
        epilogue = options.epilogue,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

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
                p: 1,
                src_type: SRC_TYPE_F32,
                fusion: &fusion,
            };
            validate(&render_stage(Radix::Four, &options));
            validate(&render_stage(Radix::Two, &options));
        }
    }

    #[test]
    fn real_stages_validate() {
        for frame in [4u32, 8, 16, 32, 64, 128, 1024] {
            let plan = FftPlan::new(frame / 2).unwrap();
            for (index, stage) in plan.stages().iter().enumerate() {
                validate(&render_real_stage(
                    stage.radix,
                    frame,
                    64,
                    stage.p,
                    index == 0,
                ));
            }
        }
    }

    #[test]
    fn plain_stage_declares_only_source_destination_and_twiddles() {
        for n in [4u32, 8, 64, 1024, 8192] {
            for radix in [Radix::Four, Radix::Two] {
                let source = render_plain_stage(radix, n, 64, 1);
                assert!(!source.contains("@binding(3)"), "{source}");
                assert!(!source.contains("@binding(4)"), "{source}");
                validate(&source);
            }
        }
    }

    #[test]
    fn stage_stride_is_a_compile_time_constant() {
        let fusion = IoFusion::plain();
        for p in [1u32, 4, 16, 256] {
            let options = StageOptions {
                chunk_size: 1024,
                workgroup_size: 64,
                p,
                src_type: SRC_TYPE_F32,
                fusion: &fusion,
            };
            let source = render_stage(Radix::Four, &options);
            assert!(source.contains(&format!("const P: u32 = {p}u;")));
            assert!(!source.contains("var<uniform>"));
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
                    p: 1,
                    src_type,
                    fusion: &fusion,
                };
                validate(&render_stage(Radix::Four, &options));
                validate(&render_stage(Radix::Two, &options));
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
            });
            validate(&source);
        }
    }
}
