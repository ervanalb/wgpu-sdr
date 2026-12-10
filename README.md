# wgpu-sdr

GPU-accelerated software-defined-radio signal processing built on
[wgpu](https://wgpu.rs) and WGSL compute shaders. The same code targets native
Vulkan/Metal/DX12/OpenGL and the browser through WebGPU.

The crate has no DSP dependencies: the FFT planning and shader code live in
this repository.

## Two layers

### 1. Templated compute kernels

`wgpu_sdr::kernels` contains the WGSL for individual kernels. Every kernel is
assembled with Rust's `format!` from named, compile-time-checked slots:

- compile-time parameters such as the workgroup size and transform length,
- fused helper definitions spliced in before the kernel (the STFT's first stage
  injects an overlap-assembly + Hann-window reader this way),
- prologue and epilogue statements inside the kernel body.

Using `format!` keeps the substitution dependency-free and checked by the
compiler; WGSL braces in the template literals are doubled (`{{` / `}}`).

The Stockham radix-4/2 FFT is an in-house implementation. A plan decomposes an
`N`-point transform into radix-4 stages plus an optional final radix-2 stage,
with a precomputed twiddle table. Arbitrary lengths use Bluestein's algorithm,
which reduces an `n`-point DFT to a power-of-two convolution evaluated with the
same stages.

### 2. Processors (primary API)

A processor owns the GPU resources for one high-level operation: pipelines,
bind-group layouts, windows, twiddle tables, persistent run-to-run state.
Its constructor takes the configuration plus the `&Device` (and `&Queue` only
when uploading initial data requires it).
`encode(&mut self, device, input, output, scratch, &mut CommandEncoder)`
validates the caller's buffer slices and records every dispatch; nothing is
submitted. Input and output are passed as `TypedBufferSlice` values, which
record the element type (`num_complex::Complex<T>`) and a three-dimensional
shape; scratch is one or more raw `wgpu::BufferSlice`s.

Processor conventions:

- **Inputs are never mutated**, so one input can feed multiple processors.
- **Scratch is dead after a run** and may be shared with other processors. A
  processor may require multiple distinct scratch buffers; its
  `scratch_size` method describes the size of each one.
- **Run-to-run state** lives in buffers owned by the processor, not in the
  `encode` signature.
- **Scratch size** is exposed as a function of the input size
  (`Stft::scratch_size`).
- **Slices are bound directly.** Slice byte offsets must be aligned to the
  device's `min_storage_buffer_offset_alignment` (256 bytes on baseline
  WebGPU), and each used region must fit the maximum storage-buffer binding
  size. Shader indices are relative to the bound slice.

## Included processors

### Complex STFT — `Stft<T>`

`Stft<i8>` and `Stft<f32>` take a power-of-two chunk size and operate on
`Complex<i8>` / `Complex<f32>` input. Complex `i8` input is normalized by
`1/128`; complex `f32` passes through. Output is always `Complex<f32>`.

Input is shaped `[chunks, chunk_size, 1]`; output is shaped
`[2 * chunks, chunk_size, 1]`. Typed slices guarantee that the backing buffer
holds at least the shape's bytes, so the shape is the only length contract.

For `N` input chunks the processor emits exactly `2 * N` output frames,
overlapping by 50% and prefixed with silence:

```text
input chunks:  A B | C D          (A, B, ... are half-chunks)
output frames: 0 A | A B | B C | C D
```

Each frame is multiplied by a periodic Hann window, transformed with the
forward FFT, shifted so DC is in the center bin, and scaled by `1 / chunk_size`.
The second half of the last input chunk is kept in a persistent state buffer,
so the next call continues the stream instead of restarting from silence.
`Stft::reset_state` starts a new stream.

The pipeline has no standalone window/shift/scale passes: the first FFT stage
is fused with overlap assembly, conversion, and windowing; the last stage is
fused with the DC shift and scale.

Buffer contract for `n` input chunks (all buffers need `STORAGE` usage):

| buffer  | shape | bytes |
|---------|-------|-------|
| input   | `[n, chunk_size, 1]` | `n * chunk_size * sample_bytes` (`2` for i8, `8` for f32) |
| output  | `[2 * n, chunk_size, 1]` | `2 * n * chunk_size * 8` |
| scratch | raw | `Stft::scratch_size(n)` (zero for chunk sizes 2 and 4) |

### Reassigned spectrogram — `ReassignedSpectrogram<T>`

Same framing, overlap, windowing, input normalization, and persistent overlap
state as `Stft<T>`, but each frame is transformed three times:

- the periodic Hann-windowed frame,
- the frame weighted by the time ramp `(n - N/2) * w[n]`,
- the frame weighted by the window derivative
  `w'(n) = (pi/N) * sin(2 pi n / N)`.

The three spectra are distilled into one `[f32; 3]` cell per output bin:

| entry | meaning |
|-------|---------|
| 0 | power, `abs(X_w)^2 / N^2` (the squared magnitude of the STFT output) |
| 1 | time adjustment in samples, relative to the frame's nominal time |
| 2 | frequency adjustment in bins, relative to the bin's nominal frequency |

Add the adjustments to the nominal coordinates to move each cell to the
energy's actual time and frequency. Frame `f` is centered at input sample
`f * chunk_size / 2`; shifted bin `m` (DC at `chunk_size / 2`) has nominal
frequency `(m - chunk_size / 2) * 2 pi / chunk_size` radians per sample. Cells
whose windowed component is zero get zero adjustments.

The first two FFT chains write auxiliary spectra; the third fuses the combine
pass into its final stage and writes the output cells. Scratch consists of four
spectrum-sized buffers: two FFT work buffers and the windowed and time-ramped
auxiliary spectra. The output buffer is written only by the combine pass.
Scratch is never read before being written and may be shared with other
processors between calls:

| buffer  | shape | bytes |
|---------|-------|-------|
| input   | `[n, chunk_size, 1]` | `n * chunk_size * sample_bytes` |
| output  | `[2 * n, chunk_size, 1]` | `2 * n * chunk_size * 12` |
| scratch | four distinct buffers, each `ReassignedSpectrogram::scratch_size(n)` |

### Channelizer — `Channelizer`

Converts a stream of complex spectra (typically the STFT output) back to a
complex time-domain signal at a reduced rate. Construction parameters are the
selected bin range `start_bin..start_bin + N`, left/right zero padding `L` and
`R`, the output row length `M`, an optional frequency shift `omega` (radians
per output sample), and an optional resampling period `rate`; the synthesis
transform length `K = L + N + R` must be even.

For each input row the processor:

1. copies the `N` selected bins into a zero-filled length-`K` spectrum at
   offset `L`,
2. undoes the DC-centered shift by rotating the array left by `K / 2`,
3. computes the unnormalized inverse DFT of size `K` with Bluestein's
   algorithm (arbitrary length, GPU-accelerated by the in-house power-of-two
   FFT),
4. overlap-adds pairs of rows into one `K`-sample chunk, and
5. repacks the resulting stream into full `M`-sample output rows on the CPU;
   the final partial row is carried into the next call.

The number of input rows passed to one `encode` call must be even. The
overlap-add state holds three logical half-chunks: the pending output first
half (a sum of two windowed contributions) and the previous row's second half,
stored as the two halves of one `K`-sample buffer. This delays the stream by
one half-chunk, so each pair of rows produces one `K`-sample chunk. With
full-band input and `M = K`, the output is delayed by exactly one chunk: the
first chunk is zeros and the last input chunk is still pending.

If the input rows are `C`-bin STFT frames with hop `C / 2`, the output sample
rate is `K / C` times the original, so `K < C` decimates and `K > C`
interpolates. `L = R` centers the selected band at DC; `L - R` shifts its
center.

When `omega` is non-zero, the emitted stream is multiplied by
`exp(j * omega * n)`, with `n` counting output samples across calls; this is a
fused multiply in the overlap-add kernel. The phase of the next output sample
is retained on the CPU as an `f64` angle: each call uploads its starting
phasor (a few bytes) and then advances the angle by `omega * samples_produced`
in `f64`, reduced modulo `2*pi`. The kernel counts samples from zero within the
call and evaluates the ramp with a fixed-point cycle increment, so no `f32`
phasor is accumulated sample by sample. There is no total stream-length limit
and no cross-call drift. Passing `omega = 0` compiles the shift out.

When `rate != 1`, the shifted stream is then cubic-resampled (Catmull-Rom) at
positions `m * rate`, raising the rate for `rate < 1` and lowering it for
`rate > 1`. The CPU retains the `f64` position of the next output and a small
tail of stream samples so cubic windows cross call boundaries; the kernel
computes each position with a split 64-bit multiply, avoiding `f32` position
accumulation. Passing `rate = 1` compiles this stage out.

The persistent overlap-add, remainder, shift-phase, and resampling state live
in processor-owned buffers; `Channelizer::reset_state` starts a new stream.
Because the remainder and resampling phase change `output_chunks`, query
`Channelizer::output_size(rows)` (or `output_chunks(rows)`) immediately before
`encode`.

Buffer contract for `n` input rows (`n` even; all slices must not alias):

| buffer  | shape | usage |
|---------|-------|-------|
| input   | `[n, input_width, 1]` | `STORAGE` |
| output  | `[output_chunks(n), M, 1]` | `COPY_DST` (assembled by buffer copies) |
| scratch | two distinct buffers, each `Channelizer::scratch_size(n)` | `STORAGE | COPY_SRC` |

### Real STFT — `RealStft`

Real-input counterpart of `Stft<f32>`. It takes real `f32` samples and produces
the **one-sided, natural-order** complex spectrum of each frame: bin `k` in
`0..=N/2` is stored at index `k`, so DC is at index `0`, the Nyquist bin is
last, and there is no fftshift. Framing, the periodic Hann window, overlap
state, and `1 / chunk_size` scaling match the complex STFT.

Each length-`N` frame is transformed with a length-`N / 2` complex FFT: even
and odd windowed samples are packed into one complex sample, transformed, and
expanded by a post-processing pass. Only the `N / 2 + 1` non-redundant bins are
written, so output is half the size of a full spectrum. `chunk_size` must be a
power of two and at least 4.

| buffer  | shape | bytes |
|---------|-------|-------|
| input   | `[n, chunk_size, 1]` real `f32` | `n * chunk_size * 4` |
| output  | `[2 * n, chunk_size / 2 + 1, 1]` complex `f32` | `2 * n * (chunk_size / 2 + 1) * 8` |
| scratch | raw | `RealStft::scratch_size(n)` (one packed half-spectrum per frame) |

### Real channelizer — `RealChannelizer`

Complex-to-real counterpart of `Channelizer`. It consumes one-sided,
natural-order spectra (such as `RealStft` output), selects a bin range, and
overlap-adds rows into real `f32` time samples. Bins are addressed naturally
(`0` is DC) and there is no fftshift to undo.

The construction parameters describe the one-sided synthesis lattice:
`S = left_pad + n_bins + right_pad` is the number of non-redundant bins, and
each pair of input rows produces `K = 2 * (S - 1)` real samples. `S` must be at
least 3 (so `K >= 4`). The selected bins are placed at `left_pad` in the
one-sided spectrum, zero-padded, extended to the full Hermitian spectrum, and
inverse transformed with a length-`S - 1` complex inverse FFT. The number of
input rows per call must be even.

An optional `rate` cubic-resamples (Catmull-Rom) the real output at positions
`m * rate` before repacking: `rate > 1` lowers the output rate and `rate < 1`
raises it, and `rate = 1` compiles the stage out. The `f64` position and a
small sample history are retained across calls so interpolation windows cross
call boundaries.

| buffer  | shape | usage |
|---------|-------|-------|
| input   | `[n, input_width, 1]` | `STORAGE` |
| output  | `[output_chunks(n), M, 1]` real `f32` | `COPY_DST` (assembled by buffer copies) |
| scratch | two distinct buffers, each `RealChannelizer::scratch_size(n)` | `STORAGE | COPY_SRC` |

### Row power sum — `RowPowerSum`

Collapses a two-dimensional block of complex `f32` samples to one real value
per row: the sum of the per-sample power `|x|^2 = re^2 + im^2` across the row.
It is stateless and needs no scratch memory; a single dispatch handles all
rows with one workgroup per row.

Buffer contract (`r` rows of width `w`, both against `STORAGE` usage):

| buffer | shape | bytes |
|--------|-------|-------|
| input  | `[r, w, 1]` (`w >= 1`) | `r * w * 8` |
| output | `[r, 1, 1]` | `r * 4` |

### FM demodulator — `FmDemodulator`

Turns a complex `f32` baseband stream into real frequency-deviation samples
using `y[n] = wrap(arg(x[n]) - arg(x[n-1]) - omega_e) / omega_max`, where
`wrap` folds the phase difference into `[-pi, pi]`. `omega_e` (tuning error)
and `omega_max` (maximum deviation, e.g. `pi` for full-channel modulation) are
fixed at construction.

Input may have any shape and the output must match it; both are processed as
raveled data. The processor retains one scalar of state, `arg(x[n-1])`,
starting at zero, so consecutive calls continue the stream.
`FmDemodulator::reset_state` starts a new stream.

| buffer | shape | usage |
|--------|-------|-------|
| input  | any | `STORAGE` |
| output | same as input, `f32` | `STORAGE` |

## Example

```rust,no_run
use wgpu_sdr::{Stft, TypedBufferSlice};

fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
    let mut stft = Stft::<f32>::new(device, 1024)?;
    let chunks = input.size() / stft.chunk_bytes();

    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spectra"),
        size: stft.output_size(chunks),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let scratch = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scratch"),
        size: stft.scratch_size(chunks),
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    stft.encode(
        device,
        TypedBufferSlice::new(input.slice(..), [chunks, 1024, 1])?,
        TypedBufferSlice::new(output.slice(..), [2 * chunks, 1024, 1])?,
        scratch.slice(..),
        &mut encoder,
    )?;
    queue.submit([encoder.finish()]);
    Ok(())
}
```

## Validation and limits

`encode` validates input divisibility, slice sizes, 256-byte slice alignment,
buffer usages, and 32-bit indexing limits. It returns `wgpu_sdr::Error` rather
than recording a broken dispatch.

The frame index is carried in the dispatch's `y` dimension, so a single call
may produce at most `device.limits().max_compute_workgroups_per_dimension`
frames (65535 on baseline WebGPU). Split longer captures into multiple calls;
the overlap state makes the split seamless.

Each bound region must fit within the device's
`max_storage_buffer_binding_size`.

## Testing

```console
cargo test
```

Unit tests pin the FFT plan against a direct DFT and validate every generated
WGSL module with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga).

Integration tests run the STFT, reassigned spectrogram, and channelizer end to
end on any available wgpu adapter (native or software) and compare against
independent host references. The reassigned tests also check that fractional
tones, impulses, and STFT power land where they should, and the channelizer
tests include a full-band STFT-to-time reconstruction plus chunk-carry
continuation across calls. Tests skip automatically when no adapter is
available. Headless Linux works with Mesa's llvmpipe through wgpu's GL backend.

The crate itself compiles for `wasm32-unknown-unknown`:

```console
cargo check --target wasm32-unknown-unknown
```
