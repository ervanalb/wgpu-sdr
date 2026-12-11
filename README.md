# wgpu-sdr

GPU-accelerated signal processing for software-defined radio, built on
[wgpu](https://wgpu.rs) and WGSL compute shaders. The same code targets native
Vulkan/Metal/DX12/OpenGL and the browser through WebGPU, with no DSP
dependencies: the FFT planning and shaders live in this crate.

```toml
[dependencies]
wgpu-sdr = "0.1"
wgpu = "31"
```

## What's included

| Processor | Turns | Into |
|-----------|-------|------|
| `Stft<T>` | complex `i8` or `f32` samples | overlapping, windowed, DC-centered spectra |
| `ReassignedSpectrogram<T>` | complex `i8` or `f32` samples | sharper time–frequency cells with reassignment offsets |
| `Istft` | DC-centered spectra | complex time samples at a new rate |
| `RealStft` | real `f32` samples | one-sided complex spectra |
| `RealIstft` | one-sided spectra | real `f32` samples |
| `Resampler` / `RealResampler` | complex or real `f32` | the same stream at a new sample rate |
| `RowPowerSum` | a block of complex `f32` | one real power value per row |
| `FmDemodulator` | complex `f32` baseband | real frequency-deviation samples |

Each processor's module documentation contains an overview, a complete example,
and its exact buffer contract. Run `cargo doc --open` to read it.

## Example: a spectrogram

Processors record work into a command encoder that the caller submits. They
never submit, read back, or require a particular event-loop model.

```rust
use wgpu_sdr::{Stft, TypedBufferSlice};

fn spectrogram(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: wgpu::Buffer,
) -> wgpu_sdr::Result<()> {
    let mut stft = Stft::<f32>::new(device, 1024)?;
    let chunks = samples.size() / stft.chunk_bytes();

    let spectra = device.create_buffer(&wgpu::BufferDescriptor {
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
        TypedBufferSlice::new(samples.slice(..), [chunks, 1024, 1])?,
        TypedBufferSlice::new(spectra.slice(..), [2 * chunks, 1024, 1])?,
        scratch.slice(..),
        &mut encoder,
    )?;
    queue.submit([encoder.finish()]);
    Ok(())
}
```

## Example: chaining processors

Inputs are never mutated, so one buffer can feed several processors. Scratch is
dead after a call and can be shared; here the real STFT's spectra feed a
row-wise power sum in the same pass.

```rust
use wgpu_sdr::{RealStft, RowPowerSum, TypedBufferSlice};

fn spectral_power(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    samples: wgpu::Buffer,
) -> wgpu_sdr::Result<()> {
    let mut stft = RealStft::new(device, 1024)?;
    let mut power = RowPowerSum::new(device)?;

    let chunks = samples.size() / stft.chunk_bytes();
    let frames = 2 * chunks;
    let bins = 513u64;

    let spectra = device.create_buffer(&wgpu::BufferDescriptor {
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
    let row_power = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("row power"),
        size: power.output_size(frames),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    stft.encode(
        device,
        TypedBufferSlice::new(samples.slice(..), [chunks, 1024, 1])?,
        TypedBufferSlice::new(spectra.slice(..), [frames, bins, 1])?,
        scratch.slice(..),
        &mut encoder,
    )?;
    power.encode(
        device,
        TypedBufferSlice::new(spectra.slice(..), [frames, bins, 1])?,
        TypedBufferSlice::new(row_power.slice(..), [frames, 1, 1])?,
        &mut encoder,
    )?;
    queue.submit([encoder.finish()]);
    Ok(())
}
```

## Design

The crate has two layers.

**Templated compute kernels** (`wgpu_sdr::kernels`) are WGSL source assembled
with `format!`: compile-time parameters and fused helper definitions let an
operation be spliced directly into an FFT stage. This layer is public for
advanced users but is not the primary API.

**Processors** own the GPU resources for one operation: pipelines, bind-group
layouts, windows, twiddle tables, and run-to-run streaming state. A processor is
constructed once with a `&wgpu::Device`, then `encode` validates the caller's
slices and records dispatches into the caller's encoder.

Buffers are described by `TypedBufferSlice`, which carries the element type and
a three-dimensional shape, so the bytes a processor needs are checked before any
dispatch is recorded. Input and output buffers are caller-owned and reusable;
per-stream state such as overlap history lives inside the processor, so
consecutive calls continue a stream seamlessly. Query size helpers such as
`output_size`, `output_len`, and `flush_len` immediately before each call.

## Requirements

- Rust 1.85 or newer (edition 2024).
- `wgpu` 31 with any WebGPU backend: Vulkan, Metal, DX12, or OpenGL.
- `wasm32-unknown-unknown` for browser builds.

## Testing

```console
cargo test
```

Unit tests pin the FFT plan against [rustfft](https://github.com/ejmahler/RustFFT),
an independent FFT implementation, and validate every generated
WGSL module with [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga).
Integration tests run the processors end to end on any available adapter,
including software rasterizers, and skip automatically when none is available.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
