//! GPU-accelerated software-defined-radio signal processing with
//! [wgpu](https://wgpu.rs) compute shaders.
//!
//! `wgpu-sdr` runs DSP on the GPU through WebGPU: the same code path works on
//! native Vulkan/Metal/DX12/OpenGL and in the browser. It targets WGSL compute
//! shaders exclusively and does not use any external DSP library.
//!
//! # Quick start
//!
//! ```no_run
//! use wgpu_sdr::{Stft, TypedBufferSlice};
//!
//! # async fn example(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu_sdr::Result<()> {
//! // A 1024-point complex STFT over f32 samples.
//! let mut stft = Stft::<f32>::new(device, 1024)?;
//!
//! // Caller-owned buffers; only `encode` ties them to an operation.
//! let input = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("input"),
//!     size: 1024 * 8 * 4, // four chunks of complex f32
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
//!     mapped_at_creation: false,
//! });
//! let output = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("output"),
//!     size: 1024 * 8 * 8, // eight overlapping, windowed, shifted frames
//!     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
//!     mapped_at_creation: false,
//! });
//! let scratch = device.create_buffer(&wgpu::BufferDescriptor {
//!     label: Some("scratch"),
//!     size: stft.scratch_size(4),
//!     usage: wgpu::BufferUsages::STORAGE,
//!     mapped_at_creation: false,
//! });
//!
//! let mut encoder = device.create_command_encoder(&Default::default());
//! stft.encode(
//!     device,
//!     TypedBufferSlice::new(input.slice(..), [4, 1024, 1])?,
//!     TypedBufferSlice::new(output.slice(..), [8, 1024, 1])?,
//!     scratch.slice(..),
//!     &mut encoder,
//! )?;
//! queue.submit([encoder.finish()]);
//! # Ok(())
//! # }
//! ```
//!
//! The code above only records GPU work. It has no CPU-side readback, so it is
//! equally valid on native and on the web, where the caller drives submission
//! from the browser event loop. See [`processors`] for the full set of
//! processors; each has its own overview, example, and buffer contract.
//!
//! # Layers
//!
//! The crate is deliberately split into two layers.
//!
//! ## 1. Templated compute kernels
//!
//! [`kernels`] contains the WGSL source of individual GPU kernels. Each
//! kernel is assembled with Rust's [`format!`] from named parameters and
//! optional fused WGSL fragments. A kernel exposes parameters such as the
//! workgroup size and the transform length, and accepts fragments that are
//! spliced into the generated shader (for example a custom input reader that
//! applies a window, or a custom output writer that applies a frequency shift
//! and scale). Using `format!` keeps the placeholders compile-time checked
//! and adds no dependencies; WGSL braces are doubled in the template literals.
//!
//! This layer is public so that advanced users and future processors can
//! derive new kernels, but most users will not touch it directly.
//!
//! ## 2. Processors
//!
//! A *processor* owns the GPU resources for a high-level operation: windows,
//! twiddle tables, persistent state, bind-group layouts, and compute
//! pipelines. The constructor builds everything that does not depend on a
//! particular input; [`processors`] documents the conventions.
//!
//! Processors follow a uniform shape:
//!
//! - a constructor taking the operation's configuration plus the `&Device`
//!   (and `&Queue` only when uploading initial data requires it),
//! - [`Stft::scratch_size`] (and similar helpers) to size each required
//!   scratch buffer,
//! - `encode(&mut self, device, input, output, scratch, &mut CommandEncoder)`,
//!   which validates the buffer slices and records every dispatch into the
//!   caller's encoder. Processors may take one or more scratch slices.
//!
//! `encode` never mutates the input, so the same input can feed several
//! processors. Scratch memory is never assumed to be initialized and never
//! holds meaningful data after a run, so unrelated processors may share it.
//! Run-to-run state (such as the STFT overlap history) lives in a buffer owned
//! by the processor and is not part of the `encode` signature.
//!
//! Nine processors are included. The complex [`Stft`],
//! [`ReassignedSpectrogram`], and [`Istft`] share FFT stage rendering,
//! input readers, and GPU plumbing. The reassigned variant computes two extra
//! FFTs and emits `[power, time adjustment, frequency adjustment]` cells; the
//! inverse STFT selects a bin range, inverse-transforms it with an
//! arbitrary-length Bluestein FFT, overlap-adds the rows, and repacks the
//! result into fixed-size output chunks; it can also apply an optional
//! construction-time frequency shift while producing the output.
//!
//! [`RealStft`] and [`RealIstft`] are the real-signal counterparts: the
//! former turns real samples into natural-order, one-sided complex spectra and
//! the latter turns one-sided spectra back into real samples, both with
//! half-length complex transforms while keeping the complex processors'
//! framing and overlap behavior.
//!
//! [`Resampler`] and [`RealResampler`] change the sample rate of a complex or
//! real stream by cubic interpolation.
//!
//! Two simple, FFT-free processors round out the set: [`RowPowerSum`] reduces
//! each row of a complex block to its total power, and [`FmDemodulator`] turns
//! a complex baseband stream into real frequency-deviation samples.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]
#![warn(rust_2018_idioms)]

pub mod error;
pub mod fft;
pub mod kernels;
pub mod processors;
pub mod slice;

pub use error::{Error, Result};
pub use num_complex::Complex;
pub use processors::{
    FmDemodulator, Istft, RealIstft, RealResampler, RealStft, ReassignedBin, ReassignedSpectrogram,
    Resampler, RowPowerSum, Stft,
};
pub use slice::{TypedBufferSlice, TypedElement};
