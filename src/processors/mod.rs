//! High-level GPU processors.
//!
//! The included processors are [`Stft`], [`ReassignedSpectrogram`],
//! [`Istft`], [`RealStft`], [`RealIstft`], [`Resampler`], [`RealResampler`],
//! [`RowPowerSum`], and [`FmDemodulator`]. They share FFT stage rendering,
//! input readers, buffer validation, and other low-level plumbing through the
//! private helpers in this module.
//!
//! A processor owns every GPU resource that does not depend on a particular
//! input: compiled pipelines, bind-group layouts, twiddle tables, windows, and
//! run-to-run state. It is the primary API of `wgpu-sdr`.
//!
//! # Conventions
//!
//! Every processor follows the same shape.
//!
//! - **Construction.** A constructor takes the operation's configuration plus
//!   the `&wgpu::Device` (and `&wgpu::Queue` only when uploading initial data
//!   requires it), and builds all pipelines. It returns [`crate::Result`] so
//!   invalid configurations are reported rather than deferred to shader
//!   compilation.
//! - **Scratch sizing.** If the operation needs scratch memory, it exposes a
//!   `scratch_size(input_chunks)` method describing each required scratch
//!   buffer. The size is a function of the input length, and scratch contents
//!   are never read before being written, so scratch buffers may be shared
//!   with other processors. A processor may require several *distinct* scratch
//!   buffers; this keeps source and destination bindings disjoint within a
//!   dispatch.
//! - **Encoding.** `encode(&mut self, device, input, output, scratch, &mut
//!   CommandEncoder)` validates the caller's buffer slices and records every
//!   dispatch into the provided encoder. Input and output are typed
//!   [`TypedBufferSlice`](crate::TypedBufferSlice)s, so the element type and
//!   three-dimensional shape are checked by the type system and by `encode`;
//!   scratch stays raw [`wgpu::BufferSlice`]s. `&mut self` leaves room for
//!   CPU-side bookkeeping such as output-size counts. Nothing is submitted,
//!   which
//!   keeps the crate equally usable on native and on the web. Processors do
//!   not retain the device or queue; callers pass them in where needed, and
//!   the device must match the one used at construction.
//! - **Purity.** Unless a method explicitly says otherwise, input slices are
//!   never written, so the same input can feed several processors. Scratch is
//!   considered dead after the call. Persistent state lives in buffers owned
//!   by the processor; it is set up in the constructor and is not part of the
//!   `encode` signature.
//!
//! Processors bind the caller's slices directly. Slice byte offsets must
//! therefore be aligned to the device's
//! [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
//! (256 bytes on baseline WebGPU), and the used region must fit within the
//! device's maximum storage-buffer binding size. Shader indices are relative
//! to the bound slice.

pub mod fm;
pub mod istft;
pub mod real_istft;
pub mod real_stft;
pub mod reassigned;
pub mod resampler;
pub mod row_power;
mod shared;
pub mod stft;

pub use fm::FmDemodulator;
pub use istft::Istft;
pub use real_istft::RealIstft;
pub use real_stft::RealStft;
pub use reassigned::{ReassignedBin, ReassignedSpectrogram};
pub use resampler::{RealResampler, Resampler};
pub use row_power::RowPowerSum;
pub use stft::Stft;
