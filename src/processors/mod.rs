//! High-level GPU processors.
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
//!   `&wgpu::Device` and `&wgpu::Queue`, and builds all pipelines. It returns
//!   [`crate::Result`] so invalid configurations are reported rather than
//!   deferred to shader compilation.
//! - **Scratch sizing.** If the operation needs scratch memory, it exposes a
//!   `scratch_size(input_chunks)` method. The size is a function of the input
//!   length, and scratch contents are never read before being written, so the
//!   same scratch buffer may be shared with other processors.
//! - **Encoding.** `encode(input, output, scratch, &mut CommandEncoder)`
//!   validates the caller's buffer slices and records every dispatch into the
//!   provided encoder. It does not submit anything, which keeps the crate
//!   equally usable on native and on the web.
//! - **Purity.** Unless a method explicitly says otherwise, input slices are
//!   never written, so the same input can feed several processors. Scratch is
//!   considered dead after the call. Persistent state lives in buffers owned
//!   by the processor; it is set up in the constructor and is not part of the
//!   `encode` signature.
//!
//! Processors bind the *whole* underlying buffer of each slice and pass the
//! slice's byte offset to the shader in a uniform block. This supports
//! arbitrary (but element-aligned) slice offsets without requiring the
//! 256-byte alignment that WebGPU demands of storage-buffer bindings.

pub mod stft;

pub use stft::{ComplexF32, ComplexI8, Stft, StftF32, StftI8, StftInput, StftOptions};
