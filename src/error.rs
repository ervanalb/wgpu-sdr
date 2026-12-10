//! Error types for `wgpu-sdr`.

use std::fmt;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced while constructing or encoding processors.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The processor was flushed and must be reset before accepting more input.
    StreamFinished,

    /// The requested chunk size is not a power of two, or is smaller than the
    /// minimum supported size.
    InvalidChunkSize {
        /// The rejected size.
        chunk_size: usize,
        /// The minimum supported chunk size.
        minimum: usize,
    },

    /// The requested transform length is smaller than the minimum supported
    /// size.
    InvalidTransformLength {
        /// The rejected length.
        length: usize,
        /// The minimum supported length.
        minimum: usize,
    },

    /// The inverse STFT requires an even number of input rows so that the
    /// overlap-add always completes whole output chunks.
    OddRowCount {
        /// Number of rows supplied.
        rows: u64,
    },

    /// The processor requires multiple distinct scratch buffers, but two of
    /// the supplied slices refer to the same GPU buffer.
    ScratchBuffersAlias,

    /// A processor configuration parameter is invalid.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Why the value was rejected.
        reason: &'static str,
    },

    /// The device cannot run the processor's fixed compute workgroup size.
    InvalidWorkgroupSize {
        /// The rejected size.
        workgroup_size: u32,
        /// The largest legal size for this device.
        maximum: u32,
    },

    /// The chunk size needs more workgroups than a single dispatch dimension
    /// can address on this device.
    ChunkTooLarge {
        /// The rejected chunk size.
        chunk_size: u32,
        /// Workgroups needed by the widest stage.
        workgroups: u32,
        /// Configured workgroup size.
        workgroup_size: u32,
        /// Largest number of workgroups per dimension on this device.
        maximum: u32,
    },

    /// A caller-provided buffer slice is smaller than the operation needs.
    BufferSliceTooSmall {
        /// Which slice ("input", "output", or "scratch").
        name: &'static str,
        /// Number of bytes required.
        required: u64,
        /// Number of bytes provided.
        actual: u64,
    },

    /// A buffer slice starts at an offset that does not satisfy the
    /// storage-buffer binding alignment required by WebGPU.
    MisalignedBufferSlice {
        /// Which slice ("input", "output", or "scratch").
        name: &'static str,
        /// The offending byte offset.
        offset: u64,
        /// Required alignment in bytes.
        alignment: u64,
    },

    /// The region to be bound is larger than the device's maximum
    /// storage-buffer binding size.
    BufferTooLarge {
        /// Which slice ("input", "output", or "scratch").
        name: &'static str,
        /// Size of the bound region in bytes.
        size: u64,
        /// Device limit in bytes.
        maximum: u64,
    },

    /// The input contains more chunks than can be dispatched in a single call,
    /// because the frame index is carried in the `y` workgroup dimension.
    TooManyFrames {
        /// Number of output frames requested.
        frames: u64,
        /// Largest number of frames the device can dispatch at once.
        maximum: u32,
    },

    /// The input is too large for the 32-bit indexing used by the shaders.
    AddressOverflow {
        /// A human-readable description of the quantity that overflowed.
        what: &'static str,
    },

    /// A typed slice's shape does not match its byte length.
    ShapeMismatch {
        /// The requested three-dimensional shape.
        shape: [u64; 3],
        /// Bytes per element.
        element_bytes: u64,
        /// Bytes required by the shape.
        required: u64,
        /// Bytes in the slice.
        actual: u64,
    },

    /// A typed slice does not have the dimensions the operation expects.
    InvalidShape {
        /// Which slice ("input" or "output").
        name: &'static str,
        /// Human-readable description of the expected shape.
        expected: &'static str,
        /// The shape that was supplied.
        actual: [u64; 3],
    },

    /// A caller-provided buffer lacks a required usage flag.
    MissingBufferUsage {
        /// Which buffer ("input", "output", or "scratch").
        name: &'static str,
        /// The usage that is required.
        required: wgpu::BufferUsages,
        /// The usage the buffer actually has.
        actual: wgpu::BufferUsages,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::StreamFinished => write!(
                f,
                "the stream was flushed; call reset_state before encoding more input"
            ),
            Error::InvalidChunkSize {
                chunk_size,
                minimum,
            } => write!(
                f,
                "invalid chunk size {chunk_size}: expected a power of two >= {minimum}"
            ),
            Error::InvalidTransformLength { length, minimum } => write!(
                f,
                "invalid transform length {length}: expected at least {minimum}"
            ),
            Error::OddRowCount { rows } => write!(
                f,
                "input has {rows} rows; the inverse STFT requires a multiple of two"
            ),
            Error::ScratchBuffersAlias => {
                write!(f, "scratch slices must refer to distinct GPU buffers")
            }
            Error::InvalidParameter { name, reason } => {
                write!(f, "invalid {name}: {reason}")
            }
            Error::InvalidWorkgroupSize {
                workgroup_size,
                maximum,
            } => write!(
                f,
                "device supports at most {maximum} workgroup invocations, but the processor \
                 requires {workgroup_size}"
            ),
            Error::ChunkTooLarge {
                chunk_size,
                workgroups,
                workgroup_size,
                maximum,
            } => write!(
                f,
                "chunk size {chunk_size} needs {workgroups} workgroups of size \
                 {workgroup_size}, but this device supports at most {maximum} per dimension"
            ),
            Error::BufferSliceTooSmall {
                name,
                required,
                actual,
            } => write!(
                f,
                "{name} slice is too small: {actual} bytes provided, {required} required"
            ),
            Error::MisalignedBufferSlice {
                name,
                offset,
                alignment,
            } => write!(
                f,
                "{name} slice offset {offset} is not aligned to {alignment} bytes"
            ),
            Error::BufferTooLarge {
                name,
                size,
                maximum,
            } => write!(
                f,
                "{name} region is {size} bytes, larger than the device's \
                 {maximum}-byte storage-buffer binding limit"
            ),
            Error::TooManyFrames { frames, maximum } => write!(
                f,
                "input produces {frames} output frames but this device can dispatch at most \
                 {maximum}; split the input into several calls"
            ),
            Error::AddressOverflow { what } => {
                write!(f, "{what} does not fit in the shaders' 32-bit indexing")
            }
            Error::ShapeMismatch {
                shape,
                element_bytes,
                required,
                actual,
            } => write!(
                f,
                "shape {shape:?} of {element_bytes}-byte elements requires {required} bytes, \
                 but the slice has {actual}"
            ),
            Error::InvalidShape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "{name} shape {actual:?} does not match the expected {expected}"
            ),
            Error::MissingBufferUsage {
                name,
                required,
                actual,
            } => write!(
                f,
                "{name} buffer lacks a required usage: requires {required:?}, has {actual:?}"
            ),
        }
    }
}

impl std::error::Error for Error {}
