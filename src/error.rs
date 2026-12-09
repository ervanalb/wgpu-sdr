//! Error types for `wgpu-sdr`.

use std::fmt;

use crate::template::TemplateError;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors produced while constructing or encoding processors.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The requested chunk size is not a power of two, or is smaller than the
    /// minimum supported size.
    InvalidChunkSize {
        /// The rejected size.
        chunk_size: usize,
        /// The minimum supported chunk size.
        minimum: usize,
    },

    /// The requested compute workgroup size is out of range for this device.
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

    /// The input slice is not a whole number of chunks.
    InputSizeNotMultiple {
        /// Size of the input slice in bytes.
        size: u64,
        /// Size of one complex sample.
        sample_bytes: u64,
        /// Size of one chunk in bytes.
        chunk_bytes: u64,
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

    /// A buffer slice starts at an offset that the shader cannot address with
    /// the required alignment.
    MisalignedBufferSlice {
        /// Which slice ("input", "output", or "scratch").
        name: &'static str,
        /// The offending byte offset.
        offset: u64,
        /// Required alignment in bytes.
        alignment: u64,
    },

    /// A bound buffer is larger than the device's maximum storage-buffer
    /// binding size. Processors bind their inputs whole so that arbitrary
    /// slice offsets can be addressed by the shader.
    BufferTooLarge {
        /// Which buffer ("input", "output", or "scratch").
        name: &'static str,
        /// Size of the whole buffer in bytes.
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

    /// A caller-provided buffer lacks a required usage flag.
    MissingBufferUsage {
        /// Which buffer ("input", "output", or "scratch").
        name: &'static str,
        /// The usage that is required.
        required: wgpu::BufferUsages,
        /// The usage the buffer actually has.
        actual: wgpu::BufferUsages,
    },

    /// A shader template could not be rendered.
    Template(TemplateError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidChunkSize {
                chunk_size,
                minimum,
            } => write!(
                f,
                "invalid chunk size {chunk_size}: expected a power of two >= {minimum}"
            ),
            Error::InvalidWorkgroupSize {
                workgroup_size,
                maximum,
            } => write!(
                f,
                "invalid workgroup size {workgroup_size}: device maximum is {maximum}"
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
            Error::InputSizeNotMultiple {
                size,
                sample_bytes,
                chunk_bytes,
            } => write!(
                f,
                "input size {size} bytes is not a whole number of {chunk_bytes}-byte chunks \
                 ({sample_bytes} bytes per complex sample)"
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
                "{name} buffer is {size} bytes, larger than the device's \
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
            Error::MissingBufferUsage {
                name,
                required,
                actual,
            } => write!(
                f,
                "{name} buffer lacks a required usage: requires {required:?}, has {actual:?}"
            ),
            Error::Template(err) => write!(f, "shader template error: {err}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Template(err) => Some(err),
            _ => None,
        }
    }
}

impl From<TemplateError> for Error {
    fn from(value: TemplateError) -> Self {
        Error::Template(value)
    }
}
