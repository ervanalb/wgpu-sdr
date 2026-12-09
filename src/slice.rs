//! Typed buffer slices.
//!
//! [`ComplexSlice`] wraps a [`wgpu::BufferSlice`] and records both its complex
//! sample type (in the type parameter) and its shape (the number of complex
//! samples). It dereferences to the raw slice, so size, offset, and buffer
//! access remain available.

use std::marker::PhantomData;
use std::ops::Deref;

/// A complex sample format that can be stored in a [`ComplexSlice`].
pub trait ComplexSample {
    /// Bytes per complex sample.
    ///
    /// Must be non-zero.
    const BYTE_SIZE: u64;
}

/// A [`wgpu::BufferSlice`] containing complex samples of type `T`.
///
/// The type parameter records the sample format and [`len`](Self::len)
/// records the shape: the number of complex samples in the slice.
///
/// Convert a raw slice with [`From`], which is usually written as `.into()`
/// at a call site whose parameter type is known:
///
/// ```
/// use wgpu_sdr::ComplexF32;
/// # fn wrap<'a>(slice: wgpu::BufferSlice<'a>) -> wgpu_sdr::ComplexSlice<'a, ComplexF32> {
/// slice.into()
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ComplexSlice<'a, T: ComplexSample> {
    slice: wgpu::BufferSlice<'a>,
    len: u64,
    _format: PhantomData<T>,
}

impl<'a, T: ComplexSample> ComplexSlice<'a, T> {
    /// Wrap a raw slice, deriving the sample count from its byte length.
    ///
    /// The count is rounded down to a whole number of samples. Processors
    /// reject slices whose byte length is not an exact multiple of the sample
    /// size.
    pub fn new(slice: wgpu::BufferSlice<'a>) -> Self {
        Self {
            len: slice.size() / T::BYTE_SIZE,
            slice,
            _format: PhantomData,
        }
    }

    /// Number of complex samples in the slice.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the slice contains no samples.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The slice's shape: its number of complex samples.
    pub fn shape(&self) -> [u64; 1] {
        [self.len]
    }

    /// Unwrap the underlying raw slice.
    pub fn into_inner(self) -> wgpu::BufferSlice<'a> {
        self.slice
    }
}

impl<'a, T: ComplexSample> From<wgpu::BufferSlice<'a>> for ComplexSlice<'a, T> {
    fn from(slice: wgpu::BufferSlice<'a>) -> Self {
        Self::new(slice)
    }
}

impl<'a, T: ComplexSample> From<ComplexSlice<'a, T>> for wgpu::BufferSlice<'a> {
    fn from(slice: ComplexSlice<'a, T>) -> Self {
        slice.slice
    }
}

impl<'a, T: ComplexSample> Deref for ComplexSlice<'a, T> {
    type Target = wgpu::BufferSlice<'a>;

    fn deref(&self) -> &Self::Target {
        &self.slice
    }
}

impl<'a, T: ComplexSample> AsRef<wgpu::BufferSlice<'a>> for ComplexSlice<'a, T> {
    fn as_ref(&self) -> &wgpu::BufferSlice<'a> {
        &self.slice
    }
}
