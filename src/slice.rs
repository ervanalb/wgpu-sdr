//! Typed buffer slices.
//!
//! [`TypedBufferSlice`] wraps a [`wgpu::BufferSlice`] and records both its
//! element type (in the type parameter) and a three-dimensional shape. It
//! dereferences to the raw slice, so size, offset, and buffer access remain
//! available.

use std::marker::PhantomData;
use std::ops::Deref;

use num_complex::Complex;

use crate::error::{Error, Result};

/// An element type that can be stored in a [`TypedBufferSlice`].
pub trait TypedElement {
    /// Bytes per element.
    ///
    /// Must be non-zero.
    const BYTE_SIZE: u64;
}

impl<T> TypedElement for Complex<T> {
    const BYTE_SIZE: u64 = 2 * core::mem::size_of::<T>() as u64;
}

impl TypedElement for f32 {
    /// One scalar: a real output sample or an accumulated power.
    const BYTE_SIZE: u64 = core::mem::size_of::<f32>() as u64;
}

impl TypedElement for [f32; 3] {
    /// Three `f32`s: the reassigned spectrogram's power, time adjustment, and
    /// frequency adjustment.
    const BYTE_SIZE: u64 = 3 * core::mem::size_of::<f32>() as u64;
}

/// A [`wgpu::BufferSlice`] of `T` with a three-dimensional shape.
///
/// The shape is `[rows, columns, channels]`; the number of elements is the
/// product of the three dimensions. Processors document the shape they
/// expect.
///
/// Construction guarantees that the slice (and therefore its buffer) holds at
/// least as many bytes as the shape requires; the shape defines the region the
/// processor uses. Extra bytes at the end of the slice are ignored. Checking a
/// slice's shape is therefore sufficient to guarantee a compatible buffer
/// length.
///
/// Construction is always explicit: pass the shape with [`new`](Self::new),
/// which checks it against the slice's byte length.
///
/// ```
/// use num_complex::Complex;
/// use wgpu_sdr::TypedBufferSlice;
///
/// # fn wrap<'a>(slice: wgpu::BufferSlice<'a>) -> wgpu_sdr::Result<TypedBufferSlice<'a, Complex<f32>>> {
/// TypedBufferSlice::new(slice, [4, 1024, 1])
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct TypedBufferSlice<'a, T: TypedElement> {
    slice: wgpu::BufferSlice<'a>,
    shape: [u64; 3],
    _element: PhantomData<T>,
}

impl<'a, T: TypedElement> TypedBufferSlice<'a, T> {
    /// Wrap a raw slice with an explicit three-dimensional shape.
    ///
    /// Fails if the shape needs more bytes than the slice contains, or if the
    /// shape overflows 64-bit arithmetic. A larger slice is allowed; the shape
    /// defines the region that will be used.
    pub fn new(slice: wgpu::BufferSlice<'a>, shape: [u64; 3]) -> Result<Self> {
        let element_count = checked_product(shape)?;
        let byte_len = element_count
            .checked_mul(T::BYTE_SIZE)
            .ok_or(Error::AddressOverflow {
                what: "buffer shape",
            })?;
        if byte_len > slice.size() {
            return Err(Error::ShapeMismatch {
                shape,
                element_bytes: T::BYTE_SIZE,
                required: byte_len,
                actual: slice.size(),
            });
        }
        Ok(Self {
            slice,
            shape,
            _element: PhantomData,
        })
    }

    /// The three-dimensional shape.
    pub fn shape(&self) -> [u64; 3] {
        self.shape
    }

    /// Unwrap the underlying raw slice.
    pub fn into_inner(self) -> wgpu::BufferSlice<'a> {
        self.slice
    }
}

fn checked_product(shape: [u64; 3]) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
        .ok_or(Error::AddressOverflow {
            what: "buffer shape",
        })
}

impl<'a, T: TypedElement> From<TypedBufferSlice<'a, T>> for wgpu::BufferSlice<'a> {
    fn from(slice: TypedBufferSlice<'a, T>) -> Self {
        slice.slice
    }
}

impl<'a, T: TypedElement> Deref for TypedBufferSlice<'a, T> {
    type Target = wgpu::BufferSlice<'a>;

    fn deref(&self) -> &Self::Target {
        &self.slice
    }
}

impl<'a, T: TypedElement> AsRef<wgpu::BufferSlice<'a>> for TypedBufferSlice<'a, T> {
    fn as_ref(&self) -> &wgpu::BufferSlice<'a> {
        &self.slice
    }
}
