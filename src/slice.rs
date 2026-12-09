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
/// A raw slice converts into a one-dimensional `[elements, 1, 1]` view via
/// [`From`]. Use [`new`](Self::new) to attach an explicit shape, which is
/// checked against the slice's byte length:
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
    len: u64,
    byte_len: u64,
    _element: PhantomData<T>,
}

impl<'a, T: TypedElement> TypedBufferSlice<'a, T> {
    /// Wrap a raw slice with an explicit three-dimensional shape.
    ///
    /// Fails if the shape needs more bytes than the slice contains, or if the
    /// shape overflows 64-bit arithmetic. A larger slice is allowed; the shape
    /// defines the region that will be used.
    pub fn new(slice: wgpu::BufferSlice<'a>, shape: [u64; 3]) -> Result<Self> {
        let len = checked_product(shape)?;
        let byte_len = len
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
            len,
            byte_len,
            _element: PhantomData,
        })
    }

    /// Wrap a raw slice as a one-dimensional `[elements, 1, 1]` view.
    ///
    /// The element count is rounded down to a whole number of elements.
    /// Processors reject slices whose shape is not the one they expect.
    pub fn from_slice(slice: wgpu::BufferSlice<'a>) -> Self {
        let len = slice.size() / T::BYTE_SIZE;
        Self {
            slice,
            shape: [len, 1, 1],
            len,
            byte_len: len * T::BYTE_SIZE,
            _element: PhantomData,
        }
    }

    /// The three-dimensional shape.
    pub fn shape(&self) -> [u64; 3] {
        self.shape
    }

    /// Number of elements: the product of the shape's dimensions.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Bytes covered by the shape.
    ///
    /// This is at most the underlying slice's size.
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Whether the slice contains no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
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

impl<'a, T: TypedElement> From<wgpu::BufferSlice<'a>> for TypedBufferSlice<'a, T> {
    fn from(slice: wgpu::BufferSlice<'a>) -> Self {
        Self::from_slice(slice)
    }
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
