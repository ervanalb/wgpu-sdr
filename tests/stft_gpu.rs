//! End-to-end STFT tests on a real (or software) wgpu adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, Stft, TypedBufferSlice, TypedElement};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn f32_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize) {
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);
    let mut stft = Stft::<f32>::new(device, chunk).expect("Stft::new");
    check_stft(
        device,
        queue,
        &mut stft,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

fn i8_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize) {
    let samples = i8_samples(chunks * chunk * 2);
    let stream = stream_i8(&samples);
    let mut stft = Stft::<i8>::new(device, chunk).expect("Stft::new");
    check_stft(
        device,
        queue,
        &mut stft,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

#[test]
fn stft_complex_f32_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // Cover radix-4-only, radix-4 plus radix-2, and the single-stage cases.
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            f32_case(&device, &queue, chunk, chunks);
        }
    }
}

#[test]
fn stft_complex_i8_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            i8_case(&device, &queue, chunk, chunks);
        }
    }
}

#[test]
fn stft_uses_and_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize; // chunks in the first call; keeps the second slice 256-byte aligned

    let f32_samples = f32_samples(chunks * chunk * 2);
    let f32_stream = stream_f32(&f32_samples);
    let mut f32_stft = Stft::<f32>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut f32_stft,
        bytemuck::cast_slice(&f32_samples).to_vec(),
        &f32_stream,
        (chunk, chunks, split),
    );

    let i8_samples = i8_samples(chunks * chunk * 2);
    let i8_stream = stream_i8(&i8_samples);
    let mut i8_stft = Stft::<i8>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut i8_stft,
        bytemuck::cast_slice(&i8_samples).to_vec(),
        &i8_stream,
        (chunk, chunks, split),
    );
}

fn state_continuation<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stft: &mut Stft<T>,
    all_bytes: Vec<u8>,
    stream: &[(f64, f64)],
    dims: (usize, usize, usize),
) where
    Complex<T>: TypedElement,
{
    let (chunk, chunks, split) = dims;
    let chunk_bytes = stft.chunk_bytes();

    let input = storage_buffer(device, all_bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &all_bytes);
    let output1 = storage_buffer(device, stft.output_size(split as u64), "output1");
    let output2 = storage_buffer(device, stft.output_size((chunks - split) as u64), "output2");
    let scratch = storage_buffer(device, stft.scratch_size(chunks as u64), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft part 1"),
    });
    stft.encode(
        device,
        TypedBufferSlice::new(
            input.slice(0..split as u64 * chunk_bytes),
            [split as u64, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output1.slice(..), [2 * split as u64, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(device, queue, encoder);

    let remaining = (chunks - split) as u64;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft part 2"),
    });
    stft.encode(
        device,
        TypedBufferSlice::new(
            input.slice(split as u64 * chunk_bytes..),
            [remaining, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output2.slice(..), [2 * remaining, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(device, queue, encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&read(device, queue, &output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&read(
        device, queue, &output2,
    )));

    let reference = reference_stft(stream, chunk);
    assert_eq!(actual.len(), reference.len() * 2);
    let worst = actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(&reference)
        .map(|(a, r)| (a[0] as f64 - r.0).abs().max((a[1] as f64 - r.1).abs()))
        .fold(0.0f64, f64::max);
    assert!(
        worst < 1e-4,
        "state continuation mismatch, max error {worst:e}"
    );
}

#[test]
fn stft_accepts_nonzero_but_aligned_slice_offsets() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 2usize;
    let input_offset = 256u64;
    let output_offset = 512u64;
    let scratch_offset = 256u64;

    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);
    let mut stft = Stft::<f32>::new(&device, chunk).unwrap();
    let chunk_bytes = stft.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    let output_size = stft.output_size(chunks as u64);
    let scratch_size = stft.scratch_size(chunks as u64);

    let input = storage_buffer(&device, input_offset + input_size, "input");
    queue.write_buffer(&input, input_offset, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, output_offset + output_size, "output");
    let scratch = storage_buffer(&device, scratch_offset + scratch_size, "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft offsets"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(
            input.slice(input_offset..input_offset + input_size),
            [chunks as u64, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(
            output.slice(output_offset..output_offset + output_size),
            [2 * chunks as u64, chunk as u64, 1],
        )
        .unwrap(),
        scratch.slice(scratch_offset..scratch_offset + scratch_size),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let raw = read(&device, &queue, &output);
    let start = output_offset as usize;
    let actual: Vec<f32> = bytemuck::cast_slice(&raw[start..start + output_size as usize]).to_vec();
    let reference = reference_stft(&stream, chunk);
    let worst = actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(&reference)
        .map(|(a, r)| (a[0] as f64 - r.0).abs().max((a[1] as f64 - r.1).abs()))
        .fold(0.0f64, f64::max);
    assert!(worst < 1e-4, "slice-offset mismatch, max error {worst:e}");
}

#[test]
fn stft_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let mut stft = Stft::<f32>::new(&device, chunk).unwrap();
    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64).max(4), "scratch");

    // Warm the overlap state with one run, then clear it and run again.
    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft reset state"),
        });
        if reset {
            stft.reset_state(&mut encoder);
        }
        stft.encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1]).unwrap(),
            scratch.slice(..),
            &mut encoder,
        )
        .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    let reference = reference_stft(&stream, chunk);
    let worst = actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(&reference)
        .map(|(a, r)| (a[0] as f64 - r.0).abs().max((a[1] as f64 - r.1).abs()))
        .fold(0.0f64, f64::max);
    assert!(worst < 1e-4, "reset_state mismatch, max error {worst:e}");
}

#[test]
fn stft_does_not_mutate_the_input() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 3usize;
    let samples = i8_samples(chunks * chunk * 2);
    let bytes = bytemuck::cast_slice(&samples).to_vec();

    let mut stft = Stft::<i8>::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &bytes);
    let output = storage_buffer(&device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft input immutability"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    assert_eq!(
        read(&device, &queue, &input),
        bytes,
        "input buffer was modified"
    );
}

#[test]
fn typed_slice_requires_enough_but_allows_extra_bytes() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let backing = storage_buffer(&device, 256, "backing");

    let view = TypedBufferSlice::<Complex<f32>>::new(backing.slice(..), [2, 4, 1]).unwrap();
    assert_eq!(view.shape(), [2, 4, 1]);
    assert_eq!(view.size(), 256);

    assert!(
        TypedBufferSlice::<Complex<f32>>::new(backing.slice(..), [9, 4, 1]).is_err(),
        "a shape larger than the slice must be rejected"
    );
}

#[test]
fn stft_uses_only_the_shaped_region_of_a_larger_slice() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let mut stft = Stft::<f32>::new(&device, chunk).unwrap();
    let chunk_bytes = stft.chunk_bytes();
    let input_bytes = chunks as u64 * chunk_bytes;
    let output_bytes = stft.output_size(chunks as u64);

    // Both slices are deliberately larger than the shapes they are viewed
    // with; encode must bind only the shaped regions.
    let input = storage_buffer(&device, input_bytes + 256, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, output_bytes + 256, "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft padded slices"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let raw = read(&device, &queue, &output);
    let actual: Vec<f32> = bytemuck::cast_slice(&raw[..output_bytes as usize]).to_vec();
    let reference = reference_stft(&stream, chunk);
    let worst = actual
        .as_chunks::<2>()
        .0
        .iter()
        .zip(&reference)
        .map(|(a, r)| (a[0] as f64 - r.0).abs().max((a[1] as f64 - r.1).abs()))
        .fold(0.0f64, f64::max);
    assert!(worst < 1e-4, "padded-slice mismatch, max error {worst:e}");
}

#[test]
fn stft_validates_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut stft = Stft::<f32>::new(&device, 64).unwrap();
    let chunk_bytes = stft.chunk_bytes();
    let output_size = stft.output_size(1);
    let scratch_size = stft.scratch_size(1);

    let input = storage_buffer(&device, chunk_bytes, "input");
    let output = storage_buffer(&device, output_size + 2, "output");
    let scratch = storage_buffer(&device, scratch_size, "scratch");

    let input_shape = [1, 64, 1];
    let output_shape = [2, 64, 1];

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, Complex<f32>>,
                      scratch: wgpu::BufferSlice<'_>| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("validation"),
        });
        stft.encode(&device, input, output, scratch, &mut encoder)
    };

    let shape_mismatch =
        TypedBufferSlice::<Complex<f32>>::new(input.slice(0..chunk_bytes - 4), [1, 64, 1])
            .unwrap_err();
    assert!(
        matches!(shape_mismatch, Error::ShapeMismatch { .. }),
        "unexpected error: {shape_mismatch}"
    );

    // A one-dimensional view has the wrong shape for the processor.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [chunk_bytes / 8, 1, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), [output_size / 8, 1, 1]).unwrap(),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        scratch.slice(0..scratch_size - 4),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::BufferSliceTooSmall {
                name: "scratch",
                ..
            }
        ),
        "unexpected error: {err}"
    );

    // Same byte length, but a misaligned start.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(2..2 + output_size), output_shape).unwrap(),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MisalignedBufferSlice { name: "output", .. }),
        "unexpected error: {err}"
    );

    let unstorable = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("input without STORAGE"),
        size: chunk_bytes,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let err = encode(
        TypedBufferSlice::new(unstorable.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "input", .. }),
        "unexpected error: {err}"
    );
}

#[test]
fn stft_rejects_too_many_frames() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let max = device.limits().max_compute_workgroups_per_dimension;
    // Only run where the limit is small enough to exercise cheaply.
    if max > 1 << 20 {
        return;
    }
    let mut stft = Stft::<i8>::new(&device, 2).unwrap();
    let chunks = (u64::from(max) / 2 + 1) as usize;
    let input_bytes = chunks as u64 * stft.chunk_bytes();
    let input = storage_buffer(&device, input_bytes, "input");
    let output = storage_buffer(&device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("too many frames"),
    });
    let err = stft
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, 2, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, 2, 1]).unwrap(),
            scratch.slice(..),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::TooManyFrames { .. }),
        "unexpected error: {err}"
    );
}
