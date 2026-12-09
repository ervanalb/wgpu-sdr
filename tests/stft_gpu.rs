//! End-to-end STFT tests on a real (or software) wgpu adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{ComplexF32, ComplexI8, Error, Stft};

fn gpu() -> Option<Gpu> {
    let gpu = Gpu::new();
    match &gpu {
        Some(gpu) => eprintln!(
            "wgpu-sdr tests: using adapter `{}` ({:?})",
            gpu.adapter_info.name, gpu.adapter_info.backend
        ),
        None => eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests"),
    }
    gpu
}

fn f32_case(gpu: &Gpu, chunk: usize, chunks: usize) {
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);
    check_stft::<ComplexF32>(gpu, chunk, chunks, bytemuck::cast_slice(&samples), &stream);
}

fn i8_case(gpu: &Gpu, chunk: usize, chunks: usize) {
    let samples = i8_samples(chunks * chunk * 2);
    let stream = stream_i8(&samples);
    check_stft::<ComplexI8>(gpu, chunk, chunks, bytemuck::cast_slice(&samples), &stream);
}

#[test]
fn stft_complex_f32_all_chunk_sizes() {
    let Some(gpu) = gpu() else { return };
    // Cover radix-4-only, radix-4 plus radix-2, and the single-stage cases.
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            f32_case(&gpu, chunk, chunks);
        }
    }
}

#[test]
fn stft_complex_i8_all_chunk_sizes() {
    let Some(gpu) = gpu() else { return };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            i8_case(&gpu, chunk, chunks);
        }
    }
}

#[test]
fn stft_uses_and_preserves_overlap_state_across_calls() {
    let Some(gpu) = gpu() else { return };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize; // chunks in the first call; keeps the second slice 256-byte aligned

    let f32_samples = f32_samples(chunks * chunk * 2);
    let f32_stream = stream_f32(&f32_samples);
    state_continuation::<ComplexF32>(
        &gpu,
        bytemuck::cast_slice(&f32_samples).to_vec(),
        &f32_stream,
        chunk,
        chunks,
        split,
    );

    let i8_samples = i8_samples(chunks * chunk * 2);
    let i8_stream = stream_i8(&i8_samples);
    state_continuation::<ComplexI8>(
        &gpu,
        bytemuck::cast_slice(&i8_samples).to_vec(),
        &i8_stream,
        chunk,
        chunks,
        split,
    );
}

fn state_continuation<S: wgpu_sdr::StftInput>(
    gpu: &Gpu,
    all_bytes: Vec<u8>,
    stream: &[(f64, f64)],
    chunk: usize,
    chunks: usize,
    split: usize,
) {
    let stft = Stft::<S>::new(&gpu.device, chunk).unwrap();
    let chunk_bytes = stft.chunk_bytes();

    let input = gpu.storage_buffer(all_bytes.len() as u64, "input");
    gpu.queue.write_buffer(&input, 0, &all_bytes);
    let output1 = gpu.storage_buffer(stft.output_size(split as u64), "output1");
    let output2 = gpu.storage_buffer(stft.output_size((chunks - split) as u64), "output2");
    let scratch = gpu.storage_buffer(stft.scratch_size(chunks as u64), "scratch");

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft part 1"),
        });
    stft.encode(
        input.slice(0..split as u64 * chunk_bytes),
        output1.slice(..),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    gpu.submit(encoder);

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft part 2"),
        });
    stft.encode(
        input.slice(split as u64 * chunk_bytes..),
        output2.slice(..),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    gpu.submit(encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&gpu.read(&output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&gpu.read(&output2)));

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
    let Some(gpu) = gpu() else { return };
    let chunk = 32usize;
    let chunks = 2usize;
    let input_offset = 256u64;
    let output_offset = 512u64;
    let scratch_offset = 256u64;

    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);
    let stft = Stft::<ComplexF32>::new(&gpu.device, chunk).unwrap();
    let chunk_bytes = stft.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    let output_size = stft.output_size(chunks as u64);
    let scratch_size = stft.scratch_size(chunks as u64);

    let input = gpu.storage_buffer(input_offset + input_size, "input");
    gpu.queue
        .write_buffer(&input, input_offset, bytemuck::cast_slice(&samples));
    let output = gpu.storage_buffer(output_offset + output_size, "output");
    let scratch = gpu.storage_buffer(scratch_offset + scratch_size, "scratch");

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft offsets"),
        });
    stft.encode(
        input.slice(input_offset..input_offset + input_size),
        output.slice(output_offset..output_offset + output_size),
        scratch.slice(scratch_offset..scratch_offset + scratch_size),
        &mut encoder,
    )
    .unwrap();
    gpu.submit(encoder);

    let raw = gpu.read(&output);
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
    let Some(gpu) = gpu() else { return };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let stft = Stft::<ComplexF32>::new(&gpu.device, chunk).unwrap();
    let input = gpu.storage_buffer(
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    gpu.queue
        .write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = gpu.storage_buffer(stft.output_size(chunks as u64), "output");
    let scratch = gpu.storage_buffer(stft.scratch_size(chunks as u64).max(4), "scratch");

    // Warm the overlap state with one run, then clear it and run again.
    for reset in [false, true] {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stft reset state"),
            });
        if reset {
            stft.reset_state(&mut encoder);
        }
        stft.encode(
            input.slice(..),
            output.slice(..),
            scratch.slice(..),
            &mut encoder,
        )
        .unwrap();
        gpu.submit(encoder);
    }

    let actual: Vec<f32> = bytemuck::cast_slice(&gpu.read(&output)).to_vec();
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
    let Some(gpu) = gpu() else { return };
    let chunk = 32usize;
    let chunks = 3usize;
    let samples = i8_samples(chunks * chunk * 2);
    let bytes = bytemuck::cast_slice(&samples).to_vec();

    let stft = Stft::<ComplexI8>::new(&gpu.device, chunk).unwrap();
    let input = gpu.storage_buffer(bytes.len() as u64, "input");
    gpu.queue.write_buffer(&input, 0, &bytes);
    let output = gpu.storage_buffer(stft.output_size(chunks as u64), "output");
    let scratch = gpu.storage_buffer(stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft input immutability"),
        });
    stft.encode(
        input.slice(..),
        output.slice(..),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    gpu.submit(encoder);

    assert_eq!(gpu.read(&input), bytes, "input buffer was modified");
}

#[test]
fn stft_validates_slices() {
    let Some(gpu) = gpu() else { return };
    let stft = Stft::<ComplexF32>::new(&gpu.device, 64).unwrap();
    let chunk_bytes = stft.chunk_bytes();
    let output_size = stft.output_size(1);
    let scratch_size = stft.scratch_size(1);

    let input = gpu.storage_buffer(chunk_bytes, "input");
    let output = gpu.storage_buffer(output_size, "output");
    let scratch = gpu.storage_buffer(scratch_size, "scratch");

    let encode = |input: wgpu::BufferSlice<'_>,
                  output: wgpu::BufferSlice<'_>,
                  scratch: wgpu::BufferSlice<'_>| {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("validation"),
            });
        stft.encode(input, output, scratch, &mut encoder)
    };

    let err = encode(
        input.slice(0..chunk_bytes - 4),
        output.slice(..),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InputSizeNotMultiple { .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        input.slice(..),
        output.slice(0..output_size - 4),
        scratch.slice(..),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::BufferSliceTooSmall { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        input.slice(..),
        output.slice(..),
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

    let err = encode(input.slice(..), output.slice(2..), scratch.slice(..)).unwrap_err();
    assert!(
        matches!(err, Error::MisalignedBufferSlice { name: "output", .. }),
        "unexpected error: {err}"
    );

    let unstorable = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("input without STORAGE"),
        size: chunk_bytes,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let err = encode(unstorable.slice(..), output.slice(..), scratch.slice(..)).unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "input", .. }),
        "unexpected error: {err}"
    );
}

#[test]
fn stft_rejects_too_many_frames() {
    let Some(gpu) = gpu() else { return };
    let max = gpu.device.limits().max_compute_workgroups_per_dimension;
    // Only run where the limit is small enough to exercise cheaply.
    if max > 1 << 20 {
        return;
    }
    let stft = Stft::<ComplexI8>::new(&gpu.device, 2).unwrap();
    let chunks = (u64::from(max) / 2 + 1) as usize;
    let input_bytes = chunks as u64 * stft.chunk_bytes();
    let input = gpu.storage_buffer(input_bytes, "input");
    let output = gpu.storage_buffer(stft.output_size(chunks as u64), "output");
    let scratch = gpu.storage_buffer(stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("too many frames"),
        });
    let err = stft
        .encode(
            input.slice(..),
            output.slice(..),
            scratch.slice(..),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::TooManyFrames { .. }),
        "unexpected error: {err}"
    );
}
