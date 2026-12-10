//! End-to-end reassigned spectrogram tests on a real (or software) wgpu
//! adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{
    Complex, Error, ReassignedBin, ReassignedSpectrogram, Stft, TypedBufferSlice, TypedElement,
};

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
    let mut processor = ReassignedSpectrogram::<f32>::new(device, chunk).expect("new");
    check_reassigned(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

fn i8_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize) {
    let samples = i8_samples(chunks * chunk * 2);
    let stream = stream_i8(&samples);
    let mut processor = ReassignedSpectrogram::<i8>::new(device, chunk).expect("new");
    check_reassigned(
        device,
        queue,
        &mut processor,
        chunk,
        chunks,
        bytemuck::cast_slice(&samples),
        &stream,
    );
}

#[test]
fn reassigned_complex_f32_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            f32_case(&device, &queue, chunk, chunks);
        }
    }
}

#[test]
fn reassigned_complex_i8_all_chunk_sizes() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            i8_case(&device, &queue, chunk, chunks);
        }
    }
}

/// A steady complex tone at a fractional bin must reassign back to its true
/// frequency, with no time adjustment.
fn tone_case(device: &wgpu::Device, queue: &wgpu::Queue, chunk: usize, chunks: usize, f0: f64) {
    let mut samples = Vec::with_capacity(chunks * chunk * 2);
    for i in 0..chunks * chunk {
        let phase = std::f64::consts::TAU * f0 * i as f64 / chunk as f64;
        samples.push(phase.cos() as f32);
        samples.push(phase.sin() as f32);
    }

    let mut processor = ReassignedSpectrogram::<f32>::new(device, chunk).unwrap();
    let input = storage_buffer(
        device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(device, processor.output_size(chunks as u64), "output");
    let scratch = scratch_buffers(device, processor.scratch_size(chunks as u64), 4, "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned tone"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<ReassignedBin>::new(
                output.slice(..),
                [2 * chunks as u64, chunk as u64, 1],
            )
            .unwrap(),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);

    let raw = read(device, queue, &output);
    let cells: &[f32] = bytemuck::cast_slice(&raw);

    let half = chunk / 2;
    let expected = (f0 + half as f64).rem_euclid(chunk as f64);
    // Frame 0 is half silence by construction.
    for frame in 1..2 * chunks {
        let base = frame * chunk;
        let (bin, _power) = (0..chunk)
            .map(|bin| (bin, cells[(base + bin) * 3]))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        let cell = base + bin;

        let reassigned = (bin as f64 + cells[cell * 3 + 2] as f64).rem_euclid(chunk as f64);
        let distance = (reassigned - expected).rem_euclid(chunk as f64);
        let distance = distance.min(chunk as f64 - distance);
        assert!(
            distance < 0.02,
            "chunk {chunk}, frame {frame}: tone at {f0} reassigned to {reassigned}, \
             expected {expected}"
        );

        let time_adjustment = cells[cell * 3 + 1] as f64;
        assert!(
            time_adjustment.abs() < 0.05,
            "chunk {chunk}, frame {frame}: steady tone has time adjustment {time_adjustment}"
        );
    }
}

#[test]
fn reassigned_recovers_fractional_tones() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [64usize, 256] {
        for f0 in [7.3, -3.6, 0.25] {
            tone_case(&device, &queue, chunk, 4, f0);
        }
    }
}

#[test]
fn reassigned_uses_and_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize; // keeps the second slice 256-byte aligned

    let f32_samples = f32_samples(chunks * chunk * 2);
    let f32_stream = stream_f32(&f32_samples);
    let mut f32_processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut f32_processor,
        bytemuck::cast_slice(&f32_samples).to_vec(),
        &f32_stream,
        (chunk, chunks, split),
    );

    let i8_samples = i8_samples(chunks * chunk * 2);
    let i8_stream = stream_i8(&i8_samples);
    let mut i8_processor = ReassignedSpectrogram::<i8>::new(&device, chunk).unwrap();
    state_continuation(
        &device,
        &queue,
        &mut i8_processor,
        bytemuck::cast_slice(&i8_samples).to_vec(),
        &i8_stream,
        (chunk, chunks, split),
    );
}

fn state_continuation<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut ReassignedSpectrogram<T>,
    all_bytes: Vec<u8>,
    stream: &[(f64, f64)],
    dims: (usize, usize, usize),
) where
    Complex<T>: TypedElement,
{
    let (chunk, chunks, split) = dims;
    let chunk_bytes = processor.chunk_bytes();

    let input = storage_buffer(device, all_bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &all_bytes);
    let output1 = storage_buffer(device, processor.output_size(split as u64), "output1");
    let output2 = storage_buffer(
        device,
        processor.output_size((chunks - split) as u64),
        "output2",
    );
    let scratch = scratch_buffers(device, processor.scratch_size(chunks as u64), 4, "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned part 1"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(
                input.slice(0..split as u64 * chunk_bytes),
                [split as u64, chunk as u64, 1],
            )
            .unwrap(),
            TypedBufferSlice::<ReassignedBin>::new(
                output1.slice(..),
                [2 * split as u64, chunk as u64, 1],
            )
            .unwrap(),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);

    let remaining = (chunks - split) as u64;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned part 2"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(
                input.slice(split as u64 * chunk_bytes..),
                [remaining, chunk as u64, 1],
            )
            .unwrap(),
            TypedBufferSlice::<ReassignedBin>::new(
                output2.slice(..),
                [2 * remaining, chunk as u64, 1],
            )
            .unwrap(),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .unwrap();
    submit(device, queue, encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&read(device, queue, &output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&read(
        device, queue, &output2,
    )));

    let reference = reference_reassigned(stream, chunk);
    assert_reassigned_close(&actual, &reference, chunk, chunks);
}

#[test]
fn reassigned_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);
    let stream = stream_f32(&samples);

    let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = scratch_buffers(&device, processor.scratch_size(chunks as u64), 4, "scratch");

    // Warm the overlap state with one run, then clear it and run again.
    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("reassigned reset state"),
        });
        if reset {
            processor.reset_state(&mut encoder);
        }
        processor
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
                TypedBufferSlice::<ReassignedBin>::new(
                    output.slice(..),
                    [2 * chunks as u64, chunk as u64, 1],
                )
                .unwrap(),
                scratch_slices(&scratch),
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);
    }

    let actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    let reference = reference_reassigned(&stream, chunk);
    assert_reassigned_close(&actual, &reference, chunk, chunks);
}

#[test]
fn reassigned_does_not_mutate_the_input() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 3usize;
    let samples = i8_samples(chunks * chunk * 2);
    let bytes = bytemuck::cast_slice(&samples).to_vec();

    let mut processor = ReassignedSpectrogram::<i8>::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, bytes.len() as u64, "input");
    queue.write_buffer(&input, 0, &bytes);
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = scratch_buffers(&device, processor.scratch_size(chunks as u64), 4, "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned input immutability"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<ReassignedBin>::new(
                output.slice(..),
                [2 * chunks as u64, chunk as u64, 1],
            )
            .unwrap(),
            scratch_slices(&scratch),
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
fn reassigned_validates_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    let mut processor = ReassignedSpectrogram::<f32>::new(&device, 64).unwrap();
    let chunk_bytes = processor.chunk_bytes();
    let output_size = processor.output_size(1);
    let scratch_size = processor.scratch_size(1);

    let input = storage_buffer(&device, chunk_bytes, "input");
    // Two extra bytes let the misalignment check use the same buffer.
    let output = storage_buffer(&device, output_size + 2, "output");
    let scratch = scratch_buffers(&device, scratch_size, 4, "scratch");

    let input_shape = [1, 64, 1];
    let output_shape = [2, 64, 1];

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, ReassignedBin>,
                      scratch: [wgpu::BufferSlice<'_>; 4]| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("validation"),
        });
        processor.encode(&device, input, output, scratch, &mut encoder)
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
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), [output_size / 12, 1, 1]).unwrap(),
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );

    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [
            scratch[0].slice(0..scratch_size - 4),
            scratch[1].slice(..),
            scratch[2].slice(..),
            scratch[3].slice(..),
        ],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::BufferSliceTooSmall {
                name: "scratch[0]",
                ..
            }
        ),
        "unexpected error: {err}"
    );

    // Same byte length, but a misaligned start.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(2..2 + output_size), output_shape).unwrap(),
        scratch_slices(&scratch),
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
        scratch_slices(&scratch),
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "input", .. }),
        "unexpected error: {err}"
    );

    // Scratch buffers must be distinct.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(0..output_size), output_shape).unwrap(),
        [
            scratch[0].slice(..),
            scratch[0].slice(..),
            scratch[2].slice(..),
            scratch[3].slice(..),
        ],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::ScratchBuffersAlias),
        "unexpected error: {err}"
    );
}

/// For an impulse at global sample `position`, every windowed frame that sees
/// it has the same group-delay adjustment, so the reassigned time must land
/// exactly on the impulse.
#[test]
fn reassigned_impulse_time_lands_on_the_impulse() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 4usize;

    for position in [5usize, 17, 67, 130, 200] {
        let mut samples = vec![0.0f32; chunks * chunk * 2];
        samples[position * 2] = 1.0;

        let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
        let input = storage_buffer(
            &device,
            bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
            "input",
        );
        queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
        let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
        let scratch = scratch_buffers(&device, processor.scratch_size(chunks as u64), 4, "scratch");

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("reassigned impulse"),
        });
        processor
            .encode(
                &device,
                TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
                TypedBufferSlice::<ReassignedBin>::new(
                    output.slice(..),
                    [2 * chunks as u64, chunk as u64, 1],
                )
                .unwrap(),
                scratch_slices(&scratch),
                &mut encoder,
            )
            .unwrap();
        submit(&device, &queue, encoder);

        let raw = read(&device, &queue, &output);
        let cells: &[f32] = bytemuck::cast_slice(&raw);

        for frame in 0..2 * chunks {
            let nominal_time = frame as f64 * chunk as f64 / 2.0;
            for bin in 0..chunk {
                let cell = frame * chunk + bin;
                let power = cells[cell * 3] as f64;
                if power <= 1e-6 {
                    continue;
                }
                let reassigned_time = nominal_time + cells[cell * 3 + 1] as f64;
                assert!(
                    (reassigned_time - position as f64).abs() < 1e-2,
                    "impulse at {position}, frame {frame}, bin {bin}: reassigned to \
                     {reassigned_time}"
                );
            }
        }
    }
}

/// The first cell entry is defined to be the squared magnitude of the STFT
/// output, so the two processors must agree on it.
#[test]
fn reassigned_power_matches_stft() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk * 2);

    let input = storage_buffer(
        &device,
        bytemuck::cast_slice::<f32, u8>(&samples).len() as u64,
        "input",
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));

    let mut stft = Stft::<f32>::new(&device, chunk).unwrap();
    let stft_output = storage_buffer(&device, stft.output_size(chunks as u64), "stft output");
    let stft_scratch = storage_buffer(
        &device,
        stft.scratch_size(chunks as u64).max(4),
        "stft scratch",
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft reference"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
        TypedBufferSlice::new(stft_output.slice(..), [2 * chunks as u64, chunk as u64, 1]).unwrap(),
        stft_scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let mut processor = ReassignedSpectrogram::<f32>::new(&device, chunk).unwrap();
    let output = storage_buffer(&device, processor.output_size(chunks as u64), "output");
    let scratch = scratch_buffers(&device, processor.scratch_size(chunks as u64), 4, "scratch");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned power"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1]).unwrap(),
            TypedBufferSlice::<ReassignedBin>::new(
                output.slice(..),
                [2 * chunks as u64, chunk as u64, 1],
            )
            .unwrap(),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let spectra: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &stft_output)).to_vec();
    let cells: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output)).to_vec();
    assert_eq!(cells.len(), 2 * chunks * chunk * 3);

    for cell in 0..2 * chunks * chunk {
        let expected = spectra[2 * cell].powi(2) + spectra[2 * cell + 1].powi(2);
        let actual = cells[3 * cell];
        assert!(
            (actual - expected).abs() <= 1e-6 + 1e-4 * expected.abs(),
            "cell {cell}: power {actual:e} vs STFT magnitude squared {expected:e}"
        );
    }
}
