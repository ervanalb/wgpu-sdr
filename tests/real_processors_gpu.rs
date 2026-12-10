//! End-to-end tests for the real-input processors.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, RealChannelizer, RealStft, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

fn run_real_stft(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: usize,
    chunks: usize,
    samples: &[f32],
) -> Vec<f32> {
    assert_eq!(samples.len(), chunks * chunk);
    let mut stft = RealStft::new(device, chunk).expect("RealStft::new");
    let input = storage_buffer(device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft"),
    });
    stft.encode(
        device,
        TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
            .expect("input shape"),
        TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, chunk as u64, 1])
            .expect("output shape"),
        scratch.slice(..),
        &mut encoder,
    )
    .expect("encode");
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

fn assert_matches_stft(actual: &[f32], reference: &[(f64, f64)], chunk: usize, chunks: usize) {
    assert_eq!(actual.len(), reference.len() * 2);
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (i, &(re, im)) in reference.iter().enumerate() {
        let dr = (actual[2 * i] as f64 - re).abs();
        let di = (actual[2 * i + 1] as f64 - im).abs();
        let error = dr.max(di);
        if error > worst {
            worst = error;
            worst_at = i;
        }
    }
    assert!(
        worst < 1e-4,
        "chunk {chunk}, {chunks} chunks: max error {worst:e} at sample {worst_at} \
         (frame {}, bin {})",
        worst_at / chunk,
        worst_at % chunk
    );
}

#[test]
fn real_stft_matches_complex_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [4usize, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            let samples = f32_samples(chunks * chunk);
            let stream: Vec<(f64, f64)> = samples.iter().map(|&x| (x as f64, 0.0)).collect();
            let actual = run_real_stft(&device, &queue, chunk, chunks, &samples);
            let reference = reference_stft(&stream, chunk);
            assert_matches_stft(&actual, &reference, chunk, chunks);
        }
    }
}

#[test]
fn real_stft_preserves_overlap_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 32usize;
    let chunks = 5usize;
    let split = 4usize;
    let samples = f32_samples(chunks * chunk);
    let stream: Vec<(f64, f64)> = samples.iter().map(|&x| (x as f64, 0.0)).collect();

    let mut stft = RealStft::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output1 = storage_buffer(&device, stft.output_size(split as u64), "output1");
    let output2 = storage_buffer(
        &device,
        stft.output_size((chunks - split) as u64),
        "output2",
    );
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft part 1"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(
            input.slice(0..split as u64 * chunk as u64 * 4),
            [split as u64, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output1.slice(..), [2 * split as u64, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let remaining = (chunks - split) as u64;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real stft part 2"),
    });
    stft.encode(
        &device,
        TypedBufferSlice::new(
            input.slice(split as u64 * chunk as u64 * 4..),
            [remaining, chunk as u64, 1],
        )
        .unwrap(),
        TypedBufferSlice::new(output2.slice(..), [2 * remaining, chunk as u64, 1]).unwrap(),
        scratch.slice(..),
        &mut encoder,
    )
    .unwrap();
    submit(&device, &queue, encoder);

    let mut actual: Vec<f32> = bytemuck::cast_slice(&read(&device, &queue, &output1)).to_vec();
    actual.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&read(
        &device, &queue, &output2,
    )));
    let reference = reference_stft(&stream, chunk);
    assert_matches_stft(&actual, &reference, chunk, chunks);
}

#[test]
fn real_stft_reset_state_starts_a_new_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 16usize;
    let chunks = 3usize;
    let samples = f32_samples(chunks * chunk);
    let stream: Vec<(f64, f64)> = samples.iter().map(|&x| (x as f64, 0.0)).collect();

    let mut stft = RealStft::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let output = storage_buffer(&device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(&device, stft.scratch_size(chunks as u64), "scratch");

    for reset in [false, true] {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("real stft reset"),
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
    assert_matches_stft(&actual, &reference, chunk, chunks);
}

fn run_real_channelizer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut RealChannelizer,
    spectra: &[f32],
    width: usize,
    rows: usize,
) -> Vec<f32> {
    assert_eq!(spectra.len(), rows * width * 2);
    let input = storage_buffer(device, (rows * width * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(spectra));

    let output_size = processor.output_size(rows as u64);
    // A zero-size wgpu buffer is awkward; the shaped region is empty either way.
    let output = storage_buffer(device, output_size.max(4), "output");
    let scratch_size = processor.scratch_size(rows as u64).max(8);
    let scratch0 = storage_buffer(device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(device, scratch_size, "scratch1");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real channelizer"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, width as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(
                output.slice(..),
                [
                    processor.output_chunks(rows as u64),
                    processor.output_chunk() as u64,
                    1,
                ],
            )
            .expect("output shape"),
            [scratch0.slice(..), scratch1.slice(..)],
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let raw = read(device, queue, &output);
    bytemuck::cast_slice::<u8, f32>(&raw[..output_size as usize]).to_vec()
}

/// Host reference for the real channelizer: the real part of the complex
/// channelizer's stream, with real carry and overlap state.
#[allow(clippy::too_many_arguments)]
fn reference_real_channelizer(
    spectra: &[Complex<f64>],
    input_width: usize,
    start_bin: usize,
    n_bins: usize,
    left_pad: usize,
    right_pad: usize,
    output_chunk: usize,
    carry: &[f64],
    overlap: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let carry_complex: Vec<Complex<f64>> = carry.iter().map(|&r| Complex::new(r, 0.0)).collect();
    let overlap_complex: Vec<Complex<f64>> =
        overlap.iter().map(|&r| Complex::new(r, 0.0)).collect();
    let (out, new_carry, new_overlap) = reference_channelizer(
        spectra,
        input_width,
        start_bin,
        n_bins,
        left_pad,
        right_pad,
        output_chunk,
        &carry_complex,
        &overlap_complex,
    );
    (
        out.iter().map(|c| c.re).collect(),
        new_carry.iter().map(|c| c.re).collect(),
        new_overlap.iter().map(|c| c.re).collect(),
    )
}

fn assert_f64_close(actual: &[f32], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (index, &value) in expected.iter().enumerate() {
        let error = (actual[index] as f64 - value).abs();
        if error > worst {
            worst = error;
            worst_at = index;
        }
    }
    assert!(
        worst < 5e-3,
        "{label}: max error {worst:e} at sample {worst_at}"
    );
}

fn real_zeros(count: usize) -> Vec<f64> {
    vec![0.0; count]
}

#[test]
fn real_channelizer_matches_host_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // Random complex spectra, which exercises the real projection of a
    // non-Hermitian input.
    let configs = [
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize, 6usize),
        (128, 64, 40, 0, 0, 8, 8),
        (32, 0, 32, 0, 0, 32, 6),
        (50, 3, 17, 5, 4, 11, 10),
        (96, 40, 9, 11, 12, 5, 8),
        (40, 18, 9, 3, 2, 7, 4),
        // Smallest supported transform: K = 4, half = 2.
        (16, 6, 2, 1, 1, 4, 4),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor =
            RealChannelizer::new(&device, start, n_bins, left, right, output_chunk).unwrap();
        let actual = run_real_channelizer(&device, &queue, &mut processor, &samples, width, rows);

        let k = left + n_bins + right;
        let (expected, _, _) = reference_real_channelizer(
            &complex_f64(&samples),
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &[],
            &real_zeros(k),
        );
        assert_f64_close(
            &actual,
            &expected,
            &format!("w={width} start={start} n={n_bins} l={left} r={right} m={output_chunk}"),
        );
    }
}

#[test]
fn real_channelizer_preserves_state_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 2, 4];
    let k = left + n_bins + right;

    let samples = f32_samples(rows * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk).unwrap();

    let mut carry: Vec<f64> = Vec::new();
    let mut overlap = real_zeros(k);
    let mut offset = 0usize;
    let mut combined = Vec::new();

    for (part_index, &part) in parts.iter().enumerate() {
        let call_samples = &samples[offset * width * 2..(offset + part) * width * 2];
        let actual =
            run_real_channelizer(&device, &queue, &mut processor, call_samples, width, part);
        let (expected, new_carry, new_overlap) = reference_real_channelizer(
            &spectra[offset * width..(offset + part) * width],
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &carry,
            &overlap,
        );
        assert_f64_close(&actual, &expected, &format!("part {part_index}"));
        combined.extend_from_slice(&actual);
        carry = new_carry;
        overlap = new_overlap;
        offset += part;
    }

    let (whole, _, _) = reference_real_channelizer(
        &spectra,
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        &[],
        &real_zeros(k),
    );
    assert_f64_close(&combined, &whole, "combined calls");
}

#[test]
fn real_channelizer_accumulates_a_remainder_across_short_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (32usize, 0usize, 32usize, 0usize, 0usize, 100usize);
    let rows_per_call = 2usize;
    let calls = 4usize;
    let k = n_bins;

    let samples = f32_samples(calls * rows_per_call * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk).unwrap();

    let mut carry: Vec<f64> = Vec::new();
    let mut overlap = real_zeros(k);
    let mut combined = Vec::new();

    for call in 0..calls {
        let offset = call * rows_per_call;
        let call_samples = &samples[offset * width * 2..(offset + rows_per_call) * width * 2];
        let actual = run_real_channelizer(
            &device,
            &queue,
            &mut processor,
            call_samples,
            width,
            rows_per_call,
        );
        let (expected, new_carry, new_overlap) = reference_real_channelizer(
            &spectra[offset * width..(offset + rows_per_call) * width],
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &carry,
            &overlap,
        );
        assert_f64_close(&actual, &expected, &format!("short call {call}"));
        combined.extend_from_slice(&actual);
        carry = new_carry;
        overlap = new_overlap;
    }

    assert_eq!(combined.len(), output_chunk);
    let (whole, _, _) = reference_real_channelizer(
        &spectra,
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        &[],
        &real_zeros(k),
    );
    assert_f64_close(&combined, &whole, "combined short calls");
}

#[test]
fn real_stft_and_channelizer_reconstruct_real_samples() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 8usize;
    let samples = f32_samples(chunks * chunk);

    // real -> complex spectra -> real, full band.
    let spectra = run_real_stft(&device, &queue, chunk, chunks, &samples);
    let mut processor = RealChannelizer::new(&device, 0, chunk, 0, 0, chunk).unwrap();
    let rows = 2 * chunks;
    let output = run_real_channelizer(&device, &queue, &mut processor, &spectra, chunk, rows);

    // One chunk of delay: the first output chunk is the implicit silence
    // prefix, each later chunk is the previous input chunk, and the last input
    // chunk is still pending.
    assert_eq!(output.len(), chunks * chunk);
    for (index, &value) in output.iter().take(chunk).enumerate() {
        assert!(
            (value as f64).abs() < 5e-3,
            "first chunk should be silent, sample {index} is {value}"
        );
    }
    for j in 1..chunks {
        for index in 0..chunk {
            let got = output[j * chunk + index] as f64;
            let expected = samples[(j - 1) * chunk + index] as f64;
            assert!(
                (got - expected).abs() < 5e-3,
                "chunk {j}, sample {index}: got {got} expected {expected}"
            );
        }
    }
}

#[test]
fn real_channelizer_validates_configuration_and_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };

    // Odd transform length and too-short transforms are rejected.
    for (left, n_bins, right) in [(1usize, 2usize, 0usize), (0, 2, 0), (0, 1, 1)] {
        let err = RealChannelizer::new(&device, 0, n_bins, left, right, 8).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { .. }),
            "l={left} n={n_bins} r={right}: unexpected error {err}"
        );
    }

    let width = 16usize;
    let rows = 4usize;
    let (start, n_bins, left, right, output_chunk) = (10usize, 4usize, 2usize, 2usize, 8usize);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk).unwrap();
    let chunks = processor.output_chunks(rows as u64);
    let output_size = processor.output_size(rows as u64);
    let scratch_size = processor.scratch_size(rows as u64);

    let input = storage_buffer(&device, (width * rows * 8) as u64, "input");
    // Extra room lets the wrong-shape case construct its typed slice.
    let output = storage_buffer(
        &device,
        output_size.max((chunks + 1) * output_chunk as u64 * 4),
        "output",
    );
    let scratch0 = storage_buffer(&device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(&device, scratch_size, "scratch1");

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, f32>,
                      scratch: [wgpu::BufferSlice<'_>; 2]| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("validation"),
        });
        processor.encode(&device, input, output, scratch, &mut encoder)
    };

    let input_shape = [rows as u64, width as u64, 1];
    let output_shape = [chunks, output_chunk as u64, 1];

    // An odd number of rows cannot be paired.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [3, width as u64, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), [0, output_chunk as u64, 1]).unwrap(),
        [scratch0.slice(..), scratch1.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::OddRowCount { rows: 3 }),
        "unexpected error: {err}"
    );

    // Scratch slices must come from distinct buffers.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [scratch0.slice(..), scratch0.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::ScratchBuffersAlias),
        "unexpected error: {err}"
    );

    // Wrong output shape.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), [chunks + 1, output_chunk as u64, 1]).unwrap(),
        [scratch0.slice(..), scratch1.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );
}
