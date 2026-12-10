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
        TypedBufferSlice::new(
            output.slice(..),
            [2 * chunks as u64, (chunk / 2 + 1) as u64, 1],
        )
        .expect("output shape"),
        scratch.slice(..),
        &mut encoder,
    )
    .expect("encode");
    submit(device, queue, encoder);
    bytemuck::cast_slice(&read(device, queue, &output)).to_vec()
}

/// Compare the natural-order one-sided output with the DC-centered full
/// reference produced by [`reference_stft`].
fn assert_matches_stft(actual: &[f32], reference: &[(f64, f64)], chunk: usize, chunks: usize) {
    let half = chunk / 2;
    let bins = half + 1;
    let frames = chunks * 2;
    assert_eq!(actual.len(), frames * bins * 2);
    assert_eq!(reference.len(), frames * chunk);

    let mut worst = 0.0f64;
    let mut worst_at = (0, 0);
    for frame in 0..frames {
        for k in 0..bins {
            // The reference is DC-centered: natural bin k lives at (k + half)
            // modulo chunk.
            let natural = (k + half) % chunk;
            let expected = reference[frame * chunk + natural];
            let index = (frame * bins + k) * 2;
            let error = (actual[index] as f64 - expected.0)
                .abs()
                .max((actual[index + 1] as f64 - expected.1).abs());
            if error > worst {
                worst = error;
                worst_at = (frame, k);
            }
        }
    }
    assert!(
        worst < 1e-4,
        "chunk {chunk}, {chunks} chunks: max error {worst:e} at frame {}, bin {}",
        worst_at.0,
        worst_at.1
    );
}

fn real_stream(samples: &[f32]) -> Vec<(f64, f64)> {
    samples.iter().map(|&x| (x as f64, 0.0)).collect()
}

#[test]
fn real_stft_matches_complex_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    for chunk in [4usize, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for chunks in [1usize, 3] {
            let samples = f32_samples(chunks * chunk);
            let actual = run_real_stft(&device, &queue, chunk, chunks, &samples);
            let reference = reference_stft(&real_stream(&samples), chunk);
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
    let stream = real_stream(&samples);

    let mut stft = RealStft::new(&device, chunk).unwrap();
    let input = storage_buffer(&device, (chunks * chunk * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let bins = (chunk / 2 + 1) as u64;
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
        TypedBufferSlice::new(output1.slice(..), [2 * split as u64, bins, 1]).unwrap(),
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
        TypedBufferSlice::new(output2.slice(..), [2 * remaining, bins, 1]).unwrap(),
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
    let stream = real_stream(&samples);
    let bins = (chunk / 2 + 1) as u64;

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
            TypedBufferSlice::new(output.slice(..), [2 * chunks as u64, bins, 1]).unwrap(),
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

/// Host reference for the one-sided real channelizer.
///
/// `spectra` holds `rows * width` complex one-sided bins. `carry` and `overlap`
/// are the real persistent state from earlier calls (`overlap` has `K`
/// entries). Returns the output rows, the new remainder, and the new overlap.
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
    use rustfft::FftPlanner;

    let one_sided = left_pad + n_bins + right_pad;
    let half = one_sided - 1;
    let k = 2 * half;
    assert_eq!(overlap.len(), k);
    let rows = spectra.len() / input_width;
    assert!(rows.is_multiple_of(2), "rows must be even");

    let mut planner = FftPlanner::<f64>::new();
    let inverse = planner.plan_fft_inverse(k);
    let transform = |row: usize| {
        let mut full = vec![Complex::new(0.0, 0.0); k];
        for j in 0..n_bins {
            full[left_pad + j] = spectra[row * input_width + start_bin + j];
        }
        // Hermitian extension: DC and Nyquist are real, the upper half mirrors
        // the lower half.
        full[0] = Complex::new(full[0].re, 0.0);
        full[half] = Complex::new(full[half].re, 0.0);
        for j in 1..half {
            full[k - j] = full[j].conj();
        }
        inverse.process(&mut full);
        full.iter().map(|c| c.re).collect::<Vec<f64>>()
    };

    let mut pending = overlap[..half].to_vec();
    let mut earlier = overlap[half..].to_vec();
    let mut stream: Vec<f64> = carry.to_vec();

    for pair in 0..rows / 2 {
        let first = transform(2 * pair);
        let second = transform(2 * pair + 1);

        stream.extend_from_slice(&pending);
        for index in 0..half {
            stream.push(earlier[index] + first[index]);
        }
        for index in 0..half {
            pending[index] = first[half + index] + second[index];
            earlier[index] = second[half + index];
        }
    }

    let mut new_overlap = pending;
    new_overlap.extend_from_slice(&earlier);

    let chunks = stream.len() / output_chunk;
    let split = chunks * output_chunk;
    let output = stream[..split].to_vec();
    let new_carry = stream[split..].to_vec();
    (output, new_carry, new_overlap)
}

fn assert_close(actual: &[f32], expected: &[f64], label: &str) {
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

fn zeros(count: usize) -> Vec<f64> {
    vec![0.0; count]
}

#[test]
fn real_channelizer_matches_host_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // (width, start, n_bins, left, right, output_chunk, rows); rows even.
    let configs = [
        (64usize, 0usize, 20usize, 7usize, 7usize, 16usize, 6usize),
        (128, 10, 40, 0, 0, 8, 8),
        (32, 0, 17, 0, 0, 32, 6),
        (50, 3, 17, 5, 4, 11, 10),
        (96, 40, 9, 11, 12, 5, 8),
        (40, 18, 9, 3, 2, 7, 4),
        // Smallest supported synthesis lattice: S = 3 (K = 4).
        (16, 6, 2, 1, 0, 4, 4),
        (16, 6, 2, 1, 1, 4, 4),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor =
            RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, 1.0).unwrap();
        let actual = run_real_channelizer(&device, &queue, &mut processor, &samples, width, rows);

        let one_sided = left + n_bins + right;
        let k = 2 * (one_sided - 1);
        let (expected, _, _) = reference_real_channelizer(
            &complex_f64(&samples),
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &[],
            &zeros(k),
        );
        assert_close(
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
        (64usize, 0usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 2, 4];
    let one_sided = left + n_bins + right;
    let k = 2 * (one_sided - 1);

    let samples = f32_samples(rows * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, 1.0).unwrap();

    let mut carry: Vec<f64> = Vec::new();
    let mut overlap = zeros(k);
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
        assert_close(&actual, &expected, &format!("part {part_index}"));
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
        &zeros(k),
    );
    assert_close(&combined, &whole, "combined calls");
}

#[test]
fn real_channelizer_accumulates_a_remainder_across_short_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (32usize, 0usize, 17usize, 0usize, 0usize, 100usize);
    let rows_per_call = 2usize;
    let calls = 4usize;
    let one_sided = left + n_bins + right;
    let k = 2 * (one_sided - 1);

    let samples = f32_samples(calls * rows_per_call * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, 1.0).unwrap();

    let mut carry: Vec<f64> = Vec::new();
    let mut overlap = zeros(k);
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
        assert_close(&actual, &expected, &format!("short call {call}"));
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
        &zeros(k),
    );
    assert_close(&combined, &whole, "combined short calls");
}

#[test]
fn real_stft_and_channelizer_reconstruct_real_samples() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 8usize;
    let samples = f32_samples(chunks * chunk);

    // real -> one-sided spectra -> real, full band.
    let spectra = run_real_stft(&device, &queue, chunk, chunks, &samples);
    let bins = chunk / 2 + 1;
    let mut processor = RealChannelizer::new(&device, 0, bins, 0, 0, chunk, 1.0).unwrap();
    let rows = 2 * chunks;
    let output = run_real_channelizer(&device, &queue, &mut processor, &spectra, bins, rows);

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

    // A one-sided synthesis lattice shorter than 3 bins is rejected.
    for (left, n_bins, right) in [(0usize, 2usize, 0usize), (0, 1, 1), (1, 0, 0)] {
        let err = RealChannelizer::new(&device, 0, n_bins, left, right, 8, 1.0).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { .. }),
            "l={left} n={n_bins} r={right}: unexpected error {err}"
        );
    }
    // Odd lengths are fine now that the layout is one-sided.
    assert!(RealChannelizer::new(&device, 0, 2, 0, 1, 8, 1.0).is_ok());

    let width = 16usize;
    let rows = 4usize;
    let (start, n_bins, left, right, output_chunk) = (10usize, 4usize, 2usize, 2usize, 8usize);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, 1.0).unwrap();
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

/// Reconstruct the full pre-resampling stream produced across `parts` calls.
#[allow(clippy::too_many_arguments)]
fn reference_real_produced(
    spectra: &[Complex<f64>],
    width: usize,
    start: usize,
    n_bins: usize,
    left: usize,
    right: usize,
    output_chunk: usize,
    parts: &[usize],
) -> Vec<f64> {
    let one_sided = left + n_bins + right;
    let k = 2 * (one_sided - 1);
    let mut previous_carry: Vec<f64> = Vec::new();
    let mut overlap = zeros(k);
    let mut produced = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        let (output, carry, new_overlap) = reference_real_channelizer(
            &spectra[offset * width..(offset + part) * width],
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &previous_carry,
            &overlap,
        );
        let mut full = output;
        full.extend_from_slice(&carry);
        produced.extend_from_slice(&full[previous_carry.len()..]);
        previous_carry = carry;
        overlap = new_overlap;
        offset += part;
    }
    produced
}

/// Catmull-Rom resampling matching the GPU kernel, with zeros before index 0.
fn cubic_resample_real(stream: &[f64], rate: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut m = 0usize;
    loop {
        let position = m as f64 * rate;
        if position >= stream.len() as f64 - 2.0 - 1e-3 {
            break;
        }
        let j = position.floor();
        let f = position - j;
        let j = j as isize;
        let tap = |index: isize| {
            if index < 0 || index as usize >= stream.len() {
                0.0
            } else {
                stream[index as usize]
            }
        };
        let p0 = tap(j - 1);
        let p1 = tap(j);
        let p2 = tap(j + 1);
        let p3 = tap(j + 2);
        let f2 = f * f;
        let f3 = f2 * f;
        out.push(
            0.5 * (p1 * 2.0
                + (p2 - p0) * f
                + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * f2
                + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * f3),
        );
        m += 1;
    }
    out
}

fn assert_resampled_real(actual: &[f32], expected: &[f64], label: &str) {
    assert!(
        actual.len() <= expected.len(),
        "{label}: {} emitted samples but only {} in the reference",
        actual.len(),
        expected.len()
    );
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (index, &value) in expected.iter().take(actual.len()).enumerate() {
        let error = (actual[index] as f64 - value).abs();
        if error > worst {
            worst = error;
            worst_at = index;
        }
    }
    assert!(
        worst < 5e-3,
        "{label}: max error {worst:e} at resampled sample {worst_at}"
    );
}

#[allow(clippy::too_many_arguments)]
fn expected_real_resampled(
    samples: &[f32],
    width: usize,
    start: usize,
    n_bins: usize,
    left: usize,
    right: usize,
    output_chunk: usize,
    parts: &[usize],
    rate: f64,
) -> Vec<f64> {
    let produced = reference_real_produced(
        &complex_f64(samples),
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        parts,
    );
    cubic_resample_real(&produced, rate)
}

#[test]
fn real_channelizer_resamples_the_output() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // (width, start, n_bins, left, right, output_chunk, rows, rate)
    let configs = [
        (
            64usize, 0usize, 20usize, 7usize, 7usize, 16usize, 6usize, 0.5f64,
        ),
        (128, 10, 40, 0, 0, 8, 8, 1.3),
        (32, 0, 17, 0, 0, 32, 6, 2.5),
        (50, 3, 17, 5, 4, 11, 10, 0.75),
        (96, 40, 9, 11, 12, 5, 8, 1.7),
        (40, 18, 9, 3, 2, 7, 4, 0.999),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows, rate) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor =
            RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, rate).unwrap();
        let actual = run_real_channelizer(&device, &queue, &mut processor, &samples, width, rows);
        let expected = expected_real_resampled(
            &samples,
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &[rows],
            rate,
        );
        assert_resampled_real(
            &actual,
            &expected,
            &format!("rate={rate} w={width} n={n_bins}"),
        );
    }
}

#[test]
fn real_channelizer_resample_phase_continues_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 0usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 2, 4];
    let rate = 0.7f64;

    let samples = f32_samples(rows * width * 2);
    let mut processor =
        RealChannelizer::new(&device, start, n_bins, left, right, output_chunk, rate).unwrap();

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in &parts {
        let call_samples = &samples[offset * width * 2..(offset + part) * width * 2];
        let actual =
            run_real_channelizer(&device, &queue, &mut processor, call_samples, width, part);
        combined.extend_from_slice(&actual);
        offset += part;
    }

    let expected = expected_real_resampled(
        &samples,
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        &parts,
        rate,
    );
    assert_resampled_real(&combined, &expected, "resampled calls");
}

#[test]
fn real_channelizer_rejects_invalid_rates() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for rate in [0.0f64, -1.0, f64::NAN, f64::INFINITY] {
        let err = RealChannelizer::new(&device, 0, 3, 0, 0, 8, rate).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { name: "rate", .. }),
            "rate {rate}: unexpected error {err}"
        );
    }
}
