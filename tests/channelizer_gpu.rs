//! End-to-end channelizer tests on a real (or software) wgpu adapter.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Channelizer, Complex, Error, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

/// Run one channelizer call and return the emitted interleaved `f32`s.
fn run_channelizer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut Channelizer,
    spectra: &[f32],
    width: usize,
    rows: usize,
) -> Vec<f32> {
    assert_eq!(spectra.len(), rows * width * 2);

    let input = storage_buffer(device, (rows * width * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(spectra));

    let chunks = processor.output_chunks(rows as u64);
    let output_size = processor.output_size(rows as u64);
    // A zero-size wgpu buffer is awkward; the shaped region is empty either way.
    let output = storage_buffer(device, output_size.max(8), "output");
    let scratch_size = processor.scratch_size(rows as u64);
    let scratch0 = storage_buffer(device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(device, scratch_size, "scratch1");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("channelizer"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [rows as u64, width as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::new(
                output.slice(..),
                [chunks, u64::from(processor.output_chunk()), 1],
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

fn assert_close(actual: &[f32], expected: &[Complex<f64>], label: &str) {
    assert_eq!(actual.len(), expected.len() * 2, "{label}: length");
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (index, value) in expected.iter().enumerate() {
        let error = (actual[2 * index] as f64 - value.re)
            .abs()
            .max((actual[2 * index + 1] as f64 - value.im).abs());
        if error > worst {
            worst = error;
            worst_at = index;
        }
    }
    assert!(
        worst < 5e-3,
        "{label}: max error {worst:e} at complex sample {worst_at}"
    );
}

fn zeros(count: usize) -> Vec<Complex<f64>> {
    vec![Complex::new(0.0, 0.0); count]
}

#[test]
fn channelizer_matches_the_host_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };

    // (width, start, n_bins, left, right, output_chunk, rows); rows even.
    let configs = [
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize, 6usize),
        (128, 64, 40, 0, 0, 8, 8),
        (32, 0, 32, 0, 0, 32, 6),
        (50, 3, 17, 5, 4, 11, 10),
        (96, 40, 9, 11, 12, 5, 8),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor =
            Channelizer::new(&device, start, n_bins, left, right, output_chunk, 0.0, 1.0).unwrap();
        let actual = run_channelizer(&device, &queue, &mut processor, &samples, width, rows);

        let k = left + n_bins + right;
        let (expected, _, _) = reference_channelizer(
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
fn channelizer_preserves_carry_and_overlap_across_calls() {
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
        Channelizer::new(&device, start, n_bins, left, right, output_chunk, 0.0, 1.0).unwrap();

    let mut reference_carry: Vec<Complex<f64>> = Vec::new();
    let mut reference_overlap = zeros(k);
    let mut offset = 0usize;
    let mut combined = Vec::new();

    for (part_index, &part) in parts.iter().enumerate() {
        let call_samples = &samples[offset * width * 2..(offset + part) * width * 2];
        let actual = run_channelizer(&device, &queue, &mut processor, call_samples, width, part);
        let (expected, carry, overlap) = reference_channelizer(
            &spectra[offset * width..(offset + part) * width],
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &reference_carry,
            &reference_overlap,
        );
        assert_close(&actual, &expected, &format!("part {part_index}"));
        combined.extend_from_slice(&actual);
        reference_carry = carry;
        reference_overlap = overlap;
        offset += part;
    }

    // The concatenated calls must equal a single reference pass over the whole
    // stream (up to the final remainder, which is not emitted).
    let (whole, _, _) = reference_channelizer(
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

/// With `M` larger than one call's stream, several calls accumulate into the
/// remainder without producing any output rows; the first full chunk then
/// drains the old remainder and leaves a new trailing remainder.
#[test]
fn channelizer_accumulates_a_remainder_across_short_calls() {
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
        Channelizer::new(&device, start, n_bins, left, right, output_chunk, 0.0, 1.0).unwrap();

    let mut carry: Vec<Complex<f64>> = Vec::new();
    let mut overlap = zeros(k);
    let mut combined = Vec::new();

    for call in 0..calls {
        let offset = call * rows_per_call;
        let call_samples = &samples[offset * width * 2..(offset + rows_per_call) * width * 2];
        let actual = run_channelizer(
            &device,
            &queue,
            &mut processor,
            call_samples,
            width,
            rows_per_call,
        );
        let (expected, new_carry, new_overlap) = reference_channelizer(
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

    // Only the fourth call produces a full chunk.
    assert_eq!(combined.len(), output_chunk * 2);
    let (whole, _, _) = reference_channelizer(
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
fn channelizer_reconstructs_a_full_band_stft() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let chunk = 64usize;
    let chunks = 8usize;
    let samples = f32_samples(chunks * chunk * 2);

    let spectra = stft_f32_output(&device, &queue, chunk, chunks, &samples);
    let mut processor = Channelizer::new(&device, 0, chunk, 0, 0, chunk, 0.0, 1.0).unwrap();
    let rows = 2 * chunks;
    let output = run_channelizer(&device, &queue, &mut processor, &spectra, chunk, rows);

    // One chunk of delay: the first output chunk is the implicit silence
    // prefix, each later chunk is the previous input chunk, and the last input
    // chunk is still pending in the channelizer state.
    assert_eq!(output.len(), chunks * chunk * 2);
    for (index, &value) in output.iter().take(chunk * 2).enumerate() {
        assert!(
            (value as f64).abs() < 5e-3,
            "first chunk should be silent, sample {index} is {value}"
        );
    }
    for j in 1..chunks {
        for index in 0..chunk * 2 {
            let out = (j * chunk) * 2 + index;
            let input = ((j - 1) * chunk) * 2 + index;
            let error = (output[out] as f64 - samples[input] as f64).abs();
            assert!(
                error < 5e-3,
                "chunk {j}, sample {index}: got {} expected {}",
                output[out],
                samples[input]
            );
        }
    }
}

#[test]
fn channelizer_validates_configuration_and_slices() {
    let Some((device, _queue)) = setup() else {
        return;
    };

    // Odd transform length is rejected at construction.
    let err = Channelizer::new(&device, 0, 2, 1, 0, 8, 0.0, 1.0).unwrap_err();
    assert!(
        matches!(err, Error::InvalidParameter { .. }),
        "unexpected error: {err}"
    );
    let err = Channelizer::new(&device, 0, 4, 2, 2, 0, 0.0, 1.0).unwrap_err();
    assert!(
        matches!(err, Error::InvalidParameter { .. }),
        "unexpected error: {err}"
    );

    let width = 16usize;
    let rows = 4usize;
    let (start, n_bins, left, right, output_chunk) = (10usize, 4usize, 2usize, 2usize, 8usize);
    let mut processor =
        Channelizer::new(&device, start, n_bins, left, right, output_chunk, 0.0, 1.0).unwrap();
    let chunks = processor.output_chunks(rows as u64);
    let output_size = processor.output_size(rows as u64);
    let scratch_size = processor.scratch_size(rows as u64);

    let input = storage_buffer(&device, (width * rows * 8) as u64, "input");
    // Extra room lets the wrong-shape case construct its typed slice.
    let output = storage_buffer(
        &device,
        output_size.max(8) + output_chunk as u64 * 8,
        "output",
    );
    let scratch0 = storage_buffer(&device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(&device, scratch_size, "scratch1");

    let mut encode = |input: TypedBufferSlice<'_, Complex<f32>>,
                      output: TypedBufferSlice<'_, Complex<f32>>,
                      scratch: [wgpu::BufferSlice<'_>; 2]| {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("validation"),
        });
        processor.encode(&device, input, output, scratch, &mut encoder)
    };

    let input_shape = [rows as u64, width as u64, 1];
    let output_shape = [chunks, output_chunk as u64, 1];

    // An odd number of rows cannot be paired for overlap-add.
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

    // Selected range extends past the input width.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), [rows as u64, 12, 1]).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [scratch0.slice(..), scratch1.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "input", .. }),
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

    // Scratch too small.
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [scratch0.slice(0..scratch_size - 4), scratch1.slice(..)],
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

    // Scratch without COPY_SRC.
    let no_copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scratch without COPY_SRC"),
        size: scratch_size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(output.slice(..), output_shape).unwrap(),
        [no_copy.slice(..), scratch1.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::MissingBufferUsage {
                name: "scratch[0]",
                ..
            }
        ),
        "unexpected error: {err}"
    );

    // Both scratch slices must come from distinct GPU buffers.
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

    // Output without COPY_DST.
    let no_copy_output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("output without COPY_DST"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let err = encode(
        TypedBufferSlice::new(input.slice(..), input_shape).unwrap(),
        TypedBufferSlice::new(no_copy_output.slice(..), output_shape).unwrap(),
        [scratch0.slice(..), scratch1.slice(..)],
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::MissingBufferUsage { name: "output", .. }),
        "unexpected error: {err}"
    );
}

/// Compare a shifted output with `reference * exp(j * omega * n)`, where `n`
/// is the sample's index in the continuous output stream.
fn assert_shifted(actual: &[f32], reference: &[Complex<f64>], omega: f64, label: &str) {
    assert_eq!(actual.len(), reference.len() * 2, "{label}: length");
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (index, value) in reference.iter().enumerate() {
        let angle = omega * index as f64;
        let rotated = value * Complex::new(angle.cos(), angle.sin());
        let error = (actual[2 * index] as f64 - rotated.re)
            .abs()
            .max((actual[2 * index + 1] as f64 - rotated.im).abs());
        if error > worst {
            worst = error;
            worst_at = index;
        }
    }
    assert!(
        worst < 5e-3,
        "{label}: max error {worst:e} at complex sample {worst_at}"
    );
}

#[test]
fn channelizer_applies_an_output_frequency_shift() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // (width, start, n_bins, left, right, output_chunk, rows, omega)
    let configs = [
        (
            64usize, 10usize, 20usize, 7usize, 7usize, 16usize, 6usize, 0.1f64,
        ),
        (128, 64, 40, 0, 0, 8, 8, -0.37),
        (50, 3, 17, 5, 4, 11, 10, 2.9),
        (96, 40, 9, 11, 12, 5, 8, 0.0125),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows, omega) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor = Channelizer::new(
            &device,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            omega as f32,
            1.0,
        )
        .unwrap();
        let actual = run_channelizer(&device, &queue, &mut processor, &samples, width, rows);

        let k = left + n_bins + right;
        let (expected, _, _) = reference_channelizer(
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
        assert_shifted(
            &actual,
            &expected,
            omega,
            &format!("w={width} n={n_bins} l={left} r={right} omega={omega}"),
        );
    }
}

#[test]
fn channelizer_shift_phase_continues_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 2, 4];
    let omega = 0.137f64;
    let k = left + n_bins + right;

    let samples = f32_samples(rows * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor = Channelizer::new(
        &device,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        omega as f32,
        1.0,
    )
    .unwrap();

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in &parts {
        let call_samples = &samples[offset * width * 2..(offset + part) * width * 2];
        let actual = run_channelizer(&device, &queue, &mut processor, call_samples, width, part);
        combined.extend_from_slice(&actual);
        offset += part;
    }

    // The concatenated calls are the continuous, shifted output stream.
    let (whole, _, _) = reference_channelizer(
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
    assert_shifted(&combined, &whole, omega, "combined shifted calls");
}

#[test]
fn channelizer_rejects_non_finite_omega() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for omega in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = Channelizer::new(&device, 0, 2, 0, 0, 8, omega, 1.0).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { name: "omega", .. }),
            "omega {omega}: unexpected error {err}"
        );
    }
}

/// Two shifted calls recorded into a single submission must each use their own
/// starting phasor. This exercises the per-call CPU phasor upload rather than a
/// shared buffer written through the queue.
#[test]
fn channelizer_shift_batches_multiple_calls_in_one_submission() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 6];
    let omega = 0.211f64;
    let k = left + n_bins + right;

    let samples = f32_samples(rows * width * 2);
    let spectra = complex_f64(&samples);
    let mut processor = Channelizer::new(
        &device,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        omega as f32,
        1.0,
    )
    .unwrap();

    let input = storage_buffer(&device, (rows * width * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let scratch_size = processor.scratch_size(rows as u64);
    let scratch0 = storage_buffer(&device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(&device, scratch_size, "scratch1");

    // Record both calls into one encoder, then submit once.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("batched shifted channelizer"),
    });
    let mut outputs = Vec::new();
    let mut offset = 0usize;
    for &part in &parts {
        let output_size = processor.output_size(part as u64);
        let output = storage_buffer(&device, output_size.max(4), "output");
        processor
            .encode(
                &device,
                TypedBufferSlice::new(
                    input.slice(
                        offset as u64 * width as u64 * 8..(offset + part) as u64 * width as u64 * 8,
                    ),
                    [part as u64, width as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    output.slice(..),
                    [
                        processor.output_chunks(part as u64),
                        processor.output_chunk() as u64,
                        1,
                    ],
                )
                .unwrap(),
                [scratch0.slice(..), scratch1.slice(..)],
                &mut encoder,
            )
            .unwrap();
        outputs.push((output, output_size));
        offset += part;
    }
    submit(&device, &queue, encoder);

    let mut combined = Vec::new();
    for (output, size) in outputs {
        let raw = read(&device, &queue, &output);
        combined.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&raw[..size as usize]));
    }

    let (whole, _, _) = reference_channelizer(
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
    assert_shifted(&combined, &whole, omega, "batched shifted calls");
}

/// Reconstruct the full pre-resampling stream produced across `parts` calls.
#[allow(clippy::too_many_arguments)]
fn reference_produced_stream(
    spectra: &[Complex<f64>],
    width: usize,
    start: usize,
    n_bins: usize,
    left: usize,
    right: usize,
    output_chunk: usize,
    parts: &[usize],
) -> Vec<Complex<f64>> {
    let k = left + n_bins + right;
    let mut previous_carry: Vec<Complex<f64>> = Vec::new();
    let mut overlap = zeros(k);
    let mut produced = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        let (output, carry, new_overlap) = reference_channelizer(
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
        // output ++ carry is the whole call stream: previous carry + produced.
        let mut full = output;
        full.extend_from_slice(&carry);
        produced.extend_from_slice(&full[previous_carry.len()..]);
        previous_carry = carry;
        overlap = new_overlap;
        offset += part;
    }
    produced
}

fn shift_stream(stream: &[Complex<f64>], omega: f64) -> Vec<Complex<f64>> {
    stream
        .iter()
        .enumerate()
        .map(|(n, value)| {
            let angle = omega * n as f64;
            value * Complex::new(angle.cos(), angle.sin())
        })
        .collect()
}

/// Catmull-Rom resampling matching the GPU kernel, with zeros before index 0.
fn cubic_resample(stream: &[Complex<f64>], rate: f64) -> Vec<Complex<f64>> {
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
                Complex::new(0.0, 0.0)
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

fn assert_resampled_close(actual: &[f32], expected: &[Complex<f64>], label: &str) {
    let actual_len = actual.len() / 2;
    assert!(
        actual_len <= expected.len(),
        "{label}: {actual_len} emitted samples but only {} in the reference",
        expected.len()
    );
    let mut worst = 0.0f64;
    let mut worst_at = 0;
    for (index, value) in expected.iter().take(actual_len).enumerate() {
        let error = (actual[2 * index] as f64 - value.re)
            .abs()
            .max((actual[2 * index + 1] as f64 - value.im).abs());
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
fn expected_resampled(
    samples: &[f32],
    width: usize,
    start: usize,
    n_bins: usize,
    left: usize,
    right: usize,
    output_chunk: usize,
    parts: &[usize],
    omega: f64,
    rate: f64,
) -> Vec<Complex<f64>> {
    let produced = reference_produced_stream(
        &complex_f64(samples),
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        parts,
    );
    let shifted = if omega == 0.0 {
        produced
    } else {
        shift_stream(&produced, omega)
    };
    cubic_resample(&shifted, rate)
}

#[test]
fn channelizer_resamples_the_output() {
    let Some((device, queue)) = setup() else {
        return;
    };
    // (width, start, n_bins, left, right, output_chunk, rows, omega, rate)
    let configs = [
        (
            64usize, 10usize, 20usize, 7usize, 7usize, 16usize, 6usize, 0.0f64, 0.5f64,
        ),
        (128, 64, 40, 0, 0, 8, 8, 0.0, 1.3),
        (50, 3, 17, 5, 4, 11, 10, 0.0, 2.5),
        (96, 40, 9, 11, 12, 5, 8, 0.0, 0.75),
        (64, 10, 20, 7, 7, 16, 6, 0.12, 0.5),
        (96, 40, 9, 11, 12, 5, 8, -0.2, 1.7),
        (40, 18, 9, 3, 2, 7, 4, 0.05, 0.999),
    ];

    for (width, start, n_bins, left, right, output_chunk, rows, omega, rate) in configs {
        let samples = f32_samples(rows * width * 2);
        let mut processor = Channelizer::new(
            &device,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            omega as f32,
            rate,
        )
        .unwrap();
        let actual = run_channelizer(&device, &queue, &mut processor, &samples, width, rows);
        let expected = expected_resampled(
            &samples,
            width,
            start,
            n_bins,
            left,
            right,
            output_chunk,
            &[rows],
            omega,
            rate,
        );
        assert_resampled_close(
            &actual,
            &expected,
            &format!("rate={rate} omega={omega} w={width} n={n_bins}"),
        );
    }
}

#[test]
fn channelizer_resample_phase_continues_across_calls() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 2, 4];
    let (omega, rate) = (0.09f64, 0.7f64);

    let samples = f32_samples(rows * width * 2);
    let mut processor = Channelizer::new(
        &device,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        omega as f32,
        rate,
    )
    .unwrap();

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in &parts {
        let call_samples = &samples[offset * width * 2..(offset + part) * width * 2];
        let actual = run_channelizer(&device, &queue, &mut processor, call_samples, width, part);
        combined.extend_from_slice(&actual);
        offset += part;
    }

    let expected = expected_resampled(
        &samples,
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        &parts,
        omega,
        rate,
    );
    assert_resampled_close(&combined, &expected, "resampled calls");
}

#[test]
fn channelizer_rejects_invalid_rates() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for rate in [0.0f64, -1.0, f64::NAN, f64::INFINITY] {
        let err = Channelizer::new(&device, 0, 2, 0, 0, 8, 0.0, rate).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { name: "rate", .. }),
            "rate {rate}: unexpected error {err}"
        );
    }
}

/// Two shifted, resampled calls recorded into one submission must each keep
/// their own parameters and alternate the history buffers correctly.
#[test]
fn channelizer_resample_batches_multiple_calls_in_one_submission() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let (width, start, n_bins, left, right, output_chunk) =
        (64usize, 10usize, 20usize, 7usize, 7usize, 16usize);
    let rows = 10usize;
    let parts = [4usize, 6];
    let (omega, rate) = (0.09f64, 0.7f64);

    let samples = f32_samples(rows * width * 2);
    let mut processor = Channelizer::new(
        &device,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        omega as f32,
        rate,
    )
    .unwrap();

    let input = storage_buffer(&device, (rows * width * 8) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));
    let scratch_size = processor.scratch_size(rows as u64);
    let scratch0 = storage_buffer(&device, scratch_size, "scratch0");
    let scratch1 = storage_buffer(&device, scratch_size, "scratch1");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("batched resample"),
    });
    let mut outputs = Vec::new();
    let mut offset = 0usize;
    for &part in &parts {
        let output_size = processor.output_size(part as u64);
        let output = storage_buffer(&device, output_size.max(8), "output");
        processor
            .encode(
                &device,
                TypedBufferSlice::new(
                    input.slice(
                        offset as u64 * width as u64 * 8..(offset + part) as u64 * width as u64 * 8,
                    ),
                    [part as u64, width as u64, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(
                    output.slice(..),
                    [
                        processor.output_chunks(part as u64),
                        processor.output_chunk() as u64,
                        1,
                    ],
                )
                .unwrap(),
                [scratch0.slice(..), scratch1.slice(..)],
                &mut encoder,
            )
            .unwrap();
        outputs.push((output, output_size));
        offset += part;
    }
    submit(&device, &queue, encoder);

    let mut combined = Vec::new();
    for (output, size) in outputs {
        let raw = read(&device, &queue, &output);
        combined.extend_from_slice(bytemuck::cast_slice::<u8, f32>(&raw[..size as usize]));
    }

    let expected = expected_resampled(
        &samples,
        width,
        start,
        n_bins,
        left,
        right,
        output_chunk,
        &parts,
        omega,
        rate,
    );
    assert_resampled_close(&combined, &expected, "batched resampled calls");
}
