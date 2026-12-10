//! End-to-end tests for the cubic resampler processors.
//!
//! When no adapter is available these tests print a skip notice and pass, so
//! the suite remains usable on headless machines.

mod common;

use common::*;
use wgpu_sdr::{Complex, Error, RealResampler, Resampler, TypedBufferSlice};

fn setup() -> Option<(wgpu::Device, wgpu::Queue)> {
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("wgpu-sdr tests: no wgpu adapter available, skipping GPU tests");
    }
    gpu
}

/// Catmull-Rom resampling with zeros outside the stream.
fn reference_complex(stream: &[(f64, f64)], rate: f64) -> Vec<Complex<f64>> {
    let mut out = Vec::new();
    let mut m = 0usize;
    loop {
        let position = m as f64 * rate;
        if position >= stream.len() as f64 {
            break;
        }
        let j = position.floor();
        let f = position - j;
        let j = j as isize;
        let tap = |index: isize| {
            if index < 0 || index as usize >= stream.len() {
                Complex::new(0.0, 0.0)
            } else {
                let (re, im) = stream[index as usize];
                Complex::new(re, im)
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

/// Catmull-Rom resampling with zeros outside the stream.
fn reference_real(stream: &[f64], rate: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut m = 0usize;
    loop {
        let position = m as f64 * rate;
        if position >= stream.len() as f64 {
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

fn run_complex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut Resampler,
    samples: &[f32],
    parts: &[usize],
) -> Vec<f32> {
    let input = storage_buffer(device, (samples.len() * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        let output_len = processor.output_len(part as u64);
        let output = storage_buffer(device, processor.output_size(part as u64).max(8), "output");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resampler"),
        });
        processor
            .encode(
                device,
                TypedBufferSlice::new(
                    input.slice(offset as u64 * 8..(offset + part) as u64 * 8),
                    [part as u64, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
                &mut encoder,
            )
            .expect("encode");
        submit(device, queue, encoder);
        let raw = read(device, queue, &output);
        combined
            .extend_from_slice(&bytemuck::cast_slice::<u8, f32>(&raw)[..output_len as usize * 2]);
        offset += part;
    }

    let flush_len = processor.flush_len();
    let output = storage_buffer(device, processor.flush_size().max(8), "flush");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("resampler flush"),
    });
    processor
        .flush(
            device,
            TypedBufferSlice::new(output.slice(..), [flush_len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .expect("flush");
    submit(device, queue, encoder);
    let raw = read(device, queue, &output);
    combined.extend_from_slice(&bytemuck::cast_slice::<u8, f32>(&raw)[..flush_len as usize * 2]);
    combined
}

fn run_real(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut RealResampler,
    samples: &[f32],
    parts: &[usize],
) -> Vec<f32> {
    let input = storage_buffer(device, (samples.len() * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));

    let mut combined = Vec::new();
    let mut offset = 0usize;
    for &part in parts {
        let output_len = processor.output_len(part as u64);
        let output = storage_buffer(device, processor.output_size(part as u64).max(4), "output");
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("real resampler"),
        });
        processor
            .encode(
                device,
                TypedBufferSlice::new(
                    input.slice(offset as u64 * 4..(offset + part) as u64 * 4),
                    [part as u64, 1, 1],
                )
                .unwrap(),
                TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
                &mut encoder,
            )
            .expect("encode");
        submit(device, queue, encoder);
        let raw = read(device, queue, &output);
        combined.extend_from_slice(&bytemuck::cast_slice::<u8, f32>(&raw)[..output_len as usize]);
        offset += part;
    }

    let flush_len = processor.flush_len();
    let output = storage_buffer(device, processor.flush_size().max(4), "flush");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("real resampler flush"),
    });
    processor
        .flush(
            device,
            TypedBufferSlice::new(output.slice(..), [flush_len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .expect("flush");
    submit(device, queue, encoder);
    let raw = read(device, queue, &output);
    combined.extend_from_slice(&bytemuck::cast_slice::<u8, f32>(&raw)[..flush_len as usize]);
    combined
}

#[test]
fn complex_resampler_matches_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let total = 640usize;
    let parts = [128usize, 224, 288];
    let samples = f32_samples(total * 2);
    let stream = stream_f32(&samples);

    for rate in [0.5f64, 0.999, 1.0, 1.3, 2.5, 100.0] {
        let mut processor = Resampler::new(&device, rate).unwrap();
        let actual = run_complex(&device, &queue, &mut processor, &samples, &parts);
        let expected = reference_complex(&stream, rate);
        assert_eq!(
            actual.len(),
            expected.len() * 2,
            "rate {rate}: output length"
        );
        let mut worst = 0.0f64;
        for (index, value) in expected.iter().enumerate() {
            let error = (actual[2 * index] as f64 - value.re)
                .abs()
                .max((actual[2 * index + 1] as f64 - value.im).abs());
            worst = worst.max(error);
        }
        assert!(worst < 5e-3, "rate {rate}: max error {worst:e}");
    }
}

#[test]
fn real_resampler_matches_reference() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let total = 640usize;
    let parts = [128usize, 256, 256];
    let samples = f32_samples(total);

    for rate in [0.5f64, 0.999, 1.0, 1.3, 2.5, 100.0] {
        let mut processor = RealResampler::new(&device, rate).unwrap();
        let actual = run_real(&device, &queue, &mut processor, &samples, &parts);
        let expected = reference_real(
            &samples
                .iter()
                .map(|&value| value as f64)
                .collect::<Vec<_>>(),
            rate,
        );
        assert_eq!(actual.len(), expected.len(), "rate {rate}: output length");
        let mut worst = 0.0f64;
        for (&actual, &expected) in actual.iter().zip(&expected) {
            worst = worst.max((actual as f64 - expected).abs());
        }
        assert!(worst < 5e-3, "rate {rate}: max error {worst:e}");
    }
}

#[test]
fn resampler_flush_finishes_the_stream() {
    let Some((device, queue)) = setup() else {
        return;
    };
    let samples = f32_samples(64 * 2);
    let input = storage_buffer(&device, (samples.len() * 4) as u64, "input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&samples));

    let mut processor = Resampler::new(&device, 0.75).unwrap();
    let output_len = processor.output_len(64);
    let output = storage_buffer(&device, processor.output_size(64).max(8), "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("resampler"),
    });
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [64, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    let flush_len = processor.flush_len();
    let flush = storage_buffer(&device, processor.flush_size().max(8), "flush");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("resampler flush"),
    });
    processor
        .flush(
            &device,
            TypedBufferSlice::new(flush.slice(..), [flush_len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);

    // Further input requires a reset.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("resampler after flush"),
    });
    let err = processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [64, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [processor.output_len(64), 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::StreamFinished),
        "unexpected error: {err}"
    );

    processor.reset_state(&mut encoder);
    let output_len = processor.output_len(64);
    processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [64, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [output_len, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap();
    submit(&device, &queue, encoder);
}

#[test]
fn resampler_validates_shapes_and_rate() {
    let Some((device, _queue)) = setup() else {
        return;
    };
    for rate in [0.0f64, -1.0, f64::NAN, f64::INFINITY] {
        let err = Resampler::new(&device, rate).unwrap_err();
        assert!(
            matches!(err, Error::InvalidParameter { name: "rate", .. }),
            "rate {rate}: unexpected error {err}"
        );
    }

    let mut processor = Resampler::new(&device, 0.5).unwrap();
    let input = storage_buffer(&device, 32 * 8, "input");
    let output = storage_buffer(&device, 32 * 8, "output");
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("resampler shape validation"),
    });
    let err = processor
        .encode(
            &device,
            TypedBufferSlice::new(input.slice(..), [16, 1, 1]).unwrap(),
            TypedBufferSlice::new(output.slice(..), [16, 1, 1]).unwrap(),
            &mut encoder,
        )
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidShape { name: "output", .. }),
        "unexpected error: {err}"
    );
}
