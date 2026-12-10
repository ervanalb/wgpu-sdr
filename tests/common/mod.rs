//! Shared helpers for GPU integration tests.
//!
//! Integration tests in this directory skip themselves when no wgpu adapter is
//! available, so `cargo test` works on headless CI machines as well.

// Each integration test binary compiles this module and uses a different
// subset of the helpers.
#![allow(dead_code)]

use pollster::block_on;
use wgpu_sdr::{
    Complex, ReassignedBin, ReassignedSpectrogram, Stft, TypedBufferSlice, TypedElement,
};

/// Try to create a device and queue. Returns `None` when no adapter is
/// available, which makes tests skip rather than fail.
pub fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let info = adapter.get_info();
    eprintln!(
        "wgpu-sdr tests: using adapter `{}` ({:?})",
        info.name, info.backend
    );
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wgpu-sdr test device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .ok()?;
    Some((device, queue))
}

pub fn storage_buffer(device: &wgpu::Device, size: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Allocate `count` distinct scratch buffers of `size` bytes each.
pub fn scratch_buffers(
    device: &wgpu::Device,
    size: u64,
    count: usize,
    label: &str,
) -> Vec<wgpu::Buffer> {
    (0..count)
        .map(|index| storage_buffer(device, size, &format!("{label} {index}")))
        .collect()
}

/// Full slices of the four scratch buffers expected by `ReassignedSpectrogram`.
pub fn scratch_slices(scratch: &[wgpu::Buffer]) -> [wgpu::BufferSlice<'_>; 4] {
    std::array::from_fn(|index| scratch[index].slice(..))
}

pub fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
    let size = buffer.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback"),
    });
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
    rx.recv()
        .expect("map callback dropped")
        .expect("map failed");

    let data = slice
        .get_mapped_range()
        .expect("mapped range unavailable")
        .to_vec();
    staging.unmap();
    data
}

/// Run one encoded command buffer to completion.
pub fn submit(device: &wgpu::Device, queue: &wgpu::Queue, encoder: wgpu::CommandEncoder) {
    queue.submit([encoder.finish()]);
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed");
}

/// Host-side reference STFT.
///
/// `stream` is a complex interleaved `f64` stream. Returns interleaved complex
/// `f64` output frames, already windowed, shifted, and scaled.
///
/// The per-frame transform is delegated to [rustfft], so the GPU pipeline is
/// checked against an independent, widely used FFT implementation.
pub fn reference_stft(stream: &[(f64, f64)], chunk: usize) -> Vec<(f64, f64)> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;

    let half = chunk / 2;
    let chunks = stream.len() / chunk;
    let frames = chunks * 2;
    let window: Vec<f64> = (0..chunk)
        .map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / chunk as f64).cos())
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(chunk);

    let mut out = vec![(0.0, 0.0); frames * chunk];
    for frame in 0..frames {
        let chunk_index = frame / 2;
        let mut time = vec![Complex::new(0.0, 0.0); chunk];
        for (i, sample) in time.iter_mut().enumerate() {
            let value = if frame % 2 == 1 {
                stream[chunk_index * chunk + i]
            } else if i < half {
                if chunk_index == 0 {
                    (0.0, 0.0)
                } else {
                    stream[(chunk_index - 1) * chunk + half + i]
                }
            } else {
                stream[chunk_index * chunk + i - half]
            };
            *sample = Complex::new(value.0 * window[i], value.1 * window[i]);
        }

        fft.process(&mut time);

        for (k, value) in time.iter().enumerate() {
            let shifted = (k + half) % chunk;
            out[frame * chunk + shifted] = (value.re / chunk as f64, value.im / chunk as f64);
        }
    }
    out
}

/// Host-side reference reassigned spectrogram.
///
/// `stream` is a complex interleaved `f64` stream. Each cell is
/// `[power, time adjustment (samples), frequency adjustment (bins)]`, with the
/// same framing and bin layout as the GPU processor.
pub fn reference_reassigned(stream: &[(f64, f64)], chunk: usize) -> Vec<[f64; 3]> {
    use rustfft::FftPlanner;
    use rustfft::num_complex::Complex;
    use std::f64::consts::{PI, TAU};

    let half = chunk / 2;
    let chunks = stream.len() / chunk;
    let frames = chunks * 2;
    let n = chunk as f64;
    let window: Vec<f64> = (0..chunk)
        .map(|k| 0.5 - 0.5 * (TAU * k as f64 / n).cos())
        .collect();
    let ramped: Vec<f64> = (0..chunk)
        .map(|k| (k as f64 - n / 2.0) * window[k])
        .collect();
    let derivative: Vec<f64> = (0..chunk)
        .map(|k| (PI / n) * (TAU * k as f64 / n).sin())
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(chunk);

    let mut out = vec![[0.0f64; 3]; frames * chunk];
    for frame in 0..frames {
        let chunk_index = frame / 2;
        let mut raw = vec![(0.0f64, 0.0f64); chunk];
        for (i, value) in raw.iter_mut().enumerate() {
            *value = if frame % 2 == 1 {
                stream[chunk_index * chunk + i]
            } else if i < half {
                if chunk_index == 0 {
                    (0.0, 0.0)
                } else {
                    stream[(chunk_index - 1) * chunk + half + i]
                }
            } else {
                stream[chunk_index * chunk + i - half]
            };
        }

        let transform = |weights: &[f64]| {
            let mut time: Vec<Complex<f64>> = raw
                .iter()
                .zip(weights)
                .map(|(&(re, im), &w)| Complex::new(re * w, im * w))
                .collect();
            fft.process(&mut time);
            time
        };
        let windowed = transform(&window);
        let time_ramped = transform(&ramped);
        let derivative_windowed = transform(&derivative);

        for k in 0..chunk {
            let denom = windowed[k];
            let cell = if denom.norm_sqr() == 0.0 {
                [0.0, 0.0, 0.0]
            } else {
                let time_ratio = time_ramped[k] / denom;
                let frequency_ratio = derivative_windowed[k] / denom;
                [
                    denom.norm_sqr() / (n * n),
                    time_ratio.re,
                    -(n / (2.0 * PI)) * frequency_ratio.im,
                ]
            };
            let shifted = (k + half) % chunk;
            out[frame * chunk + shifted] = cell;
        }
    }
    out
}

/// Run a reassigned spectrogram end-to-end in one call and compare it against
/// the host reference.
pub fn check_reassigned<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    processor: &mut ReassignedSpectrogram<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) where
    Complex<T>: TypedElement,
{
    let chunk_bytes = processor.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(
        device,
        processor.output_size(chunks as u64),
        "reassigned output",
    );
    let scratch = scratch_buffers(
        device,
        processor.scratch_size(chunks as u64),
        4,
        "reassigned scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("reassigned"),
    });
    processor
        .encode(
            device,
            TypedBufferSlice::new(input.slice(..), [chunks as u64, chunk as u64, 1])
                .expect("input shape"),
            TypedBufferSlice::<ReassignedBin>::new(
                output.slice(..),
                [2 * chunks as u64, chunk as u64, 1],
            )
            .expect("output shape"),
            scratch_slices(&scratch),
            &mut encoder,
        )
        .expect("encode");
    submit(device, queue, encoder);

    let actual: Vec<f32> = bytemuck::cast_slice(&read(device, queue, &output)).to_vec();
    let reference = reference_reassigned(stream, chunk);
    assert_reassigned_close(&actual, &reference, chunk, chunks);
}

pub fn assert_reassigned_close(
    actual: &[f32],
    reference: &[[f64; 3]],
    chunk: usize,
    chunks: usize,
) {
    assert_eq!(actual.len(), reference.len() * 3);
    let frames = chunks * 2;
    for frame in 0..frames {
        let base = frame * chunk;
        let max_power = (0..chunk)
            .map(|bin| reference[base + bin][0])
            .fold(0.0f64, f64::max);
        for bin in 0..chunk {
            let cell = base + bin;
            let expected = reference[cell];
            let power = actual[cell * 3] as f64;
            let power_error = (power - expected[0]).abs();
            assert!(
                power_error <= 1e-5 + 1e-2 * expected[0].abs(),
                "chunk {chunk}, frame {frame}, bin {bin}: power {power:e} vs {:e}, error {power_error:e}",
                expected[0]
            );

            // Reassignment divides by the windowed component, so cells at
            // (near) spectral nulls are numerically unstable and not useful to
            // compare between f32 and f64.
            if max_power > 0.0 && expected[0] > max_power * 1e-4 {
                let time_adjustment = actual[cell * 3 + 1] as f64;
                let time_error = (time_adjustment - expected[1]).abs();
                assert!(
                    time_error <= 1e-2 + 5e-3 * expected[1].abs(),
                    "chunk {chunk}, frame {frame}, bin {bin}: time adjustment {time_adjustment:e} \
                     vs {:e}, error {time_error:e}",
                    expected[1]
                );

                let frequency_adjustment = actual[cell * 3 + 2] as f64;
                let frequency_error = (frequency_adjustment - expected[2]).abs();
                assert!(
                    frequency_error <= 1e-2 + 5e-3 * expected[2].abs(),
                    "chunk {chunk}, frame {frame}, bin {bin}: frequency adjustment \
                     {frequency_adjustment:e} vs {:e}, error {frequency_error:e}",
                    expected[2]
                );
            }
        }
    }
}

/// Convert interleaved complex `f32` samples to `Complex<f64>`.
pub fn complex_f64(samples: &[f32]) -> Vec<Complex<f64>> {
    samples
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0] as f64, pair[1] as f64))
        .collect()
}

/// Host-side reference channelizer.
///
/// `spectra` holds `rows * input_width` complex samples in DC-centered bin
/// order; `rows` must be even. `carry` and `overlap` are the persistent state
/// from earlier calls (`overlap` must have `K` entries: the pending output
/// first half followed by the previous row's second half). Returns the full
/// output rows, the new remainder, and the new overlap.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn reference_channelizer(
    spectra: &[Complex<f64>],
    input_width: usize,
    start_bin: usize,
    n_bins: usize,
    left_pad: usize,
    right_pad: usize,
    output_chunk: usize,
    carry: &[Complex<f64>],
    overlap: &[Complex<f64>],
) -> (Vec<Complex<f64>>, Vec<Complex<f64>>, Vec<Complex<f64>>) {
    use rustfft::FftPlanner;

    let k = left_pad + n_bins + right_pad;
    let half = k / 2;
    assert_eq!(overlap.len(), k);
    let rows = spectra.len() / input_width;
    assert!(
        rows.is_multiple_of(2),
        "channelizer input rows must be even"
    );

    let mut planner = FftPlanner::<f64>::new();
    let inverse = planner.plan_fft_inverse(k);
    let transform = |row: usize| {
        let mut padded = vec![Complex::new(0.0, 0.0); k];
        for bin in 0..n_bins {
            padded[left_pad + bin] = spectra[row * input_width + start_bin + bin];
        }
        let mut time: Vec<Complex<f64>> = (0..k).map(|index| padded[(index + half) % k]).collect();
        inverse.process(&mut time);
        time
    };

    let mut pending = overlap[..half].to_vec();
    let mut earlier = overlap[half..].to_vec();
    let mut stream: Vec<Complex<f64>> = carry.to_vec();

    for pair in 0..rows / 2 {
        let first = transform(2 * pair);
        let second = transform(2 * pair + 1);

        // First half: the pending reconstructed half-chunk. Second half: the
        // previous row's second half plus this row's first half.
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

/// Run an `f32` STFT and return its raw interleaved complex output.
pub fn stft_f32_output(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    chunk: usize,
    chunks: usize,
    samples: &[f32],
) -> Vec<f32> {
    let mut stft = Stft::<f32>::new(device, chunk).expect("Stft::new");
    let input_bytes = bytemuck::cast_slice::<f32, u8>(samples).len() as u64;
    let input = storage_buffer(device, input_bytes, "stft input");
    queue.write_buffer(&input, 0, bytemuck::cast_slice(samples));
    let output = storage_buffer(device, stft.output_size(chunks as u64), "stft output");
    let scratch = storage_buffer(
        device,
        stft.scratch_size(chunks as u64).max(4),
        "stft scratch",
    );

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft helper"),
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

/// Convert complex interleaved `f32` samples to the reference stream.
pub fn stream_f32(input: &[f32]) -> Vec<(f64, f64)> {
    input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0] as f64, pair[1] as f64))
        .collect()
}

/// Convert complex interleaved `i8` samples to the reference stream.
pub fn stream_i8(input: &[i8]) -> Vec<(f64, f64)> {
    input
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (pair[0] as f64 / 128.0, pair[1] as f64 / 128.0))
        .collect()
}

/// Deterministic pseudo-random complex `i8` samples in `-127..=127`.
pub fn i8_samples(count: usize) -> Vec<i8> {
    let mut state = 0x1234_5678u32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 24) as i32 - 128).clamp(-127, 127) as i8
        })
        .collect()
}

/// Deterministic pseudo-random complex `f32` samples in `[-1, 1)`.
pub fn f32_samples(count: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9u32;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// Run an STFT end-to-end in one call and compare against the reference.
///
/// `samples` are the raw input bytes and `stream` is the same data converted
/// to the host reference representation.
pub fn check_stft<T>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stft: &mut Stft<T>,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) where
    Complex<T>: TypedElement,
{
    let chunk_bytes = stft.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = storage_buffer(device, input_size, "input");
    queue.write_buffer(&input, 0, samples);

    let output = storage_buffer(device, stft.output_size(chunks as u64), "output");
    let scratch = storage_buffer(device, stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stft"),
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

    let actual: Vec<f32> = bytemuck::cast_slice(&read(device, queue, &output)).to_vec();
    let reference = reference_stft(stream, chunk);
    assert_close(&actual, &reference, chunk, chunks);
}

fn assert_close(actual: &[f32], reference: &[(f64, f64)], chunk: usize, chunks: usize) {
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
        "chunk {chunk}, {chunks} chunks: max error {worst:e} at complex sample {worst_at} \
         (frame {}, bin {})",
        worst_at / chunk,
        worst_at % chunk
    );
}
