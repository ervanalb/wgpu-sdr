//! Shared helpers for GPU integration tests.
//!
//! Integration tests in this directory skip themselves when no wgpu adapter is
//! available, so `cargo test` works on headless CI machines as well.

#![allow(dead_code)]

use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use wgpu_sdr::{Stft, StftInput};

/// Minimal executor, so tests do not need an async runtime dependency.
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    struct ThreadWaker {
        ready: Mutex<bool>,
        condvar: Condvar,
    }

    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            *self.ready.lock().unwrap() = true;
            self.condvar.notify_all();
        }
    }

    let state = Arc::new(ThreadWaker {
        ready: Mutex::new(false),
        condvar: Condvar::new(),
    });
    let waker = Waker::from(state.clone());
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);

    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => {
                let mut ready = state.ready.lock().unwrap();
                while !*ready {
                    ready = state.condvar.wait(ready).unwrap();
                }
                *ready = false;
            }
        }
    }
}

/// A device and queue, if this machine has a usable adapter.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
}

impl Gpu {
    /// Try to create a GPU context. Returns `None` when no adapter is
    /// available, which makes tests skip rather than fail.
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
        let adapter_info = adapter.get_info();
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("wgpu-sdr test device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .ok()?;
        Some(Self {
            device,
            queue,
            adapter_info,
        })
    }

    pub fn storage_buffer(&self, size: u64, label: &str) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let size = buffer.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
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
    pub fn submit(&self, encoder: wgpu::CommandEncoder) {
        self.queue.submit([encoder.finish()]);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
    }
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
pub fn check_stft<S: StftInput>(
    gpu: &Gpu,
    chunk: usize,
    chunks: usize,
    samples: &[u8],
    stream: &[(f64, f64)],
) {
    let stft = Stft::<S>::new(&gpu.device, &gpu.queue, chunk).expect("Stft::new");
    let chunk_bytes = stft.chunk_bytes();
    let input_size = chunks as u64 * chunk_bytes;
    assert_eq!(samples.len() as u64, input_size);

    let input = gpu.storage_buffer(input_size, "input");
    gpu.queue.write_buffer(&input, 0, samples);

    let output = gpu.storage_buffer(stft.output_size(chunks as u64), "output");
    let scratch = gpu.storage_buffer(stft.scratch_size(chunks as u64).max(4), "scratch");

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stft"),
        });
    stft.encode(
        input.slice(..),
        output.slice(..),
        scratch.slice(..),
        &mut encoder,
    )
    .expect("encode");
    gpu.submit(encoder);

    let actual: Vec<f32> = bytemuck::cast_slice(&gpu.read(&output)).to_vec();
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
