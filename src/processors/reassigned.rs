//! Reassigned spectrogram processor.
//!
//! [`ReassignedSpectrogram`] uses the same framing, overlap, windowing, and
//! input normalization as [`Stft`](super::Stft), but computes two extra
//! transforms per frame so that every time-frequency cell can be moved to the
//! energy's actual location. This sharpens a spectrogram without changing its
//! framing.
//!
//! # Definition
//!
//! Let `x[n]` be one frame of input (assembled exactly as for
//! [`Stft`](super::Stft)), `N` the chunk size,
//! `w[n] = 0.5 - 0.5 cos(2 pi n / N)` the periodic Hann window, and
//! `theta_k = 2 pi k / N`. Three forward FFTs are computed:
//!
//! ```text
//! X_w[k]   = sum_n x[n] w[n]          exp(-i theta_k n)
//! X_nw[k]  = sum_n x[n] (n - N/2) w[n] exp(-i theta_k n)
//! X_dw[k]  = sum_n x[n] w'(n)          exp(-i theta_k n)
//! ```
//!
//! with the analytic window derivative
//! `w'(n) = (pi / N) sin(2 pi n / N)`. For each pre-shift bin `k` the processor
//! writes one cell at the shifted bin `m = (k + N/2) mod N`, matching the STFT
//! output layout:
//!
//! | entry | value | units |
//! |-------|-------|-------|
//! | `0` | `power = abs(X_w[k])^2 / N^2` | signal power |
//! | `1` | `Re(X_nw[k] / X_w[k])` | samples relative to the frame's nominal time |
//! | `2` | `-(N / 2 pi) Im(X_dw[k] / X_w[k])` | bins relative to the bin's nominal frequency |
//!
//! Frame `f` is centered at input sample `f * chunk_size / 2`; shifted bin `m`
//! has nominal frequency `(m - chunk_size / 2) * 2 pi / chunk_size` radians
//! per sample. Add the adjustments to those nominal coordinates to obtain the
//! reassigned location. Power matches the squared magnitude of the
//! corresponding [`Stft`](super::Stft) output. When a cell's windowed
//! component is zero, its adjustments are defined to be zero.
//!
//! The two adjustments are the standard reassignment operators for a
//! short-time Fourier transform: the time shift is the reassigned group delay
//! and the frequency shift is the reassigned instantaneous frequency. As with
//! any discrete reassignment estimate they are approximate for a non-Gaussian
//! window, but they locate steady tones and impulses accurately.
//!
//! # Frames, state, and scratch
//!
//! Framing and overlap state are identical to [`Stft`](super::Stft): `N` input
//! chunks produce `2 * N` output frames, and the second half of the last chunk
//! is retained for the next call. Call
//! [`ReassignedSpectrogram::reset_state`] to start a new stream.
//!
//! Scratch holds one working spectrum in addition to the two auxiliary
//! spectra needed by the final combine pass. The caller's output buffer is
//! large enough (three `f32`s per cell versus two for a complex spectrum) to
//! serve as the other side of the FFT ping-pong; it is overwritten with the
//! final cells by the combine pass. Scratch is therefore always non-zero, even
//! for a single-stage transform, and is dead after a call.
//!
//! # Output layout
//!
//! Output frames are packed back-to-back as `chunk_size` cells, each
//! `[power, time_adjustment, frequency_adjustment]` (`[f32; 3]`). Frame `f`,
//! bin `m` therefore lives at `(f * chunk_size + m) * 3` `f32`s into the
//! output slice.

use std::marker::PhantomData;

use num_complex::Complex;

use crate::error::{Error, Result};
use crate::kernels::{PLAIN_STORE, PLAIN_STORE_FN};
use crate::slice::{TypedBufferSlice, TypedElement};

use super::shared::{self, COMPLEX_F32_BYTES, InputKind, WORKGROUP_SIZE};

/// One reassigned spectrogram cell.
///
/// The entries are, in order, `power`, `time_adjustment` (samples), and
/// `frequency_adjustment` (bins). See the [module documentation](self).
pub type ReassignedBin = [f32; 3];

/// Bytes per output cell.
const REASSIGNED_BIN_BYTES: u64 = <ReassignedBin as TypedElement>::BYTE_SIZE;

/// WGSL fragment that combines the three spectra into one output cell.
///
/// Bindings 5 and 6 hold the windowed and time-ramped spectra written by the
/// previous two FFT chains. The derivative-window spectrum arrives as the
/// current stage's value. The output is shifted to the STFT bin layout, and
/// every cell is written as `[power, time adjustment, frequency adjustment]`.
const REASSIGNED_STORE_DEFINITION: &str = r#"
@group(0) @binding(5) var<storage, read> spectrum_w: array<f32>;
@group(0) @binding(6) var<storage, read> spectrum_nw: array<f32>;

const INV_TAU: f32 = 0.15915494309189535;

fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let denominator = b.x * b.x + b.y * b.y;
    if (denominator == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(
        (a.x * b.x + a.y * b.y) / denominator,
        (a.y * b.x - a.x * b.y) / denominator,
    );
}

fn store_reassigned(frame: u32, index: u32, value: vec2<f32>) {
    let base = frame * N * 2u + index * 2u;
    let windowed = vec2<f32>(spectrum_w[base], spectrum_w[base + 1u]);
    let ramped = vec2<f32>(spectrum_nw[base], spectrum_nw[base + 1u]);

    let inverse_n = 1.0 / f32(N);
    let power = (windowed.x * windowed.x + windowed.y * windowed.y) * inverse_n * inverse_n;
    let time_adjustment = cdiv(ramped, windowed).x;
    let frequency_adjustment = -f32(N) * INV_TAU * cdiv(value, windowed).y;

    let shifted = (index + (N >> 1u)) & (N - 1u);
    let out_base = (frame * N + shifted) * 3u;
    dst[out_base] = power;
    dst[out_base + 1u] = time_adjustment;
    dst[out_base + 2u] = frequency_adjustment;
}
"#;

/// A reassigned spectrogram processor.
///
/// `T` is the input scalar type: `f32` or `i8`. Input buffers hold
/// [`Complex<T>`] samples; output buffers hold [`ReassignedBin`] cells. Use
/// `ReassignedSpectrogram::<f32>::new` or
/// `ReassignedSpectrogram::<i8>::new`.
///
/// See the [module documentation](self) for the transform's definition and
/// the [processor conventions](crate::processors) for the shared API shape.
///
/// # Example
///
/// ```no_run
/// use wgpu_sdr::{ReassignedSpectrogram, ReassignedBin, TypedBufferSlice};
///
/// # async fn run(device: &wgpu::Device, queue: &wgpu::Queue, input: wgpu::Buffer) -> wgpu_sdr::Result<()> {
/// let processor = ReassignedSpectrogram::<i8>::new(device, 512)?;
/// let chunks = input.size() as usize / processor.chunk_bytes() as usize;
/// let output = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("reassigned output"),
///     size: processor.output_size(chunks as u64),
///     usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
///     mapped_at_creation: false,
/// });
/// let scratch = device.create_buffer(&wgpu::BufferDescriptor {
///     label: Some("reassigned scratch"),
///     size: processor.scratch_size(chunks as u64),
///     usage: wgpu::BufferUsages::STORAGE,
///     mapped_at_creation: false,
/// });
///
/// let mut encoder = device.create_command_encoder(&Default::default());
/// processor.encode(
///     device,
///     TypedBufferSlice::new(input.slice(..), [chunks as u64, 512, 1])?,
///     TypedBufferSlice::<ReassignedBin>::new(
///         output.slice(..),
///         [2 * chunks as u64, 512, 1],
///     )?,
///     scratch.slice(..),
///     &mut encoder,
/// )?;
/// queue.submit([encoder.finish()]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct ReassignedSpectrogram<T> {
    chunk_size: u32,
    chunk_bytes: u64,
    /// Periodic Hann window.
    window: wgpu::Buffer,
    /// Time-ramped window `(n - N/2) * w[n]`.
    ramped_window: wgpu::Buffer,
    /// Derivative window `(pi/N) * sin(2 pi n / N)`.
    derivative_window: wgpu::Buffer,
    twiddles: wgpu::Buffer,
    state: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    combine_bind_group_layout: wgpu::BindGroupLayout,
    stages: Vec<shared::StagePipeline>,
    /// Last stage of the derivative-window FFT, with the combine store fused in.
    combine_last: shared::StagePipeline,
    state_pipeline: wgpu::ComputePipeline,
    /// Workgroups in the state-update dispatch (fixed by the chunk size).
    state_workgroups: u32,
    /// Required alignment of caller slice offsets for storage bindings.
    buffer_alignment: u64,
    max_frames: u32,
    max_binding_size: u64,
    _input: PhantomData<T>,
}

impl<T> ReassignedSpectrogram<T> {
    fn build(device: &wgpu::Device, chunk_size: usize, input: InputKind) -> Result<Self> {
        let (chunk_size, plan) = shared::plan(chunk_size)?;
        let limits = shared::device_limits(device, &plan, chunk_size)?;

        let window = shared::hann_window(chunk_size);
        let size = f64::from(chunk_size);
        let center = size / 2.0;
        let ramped_window: Vec<f32> = window
            .iter()
            .enumerate()
            .map(|(index, &value)| ((index as f64 - center) * f64::from(value)) as f32)
            .collect();
        let derivative_window: Vec<f32> = (0..chunk_size)
            .map(|index| {
                let phase = std::f64::consts::TAU * f64::from(index) / size;
                (std::f64::consts::PI / size * phase.sin()) as f32
            })
            .collect();

        let window_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned window",
            bytemuck::cast_slice(&window),
            wgpu::BufferUsages::STORAGE,
        );
        let ramped_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned ramped window",
            bytemuck::cast_slice(&ramped_window),
            wgpu::BufferUsages::STORAGE,
        );
        let derivative_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned derivative window",
            bytemuck::cast_slice(&derivative_window),
            wgpu::BufferUsages::STORAGE,
        );
        let twiddle_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned twiddles",
            bytemuck::cast_slice(plan.twiddles()),
            wgpu::BufferUsages::STORAGE,
        );
        let state_buffer = shared::storage_buffer(
            device,
            "wgpu-sdr reassigned overlap state",
            &vec![0u8; chunk_size as usize * 4],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr reassigned bind group layout",
            &[read, write, read, read, write],
        );
        let combine_bind_group_layout = shared::create_bind_group_layout(
            device,
            "wgpu-sdr reassigned combine bind group layout",
            &[read, write, read, read, write, read, read],
        );
        let pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr reassigned pipeline layout",
            &bind_group_layout,
        );
        let combine_pipeline_layout = shared::create_pipeline_layout(
            device,
            "wgpu-sdr reassigned combine pipeline layout",
            &combine_bind_group_layout,
        );

        // The first two FFT chains (windowed and time-ramped) share the plain
        // store; only the bound window differs. The third chain fuses the
        // combine into its last stage.
        let stages = shared::build_stage_pipelines(
            device,
            &pipeline_layout,
            &plan,
            chunk_size,
            input,
            PLAIN_STORE,
            PLAIN_STORE_FN,
            "wgpu-sdr reassigned",
        );
        let last = stages.len() - 1;
        let combine_last = shared::build_stage_pipeline(
            device,
            &combine_pipeline_layout,
            chunk_size,
            last,
            stages.len(),
            &plan.stages()[last],
            input,
            REASSIGNED_STORE_DEFINITION,
            "store_reassigned",
            "wgpu-sdr reassigned combine",
        );

        let state_pipeline = shared::create_pipeline(
            device,
            &pipeline_layout,
            &shared::state_shader(chunk_size, WORKGROUP_SIZE, input),
            "wgpu-sdr reassigned state update",
        );

        Ok(Self {
            chunk_size,
            chunk_bytes: u64::from(chunk_size) * input.sample_bytes,
            window: window_buffer,
            ramped_window: ramped_buffer,
            derivative_window: derivative_buffer,
            twiddles: twiddle_buffer,
            state: state_buffer,
            bind_group_layout,
            combine_bind_group_layout,
            stages,
            combine_last,
            state_pipeline,
            state_workgroups: limits.state_workgroups,
            buffer_alignment: limits.buffer_alignment,
            max_frames: limits.max_frames,
            max_binding_size: limits.max_binding_size,
            _input: PhantomData,
        })
    }

    /// Bytes consumed by one input chunk.
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    /// Bytes produced by `input_chunks` chunks of input.
    pub fn output_size(&self, input_chunks: u64) -> u64 {
        input_chunks
            .saturating_mul(2)
            .saturating_mul(u64::from(self.chunk_size))
            .saturating_mul(REASSIGNED_BIN_BYTES)
    }

    /// Scratch bytes required to process `input_chunks` chunks of input.
    ///
    /// Scratch stores the two auxiliary spectra read by the combine pass and,
    /// when the plan has more than one stage, one working spectrum for the FFT
    /// ping-pong. The caller's output buffer serves as the other ping-pong
    /// side. Scratch is always non-zero and is never read before being
    /// written.
    pub fn scratch_size(&self, input_chunks: u64) -> u64 {
        let spectrum = spectrum_bytes(input_chunks, u64::from(self.chunk_size));
        align_up(spectrum, self.buffer_alignment).saturating_mul(self.regions())
    }

    /// Zero the overlap state so that the next call starts a new stream.
    ///
    /// Records a clear into `encoder`; nothing is submitted. Encode it after
    /// any work whose state update should be discarded and before the next
    /// [`ReassignedSpectrogram::encode`].
    pub fn reset_state(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.state, 0, None);
    }

    /// Record the reassigned spectrogram into `encoder`.
    ///
    /// `input` is a typed slice of complex samples in the processor's input
    /// format, shaped `[chunks, chunk_size, 1]`. `output` is a typed slice of
    /// [`ReassignedBin`] cells, shaped `[2 * chunks, chunk_size, 1]` (see the
    /// [module documentation](self) for the cell layout). `scratch` is a raw
    /// slice and must be at least [`Self::scratch_size`] bytes. All underlying
    /// buffers must be created with [`wgpu::BufferUsages::STORAGE`].
    ///
    /// Only the region described by each typed slice's shape is used; the
    /// backing slices may be larger. The slices must not alias one another;
    /// the transform is not in-place. Slice byte offsets must be aligned to
    /// the device's
    /// [`min_storage_buffer_offset_alignment`](wgpu::Limits::min_storage_buffer_offset_alignment)
    /// (256 bytes on baseline WebGPU), and each used region must fit within
    /// the device's maximum storage-buffer binding size.
    ///
    /// The input may contain at most
    /// `device.limits().max_compute_workgroups_per_dimension` chunks (65535
    /// on baseline WebGPU), because the frame index is carried in the
    /// dispatch's `y` dimension; split longer inputs into several calls.
    ///
    /// Nothing is submitted; the caller finishes and submits the encoder.
    /// `device` must be the device this processor was constructed with; it is
    /// used only to create the per-call bind groups and is not retained.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        input: TypedBufferSlice<'_, Complex<T>>,
        output: TypedBufferSlice<'_, ReassignedBin>,
        scratch: wgpu::BufferSlice<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<()>
    where
        Complex<T>: TypedElement,
    {
        let chunk_samples = u64::from(self.chunk_size);
        let input_shape = input.shape();
        if input_shape[1] != chunk_samples || input_shape[2] != 1 {
            return Err(Error::InvalidShape {
                name: "input",
                expected: "[chunks, chunk_size, 1]",
                actual: input_shape,
            });
        }

        let chunks = input_shape[0];
        if chunks == 0 {
            return Ok(());
        }

        let frames = chunks.checked_mul(2).ok_or(Error::AddressOverflow {
            what: "frame count",
        })?;
        if frames > u64::from(self.max_frames) {
            return Err(Error::TooManyFrames {
                frames,
                maximum: self.max_frames,
            });
        }

        let output_shape = output.shape();
        if output_shape != [frames, chunk_samples, 1] {
            return Err(Error::InvalidShape {
                name: "output",
                expected: "[2 * chunks, chunk_size, 1]",
                actual: output_shape,
            });
        }

        let input_bytes = chunks
            .checked_mul(self.chunk_bytes)
            .ok_or(Error::AddressOverflow {
                what: "input byte length",
            })?;
        let required_output = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(REASSIGNED_BIN_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "output byte length",
            })?;
        let spectrum_bytes = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(COMPLEX_F32_BYTES))
            .ok_or(Error::AddressOverflow {
                what: "spectrum byte length",
            })?;
        let stride = align_up(spectrum_bytes, self.buffer_alignment);
        let required_scratch =
            stride
                .checked_mul(self.regions())
                .ok_or(Error::AddressOverflow {
                    what: "scratch byte length",
                })?;

        self.check_bindable("input", &input, input_bytes)?;
        self.check_bindable("output", &output, required_output)?;
        self.check_bindable("scratch", &scratch, spectrum_bytes)?;
        if scratch.size() < required_scratch {
            return Err(Error::BufferSliceTooSmall {
                name: "scratch",
                required: required_scratch,
                actual: scratch.size(),
            });
        }

        // The output buffer has the largest scalar index: three floats per
        // cell, versus two per auxiliary spectrum sample.
        let max_index = frames
            .checked_mul(chunk_samples)
            .and_then(|count| count.checked_mul(3))
            .ok_or(Error::AddressOverflow {
                what: "sample index",
            })?;
        if max_index > u64::from(u32::MAX) {
            return Err(Error::AddressOverflow {
                what: "sample index",
            });
        }

        let multi_stage = self.stages.len() > 1;
        let (work_slice, aux_w_slice, aux_nw_slice) = if multi_stage {
            (
                scratch.slice(0..spectrum_bytes),
                scratch.slice(stride..stride + spectrum_bytes),
                scratch.slice(2 * stride..2 * stride + spectrum_bytes),
            )
        } else {
            let aux_w = scratch.slice(0..spectrum_bytes);
            let aux_nw = scratch.slice(stride..stride + spectrum_bytes);
            (aux_w, aux_w, aux_nw)
        };

        let input_binding = shared::bind_slice(&input, input_bytes);
        // The output buffer has three floats per cell but only two are needed
        // for a complex spectrum, so it doubles as the second ping-pong
        // buffer. The combine pass overwrites it with the final cells.
        let output_spectrum = shared::bind_slice(&output, spectrum_bytes);
        let output_cells = shared::bind_slice(&output, required_output);
        let work = shared::bind_slice(&work_slice, spectrum_bytes);
        let aux_w = shared::bind_slice(&aux_w_slice, spectrum_bytes);
        let aux_nw = shared::bind_slice(&aux_nw_slice, spectrum_bytes);
        let frames = frames as u32;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wgpu-sdr reassigned spectrogram"),
                timestamp_writes: None,
            });

            // Windowed spectrum, then the time-ramped one, each landed in an
            // auxiliary buffer rather than the caller's output.
            self.dispatch_plain(
                &mut pass,
                device,
                &input_binding,
                &output_spectrum,
                &work,
                &aux_w,
                &self.window,
                frames,
            );
            self.dispatch_plain(
                &mut pass,
                device,
                &input_binding,
                &output_spectrum,
                &work,
                &aux_nw,
                &self.ramped_window,
                frames,
            );

            // Derivative-window spectrum, combined with the two above as its
            // last stage writes to the caller's output.
            self.dispatch_combine(
                &mut pass,
                device,
                &input_binding,
                &output_spectrum,
                &work,
                &output_cells,
                &aux_w,
                &aux_nw,
                &self.derivative_window,
                frames,
            );

            // Save the second half of the last chunk for the next call. The
            // state kernel only reads the source and writes the state buffer,
            // but its layout shares the plain stage bindings.
            let state_bind_group =
                self.create_plain_bind_group(device, input_binding, output_cells, &self.window);
            pass.set_pipeline(&self.state_pipeline);
            pass.set_bind_group(0, &state_bind_group, &[]);
            pass.dispatch_workgroups(self.state_workgroups, 1, 1);
        }

        Ok(())
    }

    /// Number of spectrum-sized scratch regions.
    fn regions(&self) -> u64 {
        if self.stages.len() > 1 { 3 } else { 2 }
    }

    /// Dispatch one FFT chain whose last stage uses the plain store.
    ///
    /// `destination` is the auxiliary spectrum that receives the result.
    /// Inter-stage destinations alternate between the working scratch region
    /// and the caller's output buffer so that no single dispatch binds one
    /// buffer as both read-only and read-write.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_plain(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        input: &wgpu::BufferBinding<'_>,
        output_spectrum: &wgpu::BufferBinding<'_>,
        work: &wgpu::BufferBinding<'_>,
        destination: &wgpu::BufferBinding<'_>,
        first_window: &wgpu::Buffer,
        frames: u32,
    ) {
        let last = self.stages.len() - 1;
        let mut source = input.clone();
        for (index, stage) in self.stages.iter().enumerate() {
            // Backwards from the final auxiliary destination, the stages
            // alternate between the output buffer and the work region.
            let destination = if index == last {
                destination.clone()
            } else if !(last - index).is_multiple_of(2) {
                output_spectrum.clone()
            } else {
                work.clone()
            };
            let window = if index == 0 {
                first_window
            } else {
                &self.window
            };
            let bind_group =
                self.create_plain_bind_group(device, source.clone(), destination.clone(), window);
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, frames, 1);
            source = destination;
        }
    }

    /// Dispatch the FFT chain whose last stage fuses the combine pass.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_combine(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        device: &wgpu::Device,
        input: &wgpu::BufferBinding<'_>,
        output_spectrum: &wgpu::BufferBinding<'_>,
        work: &wgpu::BufferBinding<'_>,
        destination: &wgpu::BufferBinding<'_>,
        aux_w: &wgpu::BufferBinding<'_>,
        aux_nw: &wgpu::BufferBinding<'_>,
        first_window: &wgpu::Buffer,
        frames: u32,
    ) {
        let last = self.stages.len() - 1;
        let mut source = input.clone();
        for index in 0..last {
            let stage = &self.stages[index];
            // The combine stage reads the work region, so the last ordinary
            // stage must write there.
            let next = if (last - 1 - index).is_multiple_of(2) {
                work.clone()
            } else {
                output_spectrum.clone()
            };
            let window = if index == 0 {
                first_window
            } else {
                &self.window
            };
            let bind_group =
                self.create_plain_bind_group(device, source.clone(), next.clone(), window);
            pass.set_pipeline(&stage.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(stage.workgroups, frames, 1);
            source = next;
        }

        // The combine pipeline may itself be a first stage (chunk sizes 2 and
        // 4), so bind the derivative window even when the last stage would not
        // read it.
        let bind_group = self.create_combine_bind_group(
            device,
            source,
            destination.clone(),
            first_window,
            aux_w.clone(),
            aux_nw.clone(),
        );
        pass.set_pipeline(&self.combine_last.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(self.combine_last.workgroups, frames, 1);
    }

    fn create_plain_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
        window: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr reassigned bind group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(destination),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.twiddles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_combine_bind_group(
        &self,
        device: &wgpu::Device,
        source: wgpu::BufferBinding<'_>,
        destination: wgpu::BufferBinding<'_>,
        window: &wgpu::Buffer,
        aux_w: wgpu::BufferBinding<'_>,
        aux_nw: wgpu::BufferBinding<'_>,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wgpu-sdr reassigned combine bind group"),
            layout: &self.combine_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(destination),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.twiddles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: window.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(aux_w),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(aux_nw),
                },
            ],
        })
    }

    fn check_bindable(
        &self,
        name: &'static str,
        slice: &wgpu::BufferSlice<'_>,
        bound_size: u64,
    ) -> Result<()> {
        shared::check_bindable(
            name,
            slice,
            bound_size,
            self.buffer_alignment,
            self.max_binding_size,
        )
    }
}

impl ReassignedSpectrogram<f32> {
    /// Build a reassigned spectrogram processor for complex `f32` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::F32_INPUT)
    }
}

impl ReassignedSpectrogram<i8> {
    /// Build a reassigned spectrogram processor for complex `i8` input.
    ///
    /// `chunk_size` must be a power of two and at least 2.
    pub fn new(device: &wgpu::Device, chunk_size: usize) -> Result<Self> {
        Self::build(device, chunk_size, shared::I8_INPUT)
    }
}

/// Bytes in one spectrum of `input_chunks` chunks.
fn spectrum_bytes(input_chunks: u64, chunk_size: u64) -> u64 {
    input_chunks
        .saturating_mul(2)
        .saturating_mul(chunk_size)
        .saturating_mul(COMPLEX_F32_BYTES)
}

/// Round `value` up to a multiple of `alignment`.
fn align_up(value: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    value.div_ceil(alignment).saturating_mul(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::FftPlan;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
            panic!(
                "reassigned shader failed to parse:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator.validate(&module).unwrap_or_else(|err| {
            panic!(
                "reassigned shader failed validation:\n{}\n--- source ---\n{source}",
                err.emit_to_string(source)
            )
        });
    }

    #[test]
    fn every_generated_shader_validates() {
        for log2 in 1..=12u32 {
            let chunk = 1u32 << log2;
            let plan = FftPlan::new(chunk).unwrap();
            let count = plan.stages().len();

            for (index, stage) in plan.stages().iter().enumerate() {
                for input in [shared::F32_INPUT, shared::I8_INPUT] {
                    validate(&shared::stage_shader(
                        chunk,
                        WORKGROUP_SIZE,
                        index,
                        count,
                        stage,
                        input,
                        PLAIN_STORE,
                        PLAIN_STORE_FN,
                    ));
                }
            }

            for input in [shared::F32_INPUT, shared::I8_INPUT] {
                validate(&shared::stage_shader(
                    chunk,
                    WORKGROUP_SIZE,
                    count - 1,
                    count,
                    &plan.stages()[count - 1],
                    input,
                    REASSIGNED_STORE_DEFINITION,
                    "store_reassigned",
                ));
                validate(&shared::state_shader(chunk, WORKGROUP_SIZE, input));
            }
        }
    }
}
