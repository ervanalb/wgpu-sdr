# CLAUDE.md

Guidance for Claude Code working in this repository.

## Project

`wgpu-sdr` is GPU-accelerated signal processing for software-defined radio,
built on [`wgpu`](https://wgpu.rs) and WGSL compute shaders. It targets native
(Vulkan/Metal/DX12/OpenGL) and the browser through WebGPU, and has no external
DSP dependency: the FFT planning and shader code live in this crate.

The crate has two layers:

- **Kernels** (`src/kernels.rs`): WGSL source templates assembled with
  `format!` from compile-time parameters and fused fragments.
- **Processors** (`src/processors/`): the primary API. Each owns its pipelines,
  bind-group layouts, windows, twiddle tables, and streaming state, and records
  dispatches through `encode` into a caller-owned `CommandEncoder`.

Supporting modules: `src/fft.rs` (Stockham radix-4/2 and Bluestein planning),
`src/slice.rs` (`TypedBufferSlice` with a 3-D shape), `src/error.rs`.

Processor conventions worth preserving:

- Inputs are never mutated; one input may feed several processors.
- Scratch is dead after a run and may be shared; a processor may require
  multiple distinct scratch buffers.
- Run-to-run state lives in processor-owned buffers, not in `encode`.
- `encode` records work and never submits.
- Slices are bound directly: offsets must satisfy the device's
  `min_storage_buffer_offset_alignment`, and regions must fit the maximum
  storage-buffer binding size.

## Commands

```console
cargo fmt --all
cargo check --all-targets
cargo test                 # unit + GPU integration tests
cargo test --doc           # doc examples must compile
cargo doc --no-deps        # must finish without warnings
cargo check --target wasm32-unknown-unknown
```

GPU integration tests in `tests/` use `rustfft` for host references and skip
themselves when no wgpu adapter is available; do not treat a skip as a pass
for new GPU behavior, but do keep the suite runnable headless.

## Documentation

Documentation is part of every change, not a follow-up. When you change code,
update the docs that describe it in the same change.

- **Keep docs current with all changes.** A change to a constructor, `encode`
  signature, buffer shape or usage, scratch count, state/reset behavior, output
  size helper, numeric definition, or test strategy requires updating the
  affected `//!` module docs, item docs, and `README.md`.
- **Processor docs have a fixed shape:** high-level overview, a `# Example`,
  low-level details, and a `# Buffer contract`. Keep that order.
- **README stays high-level:** an overview, a few short examples, and design
  notes. Per-processor nuts and bolts (formulas, buffer tables, usage flags)
  belong in the processor's rustdoc module, not the README.
- **Public items need docs.** The crate uses `#![warn(missing_docs)]` and
  `#![warn(missing_debug_implementations)]`.
- **Doc examples must compile.** Added or edited examples need `cargo test
  --doc` to pass; use `no_run` for code that needs a device.
- **No rustdoc warnings.** Run `cargo doc --no-deps` and keep it clean. Escape
  `|` inside Markdown tables as `\|`.
- **Tests cited in docs must exist.** If the README or docs describe what a
  test verifies, verify against the actual test code (for example, the FFT
  tests compare against `rustfft`, not a hand-written direct DFT).

## Writing style: declarative, not historical

Comments and documentation describe **what the code is and does now**. Do not
narrate how the code got there.

- Do not write "previously", "used to", "was changed to", "now uses", "no
  longer", or similar change history in comments or docs.
- Do not describe removed approaches, intermediate refactors, or the sequence
  of edits that produced the current state.
- State invariants and reasons where they are non-obvious, but state them as
  facts about the current code.
- Git history records the path taken; the source and docs should read as if the
  current design were the intended one.

## Commits

Make a git commit after completing a coherent change.

1. Run `cargo fmt --all`, `cargo check --all-targets`, and the relevant tests
   (`cargo test`, `cargo test --doc`) first.
2. Stage only the files for this change. Do not commit build output
   (`target/`) or unrelated workspace files.
3. Use an imperative subject line (for example, "Add row power processor"),
   with a body explaining the what and why when it is not obvious.
4. End the commit message with:

   ```text
   Co-Authored-By: Claude Code <noreply@anthropic.com>
   ```

5. Commit on the current branch. Do not push, force-push, or rewrite history
   unless the user explicitly asks.
