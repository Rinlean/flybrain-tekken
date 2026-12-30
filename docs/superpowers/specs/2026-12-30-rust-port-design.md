# Rust Port Design (`flybrain-tekken`)

**Date:** 2026-12-30  
**Status:** Approved

## Intent & Why

Port the completed v1 `flybrain-tekken` Python prototype (~1,000 LOC) to a native Windows **Rust** crate before starting Phase 2 (real 5k–25k+ *Drosophila* connectome integration), Phase 3 (retinotopic vision + DXGI capture), and Phase 4 (R-STDP plasticity + 60 FPS `egui` neural telemetry).

Although Python meets the `16.67 ms` frame budget on the 2,000-neuron synthetic connectome (`~1.7 ms/frame`), scaling to 25k–166k real neurons, per-synapse R-STDP eligibility traces, low-latency Windows capture, and a live 60 FPS telemetry overlay is a natural fit for zero-allocation event-driven Rust.

## Goals

- Full behavioral parity with v1 across `connectome`, `sim`, `vision`, `capture`, `control`, and the `60 Hz` / `--headless` CLI runner.
- Event-driven sparse CSR LIF simulation that iterates only over active spiking neurons per substep with zero per-substep heap allocations.
- Zero-OpenCV pure-Rust vision (`health_fraction`, `HealthTracker`, `estimate_distance`) compatible with the existing `configs/regions.json` schema.
- Native Windows capture (`BitBlt` + DPI awareness behind a `FrameCapture` trait for future DXGI drop-in), native Windows focus guard (`GetForegroundWindow`) and `F12` kill-switch (`GetAsyncKeyState`), and `vigem-client` virtual Xbox 360 gamepad with `--headless` dry-run mode.
- Full test coverage via `cargo test` matching and extending all 16 Python v1 unit tests.

## Non-Goals

- Real MaleCNS/FlyWire connectome fetching (`neuprint-python`) — remains an offline Python script in `scripts/` for Phase 2.
- Native `egui` ROI calibrator or telemetry UI — deferred to Phase 4; keep `scripts/calibrate.py` as a lightweight helper for now.
- DXGI Desktop Duplication capture, ONNX fighter detection, or R-STDP plasticity — deferred to Phases 3–4.
- Online/multiplayer play or game-memory reading.

## Anti-Goals

- Pulling in `opencv-rust` (heavy C++/LLVM build friction on Windows).
- Regressing safety controls (missing focus guard, missing `F12` / `Ctrl+C` controller release-all, or panicking on malformed frames/configs).
- Leaving two diverging runtimes (Python + Rust) in the repo.

## Constraints

- **Platform:** Windows x86-64 primary target (existing toolchain: `rustc 1.98.1`, `cargo 1.98.1`); pure-logic modules (`connectome`, `sim`, `vision`, `decode_motor_activity`) and `--headless` mode must compile and pass `cargo test` without Tekken 8 or ViGEmBus installed.
- **Config compatibility:** Preserve `configs/regions.json` format (`{"player_health": {"left", "top", "width", "height"}, "opponent_health": ..., "play_area": ...}`).
- **Git preservation:** Tag the final Python v1 commit as `v1-python` before removing the superseded Python runtime modules.

## Approaches Considered

1. **Clean Rust crate at repo root (Selected):** Tag `v1-python`, move `vision/calibrate.py` to `scripts/calibrate.py`, remove superseded Python runtime modules, and place `Cargo.toml` + `src/` at repo root. Cleanest layout and single source of truth.
2. **Side-by-side `rust/` directory:** Build Rust in `rust/` alongside Python v1, then delete Python later. Avoids immediate cutover but adds duplication and a later move churn.
3. **Hybrid (`PyO3` / `maturin`):** Port only `connectome` + `sim` to a Python extension. Smallest diff, but misses native Windows capture, single-binary distribution, and `egui` UI headroom.

## Decided Architecture

```text
Cargo.toml
src/
  lib.rs          # Public module exports
  connectome.rs   # CsrMatrix, Connectome, load_from_csv (NT polarity + log1p_row), build_synthetic_connectome
  sim.rs          # LIFParams, LIFNetwork (event-driven CSR, 16x substeps, EMA motor readout)
  vision.rs       # Frame (BGRA), Anchor, health_fraction, HealthTracker, estimate_distance
  capture.rs      # Region, RegionsConfig, FrameCapture trait, Win32RegionCapture (BitBlt + DPI awareness)
  control.rs      # MotorState, decode_motor_activity, TekkenController (dry_run + vigem-client), focus guard + F12
  main.rs         # clap CLI (--headless, --steps, --no-focus-guard, --config), 60 Hz loop, Ctrl+C release-all
scripts/
  calibrate.py    # Preserved ROI calibration helper writing configs/regions.json
```

## Left to the Builder

- Exact crate versions (current stable compatible with Rust 1.98: `clap`, `csv`, `rand`, `serde`, `serde_json`, `vigem-client`, `windows`, `ctrlc`).
- Internal CSR construction helpers (e.g., sorting/summing duplicate `(pre, post)` edges) and exact Otsu/connected-components implementation details as long as tests pass.
- Updating `README.md`, `docs/ARCHITECTURE.md`, and `docs/ROADMAP.md` to reflect the Rust v1 runtime.
