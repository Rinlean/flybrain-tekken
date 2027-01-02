# Changelog

All notable changes to `flybrain-tekken` are documented in this file.

## [Unreleased]

## [0.4.0] — Phase 4 (Part 1): Native `egui` Desktop App & Mushroom Body R-STDP

### Added
- Native `egui`/`eframe` desktop studio (`src/ui.rs`, launched with `--ui`) featuring:
  - Guided setup sidebar with MaleCNS v1.0 fetcher, calibration/focus readiness badges, P1/P2 & capture backend controls, live `synaptic_gain` / R-STDP sliders, and Start/Stop synced with the `F12` kill-switch.
  - Interactive drag-to-calibrate Visual ROI Calibrator (`configs/regions.json` saved directly in Rust with optional 3-second Alt-Tab capture timer).
  - 60 FPS Neural Telemetry Dashboard: `16×8` retinotopic optical-flow & looming heatmap, virtual Xbox 360 gamepad overlay, 8 descending-neuron bars, `LC → CX → MB → DN` pathway bars, 64-neuron color-coded spike raster, and rolling HP/looming/rate traces.
- Three-factor Mushroom Body (`KC → MBON`) Reward-Modulated STDP plasticity engine (`src/plasticity.rs`) with STDP & eligibility traces, Dale's-law sign preservation & weight clamping, and validated JSON checkpoint save/load (`--train`, `--learning-rate`, `--checkpoint`).
- Shared thread-safe simulation & telemetry engine (`src/engine.rs`) unifying CLI and GUI execution.

## [0.3.0] — Phase 3: Fly-Vision Front-End & Fighting-Game I/O

### Added
- Retinotopic `16×8` optical-flow & `LPLC2`-inspired 4-arm radial looming encoder (`FlyVisionEncoder` in `src/vision.rs`), separating true looming expansion from pure translation and receding motion.
- Modality- and hemisphere-aware sensory current mapping (`SensoryChannel`, `encode_sensory_currents` in `src/connectome.rs`) routing looming cues to `LC4`/`LC6`/`LC16`/`LPLC2` and motion cues to `LC10*`/`LPLC1`/`LPLC4` with automatic P2 horizontal mirroring.
- Stateful Tekken-native motor decoder (`MotorDecoder` in `src/control.rs`) with hysteresis, sidestep tap + cooldown vs. crouch hold, attack pulse/cooldown, `1+2`/`3+4` chord synchronization, and block-on-looming reflex bias.
- Low-latency Windows DXGI Desktop Duplication capture (`DxgiRegionCapture`, `--capture auto|dxgi|gdi` in `src/capture.rs`) with cached timeout handling, `ACCESS_LOST` recovery, multi-monitor output selection, and automatic GDI `BitBlt` fallback.
- Full-desktop GDI snapshot helper (`grab_desktop_snapshot`) in `src/capture.rs` for upcoming in-app ROI calibration.

### Previously in Unreleased
- MIT open-source license (`LICENSE`) and public `Cargo.toml` metadata.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `cargo fmt`, `cargo clippy`, `cargo test`, and a headless release smoke test on Windows.
- `CONTRIBUTING.md`, `CHANGELOG.md`, and `scripts/requirements.txt`.
- Main `README.md` project progress bar, CLI reference table, troubleshooting guide, and MaleCNS v1.0 / FlyWire data attribution.

## [0.2.0] — Phase 2: Real *Drosophila* Connectome Integration

### Added
- `scripts/fetch_connectome.py`: downloads and caches Janelia MaleCNS v1.0 Arrow Feather flat-connectome tables from public GCS (zero auth) and exports a connected 11,446-neuron / 330,104-synapse `LC*`/`CX`/`MB`/`DN*` + 1-hop bridge subnetwork to `data/neurons.csv` & `data/synapses.csv`.
- CSV connectome loader (`src/connectome.rs`) with *Drosophila* neurotransmitter polarity (`ACH` excitatory `+`, `GABA`/`GLUT` inhibitory `-`), `log1p_row` postsynaptic L1 normalization, optional `side` column, and strict ID/weight validation.
- Fixed-slot biological pool resolution (`DNp09`, `MDN`, `DNa01`, `DNp01`, `DNa02`) and `--neurons`, `--synapses`, `--synaptic-gain` CLI flags.
- Offline `--validate-impulse` mode verifying left vs. right `LC → DN` ipsilateral lateralization (`1.955` asymmetry shift) and post-stimulus firing-rate decay (`0.00 Hz`).

### Performance
- Real 11,446-neuron / 330,104-synapse connectome runs at `~0.68 ms/frame` mean (`0.94 ms` max) headless vs. the `16.67 ms` 60 Hz frame budget.

## [0.1.0] — Phase 1: v1 Solid Foundation & Rust Port

### Added
- Complete native Rust rewrite of the real-time loop (`src/connectome.rs`, `src/sim.rs`, `src/vision.rs`, `src/capture.rs`, `src/control.rs`, `src/main.rs`) with 21 unit and integration tests.
- Event-driven sparse CSR LIF simulator with `16×` (`~1 ms`) sub-stepping, fixed refractory handling, and zero per-substep heap allocations.
- Pure-Rust BGRA→HSV anchored multi-color health-bar scanner, `HealthTracker`, DPI-aware Win32 `BitBlt` region capture, and `vigem-client` virtual Xbox 360 controller.
- Egocentric digital D-pad mapping with `--side p1|p2` support, Tekken 8 foreground-window focus guard, `F12` kill-switch, and `Ctrl+C` release-all.
- Headless benchmark mode (`--headless --steps N`) requiring neither Tekken 8 nor ViGEmBus.

### Notes
- The original Python v1 prototype is preserved at git tag `v1-python`.
