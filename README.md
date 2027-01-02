# flybrain-tekken

[![CI](https://github.com/Rinlean/flybrain-tekken/actions/workflows/ci.yml/badge.svg)](https://github.com/Rinlean/flybrain-tekken/actions/workflows/ci.yml)
[![Progress](https://img.shields.io/badge/Core_Progress-100%25_(Phase_6_Bio--Hybrid_In_Progress)-brightgreen)](#project-progress)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg)](Cargo.toml)
[![Platform](https://img.shields.io/badge/Platform-Windows-0078D6.svg)](#prerequisites)

Wire a real *Drosophila* (fruit fly) connectome (**MaleCNS v1.0** / **FlyWire**) into a real-time leaky integrate-and-fire (LIF) spiking neural network in **Rust** and let its descending motor neurons play **Tekken 8** through a virtual Xbox 360 controller.

> **Status: Phase 4 In Progress — Native `egui` Desktop App & Mushroom Body R-STDP** *(experimental side project)*
> Launch the native Rust desktop studio with `cargo run --release -- --ui` for guided setup, drag-to-calibrate ROI picking, live 60 FPS neural telemetry (spike raster, `16×8` fly-vision heatmap, virtual gamepad), and three-factor Mushroom Body (`KC → MBON`) R-STDP learning with persistent checkpoints (`~0.52 ms/frame` on the 11,446-neuron / 330,104-synapse MaleCNS v1.0 connectome vs. the `16.67 ms` 60 Hz budget). The original Python v1 prototype is preserved at git tag `v1-python`.

---

## Project Progress

**Core Roadmap (Phases 0–5):** `██████████████████████████████` **100%** · **Phase 6 (Bio-Hybrid Playability):** `🚧 In Progress`

| Phase | Milestone | Status | Highlights |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Synthetic Scaffold | ✅ Complete | Initial Python prototype, module layout, architecture audit |
| **Phase 1** | v1 Foundation & Rust Port | ✅ Complete | Event-driven CSR LIF (`16×` sub-stepping), pure-Rust vision, Win32 capture, `vigem-client` digital D-pad, focus guard + `F12` kill-switch |
| **Phase 2** | Real *Drosophila* Connectome | ✅ Complete | MaleCNS v1.0 GCS fetcher, 11.4k-neuron / 330k-synapse `LC*/CX/MB/DN*` subnetwork, Dale's-law NT polarity, `--validate-impulse` |
| **Phase 3** | Fly-Vision Front-End & I/O | ✅ Complete | `16×8` retinotopic optical flow & `LPLC2` radial looming -> `LC*(L/R)`, DXGI Desktop Duplication capture (`--capture auto\|dxgi\|gdi`), stateful motor decoder (hold/tap, `1+2`/`3+4` chords, block-on-looming) |
| **Phase 4** | Native UI, R-STDP & Telemetry | ✅ Complete | Native `egui`/`eframe` desktop studio (`--ui`), two-timescale Mushroom Body R-STDP (`--train --checkpoint --prior`), `--record`/`--imitate`, additive CPG motifs, 10-round `--eval-benchmark` harness |
| **Phase 5** | Matchup Visual Cortex | ✅ Complete | Pure-Rust 2D pose + temporal move classifier, Practice frame-data HUD OCR auto-labeler, working-memory interneurons, DN population readout, KBD/defense CPGs, Heat/Rage HUD detectors |
| **Phase 6** | Bio-Hybrid Playability & Polish | 🚧 In Progress | ✅ Live Tekken 8 verified (`TEKKEN™8` focus + `F10` Start bind), ✅ Auto-Homeostasis (`15–25 Hz`), ✅ TekkenDocs/Wavu JSON & CSV movelist importer + 19-move **Jun Kazama** preset, ✅ Local UDP offline state bridge (`16f` human reaction delay), ✅ Obsidian Studio UI redesign; remaining: live Jun imitation recording & optional external offline UDP exporter |

See **[docs/ROADMAP.md](docs/ROADMAP.md)** for the full milestone breakdown and definition of done.

---

## What This Project Is (and Isn't)

- **Is:** A bio-inspired spiking-network experiment in the spirit of *Drosophila*-plays-Doom/Mario projects — exploring how real biological visual-to-motor circuitry (`LC*` → Central Complex → `DN*`) behaves when mapped to a 3D fighting game.
- **Isn't:** A competitive Tekken AI, a matchup-training partner, or an online bot. It never reads game memory or injects DLLs, and must be run **strictly offline** in **Practice / Versus CPU / Local Versus** mode.

## Pipeline Overview

```mermaid
flowchart LR
    T8["Tekken 8 (Borderless Window)"] --> CAP["src/capture.rs (Win32 BitBlt 60Hz)"]
    CAP --> VIS["src/vision.rs (Pure-Rust HP + Distance)"]
    VIS -->|"Sensory Current + Damage Pulse"| SIM["src/sim.rs (Event-Driven LIFNetwork)"]
    CON["src/connectome.rs (Synthetic / MaleCNS / FlyWire)"] -->|"Sparse CSR Matrix W"| SIM
    SIM -->|"Motor EMA Activity"| CTRL["src/control.rs (vigem-client XInput)"]
    CTRL --> T8
```

## Quickstart

### Prerequisites
- **Rust toolchain** (`rustc` / `cargo`, edition 2021) — [install via rustup](https://rustup.rs/)
- **Python 3.10+** *(optional, only needed for connectome fetching & ROI calibration)*:
  ```bash
  pip install -r scripts/requirements.txt
  ```
- **[ViGEmBus driver](https://github.com/nefarius/ViGEmBus/releases)** *(Windows only; required for live virtual controller mode, not needed for `--headless` or `cargo test`)*
- **Tekken 8** set to **Borderless Windowed** mode *(required for live Win32 capture)*

### 1. Native Desktop App (Recommended)
```bash
cargo run --release -- --ui
```
Launches the native `egui`/`eframe` desktop studio with guided setup, drag-to-calibrate ROI picking, P1/P2 & live `synaptic_gain` controls, R-STDP checkpoint persistence, and the 60 FPS neural telemetry dashboard.

### 2. Test & Headless Benchmark (No Tekken 8 or ViGEmBus Required)
```bash
cargo test
cargo run --release -- --headless --steps 120
```

### 2. Real *Drosophila* Connectome (MaleCNS v1.0)
1. Fetch and export the sensorimotor subnetwork (`LC*` + `CX` + `MB` + `DN*` + 1-hop bridges) into gitignored `data/`:
   ```bash
   python scripts/fetch_connectome.py
   ```
   *(Downloads public Janelia MaleCNS v1.0 Arrow Feather tables from Google Cloud Storage into `data/cache/` — no auth token required.)*
2. Validate left vs. right `LC → DN` impulse-response lateralization and firing-rate stability:
   ```bash
   cargo run --release -- --neurons data/neurons.csv --synapses data/synapses.csv --validate-impulse
   ```
3. Run headless or live with the real connectome:
   ```bash
   cargo run --release -- --headless --neurons data/neurons.csv --synapses data/synapses.csv --steps 120
   cargo run --release -- --neurons data/neurons.csv --synapses data/synapses.csv --side p2
   ```

### 3. Live Mode (Offline Practice / Local Versus)
1. Launch Tekken 8 → **Practice Mode** (so both health bars and both fighters are visible), then pause.
2. Calibrate screen capture regions (one-time per monitor/resolution; writes gitignored `configs/regions.json`):
   ```bash
   python scripts/calibrate.py
   ```
3. Run the live loop:
   ```bash
   cargo run --release
   ```
   To play as **P1** and fight the flybrain on **P2** in Local Versus (without editing `configs/regions.json`):
   ```bash
   cargo run --release -- --side p2
   ```
   Press **F12** or **Ctrl+C** to stop and immediately release all virtual controller inputs. Alt-tabbing out of Tekken 8 automatically releases all inputs until Tekken 8 regains focus (disable with `--no-focus-guard`).

---

## CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--headless` | `false` | Run with synthetic frames and dry-run controller (no Tekken 8 or ViGEmBus required) |
| `--steps <N>` | `120` (headless) / infinite (live) | Number of 60 Hz frames to execute before exiting |
| `--side <p1\|p2>` | `p1` | Which fighter side the flybrain controls (`p2` lets you fight it as P1 in Local Versus) |
| `--no-focus-guard` | `false` | Disable the Tekken 8 foreground-window safety guard in live mode |
| `--config <PATH>` | `configs/regions.json` | Path to calibrated screen-region JSON file |
| `--neurons <PATH>` | *(synthetic)* | Path to exported connectome neurons CSV (`id,type,nt_type[,side]`; requires `--synapses`) |
| `--synapses <PATH>` | *(synthetic)* | Path to exported connectome synapses CSV (`pre_id,post_id,weight`; requires `--neurons`) |
| `--synaptic-gain <F64>` | `1.0` | Synaptic gain multiplier for LIF voltage integration |
| `--capture <auto\|dxgi\|gdi>` | `auto` | Screen capture backend in live mode (`auto` prefers DXGI Desktop Duplication with Win32 GDI fallback) |
| `--train` | `false` | Enable three-factor Mushroom Body (`KC → MBON`) R-STDP online plasticity |
| `--learning-rate <F64>` | `0.05` | R-STDP learning rate when `--train` is active |
| `--checkpoint <PATH>` | *(none)* | Load existing R-STDP weights on startup and save updated weights on exit |
| `--ui` | `false` | Launch the native `egui`/`eframe` desktop studio, ROI calibrator, Movelist & Offline Bridge tab, and 60 FPS telemetry dashboard (default when launched with no arguments) |
| `--movelist <PATH\|jun>` | *(none)* | Load a character movelist (`jun` for built-in Jun Kazama preset, or a TekkenDocs/Wavu JSON/CSV path) into the additive CPG bank |
| `--auto-homeostasis` | `false` | Automatically regulate synaptic gain to keep MaleCNS firing rates in the `15–25 Hz` sweet spot |
| `--bridge <ADDR>` | *(disabled)* | Optional local UDP address (e.g. `127.0.0.1:17888`) for the offline Tekken 8 state bridge (falls back to Vision when idle) |
| `--reaction-delay <N>` | `16` | Biological visual-motor reaction delay (frames, ~267 ms) applied to UDP bridge opponent cues |
| `--validate-impulse` | `false` | Run offline left/right `LC → DN` impulse-response lateralization check and exit |

---

## Repository Structure

| Path | Role |
| :--- | :--- |
| `Cargo.toml` | Rust crate manifest (`flybrain-tekken`) |
| `src/main.rs` | `clap` CLI & 60 Hz real-time / `--headless` closed loop with focus guard, `F12` kill-switch, and `Ctrl+C` release-all |
| `src/connectome.rs` | Sparse CSR connectome container, CSV loader (`load_from_csv` with *Drosophila* NT polarity & `log1p_row` normalization), and synthetic layered generator |
| `src/sim.rs` | Event-driven LIF simulator (`LIFNetwork`) with `16×` sub-stepping (`~1 ms`), zero per-substep allocations, and motor EMA readout |
| `src/vision.rs` | Pure-Rust BGRA→HSV anchored health-bar estimator, `HealthTracker` delta detector, and Otsu 2-blob distance heuristic |
| `src/capture.rs` | `RegionsConfig` (`configs/regions.json`), `FrameCapture` trait, DPI awareness, and Win32 `BitBlt` region capture |
| `src/control.rs` | Virtual Xbox 360 controller (`vigem-client` / ViGEmBus) mapping 8 egocentric motor outputs to digital D-pad + face buttons, plus `--headless` dry-run mode |
| `tests/headless_cli.rs` | End-to-end headless CLI & CSV connectome integration tests |
| `scripts/fetch_connectome.py` | Fetches & caches MaleCNS v1.0 flat-connectome tables (public GCS, no token required) and exports a 5k–25k `LC*/CX/MB/DN*` subnetwork to `data/neurons.csv` & `data/synapses.csv` |
| `scripts/calibrate.py` | Lightweight ROI calibration helper that writes `configs/regions.json` (until Phase 4 `egui` UI) |
| `scripts/requirements.txt` | Python dependencies for `fetch_connectome.py` and `calibrate.py` |
| `docs/ARCHITECTURE.md` | Technical architecture, neuroscience & Tekken-specific engineering notes |
| `docs/ROADMAP.md` | Phased roadmap from v1 Rust foundation to real connectome, vision upgrade, plasticity, and live telemetry |

---

## Troubleshooting

- **Black capture / 0% HP readings:** Make sure Tekken 8 is running in **Borderless Windowed** mode (not Exclusive Fullscreen), then re-run `python scripts/calibrate.py`.
- **ViGEmBus connection error:** Install the [ViGEmBus driver](https://github.com/nefarius/ViGEmBus/releases) and reboot if prompted. Use `--headless` to verify the simulator without ViGEmBus.
- **No inputs sent in live mode:** The foreground focus guard only sends controller inputs while the Tekken 8 window is active. Click back into Tekken 8 (or pass `--no-focus-guard` for debugging).
- **Windows DPI scaling mismatch:** Both `scripts/calibrate.py` and `src/capture.rs` enable per-monitor DPI awareness (`SetProcessDpiAwareness(2)`). If you change monitor resolution or Windows display scaling, re-run `python scripts/calibrate.py`.
- **Connectome firing rate too low/high on custom exports:** Sweep `--synaptic-gain` (default `1.0`) while checking `--validate-impulse` to keep mean firing rates in the healthy `5–40 Hz` band.

---

## Documentation

- **[Architecture & Technical Gotchas](docs/ARCHITECTURE.md)** — Module breakdown, biological/simulation traps, and Tekken-specific engineering details.
- **[Project Roadmap & Final Vision](docs/ROADMAP.md)** — Milestones from v1 Rust foundation to real connectome, vision upgrade, plasticity, and live neural visualizer.
- **[Contributing Guide](CONTRIBUTING.md)** — Setup, verification checklist, and PR conventions.
- **[Changelog](CHANGELOG.md)** — Release and milestone history.
- **[Rust Port Design Spec](docs/superpowers/specs/2026-12-30-rust-port-design.md)** & **[Implementation Plan](docs/superpowers/plans/2026-12-30-rust-port.md)**.

## Data Attribution & Disclaimer

- **Connectome Data:** Real biological connectivity is fetched directly at runtime from the public **Janelia FlyEM MaleCNS v1.0** flat-connectome release on Google Cloud Storage (`flyem-male-cns/v1.0`). No connectome datasets are redistributed in this repository; please cite and follow the upstream [Janelia FlyEM / neuPrint](https://neuprint.janelia.org/) terms when using exported data.
- **Fair Play & Trademarks:** *Tekken 8* is a trademark of Bandai Namco Entertainment Inc. This project is an unofficial, non-commercial educational experiment with no affiliation to Bandai Namco. Run strictly offline in Practice / Versus CPU / Local Versus mode.

## License

Licensed under the **[MIT License](LICENSE)**.
