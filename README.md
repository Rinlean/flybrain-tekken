# flybrain-tekken

Wire a *Drosophila* (fruit fly) connectome (**MaleCNS v1.0** / **FlyWire**) into a real-time leaky integrate-and-fire (LIF) spiking neural network in **Rust** and let its motor neurons play **Tekken 8** through a virtual Xbox 360 controller.

> **Status: v1 Rust Foundation** (experimental side project)
> Runs end-to-end in native Rust on a **synthetic** 2,000-neuron connectome (`~0.12 ms/frame` headless vs. `16.67 ms` 60 Hz budget) with full `cargo test` coverage, ready for Phase 2 real connectome integration. The original Python v1 prototype is preserved at git tag `v1-python`.

## What This Project Is (and Isn't)

- **Is:** A bio-inspired spiking-network experiment in the spirit of the viral *Drosophila*-plays-Doom / Mario hobbyist projects — exploring how real biological visual-to-motor circuitry (`LC*` → Central Complex → `DN*`) behaves when mapped to a 3D fighting game.
- **Isn't:** A competitive Tekken AI, a matchup-training partner, or an online bot. Run strictly offline in **Practice / Versus CPU** mode.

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

## Repository Structure

| Path | Role |
| :--- | :--- |
| `Cargo.toml` | Rust crate manifest (`flybrain-tekken`) |
| `src/main.rs` | `clap` CLI & 60 Hz real-time / `--headless` closed loop with focus guard, `F12` kill-switch, and `Ctrl+C` release-all |
| `src/connectome.rs` | Sparse CSR connectome container, CSV loader (`load_from_csv` with Drosophila NT polarity & `log1p_row` normalization), and synthetic layered generator |
| `src/sim.rs` | Event-driven LIF simulator (`LIFNetwork`) with 16× sub-stepping (`~1 ms`), zero per-substep allocations, and motor EMA readout |
| `src/vision.rs` | Pure-Rust BGRA→HSV anchored health-bar estimator, `HealthTracker` delta detector, and Otsu 2-blob distance heuristic |
| `src/capture.rs` | `RegionsConfig` (`configs/regions.json`), `FrameCapture` trait, DPI awareness, and Win32 `BitBlt` region capture |
| `src/control.rs` | Virtual Xbox 360 controller (`vigem-client` / ViGEmBus) mapping 8 egocentric motor outputs to digital D-pad + face buttons, plus `--headless` dry-run mode |
| `tests/headless_cli.rs` | End-to-end headless CLI integration test |
| `scripts/calibrate.py` | Lightweight ROI calibration helper that writes `configs/regions.json` (until Phase 4 `egui` UI) |
| `docs/ARCHITECTURE.md` | Technical architecture, neuroscience & Tekken-specific engineering notes |
| `docs/ROADMAP.md` | Phased roadmap from v1 Rust foundation to real connectome, vision upgrade, plasticity, and live telemetry |

## Quickstart (v1 Rust Runtime)

### Prerequisites
- Rust toolchain (`rustc` / `cargo`) on Windows
- [ViGEmBus driver](https://github.com/nefarius/ViGEmBus/releases) installed once (required for live controller mode; not needed for `--headless` or `cargo test`)
- Tekken 8 set to **Borderless Windowed** mode

### Test & Headless Benchmark (No Tekken 8 or ViGEmBus Required)
```bash
cargo test
cargo run --release -- --headless --steps 120
```

### Live Mode (Offline Practice / Versus CPU)
1. Launch Tekken 8 → **Practice Mode** (so both health bars and both fighters are visible), then pause.
2. Calibrate screen capture regions (one-time per resolution; writes gitignored `configs/regions.json`):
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
   Press **F12** or **Ctrl+C** to stop and release all virtual controller inputs. Alt-tabbing out of Tekken 8 automatically releases all inputs until Tekken 8 regains focus (disable with `--no-focus-guard`).

## Documentation

- **[Architecture & Technical Gotchas](docs/ARCHITECTURE.md)** — Module breakdown, biological/simulation traps, and Tekken-specific engineering details.
- **[Project Roadmap & Final Vision](docs/ROADMAP.md)** — Milestones from v1 Rust foundation to real connectome, vision upgrade, plasticity, and live neural visualizer.
- **[Rust Port Design Spec](docs/superpowers/specs/2026-12-30-rust-port-design.md)** & **[Implementation Plan](docs/superpowers/plans/2026-12-30-rust-port.md)**.
