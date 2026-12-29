# flybrain-tekken

Wire a *Drosophila* (fruit fly) connectome (**MaleCNS v1.0** / **FlyWire**) into a real-time leaky integrate-and-fire (LIF) spiking neural network and let its motor neurons play **Tekken 8** through a virtual Xbox controller.

> **Status: v0 Prototype Scaffold** (experimental side project)
> Currently runs end-to-end on a **synthetic** 2,000-neuron connectome to validate the capture → simulation → virtual-controller loop before plugging in real biological connectome data.

## What This Project Is (and Isn't)

- **Is:** A bio-inspired spiking-network experiment in the spirit of the viral *Drosophila*-plays-Doom / Mario hobbyist projects — exploring how real biological visual-to-motor circuitry (`LC*` → Central Complex → `DN*`) behaves when mapped to a 3D fighting game.
- **Isn't:** A competitive Tekken AI, a matchup-training partner, or an online bot. Run strictly offline in **Practice / Versus CPU** mode.

## Pipeline Overview

```mermaid
flowchart LR
    T8["Tekken 8 (Borderless Window)"] --> CAP["vision/capture.py (mss 60Hz)"]
    CAP --> VIS["vision/vision.py (HP + Distance)"]
    VIS -->|"Sensory Current + Damage Pulse"| SIM["sim/simulation.py (LIFNetwork)"]
    CON["connectome/connectome.py (Synthetic / MaleCNS / FlyWire)"] -->|"Sparse Weight Matrix W"| SIM
    SIM -->|"Motor EMA Activity"| CTRL["control/controller.py (vgamepad XInput)"]
    CTRL --> T8
```

## Repository Structure

| Path | Role |
| :--- | :--- |
| `main.py` | 60 Hz real-time closed loop connecting capture, LIF simulation, reward pulses, and virtual gamepad |
| `connectome/connectome.py` | Sparse `scipy.sparse.csr_matrix` connectome container, CSV loader (`load_from_csv`), and synthetic generator |
| `sim/simulation.py` | Leaky Integrate-and-Fire (`LIFNetwork`) simulator with instantaneous PSP jumps and motor EMA readout |
| `vision/capture.py` | `mss`-based region screen capture |
| `vision/calibrate.py` | One-time OpenCV ROI selector that writes `configs/regions.json` |
| `vision/vision.py` | HSV health-bar fraction estimator, `HealthTracker` delta detector, and placeholder contour distance heuristic |
| `control/controller.py` | Virtual Xbox 360 controller (`vgamepad` / ViGEmBus) mapping 8 motor outputs to stick + face buttons |
| `docs/ARCHITECTURE.md` | Current v0 audit, technical deep-dive, and non-obvious gotchas |
| `docs/ROADMAP.md` | Phased roadmap from v0 scaffold to final showcase build |
| `docs/plans/` | Bite-sized implementation plans for upcoming milestones |

## Quickstart (v0 Synthetic Loop)

### Prerequisites
- Python 3.10+ on Windows
- [ViGEmBus driver](https://github.com/nefarius/ViGEmBus/releases) installed once (required by `vgamepad`)
- Tekken 8 set to **Borderless Windowed** mode (exclusive fullscreen breaks `mss` capture)

### Install & Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. Launch Tekken 8 → **Practice Mode** (so both health bars and both fighters are visible), then pause.
2. Calibrate screen capture regions (run from the repo root):
   ```bash
   python vision/calibrate.py
   ```
   Drag boxes over `player_health`, `opponent_health`, and `play_area`. This writes `configs/regions.json` (gitignored).
3. Run the loop:
   ```bash
   python main.py
   ```
   Press `Ctrl+C` in the terminal to stop and release all virtual controller inputs.

## Known v0 Bugs & Rough Edges

Before wiring in real connectome data, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full audit. Key issues to fix in **v1**:
1. **Controller axis bug:** `control/controller.py` maps `move_fwd` / `move_back` to the Y-axis (jump/crouch) instead of horizontal movement, and uses smoothed analog stick instead of digital D-pad.
2. **No focus failsafe:** Alt-tabbing out of Tekken 8 leaves the virtual gamepad spamming inputs into Windows/Steam until you kill the script.
3. **Refractory off-by-one:** `sim/simulation.py` decrements `refractory` on the same tick a neuron spikes, cutting `refractory_steps` short by 1 tick.
4. **Raw synapse counts will saturate real connectomes:** `load_from_csv()` feeds raw EM synapse counts (`1–1000+`) directly as voltage jumps with `v_threshold = 1.0`, which causes runaway network-wide spiking without normalization and real neurotransmitter polarity.
5. **No headless test mode or test suite:** You currently cannot verify network dynamics without Tekken 8 + ViGEmBus running.

## Documentation

- **[Architecture & Technical Gotchas](docs/ARCHITECTURE.md)** — Module breakdown, biological/simulation traps, and Tekken-specific engineering details.
- **[Project Roadmap & Final Vision](docs/ROADMAP.md)** — Milestones from v0 scaffold to real connectome, vision upgrade, plasticity, and live neural visualizer.
- **[v1 Foundation Plan](docs/plans/2026-12-30-flybrain-tekken-v1-foundation.md)** — Step-by-step plan to fix v0 bugs and make the pipeline testable headless.
