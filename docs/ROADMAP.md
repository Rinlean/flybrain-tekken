# Roadmap & Final Project Vision

## What the "Final Project" Looks Like

The finished **flybrain-tekken** experiment is an interactive, real-time **biological connectome showcase** where a curated *Drosophila* sensorimotor subnetwork (from MaleCNS v1.0 / FlyWire) perceives Tekken 8 through a fly-like visual front-end, processes it through biologically grounded LIF dynamics with real neurotransmitter signs, and controls a fighter offline — accompanied by a **live neural telemetry overlay** so you can *watch* the fly's visual, central-complex, and descending motor neurons fire as it reacts to punches, distance, and damage.

### Final Definition of Done
- **Real connectome running at 60 FPS** (sub-stepped at `dt = 1 ms`) with verified Dale's-law polarity (ACh excitatory, GABA/Glutamate inhibitory) and stable non-seizing firing rates (`5–40 Hz` mean).
- **Biologically meaningful sensory encoding:** Retinotopic motion/looming channels (optical flow / frame diff) mapped onto `LC*` (lobula columnar) visual neurons + HP/damage state mapped onto neuromodulatory neurons.
- **Clean Tekken-native motor decoding:** Egocentric digital D-pad + attack buttons (`1, 2, 3, 4`, `1+2`, crouch, block, sidestep) with P1/P2 side awareness and a foreground-window + hotkey kill-switch.
- **Optional learning layer (v4):** Reward-modulated STDP (R-STDP) restricted to Mushroom Body (`KC → MBON`) synapses so the fly can adapt its bias over a session without destroying its base connectome.
- **Live visualization & reproducible benchmarks:** A side-by-side telemetry window (spike raster, active `LC`/`DN` pathways, HP & reward trace, controller state) plus an offline headless benchmark suite so changes are measurable.

---

## Phased Milestones

### Phase 0 — Synthetic Scaffold *(Current)*
- [x] Basic module layout (`connectome`, `sim`, `vision`, `control`, `main`)
- [x] Synthetic 2,000-neuron LIF loop + `mss` capture + `vgamepad` output
- [x] Initial architecture audit, roadmap, and private GitHub repository

### Phase 1 — v1 Solid Foundation & Headless Testability *(Next)*
**Goal:** Fix every v0 bug so the pipeline is safe, deterministic, and testable without launching Tekken 8.
- Fix `controller.py` axes (egocentric horizontal approach/retreat + digital D-pad + crouch/sidestep) and add a **Tekken window-focus guard + `F12` kill-switch**.
- Fix `sim/simulation.py` refractory off-by-one, remove dead `leak_to_rest` flag, add **`dt = 1 ms` sub-stepping** (16 sub-steps per 60 Hz frame), and log population firing-rate stats (target healthy band: `5–40 Hz`).
- Fix `vision/calibrate.py` DPI awareness (`SetProcessDpiAwareness`) and repo-root-relative config path; harden `vision/vision.py` anchored HP bar scanning (P1 vs P2 direction + multi-color mask).
- Fix `connectome.py` synthetic feedforward connectivity, add Dale's-law NT polarity (`ACh = +1`, `GABA/Glu = -1`) and per-postsynaptic `log1p_row` weight normalization, and add a **headless mock runner** (`python main.py --headless --steps 120`) + `pytest` unit suite.
- **v1 Proof Check:** `pytest -v && python main.py --headless --steps 120` passes on a machine without Tekken 8 or ViGEmBus, staying within the `16.67 ms/frame` CPU budget.

### Phase 2 — v2 Real *Drosophila* Connectome Integration
**Goal:** Replace the synthetic graph with a real task-relevant subnetwork from **MaleCNS v1.0** (`neuprint-python`) or **FlyWire**.
- Build `scripts/fetch_connectome.py` to query and cache a manageable subnetwork (~5k–25k neurons):
  - **Sensory:** Lobula columnar visual neurons (`LC4`, `LC6`, `LC10`, `LC16` — looming & object-tracking pathways).
  - **Interneurons:** Central Complex (`CX` — heading/steering) + Mushroom Body (`KC`/`MBON` — associative valence).
  - **Motor:** Descending neurons (`DN*` — e.g., `DNa01`/`DNa02` steering, `DNp01` giant fiber escape/strike, `MDN` backward walk/retreat).
- Apply **neurotransmitter polarity** (`ACh = +1`, `GABA/Glu = -1`) and **weight normalization** so the network operates in a stable, responsive regime.
- Validate with an offline **impulse-response test** (stimulating left vs. right `LC` looming neurons produces measurable asymmetric `DN` steering/retreat activity).

### Phase 3 — v3 Fly-Vision Front-End & Fighting-Game I/O
**Goal:** Replace the broken Otsu blob heuristic with real visual motion & fighter-state perception.
- **Retinotopic motion/looming encoder:** Compute fast downsampled optical flow / looming expansion on the `play_area` crop (left/right/center visual fields) and inject directly into matching left/right `LC*` visual neurons.
- **Optional lightweight fighter tracker (ONNX):** Detect P1/P2 bounding boxes + current side (left/right) so egocentric `approach`/`retreat` stays correct after side-switches.
- **DXGI capture upgrade (`dxcam`):** Lower capture latency than `mss` GDI while staying 100% external (no memory reading).
- **Motor decoder polish:** Minimum hold/tap windows for sidestep vs. crouch, `1+2`/`3+4` chords, and block-on-looming bias.

### Phase 4 — v4 Associative Plasticity (R-STDP) & Live Telemetry Showcase
**Goal:** Add biologically plausible online adaptation and make the experiment visually compelling to observe and share.
- **Three-factor R-STDP** on Mushroom Body (`KC → MBON`) synapses using eligibility traces + HP-delta dopamine signals, with weight clamping and save/load checkpoints per session.
- **Live Neural Telemetry Dashboard:** Lightweight local UI (OpenCV/PyQtGraph or browser WebSocket) showing real-time spike raster, `LC → CX → DN` activity bars, virtual gamepad overlay, and round-by-round damage dealt/taken metrics.
- **Evaluation harness:** Record 10-round offline vs. CPU Practice benchmarks comparing: (a) random synthetic baseline, (b) frozen real connectome, and (c) real connectome + R-STDP.

---

## Optional Bold "10×" Upgrades (Post-MVP, Cherry-Pick Only)
Kept strictly separate from the lean v1–v3 path:
1. **Live Split-Screen "Fly Brain Cam" Telemetry Overlay:** Real-time spike raster + glowing `LC → CX → DN` pathway graph + virtual controller overlay beside Tekken 8 so you can watch the fly react to incoming attacks and trigger dodges/strikes.
2. **A/B Arena Benchmark Suite:** Automated 10-round offline Practice-CPU comparison logging damage dealt/taken across (a) synthetic random baseline, (b) frozen real fly connectome, and (c) real connectome + Mushroom Body R-STDP.

---

## Non-Goals (Scope Discipline)
- No memory reading / DLL injection / online matchmaking play.
- No full 166,700-neuron whole-brain simulation until a 5k–25k subnetwork is proven stable and responsive.
- No deep RL (PPO/DQN) replacement of the connectome — the biological wiring *is* the point of the experiment.
