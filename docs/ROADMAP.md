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

### Phase 0 — Synthetic Scaffold *(Complete)*
- [x] Basic module layout (`connectome`, `sim`, `vision`, `control`, `main`)
- [x] Synthetic 2,000-neuron LIF loop + `mss` capture + `vgamepad` output
- [x] Initial architecture audit, roadmap, and GitHub repository setup

### Phase 1 — v1 Solid Foundation & Rust Port *(Complete)*
- [x] Fixed v0 controller axes (egocentric digital D-pad + P1/P2 side flip), Tekken 8 focus guard, and `F12` kill-switch
- [x] Fixed LIF refractory off-by-one, added `16×` (`~1 ms`) sub-stepping, and firing-rate telemetry (`5–40 Hz` band)
- [x] Hardened anchored multi-color HP bar scanning (green/yellow/red Rage + gap tolerance) and DPI-aware calibration
- [x] Added Drosophila NT polarity (`ACh = +1`, `GABA/Glu = -1`), `log1p_row` normalization, layered synthetic connectome, and `--headless` runner
- [x] Ported the entire real-time runtime to native **Rust** (`v1-python` preserved as git tag; event-driven CSR LIF at `~0.12 ms/frame`, pure-Rust vision, Win32 capture, `vigem-client` controller, 21 `cargo test` tests passing)

### Phase 2 — v2 Real *Drosophila* Connectome Integration *(Complete)*
**Goal:** Replace the synthetic graph with a real task-relevant subnetwork from **MaleCNS v1.0** (`neuprint-python`) or **FlyWire**.
- [x] Built `scripts/fetch_connectome.py` to fetch/cache MaleCNS v1.0 public flat-connectome tables (GCS, zero auth) and export a connected 11,446-neuron / 330,104-synapse subnetwork (`LC4`/`LC6`/`LC10*`/`LC16`/`LPLC*`, `CX`, `KC`/`MBON`/`PAM`/`PPL`, `DN*`/`MDN`, plus 1-hop `LC → DN/CX` bridge interneurons).
- [x] Applied **neurotransmitter polarity** (`ACh = +1`, `GABA/Glu = -1`), postsynaptic L1 `log1p` normalization, and `--neurons`/`--synapses`/`--synaptic-gain` Rust CLI loading with fixed-slot biological pool resolution (`DNp09`, `MDN`, `DNa01`, `DNp01`, `DNa02`).
- [x] Validated with offline `--validate-impulse` (`LC_L` vs `LC_R` -> `DN_L`/`DN_R` pool-normalized ipsilateral asymmetry shift `1.955`, `11.5 Hz` mean rate, `0.00 Hz` post-stimulus decay) and 60 Hz headless benchmark (`22.28 Hz` mean rate, `0.680 ms` mean / `0.939 ms` max per frame).

### Phase 3 — v3 Fly-Vision Front-End & Fighting-Game I/O *(Complete)*
**Goal:** Replace the broken Otsu blob heuristic with real visual motion & fighter-state perception.
- [x] **Retinotopic motion/looming encoder (`FlyVisionEncoder`):** Fast `16×8` downsampled Lucas-Kanade optical flow + `LPLC2`-inspired 4-arm radial outward looming expansion detector on `play_area`, mapped egocentrically onto left/right `LC4`/`LC6`/`LC16`/`LPLC2` (looming) and `LC10*`/`LPLC1`/`LPLC4` (motion) neurons with P2 horizontal mirroring.
- [x] **DXGI capture upgrade (`DxgiRegionCapture` + `--capture auto|dxgi|gdi`):** Low-latency Windows DXGI Desktop Duplication backend using `IDXGIOutputDuplication` with `WAIT_TIMEOUT` caching, `ACCESS_LOST` recovery, multi-monitor output selection, and automatic fallback to Win32 GDI `BitBlt` (100% external, zero memory reading).
- [x] **Motor decoder polish (`MotorDecoder`):** Schmitt-trigger hysteresis, crisp sidestep tap + cooldown vs. strong crouch hold, attack press/cooldown pulsing, `1+2`/`3+4` chord synchronization, and defensive block-on-looming bias.
- *(Optional future add-on)* Lightweight ONNX fighter side-switch tracker (deferred to Phase 5 pose/matchup module).

### Phase 4 — v4 Native Desktop UI, Memory & "Learn From Me" Training *(In Progress — Core UI & R-STDP Complete)*
**Goal:** Make the app effortless to set up and run via a single native Rust desktop UI (no CLI flags or Python calibration scripts required), give the flybrain persistent memory across sessions, let you train it in mirror matches or from your own gameplay, and visualize its brain live.
- [x] **Native Desktop App & Guided Setup UX (`egui`/`eframe`, `--ui`):** Single-window launcher & control panel (`src/ui.rs`) with:
  - [x] **One-click setup & ROI calibration:** Interactive drag-to-calibrate desktop snapshot tab for `player_health`, `opponent_health`, and `play_area` (writing `configs/regions.json` directly in Rust), plus connectome selector (`Synthetic` vs. `MaleCNS v1.0`), one-click MaleCNS fetcher, and live Tekken 8 focus / setup badges.
  - [x] **Simple live controls:** P1/P2 side toggle, Headless vs. Live mode switch, DXGI/GDI capture selector, live `--synaptic-gain` & R-STDP learning-rate sliders, focus-guard toggle, and Start/Stop synced with the `F12` kill-switch.
  - [x] **Live Neural Telemetry Dashboard (60 FPS):** Real-time 64-neuron color-coded spike raster, `16×8` retinotopic optical-flow & looming heatmap, `LC → CX → MB → DN` pathway bars, virtual Xbox 360 gamepad overlay, 8 descending-neuron channel bars, and HP/looming/rate traces.
- [x] **Persistent R-STDP sparring (`--train --checkpoint <file>`):** Three-factor Reward-Modulated STDP (`src/plasticity.rs`) strictly on Mushroom Body (`KC → MBON`, 33,496 plastic synapses on MaleCNS v1.0) using decaying STDP/eligibility traces + HP-delta dopamine signals, Dale's-law sign preservation & clamping, and validated JSON checkpoint save/load (`~0.52 ms/frame` mean headless).
  - *Planned polish (see [master_shin Tekken 8 AI analysis](references/master-shin-tekken8-ai-analysis.md) & [Phase 4 continuation plan](plans/2027-01-02-phase4-continuation.md)):* add anti-stalling stagnation negative dopamine (~5–8 s neutral drip + negative timeout penalty), soft homeostatic pull toward an imitated prior (`w += -lambda * (w - w_prior)`, biological KL regularization) so online R-STDP neither turtles nor drifts into whiff-spam, and two-timescale plasticity (slow persistent checkpoint + fast match-local trace) for within-set First-to-3/First-to-5 adaptation.
- [ ] **"Learn From Me" recording & imitation mode (`--record` / `--imitate`):** Record your own controller inputs alongside screen state while playing Tekken 8, then bias the plastic `KC → MBON` synapses offline via supervised/Hebbian plasticity (serving as a soft `w_prior` for subsequent R-STDP sparring) so the flybrain's sensory→motor reactions start aligned with your style.
- [ ] **CPG motor-motif / combo primitives:** Mirror *Drosophila*'s ventral nerve cord Central Pattern Generators — extract recurring short strings/combos from your recorded gameplay and bind them strictly as short additive punish/combo bursts on specific descending neurons (`DN*`) while preserving all 8 raw egocentric movement/attack channels (never macro-only).
- [ ] **Evaluation harness:** Record 10-round offline vs. CPU / mirror-match benchmarks (including a Stand-Guard Practice dummy alongside active CPUs) comparing: (a) random synthetic baseline, (b) frozen real connectome, and (c) real connectome + imitation prior + two-timescale R-STDP + additive CPG — tracking damage dealt/taken, **1st-half vs. 2nd-half adaptation trend**, stagnation/timeout rate, and attack whiff ratio.

### Phase 5 — v5 Matchup Visual Cortex & Frame-Tight Punish Module *(Optional Hybrid Upgrade)*
**Goal:** Enable exact frame-data punishing, string-ducking matchup knowledge, and frame-tight execution for a chosen mirror-match character without reading game memory.
- **Pose + temporal move/string classifier (`ort` ONNX):** Extract 2D opponent skeleton keypoints (`YOLOv8n-pose` / `MoveNet`) over an 8–20 frame sliding window + block-spark detection to classify one character's key punishable moves (`-10..-12`, `-13..-14`, `-15+` buckets) and duckable string starters, feeding dedicated sensory neurons.
- **Practice Mode Frame-Data HUD auto-labeler:** OCR Tekken 8's built-in Practice Mode frame-advantage overlay during `--record` so blocking moves in Practice auto-labels training clips with exact frame disadvantage.
- **Working-memory interneurons (`sim.rs`):** Add a small pool of slow-decay interneurons (`tau_mem = 300–500 ms`) so string-starter detections stay active long enough to gate hit-2 ducking + `WS` launch CPGs.
- **Frame-tight execution:** Replace single-neuron slow EMA with population spike-count readout across descending-neuron pools (`8–20` DNs/action) and add **CPG input buffering** aligned to Tekken 8's ~5–8 frame block-stun recovery buffer.
- **High/Mid/Low & Throw defense:** Derive `low_threat`, `high_threat`, and `throw_break (1 / 2 / 1+2)` sensory channels from opponent pose keypoints so the fly can fuzzy-guard, block reactable lows, and tech throws.
- **Tekken movement & situational awareness:** Add **KBD**, **dash-block**, and **sidestep-block** movement CPGs; detect `opponent_grounded` / `self_grounded` (okizeme) and wall proximity from pose + stage bounds; read the **Heat gauge** (anchored blue bar) and **Rage** state for Heat Burst/Smash and Rage Art decisions.
- **Two-timescale "download" plasticity:** Pair a slow long-term checkpoint (your general style) with a fast match-local plasticity trace that adapts within a First-to-3 set when you repeat a flowchart.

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
