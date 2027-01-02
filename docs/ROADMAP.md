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

### Phase 4 — v4 Native Desktop UI, Memory & "Learn From Me" Training *(Complete)*
**Goal:** Make the app effortless to set up and run via a single native Rust desktop UI (no CLI flags or Python calibration scripts required), give the flybrain persistent memory across sessions, let you train it in mirror matches or from your own gameplay, and visualize its brain live.
- [x] **Native Desktop App & Guided Setup UX (`egui`/`eframe`, `--ui`):** Single-window launcher & control panel (`src/ui.rs`) with:
  - [x] **One-click setup & ROI calibration:** Interactive drag-to-calibrate desktop snapshot tab for `player_health`, `opponent_health`, and `play_area` (writing `configs/regions.json` directly in Rust), plus connectome selector (`Synthetic` vs. `MaleCNS v1.0`), one-click MaleCNS fetcher, and live Tekken 8 focus / setup badges.
  - [x] **Simple live controls:** P1/P2 side toggle, Headless vs. Live mode switch, DXGI/GDI capture selector, live `--synaptic-gain` & R-STDP learning-rate sliders, focus-guard toggle, and Start/Stop synced with the `F12` kill-switch.
  - [x] **Live Neural Telemetry Dashboard (60 FPS):** Real-time 64-neuron color-coded spike raster, `16×8` retinotopic optical-flow & looming heatmap, `LC → CX → MB → DN` pathway bars, virtual Xbox 360 gamepad overlay, 8 descending-neuron channel bars, and HP/looming/rate traces.
- [x] **Persistent Two-Timescale R-STDP & Anti-Stall Dopamine (`--train --checkpoint <file> --prior <file>`):** Three-factor Reward-Modulated STDP (`src/plasticity.rs`) strictly on Mushroom Body (`KC → MBON`, 33,496 plastic synapses on MaleCNS v1.0) with anti-stalling stagnation negative dopamine (`6.0 s` neutral drip + negative timeout penalty), soft homeostatic pull toward an imitated prior (`w += -lambda * dt * (w - w_prior)`), two-timescale slow checkpoint + fast match-local within-set trace, Dale's-law sign preservation & clamping, and v2 JSON checkpoint save/load (backward-compatible with v1).
- [x] **"Learn From Me" recording & imitation mode (`--record` / `--imitate`):** Record gameplay inputs alongside retinotopic visual/HP state (`src/imitation.rs`), then bias the plastic `KC → MBON` synapses offline via Dale's-law-preserving supervised Hebbian plasticity and save as `w_prior` for subsequent R-STDP sparring.
- [x] **Additive CPG motor-motif / combo primitives (`src/cpg.rs`, `--cpg-bank`, `--enable-cpg`, `--extract-cpg`):** Mirror *Drosophila*'s ventral nerve cord Central Pattern Generators — extract recurring short bursts from recorded gameplay and layer them strictly as short additive bursts on `DN*` channels while keeping all 8 raw egocentric movement/attack channels active and yielding immediately to looming-block defense.
- [x] **Evaluation harness (`src/eval.rs`, `--eval-benchmark`):** Offline 10-round benchmark suite across Active CPU, Stand-Guard Practice Dummy, and Repeating-Flowchart opponents comparing (a) synthetic baseline, (b) frozen connectome, and (c) connectome + two-timescale R-STDP + additive CPG — tracking damage dealt/taken, **1st-half vs. 2nd-half adaptation trend**, stagnation/timeout rate, attack whiff ratio, and frame latency.

### Phase 5 — v5 Matchup Visual Cortex & Frame-Tight Punish Module *(Pure-Rust Offline Pipeline Complete; Ready for Live Tekken 8 & Optional ONNX Weights)*
**Goal:** Enable exact frame-data punishing, string-ducking matchup knowledge, and frame-tight execution for a chosen mirror-match character without reading game memory.
- [x] **Pose + temporal move/string classifier (`src/pose.rs`):** 17-keypoint COCO `PoseKeypoints`, YOLOv8n-pose `[56, N]` tensor decoder (`decode_yolov8_pose_output`), zero-dependency silhouette fallback (`extract_heuristic_poses`), block-spark flash detector (`detect_block_spark`), and 8–20 frame sliding-window `TemporalMoveClassifier` classifying `-10..-12` / `-13..-14` / `-15+` punish buckets and duckable string starters *(optional external `yolov8n-pose.onnx` runtime plug-in deferred to live Tekken 8 calibration)*.
- [x] **Practice Mode Frame-Data HUD auto-labeler (`src/framedata.rs`, `--label-framedata`):** Pure-Rust 5×7 HUD digit/sign OCR (`ocr_frame_advantage`) and `auto_label_punish_clips` bucketing Practice Mode recordings into `-10..-12`, `-13..-14`, and `-15+` training clips.
- [x] **Working-memory interneurons (`src/sim.rs`):** Per-neuron `tau_mem` support via `LIFNetwork::set_working_memory_neurons(&indices, 0.35..0.50)` so string-starter detections stay active long enough to gate hit-2 ducking + `WS` launch CPGs.
- [x] **Frame-tight execution (`src/sim.rs`, `src/cpg.rs`):** Population spike-count readout across descending-neuron pools (`LIFNetwork::set_motor_pools`) and **6-frame CPG input buffering** aligned to Tekken 8's ~5–8 frame block-stun recovery buffer.
- [x] **High/Mid/Low & Throw defense (`src/pose.rs`, `src/control.rs`, `--enable-pose-defense`):** Derives `low_threat`, `high_threat`, and `throw_break (1 / 2 / 1+2)` channels from opponent pose trajectories and applies crouch-guard, high-string duck, and throw-tech reflexes via `apply_matchup_defense_reflex`.
- [x] **Tekken movement CPGs & situational awareness (`src/cpg.rs`, `src/pose.rs`, `src/vision.rs`):** Added **KBD**, **dash-block**, and **sidestep-block** movement CPGs (`CpgBank::tekken_movement_bank`), `opponent_grounded` / `self_grounded` (okizeme) & `wall_proximity` from pose + stage bounds, plus anchored cyan/blue **Heat gauge** (`heat_gauge_fraction`) and **Rage** (`is_rage_active`) detectors.
- [x] **Two-timescale "download" plasticity (`src/plasticity.rs`):** Paired slow persistent checkpoint weights with fast match-local plasticity offsets that adapt within a First-to-3/First-to-5 set and decay gently back toward the slow checkpoint.

### Phase 6 — v6 Bio-Hybrid Playability, Character Movelists & Studio Polish *(In Progress)*
**Goal:** Make the flybrain feel like a genuinely fun, human-like Tekken 8 sparring opponent — still driven by the real *Drosophila* connectome & Mushroom Body plasticity, never bot-like 1-frame input reading.
- [x] **Live Tekken 8 integration fixes (`src/control.rs`, `src/vision.rs`, `src/main.rs`):** Normalized foreground focus matching for `TEKKEN™8`, added **`Bind Controller: Press Start (F10)`** for P2 controller binding, hardened HP-bar scanning with densest-band detection for loose ROIs, and hid the Windows console window in release GUI mode while preserving CLI output via `AttachConsole`.
- [x] **Homeostatic gain regulation (`HomeostaticGainController` in `src/sim.rs`, `--auto-homeostasis`):** Automatically holds the 11.4k-neuron MaleCNS connectome in the responsive `15–25 Hz` biological band with an automatic `>42 Hz` seizure brake so it never stalls at `0% DN` or enters Mushroom Body runaway.
- [x] **Character Movelist Importer & Jun Kazama Preset (`src/movelist.rs`, `src/cpg.rs`, `--movelist`):** Parses TekkenDocs / Wavu Wiki JSON & CSV movelists and standard Tekken notation (`1,2,2`, `d/f+1`, `f,f+2`, `d/b+3`, `u/f+4`, `ws+4`, `1+2`, etc.) into tactical-role `CpgBank` motifs with round-robin move rotation per `DN*` channel, bundled with a built-in 19-move **Jun Kazama** preset and in-app **Movelist & Offline Bridge** tab.
- [x] **Optional Offline UDP State Bridge (`src/state_bridge.rs`, `--bridge`, `--reaction-delay`):** Local non-blocking UDP telemetry receiver (`127.0.0.1:17888`, automatic Vision fallback) with a `16`-frame (~267 ms) `BiologicalReactionBuffer` delaying opponent attack/hit-level/frame-advantage cues for human-like reactions while keeping `flybrain-tekken` itself 100% free of process-memory reading or DLL injection.
- [x] **Obsidian Studio UI Polish (`src/ui.rs`):** Redesigned desktop studio with `1px`-bordered instrument cards, full-width 6-column tabular-monospace KPI strip, responsive motor bars (zero `DN*` label clipping), header status pills, and gridlined live traces.
- [ ] **Live Human-Prior Training ("Learn From Me"):** Record a 5–10 minute human Jun Kazama session in Practice / Local Versus, run `Train Prior` to warm-start `KC → MBON`, and evaluate live R-STDP adaptation.
- [ ] **External Offline Practice UDP Exporter *(Optional, Steam Offline Mode Only)*:** Standalone external Practice-mode exporter streaming `GameStatePacket` JSON to `127.0.0.1:17888` for exact frame-advantage and hit-level sensory encoding.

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
