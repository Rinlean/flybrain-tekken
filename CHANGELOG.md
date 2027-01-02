# Changelog

All notable changes to `flybrain-tekken` are documented in this file.

## [Unreleased]

### Added — Bio-Hybrid Upgrade: Character Movelist Importer, Auto-Homeostasis & Offline UDP State Bridge
- **Tekken 8 live focus & P2 controller binding (`src/control.rs`, `src/engine.rs`, `src/ui.rs`):** Normalized foreground window matching (`TEKKEN™8` matches `TEKKEN 8`) and added **`Bind Controller: Press Start (F10)`** (in-app button + global `F10` hotkey) to pulse Xbox `Start` on the virtual controller and clear Tekken 8's P2 controller-binding popup.
- **Homeostatic synaptic-gain regulation (`HomeostaticGainController` in `src/sim.rs`, `--auto-homeostasis`):** Keeps the 11.4k-neuron MaleCNS connectome inside a healthy `15–25 Hz` responsive firing band with an automatic seizure brake (`>42 Hz`), preventing sub-threshold `0% DN` stalls and `90+ Hz` Mushroom Body runaway.
- **Character Movelist Importer & Jun Kazama Preset (`src/movelist.rs`, `src/cpg.rs`, `--movelist`):** Parses TekkenDocs / Wavu Wiki JSON & CSV movelists and standard Tekken notation (`1,2,2`, `d/f+1`, `f,f+2`, `d/b+3`, `u/f+4`, `ws+4`, `1+2`, etc.) into role-tagged `CpgBank` motifs with round-robin move rotation per `DN*` channel; includes a built-in 19-move **Jun Kazama** preset and an in-app **Movelist & Offline Bridge** tab.
- **Optional Offline Tekken 8 UDP State Bridge (`src/state_bridge.rs`, `--bridge`, `--reaction-delay`):** Non-blocking local UDP telemetry receiver (`127.0.0.1:17888`, Vision fallback) with a `16`-frame (~267 ms) `BiologicalReactionBuffer` that delays opponent attack/hit-level/frame-advantage cues for human-like reactions while keeping `flybrain-tekken` 100% free of process-memory reading or DLL injection.
- **Robust HP-bar band scanning (`src/vision.rs`):** Locks onto the densest horizontal band inside tall/loose HP ROIs with leading bezel tolerance so health bars track accurately without pixel-tight boxes.

### Added — Phase 4 (Part 2): Anti-Stall Two-Timescale R-STDP, Imitation Prior, Additive CPG & Eval Harness
- **Anti-stall & balanced dopamine shaping (`DopamineShaper` in `src/plasticity.rs`):** Adds a neutral stagnation negative-dopamine drip (`-0.12/s` after `6.0 s` without HP change), balanced dealt/taken rewards (`+1.6` / `-1.4`), and negative timeout penalties (`-1.0`).
- **Two-timescale Mushroom Body plasticity + `w_prior` homeostatic pull (`src/plasticity.rs`):** Splits plastic `KC -> MBON` synapses into persistent slow weights with soft homeostatic decay toward `w_prior` (`--homeostatic-lambda`, biological KL regularization) plus fast match-local within-set offsets (`--fast-lr`), with v2 checkpoint serialization (v1 backward-compatible) and `--prior`.
- **"Learn From Me" recording & offline imitation (`src/imitation.rs`, `--record`, `--imitate`, `--imitate-epochs`):** Captures `(visual, HP, motor)` trajectories and trains `KC -> MBON` (or `INTER -> MOTOR`) weights offline via Dale's-law-preserving supervised Hebbian updates, exporting a v2 checkpoint initialized as `w_prior`.
- **Additive CPG motor motifs (`src/cpg.rs`, `--cpg-bank`, `--enable-cpg`, `--extract-cpg`, `--cpg-out`):** Layers short `DN*`-triggered Tekken punish/poke bursts additively over all 8 raw egocentric motor channels (never macro-only), with automatic recurring-burst extraction from recordings and instant looming-block cancellation.
- **Phase 4 offline evaluation harness (`src/eval.rs`, `--eval-benchmark`, `--eval-rounds`, `--eval-frames`, `--eval-out`):** Compares `(a)` synthetic baseline, `(b)` frozen connectome, and `(c)` adaptive connectome + two-timescale R-STDP + additive CPG across Active CPU, Stand-Guard Practice Dummy, and Repeating-Flowchart opponents, reporting 1st-half vs. 2nd-half adaptation trends, timeout/stagnation rate, whiff ratio, and latency.

### Added — Phase 5 (Pure-Rust Core): Working-Memory Interneurons, DN Population Readout, CPG Input Buffer & Heat/Rage HUD
- **Working-memory interneurons & DN population readout (`src/sim.rs`):** Added per-neuron `tau_mem` (`LIFNetwork::set_working_memory_neurons`) for `300–500 ms` slow-decay interneurons and multi-DN population spike-count readout (`LIFNetwork::set_motor_pools`).
- **6-frame CPG input buffer & Tekken movement CPGs (`src/cpg.rs`):** Added block-stun recovery input buffering to `CpgScheduler` and built-in `kbd_backdash`, `dash_block`, and `sidestep_block` movement CPGs (`CpgBank::tekken_movement_bank`).
- **Heat gauge & Rage HUD detectors (`src/vision.rs`):** Added pure-Rust HSV anchored cyan/blue Heat gauge scanner (`heat_gauge_fraction`) and Rage threshold detector (`is_rage_active`).
- **2D pose, temporal move/string classifier & High/Mid/Low/Throw/Okizeme/Wall channels (`src/pose.rs`, `src/control.rs`, `--enable-pose-defense`):** Added 17-keypoint COCO `PoseKeypoints`, YOLOv8n-pose `[56, N]` tensor decoder, zero-dependency heuristic silhouette fallback, block-spark detector, 8–20 frame `TemporalMoveClassifier`, grounded/wall proximity awareness, and `apply_matchup_defense_reflex` (crouch-block lows, duck high strings, 1/2/1+2 throw breaks).
- **Practice Mode frame-data HUD OCR & auto-labeler (`src/framedata.rs`, `--label-framedata`):** Added pure-Rust 5×7 HUD digit/sign OCR (`ocr_frame_advantage`) and automatic punish-bucket clip extraction (`-10..-12`, `-13..-14`, `-15+`).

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
