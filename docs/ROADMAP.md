# Roadmap & Project Vision

## Current Vision — Bio-Hybrid *Drosophila* Sparring Partner

**flybrain-tekken** is a bio-hybrid Tekken 8 sparring experiment where a real *Drosophila* sensorimotor connectome (**MaleCNS v1.0**, 11,446 neurons / 330,104 synapses) remains the live decision-maker and learning substrate (`LC* → CX → MB (R-STDP) → DN*`), upgraded with **character movelist CPGs**, **homeostatic firing stability**, and an **optional offline UDP state bridge** with human visual-motor reaction delays (`14–22 frames`, ~230–370 ms).

The goal is an opponent that **plays like a real, sharp human player — never a cheating 1-frame input-reading bot**:
- Uses real character moves (`1,2,2`, `d/f+1`, `b+2,1`, `d/b+3`, `f+2`, `u/f+4`, `f,f+2`, `ws+4`, throws, KBD) triggered by descending motor neurons (`DN*`) rather than single-button mashing.
- Learns *your* habits and adapts across a set via two-timescale **Mushroom Body (`KC → MBON`) R-STDP** warm-started by human imitation (`w_prior`).
- Respects human reaction physiology (can block reactable lows `i24+`, break throws, and punish unsafe moves on block, but cannot 1-frame react to `i10` jabs or unseeable `i16` lows).
- Keeps `flybrain-tekken` itself **100% free of process-memory reading or DLL injection** — Vision works out of the box, and any optional offline Practice telemetry arrives cleanly over local UDP (`127.0.0.1:17888`).

### Bio-Hybrid Definition of Done
- **Stable real connectome at 60 FPS:** `Auto-Homeostasis` keeps MaleCNS v1.0 inside the `15–25 Hz` responsive band with an automatic seizure brake (`>42 Hz`) and `<1 ms` simulation latency.
- **Character-native offense & movement:** Built-in presets (starting with **Jun Kazama**) + one-click TekkenDocs/Wavu JSON & CSV movelist import, rotating context-appropriate CPGs per `DN*` channel with subtle human timing variance.
- **Human-like sensory & defense loop:** Vision mode with accurate HP/looming tracking out of the box, plus an optional offline UDP `GameStatePacket` bridge gated by a `14–22f` biological reaction buffer.
- **Real adaptation without bot-ness:** Human gameplay recording → imitation prior (`w_prior`) → live R-STDP credit assignment so the flybrain spaces, pokes, blocks, and adapts organically across a set.
- **Polished console-free Desktop Studio:** Single-click launch, drag-to-calibrate ROIs, P2 `F10` Start binding, `F12` kill-switch, and 60 FPS neural telemetry.

---

## Active Roadmap — Bio-Hybrid Milestones (Phases 6–8)

### Phase 6 — Bio-Hybrid Foundation & Studio Polish *(Complete)*
**Goal:** Bridge the gap from raw connectome showcase to a stable, playable, character-aware Tekken 8 desktop studio.
- [x] **Live Tekken 8 closed-loop fixes (`src/control.rs`, `src/vision.rs`, `src/main.rs`):** Normalized foreground focus detection for `TEKKEN™8`, added **`Bind Controller: Press Start (F10)`** for P2 binding in Practice / Local Versus, hardened HP-bar detection with densest-band scanning for loose ROIs, and hid the Windows console window in release GUI mode while preserving CLI output via `AttachConsole`.
- [x] **Homeostatic synaptic-gain control (`HomeostaticGainController` in `src/sim.rs`, `--auto-homeostasis`):** Automatically holds MaleCNS v1.0 in the responsive `15–25 Hz` band with an immediate `>42 Hz` inhibitory brake against Mushroom Body runaway.
- [x] **Character Movelist Importer & Jun Kazama Preset (`src/movelist.rs`, `src/cpg.rs`, `--movelist`):** Parses TekkenDocs / Wavu Wiki JSON & CSV movelists and standard Tekken notation (`1,2,2`, `d/f+1`, `f,f+2`, `d/b+3`, `u/f+4`, `ws+4`, `1+2`, etc.) into tactical-role `CpgBank` motifs with round-robin move rotation per `DN*` channel; ships with a built-in 19-move **Jun Kazama** preset and an in-app **Movelist & Offline Bridge** tab.
- [x] **Optional Offline UDP State Bridge (`src/state_bridge.rs`, `--bridge`, `--reaction-delay`):** Non-blocking local UDP telemetry receiver (`127.0.0.1:17888`, automatic Vision fallback) with a `16`-frame (~267 ms) `BiologicalReactionBuffer` delaying opponent attack/hit-level/frame-advantage cues while keeping `flybrain-tekken` 100% memory-read-free.
- [x] **Obsidian Desktop Studio UI (`src/ui.rs`):** Redesigned with `1px`-bordered instrument cards, full-width 6-column tabular-monospace KPI strip, responsive motor bars (zero `DN*` label clipping), header status pills, and gridlined live traces.

### Phase 7 — "Learn From Me" Character Mastery & Human Feel *(Next)*
**Goal:** Turn raw movelist execution into natural spacing, pokes, and adaptive Tekken play modeled on real human rhythm.
- [ ] **Human Jun Kazama Imitation Prior:** Record 5–10 minutes of human Jun gameplay via the UI `Record Gameplay` toggle, run `Train Prior` to warm-start `KC → MBON` (`w_prior`), and validate live sparring behavior in Tekken 8.
- [ ] **Context-Gated Movelist Selection & Human Jitter:** Weight each `DN*` channel's candidate CPGs by situation (close `i10–i13` checks vs. mid-range `f,f+2`/`f+2` keepout & whiff punishes vs. crouching `ws+4`) and add subtle `±1f` human input-timing variance.
- [ ] **Per-Move R-STDP Credit Assignment:** Tie Mushroom Body dopamine pulses to recently fired CPG motifs so moves that deal damage or gain space are reinforced while moves that whiff or get block-punished are suppressed.
- [ ] **Multi-Character Movelist Library:** Expand built-in presets beyond Jun Kazama and add direct file-picker / one-click TekkenDocs & Wavu Wiki import UX.

### Phase 8 — Optional Offline Practice State Bridge & Set Adaptation *(Planned, Offline-Only)*
**Goal:** Unlock clean frame-advantage, hit-level, and whiff awareness for offline Practice/Local Versus sparring without compromising bio-authenticity or online safety.
- [ ] **External Offline Practice UDP Exporter *(Steam Offline Mode Only)*:** Standalone external exporter streaming 60 Hz `GameStatePacket` JSON (`self_hp`, `opp_hp`, `distance`, `facing_right`, `self_state`, `opp_state`, `opp_hit_level`, `opp_startup_frames`, `frame_advantage`, `opp_whiffed`) to `127.0.0.1:17888`.
- [ ] **Within-Set "Download" Adaptation:** Tune fast-timescale R-STDP + working-memory interneurons on delayed bridge cues so the flybrain learns opponent flowcharts across a First-to-5 set (ducking repeated highs, blocking reactable lows, punishing unsafe moves within human reaction windows).
- [ ] **Live Sparring Analytics:** End-of-set summary comparing move diversity, damage dealt/taken, punish rate, whiff ratio, and round-over-round adaptation.

---

## Completed Foundation (Original Roadmap: Phases 0–5)

All milestones from the original pure-vision *Drosophila* connectome roadmap are complete and verified:

### Phase 0 — Synthetic Scaffold *(Complete)*
- [x] Basic module layout (`connectome`, `sim`, `vision`, `control`, `main`)
- [x] Synthetic 2,000-neuron LIF loop + `mss` capture + `vgamepad` output
- [x] Initial architecture audit, roadmap, and GitHub repository setup

### Phase 1 — v1 Solid Foundation & Rust Port *(Complete)*
- [x] Fixed v0 controller axes (egocentric digital D-pad + P1/P2 side flip), Tekken 8 focus guard, and `F12` kill-switch
- [x] Fixed LIF refractory off-by-one, added `16×` (`~1 ms`) sub-stepping, and firing-rate telemetry (`5–40 Hz` band)
- [x] Hardened anchored multi-color HP bar scanning (green/yellow/red Rage + gap tolerance) and DPI-aware calibration
- [x] Added Drosophila NT polarity (`ACh = +1`, `GABA/Glu = -1`), `log1p_row` normalization, layered synthetic connectome, and `--headless` runner
- [x] Ported the entire real-time runtime to native **Rust** (`v1-python` preserved as git tag; event-driven CSR LIF at `~0.12 ms/frame`, pure-Rust vision, Win32 capture, `vigem-client` controller)

### Phase 2 — v2 Real *Drosophila* Connectome Integration *(Complete)*
- [x] Built `scripts/fetch_connectome.py` to fetch/cache MaleCNS v1.0 public flat-connectome tables (GCS, zero auth) and export a connected 11,446-neuron / 330,104-synapse subnetwork (`LC4`/`LC6`/`LC10*`/`LC16`/`LPLC*`, `CX`, `KC`/`MBON`/`PAM`/`PPL`, `DN*`/`MDN`, plus 1-hop `LC → DN/CX` bridge interneurons).
- [x] Applied neurotransmitter polarity (`ACh = +1`, `GABA/Glu = -1`), postsynaptic L1 `log1p` normalization, and `--neurons`/`--synapses`/`--synaptic-gain` Rust CLI loading with fixed-slot biological pool resolution (`DNp09`, `MDN`, `DNa01`, `DNp01`, `DNa02`).
- [x] Validated with offline `--validate-impulse` (`LC_L` vs `LC_R` -> `DN_L`/`DN_R` pool-normalized ipsilateral asymmetry shift `1.955`, `11.5 Hz` mean rate, `0.00 Hz` post-stimulus decay) and 60 Hz headless benchmark (`~0.5 ms/frame`).

### Phase 3 — v3 Fly-Vision Front-End & Fighting-Game I/O *(Complete)*
- [x] **Retinotopic motion/looming encoder (`FlyVisionEncoder`):** Fast `16×8` downsampled Lucas-Kanade optical flow + `LPLC2`-inspired 4-arm radial outward looming expansion detector on `play_area`, mapped egocentrically onto left/right `LC*`/`LPLC*` neurons with P2 horizontal mirroring.
- [x] **DXGI capture upgrade (`DxgiRegionCapture` + `--capture auto|dxgi|gdi`):** Low-latency Windows DXGI Desktop Duplication backend with `WAIT_TIMEOUT` caching, `ACCESS_LOST` recovery, multi-monitor output selection, and automatic Win32 GDI `BitBlt` fallback.
- [x] **Motor decoder polish (`MotorDecoder`):** Schmitt-trigger hysteresis, sidestep tap + cooldown vs. crouch hold, attack press/cooldown pulsing, `1+2`/`3+4` chord synchronization, and defensive block-on-looming bias.

### Phase 4 — v4 Native Desktop UI, Memory & "Learn From Me" Training *(Complete)*
- [x] **Native Desktop App & Guided Setup UX (`egui`/`eframe`, `--ui`):** Drag-to-calibrate Visual ROI Calibrator (`configs/regions.json`), one-click MaleCNS fetcher, live controls, and 60 FPS neural telemetry dashboard.
- [x] **Persistent Two-Timescale R-STDP & Anti-Stall Dopamine (`--train --checkpoint --prior`):** Three-factor R-STDP on Mushroom Body (`KC → MBON`, 33,496 plastic synapses) with stagnation negative dopamine, soft homeostatic pull toward `w_prior`, fast match-local trace, Dale's-law sign preservation, and v2 JSON checkpoints.
- [x] **"Learn From Me" recording & imitation (`--record` / `--imitate`):** Gameplay trajectory capture and offline Dale's-law-preserving supervised Hebbian prior training.
- [x] **Additive CPG motor motifs (`src/cpg.rs`, `--cpg-bank`, `--enable-cpg`, `--extract-cpg`):** Short `DN*`-triggered bursts layered additively over all 8 raw channels with instant looming-block cancellation.
- [x] **Offline 10-round evaluation harness (`src/eval.rs`, `--eval-benchmark`):** Automated A/B benchmark across Active CPU, Stand-Guard Dummy, and Repeating Flowchart opponents.

### Phase 5 — v5 Matchup Visual Cortex & Frame-Tight Punish Module *(Complete)*
- [x] **Pose + temporal move/string classifier (`src/pose.rs`):** 17-keypoint COCO `PoseKeypoints`, YOLOv8n-pose `[56, N]` decoder, heuristic silhouette fallback, block-spark detector, and 8–20 frame `TemporalMoveClassifier`.
- [x] **Practice Mode Frame-Data HUD auto-labeler (`src/framedata.rs`, `--label-framedata`):** Pure-Rust 5×7 HUD OCR and punish-bucket clip extraction (`-10..-12`, `-13..-14`, `-15+`).
- [x] **Working-memory interneurons & DN population readout (`src/sim.rs`):** Slow-decay `tau_mem` interneurons (`0.35–0.50 s`) and multi-DN population spike-count readout.
- [x] **6-frame CPG input buffer & Tekken movement CPGs (`src/cpg.rs`):** Block-stun recovery buffering plus built-in `kbd_backdash`, `dash_block`, and `sidestep_block`.
- [x] **High/Mid/Low/Throw defense & Heat/Rage HUD (`src/pose.rs`, `src/control.rs`, `src/vision.rs`):** Crouch-guard, high-string duck, throw breaks (`1`/`2`/`1+2`), grounded/wall proximity, and anchored cyan/blue Heat + Rage detectors.

---

## Non-Goals (Scope Discipline)
- **Strictly offline only:** Practice Mode, Versus CPU, or Local Versus — never online matchmaking.
- **Zero memory reading or DLL injection inside `flybrain-tekken`:** Any optional state bridge exporter stays external, opt-in, and strictly offline over local UDP.
- **No bot-like 1-frame input reading or black-box RL replacement:** The biological *Drosophila* connectome + human reaction physiology are the point of the project.
