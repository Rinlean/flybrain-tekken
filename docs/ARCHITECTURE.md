# Architecture & Technical Deep-Dive

This document explains how `flybrain-tekken` works today (v2), the bugs/limitations fixed from the original v0 Python scaffold, and the non-obvious neuroscience, computer-vision, and fighting-game engineering details that matter as the project scales.

---

## 1. Current v2 Rust Architecture

```text
[MaleCNS v1.0 GCS Feather Tables]
       │  (scripts/fetch_connectome.py -> data/neurons.csv, data/synapses.csv)
       ▼
src/connectome.rs ──────────────────────────────────────────────────────┐
   sparse CSR W (N×N) + NT polarity + L/R biological pools              │
                                                                        ▼
[Tekken 8 Window]                                              src/sim.rs (Event-Driven LIFNetwork)
       │  (Win32 BitBlt capture, 60 Hz)                           16x substeps + impulse validator
       ▼                                                                │
src/capture.rs ──► src/vision.rs ──► src/main.rs ───────────────────────┘
                      │  p_smoothed, o_smoothed, distance               │
                      │  p_delta, o_delta (damage events)               ▼  motor_activity: [f64; 8] (EMA)
                                                               src/control.rs (TekkenController)
                                                                  vigem-client Xbox360Wired + focus guard + F12
                                                                        │
                                                                        ▼
                                                                 [Tekken 8 Input]
```

### Current Module Inventory
- **`scripts/fetch_connectome.py`**: Downloads and caches official Janelia MaleCNS v1.0 flat-connectome Arrow Feather tables from public GCS (zero auth) and exports an 11,446-neuron / 330,104-synapse `LC*`/`CX`/`MB`/`DN*` + 1-hop bridge subnetwork to gitignored `data/neurons.csv` & `data/synapses.csv`.
- **`src/connectome.rs`**: `CsrMatrix` + `Connectome` with `load_from_csv()` (Drosophila NT polarity: ACh `+`, GABA/Glu `-`, `log1p_row` normalization, optional `side` column, strict ID/weight validation), fixed-slot biological pool resolution (`resolve_pools()`), and `build_synthetic_connectome()`.
- **`src/sim.rs`**: Event-driven LIF model (`LIFNetwork`) iterating only over active spike indices per substep (16 substeps/frame, zero per-substep heap allocations), EMA motor readout, and offline left/right `LC → DN` impulse-response validator (`validate_lc_dn_impulse()`).
- **`src/capture.rs` & `scripts/calibrate.py`**: `RegionsConfig` (`configs/regions.json`), `FrameCapture` trait, DPI awareness, and Win32 `BitBlt` region capture.
- **`src/vision.rs`**: Pure-Rust BGRA→HSV anchored health-bar scanner (`health_fraction`), `HealthTracker`, and Otsu 2-blob distance heuristic (`estimate_distance`).
- **`src/control.rs`**: `vigem-client` Xbox 360 virtual gamepad mapping 8 egocentric motor outputs to digital D-pad + X/Y/A/B, with P1/P2 side-flip, Win32 foreground focus guard, `F12` kill-switch, and `--headless` dry-run mode.
- **`src/main.rs`**: `clap` CLI (`--headless`, `--side p1|p2`, `--neurons`/`--synapses`, `--synaptic-gain`, `--validate-impulse`) & 60 Hz real-time runner with `Ctrl+C` release-all and firing-rate/latency telemetry.

---

## 2. Current v0 Bugs & Code Gaps (Audit)

| File | Issue | Impact |
| :--- | :--- | :--- |
| `control/controller.py:40-44` | Maps `move_fwd`/`move_back` to `target_y` (vertical stick = jump/crouch) while `move_left`/`move_right` is `target_x` | Misaligned fighting-game axes; in Tekken, forward/back is horizontal and flips with P1/P2 side |
| `control/controller.py` | Analog stick smoothing (`0.6*old + 0.4*target`) instead of digital D-pad | Sluggish deadzone crossings, accidental diagonals, no crisp dashes or crouch-block |
| `control/controller.py` & `main.py` | No foreground-window check or global kill-switch hotkey | Alt-tabbing sends phantom gamepad inputs into Windows/Steam/Discord |
| `sim/simulation.py:113-114` | `refractory` is set to `refractory_steps` (2) and immediately decremented on the same step | Off-by-one: `refractory_steps=2` only enforces 1 refractory step |
| `sim/simulation.py:44` | `LIFParams.leak_to_rest` is declared but never referenced; docstring cites stale `tau_mem=0.02` | Confusing dead config |
| `main.py:39` | `reward_idx = np.arange(len(sensory_idx), len(sensory_idx) + 10)` assumes sensory neurons are contiguous at `[0..k)` | Breaks silently on real connectomes where `LC*` indices are scattered across the table |
| `connectome/connectome.py:109-111` | Comment claims feedforward bias; code is uniform random `rng.integers(0, n_neurons)` | Synthetic network has no directional sensory→inter→motor structure |
| `vision/vision.py:56-62` | `health_fraction` uses `idx.max() - idx.min() + 1` | A single stray green pixel on the far edge of the crop reports ~100% HP; ignores P1/P2 depletion direction and Tekken 8's yellow/white recoverable health |
| `vision/vision.py:85-115` | `estimate_distance` uses global Otsu grayscale threshold | Fails completely on Unreal Engine 5 Tekken 8 stages with lighting, bloom, and hitsparks |
| `vision/calibrate.py:27` | Hardcoded relative path `"configs/regions.json"` | Running from `vision/` writes to the wrong directory |

---

## 3. Technical Details You Would Easily Miss

These are the real engineering and computational-neuroscience traps waiting between v0 and a real fly-connectome build:

### A. Neuroscience & Simulation Traps
1. **Synapse-count explosion (network seizure):**
   Real MaleCNS / FlyWire tables report raw EM synapse counts (`weight` from 1 to 1,000+). With `v_threshold = 1.0` and `synaptic_gain = 1.0`, one spike across a 100-synapse connection adds `+100.0` voltage, triggering a synchronized epileptic burst across the whole graph every frame.
   - **Fix:** Normalize weights (e.g., `W_norm = log1p(W)` or per-postsynaptic L1/spectral normalization) and add **homeostatic firing-rate monitoring** (log mean firing rate in Hz; healthy cortical/fly rates sit around 5–40 Hz, not 0 Hz dead or 300 Hz saturated).
2. **Neurotransmitter polarity (Dale's Principle in *Drosophila*):**
   EM images count contacts, not sign. However, both **FlyWire** and **MaleCNS** publish predicted neurotransmitter types (`nt_type`) per presynaptic neuron:
   - **Acetylcholine (ACh)** → Excitatory (`+`)
   - **GABA** → Inhibitory (`-`)
   - **Glutamate (Glu)** → **Inhibitory (`-`)** in *Drosophila* central brain (unlike mammals! Many people get this backwards and wonder why their fly brain explodes).
   - **Dopamine / Octopamine / Serotonin** → Neuromodulatory (best mapped to reward/arousal gain, not fast PSPs).
3. **60 Hz game ticks vs. biological timescales (sub-stepping):**
   One Tekken frame is `16.67 ms`. Real fly membrane time constants (`τ_m ≈ 5–20 ms`) and synaptic delays (`1–2 ms`) are faster than a single frame. Stepping a LIF network once per `16.67 ms` causes severe numerical aliasing and synchronous lock-stepping.
   - **Fix:** Run **10–16 sub-steps at `dt = 1 ms` per game frame** (16 sparse matvecs of 5k–20k neurons takes <2 ms on CPU in `scipy.sparse` or <0.3 ms on GPU in PyTorch).
4. **"Reward pulse" is NOT learning:**
   Depolarizing 10 interneurons when HP drops only nudges voltage for ~80 ms. The bot will never improve across rounds unless weights actually change.
   - **Fix (later milestone):** Implement **three-factor Reward-Modulated STDP (R-STDP)** with **eligibility traces**:
     - Track recent pre→post spike coincidences per synapse in a decaying eligibility trace `e_ij(t)`.
     - Multiply `e_ij` by a delayed dopamine/reward signal `δ(t)` (dealt damage = `+`, took damage = `-`) to update only a **plastic subset** of synapses (e.g., Mushroom Body Kenyon Cell → MBON synapses, which is literally where associative learning happens in a real fly!).
     - Keep the core sensorimotor connectome frozen or softly bounded so the fly doesn't destroy its own wiring.

### B. Windows Capture & Computer Vision Traps
5. **Windows DPI scaling mismatch:**
   If Windows display scaling is `125%` or `150%`, `mss` and OpenCV `selectROI` can disagree on physical vs. logical pixel coordinates unless you call `ctypes.windll.shcore.SetProcessDpiAwareness(2)` at startup.
6. **Exclusive Fullscreen = black frames:**
   `mss` (GDI `BitBlt`) cannot capture exclusive fullscreen DirectX 12 surfaces reliably. Tekken 8 must run in **Borderless Windowed** mode (or migrate capture to `dxcam` / Windows Graphics Capture API for lower-latency DXGI Desktop Duplication).
7. **Tekken 8 health bar color shifts:**
   Tekken 8's HP bar isn't a static green bar — it includes white recoverable health, yellow active-combo damage trails, and red/pulsing Rage state below ~25% HP. Anchored edge-scanning (left-to-right for P1, right-to-left for P2) with a multi-range HSV mask (or horizontal brightness/saturation gradient) is far more reliable than `idx.max() - idx.min()`.
8. **Otsu blob distance will break on real stages:**
   Use either:
   - **Lightweight ONNX detector** (e.g., YOLOv8n/YOLO11n fine-tuned on ~300 labeled Tekken 8 frames for `p1`, `p2`, `distance`, `side`, `crouching/airborne`), OR
   - **Motion-energy / optical-flow optic-lobe input** (feeding downsampled frame-difference / Farneback optical flow directly into a 2D retinotopic grid of `LC*` lobula columnar neurons — which is *far* more biologically faithful to how a fly actually sees!).

### C. Tekken 8 Input & Safety Traps
9. **Side-switching (P1 vs. P2):**
   In Tekken, "back" (block) is `Left` on P1 side and `Right` on P2 side. Motor neurons should output **egocentric actions** (`approach`, `retreat/block`, `sidestep_up`, `sidestep_down`, `crouch`, `1`, `2`, `3`, `4`) and the controller layer should translate `approach`/`retreat` to Left/Right based on which side the bot is currently on.
10. **Anti-cheat / ToS boundary:**
    Screen capture + virtual XInput (`vgamepad`) never reads or writes game memory, so it avoids memory-hooking anti-cheat issues. **Never run this in Ranked, Quick Match, or Online Lobbies** — keep it strictly offline in Practice / Versus CPU.
11. **Input-duration semantics in Tekken:**
    Tekken requires distinct hold/tap durations: tapping `up`/`down` (~3–6 frames) sidesteps, holding `down` crouches, tapping `f,f` dashes, holding `back` blocks. Frame-by-frame flickering from raw spikes won't cleanly trigger these without a small **motor decoder / refractory latch** in `controller.py`.
