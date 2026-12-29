# flybrain-tekken v1 Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all v0 correctness/safety bugs in `flybrain-tekken`, add biological sub-stepping and connectome weight normalization, and establish a headless `pytest` suite so every stage can be verified without Tekken 8 or ViGEmBus running.

**Architecture:** Preserve the existing 4-stage module layout (`connectome` → `sim` → `vision` → `control`) behind clean pure-Python/NumPy interfaces so `main.py` can run either live (Windows `mss` + `vgamepad`) or `--headless` (synthetic frame/state driver with null controller). Keep all diffs minimal and focused per Ponytail/Karpathy discipline.

**Tech Stack:** Python 3.10+, NumPy, SciPy (`scipy.sparse`), OpenCV, `mss`, `vgamepad`, `pytest`.

**Spec:** [docs/ARCHITECTURE.md](../ARCHITECTURE.md) and [docs/ROADMAP.md](../ROADMAP.md) (Phase 1).

## Global Constraints

- Offline Practice / Versus CPU only; zero game-memory reading or injection.
- Must run `--headless` and pass all `pytest` tests on a machine without Tekken 8 open and without ViGEmBus installed.
- Preserve 60 Hz frame budget (`16.67 ms/frame` total loop time) on CPU for up to 10,000 neurons.
- Follow `commit-titles.md` (`type(scope): imperative summary`) for all commits.

## Review Focus

- **Unfocused Tekken window during live run:** Alt-tabbing out of Tekken 8 must immediately release all virtual buttons/D-pad and pause input emission until focus returns (or exit cleanly on global kill-switch).
- **Real connectome raw synapse weights (`1..1000+`):** Loading a CSV with large synapse counts and neurotransmitter labels (`ACh`, `GABA`, `Glu`) must normalize weights and apply inhibitory sign to both `GABA` and `Glu` without producing runaway 100% spiking.
- **Stray green pixel in health bar crop:** A single noisy pixel on the far edge of the health bar crop must not cause `health_fraction()` to jump to `1.0`, and P1 vs. P2 opposite depletion directions must both read accurately.
- **Side-switch egocentric mapping:** Flipping `facing_right=False` in `TekkenController` must invert `approach`/`retreat` to the opposite D-pad horizontal directions without changing crouch/sidestep/attacks.
- **Non-contiguous sensory/reward indices:** Running `main.py` with scattered `sensory_idx`, `motor_idx`, and `reward_idx` (as in real connectomes) must never overlap or overwrite sensory indices.

---

### Task 1: Fix `LIFNetwork` Refractory Bug, Sub-Stepping, and Telemetry Stats

**Files:**
- Modify: `sim/simulation.py`
- Create: `tests/test_simulation.py`

**Interfaces:**
- Produces:
  - `LIFParams(tau_mem=0.02, v_rest=0.0, v_threshold=1.0, v_reset=0.0, refractory_steps=2, synaptic_gain=1.0, input_gain=100.0, substeps=16)` (remove unused `leak_to_rest`)
  - `LIFNetwork.step(dt: float, external_input: np.ndarray | None = None) -> np.ndarray` (runs `p.substeps` internal steps of `dt / p.substeps`, returns boolean array of neurons that spiked at least once during the frame)
  - `LIFNetwork.mean_firing_rate_hz(dt: float) -> float` (estimated population firing rate for the last frame)

- [ ] **Step 1: Write failing tests in `tests/test_simulation.py`**

```python
import numpy as np
import scipy.sparse as sp
from sim.simulation import LIFNetwork, LIFParams


def test_refractory_blocks_exact_number_of_substeps():
    W = sp.csr_matrix((1, 1), dtype=np.float64)
    params = LIFParams(refractory_steps=2, substeps=1, input_gain=200.0, tau_mem=0.02)
    net = LIFNetwork(1, W, np.array([0]), np.array([0]), params=params)
    ext = np.array([2.0])
    # Step 1: spikes; Steps 2 & 3: blocked by refractory_steps=2; Step 4: can spike again
    fired = [bool(net.step(1.0 / 60.0, ext)[0]) for _ in range(4)]
    assert fired == [True, False, False, True]


def test_substepping_propagates_multi_hop_within_frame():
    # Chain 0 -> 1 -> 2; with substeps=16, driving neuron 0 should reach neuron 2 in 1 frame
    W = sp.csr_matrix(([1.5, 1.5], ([0, 1], [1, 2])), shape=(3, 3), dtype=np.float64)
    params = LIFParams(substeps=16, input_gain=150.0, synaptic_gain=1.0, tau_mem=0.02)
    net = LIFNetwork(3, W, np.array([0]), np.array([2]), params=params)
    ext = net.inject_sensory(np.array([2.0]))
    spiked = net.step(1.0 / 60.0, ext)
    assert spiked[0] and spiked[1] and spiked[2]
    assert net.mean_firing_rate_hz(1.0 / 60.0) > 0.0
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `pytest tests/test_simulation.py -v`
Expected: FAIL (unexpected keyword argument `substeps` / refractory off-by-one).

- [ ] **Step 3: Update `LIFParams` and `LIFNetwork` in `sim/simulation.py`**

Remove unused `leak_to_rest`, add `substeps: int = 16`, decrement `self.refractory` *before* setting newly spiked neurons' refractory counter (so `refractory_steps=2` blocks 2 full substeps), track `self.last_spike_count`, and add `mean_firing_rate_hz(dt: float) -> float`.

- [ ] **Step 4: Run pytest to verify pass**

Run: `pytest tests/test_simulation.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add sim/simulation.py tests/test_simulation.py
git commit -m "fix(sim): correct refractory countdown and add frame sub-stepping"
```

---

### Task 2: Fix Connectome Polarity, Weight Normalization, and Feedforward Synthetic Generator

**Files:**
- Modify: `connectome/connectome.py`
- Create: `tests/test_connectome.py`

**Interfaces:**
- Produces:
  - `DROSOPHILA_INHIBITORY_NT = {"GABA", "GLUT", "GLUTAMATE", "GLU"}`
  - `load_from_csv(neurons_csv: str, synapses_csv: str, inhibitory_types: set[str] | None = None, normalize: str = "log1p_row") -> Connectome` (supports optional `nt_type` column in `neurons_csv`; applies negative sign to `GABA`/`Glutamate` and normalizes raw synapse counts so mean incoming excitatory weight stays bounded)
  - `build_synthetic_connectome(...) -> Connectome` (actually biases connectivity sensory → inter → motor instead of uniform random, and reserves non-overlapping `REWARD` neuron types)

- [ ] **Step 1: Write failing tests in `tests/test_connectome.py`**

```python
import numpy as np
from connectome.connectome import build_synthetic_connectome, load_from_csv


def test_load_from_csv_applies_drosophila_nt_polarity_and_normalization(tmp_path):
    neurons = tmp_path / "neurons.csv"
    synapses = tmp_path / "synapses.csv"
    neurons.write_text("id,type,nt_type\n1,LC10,ACH\n2,LN1,GABA\n3,LN2,GLUT\n4,DNp01,ACH\n")
    synapses.write_text("pre_id,post_id,weight\n1,4,500\n2,4,200\n3,4,100\n")

    conn = load_from_csv(str(neurons), str(synapses), normalize="log1p_row")
    col = conn.weights.toarray()[:, 3]
    assert col[0] > 0.0        # ACh excitatory
    assert col[1] < 0.0        # GABA inhibitory
    assert col[2] < 0.0        # Glutamate inhibitory in Drosophila
    assert np.sum(np.abs(col)) <= 1.01  # normalized per postsynaptic neuron


def test_synthetic_connectome_has_feedforward_bias_and_reward_pool():
    conn = build_synthetic_connectome(n_neurons=500, n_synapses=10000, n_sensory=50, n_motor=8, n_reward=10, seed=42)
    assert len(conn.indices_for_type_prefix("REWARD")) == 10
    s_idx = set(conn.indices_for_type_prefix("SENSORY"))
    r_idx = set(conn.indices_for_type_prefix("REWARD"))
    assert s_idx.isdisjoint(r_idx)
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `pytest tests/test_connectome.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement neurotransmitter polarity, `log1p_row` normalization, and feedforward synthetic bias in `connectome/connectome.py`**

Read optional `nt_type` column (case-insensitive) in `load_from_csv`; apply `np.log1p(abs(w))` then divide each postsynaptic column by its L1 norm (if `normalize == "log1p_row"`). In `build_synthetic_connectome`, add `n_reward: int = 10` labeled `"REWARD"` and sample edges across layered pools (sensory→inter, inter→inter, inter→motor, reward→inter).

- [ ] **Step 4: Run pytest to verify pass**

Run: `pytest tests/test_connectome.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add connectome/connectome.py tests/test_connectome.py
git commit -m "feat(connectome): add Drosophila NT polarity, weight normalization, and reward pool"
```

---

### Task 3: Fix Egocentric Digital Controller, Focus Guard, and Null/Headless Backend

**Files:**
- Modify: `control/controller.py`
- Create: `tests/test_controller.py`

**Interfaces:**
- Produces:
  - `MotorCommand` dataclass (`approach`, `retreat`, `up`, `down`, `atk1`, `atk2`, `atk3`, `atk4`)
  - `decode_motor_activity(activity: np.ndarray, threshold: float = 0.4, facing_right: bool = True) -> dict[str, bool]` (maps `approach`/`retreat` to `dpad_right`/`dpad_left` when `facing_right=True` and flips when `facing_right=False`; resolves opposing directions cleanly)
  - `TekkenController(activation_threshold: float = 0.4, dry_run: bool = False)` (uses D-pad buttons instead of smoothed analog stick; when `dry_run=True`, does not import or instantiate `vgamepad` so headless mode/tests work without ViGEmBus)
  - `is_tekken_focused(window_title_substr: str = "TEKKEN 8") -> bool` (checks Windows foreground window title via `ctypes.windll.user32`)

- [ ] **Step 1: Write failing tests in `tests/test_controller.py`**

```python
import numpy as np
from control.controller import decode_motor_activity, TekkenController


def test_egocentric_approach_retreat_flips_with_side():
    act = np.array([0.8, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0])  # approach + atk1
    p1 = decode_motor_activity(act, threshold=0.4, facing_right=True)
    p2 = decode_motor_activity(act, threshold=0.4, facing_right=False)
    assert p1["dpad_right"] is True and p1["dpad_left"] is False and p1["atk1"] is True
    assert p2["dpad_left"] is True and p2["dpad_right"] is False and p2["atk1"] is True


def test_dry_run_controller_works_without_vigembus():
    ctrl = TekkenController(activation_threshold=0.4, dry_run=True)
    state = ctrl.apply_motor_activity(np.zeros(8), facing_right=True)
    assert all(v is False for v in state.values())
    ctrl.release_all()
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `pytest tests/test_controller.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement digital D-pad decoding, side-flip, `dry_run`, and `is_tekken_focused` in `control/controller.py`**

Defer `import vgamepad` until `not dry_run`; drive `XUSB_GAMEPAD_DPAD_LEFT/RIGHT/UP/DOWN` and `X/Y/A/B` from `decode_motor_activity()`.

- [ ] **Step 4: Run pytest to verify pass**

Run: `pytest tests/test_controller.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add control/controller.py tests/test_controller.py
git commit -m "fix(control): use egocentric digital D-pad, focus guard, and dry-run mode"
```

---

### Task 4: Harden Health Bar Scanning, DPI-Safe Calibration, and Headless CLI Runner

**Files:**
- Modify: `vision/vision.py`
- Modify: `vision/calibrate.py`
- Modify: `main.py`
- Create: `tests/test_vision.py`

**Interfaces:**
- Produces:
  - `health_fraction(bgra_crop: np.ndarray, anchor: str = "left") -> float` (scans contiguous column coverage from the anchored edge with small gap tolerance instead of `idx.max() - idx.min()`, so stray edge noise cannot jump HP to `1.0`)
  - `main.py --headless --steps <N>` CLI flag (runs synthetic frames + `dry_run=True` controller, prints firing rate Hz, spike count, and latency summary, exits 0)

- [ ] **Step 1: Write failing tests in `tests/test_vision.py`**

```python
import numpy as np
from vision.vision import health_fraction


def test_health_fraction_ignores_stray_noise_pixel_on_far_edge():
    # 10x100 BGRA crop: left 50 cols green (BGR 0,255,0), plus 1 stray green pixel at col 99
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, :50, 1] = 255
    crop[0, 99, 1] = 255
    frac = health_fraction(crop, anchor="left")
    assert 0.48 <= frac <= 0.52


def test_health_fraction_supports_right_anchored_p2_bar():
    crop = np.zeros((10, 100, 4), dtype=np.uint8)
    crop[:, 70:, 1] = 255  # 30% remaining on right side
    frac = health_fraction(crop, anchor="right")
    assert 0.28 <= frac <= 0.32
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `pytest tests/test_vision.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement anchored health-bar scan in `vision/vision.py`, DPI awareness + repo-root path in `vision/calibrate.py`, and `--headless` + focus guard in `main.py`**

In `vision/vision.py`, compute per-column green-pixel ratio (`>= 0.3` of column height counts as filled), scan outward from `anchor` (`"left"` or `"right"`) allowing up to 2 empty gap columns before stopping. In `vision/calibrate.py`, call `SetProcessDpiAwareness(2)` on Windows and resolve `OUT_PATH` relative to `Path(__file__).resolve().parent.parent / "configs/regions.json"`. In `main.py`, add `argparse` (`--headless`, `--steps`, `--no-focus-guard`), use `conn.indices_for_type_prefix("REWARD")`, and release inputs whenever `not is_tekken_focused()` in live mode.

- [ ] **Step 4: Run full verification suite**

Run: `pytest -v && python main.py --headless --steps 120`
Expected: All tests PASS and headless 120-step run completes cleanly within 60 Hz budget.

- [ ] **Step 5: Commit**

```bash
git add vision/vision.py vision/calibrate.py main.py tests/test_vision.py
git commit -m "feat(pipeline): add anchored HP scan, DPI-safe calibration, and headless runner"
```
