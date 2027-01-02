# Phase 4 Continuation Plan — Biologically-Aligned Tekken 8 Learning & Evaluation

**Date:** 2027-01-02
**Status:** Active
**Reference:** [master_shin Tekken 8 AI Analysis](../references/master-shin-tekken8-ai-analysis.md) (`https://youtu.be/9_g8q95YeRE`)

## Goal

Complete the remaining Phase 4 milestones in `flybrain-tekken` while preserving 100% external pixel-only observation, real *Drosophila* MaleCNS v1.0 connectome wiring (`LC* -> CX -> MB -> DN*`), and Dale's-law biological constraints.

## Scope & Explicit Non-Goals

### In Scope (5 Biologically-Aligned Takeaways)
1. **Anti-Stall & Balanced Dopamine Shaping (`src/plasticity.rs`, `src/engine.rs`):**
   - Track neutral time since last HP bar change (`stagnation_window_secs`, default `6.0 s`, configurable in `5–8 s`).
   - Emit a mild negative stagnation dopamine drip (`-0.12 / s`) once neither HP bar changes for the stagnation window so R-STDP stays engaged instead of turtling.
   - Slightly favor dealt-damage (`+1.6`) over taken-damage (`-1.4`) to prevent passive retreat collapse, and treat round timeouts negatively (`-1.0` dopamine pulse).
2. **Imitation Prior + Soft Homeostatic Pull (`src/imitation.rs`, `src/plasticity.rs`, `--record` / `--imitate` + `--train`):**
   - Record `(visual features, self/opp HP, MotorState)` trajectories via `--record <path>`.
   - Train `KC -> MBON` (or `INTER -> MOTOR` on synthetic scaffolds) weights offline via `--imitate <recording.json> --checkpoint <out.json>` using Dale's-law-preserving Hebbian/three-factor updates, storing the learned weights as `w_prior` in checkpoint v2.
   - During live R-STDP (`--train`), apply soft homeostatic weight decay toward `w_prior`:
     `w_slow += -lambda * dt * (w_slow - w_prior)` (biological KL regularization) to prevent whiff-spam drift while still allowing online adaptation.
3. **Additive CPG Motor Motifs — Never Macro-Only (`src/cpg.rs`, `src/control.rs`, `src/engine.rs`):**
   - Model *Drosophila* ventral nerve cord Central Pattern Generators as short timed `MotorState` bursts (`CpgMotif`, `CpgBank`, `CpgScheduler`) extracted from recorded sessions (`--extract-cpg`) or loaded from JSON (`--cpg-bank`).
   - Keep all 8 raw egocentric `DN*` motor channels active at all times for organic neutral, spacing, and movement.
   - Trigger motifs strictly as short additive bursts on high-activity `DN*` events with per-motif cooldowns, immediately cancelled if visual looming triggers a defensive block override.
4. **Two-Timescale Plasticity for Within-Set Adaptation (`src/plasticity.rs`, `src/engine.rs`):**
   - Pair slow persistent `KC -> MBON` weights (`w_slow`, saved across sessions) with fast match-local plasticity offsets (`w_fast`, higher learning rate, faster decay back toward `0`, resettable per set) so the fly adapts over a First-to-3 / First-to-5 set instead of getting downloaded.
   - Effective synaptic weight `w = clamp_dale(w_slow + w_fast)`.
5. **1st-Half vs. 2nd-Half Adaptation Metrics & Diverse Sparring (`src/eval.rs`, `--eval-benchmark`):**
   - Build a reproducible offline 10-round evaluation harness comparing:
     - `(a)` Synthetic baseline (frozen)
     - `(b)` Loaded/real connectome (frozen)
     - `(c)` Connectome + Imitation Prior + Two-Timescale R-STDP + Additive CPG
   - Spar against diverse offline opponents: **Active CPU**, **Stand-Guard Practice Dummy** (anti-stall / approach pressure test), and **Repeating-Flowchart Opponent** (within-set adaptation test).
   - Report damage dealt/taken/net, win rate, **1st-half vs. 2nd-half damage & win-rate trend**, **stagnation/timeout rate**, **attack whiff ratio**, looming-block defense rate, firing rate (Hz), and frame latency (ms).

### Explicitly Out of Scope (Rejected)
- No game memory reading, DLL injection, or modded/accelerated Tekken 8 environments.
- No replacing the MaleCNS v1.0 connectome with PPO, DQN, or dense deep RL policies.
- No artificial 25-frame observation handicaps (our external optical flow + LIF dynamics already operate under realistic biological latency).

---

## Implementation Milestones & Verification Gates

Every milestone must pass all four checks before committing:
1. `cargo fmt --check`
2. `cargo clippy --all-targets -- -D warnings`
3. `cargo test`
4. `cargo run -- --headless --steps 60`

### Milestone 4A — Anti-Stall Dopamine, Homeostatic `w_prior`, & Two-Timescale Plasticity
- **Files:** `src/plasticity.rs`, `src/engine.rs`, `src/main.rs`, `src/ui.rs`
- **Deliverables:**
  - `PlasticityConfig` extended with `homeostatic_lambda`, `fast_learning_rate`, `tau_fast`, `stagnation_window_secs`, `stagnation_penalty_rate`, `timeout_penalty`.
  - `PlasticityEngine` splits `slow_weight`, `fast_offset`, and `prior_weight` (`w_prior`), preserving Dale's law and backward-compatible v1/v2 JSON checkpoints.
  - `engine.rs` computes balanced hit/hurt dopamine (`+1.6` / `-1.4`), stagnation drip after `6.0 s` without HP change, and negative timeout dopamine.
  - Unit tests covering anti-stall drip, timeout penalty, homeostatic pull toward `w_prior`, fast/slow two-timescale adaptation & decay, and v1/v2 checkpoint compatibility.

### Milestone 4B — "Learn From Me" Recording & Offline Imitation (`--record` / `--imitate`)
- **Files:** `src/imitation.rs`, `src/lib.rs`, `src/engine.rs`, `src/main.rs`
- **Deliverables:**
  - `RecordedFrame` & `RecordingFile` JSON serialization for capturing `(visual, self_hp, opp_hp, motor_state)`.
  - `--record <path>` saves frames from headless or live sessions.
  - `--imitate <recording.json> --checkpoint <out.json>` runs offline biological imitation on `KC -> MBON` (or `INTER -> MOTOR` on synthetic), saving a v2 checkpoint with `prior_entries` initialized as `w_prior`.
  - Unit tests for record -> load -> imitate -> v2 checkpoint -> online R-STDP homeostatic pull.

### Milestone 4C — Additive CPG Motor Motifs (`src/cpg.rs`)
- **Files:** `src/cpg.rs`, `src/lib.rs`, `src/control.rs`, `src/engine.rs`, `src/main.rs`
- **Deliverables:**
  - `CpgMotif`, `CpgBank`, and `CpgScheduler` with JSON persistence (`--cpg-bank`), automatic recurring-burst extraction from recordings (`--extract-cpg`), and additive OR-merging onto `MotorDecoder` outputs while preserving all 8 raw egocentric channels and looming-block cancellation.
  - Unit tests verifying raw channel preservation, motif trigger/playback/cooldown, looming override cancellation, and motif extraction.

### Milestone 4D — Phase 4 Evaluation Harness (`src/eval.rs`)
- **Files:** `src/eval.rs`, `src/lib.rs`, `src/main.rs`, `docs/ROADMAP.md`, `README.md`, `CHANGELOG.md`
- **Deliverables:**
  - `--eval-benchmark` CLI runner executing 10-round offline evaluations across Active CPU, Stand-Guard Practice Dummy, and Repeating-Flowchart opponents for configurations `(a)`, `(b)`, and `(c)`.
  - JSON & CLI summary output with 1st-half vs. 2nd-half adaptation metrics, stagnation/timeout rate, whiff ratio, and performance telemetry.
  - Unit tests for evaluator determinism, metric calculations, and full CLI smoke test.
