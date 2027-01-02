# Reference Analysis: `master_shin` — Deep Learning Tekken 8 AI

- **Video:** [철권 딥러닝 AI를 만들었습니다 ("I Built a Deep Learning AI for Tekken 8")](https://youtu.be/9_g8q95YeRE)
- **Creator:** `master_shin` | **Published:** 2026-12-31 | **Duration:** 18m 34s
- **Reviewed:** 2027-01-02 (from video metadata, description, and English subtitle transcript)

---

## 1. How Their AI Was Built

### Architecture & Learning Pipeline (4 Iterations)
1. **Stage 1 — Rule-Bot Cloning + Accelerated Self-Play:**
   - Bootstrapped a neural network by imitating a simple hand-coded rule bot (`2/10` rounds vs. Tekken 8's hardest CPU).
   - Built a **custom modded/accelerated training environment** capable of running many Tekken 8 rounds in parallel (`~9,000` rounds in 12 min; `~15,000` in 58 min; `~120,000` in ~12 hours).
   - After diversifying opponent movelists (so it saw unfamiliar mid→low strings), it beat the hardest CPU `25–5`.
2. **Stage 2 — Multi-Style League + Edge-Case Opponents:**
   - Trained a league of 6 differently styled AIs against each other, plus deliberate adversarial sparring bots: a **pure turtle** (holds back, never attacks) and **delayed-string bots** (after the creator exploited Jin's delayed `2,1,4` to hit the AI `18/19` times).
3. **Stage 3 — Replay Pretraining + Raw Input Space + Human-Prior Regularization:**
   - Abandoned the initial `21`-move macro list (which missed ~50% of attacks top humans use and plateaued).
   - Switched to **God of Destruction IV+ replay imitation** predicting **raw per-moment button/direction inputs**, then fine-tuned with RL against earlier AIs while **penalizing un-human out-of-distribution actions** (e.g., whiffing from full screen).
   - Pure replay cloning lost `2–22` against the old macro-RL Kazuya; adding RL + human-prior penalty flipped it to `34–6` in 15 minutes.
4. **Stage 4 — Opponent-Adaptation Memory + Wall/Stage Combos:**
   - Added **match-level memory** tracking which moves the opponent repeatedly lands and what the opponent chose previously in the same situation.
   - Turned a declining set win rate (`53%` first half → `43%` second half as the human adapted) into an **increasing win rate** (`62%` first half → `73%` second half, `71–34` over 105 rounds).
   - Explicitly trained wall/floor-break combos after memorized open-stage pro combos whiffed `>50%` at walls.
   - Kept deterministic answers (e.g., fixed punishes) memorized while letting the policy choose neutral, approach, block, and poke timing.

### Observation & Reaction-Delay Pipeline
- **No computer vision:** Explicitly reads numeric state (distance, stance, move properties) via custom mods/tools — not screen pixels.
- **Human-like sensory constraints:**
  - A fixed 15-frame (`250 ms`) delay still produced superhuman `71%` blocking on 20–22f lows (vs. `17%` for GoD IV+ humans).
  - Switching to **variable reaction delay (`15–22` frames)** and **masking high/mid/low hit level until frame 25** caused **human footsies to emerge spontaneously** within 1 hour: time spent at close range dropped `35% → 17%` (matching top humans' `17%`), and backdashes rose `6/min → 10+/min`.

### Action Space & Timing
- **Macro list (`21` moves):** Fast early convergence, but hit a hard ceiling and looked robotic.
- **Raw per-moment inputs + replay prior:** Much harder from scratch, but unlocked human movement and unlisted moves once initialized from replays.

### Reward Shaping & Evaluation Benchmarks
- **Anti-stalling fix ("AIs that won't fight"):** Over-penalizing getting hit caused `21/24` timeouts; fixed by balancing hit vs. hurt weights, counting **time-outs as a loss for both sides**, and adding a small **long-range passivity penalty**.
- **Human-play telemetry benchmarks (GoD IV+ replays):** `17%` fast-low block rate, `43%` throw break, `42%` guaranteed punish rate, `12` backdashes/min, `8` sidesteps/min, `17%` time up close.
- **Adaptation metric:** Split long sessions into **first-half vs. second-half win rate** to measure whether the AI adapts or gets downloaded by a human.

---

## 2. Direct Comparison Against `flybrain-tekken`

| Dimension | `master_shin` Tekken 8 AI | `flybrain-tekken` (Current v0.4.0) |
| :--- | :--- | :--- |
| **Core Model** | Deep RL neural network + replay imitation | Real *Drosophila* MaleCNS v1.0 connectome (`11.4k` LIF neurons, `330k` synapses) + `KC → MBON` R-STDP |
| **Observation** | Direct numeric game state (custom mod/memory) with artificial `15–25f` delay | 100% external pixel capture (`DXGI`/`GDI`) → `16×8` retinotopic optical flow & `LPLC2` looming → `LC*(L/R)` + HSV HP bars |
| **Action Interface** | Raw per-moment keys (initialized from replays) + memorized punishes | 8 egocentric `DN*` motor channels → stateful `MotorDecoder` (hysteresis, sidestep tap vs. crouch hold, `1+2`/`3+4` chords, block-on-looming) → `vigem-client` Xbox 360 |
| **Learning Speed** | Accelerated parallel env (`~10k–120k` rounds in hours) | Real-time 60 Hz offline sparring (`~0.52 ms/frame`) + upcoming offline `--record`/`--imitate` |
| **Adaptation** | Explicit match-local opponent memory (`62% → 73%` over a set) | Single-timescale `KC → MBON` R-STDP checkpoint (two-timescale fast/slow planned) |

---

## 3. Concrete Takeaways for `flybrain-tekken`

### High-Value Ideas to Adopt (Biologically Grounded & External-Only)
1. **Anti-Stall & Balanced Dopamine Shaping in `src/plasticity.rs` + `src/engine.rs`:**
   - Pure HP-delta dopamine risks reinforcing passive retreat/turtling (mirroring Problem 2: `21/24` timeouts).
   - Add a mild **stagnation/inactivity negative dopamine drip** when neither fighter's HP changes for a configurable neutral window (e.g., 5–8 seconds) plus a slight positive bias on dealt-damage vs. taken-damage so the fly engages instead of hiding full-screen.
2. **Imitation-Initialized Prior + R-STDP with Soft Homeostatic Decay (`--record` / `--imitate`):**
   - Validates Phase 4's hybrid workflow: pure imitation loses to active opponents, while pure online RL/R-STDP drifts into spam.
   - Initialize `KC → MBON` weights from recorded human sessions (`--imitate`), then during live R-STDP (`--train`) apply a **gentle synaptic weight-decay pull toward the imitated prior** (`w += -lambda * (w - w_prior)` — the biological equivalent of KL regularization!) so online learning adapts without collapsing into degenerate button-mashing.
3. **Keep Raw Egocentric Movement Active Alongside Optional CPG Motifs:**
   - Avoid the "21-move macro ceiling" (Problem 4): keep all 8 raw `DN*` movement/attack channels active for organic neutral and spacing, and bind Phase 4 CPG motifs only as short additive combo/punish bursts rather than replacing raw inputs.
4. **Two-Timescale Plasticity for Within-Set Adaptation (Problem 6):**
   - Split Mushroom Body plasticity into a **slow persistent checkpoint** (general style across sessions) + a **fast match-local eligibility/weight trace** that adapts within a First-to-3/First-to-5 set against a repeating opponent and gently decays back toward the slow checkpoint on reset.
5. **First-Half vs. Second-Half Metrics & Behavioral Telemetry in the Phase 4 Evaluation Harness:**
   - Track **1st-half vs. 2nd-half damage differential / round win rate**, **stagnation/timeout rate**, **attack whiff/activity ratio**, and **defensive looming-block rate** across 10-round benchmarks.
6. **Diverse Offline Practice Curriculum:**
   - When sparring or recording imitation data in Tekken 8 Practice Mode, include both an active CPU and a **pure Stand-Guard dummy** (so the fly learns to close distance against passive opponents, avoiding Problem 2's full-screen whiffing).

### What Does NOT Fit Our Constraints (Explicitly Reject)
- **Memory reading / custom Tekken 8 mods / accelerated headless game hacking:** Violates our 100% external pixel-capture + offline fair-play boundary.
- **Replacing the *Drosophila* connectome with PPO / deep policy networks:** The real MaleCNS v1.0 `LC* → CX → MB → DN*` biological wiring *is* the core experiment.
- **Artificial 25-frame observation handicaps:** Unlike a memory-reading bot with zero-latency frame data, our external optical-flow + LIF membrane integration already operates under realistic biological latency and partial visual observability.
