use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::control::MotorState;
use crate::imitation::{motor_state_to_egocentric_channels, RecordingFile};

/// One timed egocentric step inside a Central Pattern Generator (CPG) motor motif.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CpgStep {
    pub duration_frames: u8,
    pub approach: bool,
    pub retreat: bool,
    pub up: bool,
    pub down: bool,
    pub atk1: bool,
    pub atk2: bool,
    pub atk3: bool,
    pub atk4: bool,
}

impl CpgStep {
    pub fn to_motor_state(self, facing_right: bool) -> MotorState {
        let (dpad_right, dpad_left) = if facing_right {
            (self.approach, self.retreat)
        } else {
            (self.retreat, self.approach)
        };
        MotorState {
            dpad_left,
            dpad_right,
            dpad_up: self.up,
            dpad_down: self.down,
            atk1: self.atk1,
            atk2: self.atk2,
            atk3: self.atk3,
            atk4: self.atk4,
        }
    }

    pub fn has_attack(self) -> bool {
        self.atk1 || self.atk2 || self.atk3 || self.atk4
    }
}

/// A short ventral-nerve-cord CPG burst bound to a descending neuron (`DN*`) trigger channel.
/// Always layered additively on top of raw 8-channel motor outputs (never macro-only).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpgMotif {
    pub name: String,
    /// Descending-neuron channel index (`0..8`, typically `4..=7` for attacks).
    pub trigger_channel: usize,
    /// High burst threshold so normal `DN*` activity produces raw pokes while strong bursts fire the motif.
    pub trigger_threshold: f64,
    /// Mandatory cooldown (frames) after the motif completes before it can re-trigger.
    pub cooldown_frames: u16,
    pub steps: Vec<CpgStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpgBank {
    pub version: u32,
    pub motifs: Vec<CpgMotif>,
}

impl CpgBank {
    /// Default short Tekken punish/poke CPG bursts bound to `DN*` attack channels 4, 5, 6.
    pub fn default_tekken_bank() -> Self {
        let neutral_gap = CpgStep {
            duration_frames: 2,
            approach: false,
            retreat: false,
            up: false,
            down: false,
            atk1: false,
            atk2: false,
            atk3: false,
            atk4: false,
        };
        Self {
            version: 1,
            motifs: vec![
                CpgMotif {
                    name: "jab_1_1_2".to_string(),
                    trigger_channel: 4,
                    trigger_threshold: 0.72,
                    cooldown_frames: 24,
                    steps: vec![
                        CpgStep {
                            duration_frames: 3,
                            atk1: true,
                            ..neutral_gap
                        },
                        neutral_gap,
                        CpgStep {
                            duration_frames: 3,
                            atk1: true,
                            ..neutral_gap
                        },
                        neutral_gap,
                        CpgStep {
                            duration_frames: 3,
                            atk2: true,
                            ..neutral_gap
                        },
                    ],
                },
                CpgMotif {
                    name: "mid_df1_2".to_string(),
                    trigger_channel: 5,
                    trigger_threshold: 0.72,
                    cooldown_frames: 26,
                    steps: vec![
                        CpgStep {
                            duration_frames: 4,
                            approach: true,
                            down: true,
                            atk1: true,
                            ..neutral_gap
                        },
                        neutral_gap,
                        CpgStep {
                            duration_frames: 3,
                            atk2: true,
                            ..neutral_gap
                        },
                    ],
                },
                CpgMotif {
                    name: "low_check_d4".to_string(),
                    trigger_channel: 6,
                    trigger_threshold: 0.72,
                    cooldown_frames: 22,
                    steps: vec![
                        CpgStep {
                            duration_frames: 4,
                            down: true,
                            atk4: true,
                            ..neutral_gap
                        },
                        neutral_gap,
                    ],
                },
            ],
        }
    }

    /// Tekken movement CPGs (Korean Backdash, dash-block, sidestep-block) layered additively
    /// on directional `DN*` channels (0: approach, 1: retreat, 2: up/sidestep).
    pub fn tekken_movement_bank() -> Self {
        let neutral = CpgStep {
            duration_frames: 2,
            approach: false,
            retreat: false,
            up: false,
            down: false,
            atk1: false,
            atk2: false,
            atk3: false,
            atk4: false,
        };
        Self {
            version: 1,
            motifs: vec![
                CpgMotif {
                    name: "kbd_backdash".to_string(),
                    trigger_channel: 1,
                    trigger_threshold: 0.80,
                    cooldown_frames: 20,
                    steps: vec![
                        CpgStep {
                            duration_frames: 2,
                            retreat: true,
                            ..neutral
                        },
                        neutral,
                        CpgStep {
                            duration_frames: 3,
                            retreat: true,
                            ..neutral
                        },
                        CpgStep {
                            duration_frames: 2,
                            retreat: true,
                            down: true,
                            ..neutral
                        },
                        CpgStep {
                            duration_frames: 2,
                            retreat: true,
                            ..neutral
                        },
                    ],
                },
                CpgMotif {
                    name: "dash_block".to_string(),
                    trigger_channel: 0,
                    trigger_threshold: 0.82,
                    cooldown_frames: 22,
                    steps: vec![
                        CpgStep {
                            duration_frames: 2,
                            approach: true,
                            ..neutral
                        },
                        neutral,
                        CpgStep {
                            duration_frames: 4,
                            approach: true,
                            ..neutral
                        },
                        CpgStep {
                            duration_frames: 4,
                            retreat: true,
                            ..neutral
                        },
                    ],
                },
                CpgMotif {
                    name: "sidestep_block".to_string(),
                    trigger_channel: 2,
                    trigger_threshold: 0.78,
                    cooldown_frames: 20,
                    steps: vec![
                        CpgStep {
                            duration_frames: 3,
                            up: true,
                            ..neutral
                        },
                        neutral,
                        CpgStep {
                            duration_frames: 5,
                            retreat: true,
                            ..neutral
                        },
                    ],
                },
            ],
        }
    }

    /// Extract recurring short attack bursts (`2..=4` transitions) from a `--record` file
    /// and bind the most frequent motifs to their leading attack `DN*` channel (`4..=7`).
    pub fn extract_from_recording(
        recording: &RecordingFile,
        min_occurrences: usize,
        max_motifs: usize,
    ) -> Self {
        let min_occ = min_occurrences.max(1);
        let max_m = max_motifs.max(1);

        // Run-length encode egocentric frames into discrete steps
        let mut runs: Vec<CpgStep> = Vec::new();
        for frame in &recording.frames {
            let ch = motor_state_to_egocentric_channels(frame.motor, frame.facing_right);
            let step = CpgStep {
                duration_frames: 1,
                approach: ch[0],
                retreat: ch[1],
                up: ch[2],
                down: ch[3],
                atk1: ch[4],
                atk2: ch[5],
                atk3: ch[6],
                atk4: ch[7],
            };
            if let Some(last) = runs.last_mut() {
                if last.approach == step.approach
                    && last.retreat == step.retreat
                    && last.up == step.up
                    && last.down == step.down
                    && last.atk1 == step.atk1
                    && last.atk2 == step.atk2
                    && last.atk3 == step.atk3
                    && last.atk4 == step.atk4
                    && last.duration_frames < 12
                {
                    last.duration_frames += 1;
                    continue;
                }
            }
            runs.push(step);
        }

        // Segment contiguous bursts containing >= 2 attack steps separated by brief gaps (<= 6f)
        let mut counts: HashMap<Vec<CpgStep>, usize> = HashMap::new();
        let mut i = 0usize;
        while i < runs.len() {
            if !runs[i].has_attack() {
                i += 1;
                continue;
            }
            let mut burst = Vec::new();
            let mut attack_steps = 0usize;
            let mut j = i;
            while j < runs.len() && burst.len() < 5 {
                let s = runs[j];
                if s.has_attack() {
                    // Quantize duration to 3 frames for clean matching across human repeats
                    let mut norm = s;
                    norm.duration_frames = s.duration_frames.clamp(2, 6);
                    burst.push(norm);
                    attack_steps += 1;
                    j += 1;
                } else if s.duration_frames <= 6 && j + 1 < runs.len() && runs[j + 1].has_attack() {
                    let mut gap = s;
                    gap.duration_frames = s.duration_frames.clamp(1, 4);
                    burst.push(gap);
                    j += 1;
                } else {
                    break;
                }
            }
            if attack_steps >= 2 {
                *counts.entry(burst).or_insert(0) += 1;
            }
            i = j.max(i + 1);
        }

        let mut ranked: Vec<(Vec<CpgStep>, usize)> =
            counts.into_iter().filter(|(_, c)| *c >= min_occ).collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.len().cmp(&a.0.len())));

        let mut motifs = Vec::new();
        for (idx, (steps, _count)) in ranked.into_iter().take(max_m).enumerate() {
            let lead = steps[0];
            let trigger_channel = if lead.atk1 {
                4
            } else if lead.atk2 {
                5
            } else if lead.atk3 {
                6
            } else {
                7
            };
            motifs.push(CpgMotif {
                name: format!("extracted_motif_{}", idx + 1),
                trigger_channel,
                trigger_threshold: 0.72,
                cooldown_frames: 24,
                steps,
            });
        }

        Self { version: 1, motifs }
    }

    pub fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read_to_string(path)?;
        let bank: Self = serde_json::from_str(&raw)?;
        if bank.version != 1 {
            return Err(format!("Unsupported CPG bank version {}", bank.version).into());
        }
        Ok(bank)
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveMotif {
    motif_idx: usize,
    step_idx: usize,
    frames_left: u8,
}

#[derive(Debug, Clone, Copy)]
struct BufferedMotif {
    motif_idx: usize,
    frames_left: u8,
}

/// Additive CPG scheduler layering short `DN*`-triggered combo/punish bursts on top of
/// raw 8-channel egocentric `MotorDecoder` outputs while immediately yielding to
/// defensive looming-block overrides and supporting Tekken 8's ~6-frame input buffer.
#[derive(Debug, Clone)]
pub struct CpgScheduler {
    bank: CpgBank,
    active: Option<ActiveMotif>,
    buffered: Option<BufferedMotif>,
    input_buffer_frames: u8,
    cooldowns: Vec<u16>,
    looming_cancel_threshold: f64,
    total_triggers: u64,
}

impl CpgScheduler {
    pub fn new(bank: CpgBank) -> Self {
        let n = bank.motifs.len();
        Self {
            bank,
            active: None,
            buffered: None,
            input_buffer_frames: 6,
            cooldowns: vec![0; n],
            looming_cancel_threshold: 0.55,
            total_triggers: 0,
        }
    }

    pub fn reset(&mut self) {
        self.active = None;
        self.buffered = None;
        self.cooldowns.fill(0);
    }

    pub fn total_triggers(&self) -> u64 {
        self.total_triggers
    }

    pub fn active_motif_name(&self) -> Option<&str> {
        self.active
            .and_then(|a| self.bank.motifs.get(a.motif_idx))
            .map(|m| m.name.as_str())
    }

    /// Merge any triggered/active CPG motif step additively onto `base` without disabling
    /// raw 8-channel neutral movement. Cancels active offensive motifs under high looming threat.
    pub fn apply_additive(
        &mut self,
        base: MotorState,
        motor_activity: &[f64],
        facing_right: bool,
        looming_threat: f64,
    ) -> MotorState {
        if self.bank.motifs.is_empty() {
            return base;
        }

        for cd in &mut self.cooldowns {
            if *cd > 0 {
                *cd -= 1;
            }
        }

        // Tick input buffer expiry
        if let Some(buf) = self.buffered.as_mut() {
            if buf.frames_left > 1 {
                buf.frames_left -= 1;
            } else {
                self.buffered = None;
            }
        }

        // High incoming looming threat cancels active offensive motifs so block wins,
        // while buffering a triggered punish motif for up to `input_buffer_frames` (Tekken block-stun buffer).
        if looming_threat.is_finite() && looming_threat >= self.looming_cancel_threshold {
            if let Some(act) = self.active.take() {
                if let Some(m) = self.bank.motifs.get(act.motif_idx) {
                    self.cooldowns[act.motif_idx] = m.cooldown_frames;
                }
            } else if self.input_buffer_frames > 0 {
                if let Some(motif_idx) = self.select_triggered_motif(motor_activity) {
                    self.buffered = Some(BufferedMotif {
                        motif_idx,
                        frames_left: self.input_buffer_frames,
                    });
                }
            }
            return base;
        }

        if self.active.is_none() {
            let chosen = self
                .buffered
                .take()
                .filter(|b| self.cooldowns.get(b.motif_idx).copied().unwrap_or(1) == 0)
                .map(|b| b.motif_idx)
                .or_else(|| self.select_triggered_motif(motor_activity));

            if let Some(motif_idx) = chosen {
                let first_dur = self.bank.motifs[motif_idx].steps[0].duration_frames.max(1);
                self.active = Some(ActiveMotif {
                    motif_idx,
                    step_idx: 0,
                    frames_left: first_dur,
                });
                self.total_triggers += 1;
            }
        }

        let Some(mut act) = self.active else {
            return base;
        };

        let motif = &self.bank.motifs[act.motif_idx];
        let step_state = motif.steps[act.step_idx].to_motor_state(facing_right);

        // Advance motif timer for the next frame
        if act.frames_left > 1 {
            act.frames_left -= 1;
            self.active = Some(act);
        } else if act.step_idx + 1 < motif.steps.len() {
            let next_step = act.step_idx + 1;
            self.active = Some(ActiveMotif {
                motif_idx: act.motif_idx,
                step_idx: next_step,
                frames_left: motif.steps[next_step].duration_frames.max(1),
            });
        } else {
            self.active = None;
            self.cooldowns[act.motif_idx] = motif.cooldown_frames;
        }

        // Additive merge: preserve raw organic movement when motif step has no directional override,
        // and prevent simultaneous left+right or up+down conflicts.
        let (dpad_left, dpad_right) = if step_state.dpad_left || step_state.dpad_right {
            (step_state.dpad_left, step_state.dpad_right)
        } else {
            (base.dpad_left, base.dpad_right)
        };
        let (dpad_up, dpad_down) = if step_state.dpad_up || step_state.dpad_down {
            (step_state.dpad_up, step_state.dpad_down)
        } else {
            (base.dpad_up, base.dpad_down)
        };

        MotorState {
            dpad_left,
            dpad_right,
            dpad_up,
            dpad_down,
            atk1: base.atk1 || step_state.atk1,
            atk2: base.atk2 || step_state.atk2,
            atk3: base.atk3 || step_state.atk3,
            atk4: base.atk4 || step_state.atk4,
        }
    }

    fn select_triggered_motif(&self, motor_activity: &[f64]) -> Option<usize> {
        let len = self.bank.motifs.len();
        if len == 0 {
            return None;
        }
        // Round-robin offset across triggers so multiple moves bound to the same DN* channel
        // rotate organically instead of always repeating only the first motif in the list.
        let offset = (self.total_triggers as usize) % len;
        let mut best: Option<(usize, f64)> = None;
        for step in 0..len {
            let idx = (offset + step) % len;
            let motif = &self.bank.motifs[idx];
            if self.cooldowns[idx] > 0 || motif.steps.is_empty() {
                continue;
            }
            let act = motor_activity
                .get(motif.trigger_channel)
                .copied()
                .unwrap_or(0.0);
            if act.is_finite() && act >= motif.trigger_threshold {
                let excess = act - motif.trigger_threshold;
                if best.is_none_or(|(_, prev)| excess > prev) {
                    best = Some((idx, excess));
                }
            }
        }
        best.map(|(idx, _)| idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imitation::{RecordedFrame, RecordedVisual};

    #[test]
    fn test_cpg_is_additive_preserves_raw_movement_and_cancels_on_looming() {
        let bank = CpgBank::default_tekken_bank();
        let mut sched = CpgScheduler::new(bank);

        // Below trigger threshold: raw movement passes through untouched
        let raw_walk = MotorState {
            dpad_right: true,
            ..MotorState::default()
        };
        let out_idle = sched.apply_additive(
            raw_walk,
            &[0.6, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
            true,
            0.1,
        );
        assert_eq!(out_idle, raw_walk);
        assert_eq!(sched.total_triggers(), 0);

        // High DN channel 4 triggers jab_1_1_2 while keeping raw forward walk active on non-directional steps
        let out_f1 = sched.apply_additive(
            raw_walk,
            &[0.6, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0],
            true,
            0.1,
        );
        assert_eq!(sched.total_triggers(), 1);
        assert_eq!(sched.active_motif_name(), Some("jab_1_1_2"));
        assert!(out_f1.atk1);
        assert!(
            out_f1.dpad_right,
            "Raw approach movement must remain preserved"
        );

        // Incoming looming threat immediately cancels active offensive motif so defensive block wins
        let raw_block = MotorState {
            dpad_left: true,
            ..MotorState::default()
        };
        let out_cancel = sched.apply_additive(
            raw_block,
            &[0.0, 0.8, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0],
            true,
            0.8,
        );
        assert_eq!(out_cancel, raw_block);
        assert!(sched.active_motif_name().is_none());
    }

    #[test]
    fn test_cpg_extract_from_recording_finds_recurring_bursts() {
        let mut rec = RecordingFile::new("P1");
        let mut step = 0usize;
        // Repeat a 1 -> gap -> 2 burst 3 times
        for _ in 0..3 {
            for _ in 0..3 {
                rec.frames.push(RecordedFrame {
                    step,
                    facing_right: true,
                    self_hp: 1.0,
                    opp_hp: 1.0,
                    visual: RecordedVisual::default(),
                    motor: MotorState {
                        atk1: true,
                        ..MotorState::default()
                    },
                    frame_advantage: None,
                });
                step += 1;
            }
            for _ in 0..2 {
                rec.frames.push(RecordedFrame {
                    step,
                    facing_right: true,
                    self_hp: 1.0,
                    opp_hp: 1.0,
                    visual: RecordedVisual::default(),
                    motor: MotorState::default(),
                    frame_advantage: None,
                });
                step += 1;
            }
            for _ in 0..3 {
                rec.frames.push(RecordedFrame {
                    step,
                    facing_right: true,
                    self_hp: 1.0,
                    opp_hp: 1.0,
                    visual: RecordedVisual::default(),
                    motor: MotorState {
                        atk2: true,
                        ..MotorState::default()
                    },
                    frame_advantage: None,
                });
                step += 1;
            }
            // Long neutral gap between occurrences
            for _ in 0..12 {
                rec.frames.push(RecordedFrame {
                    step,
                    facing_right: true,
                    self_hp: 1.0,
                    opp_hp: 1.0,
                    visual: RecordedVisual::default(),
                    motor: MotorState::default(),
                    frame_advantage: None,
                });
                step += 1;
            }
        }

        let bank = CpgBank::extract_from_recording(&rec, 2, 4);
        assert_eq!(bank.motifs.len(), 1);
        assert_eq!(bank.motifs[0].trigger_channel, 4);
        assert!(bank.motifs[0].steps[0].atk1);
        assert!(bank.motifs[0].steps.last().unwrap().atk2);
    }

    #[test]
    fn test_cpg_input_buffer_fires_after_block_stun_and_movement_bank_mirrors() {
        let mut sched = CpgScheduler::new(CpgBank::default_tekken_bank());
        let raw_block = MotorState {
            dpad_left: true,
            ..MotorState::default()
        };

        // Trigger punish while looming is active -> stays blocked, but buffers motif
        let out_blk = sched.apply_additive(
            raw_block,
            &[0.0, 0.5, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0],
            true,
            0.8,
        );
        assert_eq!(out_blk, raw_block);
        assert_eq!(sched.total_triggers(), 0);

        // Next frame looming clears -> buffered punish fires immediately even if DN dropped
        let out_punish = sched.apply_additive(MotorState::default(), &[0.0; 8], true, 0.1);
        assert_eq!(sched.total_triggers(), 1);
        assert!(out_punish.atk1);

        // Movement bank mirrors KBD cleanly on P2 side (retreat = dpad_right)
        let mut move_sched = CpgScheduler::new(CpgBank::tekken_movement_bank());
        let out_kbd_p2 = move_sched.apply_additive(
            MotorState::default(),
            &[0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            false,
            0.1,
        );
        assert!(out_kbd_p2.dpad_right);
        assert_eq!(move_sched.active_motif_name(), Some("kbd_backdash"));
    }
}
