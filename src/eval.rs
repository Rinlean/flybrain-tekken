use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::connectome::{build_synthetic_connectome, encode_sensory_currents, Connectome};
use crate::control::{MotorDecoder, MotorDecoderConfig, MotorState};
use crate::cpg::{CpgBank, CpgScheduler};
use crate::engine::{FRAME_DT, REWARD_NEURON_COUNT};
use crate::plasticity::{DopamineConfig, DopamineShaper, PlasticityConfig, PlasticityEngine};
use crate::sim::{LIFNetwork, LIFParams};
use crate::vision::VisualFeatures;

/// Diverse offline sparring opponents for reproducible Phase 4 evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OpponentArchetype {
    /// Oscillates range, throws periodic telegraphed attacks, and leaves punish windows.
    ActiveCpu,
    /// Pure Practice Mode stand-guard dummy: passive at range, blocks high/mid pokes unless
    /// pressured up close with lows/mixups (tests anti-stalling and whiff avoidance).
    StandGuardDummy,
    /// Repeats a structured attack-and-recovery flowchart across rounds (tests 1st-half vs.
    /// 2nd-half within-set adaptation).
    RepeatingFlowchart,
}

impl OpponentArchetype {
    pub fn label(self) -> &'static str {
        match self {
            OpponentArchetype::ActiveCpu => "ActiveCPU",
            OpponentArchetype::StandGuardDummy => "StandGuardDummy",
            OpponentArchetype::RepeatingFlowchart => "RepeatingFlowchart",
        }
    }

    pub fn all() -> [OpponentArchetype; 3] {
        [
            OpponentArchetype::ActiveCpu,
            OpponentArchetype::StandGuardDummy,
            OpponentArchetype::RepeatingFlowchart,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentVariant {
    SyntheticFrozen,
    ConnectomeFrozen,
    ConnectomeAdaptive,
}

impl AgentVariant {
    pub fn label(self) -> &'static str {
        match self {
            AgentVariant::SyntheticFrozen => "(a) Synthetic Frozen",
            AgentVariant::ConnectomeFrozen => "(b) Connectome Frozen",
            AgentVariant::ConnectomeAdaptive => "(c) Connectome + R-STDP + CPG",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EvalConfig {
    pub rounds: usize,
    pub frames_per_round: usize,
    pub synaptic_gain: f64,
    pub learning_rate: f64,
    pub fast_learning_rate: f64,
    pub homeostatic_lambda: f64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            rounds: 10,
            frames_per_round: 240,
            synaptic_gain: 1.0,
            learning_rate: 0.05,
            fast_learning_rate: 0.18,
            homeostatic_lambda: 0.02,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundMetrics {
    pub round_idx: usize,
    pub damage_dealt: f64,
    pub damage_taken: f64,
    pub won: bool,
    pub timed_out: bool,
    pub stagnation_frames: u64,
    pub attack_frames: u64,
    pub whiff_frames: u64,
    pub looming_frames: u64,
    pub looming_blocked_frames: u64,
    pub cpg_triggers: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchupSummary {
    pub variant: String,
    pub opponent: String,
    pub rounds: usize,
    pub wins: usize,
    pub win_rate: f64,
    pub timeout_rate: f64,
    pub stagnation_rate: f64,
    pub whiff_ratio: f64,
    pub looming_block_rate: f64,
    pub total_damage_dealt: f64,
    pub total_damage_taken: f64,
    pub net_damage: f64,
    pub first_half_win_rate: f64,
    pub second_half_win_rate: f64,
    pub win_rate_trend: f64,
    pub first_half_net_damage: f64,
    pub second_half_net_damage: f64,
    pub net_damage_trend: f64,
    pub cpg_triggers: u64,
    pub mean_rate_hz: f64,
    pub latency_mean_ms: f64,
    pub latency_max_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub rounds_per_matchup: usize,
    pub frames_per_round: usize,
    pub summaries: Vec<MatchupSummary>,
}

impl BenchmarkReport {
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

    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "=== Phase 4 Offline Evaluation Harness ({} rounds x {} frames/round) ===\n",
            self.rounds_per_matchup, self.frames_per_round
        ));
        out.push_str(&format!(
            "{:<30} | {:<18} | {:>6} | {:>11} | {:>7} | {:>7} | {:>7} | {:>8}\n",
            "Variant", "Opponent", "Win%", "1st->2nd", "NetDmg", "TO%", "Whiff%", "ms/frame"
        ));
        out.push_str(&"-".repeat(114));
        out.push('\n');
        for s in &self.summaries {
            out.push_str(&format!(
                "{:<30} | {:<18} | {:>5.1}% | {:>4.0}%->{:<4.0}% | {:>+7.2} | {:>6.1}% | {:>6.1}% | {:>8.3}\n",
                s.variant,
                s.opponent,
                s.win_rate * 100.0,
                s.first_half_win_rate * 100.0,
                s.second_half_win_rate * 100.0,
                s.net_damage,
                s.timeout_rate * 100.0,
                s.whiff_ratio * 100.0,
                s.latency_mean_ms
            ));
        }
        out
    }
}

struct ArenaSim {
    archetype: OpponentArchetype,
    distance: f64,
    self_hp: f64,
    opp_hp: f64,
    frame: usize,
    bot_hit_cooldown: u8,
    opp_hit_cooldown: u8,
}

impl ArenaSim {
    fn new(archetype: OpponentArchetype) -> Self {
        Self {
            archetype,
            distance: 0.55,
            self_hp: 1.0,
            opp_hp: 1.0,
            frame: 0,
            bot_hit_cooldown: 0,
            opp_hit_cooldown: 0,
        }
    }

    fn current_visual(&self) -> (VisualFeatures, bool, bool) {
        let (opp_attacking, opp_recovering, opp_motion) = match self.archetype {
            OpponentArchetype::ActiveCpu => {
                let cyc = self.frame % 60;
                (
                    (20..30).contains(&cyc) && self.distance < 0.55,
                    (30..44).contains(&cyc),
                    0.55,
                )
            }
            OpponentArchetype::StandGuardDummy => (false, false, 0.08),
            OpponentArchetype::RepeatingFlowchart => {
                let cyc = self.frame % 48;
                (
                    (12..22).contains(&cyc) && self.distance < 0.60,
                    (22..38).contains(&cyc),
                    0.65,
                )
            }
        };

        let proximity = (1.0 - self.distance).clamp(0.0, 1.0);
        let looming = if opp_attacking {
            (0.65 + 0.30 * proximity).clamp(0.0, 1.0)
        } else {
            (0.10 * proximity).clamp(0.0, 0.35)
        };

        let visual = VisualFeatures {
            motion_left: 0.15 * opp_motion,
            motion_center: 0.40 * opp_motion + 0.25 * proximity,
            motion_right: 0.70 * opp_motion + 0.20 * proximity,
            looming_left: 0.1 * looming,
            looming_center: 0.6 * looming,
            looming_right: looming,
            looming_peak: looming,
            flow_x_left: 0.0,
            flow_x_right: if opp_attacking { -0.6 } else { 0.2 },
            flow_y: 0.0,
            ..VisualFeatures::default()
        };
        (visual, opp_attacking, opp_recovering)
    }

    /// Advance 1 frame given bot `MotorState`, returning `(self_hp_delta, opp_hp_delta, attacked, whiffed, blocked_looming)`.
    fn step(&mut self, motor: MotorState) -> (f64, f64, bool, bool, bool) {
        let (_, opp_attacking, opp_recovering) = self.current_visual();

        // Bot movement (facing right)
        if motor.dpad_right {
            self.distance = (self.distance - 0.018).max(0.15);
        } else if motor.dpad_left {
            self.distance = (self.distance + 0.015).min(0.95);
        }

        // Opponent spacing behavior
        match self.archetype {
            OpponentArchetype::ActiveCpu => {
                if self.frame % 60 < 20 && self.distance > 0.35 {
                    self.distance = (self.distance - 0.012).max(0.20);
                }
            }
            OpponentArchetype::StandGuardDummy => {
                // Pure stand-guard dummy gently keeps neutral distance if untouched
                if self.distance < 0.30 {
                    self.distance = (self.distance + 0.004).min(0.90);
                }
            }
            OpponentArchetype::RepeatingFlowchart => {
                if self.frame % 48 < 12 && self.distance > 0.32 {
                    self.distance = (self.distance - 0.016).max(0.20);
                }
            }
        }

        if self.bot_hit_cooldown > 0 {
            self.bot_hit_cooldown -= 1;
        }
        if self.opp_hit_cooldown > 0 {
            self.opp_hit_cooldown -= 1;
        }

        let any_atk = motor.atk1 || motor.atk2 || motor.atk3 || motor.atk4;
        let low_or_mix = motor.dpad_down && (motor.atk3 || motor.atk4);
        let in_range = self.distance <= 0.45;
        let mut opp_hp_delta = 0.0;
        let mut self_hp_delta = 0.0;
        let mut whiffed = false;

        if any_atk {
            if !in_range {
                whiffed = true;
            } else if self.bot_hit_cooldown == 0 {
                let dmg = match self.archetype {
                    OpponentArchetype::StandGuardDummy => {
                        if low_or_mix {
                            0.08
                        } else {
                            // Chip/guard pressure only when up close
                            0.025
                        }
                    }
                    OpponentArchetype::ActiveCpu | OpponentArchetype::RepeatingFlowchart => {
                        if opp_recovering {
                            0.10
                        } else {
                            0.05
                        }
                    }
                };
                self.opp_hp = (self.opp_hp - dmg).max(0.0);
                opp_hp_delta = -dmg;
                self.bot_hit_cooldown = 10;
            }
        }

        let blocking = motor.dpad_left;
        let blocked_looming = opp_attacking && blocking;
        if opp_attacking && self.distance <= 0.50 && self.opp_hit_cooldown == 0 {
            let taken = if blocking { 0.01 } else { 0.07 };
            self.self_hp = (self.self_hp - taken).max(0.0);
            self_hp_delta = -taken;
            self.opp_hit_cooldown = 14;
        }

        self.frame += 1;
        (
            self_hp_delta,
            opp_hp_delta,
            any_atk,
            whiffed,
            blocked_looming,
        )
    }

    fn is_ko(&self) -> bool {
        self.self_hp <= 0.0 || self.opp_hp <= 0.0
    }
}

fn evaluate_matchup(
    conn: &Connectome,
    variant: AgentVariant,
    opponent: OpponentArchetype,
    cfg: EvalConfig,
    prior_checkpoint: Option<&Path>,
) -> Result<MatchupSummary, Box<dyn Error>> {
    let rounds = cfg.rounds.max(2);
    let frames_per_round = cfg.frames_per_round.max(30);
    let pools = conn
        .resolve_pools()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let enable_plasticity = matches!(variant, AgentVariant::ConnectomeAdaptive);
    let mut plasticity = PlasticityEngine::from_connectome(
        conn,
        PlasticityConfig {
            learning_rate: cfg.learning_rate.max(0.0),
            fast_learning_rate: cfg.fast_learning_rate.max(0.0),
            homeostatic_lambda: cfg.homeostatic_lambda.max(0.0),
            ..PlasticityConfig::default()
        },
    );
    let mut dopamine = DopamineShaper::new(DopamineConfig {
        // Compress stagnation window slightly when running short offline eval rounds
        stagnation_window_secs: (frames_per_round as f64 * FRAME_DT * 0.4).clamp(1.5, 6.0),
        ..DopamineConfig::default()
    });

    let n_sensory = pools.sensory.len();
    let sensory_channels = pools.sensory_channels;
    let reward_idx = pools.reward;
    let mut net = LIFNetwork::new(
        conn.weights.clone(),
        pools.sensory,
        pools.motor,
        LIFParams {
            synaptic_gain: cfg.synaptic_gain.max(1e-3),
            ..LIFParams::default()
        },
    );

    if enable_plasticity {
        if let Some(p) = prior_checkpoint {
            if p.exists() {
                let _ = plasticity.load_prior_checkpoint(net.weights_mut(), p)?;
            }
        }
    }

    let mut decoder = MotorDecoder::new(MotorDecoderConfig::default());
    let mut cpg = if matches!(variant, AgentVariant::ConnectomeAdaptive) {
        Some(CpgScheduler::new(CpgBank::default_tekken_bank()))
    } else {
        None
    };

    let mut sensory_values = vec![0.0f64; n_sensory];
    let mut round_results = Vec::with_capacity(rounds);
    let mut total_frames = 0usize;
    let mut rate_sum_hz = 0.0f64;
    let mut latency_sum_ms = 0.0f64;
    let mut latency_max_ms = 0.0f64;

    for round_idx in 0..rounds {
        net.reset_state();
        decoder.reset();
        if let Some(sched) = cpg.as_mut() {
            sched.reset();
        }
        dopamine.reset_round();

        let mut arena = ArenaSim::new(opponent);
        let mut dmg_dealt = 0.0;
        let mut dmg_taken = 0.0;
        let mut attack_frames = 0u64;
        let mut whiff_frames = 0u64;
        let mut looming_frames = 0u64;
        let mut looming_blocked_frames = 0u64;
        let stag_before = dopamine.stagnation_frames();
        let cpg_before = cpg.as_ref().map_or(0, CpgScheduler::total_triggers);

        for f in 0..frames_per_round {
            let t0 = Instant::now();
            let (visual, opp_attacking, _) = arena.current_visual();
            if opp_attacking {
                looming_frames += 1;
            }

            encode_sensory_currents(
                &sensory_channels,
                &visual,
                arena.self_hp,
                arena.opp_hp,
                true,
                &mut sensory_values,
            );
            let mut ext_input = net.inject_sensory(&sensory_values);
            net.step(FRAME_DT, Some(&ext_input));

            let motor_act = net.read_motor();
            let base_motor = decoder
                .decode_step(motor_act, true, visual.looming_peak)
                .map_err(|e| -> Box<dyn Error> { e.into() })?;
            let motor_state = match cpg.as_mut() {
                Some(sched) => {
                    sched.apply_additive(base_motor, motor_act, true, visual.looming_peak)
                }
                None => base_motor,
            };

            let (self_d, opp_d, attacked, whiffed, blocked_looming) = arena.step(motor_state);
            if self_d < 0.0 {
                dmg_taken += -self_d;
            }
            if opp_d < 0.0 {
                dmg_dealt += -opp_d;
            }
            if attacked {
                attack_frames += 1;
            }
            if whiffed {
                whiff_frames += 1;
            }
            if blocked_looming {
                looming_blocked_frames += 1;
            }

            let timed_out_now = f + 1 == frames_per_round && !arena.is_ko();
            let reward = dopamine.step(self_d, opp_d, FRAME_DT, timed_out_now);
            if reward.abs() >= 0.01 && !reward_idx.is_empty() {
                net.reward_pulse(&reward_idx, reward.clamp(-2.0, 2.0), &mut ext_input);
            }
            if enable_plasticity {
                let spikes_copy = net.last_frame_spikes().to_vec();
                plasticity.update_frame(net.weights_mut(), &spikes_copy, reward, FRAME_DT);
            }

            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            latency_sum_ms += ms;
            if ms > latency_max_ms {
                latency_max_ms = ms;
            }
            rate_sum_hz += net.mean_firing_rate_hz(FRAME_DT);
            total_frames += 1;

            if arena.is_ko() {
                break;
            }
        }

        let timed_out = !arena.is_ko();
        let won = !timed_out && arena.self_hp > arena.opp_hp;
        round_results.push(RoundMetrics {
            round_idx,
            damage_dealt: dmg_dealt,
            damage_taken: dmg_taken,
            won,
            timed_out,
            stagnation_frames: dopamine.stagnation_frames().saturating_sub(stag_before),
            attack_frames,
            whiff_frames,
            looming_frames,
            looming_blocked_frames,
            cpg_triggers: cpg
                .as_ref()
                .map_or(0, CpgScheduler::total_triggers)
                .saturating_sub(cpg_before),
        });
    }

    let half = rounds / 2;
    let first_half = &round_results[..half];
    let second_half = &round_results[half..];

    let wins = round_results.iter().filter(|r| r.won).count();
    let timeouts = round_results.iter().filter(|r| r.timed_out).count();
    let total_stag: u64 = round_results.iter().map(|r| r.stagnation_frames).sum();
    let total_atk: u64 = round_results.iter().map(|r| r.attack_frames).sum();
    let total_whiff: u64 = round_results.iter().map(|r| r.whiff_frames).sum();
    let total_loom: u64 = round_results.iter().map(|r| r.looming_frames).sum();
    let total_loom_blk: u64 = round_results.iter().map(|r| r.looming_blocked_frames).sum();
    let total_cpg: u64 = round_results.iter().map(|r| r.cpg_triggers).sum();
    let total_dealt: f64 = round_results.iter().map(|r| r.damage_dealt).sum();
    let total_taken: f64 = round_results.iter().map(|r| r.damage_taken).sum();

    let h1_wr = first_half.iter().filter(|r| r.won).count() as f64 / first_half.len().max(1) as f64;
    let h2_wr =
        second_half.iter().filter(|r| r.won).count() as f64 / second_half.len().max(1) as f64;
    let h1_net: f64 = first_half
        .iter()
        .map(|r| r.damage_dealt - r.damage_taken)
        .sum();
    let h2_net: f64 = second_half
        .iter()
        .map(|r| r.damage_dealt - r.damage_taken)
        .sum();

    Ok(MatchupSummary {
        variant: variant.label().to_string(),
        opponent: opponent.label().to_string(),
        rounds,
        wins,
        win_rate: wins as f64 / rounds as f64,
        timeout_rate: timeouts as f64 / rounds as f64,
        stagnation_rate: total_stag as f64 / total_frames.max(1) as f64,
        whiff_ratio: if total_atk > 0 {
            total_whiff as f64 / total_atk as f64
        } else {
            0.0
        },
        looming_block_rate: if total_loom > 0 {
            total_loom_blk as f64 / total_loom as f64
        } else {
            0.0
        },
        total_damage_dealt: total_dealt,
        total_damage_taken: total_taken,
        net_damage: total_dealt - total_taken,
        first_half_win_rate: h1_wr,
        second_half_win_rate: h2_wr,
        win_rate_trend: h2_wr - h1_wr,
        first_half_net_damage: h1_net,
        second_half_net_damage: h2_net,
        net_damage_trend: h2_net - h1_net,
        cpg_triggers: total_cpg,
        mean_rate_hz: rate_sum_hz / total_frames.max(1) as f64,
        latency_mean_ms: latency_sum_ms / total_frames.max(1) as f64,
        latency_max_ms,
    })
}

/// Run the full Phase 4 evaluation suite comparing:
/// (a) synthetic baseline (frozen),
/// (b) target connectome (frozen), and
/// (c) target connectome + two-timescale R-STDP + anti-stall dopamine + additive CPG
/// across Active CPU, Stand-Guard Practice Dummy, and Repeating-Flowchart opponents.
pub fn run_evaluation_benchmark(
    target_connectome: &Connectome,
    cfg: EvalConfig,
    prior_checkpoint: Option<&Path>,
) -> Result<BenchmarkReport, Box<dyn Error>> {
    let synthetic = build_synthetic_connectome(2000, 40_000, 100, 8, REWARD_NEURON_COUNT, 0.3, 0)
        .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let mut summaries = Vec::new();
    for opponent in OpponentArchetype::all() {
        summaries.push(evaluate_matchup(
            &synthetic,
            AgentVariant::SyntheticFrozen,
            opponent,
            cfg,
            None,
        )?);
        summaries.push(evaluate_matchup(
            target_connectome,
            AgentVariant::ConnectomeFrozen,
            opponent,
            cfg,
            None,
        )?);
        summaries.push(evaluate_matchup(
            target_connectome,
            AgentVariant::ConnectomeAdaptive,
            opponent,
            cfg,
            prior_checkpoint,
        )?);
    }

    Ok(BenchmarkReport {
        rounds_per_matchup: cfg.rounds.max(2),
        frames_per_round: cfg.frames_per_round.max(30),
        summaries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eval_benchmark_runs_all_variants_and_opponents() {
        let conn = build_synthetic_connectome(300, 3_000, 40, 8, 5, 0.3, 7).unwrap();
        let report = run_evaluation_benchmark(
            &conn,
            EvalConfig {
                rounds: 4,
                frames_per_round: 60,
                ..EvalConfig::default()
            },
            None,
        )
        .unwrap();

        assert_eq!(report.summaries.len(), 9);
        for s in &report.summaries {
            assert_eq!(s.rounds, 4);
            assert!(s.win_rate.is_finite() && (0.0..=1.0).contains(&s.win_rate));
            assert!(s.whiff_ratio.is_finite() && (0.0..=1.0).contains(&s.whiff_ratio));
            assert!(s.timeout_rate.is_finite() && (0.0..=1.0).contains(&s.timeout_rate));
            assert!(s.latency_mean_ms >= 0.0);
        }
        let table = report.format_table();
        assert!(table.contains("StandGuardDummy"));
        assert!(table.contains("RepeatingFlowchart"));
        assert!(table.contains("1st->2nd"));
    }
}
