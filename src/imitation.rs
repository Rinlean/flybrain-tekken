use std::error::Error;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::connectome::{encode_sensory_currents, Connectome};
use crate::control::MotorState;
use crate::engine::FRAME_DT;
use crate::plasticity::{PlasticityConfig, PlasticityEngine};
use crate::sim::{LIFNetwork, LIFParams};
use crate::vision::VisualFeatures;

/// Compact serializable summary of retinotopic optic-flow and looming features
/// sufficient to reconstruct sensory neuron drive during offline `--imitate`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RecordedVisual {
    pub motion_left: f64,
    pub motion_center: f64,
    pub motion_right: f64,
    pub looming_left: f64,
    pub looming_center: f64,
    pub looming_right: f64,
    pub looming_peak: f64,
    pub flow_x_left: f64,
    pub flow_x_right: f64,
    pub flow_y: f64,
}

impl From<&VisualFeatures> for RecordedVisual {
    fn from(v: &VisualFeatures) -> Self {
        Self {
            motion_left: v.motion_left,
            motion_center: v.motion_center,
            motion_right: v.motion_right,
            looming_left: v.looming_left,
            looming_center: v.looming_center,
            looming_right: v.looming_right,
            looming_peak: v.looming_peak,
            flow_x_left: v.flow_x_left,
            flow_x_right: v.flow_x_right,
            flow_y: v.flow_y,
        }
    }
}

impl RecordedVisual {
    pub fn to_visual_features(self) -> VisualFeatures {
        VisualFeatures {
            motion_left: self.motion_left,
            motion_center: self.motion_center,
            motion_right: self.motion_right,
            looming_left: self.looming_left,
            looming_center: self.looming_center,
            looming_right: self.looming_right,
            looming_peak: self.looming_peak,
            flow_x_left: self.flow_x_left,
            flow_x_right: self.flow_x_right,
            flow_y: self.flow_y,
            ..VisualFeatures::default()
        }
    }
}

/// One 60 Hz frame captured during `--record` for offline imitation or CPG motif extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedFrame {
    pub step: usize,
    pub facing_right: bool,
    pub self_hp: f64,
    pub opp_hp: f64,
    pub visual: RecordedVisual,
    pub motor: MotorState,
    #[serde(default)]
    pub frame_advantage: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingFile {
    pub version: u32,
    pub side: String,
    pub frames: Vec<RecordedFrame>,
}

impl RecordingFile {
    pub fn new(side: impl Into<String>) -> Self {
        Self {
            version: 1,
            side: side.into(),
            frames: Vec::new(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let raw = fs::read_to_string(path)?;
        let rec: Self = serde_json::from_str(&raw)?;
        if rec.version != 1 {
            return Err(format!("Unsupported recording version {}", rec.version).into());
        }
        Ok(rec)
    }
}

/// Convert a digital `MotorState` into 8 egocentric binary channel flags:
/// `[approach, retreat, up, down, atk1, atk2, atk3, atk4]`.
pub fn motor_state_to_egocentric_channels(motor: MotorState, facing_right: bool) -> [bool; 8] {
    let (approach, retreat) = if facing_right {
        (motor.dpad_right, motor.dpad_left)
    } else {
        (motor.dpad_left, motor.dpad_right)
    };
    [
        approach,
        retreat,
        motor.dpad_up,
        motor.dpad_down,
        motor.atk1,
        motor.atk2,
        motor.atk3,
        motor.atk4,
    ]
}

/// Poll keyboard inputs on Windows during live `--record` so human gameplay can be recorded
/// alongside screen state (WASD/Arrows for movement, U/I/J/K or Numpad 4/5/1/2 for 1/2/3/4).
/// Returns `None` if no human key is currently pressed (or on non-Windows platforms).
#[cfg(windows)]
pub fn poll_human_keyboard_motor_state() -> Option<MotorState> {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    let down = |vk: i32| unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 };

    let state = MotorState {
        dpad_left: down(0x41) || down(0x25),  // A or Left Arrow
        dpad_right: down(0x44) || down(0x27), // D or Right Arrow
        dpad_up: down(0x57) || down(0x26),    // W or Up Arrow
        dpad_down: down(0x53) || down(0x28),  // S or Down Arrow
        atk1: down(0x55) || down(0x64),       // U or Numpad 4
        atk2: down(0x49) || down(0x65),       // I or Numpad 5
        atk3: down(0x4A) || down(0x61),       // J or Numpad 1
        atk4: down(0x4B) || down(0x62),       // K or Numpad 2
    };
    if state != MotorState::default() {
        Some(state)
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn poll_human_keyboard_motor_state() -> Option<MotorState> {
    None
}

#[derive(Debug, Clone, Copy)]
pub struct ImitationConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub synaptic_gain: f64,
    pub homeostatic_lambda: f64,
}

impl Default for ImitationConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            learning_rate: 0.04,
            synaptic_gain: 1.0,
            homeostatic_lambda: 0.02,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImitationReport {
    pub frames_processed: usize,
    pub epochs: usize,
    pub plastic_label: String,
    pub plastic_synapses: usize,
    pub mean_abs_weight_delta: f64,
    pub initial_action_agreement: f64,
    pub final_action_agreement: f64,
}

/// Build a mapping from each plastic post-synaptic neuron to a weighted 8-channel motor
/// projection so supervised motor errors route cleanly to either `MOTOR` or `MBON` neurons.
fn build_post_to_channel_map(
    conn: &Connectome,
    motor_idx: &[usize],
    plastic_posts: &[usize],
) -> Vec<(usize, [f64; 8])> {
    let n = conn.n_neurons();
    let mut motor_slot = vec![None; n];
    for (slot, &m) in motor_idx.iter().take(8).enumerate() {
        if m < n {
            motor_slot[m] = Some(slot);
        }
    }

    let mut unique_posts = plastic_posts.to_vec();
    unique_posts.sort_unstable();
    unique_posts.dedup();

    let mut result = Vec::with_capacity(unique_posts.len());
    for (rank, &post) in unique_posts.iter().enumerate() {
        let mut proj = [0.0f64; 8];
        if let Some(slot) = motor_slot.get(post).copied().flatten() {
            proj[slot] = 1.0;
        } else if post < n {
            // Check 1-hop outgoing edges from this MBON toward motor neurons
            let start = conn.weights.indptr[post];
            let end = conn.weights.indptr[post + 1];
            let mut sum_abs = 0.0;
            for pos in start..end {
                let dst = conn.weights.indices[pos];
                if let Some(slot) = motor_slot.get(dst).copied().flatten() {
                    let w = conn.weights.weights[pos];
                    proj[slot] += w;
                    sum_abs += w.abs();
                }
            }
            if sum_abs > 1e-9 {
                for v in &mut proj {
                    *v /= sum_abs;
                }
            } else {
                // Multi-hop MBONs without direct 1-hop DN edge get a deterministic slot assignment
                proj[rank % 8] = 1.0;
            }
        }
        result.push((post, proj));
    }
    result
}

/// Offline biological imitation trainer (`--imitate`): replays recorded `(visual, HP, motor)`
/// trajectories through the connectome, biases plastic `KC -> MBON` (or `INTER -> MOTOR`)
/// synapses via Dale's-law-preserving supervised Hebbian updates, commits the resulting
/// weights as `w_prior`, and writes a v2 checkpoint ready for subsequent `--train` sparring.
pub fn train_imitation_prior(
    conn: &Connectome,
    recording: &RecordingFile,
    cfg: ImitationConfig,
    checkpoint_out: &Path,
) -> Result<ImitationReport, Box<dyn Error>> {
    if recording.frames.is_empty() {
        return Err("Recording contains zero frames; cannot run --imitate".into());
    }
    let epochs = cfg.epochs.max(1);
    let pools = conn
        .resolve_pools()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let mut plasticity = PlasticityEngine::from_connectome(
        conn,
        PlasticityConfig {
            learning_rate: cfg.learning_rate.max(0.0),
            homeostatic_lambda: cfg.homeostatic_lambda.max(0.0),
            ..PlasticityConfig::default()
        },
    );
    let plastic_posts: Vec<usize> = plasticity
        .plastic_synapses()
        .into_iter()
        .map(|s| s.post)
        .collect();
    let post_map = build_post_to_channel_map(conn, &pools.motor, &plastic_posts);

    let lif_params = LIFParams {
        synaptic_gain: cfg.synaptic_gain.max(1e-3),
        ..LIFParams::default()
    };
    let n_neurons = conn.n_neurons();
    let n_sensory = pools.sensory.len();
    let sensory_channels = pools.sensory_channels;
    let mut net = LIFNetwork::new(conn.weights.clone(), pools.sensory, pools.motor, lif_params);

    let mut sensory_values = vec![0.0f64; n_sensory];
    let mut post_teaching = vec![0.0f64; n_neurons];
    let mut initial_agreement = 0.0;
    let mut final_agreement = 0.0;

    for epoch in 0..epochs {
        net.reset_state();
        let mut matched_bits = 0usize;
        let mut total_bits = 0usize;

        for frame in &recording.frames {
            let visual = frame.visual.to_visual_features();
            encode_sensory_currents(
                &sensory_channels,
                &visual,
                frame.self_hp,
                frame.opp_hp,
                frame.facing_right,
                &mut sensory_values,
            );
            let ext_input = net.inject_sensory(&sensory_values);
            net.step(FRAME_DT, Some(&ext_input));

            let target = motor_state_to_egocentric_channels(frame.motor, frame.facing_right);
            let motor_act = net.read_motor();
            let mut channel_err = [0.0f64; 8];
            for c in 0..8 {
                let actual = motor_act.get(c).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let pred_on = actual >= 0.40;
                if pred_on == target[c] {
                    matched_bits += 1;
                }
                total_bits += 1;
                let tgt_val = if target[c] { 1.0 } else { -0.25 };
                channel_err[c] = tgt_val - actual;
            }

            post_teaching.fill(0.0);
            for &(post, ref proj) in &post_map {
                let mut drive = 0.0;
                for c in 0..8 {
                    drive += proj[c] * channel_err[c];
                }
                post_teaching[post] = drive;
            }

            let spikes_copy = net.last_frame_spikes().to_vec();
            plasticity.apply_supervised_hebbian_step(
                net.weights_mut(),
                &spikes_copy,
                &post_teaching,
                cfg.learning_rate,
            );
        }

        let agreement = if total_bits > 0 {
            matched_bits as f64 / total_bits as f64
        } else {
            0.0
        };
        if epoch == 0 {
            initial_agreement = agreement;
        }
        final_agreement = agreement;
    }

    plasticity.commit_current_weights_as_prior(net.weights());
    plasticity.save_checkpoint(net.weights(), checkpoint_out)?;

    let stats = plasticity.stats();
    Ok(ImitationReport {
        frames_processed: recording.frames.len() * epochs,
        epochs,
        plastic_label: plasticity.label().to_string(),
        plastic_synapses: stats.plastic_synapses,
        mean_abs_weight_delta: stats.mean_abs_delta,
        initial_action_agreement: initial_agreement,
        final_action_agreement: final_agreement,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connectome::build_synthetic_connectome;

    #[test]
    fn test_recording_roundtrip_and_offline_imitation_sets_prior() {
        let dir =
            std::env::temp_dir().join(format!("flybrain_tekken_imitate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let rec_path = dir.join("demo_rec.json");
        let ckpt_path = dir.join("imitated_prior.json");

        let mut rec = RecordingFile::new("P1");
        for step in 0..40 {
            let looming = if step % 10 < 5 { 0.8 } else { 0.1 };
            let motor = if looming > 0.5 {
                MotorState {
                    dpad_left: true, // retreat / block
                    ..MotorState::default()
                }
            } else {
                MotorState {
                    dpad_right: true, // approach
                    atk1: step % 4 == 0,
                    ..MotorState::default()
                }
            };
            rec.frames.push(RecordedFrame {
                step,
                facing_right: true,
                self_hp: 0.9,
                opp_hp: 0.85,
                visual: RecordedVisual {
                    motion_right: 0.7,
                    looming_right: looming,
                    looming_peak: looming,
                    flow_x_right: 0.4,
                    ..RecordedVisual::default()
                },
                motor,
                frame_advantage: None,
            });
        }
        rec.save(&rec_path).unwrap();
        let loaded = RecordingFile::load(&rec_path).unwrap();
        assert_eq!(loaded.frames.len(), 40);

        let conn = build_synthetic_connectome(300, 3_000, 40, 8, 5, 0.3, 42).unwrap();
        let report = train_imitation_prior(
            &conn,
            &loaded,
            ImitationConfig {
                epochs: 2,
                learning_rate: 0.05,
                synaptic_gain: 1.0,
                homeostatic_lambda: 0.02,
            },
            &ckpt_path,
        )
        .unwrap();

        assert_eq!(report.frames_processed, 80);
        assert!(report.plastic_synapses > 0);
        assert!(ckpt_path.exists());

        // Verify the saved v2 checkpoint loads cleanly as both weights and w_prior
        let mut fresh_weights = conn.weights.clone();
        let mut engine = PlasticityEngine::from_connectome(&conn, PlasticityConfig::default());
        let applied = engine
            .load_checkpoint(&mut fresh_weights, &ckpt_path)
            .unwrap();
        assert_eq!(applied, report.plastic_synapses);
        // Since slow_weight == prior_weight right after --imitate, prior delta starts at 0
        assert!(engine.stats().mean_abs_prior_delta < 1e-9);

        let _ = fs::remove_dir_all(&dir);
    }
}
