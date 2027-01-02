use std::collections::VecDeque;
use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::capture::{
    create_capture, enable_dpi_awareness, CaptureBackend, CapturedFrames, FrameCapture,
    RegionsConfig,
};
use crate::connectome::{
    build_synthetic_connectome, encode_sensory_currents, load_from_csv, Connectome, NormalizeMode,
};
use crate::control::{
    apply_matchup_defense_reflex, is_kill_switch_pressed, is_tekken_focused, MotorState,
    TekkenController, VK_F10, VK_F12,
};
use crate::cpg::{CpgBank, CpgScheduler};
use crate::imitation::{
    poll_human_keyboard_motor_state, RecordedFrame, RecordedVisual, RecordingFile,
};
use crate::plasticity::{
    DopamineConfig, DopamineShaper, PlasticityConfig, PlasticityEngine, PlasticityStats,
};
use crate::pose::{
    detect_block_spark, extract_heuristic_poses, MatchupSignals, TemporalMoveClassifier,
};
use crate::sim::{HomeostaticGainController, LIFNetwork, LIFParams};
use crate::state_bridge::{
    encode_bridge_sensory_currents, packet_to_visual_and_matchup, BiologicalReactionBuffer,
    UdpStateBridge, DEFAULT_REACTION_DELAY_FRAMES,
};
use crate::vision::{
    health_fraction, Anchor, FlyVisionEncoder, Frame, HealthTracker, VisualFeatures,
};

pub const TARGET_HZ: f64 = 60.0;
pub const FRAME_DT: f64 = 1.0 / TARGET_HZ;
pub const REWARD_NEURON_COUNT: usize = 10;
pub const RASTER_NEURONS: usize = 64;
pub const RASTER_HISTORY: usize = 120;
pub const TRACE_HISTORY: usize = 180;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Bot controls Player 1 (left health bar, facing right).
    P1,
    /// Bot controls Player 2 (right health bar, facing left).
    P2,
}

impl Side {
    pub fn facing_right(self) -> bool {
        matches!(self, Side::P1)
    }

    pub fn label(self) -> &'static str {
        match self {
            Side::P1 => "P1",
            Side::P2 => "P2",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectomeSource {
    Synthetic,
    Csv { neurons: PathBuf, synapses: PathBuf },
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub headless: bool,
    pub side: Side,
    pub no_focus_guard: bool,
    pub config_path: PathBuf,
    pub capture_backend: CaptureBackend,
    pub connectome: ConnectomeSource,
    pub synaptic_gain: f64,
    pub train_rstdp: bool,
    pub learning_rate: f64,
    pub fast_learning_rate: f64,
    pub homeostatic_lambda: f64,
    pub checkpoint_path: Option<PathBuf>,
    pub prior_checkpoint_path: Option<PathBuf>,
    pub record_path: Option<PathBuf>,
    pub cpg_bank_path: Option<PathBuf>,
    pub cpg_bank_override: Option<CpgBank>,
    pub enable_default_cpg: bool,
    pub enable_pose_defense: bool,
    pub auto_homeostasis: bool,
    pub bridge_addr: Option<String>,
    pub reaction_delay_frames: usize,
    pub round_timeout_secs: Option<f64>,
    pub max_steps: Option<usize>,
    /// Pace headless loops to real-time 60 Hz (true for live GUI preview, false for CLI benchmarks).
    pub pace_headless: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            headless: true,
            side: Side::P1,
            no_focus_guard: false,
            config_path: PathBuf::from("configs/regions.json"),
            capture_backend: CaptureBackend::Auto,
            connectome: ConnectomeSource::Synthetic,
            synaptic_gain: 1.0,
            train_rstdp: false,
            learning_rate: 0.05,
            fast_learning_rate: 0.15,
            homeostatic_lambda: 0.02,
            checkpoint_path: None,
            prior_checkpoint_path: None,
            record_path: None,
            cpg_bank_path: None,
            cpg_bank_override: None,
            enable_default_cpg: false,
            enable_pose_defense: false,
            auto_homeostasis: false,
            bridge_addr: None,
            reaction_delay_frames: DEFAULT_REACTION_DELAY_FRAMES,
            round_timeout_secs: None,
            max_steps: None,
            pace_headless: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RasterLayer {
    Sensory,
    Central,
    MushroomBody,
    Motor,
}

#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    pub running: bool,
    pub paused_focus: bool,
    pub stopped_by_f12: bool,
    pub status_line: String,
    pub last_error: Option<String>,
    pub connectome_summary: String,
    pub backend_name: String,
    pub plasticity_label: String,
    pub step_idx: usize,
    pub inst_rate_hz: f64,
    pub mean_rate_hz: f64,
    pub last_spike_count: usize,
    pub total_spikes: usize,
    pub latency_ms: f64,
    pub latency_mean_ms: f64,
    pub latency_max_ms: f64,
    pub self_hp: f64,
    pub opp_hp: f64,
    pub damage_dealt: f64,
    pub damage_taken: f64,
    pub lc_activity: f64,
    pub cx_activity: f64,
    pub mb_activity: f64,
    pub dn_activity: f64,
    pub motor_activity: [f64; 8],
    pub motor_labels: [String; 8],
    pub motor_state: MotorState,
    pub matchup: MatchupSignals,
    pub visual: VisualFeatures,
    pub peak_looming: f64,
    pub plasticity: PlasticityStats,
    pub learning_enabled: bool,
    pub effective_synaptic_gain: f64,
    pub active_cpg_motif: Option<String>,
    pub bridge_connected: bool,
    pub bridge_packets: u64,
    pub raster_layers: [RasterLayer; RASTER_NEURONS],
    pub raster_frames: VecDeque<[bool; RASTER_NEURONS]>,
    pub self_hp_trace: VecDeque<f32>,
    pub opp_hp_trace: VecDeque<f32>,
    pub looming_trace: VecDeque<f32>,
    pub rate_trace: VecDeque<f32>,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            running: false,
            paused_focus: false,
            stopped_by_f12: false,
            status_line: "Idle — ready to start.".to_string(),
            last_error: None,
            connectome_summary: "Not loaded".to_string(),
            backend_name: "None".to_string(),
            plasticity_label: "None".to_string(),
            step_idx: 0,
            inst_rate_hz: 0.0,
            mean_rate_hz: 0.0,
            last_spike_count: 0,
            total_spikes: 0,
            latency_ms: 0.0,
            latency_mean_ms: 0.0,
            latency_max_ms: 0.0,
            self_hp: 1.0,
            opp_hp: 1.0,
            damage_dealt: 0.0,
            damage_taken: 0.0,
            lc_activity: 0.0,
            cx_activity: 0.0,
            mb_activity: 0.0,
            dn_activity: 0.0,
            motor_activity: [0.0; 8],
            motor_labels: [
                "Approach".to_string(),
                "Retreat".to_string(),
                "Up / SS".to_string(),
                "Down / Cr".to_string(),
                "Atk 1".to_string(),
                "Atk 2".to_string(),
                "Atk 3".to_string(),
                "Atk 4".to_string(),
            ],
            motor_state: MotorState::default(),
            matchup: MatchupSignals::default(),
            visual: VisualFeatures::default(),
            peak_looming: 0.0,
            plasticity: PlasticityStats::default(),
            learning_enabled: false,
            effective_synaptic_gain: 1.0,
            active_cpg_motif: None,
            bridge_connected: false,
            bridge_packets: 0,
            raster_layers: [RasterLayer::Central; RASTER_NEURONS],
            raster_frames: VecDeque::with_capacity(RASTER_HISTORY),
            self_hp_trace: VecDeque::with_capacity(TRACE_HISTORY),
            opp_hp_trace: VecDeque::with_capacity(TRACE_HISTORY),
            looming_trace: VecDeque::with_capacity(TRACE_HISTORY),
            rate_trace: VecDeque::with_capacity(TRACE_HISTORY),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LiveControlUpdates {
    pub synaptic_gain: f64,
    pub auto_homeostasis: bool,
    pub learning_enabled: bool,
    pub learning_rate: f64,
    pub side: Side,
    pub save_checkpoint_request: Option<PathBuf>,
    pub start_pulse_request: bool,
}

/// Extract `(bot_health_fraction, opponent_health_fraction)` without requiring
/// `configs/regions.json` to be swapped between P1 and P2.
pub fn extract_health_fractions(frames: &CapturedFrames, side: Side) -> (f64, f64) {
    let left_frac = health_fraction(&frames.player_health, Anchor::Left, 0.3, 2);
    let right_frac = health_fraction(&frames.opponent_health, Anchor::Right, 0.3, 2);
    match side {
        Side::P1 => (left_frac, right_frac),
        Side::P2 => (right_frac, left_frac),
    }
}

/// Generate deterministic synthetic frames exercising HP damage, lateral translation,
/// and periodic radial looming expansion for headless runs and GUI previews.
pub fn synthetic_frames(step_idx: usize) -> CapturedFrames {
    let cycle = step_idx % 180;
    let p_cols = if cycle < 40 {
        100
    } else if cycle < 130 {
        75
    } else {
        95
    };
    let o_cols = if cycle < 80 {
        100
    } else if cycle < 150 {
        60
    } else {
        90
    };

    let mut p_bgra = vec![0u8; 100 * 10 * 4];
    for y in 0..10 {
        for x in 0..p_cols {
            p_bgra[(y * 100 + x) * 4 + 1] = 255;
        }
    }

    let mut o_bgra = vec![0u8; 100 * 10 * 4];
    for y in 0..10 {
        for x in (100 - o_cols)..100 {
            o_bgra[(y * 100 + x) * 4 + 1] = 255;
        }
    }

    let mut play_bgra = vec![0u8; 128 * 64 * 4];
    let phase = step_idx % 20;
    let x1 = 16 + phase * 2;
    let expand = if phase < 10 { phase } else { 19 - phase };
    let cx2 = 96usize;
    let cy2 = 32usize;
    let half_w = 6 + expand;
    let half_h = 8 + expand;

    for y in 16..48 {
        for x in x1..(x1 + 16).min(128) {
            let off = (y * 128 + x) * 4;
            play_bgra[off] = 220;
            play_bgra[off + 1] = 220;
            play_bgra[off + 2] = 220;
        }
    }
    for y in cy2.saturating_sub(half_h)..(cy2 + half_h).min(64) {
        for x in cx2.saturating_sub(half_w)..(cx2 + half_w).min(128) {
            let off = (y * 128 + x) * 4;
            play_bgra[off] = 255;
            play_bgra[off + 1] = 255;
            play_bgra[off + 2] = 255;
        }
    }

    CapturedFrames {
        player_health: Frame::new(100, 10, p_bgra),
        opponent_health: Frame::new(100, 10, o_bgra),
        play_area: Frame::new(128, 64, play_bgra),
    }
}

pub fn load_connectome_from_source(
    source: &ConnectomeSource,
) -> Result<Connectome, Box<dyn Error>> {
    match source {
        ConnectomeSource::Csv { neurons, synapses } => {
            load_from_csv(neurons, synapses, None, NormalizeMode::Log1pRow)
        }
        ConnectomeSource::Synthetic => {
            build_synthetic_connectome(2000, 40_000, 100, 8, REWARD_NEURON_COUNT, 0.3, 0)
                .map_err(|e| -> Box<dyn Error> { e.into() })
        }
    }
}

struct PathwayIndices {
    lc: Vec<usize>,
    cx: Vec<usize>,
    mb: Vec<usize>,
    dn: Vec<usize>,
    raster_indices: [usize; RASTER_NEURONS],
    raster_layers: [RasterLayer; RASTER_NEURONS],
}

impl PathwayIndices {
    fn from_connectome(conn: &Connectome, sensory: &[usize], motor: &[usize]) -> Self {
        let lc = sensory.to_vec();
        let mut cx = conn.indices_for_types(
            &[
                "EPG", "PEN", "PEG", "PFL", "PFN", "Delta7", "hDelta", "vDelta", "FB", "EB",
            ],
            None,
        );
        if cx.is_empty() {
            cx = conn.indices_for_type_prefix("INTER");
        }
        let mut mb = conn.indices_for_types(&["KC", "MBON", "PAM", "PPL"], None);
        if mb.is_empty() {
            mb = conn.indices_for_type_prefix("REWARD");
        }
        let mut dn = conn.indices_for_types(&["DN", "MDN"], None);
        if dn.is_empty() {
            dn = motor.to_vec();
        }

        // Sample 64 representative neurons across LC (20), CX (16), MB (16), Motor/DN (12)
        let mut raster_indices = [0usize; RASTER_NEURONS];
        let mut raster_layers = [RasterLayer::Central; RASTER_NEURONS];
        let mut cursor = 0usize;
        let n_total = conn.n_neurons().max(1);

        let fill_band = |cursor: &mut usize,
                         raster_indices: &mut [usize; RASTER_NEURONS],
                         raster_layers: &mut [RasterLayer; RASTER_NEURONS],
                         pool: &[usize],
                         count: usize,
                         layer: RasterLayer| {
            for k in 0..count {
                if *cursor >= RASTER_NEURONS {
                    break;
                }
                let idx = if pool.is_empty() {
                    *cursor % n_total
                } else {
                    pool[(k * pool.len()) / count.max(1)]
                };
                raster_indices[*cursor] = idx;
                raster_layers[*cursor] = layer;
                *cursor += 1;
            }
        };

        fill_band(
            &mut cursor,
            &mut raster_indices,
            &mut raster_layers,
            &lc,
            20,
            RasterLayer::Sensory,
        );
        fill_band(
            &mut cursor,
            &mut raster_indices,
            &mut raster_layers,
            &cx,
            16,
            RasterLayer::Central,
        );
        fill_band(
            &mut cursor,
            &mut raster_indices,
            &mut raster_layers,
            &mb,
            16,
            RasterLayer::MushroomBody,
        );
        // Always include the 8 primary motor channels first in the DN raster band
        for &m_idx in motor.iter().take(8) {
            if cursor < RASTER_NEURONS {
                raster_indices[cursor] = m_idx;
                raster_layers[cursor] = RasterLayer::Motor;
                cursor += 1;
            }
        }
        let rem = RASTER_NEURONS.saturating_sub(cursor);
        fill_band(
            &mut cursor,
            &mut raster_indices,
            &mut raster_layers,
            &dn,
            rem,
            RasterLayer::Motor,
        );

        Self {
            lc,
            cx,
            mb,
            dn,
            raster_indices,
            raster_layers,
        }
    }

    fn active_fraction(pool: &[usize], spikes: &[bool]) -> f64 {
        if pool.is_empty() {
            return 0.0;
        }
        let hits = pool
            .iter()
            .filter(|&&i| i < spikes.len() && spikes[i])
            .count();
        hits as f64 / pool.len() as f64
    }
}

fn push_bounded<T>(buf: &mut VecDeque<T>, item: T, cap: usize) {
    if buf.len() >= cap {
        buf.pop_front();
    }
    buf.push_back(item);
}

/// Run the closed-loop simulation synchronously on the current thread (used by both CLI and
/// background UI worker threads).
pub fn run_engine_loop(
    config: EngineConfig,
    stop_flag: Arc<AtomicBool>,
    live_controls: Arc<Mutex<LiveControlUpdates>>,
    telemetry: Arc<Mutex<TelemetrySnapshot>>,
) -> Result<TelemetrySnapshot, Box<dyn Error>> {
    if !config.synaptic_gain.is_finite() || config.synaptic_gain <= 0.0 {
        return Err(format!(
            "synaptic_gain must be finite and > 0.0, got {}",
            config.synaptic_gain
        )
        .into());
    }

    let conn = load_connectome_from_source(&config.connectome)?;
    let n_neurons = conn.n_neurons();
    let total_nnz = conn.weights.nnz();
    let pools = conn
        .resolve_pools()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    let pathways = PathwayIndices::from_connectome(&conn, &pools.sensory, &pools.motor);

    let mut plasticity = PlasticityEngine::from_connectome(
        &conn,
        PlasticityConfig {
            learning_rate: config.learning_rate.max(0.0),
            fast_learning_rate: config.fast_learning_rate.max(0.0),
            homeostatic_lambda: config.homeostatic_lambda.max(0.0),
            ..PlasticityConfig::default()
        },
    );
    let mut dopamine = DopamineShaper::new(DopamineConfig::default());

    let lif_params = LIFParams {
        synaptic_gain: config.synaptic_gain,
        ..LIFParams::default()
    };
    let sensory_idx = pools.sensory;
    let sensory_channels = pools.sensory_channels;
    let motor_idx = pools.motor;
    let reward_idx = pools.reward;
    let n_sensory = sensory_idx.len();

    let mut net = LIFNetwork::new(conn.weights, sensory_idx, motor_idx, lif_params);

    if let Some(prior_path) = config.prior_checkpoint_path.as_ref() {
        if prior_path.exists() {
            let _ = plasticity.load_prior_checkpoint(net.weights_mut(), prior_path)?;
        }
    }
    if let Some(ckpt_path) = config.checkpoint_path.as_ref() {
        if ckpt_path.exists() {
            let _ = plasticity.load_checkpoint(net.weights_mut(), ckpt_path)?;
        }
    }

    let mut capture: Option<Box<dyn FrameCapture>> = if config.headless {
        None
    } else {
        enable_dpi_awareness();
        let cfg = RegionsConfig::from_file(&config.config_path)?;
        Some(create_capture(cfg, config.capture_backend)?)
    };
    let backend_name = capture
        .as_ref()
        .map(|c| c.backend_name())
        .unwrap_or("Headless Synthetic")
        .to_string();

    let mut controller = TekkenController::new(0.4, config.headless)?;
    let mut cpg_scheduler = if let Some(bank) = config.cpg_bank_override.clone() {
        Some(CpgScheduler::new(bank))
    } else if let Some(bank_path) = config.cpg_bank_path.as_ref() {
        Some(CpgScheduler::new(CpgBank::load(bank_path)?))
    } else if config.enable_default_cpg {
        Some(CpgScheduler::new(CpgBank::default_tekken_bank()))
    } else {
        None
    };
    let mut udp_bridge = match config.bridge_addr.as_deref() {
        Some(addr) if !addr.trim().is_empty() => Some(UdpStateBridge::bind(addr)?),
        _ => None,
    };
    let mut reaction_buf = BiologicalReactionBuffer::new(config.reaction_delay_frames);
    let mut homeostasis = HomeostaticGainController::default();
    let mut vision_encoder = FlyVisionEncoder::default();
    let mut pose_classifier = TemporalMoveClassifier::new(16);
    let mut player_hp = HealthTracker::new(0.5);
    let mut opp_hp = HealthTracker::new(0.5);

    {
        let mut snap = telemetry.lock().unwrap_or_else(|e| e.into_inner());
        *snap = TelemetrySnapshot::default();
        snap.running = true;
        snap.status_line = if config.headless {
            format!("Running Headless ({})", config.side.label())
        } else {
            format!("Running Live ({}) — press F12 to stop", config.side.label())
        };
        snap.connectome_summary = format!("{n_neurons} neurons, {total_nnz} synapses");
        snap.backend_name = backend_name.clone();
        snap.plasticity_label = format!(
            "{} ({} synapses)",
            plasticity.label(),
            plasticity.plastic_synapse_count()
        );
        snap.learning_enabled = config.train_rstdp;
        snap.plasticity = plasticity.stats();
        snap.raster_layers = pathways.raster_layers;
        for (i, lbl) in pools.motor_labels.iter().take(8).enumerate() {
            snap.motor_labels[i] = lbl.clone();
        }
    }

    let mut step_idx = 0usize;
    let mut total_spikes = 0usize;
    let mut rate_sum_hz = 0.0f64;
    let mut latency_sum_ms = 0.0f64;
    let mut latency_max_ms = 0.0f64;
    let mut peak_looming_seen = 0.0f64;
    let mut damage_dealt = 0.0f64;
    let mut damage_taken = 0.0f64;
    let mut was_focused = true;
    let mut stopped_by_f12 = false;
    let mut pending_start_pulse = false;
    let mut start_pulse_frames_left = 0u8;
    let mut prev_f10 = false;
    let mut sensory_values = vec![0.0f64; n_sensory];
    let mut round_elapsed_secs = 0.0f64;
    let mut recording = config
        .record_path
        .as_ref()
        .map(|_| RecordingFile::new(config.side.label()));

    while !stop_flag.load(Ordering::SeqCst) && config.max_steps.is_none_or(|limit| step_idx < limit)
    {
        // Pull live parameter updates (synaptic gain, homeostasis, R-STDP toggle, side, checkpoint save, Start bind)
        let (cur_side, cur_learning, cur_auto_homeostasis) = {
            let mut ctrl = live_controls.lock().unwrap_or_else(|e| e.into_inner());
            if !ctrl.auto_homeostasis && ctrl.synaptic_gain.is_finite() && ctrl.synaptic_gain > 0.0
            {
                net.params_mut().synaptic_gain = ctrl.synaptic_gain;
            }
            plasticity.set_learning_rate(ctrl.learning_rate);
            if let Some(save_path) = ctrl.save_checkpoint_request.take() {
                let _ = plasticity.save_checkpoint(net.weights(), &save_path);
            }
            if ctrl.start_pulse_request {
                ctrl.start_pulse_request = false;
                pending_start_pulse = true;
            }
            (ctrl.side, ctrl.learning_enabled, ctrl.auto_homeostasis)
        };

        if !config.headless {
            if is_kill_switch_pressed(VK_F12) {
                stopped_by_f12 = true;
                break;
            }
            let f10_now = is_kill_switch_pressed(VK_F10);
            if f10_now && !prev_f10 {
                pending_start_pulse = true;
            }
            prev_f10 = f10_now;

            if !config.no_focus_guard && !is_tekken_focused("TEKKEN 8") {
                if was_focused {
                    controller.release_all();
                    vision_encoder.reset();
                    was_focused = false;
                }
                {
                    let mut snap = telemetry.lock().unwrap_or_else(|e| e.into_inner());
                    snap.paused_focus = true;
                    snap.motor_state = MotorState::default();
                    snap.status_line = if pending_start_pulse {
                        "Start armed — click TEKKEN 8 to bind controller...".to_string()
                    } else {
                        "Paused — waiting for TEKKEN 8 focus...".to_string()
                    };
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            was_focused = true;
            if pending_start_pulse {
                pending_start_pulse = false;
                start_pulse_frames_left = 10;
            }
        }

        let t0 = Instant::now();

        let bridge_pkt = udp_bridge
            .as_mut()
            .and_then(|b| b.poll_latest())
            .map(|raw_pkt| reaction_buf.push_and_sample(raw_pkt));
        let bridge_connected = bridge_pkt.is_some();
        let bridge_packets = udp_bridge
            .as_ref()
            .map(|b| b.packets_received())
            .unwrap_or(0);

        let (frames_opt, p_frac, o_frac, visual, bridge_matchup, effective_facing_right) =
            if let Some(pkt) = bridge_pkt {
                let (vis, sig) = packet_to_visual_and_matchup(&pkt);
                encode_bridge_sensory_currents(&sensory_channels, &pkt, &mut sensory_values);
                (
                    None,
                    pkt.self_hp.clamp(0.0, 1.0),
                    pkt.opp_hp.clamp(0.0, 1.0),
                    vis,
                    Some(sig),
                    pkt.facing_right,
                )
            } else {
                let frames = match capture.as_mut() {
                    Some(cap) => cap.grab_all()?,
                    None => synthetic_frames(step_idx),
                };
                let (pf, of) = extract_health_fractions(&frames, cur_side);
                let vis = vision_encoder.update(&frames.play_area).clone();
                (Some(frames), pf, of, vis, None, cur_side.facing_right())
            };

        let (p_smoothed, p_delta) = player_hp.update(p_frac);
        let (o_smoothed, o_delta) = opp_hp.update(o_frac);

        if p_delta < -0.005 {
            damage_taken += -p_delta;
        }
        if o_delta < -0.005 {
            damage_dealt += -o_delta;
        }

        if visual.looming_peak > peak_looming_seen {
            peak_looming_seen = visual.looming_peak;
        }

        if !bridge_connected {
            encode_sensory_currents(
                &sensory_channels,
                &visual,
                p_smoothed,
                o_smoothed,
                effective_facing_right,
                &mut sensory_values,
            );
        }

        let mut ext_input = net.inject_sensory(&sensory_values);
        round_elapsed_secs += FRAME_DT;
        let round_timed_out = config
            .round_timeout_secs
            .is_some_and(|limit| limit > 0.0 && round_elapsed_secs >= limit);
        if round_timed_out || p_delta > 0.25 || o_delta > 0.25 {
            round_elapsed_secs = 0.0;
        }
        let reward_signal = dopamine.step(p_delta, o_delta, FRAME_DT, round_timed_out);
        if reward_signal.abs() >= 0.01 && !reward_idx.is_empty() {
            net.reward_pulse(&reward_idx, reward_signal.clamp(-2.0, 2.0), &mut ext_input);
        }

        net.step(FRAME_DT, Some(&ext_input));

        if cur_learning {
            let spikes_copy = net.last_frame_spikes().to_vec();
            plasticity.update_frame(net.weights_mut(), &spikes_copy, reward_signal, FRAME_DT);
        }

        let motor_activity = net.read_motor().to_vec();
        let base_motor = controller
            .decode_motor_activity_with_looming(
                &motor_activity,
                effective_facing_right,
                visual.looming_peak,
            )
            .map_err(|e| -> Box<dyn Error> { e.into() })?;
        let mut motor_state = match cpg_scheduler.as_mut() {
            Some(sched) => sched.apply_additive(
                base_motor,
                &motor_activity,
                effective_facing_right,
                visual.looming_peak,
            ),
            None => base_motor,
        };
        let active_cpg_motif = cpg_scheduler
            .as_ref()
            .and_then(|s| s.active_motif_name().map(str::to_string));
        let matchup_signals = if let Some(sig) = bridge_matchup {
            if config.enable_pose_defense {
                motor_state =
                    apply_matchup_defense_reflex(motor_state, &sig, effective_facing_right);
            }
            sig
        } else if config.enable_pose_defense {
            if let Some(frames) = frames_opt.as_ref() {
                let (left_pose, right_pose) = extract_heuristic_poses(&frames.play_area);
                let (self_pose, opp_pose) = if effective_facing_right {
                    (left_pose, right_pose)
                } else {
                    (right_pose, left_pose)
                };
                let spark = detect_block_spark(&frames.play_area);
                let sig = pose_classifier.update(
                    self_pose.as_ref(),
                    opp_pose.as_ref(),
                    effective_facing_right,
                    spark,
                );
                motor_state =
                    apply_matchup_defense_reflex(motor_state, &sig, effective_facing_right);
                sig
            } else {
                MatchupSignals::default()
            }
        } else {
            MatchupSignals::default()
        };
        if start_pulse_frames_left > 0 {
            controller.send_start_button(true);
            start_pulse_frames_left -= 1;
            if start_pulse_frames_left == 0 {
                controller.send_start_button(false);
            }
        } else {
            controller.send_motor_state(motor_state);
        }

        if let Some(rec) = recording.as_mut() {
            let recorded_motor = if config.headless {
                motor_state
            } else {
                poll_human_keyboard_motor_state().unwrap_or(motor_state)
            };
            rec.frames.push(RecordedFrame {
                step: step_idx,
                facing_right: cur_side.facing_right(),
                self_hp: p_smoothed,
                opp_hp: o_smoothed,
                visual: RecordedVisual::from(&visual),
                motor: recorded_motor,
                frame_advantage: None,
            });
        }

        let elapsed = t0.elapsed();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        latency_sum_ms += elapsed_ms;
        if elapsed_ms > latency_max_ms {
            latency_max_ms = elapsed_ms;
        }
        let last_spikes = net.last_spike_count();
        let inst_hz = net.mean_firing_rate_hz(FRAME_DT);
        if cur_auto_homeostasis {
            let new_gain = homeostasis.update(net.params().synaptic_gain, inst_hz);
            net.params_mut().synaptic_gain = new_gain;
        }
        let effective_gain = net.params().synaptic_gain;
        total_spikes += last_spikes;
        rate_sum_hz += inst_hz;
        step_idx += 1;

        // Publish telemetry snapshot (fast lock; tiny fixed-size copies)
        let frame_spikes = net.last_frame_spikes();
        let lc_act = PathwayIndices::active_fraction(&pathways.lc, frame_spikes);
        let cx_act = PathwayIndices::active_fraction(&pathways.cx, frame_spikes);
        let mb_act = PathwayIndices::active_fraction(&pathways.mb, frame_spikes);
        let dn_act = PathwayIndices::active_fraction(&pathways.dn, frame_spikes);

        let mut raster_col = [false; RASTER_NEURONS];
        for (slot, &n_idx) in pathways.raster_indices.iter().enumerate() {
            if n_idx < frame_spikes.len() {
                raster_col[slot] = frame_spikes[n_idx];
            }
        }

        {
            let mut snap = telemetry.lock().unwrap_or_else(|e| e.into_inner());
            snap.paused_focus = false;
            snap.step_idx = step_idx;
            snap.inst_rate_hz = inst_hz;
            snap.mean_rate_hz = rate_sum_hz / step_idx as f64;
            snap.last_spike_count = last_spikes;
            snap.total_spikes = total_spikes;
            snap.latency_ms = elapsed_ms;
            snap.latency_mean_ms = latency_sum_ms / step_idx as f64;
            snap.latency_max_ms = latency_max_ms;
            snap.self_hp = p_smoothed;
            snap.opp_hp = o_smoothed;
            snap.damage_dealt = damage_dealt;
            snap.damage_taken = damage_taken;
            snap.lc_activity = lc_act;
            snap.cx_activity = cx_act;
            snap.mb_activity = mb_act;
            snap.dn_activity = dn_act;
            for (slot, &val) in motor_activity.iter().take(8).enumerate() {
                snap.motor_activity[slot] = val;
            }
            snap.motor_state = motor_state;
            snap.matchup = matchup_signals;
            let looming_val = visual.looming_peak as f32;
            snap.visual = visual;
            snap.peak_looming = peak_looming_seen;
            let mut p_stats = plasticity.stats();
            p_stats.stagnation_active = dopamine.stagnation_active();
            p_stats.stagnation_frames = dopamine.stagnation_frames();
            snap.plasticity = p_stats;
            snap.learning_enabled = cur_learning;
            snap.effective_synaptic_gain = effective_gain;
            snap.active_cpg_motif = active_cpg_motif;
            snap.bridge_connected = bridge_connected;
            snap.bridge_packets = bridge_packets;
            snap.status_line = if config.headless {
                format!("Running Headless ({})", cur_side.label())
            } else if bridge_connected {
                format!(
                    "Running Live + UDP Bridge ({}) — F12 to stop",
                    cur_side.label()
                )
            } else {
                format!("Running Live ({}) — F12 to stop", cur_side.label())
            };
            push_bounded(&mut snap.raster_frames, raster_col, RASTER_HISTORY);
            push_bounded(&mut snap.self_hp_trace, p_smoothed as f32, TRACE_HISTORY);
            push_bounded(&mut snap.opp_hp_trace, o_smoothed as f32, TRACE_HISTORY);
            push_bounded(&mut snap.looming_trace, looming_val, TRACE_HISTORY);
            push_bounded(&mut snap.rate_trace, inst_hz as f32, TRACE_HISTORY);
        }

        if !config.headless || config.pace_headless {
            let budget = Duration::from_secs_f64(FRAME_DT);
            if elapsed < budget {
                thread::sleep(budget - elapsed);
            }
        }
    }

    controller.release_all();

    if let (Some(rec_path), Some(rec)) = (config.record_path.as_ref(), recording.as_ref()) {
        rec.save(rec_path)?;
    }

    if let Some(ckpt_path) = config.checkpoint_path.as_ref() {
        if config.train_rstdp
            || live_controls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .learning_enabled
        {
            plasticity.save_checkpoint(net.weights(), ckpt_path)?;
        }
    }

    let final_snap = {
        let mut snap = telemetry.lock().unwrap_or_else(|e| e.into_inner());
        snap.running = false;
        snap.paused_focus = false;
        snap.stopped_by_f12 = stopped_by_f12;
        snap.motor_state = MotorState::default();
        snap.status_line = if stopped_by_f12 {
            "Stopped by F12 kill-switch.".to_string()
        } else {
            format!("Stopped cleanly after {step_idx} steps.")
        };
        snap.clone()
    };

    Ok(final_snap)
}

/// Asynchronous handle for driving `run_engine_loop` from a 60 FPS desktop UI without blocking rendering.
pub struct EngineHandle {
    stop_flag: Arc<AtomicBool>,
    live_controls: Arc<Mutex<LiveControlUpdates>>,
    telemetry: Arc<Mutex<TelemetrySnapshot>>,
    worker: Option<JoinHandle<()>>,
}

impl EngineHandle {
    pub fn spawn(config: EngineConfig) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let live_controls = Arc::new(Mutex::new(LiveControlUpdates {
            synaptic_gain: config.synaptic_gain,
            auto_homeostasis: config.auto_homeostasis,
            learning_enabled: config.train_rstdp,
            learning_rate: config.learning_rate,
            side: config.side,
            save_checkpoint_request: None,
            start_pulse_request: false,
        }));
        let telemetry = Arc::new(Mutex::new(TelemetrySnapshot {
            running: true,
            status_line: "Loading connectome...".to_string(),
            ..TelemetrySnapshot::default()
        }));

        let sf = Arc::clone(&stop_flag);
        let lc = Arc::clone(&live_controls);
        let tel = Arc::clone(&telemetry);

        let worker = thread::spawn(move || {
            if let Err(err) = run_engine_loop(config, sf, lc, Arc::clone(&tel)) {
                let mut snap = tel.lock().unwrap_or_else(|e| e.into_inner());
                snap.running = false;
                snap.last_error = Some(err.to_string());
                snap.status_line = format!("Error: {err}");
            }
        });

        Self {
            stop_flag,
            live_controls,
            telemetry,
            worker: Some(worker),
        }
    }

    pub fn update_controls(
        &self,
        synaptic_gain: f64,
        auto_homeostasis: bool,
        learning_enabled: bool,
        learning_rate: f64,
        side: Side,
    ) {
        let mut ctrl = self.live_controls.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.synaptic_gain = synaptic_gain;
        ctrl.auto_homeostasis = auto_homeostasis;
        ctrl.learning_enabled = learning_enabled;
        ctrl.learning_rate = learning_rate;
        ctrl.side = side;
    }

    pub fn request_save_checkpoint(&self, path: PathBuf) {
        let mut ctrl = self.live_controls.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.save_checkpoint_request = Some(path);
    }

    pub fn request_start_pulse(&self) {
        let mut ctrl = self.live_controls.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.start_pulse_request = true;
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn is_running(&self) -> bool {
        self.telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar_frame(cols: usize, anchor: Anchor) -> Frame {
        let mut bgra = vec![0u8; 100 * 10 * 4];
        for y in 0..10 {
            let range = match anchor {
                Anchor::Left => 0..cols,
                Anchor::Right => (100 - cols)..100,
            };
            for x in range {
                bgra[(y * 100 + x) * 4 + 1] = 255;
            }
        }
        Frame::new(100, 10, bgra)
    }

    #[test]
    fn test_p2_mode_swaps_health_bars_and_flips_facing() {
        let frames = CapturedFrames {
            player_health: bar_frame(100, Anchor::Left),
            opponent_health: bar_frame(40, Anchor::Right),
            play_area: Frame::new(16, 16, vec![0u8; 16 * 16 * 4]),
        };

        let (p1_self, p1_opp) = extract_health_fractions(&frames, Side::P1);
        assert!((p1_self - 1.0).abs() < 0.02);
        assert!((p1_opp - 0.4).abs() < 0.02);
        assert!(Side::P1.facing_right());

        let (p2_self, p2_opp) = extract_health_fractions(&frames, Side::P2);
        assert!((p2_self - 0.4).abs() < 0.02);
        assert!((p2_opp - 1.0).abs() < 0.02);
        assert!(!Side::P2.facing_right());
    }

    #[test]
    fn test_engine_loop_headless_with_rstdp_and_checkpoint() {
        let ckpt = std::env::temp_dir().join(format!(
            "flybrain_tekken_engine_ckpt_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&ckpt);

        let cfg = EngineConfig {
            headless: true,
            side: Side::P1,
            max_steps: Some(90),
            pace_headless: false,
            train_rstdp: true,
            learning_rate: 0.08,
            checkpoint_path: Some(ckpt.clone()),
            ..EngineConfig::default()
        };

        let stop = Arc::new(AtomicBool::new(false));
        let ctrl = Arc::new(Mutex::new(LiveControlUpdates {
            synaptic_gain: 1.0,
            auto_homeostasis: false,
            learning_enabled: true,
            learning_rate: 0.08,
            side: Side::P1,
            save_checkpoint_request: None,
            start_pulse_request: false,
        }));
        let tel = Arc::new(Mutex::new(TelemetrySnapshot::default()));

        let snap = run_engine_loop(cfg, stop, ctrl, tel).unwrap();
        assert_eq!(snap.step_idx, 90);
        assert!(snap.total_spikes > 0);
        assert!(snap.raster_frames.len() == 90);
        assert!(snap.plasticity.plastic_synapses > 0);
        assert!(snap.plasticity.total_reward_updates > 0);
        assert!(ckpt.exists(), "checkpoint should be saved after R-STDP run");

        let _ = std::fs::remove_file(&ckpt);
    }
}
