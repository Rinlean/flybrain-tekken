use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};

use flybrain_tekken::capture::{
    create_capture, enable_dpi_awareness, CaptureBackend, CapturedFrames, FrameCapture,
    RegionsConfig,
};
use flybrain_tekken::connectome::{
    build_synthetic_connectome, encode_sensory_currents, load_from_csv, NormalizeMode,
};
use flybrain_tekken::control::{
    is_kill_switch_pressed, is_tekken_focused, TekkenController, VK_F12,
};
use flybrain_tekken::sim::{validate_lc_dn_impulse, LIFNetwork, LIFParams};
use flybrain_tekken::vision::{health_fraction, Anchor, FlyVisionEncoder, Frame, HealthTracker};

const TARGET_HZ: f64 = 60.0;
const FRAME_DT: f64 = 1.0 / TARGET_HZ;
const REWARD_NEURON_COUNT: usize = 10;

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// Bot controls Player 1 (left health bar, facing right)
    P1,
    /// Bot controls Player 2 (right health bar, facing left)
    P2,
}

impl Side {
    fn facing_right(self) -> bool {
        matches!(self, Side::P1)
    }

    fn label(self) -> &'static str {
        match self {
            Side::P1 => "P1",
            Side::P2 => "P2",
        }
    }
}

/// Extract `(bot_health_fraction, opponent_health_fraction)` without requiring
/// `configs/regions.json` to be swapped between P1 and P2.
fn extract_health_fractions(frames: &CapturedFrames, side: Side) -> (f64, f64) {
    let left_frac = health_fraction(&frames.player_health, Anchor::Left, 0.3, 2);
    let right_frac = health_fraction(&frames.opponent_health, Anchor::Right, 0.3, 2);
    match side {
        Side::P1 => (left_frac, right_frac),
        Side::P2 => (right_frac, left_frac),
    }
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureMode {
    /// Prefer DXGI Desktop Duplication, falling back to Win32 GDI BitBlt
    Auto,
    /// Require DXGI Desktop Duplication
    Dxgi,
    /// Use Win32 GDI BitBlt region capture
    Gdi,
}

impl From<CaptureMode> for CaptureBackend {
    fn from(mode: CaptureMode) -> Self {
        match mode {
            CaptureMode::Auto => CaptureBackend::Auto,
            CaptureMode::Dxgi => CaptureBackend::Dxgi,
            CaptureMode::Gdi => CaptureBackend::Gdi,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "flybrain-tekken",
    about = "Real-time Drosophila connectome LIF simulator controlling Tekken 8"
)]
struct Args {
    /// Run with synthetic frames and dry-run controller (no Tekken 8 / ViGEmBus required)
    #[arg(long)]
    headless: bool,

    /// Number of frames to run (defaults to 120 in --headless mode, infinite in live mode)
    #[arg(long)]
    steps: Option<usize>,

    /// Which fighter side the flybrain controls (use `p2` to fight it as P1 in Local Versus)
    #[arg(long, value_enum, default_value_t = Side::P1)]
    side: Side,

    /// Disable Tekken 8 foreground-window focus guard in live mode
    #[arg(long)]
    no_focus_guard: bool,

    /// Path to calibration regions JSON file
    #[arg(long, default_value = "configs/regions.json")]
    config: PathBuf,

    /// Path to exported connectome neurons CSV (id,type,nt_type[,side])
    #[arg(long, requires = "synapses")]
    neurons: Option<PathBuf>,

    /// Path to exported connectome synapses CSV (pre_id,post_id,weight)
    #[arg(long, requires = "neurons")]
    synapses: Option<PathBuf>,

    /// Synaptic gain multiplier for LIF voltage integration
    #[arg(long, default_value_t = 1.0)]
    synaptic_gain: f64,

    /// Screen capture backend in live mode (`auto` prefers DXGI Desktop Duplication with GDI fallback)
    #[arg(long, value_enum, default_value_t = CaptureMode::Auto)]
    capture: CaptureMode,

    /// Run offline left/right LC -> DN impulse-response validation and exit
    #[arg(long)]
    validate_impulse: bool,
}

fn synthetic_frames(step_idx: usize) -> CapturedFrames {
    let p_cols = if step_idx < 40 { 100 } else { 75 };
    let o_cols = if step_idx < 80 { 100 } else { 60 };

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
    // Left fighter translates smoothly; right fighter periodically expands to simulate looming attacks.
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

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    if !args.synaptic_gain.is_finite() || args.synaptic_gain <= 0.0 {
        return Err(format!(
            "--synaptic-gain must be finite and > 0.0, got {}",
            args.synaptic_gain
        )
        .into());
    }

    let max_steps = args.steps.or(if args.headless { Some(120) } else { None });

    let running = Arc::new(AtomicBool::new(true));
    {
        let running = Arc::clone(&running);
        let _ = ctrlc::set_handler(move || {
            running.store(false, Ordering::SeqCst);
        });
    }

    println!("Loading connectome...");
    let conn = match (&args.neurons, &args.synapses) {
        (Some(n_path), Some(s_path)) => {
            println!(
                "Reading CSV connectome from {} and {}...",
                n_path.display(),
                s_path.display()
            );
            load_from_csv(n_path, s_path, None, NormalizeMode::Log1pRow)?
        }
        _ => build_synthetic_connectome(2000, 40_000, 100, 8, REWARD_NEURON_COUNT, 0.3, 0)
            .map_err(|e| -> Box<dyn Error> { e.into() })?,
    };
    println!(
        "Loaded connectome: {} neurons, {} synapses (synaptic_gain={:.2})",
        conn.n_neurons(),
        conn.weights.nnz(),
        args.synaptic_gain
    );

    let lif_params = LIFParams {
        synaptic_gain: args.synaptic_gain,
        ..LIFParams::default()
    };

    if args.validate_impulse {
        let frames = args.steps.unwrap_or(30);
        if frames == 0 {
            return Err("--steps must be >= 1 for --validate-impulse".into());
        }
        let report = validate_lc_dn_impulse(&conn, lif_params, frames, 2.0)
            .map_err(|e| -> Box<dyn Error> { e.into() })?;
        println!(
            "Impulse-response validation ({frames} frames): LC(L={}, R={}) -> DN(L={}, R={})",
            report.left_lc_count,
            report.right_lc_count,
            report.left_dn_count,
            report.right_dn_count
        );
        println!(
            "  Left  LC stim: mean={:.2} Hz, decay={:.2} Hz | DN_L={} DN_R={} | asym={:+.3} | top={:?}",
            report.left_stim.mean_rate_hz,
            report.left_stim.decay_rate_hz,
            report.left_stim.dn_left_spikes,
            report.left_stim.dn_right_spikes,
            report.left_stim.asymmetry,
            report.left_stim.top_dn_types
        );
        println!(
            "  Right LC stim: mean={:.2} Hz, decay={:.2} Hz | DN_L={} DN_R={} | asym={:+.3} | top={:?}",
            report.right_stim.mean_rate_hz,
            report.right_stim.decay_rate_hz,
            report.right_stim.dn_left_spikes,
            report.right_stim.dn_right_spikes,
            report.right_stim.asymmetry,
            report.right_stim.top_dn_types
        );
        println!(
            "  Asymmetry shift: {:.3} | status: {}",
            report.asymmetry_shift,
            if report.passed { "PASS" } else { "FAIL" }
        );
        if !report.passed {
            return Err("LC -> DN impulse-response validation failed".into());
        }
        return Ok(());
    }

    let pools = conn
        .resolve_pools()
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    let sensory_idx = pools.sensory;
    let sensory_channels = pools.sensory_channels;
    let motor_idx = pools.motor;
    let reward_idx = pools.reward;
    let n_sensory = sensory_idx.len();
    println!(
        "Resolved pools: sensory={}, motor={} ({}), reward={}",
        n_sensory,
        motor_idx.len(),
        pools.motor_labels.join(", "),
        reward_idx.len()
    );

    let mut net = LIFNetwork::new(conn.weights, sensory_idx, motor_idx, lif_params);

    let mut capture: Option<Box<dyn FrameCapture>> = if args.headless {
        None
    } else {
        enable_dpi_awareness();
        println!(
            "Opening capture regions from {} (run `python scripts/calibrate.py` first if missing)...",
            args.config.display()
        );
        let cfg = RegionsConfig::from_file(&args.config)?;
        let cap = create_capture(cfg, args.capture.into())?;
        println!("Active capture backend: {}", cap.backend_name());
        Some(cap)
    };

    let mut controller = TekkenController::new(0.4, args.headless)?;
    let mut vision_encoder = FlyVisionEncoder::default();
    let mut player_hp = HealthTracker::new(0.5);
    let mut opp_hp = HealthTracker::new(0.5);

    if args.headless {
        println!(
            "Running headless ({}) for {} steps...",
            args.side.label(),
            max_steps.unwrap_or(0)
        );
    } else {
        println!(
            "Starting live loop ({}). Press F12 or Ctrl+C to stop.",
            args.side.label()
        );
    }

    let mut step_idx = 0usize;
    let mut total_spikes = 0usize;
    let mut rate_sum_hz = 0.0f64;
    let mut latency_sum_ms = 0.0f64;
    let mut latency_max_ms = 0.0f64;
    let mut peak_looming_seen = 0.0f64;
    let mut was_focused = true;
    let mut sensory_values = vec![0.0f64; n_sensory];

    while running.load(Ordering::SeqCst) && max_steps.is_none_or(|limit| step_idx < limit) {
        if !args.headless {
            if is_kill_switch_pressed(VK_F12) {
                println!("F12 kill-switch pressed; releasing controller inputs and exiting.");
                break;
            }
            if !args.no_focus_guard && !is_tekken_focused("TEKKEN 8") {
                if was_focused {
                    controller.release_all();
                    vision_encoder.reset();
                    was_focused = false;
                }
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            was_focused = true;
        }

        let t0 = Instant::now();

        let frames = match capture.as_mut() {
            Some(cap) => cap.grab_all()?,
            None => synthetic_frames(step_idx),
        };

        let (p_frac, o_frac) = extract_health_fractions(&frames, args.side);
        let (p_smoothed, p_delta) = player_hp.update(p_frac);
        let (o_smoothed, o_delta) = opp_hp.update(o_frac);

        let visual = vision_encoder.update(&frames.play_area);
        if visual.looming_peak > peak_looming_seen {
            peak_looming_seen = visual.looming_peak;
        }

        encode_sensory_currents(
            &sensory_channels,
            visual,
            p_smoothed,
            o_smoothed,
            args.side.facing_right(),
            &mut sensory_values,
        );

        let mut ext_input = net.inject_sensory(&sensory_values);
        if !reward_idx.is_empty() {
            if p_delta < -0.02 {
                net.reward_pulse(&reward_idx, -1.5, &mut ext_input);
            }
            if o_delta < -0.02 {
                net.reward_pulse(&reward_idx, 1.5, &mut ext_input);
            }
        }

        net.step(FRAME_DT, Some(&ext_input));
        let motor_activity = net.read_motor();
        controller
            .apply_motor_activity_with_looming(
                motor_activity,
                args.side.facing_right(),
                visual.looming_peak,
            )
            .map_err(|e| -> Box<dyn Error> { e.into() })?;

        let elapsed = t0.elapsed();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        latency_sum_ms += elapsed_ms;
        if elapsed_ms > latency_max_ms {
            latency_max_ms = elapsed_ms;
        }
        total_spikes += net.last_spike_count();
        rate_sum_hz += net.mean_firing_rate_hz(FRAME_DT);
        step_idx += 1;

        if !args.headless {
            let budget = Duration::from_secs_f64(FRAME_DT);
            if elapsed < budget {
                thread::sleep(budget - elapsed);
            }
        }
    }

    controller.release_all();

    if step_idx > 0 {
        let mean_hz = rate_sum_hz / step_idx as f64;
        let mean_ms = latency_sum_ms / step_idx as f64;
        println!(
            "Completed {step_idx} steps | mean firing rate: {mean_hz:.2} Hz | total spikes: {total_spikes} | peak looming: {peak_looming_seen:.2} | latency: mean={mean_ms:.3} ms, max={latency_max_ms:.3} ms (budget: {:.2} ms)",
            FRAME_DT * 1000.0
        );
    }

    Ok(())
}

fn main() {
    let args = Args::parse();
    if let Err(err) = run(args) {
        eprintln!("Error: {err}");
        std::process::exit(1);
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
    fn test_p2_mode_tracks_right_bar_damage_as_self_damage() {
        let mut bot_hp = HealthTracker::new(0.5);
        let mut opp_hp = HealthTracker::new(0.5);

        let full = CapturedFrames {
            player_health: bar_frame(100, Anchor::Left),
            opponent_health: bar_frame(100, Anchor::Right),
            play_area: Frame::new(16, 16, vec![0u8; 16 * 16 * 4]),
        };
        let (s0, o0) = extract_health_fractions(&full, Side::P2);
        bot_hp.update(s0);
        opp_hp.update(o0);

        // Right bar (P2) takes damage; left bar (P1) stays full
        let p2_hit = CapturedFrames {
            player_health: bar_frame(100, Anchor::Left),
            opponent_health: bar_frame(60, Anchor::Right),
            play_area: Frame::new(16, 16, vec![0u8; 16 * 16 * 4]),
        };
        let (s1, o1) = extract_health_fractions(&p2_hit, Side::P2);
        let (_, self_delta) = bot_hp.update(s1);
        let (_, opp_delta) = opp_hp.update(o1);
        assert!(self_delta < -0.02);
        assert_eq!(opp_delta, 0.0);
    }
}
