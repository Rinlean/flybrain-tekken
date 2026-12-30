use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;

use flybrain_tekken::capture::{
    enable_dpi_awareness, CapturedFrames, FrameCapture, RegionsConfig, Win32RegionCapture,
};
use flybrain_tekken::connectome::build_synthetic_connectome;
use flybrain_tekken::control::{
    is_kill_switch_pressed, is_tekken_focused, TekkenController, VK_F12,
};
use flybrain_tekken::sim::{LIFNetwork, LIFParams};
use flybrain_tekken::vision::{estimate_distance, health_fraction, Anchor, Frame, HealthTracker};

const TARGET_HZ: f64 = 60.0;
const FRAME_DT: f64 = 1.0 / TARGET_HZ;
const REWARD_NEURON_COUNT: usize = 10;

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

    /// Disable Tekken 8 foreground-window focus guard in live mode
    #[arg(long)]
    no_focus_guard: bool,

    /// Path to calibration regions JSON file
    #[arg(long, default_value = "configs/regions.json")]
    config: PathBuf,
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
    let x1 = 20 + (step_idx % 20);
    let x2 = 100 - (step_idx % 20);
    for y in 20..50 {
        for x in x1..(x1 + 12) {
            let off = (y * 128 + x) * 4;
            play_bgra[off] = 255;
            play_bgra[off + 1] = 255;
            play_bgra[off + 2] = 255;
        }
        for x in (x2 - 12)..x2 {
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
    let max_steps = args
        .steps
        .or_else(|| if args.headless { Some(120) } else { None });

    let running = Arc::new(AtomicBool::new(true));
    {
        let running = Arc::clone(&running);
        let _ = ctrlc::set_handler(move || {
            running.store(false, Ordering::SeqCst);
        });
    }

    println!("Loading connectome...");
    let conn = build_synthetic_connectome(2000, 40_000, 100, 8, REWARD_NEURON_COUNT, 0.3, 0)
        .map_err(|e| -> Box<dyn Error> { e.into() })?;
    let sensory_idx = conn.indices_for_type_prefix("SENSORY");
    let motor_idx = conn.indices_for_type_prefix("MOTOR");
    let reward_idx = conn.indices_for_type_prefix("REWARD");
    let n_sensory = sensory_idx.len();

    let mut net = LIFNetwork::new(conn.weights, sensory_idx, motor_idx, LIFParams::default());

    let mut capture: Option<Box<dyn FrameCapture>> = if args.headless {
        None
    } else {
        enable_dpi_awareness();
        println!(
            "Opening capture regions from {} (run `python scripts/calibrate.py` first if missing)...",
            args.config.display()
        );
        let cfg = RegionsConfig::from_file(&args.config)?;
        Some(Box::new(Win32RegionCapture::new(cfg)))
    };

    let mut controller = TekkenController::new(0.4, args.headless)?;
    let mut player_hp = HealthTracker::new(0.5);
    let mut opp_hp = HealthTracker::new(0.5);

    if args.headless {
        println!(
            "Running headless for {} steps...",
            max_steps.unwrap_or(0)
        );
    } else {
        println!("Starting live loop. Press F12 or Ctrl+C to stop.");
    }

    let mut step_idx = 0usize;
    let mut total_spikes = 0usize;
    let mut rate_sum_hz = 0.0f64;
    let mut latency_sum_ms = 0.0f64;
    let mut latency_max_ms = 0.0f64;
    let mut was_focused = true;
    let mut sensory_values = vec![0.0f64; n_sensory];

    while running.load(Ordering::SeqCst) && max_steps.map_or(true, |limit| step_idx < limit) {
        if !args.headless {
            if is_kill_switch_pressed(VK_F12) {
                println!("F12 kill-switch pressed; releasing controller inputs and exiting.");
                break;
            }
            if !args.no_focus_guard && !is_tekken_focused("TEKKEN 8") {
                if was_focused {
                    controller.release_all();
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

        let p_frac = health_fraction(&frames.player_health, Anchor::Left, 0.3, 2);
        let o_frac = health_fraction(&frames.opponent_health, Anchor::Right, 0.3, 2);
        let distance = estimate_distance(&frames.play_area);

        let (p_smoothed, p_delta) = player_hp.update(p_frac);
        let (o_smoothed, o_delta) = opp_hp.update(o_frac);

        let third = n_sensory / 3;
        for (i, val) in sensory_values.iter_mut().enumerate() {
            let base = if i < third {
                p_smoothed
            } else if i < 2 * third {
                o_smoothed
            } else {
                1.0 - distance
            };
            *val = base * 2.0;
        }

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
            .apply_motor_activity(motor_activity, true)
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
            "Completed {step_idx} steps | mean firing rate: {mean_hz:.2} Hz | total spikes: {total_spikes} | latency: mean={mean_ms:.3} ms, max={latency_max_ms:.3} ms (budget: {:.2} ms)",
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
