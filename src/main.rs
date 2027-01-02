#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use clap::{Parser, ValueEnum};

use flybrain_tekken::capture::CaptureBackend;
use flybrain_tekken::cpg::CpgBank;
use flybrain_tekken::engine::{
    load_connectome_from_source, run_engine_loop, ConnectomeSource, EngineConfig,
    LiveControlUpdates, Side as EngineSide, TelemetrySnapshot, FRAME_DT,
};
use flybrain_tekken::eval::{run_evaluation_benchmark, EvalConfig};
use flybrain_tekken::framedata::auto_label_punish_clips;
use flybrain_tekken::imitation::{train_imitation_prior, ImitationConfig, RecordingFile};
use flybrain_tekken::movelist::CharacterMovelist;
use flybrain_tekken::sim::{validate_lc_dn_impulse, LIFParams};
use flybrain_tekken::state_bridge::DEFAULT_REACTION_DELAY_FRAMES;

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
enum SideArg {
    /// Bot controls Player 1 (left health bar, facing right)
    P1,
    /// Bot controls Player 2 (right health bar, facing left)
    P2,
}

impl From<SideArg> for EngineSide {
    fn from(side: SideArg) -> Self {
        match side {
            SideArg::P1 => EngineSide::P1,
            SideArg::P2 => EngineSide::P2,
        }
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
    #[arg(long, value_enum, default_value_t = SideArg::P1)]
    side: SideArg,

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

    /// Enable three-factor Mushroom Body (KC -> MBON) R-STDP online plasticity
    #[arg(long)]
    train: bool,

    /// R-STDP slow learning rate (used with --train)
    #[arg(long, default_value_t = 0.05)]
    learning_rate: f64,

    /// R-STDP fast match-local learning rate for within-set adaptation (used with --train)
    #[arg(long, default_value_t = 0.15)]
    fast_lr: f64,

    /// Soft homeostatic pull rate toward imitation prior w_prior (1/s; 0 disables)
    #[arg(long, default_value_t = 0.02)]
    homeostatic_lambda: f64,

    /// Path to load/save persistent R-STDP plasticity weights checkpoint
    #[arg(long)]
    checkpoint: Option<PathBuf>,

    /// Optional imitation prior checkpoint path (sets w_prior for homeostatic pull during --train)
    #[arg(long)]
    prior: Option<PathBuf>,

    /// Record gameplay (visual features, HP, and motor inputs) to a JSON file for --imitate / CPG extraction
    #[arg(long)]
    record: Option<PathBuf>,

    /// Train offline biological imitation prior from a recorded gameplay JSON file and save to --checkpoint
    #[arg(long)]
    imitate: Option<PathBuf>,

    /// Number of offline imitation epochs (used with --imitate)
    #[arg(long, default_value_t = 3)]
    imitate_epochs: usize,

    /// Optional JSON bank of additive CPG motor motifs layered on top of raw 8-channel DN outputs
    #[arg(long)]
    cpg_bank: Option<PathBuf>,

    /// Enable the built-in default additive Tekken CPG motif bank (ignored if --cpg-bank is set)
    #[arg(long)]
    enable_cpg: bool,

    /// Enable Phase 5 pose + temporal High/Mid/Low & throw defense reflexes
    #[arg(long)]
    enable_pose_defense: bool,

    /// Auto-label punishable moves from a Practice Mode --record JSON containing frame_advantage values
    #[arg(long)]
    label_framedata: Option<PathBuf>,

    /// Extract recurring short attack bursts from a --record JSON file into a CPG motif bank JSON
    #[arg(long)]
    extract_cpg: Option<PathBuf>,

    /// Output path for --extract-cpg (defaults to configs/cpg_motifs.json)
    #[arg(long)]
    cpg_out: Option<PathBuf>,

    /// Launch the native egui desktop launcher, ROI calibrator & 60 FPS neural telemetry UI (default when launched with no arguments)
    #[arg(long)]
    ui: bool,

    /// Force terminal CLI mode instead of launching the desktop UI
    #[arg(long)]
    cli: bool,

    /// Run offline left/right LC -> DN impulse-response validation and exit
    #[arg(long)]
    validate_impulse: bool,

    /// Run the Phase 4 offline 10-round evaluation harness across Active CPU, Stand-Guard Dummy, and Repeating Flowchart opponents
    #[arg(long)]
    eval_benchmark: bool,

    /// Rounds per matchup for --eval-benchmark
    #[arg(long, default_value_t = 10)]
    eval_rounds: usize,

    /// Frames per round for --eval-benchmark
    #[arg(long, default_value_t = 240)]
    eval_frames: usize,

    /// Optional JSON output path for --eval-benchmark report
    #[arg(long)]
    eval_out: Option<PathBuf>,

    /// Load a character movelist (`jun` for built-in Jun Kazama preset, or a TekkenDocs/Wavu JSON/CSV path) into the CPG bank
    #[arg(long)]
    movelist: Option<String>,

    /// Enable automatic homeostatic synaptic-gain control targeting 15-25 Hz
    #[arg(long)]
    auto_homeostasis: bool,

    /// Optional local UDP address for the offline Tekken 8 state bridge (e.g. `127.0.0.1:17888`)
    #[arg(long)]
    bridge: Option<String>,

    /// Human visual-motor reaction delay (frames) applied to UDP bridge opponent cues
    #[arg(long, default_value_t = DEFAULT_REACTION_DELAY_FRAMES)]
    reaction_delay: usize,
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    if !args.synaptic_gain.is_finite() || args.synaptic_gain <= 0.0 {
        return Err(format!(
            "--synaptic-gain must be finite and > 0.0, got {}",
            args.synaptic_gain
        )
        .into());
    }
    if !args.learning_rate.is_finite() || args.learning_rate < 0.0 {
        return Err(format!(
            "--learning-rate must be finite and >= 0.0, got {}",
            args.learning_rate
        )
        .into());
    }
    if !args.fast_lr.is_finite() || args.fast_lr < 0.0 {
        return Err(format!("--fast-lr must be finite and >= 0.0, got {}", args.fast_lr).into());
    }
    if !args.homeostatic_lambda.is_finite() || args.homeostatic_lambda < 0.0 {
        return Err(format!(
            "--homeostatic-lambda must be finite and >= 0.0, got {}",
            args.homeostatic_lambda
        )
        .into());
    }

    let source = match (&args.neurons, &args.synapses) {
        (Some(n_path), Some(s_path)) => ConnectomeSource::Csv {
            neurons: n_path.clone(),
            synapses: s_path.clone(),
        },
        _ => ConnectomeSource::Synthetic,
    };

    if args.eval_benchmark {
        println!("Running Phase 4 offline evaluation harness...");
        let conn = load_connectome_from_source(&source)?;
        let report = run_evaluation_benchmark(
            &conn,
            EvalConfig {
                rounds: args.eval_rounds.max(2),
                frames_per_round: args.eval_frames.max(30),
                synaptic_gain: args.synaptic_gain,
                learning_rate: args.learning_rate,
                fast_learning_rate: args.fast_lr,
                homeostatic_lambda: args.homeostatic_lambda,
            },
            args.prior.as_deref(),
        )?;
        print!("{}", report.format_table());
        if let Some(out_path) = args.eval_out.as_ref() {
            report.save(out_path)?;
            println!("Saved evaluation report to {}", out_path.display());
        }
        return Ok(());
    }

    if args.validate_impulse {
        let frames = args.steps.unwrap_or(30);
        if frames == 0 {
            return Err("--steps must be >= 1 for --validate-impulse".into());
        }
        println!("Loading connectome...");
        let conn = load_connectome_from_source(&source)?;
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

    if let Some(rec_path) = args.label_framedata.as_ref() {
        let recording = RecordingFile::load(rec_path)?;
        let clips = auto_label_punish_clips(&recording, 12);
        println!(
            "Auto-labeled {} punishable clips from {} frames:",
            clips.len(),
            recording.frames.len()
        );
        for clip in &clips {
            println!(
                "  steps {}..={} | frame_adv={} | bucket={:?}",
                clip.start_step, clip.end_step, clip.frame_advantage, clip.bucket
            );
        }
        return Ok(());
    }

    if let Some(rec_path) = args.extract_cpg.as_ref() {
        let out_path = args
            .cpg_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("configs/cpg_motifs.json"));
        let recording = RecordingFile::load(rec_path)?;
        let bank = CpgBank::extract_from_recording(&recording, 2, 6);
        bank.save(&out_path)?;
        println!(
            "Extracted {} additive CPG motifs from {} frames -> {}",
            bank.motifs.len(),
            recording.frames.len(),
            out_path.display()
        );
        return Ok(());
    }

    if let Some(rec_path) = args.imitate.as_ref() {
        let out_ckpt = args
            .checkpoint
            .clone()
            .unwrap_or_else(|| PathBuf::from("configs/imitation_prior.json"));
        println!("Loading connectome and recording for offline --imitate...");
        let conn = load_connectome_from_source(&source)?;
        let recording = RecordingFile::load(rec_path)?;
        let report = train_imitation_prior(
            &conn,
            &recording,
            ImitationConfig {
                epochs: args.imitate_epochs.max(1),
                learning_rate: args.learning_rate,
                synaptic_gain: args.synaptic_gain,
                homeostatic_lambda: args.homeostatic_lambda,
            },
            &out_ckpt,
        )?;
        println!(
            "Offline imitation complete: {} frames x {} epochs | {} ({} synapses) | agreement {:.1}% -> {:.1}% | mean_|dw|={:.5} | saved prior checkpoint to {}",
            recording.frames.len(),
            report.epochs,
            report.plastic_label,
            report.plastic_synapses,
            report.initial_action_agreement * 100.0,
            report.final_action_agreement * 100.0,
            report.mean_abs_weight_delta,
            out_ckpt.display()
        );
        return Ok(());
    }

    let side: EngineSide = args.side.into();
    let launch_ui = args.ui || (std::env::args_os().len() <= 1 && !args.cli);
    if launch_ui {
        let ui_cfg = EngineConfig {
            headless: args.headless,
            side,
            no_focus_guard: args.no_focus_guard,
            config_path: args.config,
            capture_backend: args.capture.into(),
            connectome: source,
            synaptic_gain: args.synaptic_gain,
            train_rstdp: args.train,
            learning_rate: args.learning_rate,
            fast_learning_rate: args.fast_lr,
            homeostatic_lambda: args.homeostatic_lambda,
            checkpoint_path: args.checkpoint,
            prior_checkpoint_path: args.prior,
            record_path: args.record,
            cpg_bank_path: args.cpg_bank,
            enable_default_cpg: args.enable_cpg,
            enable_pose_defense: args.enable_pose_defense,
            max_steps: None,
            pace_headless: true,
            ..EngineConfig::default()
        };
        return flybrain_tekken::ui::run_desktop_ui(ui_cfg);
    }

    let max_steps = args.steps.or(if args.headless { Some(120) } else { None });
    let stop_flag = Arc::new(AtomicBool::new(false));
    {
        let stop_flag = Arc::clone(&stop_flag);
        let _ = ctrlc::set_handler(move || {
            stop_flag.store(true, Ordering::SeqCst);
        });
    }

    if args.headless {
        println!(
            "Running headless ({}) for {} steps{}...",
            side.label(),
            max_steps.unwrap_or(0),
            if args.train { " [R-STDP training]" } else { "" }
        );
    } else {
        println!(
            "Starting live loop ({}){}. Press F12 or Ctrl+C to stop.",
            side.label(),
            if args.train { " [R-STDP training]" } else { "" }
        );
    }

    let movelist_cpg = match args.movelist.as_deref() {
        Some(spec) if spec.eq_ignore_ascii_case("jun") => {
            Some(CharacterMovelist::jun_kazama_preset().to_cpg_bank(true))
        }
        Some(path_str) => {
            let ml = CharacterMovelist::load_from_file(std::path::Path::new(path_str))?;
            Some(ml.to_cpg_bank(true))
        }
        None => None,
    };

    let cfg = EngineConfig {
        headless: args.headless,
        side,
        no_focus_guard: args.no_focus_guard,
        config_path: args.config,
        capture_backend: args.capture.into(),
        connectome: source,
        synaptic_gain: args.synaptic_gain,
        auto_homeostasis: args.auto_homeostasis,
        train_rstdp: args.train,
        learning_rate: args.learning_rate,
        fast_learning_rate: args.fast_lr,
        homeostatic_lambda: args.homeostatic_lambda,
        checkpoint_path: args.checkpoint,
        prior_checkpoint_path: args.prior,
        record_path: args.record.clone(),
        cpg_bank_path: args.cpg_bank,
        cpg_bank_override: movelist_cpg,
        enable_default_cpg: args.enable_cpg,
        enable_pose_defense: args.enable_pose_defense,
        bridge_addr: args.bridge,
        reaction_delay_frames: args.reaction_delay,
        max_steps,
        pace_headless: false,
        ..EngineConfig::default()
    };

    let live_controls = Arc::new(Mutex::new(LiveControlUpdates {
        synaptic_gain: cfg.synaptic_gain,
        auto_homeostasis: cfg.auto_homeostasis,
        learning_enabled: cfg.train_rstdp,
        learning_rate: cfg.learning_rate,
        side: cfg.side,
        save_checkpoint_request: None,
        start_pulse_request: false,
    }));
    let telemetry = Arc::new(Mutex::new(TelemetrySnapshot::default()));

    let snap = run_engine_loop(cfg, stop_flag, live_controls, telemetry)?;
    println!(
        "Connectome: {} | backend: {} | plasticity: {}",
        snap.connectome_summary, snap.backend_name, snap.plasticity_label
    );
    if snap.stopped_by_f12 {
        println!("F12 kill-switch pressed; released all controller inputs.");
    }
    if snap.step_idx > 0 {
        println!(
            "Completed {} steps | mean firing rate: {:.2} Hz | total spikes: {} | peak looming: {:.2} | latency: mean={:.3} ms, max={:.3} ms (budget: {:.2} ms)",
            snap.step_idx,
            snap.mean_rate_hz,
            snap.total_spikes,
            snap.peak_looming,
            snap.latency_mean_ms,
            snap.latency_max_ms,
            FRAME_DT * 1000.0
        );
        if args.train {
            println!(
                "R-STDP stats: updates={} | cumulative_reward={:+.2} | mean_|dw|={:.5} | mean_|dw_fast|={:.5} | stagnant_frames={}",
                snap.plasticity.total_reward_updates,
                snap.plasticity.cumulative_reward,
                snap.plasticity.mean_abs_delta,
                snap.plasticity.mean_abs_fast_offset,
                snap.plasticity.stagnation_frames
            );
        }
    }

    Ok(())
}

fn main() {
    #[cfg(all(windows, not(debug_assertions)))]
    if std::env::args_os().len() > 1 {
        unsafe {
            let _ = windows::Win32::System::Console::AttachConsole(
                windows::Win32::System::Console::ATTACH_PARENT_PROCESS,
            );
        }
    }

    let args = Args::parse();
    if let Err(err) = run(args) {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}
