use std::error::Error;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, ColorImage, CornerRadius, Pos2, Rect, Sense, Stroke, Vec2};

use crate::capture::{
    enable_dpi_awareness, grab_desktop_snapshot, CaptureBackend, Region, RegionsConfig,
};
use crate::control::{is_tekken_focused, MotorState};
use crate::cpg::CpgBank;
use crate::engine::{
    load_connectome_from_source, ConnectomeSource, EngineConfig, EngineHandle, RasterLayer, Side,
    TelemetrySnapshot, FRAME_DT, RASTER_HISTORY, RASTER_NEURONS, TRACE_HISTORY,
};
use crate::imitation::{train_imitation_prior, ImitationConfig, RecordingFile};
use crate::movelist::CharacterMovelist;
use crate::state_bridge::{DEFAULT_BRIDGE_ADDR, DEFAULT_REACTION_DELAY_FRAMES};
use crate::vision::{Frame, OPTIC_GRID_H, OPTIC_GRID_W};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    Dashboard,
    Calibrator,
    MovelistAndBridge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoiTarget {
    PlayerHealth,
    OpponentHealth,
    PlayArea,
}

impl RoiTarget {
    fn label(self) -> &'static str {
        match self {
            RoiTarget::PlayerHealth => "1. P1 Health Bar (Left)",
            RoiTarget::OpponentHealth => "2. P2 Health Bar (Right)",
            RoiTarget::PlayArea => "3. Play Area (Fighters)",
        }
    }

    fn color(self) -> Color32 {
        match self {
            RoiTarget::PlayerHealth => Color32::from_rgb(80, 230, 120),
            RoiTarget::OpponentHealth => Color32::from_rgb(245, 95, 95),
            RoiTarget::PlayArea => Color32::from_rgb(70, 200, 255),
        }
    }
}

/// Convert a dragged rectangle inside the rendered image canvas back into physical screen `Region` coordinates.
pub fn canvas_drag_to_region(
    canvas_rect: Rect,
    drag_start: Pos2,
    drag_end: Pos2,
    img_width: usize,
    img_height: usize,
    origin_x: i32,
    origin_y: i32,
) -> Option<Region> {
    if canvas_rect.width() <= 0.0
        || canvas_rect.height() <= 0.0
        || img_width == 0
        || img_height == 0
    {
        return None;
    }
    let min_x = drag_start
        .x
        .min(drag_end.x)
        .clamp(canvas_rect.left(), canvas_rect.right());
    let max_x = drag_start
        .x
        .max(drag_end.x)
        .clamp(canvas_rect.left(), canvas_rect.right());
    let min_y = drag_start
        .y
        .min(drag_end.y)
        .clamp(canvas_rect.top(), canvas_rect.bottom());
    let max_y = drag_start
        .y
        .max(drag_end.y)
        .clamp(canvas_rect.top(), canvas_rect.bottom());

    let sx = img_width as f32 / canvas_rect.width();
    let sy = img_height as f32 / canvas_rect.height();

    let px0 = ((min_x - canvas_rect.left()) * sx).round() as i32;
    let py0 = ((min_y - canvas_rect.top()) * sy).round() as i32;
    let px1 = ((max_x - canvas_rect.left()) * sx).round() as i32;
    let py1 = ((max_y - canvas_rect.top()) * sy).round() as i32;

    let w = (px1 - px0).max(0) as u32;
    let h = (py1 - py0).max(0) as u32;
    if w < 4 || h < 4 {
        return None;
    }
    Some(Region {
        left: origin_x + px0,
        top: origin_y + py0,
        width: w,
        height: h,
    })
}

fn bgra_frame_to_color_image(frame: &Frame) -> ColorImage {
    let mut rgba = Vec::with_capacity(frame.width * frame.height * 4);
    for px in frame.bgra.as_chunks::<4>().0 {
        rgba.push(px[2]); // R
        rgba.push(px[1]); // G
        rgba.push(px[0]); // B
        rgba.push(255); // A
    }
    ColorImage::from_rgba_unmultiplied([frame.width, frame.height], &rgba)
}

pub struct FlybrainApp {
    active_tab: ActiveTab,

    // User configuration
    headless: bool,
    side: Side,
    capture_backend: CaptureBackend,
    no_focus_guard: bool,
    use_malecns: bool,
    neurons_path: String,
    synapses_path: String,
    config_path: String,
    synaptic_gain: f64,
    auto_homeostasis: bool,
    train_rstdp: bool,
    learning_rate: f64,
    checkpoint_path: String,
    enable_cpg: bool,
    include_movement_cpg: bool,
    enable_pose_defense: bool,
    record_gameplay: bool,
    recording_path: String,
    prior_path: String,
    cpg_path: String,

    // Character movelist & offline UDP state bridge
    movelist: CharacterMovelist,
    movelist_import_path: String,
    movelist_status: String,
    enable_udp_bridge: bool,
    bridge_addr: String,
    reaction_delay_frames: usize,

    // Running simulation handle + cached snapshot
    engine: Option<EngineHandle>,
    snapshot: TelemetrySnapshot,
    last_focus_check: Instant,
    tekken_focused: bool,

    // Background task status (connectome fetch, imitation prior, CPG extraction)
    fetch_status: Arc<Mutex<Option<String>>>,
    training_status: Arc<Mutex<Option<String>>>,

    // Interactive ROI calibrator state
    calib_target: RoiTarget,
    calib_texture: Option<egui::TextureHandle>,
    calib_img_dims: (usize, usize),
    calib_origin: (i32, i32),
    calib_drag_start: Option<Pos2>,
    calib_player_health: Option<Region>,
    calib_opponent_health: Option<Region>,
    calib_play_area: Option<Region>,
    calib_message: String,
    calib_countdown_deadline: Option<Instant>,
}

impl FlybrainApp {
    pub fn new(initial: EngineConfig) -> Self {
        let (use_malecns, neurons_path, synapses_path) = match initial.connectome {
            ConnectomeSource::Csv { neurons, synapses } => (
                true,
                neurons.to_string_lossy().to_string(),
                synapses.to_string_lossy().to_string(),
            ),
            ConnectomeSource::Synthetic => {
                let default_n = PathBuf::from("data/neurons.csv");
                let default_s = PathBuf::from("data/synapses.csv");
                let has_real = default_n.exists() && default_s.exists();
                (
                    has_real,
                    default_n.to_string_lossy().to_string(),
                    default_s.to_string_lossy().to_string(),
                )
            }
        };

        let existing_regions = RegionsConfig::from_file(&initial.config_path).ok();
        let checkpoint_path = initial
            .checkpoint_path
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "data/flybrain.ckpt.json".to_string());
        let recording_path = initial
            .record_path
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "data/human_rec.json".to_string());
        let prior_path = initial
            .prior_checkpoint_path
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "configs/prior.json".to_string());
        let cpg_path = initial
            .cpg_bank_path
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "configs/cpg.json".to_string());

        Self {
            active_tab: ActiveTab::Dashboard,
            headless: initial.headless,
            side: initial.side,
            capture_backend: initial.capture_backend,
            no_focus_guard: initial.no_focus_guard,
            use_malecns,
            neurons_path,
            synapses_path,
            config_path: initial.config_path.to_string_lossy().to_string(),
            synaptic_gain: initial.synaptic_gain,
            auto_homeostasis: true,
            train_rstdp: initial.train_rstdp,
            learning_rate: initial.learning_rate,
            checkpoint_path,
            enable_cpg: true,
            include_movement_cpg: true,
            enable_pose_defense: initial.enable_pose_defense,
            record_gameplay: false,
            recording_path,
            prior_path,
            cpg_path,
            movelist: CharacterMovelist::jun_kazama_preset(),
            movelist_import_path: String::new(),
            movelist_status: "Loaded built-in Jun Kazama preset (19 moves).".to_string(),
            enable_udp_bridge: initial.bridge_addr.is_some(),
            bridge_addr: initial
                .bridge_addr
                .unwrap_or_else(|| DEFAULT_BRIDGE_ADDR.to_string()),
            reaction_delay_frames: initial.reaction_delay_frames.max(DEFAULT_REACTION_DELAY_FRAMES),
            engine: None,
            snapshot: TelemetrySnapshot::default(),
            last_focus_check: Instant::now() - Duration::from_secs(1),
            tekken_focused: false,
            fetch_status: Arc::new(Mutex::new(None)),
            training_status: Arc::new(Mutex::new(None)),
            calib_target: RoiTarget::PlayerHealth,
            calib_texture: None,
            calib_img_dims: (0, 0),
            calib_origin: (0, 0),
            calib_drag_start: None,
            calib_player_health: existing_regions.as_ref().map(|r| r.player_health),
            calib_opponent_health: existing_regions.as_ref().map(|r| r.opponent_health),
            calib_play_area: existing_regions.as_ref().map(|r| r.play_area),
            calib_message: "Click 'Capture Desktop' (or 3s delay to switch to Tekken 8), then drag to mark each ROI.".to_string(),
            calib_countdown_deadline: None,
        }
    }

    fn build_engine_config(&self) -> EngineConfig {
        let connectome = if self.use_malecns {
            ConnectomeSource::Csv {
                neurons: PathBuf::from(&self.neurons_path),
                synapses: PathBuf::from(&self.synapses_path),
            }
        } else {
            ConnectomeSource::Synthetic
        };

        let checkpoint_path = if self.checkpoint_path.trim().is_empty() {
            None
        } else {
            Some(PathBuf::from(self.checkpoint_path.trim()))
        };
        let prior_candidate = PathBuf::from(self.prior_path.trim());
        let prior_checkpoint_path =
            if !self.prior_path.trim().is_empty() && prior_candidate.exists() {
                Some(prior_candidate)
            } else {
                None
            };
        let record_path = if self.record_gameplay && !self.recording_path.trim().is_empty() {
            Some(PathBuf::from(self.recording_path.trim()))
        } else {
            None
        };
        let cpg_candidate = PathBuf::from(self.cpg_path.trim());
        let (cpg_bank_path, cpg_bank_override) = if self.enable_cpg {
            if !self.movelist.moves.is_empty() {
                (
                    None,
                    Some(self.movelist.to_cpg_bank(self.include_movement_cpg)),
                )
            } else if !self.cpg_path.trim().is_empty() && cpg_candidate.exists() {
                (Some(cpg_candidate), None)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let bridge_addr = if self.enable_udp_bridge && !self.bridge_addr.trim().is_empty() {
            Some(self.bridge_addr.trim().to_string())
        } else {
            None
        };

        EngineConfig {
            headless: self.headless,
            side: self.side,
            no_focus_guard: self.no_focus_guard,
            config_path: PathBuf::from(&self.config_path),
            capture_backend: self.capture_backend,
            connectome,
            synaptic_gain: self.synaptic_gain,
            auto_homeostasis: self.auto_homeostasis,
            train_rstdp: self.train_rstdp,
            learning_rate: self.learning_rate,
            checkpoint_path,
            prior_checkpoint_path,
            record_path,
            cpg_bank_path,
            cpg_bank_override,
            enable_default_cpg: self.enable_cpg,
            enable_pose_defense: self.enable_pose_defense,
            bridge_addr,
            reaction_delay_frames: self.reaction_delay_frames,
            max_steps: None,
            pace_headless: true,
            ..EngineConfig::default()
        }
    }

    fn start_simulation(&mut self) {
        self.stop_simulation();
        let cfg = self.build_engine_config();
        self.engine = Some(EngineHandle::spawn(cfg));
    }

    fn stop_simulation(&mut self) {
        if let Some(mut handle) = self.engine.take() {
            handle.stop();
            self.snapshot = handle.snapshot();
        }
    }

    fn capture_desktop_for_calibrator(&mut self, ctx: &egui::Context) {
        enable_dpi_awareness();
        match grab_desktop_snapshot() {
            Ok((frame, ox, oy)) => {
                let color_img = bgra_frame_to_color_image(&frame);
                self.calib_img_dims = (frame.width, frame.height);
                self.calib_origin = (ox, oy);
                self.calib_texture = Some(ctx.load_texture(
                    "desktop_calibration_snapshot",
                    color_img,
                    egui::TextureOptions::LINEAR,
                ));
                self.calib_message = format!(
                    "Captured {}x{} desktop. Drag on the image to set {}.",
                    frame.width,
                    frame.height,
                    self.calib_target.label()
                );
            }
            Err(err) => {
                self.calib_message = format!("Capture failed: {err}");
            }
        }
    }

    fn spawn_malecns_fetch(&self) {
        let status = Arc::clone(&self.fetch_status);
        {
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some("Fetching MaleCNS v1.0 via scripts/fetch_connectome.py...".to_string());
        }
        thread::spawn(move || {
            let res = Command::new("python")
                .arg("scripts/fetch_connectome.py")
                .output();
            let msg = match res {
                Ok(out) if out.status.success() => {
                    "MaleCNS v1.0 export complete (data/neurons.csv & data/synapses.csv ready)."
                        .to_string()
                }
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    format!("Fetch exited with {}: {}", out.status, stderr.trim())
                }
                Err(err) => format!("Failed to launch python: {err}"),
            };
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(msg);
        });
    }

    fn spawn_imitation_training(&self) {
        let status = Arc::clone(&self.training_status);
        let rec_path = PathBuf::from(self.recording_path.trim());
        let prior_out = PathBuf::from(self.prior_path.trim());
        let source = if self.use_malecns {
            ConnectomeSource::Csv {
                neurons: PathBuf::from(&self.neurons_path),
                synapses: PathBuf::from(&self.synapses_path),
            }
        } else {
            ConnectomeSource::Synthetic
        };
        let lr = self.learning_rate;
        let gain = self.synaptic_gain;
        {
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some("Training imitation prior from recording...".to_string());
        }
        thread::spawn(move || {
            let msg = (|| -> Result<String, Box<dyn Error>> {
                let conn = load_connectome_from_source(&source)?;
                let rec = RecordingFile::load(&rec_path)?;
                let rep = train_imitation_prior(
                    &conn,
                    &rec,
                    ImitationConfig {
                        epochs: 3,
                        learning_rate: lr,
                        synaptic_gain: gain,
                        homeostatic_lambda: 0.02,
                    },
                    &prior_out,
                )?;
                Ok(format!(
                    "Prior saved to {} ({:.1}% -> {:.1}% agreement)",
                    prior_out.display(),
                    rep.initial_action_agreement * 100.0,
                    rep.final_action_agreement * 100.0
                ))
            })()
            .unwrap_or_else(|e| format!("Imitation failed: {e}"));
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(msg);
        });
    }

    fn spawn_cpg_extraction(&self) {
        let status = Arc::clone(&self.training_status);
        let rec_path = PathBuf::from(self.recording_path.trim());
        let cpg_out = PathBuf::from(self.cpg_path.trim());
        {
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some("Extracting CPG motifs from recording...".to_string());
        }
        thread::spawn(move || {
            let msg = (|| -> Result<String, Box<dyn Error>> {
                let rec = RecordingFile::load(&rec_path)?;
                let bank = CpgBank::extract_from_recording(&rec, 2, 6);
                bank.save(&cpg_out)?;
                Ok(format!(
                    "Extracted {} motifs -> {}",
                    bank.motifs.len(),
                    cpg_out.display()
                ))
            })()
            .unwrap_or_else(|e| format!("CPG extraction failed: {e}"));
            let mut guard = status.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(msg);
        });
    }

    fn draw_sidebar(&mut self, ui: &mut egui::Ui) {
        let is_running = self.engine.as_ref().is_some_and(|e| e.is_running());

        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("flybrain-tekken");
            ui.label(
                egui::RichText::new("Drosophila Connectome LIF Runtime")
                    .small()
                    .weak(),
            );
            ui.separator();

            // Big Start / Stop button synced with F12
            let btn_label = if is_running {
                "Stop Flybrain (F12)"
            } else {
                "Start Flybrain"
            };
            let btn_fill = if is_running {
                Color32::from_rgb(185, 50, 50)
            } else {
                Color32::from_rgb(40, 145, 75)
            };
            if ui
                .add_sized(
                    [ui.available_width(), 38.0],
                    egui::Button::new(
                        egui::RichText::new(btn_label)
                            .strong()
                            .size(15.0)
                            .color(Color32::WHITE),
                    )
                    .fill(btn_fill),
                )
                .clicked()
            {
                if is_running {
                    self.stop_simulation();
                } else {
                    self.start_simulation();
                }
            }

            if is_running && !self.headless {
                ui.add_space(4.0);
                if ui
                    .add_sized(
                        [ui.available_width(), 28.0],
                        egui::Button::new("Bind Controller: Press Start (F10)"),
                    )
                    .on_hover_text(
                        "Pulses Xbox Start on the virtual controller once TEKKEN 8 is focused (or press F10 while in TEKKEN 8).",
                    )
                    .clicked()
                {
                    if let Some(h) = self.engine.as_ref() {
                        h.request_start_pulse();
                    }
                }
            }

            ui.add_space(4.0);
            let status_color = if self.snapshot.last_error.is_some() {
                Color32::from_rgb(245, 95, 95)
            } else if self.snapshot.paused_focus {
                Color32::from_rgb(245, 190, 75)
            } else if is_running {
                Color32::from_rgb(90, 230, 130)
            } else {
                Color32::from_gray(175)
            };
            ui.colored_label(status_color, &self.snapshot.status_line);

            ui.separator();
            ui.strong("Run Mode & Side");
            ui.add_enabled_ui(!is_running, |ui| {
                ui.horizontal(|ui| {
                    ui.radio_value(&mut self.headless, true, "Headless");
                    ui.radio_value(&mut self.headless, false, "Live (Tekken 8)");
                });
            });
            ui.horizontal(|ui| {
                ui.label("Fighter:");
                ui.radio_value(&mut self.side, Side::P1, "P1 (Left)");
                ui.radio_value(&mut self.side, Side::P2, "P2 (Right)");
            });
            ui.add_enabled_ui(!is_running && !self.headless, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Capture:");
                    ui.radio_value(&mut self.capture_backend, CaptureBackend::Auto, "Auto");
                    ui.radio_value(&mut self.capture_backend, CaptureBackend::Dxgi, "DXGI");
                    ui.radio_value(&mut self.capture_backend, CaptureBackend::Gdi, "GDI");
                });
                let mut require_focus = !self.no_focus_guard;
                if ui
                    .checkbox(&mut require_focus, "Require TEKKEN 8 focus")
                    .changed()
                {
                    self.no_focus_guard = !require_focus;
                }
            });

            ui.separator();
            ui.strong("Connectome & Setup");
            let has_csv = PathBuf::from(&self.neurons_path).exists()
                && PathBuf::from(&self.synapses_path).exists();
            let has_regions = PathBuf::from(&self.config_path).exists();

            ui.add_enabled_ui(!is_running, |ui| {
                ui.radio_value(&mut self.use_malecns, false, "Synthetic (2k neurons)");
                ui.radio_value(&mut self.use_malecns, true, "MaleCNS v1.0 (11.4k real)");
            });

            ui.horizontal(|ui| {
                let (badge, col) = if has_csv {
                    ("MaleCNS CSV: Ready", Color32::from_rgb(90, 220, 125))
                } else {
                    ("MaleCNS CSV: Missing", Color32::from_rgb(240, 180, 70))
                };
                ui.colored_label(col, badge);
                if ui.small_button("Fetch").clicked() {
                    self.spawn_malecns_fetch();
                }
            });
            if let Some(msg) = self
                .fetch_status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                ui.label(egui::RichText::new(msg).small().weak());
            }

            ui.horizontal(|ui| {
                let (badge, col) = if has_regions {
                    ("ROIs: Calibrated", Color32::from_rgb(90, 220, 125))
                } else {
                    ("ROIs: Missing", Color32::from_rgb(240, 180, 70))
                };
                ui.colored_label(col, badge);
                if ui.small_button("Calibrate ROIs").clicked() {
                    self.active_tab = ActiveTab::Calibrator;
                }
            });

            let (focus_txt, focus_col) = if self.tekken_focused {
                ("Window: TEKKEN 8 Focused", Color32::from_rgb(90, 220, 125))
            } else {
                ("Window: TEKKEN 8 Not Active", Color32::from_gray(150))
            };
            ui.colored_label(focus_col, focus_txt);

            ui.separator();
            ui.strong("Neural & R-STDP Controls");
            ui.checkbox(
                &mut self.auto_homeostasis,
                "Auto-Homeostasis (15-25 Hz target)",
            )
            .on_hover_text(
                "Automatically regulates synaptic gain so MaleCNS stays responsive without seizing.",
            );
            ui.add_enabled_ui(!self.auto_homeostasis, |ui| {
                ui.add(
                    egui::Slider::new(&mut self.synaptic_gain, 0.2..=3.0)
                        .text("Synaptic Gain")
                        .fixed_decimals(2),
                );
            });
            if is_running && self.auto_homeostasis {
                ui.label(
                    egui::RichText::new(format!(
                        "Effective Gain: {:.2}",
                        self.snapshot.effective_synaptic_gain
                    ))
                    .small()
                    .color(Color32::from_rgb(120, 210, 255)),
                );
            }
            ui.checkbox(&mut self.train_rstdp, "R-STDP Plasticity (KC -> MBON)");
            ui.add(
                egui::Slider::new(&mut self.learning_rate, 0.005..=0.20)
                    .text("Learning Rate")
                    .fixed_decimals(3),
            );
            ui.horizontal(|ui| {
                ui.label("Checkpoint:");
                ui.text_edit_singleline(&mut self.checkpoint_path);
            });
            if is_running
                && ui.button("Save Checkpoint Now").clicked()
                && !self.checkpoint_path.trim().is_empty()
            {
                if let Some(handle) = self.engine.as_ref() {
                    handle.request_save_checkpoint(PathBuf::from(self.checkpoint_path.trim()));
                }
            }

            ui.separator();
            ui.strong("Combat, Movelist & Imitation");
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Movelist: {} ({})",
                        self.movelist.character,
                        self.movelist.moves.len()
                    ))
                    .small()
                    .color(Color32::from_rgb(130, 225, 165)),
                );
                if ui.small_button("Edit").clicked() {
                    self.active_tab = ActiveTab::MovelistAndBridge;
                }
            });
            if let Some(active_mv) = self.snapshot.active_cpg_motif.as_deref() {
                ui.label(
                    egui::RichText::new(format!("Active CPG: {active_mv}"))
                        .small()
                        .color(Color32::from_rgb(255, 210, 110)),
                );
            }
            ui.add_enabled_ui(!is_running, |ui| {
                ui.checkbox(&mut self.enable_cpg, "Character Movelist CPGs");
                ui.checkbox(&mut self.enable_pose_defense, "Pose / Matchup Defense");
                ui.checkbox(&mut self.record_gameplay, "Record Gameplay (on Stop)");
            });
            let has_rec = PathBuf::from(self.recording_path.trim()).exists();
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(has_rec && !is_running, egui::Button::new("Train Prior"))
                    .clicked()
                {
                    self.spawn_imitation_training();
                }
                if ui
                    .add_enabled(has_rec && !is_running, egui::Button::new("Extract CPG"))
                    .clicked()
                {
                    self.spawn_cpg_extraction();
                }
            });
            if let Some(msg) = self
                .training_status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                ui.label(egui::RichText::new(msg).small().weak());
            }

            ui.separator();
            ui.label(
                egui::RichText::new(format!("Graph: {}", self.snapshot.connectome_summary))
                    .small()
                    .weak(),
            );
            ui.label(
                egui::RichText::new(format!("Capture: {}", self.snapshot.backend_name))
                    .small()
                    .weak(),
            );
            ui.label(
                egui::RichText::new(format!("Plastic: {}", self.snapshot.plasticity_label))
                    .small()
                    .weak(),
            );
        });
    }

    fn draw_dashboard(&self, ui: &mut egui::Ui) {
        let s = &self.snapshot;

        // Top KPI strip
        ui.horizontal_wrapped(|ui| {
            let rate_col = if (5.0..=40.0).contains(&s.inst_rate_hz) {
                Color32::from_rgb(90, 230, 130)
            } else if s.inst_rate_hz > 60.0 {
                Color32::from_rgb(245, 95, 95)
            } else {
                Color32::from_rgb(245, 195, 85)
            };
            kpi_card(
                ui,
                "Firing Rate",
                &format!("{:.1} Hz", s.inst_rate_hz),
                &format!("mean {:.1} Hz", s.mean_rate_hz),
                rate_col,
            );
            let lat_col = if s.latency_ms <= FRAME_DT * 1000.0 * 0.5 {
                Color32::from_rgb(90, 230, 130)
            } else {
                Color32::from_rgb(245, 195, 85)
            };
            kpi_card(
                ui,
                "Frame Latency",
                &format!("{:.2} ms", s.latency_ms),
                &format!("max {:.2} / 16.7 ms", s.latency_max_ms),
                lat_col,
            );
            kpi_card(
                ui,
                "Looming Threat",
                &format!("{:.0}%", s.visual.looming_peak * 100.0),
                &format!(
                    "L:{:.0}% C:{:.0}% R:{:.0}%",
                    s.visual.looming_left * 100.0,
                    s.visual.looming_center * 100.0,
                    s.visual.looming_right * 100.0
                ),
                Color32::from_rgb(255, 120, 80),
            );
            kpi_card(
                ui,
                "HP / Damage",
                &format!("{:.0}% vs {:.0}%", s.self_hp * 100.0, s.opp_hp * 100.0),
                &format!(
                    "+{:.0}% dealt / -{:.0}% taken",
                    s.damage_dealt * 100.0,
                    s.damage_taken * 100.0
                ),
                Color32::from_rgb(120, 200, 255),
            );
            kpi_card(
                ui,
                "R-STDP Plasticity",
                &format!("{} updates", s.plasticity.total_reward_updates),
                &format!(
                    "R={:+.1} | |dw|={:.4}",
                    s.plasticity.cumulative_reward, s.plasticity.mean_abs_delta
                ),
                Color32::from_rgb(200, 145, 255),
            );
        });

        ui.add_space(8.0);

        // Top row: Retinotopic Fly-Vision Heatmap + Virtual Gamepad / Motor Bars
        ui.columns(2, |cols| {
            cols[0].group(|ui| {
                ui.strong("Retinotopic Fly-Vision (16x8 Optic Flow & LPLC2 Looming)");
                draw_fly_vision_heatmap(ui, s);
            });
            cols[1].group(|ui| {
                ui.strong("Descending Motor Output & Virtual Gamepad");
                draw_gamepad_and_motors(ui, s);
            });
        });

        ui.add_space(8.0);

        // Middle row: Pathway Activity Bars + 64-Neuron Spike Raster
        ui.group(|ui| {
            ui.strong("Pathway Activity (LC -> CX -> MB -> DN) & Live Spike Raster");
            ui.horizontal(|ui| {
                pathway_pill(
                    ui,
                    "LC* Visual",
                    s.lc_activity,
                    Color32::from_rgb(70, 205, 255),
                );
                pathway_pill(
                    ui,
                    "CX Central",
                    s.cx_activity,
                    Color32::from_rgb(245, 185, 70),
                );
                pathway_pill(
                    ui,
                    "MB Plastic",
                    s.mb_activity,
                    Color32::from_rgb(200, 130, 255),
                );
                pathway_pill(
                    ui,
                    "DN* Motor",
                    s.dn_activity,
                    Color32::from_rgb(80, 230, 130),
                );
            });
            ui.add_space(4.0);
            draw_spike_raster(ui, s);
        });

        ui.add_space(8.0);

        // Bottom row: HP & Looming Time-Series Trace
        ui.group(|ui| {
            ui.strong("HP, Looming Threat & Firing-Rate Trace (Last 3s)");
            draw_trace_plot(ui, s);
        });
    }

    fn draw_calibrator(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Visual ROI Calibrator");
        ui.label(&self.calib_message);

        ui.horizontal(|ui| {
            if ui.button("Capture Desktop Now").clicked() {
                self.capture_desktop_for_calibrator(ctx);
            }
            if ui.button("Capture in 3s (Alt-Tab to Tekken 8)").clicked() {
                self.calib_countdown_deadline = Some(Instant::now() + Duration::from_secs(3));
                self.calib_message = "Switching timer active: focus Tekken 8 now...".to_string();
            }
            if let Some(deadline) = self.calib_countdown_deadline {
                let rem = deadline.saturating_duration_since(Instant::now());
                ui.colored_label(
                    Color32::from_rgb(245, 195, 75),
                    format!("Capturing in {:.1}s...", rem.as_secs_f32()),
                );
            }
            ui.separator();
            let ready_to_save = self.calib_player_health.is_some()
                && self.calib_opponent_health.is_some()
                && self.calib_play_area.is_some();
            if ui
                .add_enabled(
                    ready_to_save,
                    egui::Button::new("Save configs/regions.json"),
                )
                .clicked()
            {
                let cfg = RegionsConfig {
                    player_health: self.calib_player_health.unwrap(),
                    opponent_health: self.calib_opponent_health.unwrap(),
                    play_area: self.calib_play_area.unwrap(),
                };
                match cfg.to_file(&PathBuf::from(&self.config_path)) {
                    Ok(()) => {
                        self.calib_message = format!("Saved calibration to {}", self.config_path);
                    }
                    Err(err) => {
                        self.calib_message = format!("Failed to save calibration: {err}");
                    }
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for target in [
                RoiTarget::PlayerHealth,
                RoiTarget::OpponentHealth,
                RoiTarget::PlayArea,
            ] {
                let selected = self.calib_target == target;
                let text = egui::RichText::new(target.label()).color(target.color());
                if ui.selectable_label(selected, text).clicked() {
                    self.calib_target = target;
                }
            }
        });

        ui.horizontal(|ui| {
            for (lbl, reg) in [
                ("P1 HP", self.calib_player_health),
                ("P2 HP", self.calib_opponent_health),
                ("Play Area", self.calib_play_area),
            ] {
                let summary = match reg {
                    Some(r) => format!("{lbl}: ({},{}) {}x{}", r.left, r.top, r.width, r.height),
                    None => format!("{lbl}: unset"),
                };
                ui.label(egui::RichText::new(summary).small().monospace());
                ui.separator();
            }
        });

        ui.add_space(6.0);

        if let Some(tex) = &self.calib_texture {
            let avail = ui.available_size();
            let (iw, ih) = (self.calib_img_dims.0 as f32, self.calib_img_dims.1 as f32);
            let scale = (avail.x / iw.max(1.0)).min((avail.y - 12.0).max(180.0) / ih.max(1.0));
            let draw_size = Vec2::new((iw * scale).max(120.0), (ih * scale).max(80.0));

            let (rect, response) = ui.allocate_exact_size(draw_size, Sense::drag());
            let painter = ui.painter_at(rect);
            painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );

            if response.drag_started() {
                self.calib_drag_start = response.interact_pointer_pos();
            }
            if response.dragged() {
                if let (Some(start), Some(curr)) =
                    (self.calib_drag_start, response.interact_pointer_pos())
                {
                    let live_rect = Rect::from_two_pos(start, curr).intersect(rect);
                    painter.rect_stroke(
                        live_rect,
                        CornerRadius::ZERO,
                        Stroke::new(2.0, self.calib_target.color()),
                        egui::StrokeKind::Inside,
                    );
                }
            }
            if response.drag_stopped() {
                if let (Some(start), Some(end)) = (
                    self.calib_drag_start.take(),
                    response.interact_pointer_pos(),
                ) {
                    if let Some(region) = canvas_drag_to_region(
                        rect,
                        start,
                        end,
                        self.calib_img_dims.0,
                        self.calib_img_dims.1,
                        self.calib_origin.0,
                        self.calib_origin.1,
                    ) {
                        match self.calib_target {
                            RoiTarget::PlayerHealth => {
                                self.calib_player_health = Some(region);
                                self.calib_target = RoiTarget::OpponentHealth;
                            }
                            RoiTarget::OpponentHealth => {
                                self.calib_opponent_health = Some(region);
                                self.calib_target = RoiTarget::PlayArea;
                            }
                            RoiTarget::PlayArea => {
                                self.calib_play_area = Some(region);
                            }
                        }
                    }
                }
            }

            // Draw saved ROIs on top of screenshot
            let draw_saved = |reg: Option<Region>, target: RoiTarget| {
                if let Some(r) = reg {
                    let rx0 = (r.left - self.calib_origin.0) as f32 / iw.max(1.0);
                    let ry0 = (r.top - self.calib_origin.1) as f32 / ih.max(1.0);
                    let rx1 = (r.left - self.calib_origin.0 + r.width as i32) as f32 / iw.max(1.0);
                    let ry1 = (r.top - self.calib_origin.1 + r.height as i32) as f32 / ih.max(1.0);
                    let box_rect = Rect::from_min_max(
                        Pos2::new(
                            rect.left() + rx0 * rect.width(),
                            rect.top() + ry0 * rect.height(),
                        ),
                        Pos2::new(
                            rect.left() + rx1 * rect.width(),
                            rect.top() + ry1 * rect.height(),
                        ),
                    );
                    painter.rect_stroke(
                        box_rect,
                        CornerRadius::ZERO,
                        Stroke::new(2.0, target.color()),
                        egui::StrokeKind::Inside,
                    );
                }
            };
            draw_saved(self.calib_player_health, RoiTarget::PlayerHealth);
            draw_saved(self.calib_opponent_health, RoiTarget::OpponentHealth);
            draw_saved(self.calib_play_area, RoiTarget::PlayArea);
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("No desktop snapshot captured yet. Click 'Capture Desktop Now' above.");
            });
        }
    }
}

impl eframe::App for FlybrainApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Check delayed calibration countdown
        if let Some(deadline) = self.calib_countdown_deadline {
            if Instant::now() >= deadline {
                self.calib_countdown_deadline = None;
                self.capture_desktop_for_calibrator(&ctx);
            } else {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
        }

        // Periodic Tekken 8 focus check (4 Hz)
        if self.last_focus_check.elapsed() >= Duration::from_millis(250) {
            self.tekken_focused = is_tekken_focused("TEKKEN 8");
            self.last_focus_check = Instant::now();
        }

        // Push live control updates and pull latest telemetry snapshot
        if let Some(handle) = self.engine.as_ref() {
            handle.update_controls(
                self.synaptic_gain,
                self.auto_homeostasis,
                self.train_rstdp,
                self.learning_rate,
                self.side,
            );
            self.snapshot = handle.snapshot();
            if self.snapshot.running {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }

        egui::Panel::left("flybrain_sidebar")
            .default_size(295.0)
            .resizable(true)
            .show(ui, |ui| {
                self.draw_sidebar(ui);
            });

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.active_tab,
                    ActiveTab::Dashboard,
                    "Live Neural Dashboard",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    ActiveTab::Calibrator,
                    "Visual ROI Calibrator",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    ActiveTab::MovelistAndBridge,
                    "Movelist & Offline Bridge",
                );
            });
            ui.separator();

            match self.active_tab {
                ActiveTab::Dashboard => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.draw_dashboard(ui);
                    });
                }
                ActiveTab::Calibrator => {
                    self.draw_calibrator(ui, &ctx);
                }
                ActiveTab::MovelistAndBridge => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        self.draw_movelist_and_bridge(ui);
                    });
                }
            }
        });
    }
}

impl FlybrainApp {
    fn draw_movelist_and_bridge(&mut self, ui: &mut egui::Ui) {
        let is_running = self.engine.as_ref().is_some_and(|e| e.is_running());

        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.heading("Character Movelist -> CPG Bank");
                ui.label(
                    egui::RichText::new(
                        "Import any TekkenDocs / Wavu Wiki JSON or CSV movelist (or use the built-in Jun Kazama preset). Descending motor neurons trigger tactical roles and rotate through your character's real moves.",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(6.0);

                ui.add_enabled_ui(!is_running, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("Load Jun Kazama (Built-in)").clicked() {
                            self.movelist = CharacterMovelist::jun_kazama_preset();
                            self.movelist_status = format!(
                                "Loaded built-in {} preset ({} moves).",
                                self.movelist.character,
                                self.movelist.moves.len()
                            );
                        }
                        ui.checkbox(
                            &mut self.include_movement_cpg,
                            "Include Movement CPGs (KBD / Dash-Block / SS)",
                        );
                        if ui.button("Save Compiled CPG Bank").clicked() {
                            let bank = self.movelist.to_cpg_bank(self.include_movement_cpg);
                            let path = PathBuf::from(self.cpg_path.trim());
                            match bank.save(&path) {
                                Ok(()) => {
                                    self.movelist_status = format!(
                                        "Saved {} CPG motifs to {}",
                                        bank.motifs.len(),
                                        path.display()
                                    );
                                }
                                Err(err) => {
                                    self.movelist_status = format!("Save failed: {err}");
                                }
                            }
                        }
                    });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label("Import JSON / CSV file:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.movelist_import_path)
                                .desired_width(340.0)
                                .hint_text("e.g. configs/jun_tekkendocs.json or movelist.csv"),
                        );
                        if ui.button("Import Movelist").clicked() {
                            let p = PathBuf::from(self.movelist_import_path.trim());
                            match CharacterMovelist::load_from_file(&p) {
                                Ok(ml) => {
                                    self.movelist_status = format!(
                                        "Imported {} ({} moves parsed, {} stance/unsupported skipped).",
                                        ml.character,
                                        ml.moves.len(),
                                        ml.skipped_count
                                    );
                                    self.movelist = ml;
                                }
                                Err(err) => {
                                    self.movelist_status = format!("Import failed: {err}");
                                }
                            }
                        }
                    });
                });

                ui.add_space(4.0);
                ui.colored_label(Color32::from_rgb(130, 225, 165), &self.movelist_status);
                ui.add_space(6.0);

                egui::Grid::new("movelist_table")
                    .striped(true)
                    .min_col_width(70.0)
                    .show(ui, |ui| {
                        ui.strong("Command");
                        ui.strong("Move Name");
                        ui.strong("Hit");
                        ui.strong("Startup");
                        ui.strong("On Block");
                        ui.strong("Tactical Role");
                        ui.strong("DN Ch");
                        ui.end_row();

                        for m in &self.movelist.moves {
                            ui.monospace(&m.command);
                            ui.label(&m.name);
                            ui.label(&m.hit_level);
                            ui.label(
                                m.startup
                                    .map(|v| format!("i{v}"))
                                    .unwrap_or_else(|| "-".to_string()),
                            );
                            ui.label(
                                m.on_block
                                    .map(|v| {
                                        if v > 0 {
                                            format!("+{v}")
                                        } else {
                                            v.to_string()
                                        }
                                    })
                                    .unwrap_or_else(|| "-".to_string()),
                            );
                            ui.label(m.role.label());
                            ui.label(format!("Ch {}", m.role.trigger_channel()));
                            ui.end_row();
                        }
                    });
            });

        ui.add_space(10.0);

        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.heading("Offline Tekken 8 State Bridge (Local UDP)");
                ui.label(
                    egui::RichText::new(
                        "Optional offline-only telemetry receiver. Keeps flybrain-tekken 100% free of process memory reading while letting an external Practice/UE4SS exporter stream clean frame data. Automatically falls back to Vision when no packets arrive.",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(6.0);

                ui.add_enabled_ui(!is_running, |ui| {
                    ui.checkbox(
                        &mut self.enable_udp_bridge,
                        "Enable Local UDP State Bridge (with Vision fallback)",
                    );
                    ui.horizontal(|ui| {
                        ui.label("Listen Address:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.bridge_addr)
                                .desired_width(180.0),
                        );
                    });
                    let mut delay_u32 = self.reaction_delay_frames as u32;
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Slider::new(&mut delay_u32, 0..=30)
                                    .text("Human Reaction Delay (frames)"),
                            )
                            .changed()
                        {
                            self.reaction_delay_frames = delay_u32 as usize;
                        }
                        ui.label(
                            egui::RichText::new(format!(
                                "(~{} ms — prevents bot-like 1f reactions)",
                                (self.reaction_delay_frames as f64 * 1000.0 / 60.0).round() as u32
                            ))
                            .small()
                            .weak(),
                        );
                    });
                });

                ui.add_space(4.0);
                let (b_txt, b_col) = if self.snapshot.bridge_connected {
                    (
                        format!(
                            "Bridge Status: Connected ({} packets received)",
                            self.snapshot.bridge_packets
                        ),
                        Color32::from_rgb(90, 230, 130),
                    )
                } else if self.enable_udp_bridge {
                    (
                        format!(
                            "Bridge Status: Listening on {} (using Vision fallback until packets arrive)",
                            self.bridge_addr
                        ),
                        Color32::from_rgb(245, 195, 85),
                    )
                } else {
                    (
                        "Bridge Status: Disabled (Vision-only mode)".to_string(),
                        Color32::from_gray(160),
                    )
                };
                ui.colored_label(b_col, b_txt);
            });
    }
}

fn kpi_card(ui: &mut egui::Ui, title: &str, value: &str, subtitle: &str, accent: Color32) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_min_width(135.0);
            ui.label(egui::RichText::new(title).small().weak());
            ui.label(egui::RichText::new(value).strong().size(17.0).color(accent));
            ui.label(egui::RichText::new(subtitle).small().weak());
        });
}

fn pathway_pill(ui: &mut egui::Ui, name: &str, frac: f64, color: Color32) {
    ui.vertical(|ui| {
        ui.label(
            egui::RichText::new(format!("{name}: {:.1}%", frac * 100.0))
                .small()
                .color(color),
        );
        let (rect, _) = ui.allocate_exact_size(Vec2::new(110.0, 8.0), Sense::hover());
        let p = ui.painter_at(rect);
        p.rect_filled(rect, CornerRadius::same(3), Color32::from_gray(35));
        let fill_w = (rect.width() * frac.clamp(0.0, 1.0) as f32).max(0.0);
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        p.rect_filled(fill_rect, CornerRadius::same(3), color);
    });
}

fn draw_fly_vision_heatmap(ui: &mut egui::Ui, s: &TelemetrySnapshot) {
    let desired = Vec2::new(ui.available_width().max(240.0), 148.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(15, 18, 24));

    let cw = rect.width() / OPTIC_GRID_W as f32;
    let ch = rect.height() / OPTIC_GRID_H as f32;

    for gy in 0..OPTIC_GRID_H {
        for gx in 0..OPTIC_GRID_W {
            let idx = gy * OPTIC_GRID_W + gx;
            let motion = s.visual.motion_grid[idx].clamp(0.0, 1.0);
            let loom = s.visual.looming_grid[idx].clamp(0.0, 1.0);
            let (vx, vy) = s.visual.flow_grid[idx];

            let r = (20.0 + loom * 235.0 + motion * 25.0).clamp(0.0, 255.0) as u8;
            let g = (24.0 + motion * 165.0 + loom * 70.0).clamp(0.0, 255.0) as u8;
            let b = (34.0 + motion * 215.0 * (1.0 - loom * 0.6)).clamp(0.0, 255.0) as u8;

            let cell = Rect::from_min_size(
                Pos2::new(rect.left() + gx as f32 * cw, rect.top() + gy as f32 * ch),
                Vec2::new((cw - 1.0).max(1.0), (ch - 1.0).max(1.0)),
            );
            painter.rect_filled(cell, CornerRadius::same(2), Color32::from_rgb(r, g, b));

            // Draw optical-flow tick vector when flow magnitude is non-trivial
            let mag = (vx * vx + vy * vy).sqrt();
            if mag > 0.12 {
                let c = cell.center();
                let tip = Pos2::new(c.x + vx * cw * 0.45, c.y + vy * ch * 0.45);
                painter.line_segment([c, tip], Stroke::new(1.2, Color32::from_white_alpha(200)));
            }
        }
    }

    // Visual hemifield divider line (L | R)
    let mid_x = rect.center().x;
    painter.line_segment(
        [
            Pos2::new(mid_x, rect.top()),
            Pos2::new(mid_x, rect.bottom()),
        ],
        Stroke::new(1.0, Color32::from_white_alpha(90)),
    );
}

fn draw_gamepad_and_motors(ui: &mut egui::Ui, s: &TelemetrySnapshot) {
    ui.horizontal(|ui| {
        // Virtual Xbox 360 gamepad widget
        let pad_size = Vec2::new(150.0, 148.0);
        let (rect, _) = ui.allocate_exact_size(pad_size, Sense::hover());
        draw_virtual_gamepad(ui.painter_at(rect), rect, s.motor_state);

        // 8 descending neuron motor activity bars
        ui.vertical(|ui| {
            let names = ["Fwd", "Back", "Up", "Down", "1(X)", "2(Y)", "3(A)", "4(B)"];
            for i in 0..8 {
                let val = s.motor_activity[i].clamp(0.0, 1.0) as f32;
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{:<4}", names[i]))
                            .small()
                            .monospace(),
                    );
                    let (bar, _) = ui.allocate_exact_size(
                        Vec2::new((ui.available_width() - 62.0).max(50.0), 11.0),
                        Sense::hover(),
                    );
                    let p = ui.painter_at(bar);
                    p.rect_filled(bar, CornerRadius::same(2), Color32::from_gray(32));
                    let col = if val >= 0.4 {
                        Color32::from_rgb(80, 230, 130)
                    } else {
                        Color32::from_rgb(75, 135, 195)
                    };
                    p.rect_filled(
                        Rect::from_min_size(bar.min, Vec2::new(bar.width() * val, bar.height())),
                        CornerRadius::same(2),
                        col,
                    );
                    // Threshold line at 0.40
                    let tx = bar.left() + bar.width() * 0.4;
                    p.line_segment(
                        [Pos2::new(tx, bar.top()), Pos2::new(tx, bar.bottom())],
                        Stroke::new(1.0, Color32::from_rgb(245, 195, 75)),
                    );
                    ui.label(
                        egui::RichText::new(&s.motor_labels[i])
                            .small()
                            .weak()
                            .monospace(),
                    );
                });
            }
        });
    });
}

fn draw_virtual_gamepad(painter: egui::Painter, rect: Rect, state: MotorState) {
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(20, 24, 32));
    let on = Color32::from_rgb(75, 230, 130);
    let off = Color32::from_gray(55);

    // D-pad on left half
    let dc = Pos2::new(rect.left() + 42.0, rect.center().y);
    let sz = Vec2::new(18.0, 18.0);
    let dpad = [
        (Pos2::new(dc.x, dc.y - 20.0), state.dpad_up),
        (Pos2::new(dc.x, dc.y + 20.0), state.dpad_down),
        (Pos2::new(dc.x - 20.0, dc.y), state.dpad_left),
        (Pos2::new(dc.x + 20.0, dc.y), state.dpad_right),
    ];
    for (center, active) in dpad {
        let r = Rect::from_center_size(center, sz);
        painter.rect_filled(r, CornerRadius::same(3), if active { on } else { off });
    }
    painter.circle_filled(dc, 5.0, Color32::from_gray(35));

    // Face buttons (Tekken 1=X left, 2=Y top, 3=A bottom, 4=B right)
    let fc = Pos2::new(rect.right() - 42.0, rect.center().y);
    let btns = [
        (
            Pos2::new(fc.x - 20.0, fc.y),
            "1",
            state.atk1,
            Color32::from_rgb(75, 165, 255),
        ),
        (
            Pos2::new(fc.x, fc.y - 20.0),
            "2",
            state.atk2,
            Color32::from_rgb(245, 200, 70),
        ),
        (
            Pos2::new(fc.x, fc.y + 20.0),
            "3",
            state.atk3,
            Color32::from_rgb(80, 225, 125),
        ),
        (
            Pos2::new(fc.x + 20.0, fc.y),
            "4",
            state.atk4,
            Color32::from_rgb(245, 95, 95),
        ),
    ];
    for (center, label, active, active_col) in btns {
        painter.circle_filled(center, 11.0, if active { active_col } else { off });
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::monospace(11.0),
            if active {
                Color32::BLACK
            } else {
                Color32::from_gray(200)
            },
        );
    }
}

fn draw_spike_raster(ui: &mut egui::Ui, s: &TelemetrySnapshot) {
    let desired = Vec2::new(ui.available_width().max(320.0), 132.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 14, 20));

    let dx = rect.width() / RASTER_HISTORY as f32;
    let dy = rect.height() / RASTER_NEURONS as f32;

    for (t_idx, col) in s.raster_frames.iter().enumerate() {
        let x = rect.left() + t_idx as f32 * dx;
        for (n_idx, &spiked) in col.iter().enumerate() {
            if !spiked {
                continue;
            }
            let y = rect.top() + n_idx as f32 * dy;
            let color = match s.raster_layers[n_idx] {
                RasterLayer::Sensory => Color32::from_rgb(70, 205, 255),
                RasterLayer::Central => Color32::from_rgb(245, 185, 70),
                RasterLayer::MushroomBody => Color32::from_rgb(200, 130, 255),
                RasterLayer::Motor => Color32::from_rgb(80, 230, 130),
            };
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x, y), Vec2::new(dx.max(1.5), dy.max(1.5))),
                CornerRadius::ZERO,
                color,
            );
        }
    }
}

fn draw_trace_plot(ui: &mut egui::Ui, s: &TelemetrySnapshot) {
    let desired = Vec2::new(ui.available_width().max(320.0), 100.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(12, 14, 20));

    let draw_series = |vals: &std::collections::VecDeque<f32>, scale: f32, color: Color32| {
        if vals.len() < 2 {
            return;
        }
        let step_x = rect.width() / (TRACE_HISTORY.saturating_sub(1).max(1)) as f32;
        let pts: Vec<Pos2> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let norm = (v / scale).clamp(0.0, 1.0);
                Pos2::new(
                    rect.left() + i as f32 * step_x,
                    rect.bottom() - norm * (rect.height() - 6.0) - 3.0,
                )
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.8, color)));
    };

    draw_series(&s.self_hp_trace, 1.0, Color32::from_rgb(80, 230, 130));
    draw_series(&s.opp_hp_trace, 1.0, Color32::from_rgb(245, 95, 95));
    draw_series(&s.looming_trace, 1.0, Color32::from_rgb(255, 165, 65));
    draw_series(&s.rate_trace, 50.0, Color32::from_rgb(90, 175, 255));

    ui.horizontal(|ui| {
        ui.colored_label(Color32::from_rgb(80, 230, 130), "■ Self HP");
        ui.colored_label(Color32::from_rgb(245, 95, 95), "■ Opponent HP");
        ui.colored_label(Color32::from_rgb(255, 165, 65), "■ Looming Threat");
        ui.colored_label(Color32::from_rgb(90, 175, 255), "■ Firing Rate (0-50 Hz)");
    });
}

/// Launch the native `egui`/`eframe` desktop launcher and 60 FPS neural telemetry UI.
pub fn run_desktop_ui(initial_config: EngineConfig) -> Result<(), Box<dyn Error>> {
    enable_dpi_awareness();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([920.0, 640.0])
            .with_title("flybrain-tekken — Drosophila Connectome Studio"),
        ..Default::default()
    };

    eframe::run_native(
        "flybrain-tekken",
        options,
        Box::new(move |_cc| Ok(Box::new(FlybrainApp::new(initial_config)))),
    )
    .map_err(|e| -> Box<dyn Error> { format!("eframe desktop UI failed: {e}").into() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canvas_drag_to_region_maps_scaled_coords_accurately() {
        let canvas = Rect::from_min_size(Pos2::new(100.0, 50.0), Vec2::new(960.0, 540.0));
        // 1920x1080 desktop displayed at 0.5x scale; drag (150, 70) -> (400, 80) in canvas
        // equals (100, 40) -> (600, 60) in physical pixels -> width 500, height 20
        let reg = canvas_drag_to_region(
            canvas,
            Pos2::new(150.0, 70.0),
            Pos2::new(400.0, 80.0),
            1920,
            1080,
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            reg,
            Region {
                left: 100,
                top: 40,
                width: 500,
                height: 20,
            }
        );

        // Tiny accidental 2px click must be rejected
        assert!(canvas_drag_to_region(
            canvas,
            Pos2::new(150.0, 70.0),
            Pos2::new(151.0, 71.0),
            1920,
            1080,
            0,
            0
        )
        .is_none());
    }
}
