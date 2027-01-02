use std::error::Error;

use serde::{Deserialize, Serialize};

use crate::pose::{MatchupSignals, ThrowBreak};

pub const VK_F10: i32 = 0x79;
pub const VK_F12: i32 = 0x7B;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotorState {
    pub dpad_left: bool,
    pub dpad_right: bool,
    pub dpad_up: bool,
    pub dpad_down: bool,
    pub atk1: bool,
    pub atk2: bool,
    pub atk3: bool,
    pub atk4: bool,
}

fn resolve_pair(pos: f64, neg: f64, threshold: f64) -> (bool, bool) {
    let pos_on = pos >= threshold;
    let neg_on = neg >= threshold;
    if pos_on && neg_on {
        if pos > neg {
            (true, false)
        } else if neg > pos {
            (false, true)
        } else {
            (false, false)
        }
    } else {
        (pos_on, neg_on)
    }
}

/// Decode 8-element egocentric motor activity into digital button states:
/// `0: approach, 1: retreat, 2: up, 3: down, 4..=7: atk1..=atk4`.
pub fn decode_motor_activity(
    activity: &[f64],
    threshold: f64,
    facing_right: bool,
) -> Result<MotorState, String> {
    if activity.len() < 8 {
        return Err(format!(
            "Expected at least 8 motor activities, got {}",
            activity.len()
        ));
    }

    let (approach, retreat) = resolve_pair(activity[0], activity[1], threshold);
    let (dpad_up, dpad_down) = resolve_pair(activity[2], activity[3], threshold);

    let (dpad_right, dpad_left) = if facing_right {
        (approach, retreat)
    } else {
        (retreat, approach)
    };

    Ok(MotorState {
        dpad_left,
        dpad_right,
        dpad_up,
        dpad_down,
        atk1: activity[4] >= threshold,
        atk2: activity[5] >= threshold,
        atk3: activity[6] >= threshold,
        atk4: activity[7] >= threshold,
    })
}

/// Frame-level motor decoder parameters tuned for 60 Hz Tekken 8 input semantics.
#[derive(Debug, Clone, Copy)]
pub struct MotorDecoderConfig {
    /// Rising threshold to latch a motor channel active.
    pub activate_threshold: f64,
    /// Falling threshold (hysteresis) to release a held directional channel.
    pub release_threshold: f64,
    /// Threshold on `down` above which crouch-hold triggers instead of a sidestep-down tap.
    pub crouch_hold_threshold: f64,
    /// Minimum hold duration (frames) for horizontal movement / guard once engaged.
    pub min_move_hold_frames: u8,
    /// Tap duration (frames) for sidestep up / down.
    pub sidestep_tap_frames: u8,
    /// Release cooldown (frames) after a sidestep tap.
    pub sidestep_cooldown_frames: u8,
    /// Minimum hold duration (frames) for crouch / low-guard.
    pub min_crouch_frames: u8,
    /// Minimum press duration (frames) for attack buttons so Tekken registers the press cleanly.
    pub min_attack_hold_frames: u8,
    /// Mandatory release gap (frames) between repeated presses of the same attack button.
    pub attack_cooldown_frames: u8,
    /// Frame window in which partner attack triggers (`1+2` or `3+4`) synchronize into a chord.
    pub chord_window_frames: u8,
    /// Visual looming threat `[0.0, 1.0]` above which defensive block-on-looming bias activates.
    pub looming_block_threshold: f64,
    /// Retreat/block activity boost scaled by looming threat when above threshold.
    pub looming_block_bias: f64,
}

impl Default for MotorDecoderConfig {
    fn default() -> Self {
        Self {
            activate_threshold: 0.40,
            release_threshold: 0.25,
            crouch_hold_threshold: 0.65,
            min_move_hold_frames: 6,
            sidestep_tap_frames: 4,
            sidestep_cooldown_frames: 6,
            min_crouch_frames: 10,
            min_attack_hold_frames: 3,
            attack_cooldown_frames: 2,
            chord_window_frames: 2,
            looming_block_threshold: 0.55,
            looming_block_bias: 0.50,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HorizontalLatch {
    Neutral,
    Approach { hold_left: u8 },
    Retreat { hold_left: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerticalLatch {
    Neutral,
    SidestepUp { hold_left: u8 },
    SidestepDown { hold_left: u8 },
    Crouch { hold_left: u8 },
    Cooldown { left: u8 },
}

#[derive(Debug, Clone, Copy, Default)]
struct AttackButtonLatch {
    hold_left: u8,
    cooldown_left: u8,
    elapsed_hold: u8,
}

impl AttackButtonLatch {
    fn tick_before_eval(&mut self, cooldown_frames: u8) {
        if self.hold_left > 0 {
            self.hold_left -= 1;
            if self.hold_left == 0 {
                self.elapsed_hold = 0;
                self.cooldown_left = cooldown_frames;
            }
        } else if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
        }
    }

    fn is_ready(&self) -> bool {
        self.hold_left == 0 && self.cooldown_left == 0
    }

    fn in_chord_window(&self, window: u8) -> bool {
        self.hold_left > 0 && self.elapsed_hold <= window
    }

    fn latch(&mut self, hold_frames: u8) {
        self.hold_left = hold_frames.max(1);
        self.cooldown_left = 0;
        self.elapsed_hold = 0;
    }

    fn sample_and_advance(&mut self) -> bool {
        if self.hold_left > 0 {
            self.elapsed_hold = self.elapsed_hold.saturating_add(1);
            true
        } else {
            false
        }
    }
}

/// Stateful Tekken-native motor decoder adding hysteresis, minimum hold/tap windows
/// (distinguishing sidestep taps from crouch holds), `1+2`/`3+4` chord synchronization,
/// and defensive block-on-looming bias.
#[derive(Debug, Clone)]
pub struct MotorDecoder {
    config: MotorDecoderConfig,
    horizontal: HorizontalLatch,
    vertical: VerticalLatch,
    attacks: [AttackButtonLatch; 4],
}

impl MotorDecoder {
    pub fn new(config: MotorDecoderConfig) -> Self {
        Self {
            config,
            horizontal: HorizontalLatch::Neutral,
            vertical: VerticalLatch::Neutral,
            attacks: [AttackButtonLatch::default(); 4],
        }
    }

    pub fn config(&self) -> MotorDecoderConfig {
        self.config
    }

    pub fn reset(&mut self) {
        self.horizontal = HorizontalLatch::Neutral;
        self.vertical = VerticalLatch::Neutral;
        self.attacks = [AttackButtonLatch::default(); 4];
    }

    #[inline]
    fn sanitize(val: f64) -> f64 {
        if val.is_finite() {
            val
        } else {
            0.0
        }
    }

    pub fn decode_step(
        &mut self,
        activity: &[f64],
        facing_right: bool,
        looming_threat: f64,
    ) -> Result<MotorState, String> {
        if activity.len() < 8 {
            return Err(format!(
                "Expected at least 8 motor activities, got {}",
                activity.len()
            ));
        }

        let cfg = self.config;
        let loom = if looming_threat.is_finite() {
            looming_threat.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let looming_active = loom >= cfg.looming_block_threshold;

        let mut eff_approach = Self::sanitize(activity[0]);
        let mut eff_retreat = Self::sanitize(activity[1]);
        if looming_active {
            eff_retreat += cfg.looming_block_bias * loom;
            eff_approach *= 1.0 - 0.6 * loom;
        }

        // 1. Horizontal egocentric latch (approach / retreat-block)
        let move_hold = cfg.min_move_hold_frames.max(1);
        let (approach, retreat) = match self.horizontal {
            HorizontalLatch::Approach { hold_left } => {
                if looming_active
                    && eff_retreat >= cfg.activate_threshold
                    && eff_retreat > eff_approach
                {
                    self.horizontal = HorizontalLatch::Retreat {
                        hold_left: move_hold,
                    };
                    (false, true)
                } else if hold_left > 1 {
                    self.horizontal = HorizontalLatch::Approach {
                        hold_left: hold_left - 1,
                    };
                    (true, false)
                } else if eff_approach >= cfg.release_threshold && eff_approach >= eff_retreat {
                    self.horizontal = HorizontalLatch::Approach { hold_left: 1 };
                    (true, false)
                } else {
                    let (a, r) = resolve_pair(eff_approach, eff_retreat, cfg.activate_threshold);
                    self.horizontal = if r {
                        HorizontalLatch::Retreat {
                            hold_left: move_hold,
                        }
                    } else if a {
                        HorizontalLatch::Approach {
                            hold_left: move_hold,
                        }
                    } else {
                        HorizontalLatch::Neutral
                    };
                    (a, r)
                }
            }
            HorizontalLatch::Retreat { hold_left } => {
                if hold_left > 1 {
                    self.horizontal = HorizontalLatch::Retreat {
                        hold_left: hold_left - 1,
                    };
                    (false, true)
                } else if eff_retreat >= cfg.release_threshold && eff_retreat >= eff_approach {
                    self.horizontal = HorizontalLatch::Retreat { hold_left: 1 };
                    (false, true)
                } else {
                    let (a, r) = resolve_pair(eff_approach, eff_retreat, cfg.activate_threshold);
                    self.horizontal = if a {
                        HorizontalLatch::Approach {
                            hold_left: move_hold,
                        }
                    } else if r {
                        HorizontalLatch::Retreat {
                            hold_left: move_hold,
                        }
                    } else {
                        HorizontalLatch::Neutral
                    };
                    (a, r)
                }
            }
            HorizontalLatch::Neutral => {
                let (a, r) = resolve_pair(eff_approach, eff_retreat, cfg.activate_threshold);
                self.horizontal = if a {
                    HorizontalLatch::Approach {
                        hold_left: move_hold,
                    }
                } else if r {
                    HorizontalLatch::Retreat {
                        hold_left: move_hold,
                    }
                } else {
                    HorizontalLatch::Neutral
                };
                (a, r)
            }
        };

        let (dpad_right, dpad_left) = if facing_right {
            (approach, retreat)
        } else {
            (retreat, approach)
        };

        // 2. Vertical latch (sidestep taps with cooldown vs. strong crouch hold)
        let up_val = Self::sanitize(activity[2]);
        let down_val = Self::sanitize(activity[3]);
        let tap_frames = cfg.sidestep_tap_frames.max(1);
        let crouch_frames = cfg.min_crouch_frames.max(1);

        let (dpad_up, dpad_down) = match self.vertical {
            VerticalLatch::SidestepUp { hold_left } => {
                if hold_left > 1 {
                    self.vertical = VerticalLatch::SidestepUp {
                        hold_left: hold_left - 1,
                    };
                } else if cfg.sidestep_cooldown_frames > 0 {
                    self.vertical = VerticalLatch::Cooldown {
                        left: cfg.sidestep_cooldown_frames,
                    };
                } else {
                    self.vertical = VerticalLatch::Neutral;
                }
                (true, false)
            }
            VerticalLatch::SidestepDown { hold_left } => {
                if down_val >= cfg.crouch_hold_threshold && down_val > up_val {
                    self.vertical = VerticalLatch::Crouch {
                        hold_left: crouch_frames,
                    };
                } else if hold_left > 1 {
                    self.vertical = VerticalLatch::SidestepDown {
                        hold_left: hold_left - 1,
                    };
                } else if cfg.sidestep_cooldown_frames > 0 {
                    self.vertical = VerticalLatch::Cooldown {
                        left: cfg.sidestep_cooldown_frames,
                    };
                } else {
                    self.vertical = VerticalLatch::Neutral;
                }
                (false, true)
            }
            VerticalLatch::Crouch { hold_left } => {
                if hold_left > 1 {
                    self.vertical = VerticalLatch::Crouch {
                        hold_left: hold_left - 1,
                    };
                    (false, true)
                } else if down_val >= cfg.release_threshold && down_val >= up_val {
                    self.vertical = VerticalLatch::Crouch { hold_left: 1 };
                    (false, true)
                } else {
                    self.vertical = VerticalLatch::Neutral;
                    (false, false)
                }
            }
            VerticalLatch::Cooldown { left } => {
                if left > 1 {
                    self.vertical = VerticalLatch::Cooldown { left: left - 1 };
                } else {
                    self.vertical = VerticalLatch::Neutral;
                }
                (false, false)
            }
            VerticalLatch::Neutral => {
                let (up_on, down_on) = resolve_pair(up_val, down_val, cfg.activate_threshold);
                if up_on {
                    self.vertical = if tap_frames > 1 {
                        VerticalLatch::SidestepUp {
                            hold_left: tap_frames - 1,
                        }
                    } else if cfg.sidestep_cooldown_frames > 0 {
                        VerticalLatch::Cooldown {
                            left: cfg.sidestep_cooldown_frames,
                        }
                    } else {
                        VerticalLatch::Neutral
                    };
                    (true, false)
                } else if down_on {
                    if down_val >= cfg.crouch_hold_threshold {
                        self.vertical = VerticalLatch::Crouch {
                            hold_left: crouch_frames,
                        };
                    } else {
                        self.vertical = if tap_frames > 1 {
                            VerticalLatch::SidestepDown {
                                hold_left: tap_frames - 1,
                            }
                        } else if cfg.sidestep_cooldown_frames > 0 {
                            VerticalLatch::Cooldown {
                                left: cfg.sidestep_cooldown_frames,
                            }
                        } else {
                            VerticalLatch::Neutral
                        };
                    }
                    (false, true)
                } else {
                    (false, false)
                }
            }
        };

        // 3. Attack buttons with pulse/cooldown + 1+2 / 3+4 chord synchronization
        let atk_hold = cfg.min_attack_hold_frames.max(1);
        for btn in &mut self.attacks {
            btn.tick_before_eval(cfg.attack_cooldown_frames);
        }

        for &(i, j) in &[(0usize, 1usize), (2usize, 3usize)] {
            let want_i = Self::sanitize(activity[4 + i]) >= cfg.activate_threshold;
            let want_j = Self::sanitize(activity[4 + j]) >= cfg.activate_threshold;
            let ready_i = self.attacks[i].is_ready();
            let ready_j = self.attacks[j].is_ready();

            if ready_i && ready_j && want_i && want_j {
                self.attacks[i].latch(atk_hold);
                self.attacks[j].latch(atk_hold);
            } else {
                if ready_i && want_i {
                    self.attacks[i].latch(atk_hold);
                    if self.attacks[j].in_chord_window(cfg.chord_window_frames) {
                        self.attacks[j].hold_left = self.attacks[j].hold_left.max(atk_hold);
                    }
                }
                if ready_j && want_j {
                    self.attacks[j].latch(atk_hold);
                    if self.attacks[i].in_chord_window(cfg.chord_window_frames) {
                        self.attacks[i].hold_left = self.attacks[i].hold_left.max(atk_hold);
                    }
                }
            }
        }

        let atk1 = self.attacks[0].sample_and_advance();
        let atk2 = self.attacks[1].sample_and_advance();
        let atk3 = self.attacks[2].sample_and_advance();
        let atk4 = self.attacks[3].sample_and_advance();

        Ok(MotorState {
            dpad_left,
            dpad_right,
            dpad_up,
            dpad_down,
            atk1,
            atk2,
            atk3,
            atk4,
        })
    }
}

/// Apply Phase 5 High/Mid/Low & Throw defense reflexes derived from 2D pose matchup signals:
/// - Throw startup -> tech with `1`, `2`, or `1+2`
/// - Reactable low threat -> crouch-guard (`d/b`)
/// - High string follow-up -> duck (`d`)
pub fn apply_matchup_defense_reflex(
    mut base: MotorState,
    sig: &MatchupSignals,
    facing_right: bool,
) -> MotorState {
    match sig.throw_break {
        ThrowBreak::Break1 => {
            base.atk1 = true;
            return base;
        }
        ThrowBreak::Break2 => {
            base.atk2 = true;
            return base;
        }
        ThrowBreak::Break12 => {
            base.atk1 = true;
            base.atk2 = true;
            return base;
        }
        ThrowBreak::None => {}
    }

    if sig.low_threat >= 0.55 {
        base.dpad_down = true;
        base.dpad_up = false;
        if facing_right {
            base.dpad_left = true;
            base.dpad_right = false;
        } else {
            base.dpad_right = true;
            base.dpad_left = false;
        }
    } else if sig.string_starter_active && sig.high_threat >= 0.65 {
        base.dpad_down = true;
        base.dpad_up = false;
    }

    base
}

fn normalize_window_title(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub(crate) fn window_title_matches(actual_title: &str, expected_substr: &str) -> bool {
    let needle = normalize_window_title(expected_substr);
    if needle.is_empty() {
        return false;
    }
    normalize_window_title(actual_title).contains(&needle)
}

/// Return true if the Windows foreground window title contains `window_title_substr`
/// (case-insensitive, ignoring punctuation/trademark symbols and spaces — e.g. matches `TEKKEN™8` against `TEKKEN 8`).
pub fn is_tekken_focused(window_title_substr: &str) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW,
        };
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_invalid() {
                return false;
            }
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return false;
            }
            let mut buf = vec![0u16; (len + 1) as usize];
            let copied = GetWindowTextW(hwnd, &mut buf);
            if copied <= 0 {
                return false;
            }
            let title = String::from_utf16_lossy(&buf[..copied as usize]);
            window_title_matches(&title, window_title_substr)
        }
    }
    #[cfg(not(windows))]
    {
        let _ = window_title_substr;
        false
    }
}

/// Return true if the global kill-switch key (default `VK_F12`) is currently pressed.
pub fn is_kill_switch_pressed(vk_code: i32) -> bool {
    #[cfg(windows)]
    {
        use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        unsafe { (GetAsyncKeyState(vk_code) as u16 & 0x8000) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = vk_code;
        false
    }
}

#[cfg(windows)]
struct VigemGamepad {
    target: vigem_client::Xbox360Wired<vigem_client::Client>,
}

#[cfg(windows)]
impl VigemGamepad {
    fn connect() -> Result<Self, Box<dyn Error>> {
        let client = vigem_client::Client::connect()?;
        let mut target =
            vigem_client::Xbox360Wired::new(client, vigem_client::TargetId::XBOX360_WIRED);
        target.plugin()?;
        target.wait_ready()?;
        Ok(Self { target })
    }

    fn send(&mut self, state: MotorState) {
        use vigem_client::{XButtons, XGamepad};
        let mut bits = 0u16;
        if state.dpad_up {
            bits |= XButtons::UP;
        }
        if state.dpad_down {
            bits |= XButtons::DOWN;
        }
        if state.dpad_left {
            bits |= XButtons::LEFT;
        }
        if state.dpad_right {
            bits |= XButtons::RIGHT;
        }
        if state.atk1 {
            bits |= XButtons::X;
        }
        if state.atk2 {
            bits |= XButtons::Y;
        }
        if state.atk3 {
            bits |= XButtons::A;
        }
        if state.atk4 {
            bits |= XButtons::B;
        }
        let report = XGamepad {
            buttons: XButtons { raw: bits },
            ..Default::default()
        };
        let _ = self.target.update(&report);
    }

    fn send_start(&mut self, pressed: bool) {
        use vigem_client::{XButtons, XGamepad};
        let report = XGamepad {
            buttons: XButtons {
                raw: if pressed { XButtons::START } else { 0 },
            },
            ..Default::default()
        };
        let _ = self.target.update(&report);
    }
}

pub struct TekkenController {
    decoder: MotorDecoder,
    last_state: MotorState,
    #[cfg(windows)]
    gamepad: Option<VigemGamepad>,
}

impl TekkenController {
    pub fn new(activation_threshold: f64, dry_run: bool) -> Result<Self, Box<dyn Error>> {
        let cfg = MotorDecoderConfig {
            activate_threshold: activation_threshold,
            release_threshold: (activation_threshold * 0.625).clamp(0.05, activation_threshold),
            ..MotorDecoderConfig::default()
        };
        Self::with_decoder_config(cfg, dry_run)
    }

    pub fn with_decoder_config(
        decoder_config: MotorDecoderConfig,
        dry_run: bool,
    ) -> Result<Self, Box<dyn Error>> {
        #[cfg(windows)]
        let gamepad = if dry_run {
            None
        } else {
            Some(VigemGamepad::connect()?)
        };

        #[cfg(not(windows))]
        if !dry_run {
            return Err("Live ViGEmBus controller is only supported on Windows".into());
        }

        Ok(Self {
            decoder: MotorDecoder::new(decoder_config),
            last_state: MotorState::default(),
            #[cfg(windows)]
            gamepad,
        })
    }

    pub fn decode_motor_activity_with_looming(
        &mut self,
        activity: &[f64],
        facing_right: bool,
        looming_threat: f64,
    ) -> Result<MotorState, String> {
        self.decoder
            .decode_step(activity, facing_right, looming_threat)
    }

    pub fn send_motor_state(&mut self, state: MotorState) {
        #[cfg(windows)]
        if let Some(gp) = self.gamepad.as_mut() {
            gp.send(state);
        }
        self.last_state = state;
    }

    pub fn send_start_button(&mut self, pressed: bool) {
        #[cfg(windows)]
        if let Some(gp) = self.gamepad.as_mut() {
            gp.send_start(pressed);
        }
        if !pressed {
            self.last_state = MotorState::default();
        }
    }

    pub fn apply_motor_activity(
        &mut self,
        activity: &[f64],
        facing_right: bool,
    ) -> Result<MotorState, String> {
        self.apply_motor_activity_with_looming(activity, facing_right, 0.0)
    }

    pub fn apply_motor_activity_with_looming(
        &mut self,
        activity: &[f64],
        facing_right: bool,
        looming_threat: f64,
    ) -> Result<MotorState, String> {
        let state = self
            .decoder
            .decode_step(activity, facing_right, looming_threat)?;
        self.last_state = state;
        #[cfg(windows)]
        if let Some(gp) = self.gamepad.as_mut() {
            gp.send(state);
        }
        Ok(state)
    }

    pub fn release_all(&mut self) {
        self.decoder.reset();
        self.last_state = MotorState::default();
        #[cfg(windows)]
        if let Some(gp) = self.gamepad.as_mut() {
            gp.send(MotorState::default());
        }
    }

    pub fn last_state(&self) -> MotorState {
        self.last_state
    }
}

impl Drop for TekkenController {
    fn drop(&mut self) {
        self.release_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_egocentric_approach_retreat_flips_with_side() {
        let act = [0.8, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0];
        let p1 = decode_motor_activity(&act, 0.4, true).unwrap();
        let p2 = decode_motor_activity(&act, 0.4, false).unwrap();
        assert!(p1.dpad_right && !p1.dpad_left && p1.atk1);
        assert!(p2.dpad_left && !p2.dpad_right && p2.atk1);
    }

    #[test]
    fn test_opposing_directions_resolve_cleanly() {
        let act = [0.7, 0.7, 0.5, 0.9, 0.0, 0.0, 0.0, 0.0];
        let state = decode_motor_activity(&act, 0.4, true).unwrap();
        assert!(!state.dpad_left && !state.dpad_right);
        assert!(state.dpad_down && !state.dpad_up);
    }

    #[test]
    fn test_short_slice_errors_and_nan_is_inactive() {
        assert!(decode_motor_activity(&[0.5, 0.5, 0.5, 0.5], 0.4, true).is_err());

        let nan_act = [f64::NAN; 8];
        let state = decode_motor_activity(&nan_act, 0.4, true).unwrap();
        assert_eq!(state, MotorState::default());
    }

    #[test]
    fn test_dry_run_controller_works_without_vigembus() {
        let mut ctrl = TekkenController::new(0.4, true).unwrap();
        let state = ctrl.apply_motor_activity(&[0.0; 8], true).unwrap();
        assert_eq!(state, MotorState::default());
        ctrl.release_all();
        assert_eq!(ctrl.last_state(), MotorState::default());
        assert!(!is_tekken_focused("__unlikely_window_title_xyz__"));
        assert!(window_title_matches("TEKKEN\u{2122}8  ", "TEKKEN 8"));
        assert!(window_title_matches("TEKKEN 8", "TEKKEN 8"));
        assert!(!window_title_matches("flybrain-tekken - Arke", "TEKKEN 8"));
    }

    #[test]
    fn test_motor_decoder_sidestep_tap_vs_crouch_hold() {
        let cfg = MotorDecoderConfig {
            sidestep_tap_frames: 3,
            sidestep_cooldown_frames: 2,
            min_crouch_frames: 6,
            crouch_hold_threshold: 0.65,
            ..MotorDecoderConfig::default()
        };
        let mut dec = MotorDecoder::new(cfg);

        // Moderate down (0.50 < 0.65) -> crisp 3-frame sidestep-down tap followed by cooldown release
        let mod_down = [0.0, 0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.0];
        let tap_seq: Vec<bool> = (0..6)
            .map(|_| dec.decode_step(&mod_down, true, 0.0).unwrap().dpad_down)
            .collect();
        assert_eq!(
            tap_seq,
            vec![true, true, true, false, false, true],
            "expected 3-frame tap, 2-frame cooldown, then next tap"
        );

        // Strong down (0.80 >= 0.65) -> sustained crouch hold even if input drops briefly
        dec.reset();
        let strong_down = [0.0, 0.0, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0];
        let zero = [0.0; 8];
        assert!(dec.decode_step(&strong_down, true, 0.0).unwrap().dpad_down);
        for _ in 0..5 {
            assert!(
                dec.decode_step(&zero, true, 0.0).unwrap().dpad_down,
                "crouch must stay latched for min_crouch_frames"
            );
        }
        assert!(
            !dec.decode_step(&zero, true, 0.0).unwrap().dpad_down,
            "crouch should release after min_crouch_frames when input is 0"
        );
    }

    #[test]
    fn test_motor_decoder_attack_pulse_and_chord_synchronization() {
        let cfg = MotorDecoderConfig {
            min_attack_hold_frames: 3,
            attack_cooldown_frames: 2,
            chord_window_frames: 2,
            ..MotorDecoderConfig::default()
        };
        let mut dec = MotorDecoder::new(cfg);

        // Sustained atk1 must pulse (3 on, 2 off, 3 on) instead of sticking down forever
        let hold_atk1 = [0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0];
        let seq: Vec<bool> = (0..8)
            .map(|_| dec.decode_step(&hold_atk1, true, 0.0).unwrap().atk1)
            .collect();
        assert_eq!(seq, vec![true, true, true, false, false, true, true, true]);

        // Staggered 1 then 2 within chord_window_frames -> synchronized 1+2 chord for 3 frames
        dec.reset();
        let only_1 = [0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0];
        let only_2 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0];
        let zero = [0.0; 8];
        let f0 = dec.decode_step(&only_1, true, 0.0).unwrap();
        assert!(f0.atk1 && !f0.atk2);
        let f1 = dec.decode_step(&only_2, true, 0.0).unwrap();
        let f2 = dec.decode_step(&zero, true, 0.0).unwrap();
        let f3 = dec.decode_step(&zero, true, 0.0).unwrap();
        assert!(f1.atk1 && f1.atk2, "frame 1 should emit 1+2 chord");
        assert!(f2.atk1 && f2.atk2, "frame 2 should hold 1+2 chord");
        assert!(f3.atk1 && f3.atk2, "frame 3 should hold 1+2 chord");
    }

    #[test]
    fn test_motor_decoder_block_on_looming_bias_flips_egocentrically() {
        let mut dec = MotorDecoder::new(MotorDecoderConfig::default());
        let approach = [0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        // On P1 (facing right), strong looming overrides mild approach into back/block (dpad_left)
        let s_p1 = dec.decode_step(&approach, true, 0.90).unwrap();
        assert!(
            s_p1.dpad_left && !s_p1.dpad_right,
            "P1 should block left on strong looming, got {s_p1:?}"
        );

        // On P2 (facing left), strong looming blocks right (dpad_right)
        dec.reset();
        let s_p2 = dec.decode_step(&approach, false, 0.90).unwrap();
        assert!(
            s_p2.dpad_right && !s_p2.dpad_left,
            "P2 should block right on strong looming, got {s_p2:?}"
        );
    }

    #[test]
    fn test_matchup_defense_reflex_handles_low_high_and_throw_breaks() {
        let base = MotorState {
            dpad_right: true,
            ..MotorState::default()
        };

        // Low threat -> crouch-block egocentrically (d+left on P1, d+right on P2)
        let low_sig = MatchupSignals {
            low_threat: 0.8,
            ..MatchupSignals::default()
        };
        let p1_low = apply_matchup_defense_reflex(base, &low_sig, true);
        assert!(p1_low.dpad_down && p1_low.dpad_left && !p1_low.dpad_right);
        let p2_low = apply_matchup_defense_reflex(base, &low_sig, false);
        assert!(p2_low.dpad_down && p2_low.dpad_right && !p2_low.dpad_left);

        // Throw break 1+2 pulses atk1 + atk2
        let throw_sig = MatchupSignals {
            throw_break: ThrowBreak::Break12,
            ..MatchupSignals::default()
        };
        let brk = apply_matchup_defense_reflex(MotorState::default(), &throw_sig, true);
        assert!(brk.atk1 && brk.atk2);

        // High string follow-up triggers duck
        let high_sig = MatchupSignals {
            string_starter_active: true,
            high_threat: 0.8,
            ..MatchupSignals::default()
        };
        let duck = apply_matchup_defense_reflex(MotorState::default(), &high_sig, true);
        assert!(duck.dpad_down);
    }
}
