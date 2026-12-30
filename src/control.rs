use std::error::Error;

pub const VK_F12: i32 = 0x7B;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

/// Return true if the Windows foreground window title contains `window_title_substr` (case-insensitive).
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
            title
                .to_ascii_lowercase()
                .contains(&window_title_substr.to_ascii_lowercase())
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
}

pub struct TekkenController {
    threshold: f64,
    last_state: MotorState,
    #[cfg(windows)]
    gamepad: Option<VigemGamepad>,
}

impl TekkenController {
    pub fn new(activation_threshold: f64, dry_run: bool) -> Result<Self, Box<dyn Error>> {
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
            threshold: activation_threshold,
            last_state: MotorState::default(),
            #[cfg(windows)]
            gamepad,
        })
    }

    pub fn apply_motor_activity(
        &mut self,
        activity: &[f64],
        facing_right: bool,
    ) -> Result<MotorState, String> {
        let state = decode_motor_activity(activity, self.threshold, facing_right)?;
        self.last_state = state;
        #[cfg(windows)]
        if let Some(gp) = self.gamepad.as_mut() {
            gp.send(state);
        }
        Ok(state)
    }

    pub fn release_all(&mut self) {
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
    }
}
