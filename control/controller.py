"""
controller.py

Maps egocentric motor neuron activity to virtual Xbox controller digital
D-pad + face button inputs using vgamepad (XInput via ViGEmBus), or runs
in `dry_run=True` mode for headless testing without ViGEmBus.

Motor neuron layout convention (matches connectome.py's synthetic
generator, and descending neuron mapping for real connectomes):
  0: approach      1: retreat
  2: up            3: down
  4: attack_1 (left punch, X)     5: attack_2 (right punch, Y)
  6: attack_3 (left kick, A)      7: attack_4 (right kick, B)
"""

from __future__ import annotations
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
import numpy as np


_USER32 = None


def _get_user32():
    """Return ctypes user32 handle with explicit 64-bit-safe argtypes/restype."""
    global _USER32
    if _USER32 is None:
        u32 = ctypes.windll.user32
        u32.GetForegroundWindow.argtypes = []
        u32.GetForegroundWindow.restype = wintypes.HWND
        u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        u32.GetWindowTextLengthW.restype = ctypes.c_int
        u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        u32.GetWindowTextW.restype = ctypes.c_int
        u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        u32.GetAsyncKeyState.restype = ctypes.c_short
        _USER32 = u32
    return _USER32


@dataclass(frozen=True)
class MotorCommand:
    approach: bool = False
    retreat: bool = False
    up: bool = False
    down: bool = False
    atk1: bool = False
    atk2: bool = False
    atk3: bool = False
    atk4: bool = False


def _resolve_pair(pos: float, neg: float, threshold: float) -> tuple[bool, bool]:
    pos_on = bool(pos >= threshold)
    neg_on = bool(neg >= threshold)
    if pos_on and neg_on:
        if pos > neg:
            return True, False
        if neg > pos:
            return False, True
        return False, False
    return pos_on, neg_on


def decode_motor_activity(
    activity: np.ndarray,
    threshold: float = 0.4,
    facing_right: bool = True,
) -> dict[str, bool]:
    """Decode 8-element egocentric motor activity into digital button states.

    `approach`/`retreat` map to `dpad_right`/`dpad_left` when `facing_right=True`
    and flip to `dpad_left`/`dpad_right` when `facing_right=False`.
    """
    if len(activity) < 8:
        raise ValueError(f"Expected at least 8 motor activities, got {len(activity)}")

    approach, retreat = _resolve_pair(float(activity[0]), float(activity[1]), threshold)
    up, down = _resolve_pair(float(activity[2]), float(activity[3]), threshold)

    if facing_right:
        dpad_right, dpad_left = approach, retreat
    else:
        dpad_left, dpad_right = approach, retreat

    return {
        "dpad_left": dpad_left,
        "dpad_right": dpad_right,
        "dpad_up": up,
        "dpad_down": down,
        "atk1": bool(activity[4] >= threshold),
        "atk2": bool(activity[5] >= threshold),
        "atk3": bool(activity[6] >= threshold),
        "atk4": bool(activity[7] >= threshold),
    }


def is_tekken_focused(window_title_substr: str = "TEKKEN 8") -> bool:
    """Return True if the Windows foreground window title contains `window_title_substr`."""
    if sys.platform != "win32":
        return False
    user32 = _get_user32()
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return False
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return False
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return window_title_substr.lower() in buf.value.lower()


def is_kill_switch_pressed(vk_code: int = 0x7B) -> bool:
    """Return True if the global kill-switch key (default: F12) is currently pressed."""
    if sys.platform != "win32":
        return False
    return bool(_get_user32().GetAsyncKeyState(vk_code) & 0x8000)


class TekkenController:
    def __init__(self, activation_threshold: float = 0.4, dry_run: bool = False):
        self.threshold = activation_threshold
        self.dry_run = dry_run
        self.last_state: dict[str, bool] = {
            "dpad_left": False,
            "dpad_right": False,
            "dpad_up": False,
            "dpad_down": False,
            "atk1": False,
            "atk2": False,
            "atk3": False,
            "atk4": False,
        }

        if dry_run:
            self.gamepad = None
            self._button_map = {}
        else:
            import vgamepad as vg

            self.gamepad = vg.VX360Gamepad()
            self._button_map = {
                "dpad_left": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT,
                "dpad_right": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
                "dpad_up": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
                "dpad_down": vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN,
                "atk1": vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
                "atk2": vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
                "atk3": vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
                "atk4": vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
            }

    def apply_motor_activity(
        self,
        activity: np.ndarray,
        facing_right: bool = True,
    ) -> dict[str, bool]:
        """Apply decoded digital D-pad and attack button states."""
        state = decode_motor_activity(
            activity,
            threshold=self.threshold,
            facing_right=facing_right,
        )
        self.last_state = state

        if self.gamepad is not None:
            for name, button in self._button_map.items():
                if state[name]:
                    self.gamepad.press_button(button=button)
                else:
                    self.gamepad.release_button(button=button)
            self.gamepad.update()

        return state

    def release_all(self) -> None:
        """Release every virtual D-pad direction and attack button."""
        for key in self.last_state:
            self.last_state[key] = False
        if self.gamepad is not None:
            for button in self._button_map.values():
                self.gamepad.release_button(button=button)
            self.gamepad.update()
