"""
controller.py

Maps motor neuron activity to virtual Xbox controller input using
vgamepad (creates a real virtual XInput device the game sees as a
normal gamepad -- lower latency and more reliable for fighting games
than synthetic keyboard events, and avoids window-focus quirks).

Install: pip install vgamepad
(vgamepad requires installing its ViGEmBus driver once, on Windows --
see https://github.com/yannbouteiller/vgamepad for the one-time setup)

Motor neuron layout convention (matches connectome.py's synthetic
generator, and is what you'll want to preserve when swapping in a
real connectome subset of descending neurons):
  0: move_left     1: move_right
  2: move_forward  3: move_back
  4: attack_1 (left punch)     5: attack_2 (right punch)
  6: attack_3 (left kick)      7: attack_4 (right kick)
  (extend as needed -- Tekken's full input space includes crouch,
  throws, rage arts etc; start small and expand once the basic loop
  is proven out)
"""

from __future__ import annotations
import numpy as np
import vgamepad as vg


class TekkenController:
    def __init__(self, activation_threshold: float = 0.4):
        self.gamepad = vg.VX360Gamepad()
        self.threshold = activation_threshold
        # persistent stick state so movement doesn't flicker frame to frame
        self._stick_x = 0.0
        self._stick_y = 0.0

    def apply_motor_activity(self, activity: np.ndarray):
        """activity: array of length >= 8 in roughly [0,1] range, indices
        per the layout convention above."""
        move_left, move_right, move_fwd, move_back = activity[0:4]
        atk1, atk2, atk3, atk4 = activity[4:8]

        # movement: net stick position from opposing neuron pairs
        target_x = float(move_right - move_left)
        target_y = float(move_fwd - move_back)
        # light smoothing so twitchy spikes don't produce a jittery stick
        self._stick_x = 0.6 * self._stick_x + 0.4 * target_x
        self._stick_y = 0.6 * self._stick_y + 0.4 * target_y

        self.gamepad.left_joystick_float(
            x_value_float=float(np.clip(self._stick_x, -1, 1)),
            y_value_float=float(np.clip(self._stick_y, -1, 1)),
        )

        self._set_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_X, atk1)   # left punch
        self._set_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y, atk2)   # right punch
        self._set_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A, atk3)   # left kick
        self._set_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B, atk4)   # right kick

        self.gamepad.update()

    def _set_button(self, button, activity_value: float):
        if activity_value >= self.threshold:
            self.gamepad.press_button(button=button)
        else:
            self.gamepad.release_button(button=button)

    def release_all(self):
        self.gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        for b in (vg.XUSB_BUTTON.XUSB_GAMEPAD_X, vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
                  vg.XUSB_BUTTON.XUSB_GAMEPAD_A, vg.XUSB_BUTTON.XUSB_GAMEPAD_B):
            self.gamepad.release_button(button=b)
        self.gamepad.update()
