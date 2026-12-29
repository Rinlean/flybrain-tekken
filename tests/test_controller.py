import numpy as np
from control.controller import (
    MotorCommand,
    TekkenController,
    decode_motor_activity,
    is_tekken_focused,
)


def test_egocentric_approach_retreat_flips_with_side():
    act = np.array([0.8, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0])  # approach + atk1
    p1 = decode_motor_activity(act, threshold=0.4, facing_right=True)
    p2 = decode_motor_activity(act, threshold=0.4, facing_right=False)
    assert p1["dpad_right"] is True and p1["dpad_left"] is False and p1["atk1"] is True
    assert p2["dpad_left"] is True and p2["dpad_right"] is False and p2["atk1"] is True


def test_opposing_directions_resolve_cleanly():
    # Equal opposing approach/retreat cancel out; stronger vertical wins
    act = np.array([0.7, 0.7, 0.5, 0.9, 0.0, 0.0, 0.0, 0.0])
    state = decode_motor_activity(act, threshold=0.4, facing_right=True)
    assert state["dpad_left"] is False and state["dpad_right"] is False
    assert state["dpad_down"] is True and state["dpad_up"] is False


def test_dry_run_controller_works_without_vigembus():
    ctrl = TekkenController(activation_threshold=0.4, dry_run=True)
    state = ctrl.apply_motor_activity(np.zeros(8), facing_right=True)
    assert all(v is False for v in state.values())
    ctrl.release_all()
    cmd = MotorCommand()
    assert cmd.approach is False
    assert isinstance(is_tekken_focused("__unlikely_window_title_xyz__"), bool)
