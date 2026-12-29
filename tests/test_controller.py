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


def test_scattered_indices_and_headless_cli_smoke():
    import main as app_main
    from sim.simulation import LIFNetwork, LIFParams
    import scipy.sparse as sp

    # Non-contiguous scattered sensory, reward, and motor indices must never overlap
    s_idx = np.array([1, 7, 15])
    r_idx = np.array([2, 9])
    m_idx = np.array([4, 12, 18, 19, 20, 21, 22, 23])
    net = LIFNetwork(25, sp.csr_matrix((25, 25)), s_idx, m_idx, params=LIFParams())
    ext = net.inject_sensory(np.array([1.0, 2.0, 3.0]))
    ext = net.reward_pulse(r_idx, magnitude=-1.5, ext=ext)
    assert np.allclose(ext[s_idx], [1.0, 2.0, 3.0])
    assert np.allclose(ext[r_idx], [-1.5, -1.5])

    assert app_main.main(["--headless", "--steps", "10"]) == 0
