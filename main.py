"""
main.py

The full loop: capture screen -> extract game state -> inject into the
fly-brain simulation as sensory current -> step the network -> read
motor neuron activity -> send controller input. Also detects damage
events (health drops) and fires a reward pulse, mirroring the
Doom-playing project's dopamine-pulse-on-damage approach.

Run `python vision/calibrate.py` first to generate configs/regions.json,
or run `python main.py --headless --steps 120` to benchmark the full
pipeline offline without Tekken 8 or ViGEmBus.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np

from connectome.connectome import build_synthetic_connectome
from sim.simulation import LIFNetwork, LIFParams
from vision.vision import HealthTracker, health_fraction, estimate_distance
from control.controller import (
    TekkenController,
    is_kill_switch_pressed,
    is_tekken_focused,
)

TARGET_HZ = 60
FRAME_DT = 1.0 / TARGET_HZ
REWARD_NEURON_COUNT = 10  # interneurons labeled REWARD
CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "regions.json"


def _synthetic_frames(step_idx: int) -> dict[str, np.ndarray]:
    """Generate deterministic synthetic BGRA crops for headless execution."""
    p_cols = 100 if step_idx < 40 else 75
    o_cols = 100 if step_idx < 80 else 60

    p_bar = np.zeros((10, 100, 4), dtype=np.uint8)
    p_bar[:, :p_cols, 1] = 255

    o_bar = np.zeros((10, 100, 4), dtype=np.uint8)
    o_bar[:, 100 - o_cols:, 1] = 255

    play = np.zeros((64, 128, 4), dtype=np.uint8)
    x1 = 20 + (step_idx % 20)
    x2 = 100 - (step_idx % 20)
    play[20:50, x1:x1 + 12, :3] = 255
    play[20:50, x2 - 12:x2, :3] = 255

    return {
        "player_health": p_bar,
        "opponent_health": o_bar,
        "play_area": play,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="flybrain-tekken real-time / headless runner")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run with synthetic frames and dry-run controller (no Tekken 8 / ViGEmBus required)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of frames to run (defaults to 120 in --headless mode, infinite in live mode)",
    )
    parser.add_argument(
        "--no-focus-guard",
        action="store_true",
        help="Disable Tekken 8 foreground-window focus guard in live mode",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    max_steps = args.steps if args.steps is not None else (120 if args.headless else None)

    print("Loading connectome...")
    conn = build_synthetic_connectome(
        n_neurons=2000,
        n_synapses=40000,
        n_sensory=100,
        n_motor=8,
        n_reward=REWARD_NEURON_COUNT,
    )
    sensory_idx = conn.indices_for_type_prefix("SENSORY")
    motor_idx = conn.indices_for_type_prefix("MOTOR")
    reward_idx = conn.indices_for_type_prefix("REWARD")

    net = LIFNetwork(
        conn.n_neurons,
        conn.weights,
        sensory_idx,
        motor_idx,
        params=LIFParams(),
    )

    capture = None
    if not args.headless:
        from vision.capture import RegionCapture

        print("Opening capture regions (run vision/calibrate.py first if this fails)...")
        capture = RegionCapture(str(CONFIG_PATH))

    controller = TekkenController(activation_threshold=0.4, dry_run=args.headless)
    player_hp = HealthTracker()
    opp_hp = HealthTracker()

    if args.headless:
        print(f"Running headless for {max_steps} steps...")
    else:
        print("Starting live loop. Press F12 or Ctrl+C to stop.")

    step_idx = 0
    total_spikes = 0
    rate_sum_hz = 0.0
    frame_times_ms: list[float] = []
    was_focused = True

    try:
        while max_steps is None or step_idx < max_steps:
            if not args.headless:
                if is_kill_switch_pressed():
                    print("F12 kill-switch pressed; releasing controller inputs and exiting.")
                    break
                if not args.no_focus_guard and not is_tekken_focused():
                    if was_focused:
                        controller.release_all()
                        was_focused = False
                    time.sleep(0.05)
                    continue
                was_focused = True

            t0 = time.perf_counter()

            frames = _synthetic_frames(step_idx) if args.headless else capture.grab_all()
            p_frac = health_fraction(frames["player_health"], anchor="left")
            o_frac = health_fraction(frames["opponent_health"], anchor="right")
            distance = estimate_distance(frames["play_area"])

            p_smoothed, p_delta = player_hp.update(p_frac)
            o_smoothed, o_delta = opp_hp.update(o_frac)

            sensory_values = np.zeros(len(sensory_idx), dtype=np.float64)
            third = len(sensory_idx) // 3
            sensory_values[:third] = p_smoothed
            sensory_values[third:2 * third] = o_smoothed
            sensory_values[2 * third:] = 1.0 - distance  # closer = more drive

            ext_input = net.inject_sensory(sensory_values * 2.0)

            # took damage -> aversive pulse; dealt damage -> reward pulse
            if len(reward_idx) > 0:
                if p_delta < -0.02:
                    ext_input = net.reward_pulse(reward_idx, magnitude=-1.5, ext=ext_input)
                if o_delta < -0.02:
                    ext_input = net.reward_pulse(reward_idx, magnitude=+1.5, ext=ext_input)

            net.step(FRAME_DT, ext_input)
            motor_activity = net.read_motor()
            controller.apply_motor_activity(motor_activity, facing_right=True)

            elapsed_s = time.perf_counter() - t0
            frame_times_ms.append(elapsed_s * 1000.0)
            total_spikes += net.last_spike_count
            rate_sum_hz += net.mean_firing_rate_hz(FRAME_DT)
            step_idx += 1

            if not args.headless:
                sleep_time = FRAME_DT - elapsed_s
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("Stopping, releasing controller inputs...")
    finally:
        controller.release_all()

    if step_idx > 0:
        mean_hz = rate_sum_hz / step_idx
        mean_ms = float(np.mean(frame_times_ms))
        max_ms = float(np.max(frame_times_ms))
        print(
            f"Completed {step_idx} steps | mean firing rate: {mean_hz:.2f} Hz | "
            f"total spikes: {total_spikes} | latency: mean={mean_ms:.2f} ms, max={max_ms:.2f} ms "
            f"(budget: {FRAME_DT * 1000.0:.2f} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
