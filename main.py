"""
main.py

The full loop: capture screen -> extract game state -> inject into the
fly-brain simulation as sensory current -> step the network -> read
motor neuron activity -> send controller input. Also detects damage
events (health drops) and fires a reward pulse, mirroring the
Doom-playing project's dopamine-pulse-on-damage approach.

Run `python vision/calibrate.py` first to generate configs/regions.json.

This starts against the SYNTHETIC connectome so you can validate the
whole pipeline (does a button press actually happen when health drops?
does distance tracking look sane?) before pointing it at real
connectome data, which is a much bigger lift (see connectome.py).
"""

from __future__ import annotations
import time
import numpy as np

from connectome.connectome import build_synthetic_connectome
from sim.simulation import LIFNetwork, LIFParams
from vision.capture import RegionCapture
from vision.vision import HealthTracker, health_fraction, estimate_distance
from control.controller import TekkenController

TARGET_HZ = 60
FRAME_DT = 1.0 / TARGET_HZ
REWARD_NEURON_COUNT = 10  # slice of interneurons treated as "dopaminergic"


def main():
    print("Loading connectome...")
    conn = build_synthetic_connectome(n_neurons=2000, n_synapses=40000,
                                       n_sensory=100, n_motor=8)
    sensory_idx = conn.indices_for_type_prefix("SENSORY")
    motor_idx = conn.indices_for_type_prefix("MOTOR")
    reward_idx = np.arange(len(sensory_idx), len(sensory_idx) + REWARD_NEURON_COUNT)

    net = LIFNetwork(conn.n_neurons, conn.weights, sensory_idx, motor_idx,
                      params=LIFParams())

    print("Opening capture regions (run vision/calibrate.py first if this fails)...")
    capture = RegionCapture("configs/regions.json")
    controller = TekkenController(activation_threshold=0.4)

    player_hp = HealthTracker()
    opp_hp = HealthTracker()

    print("Starting loop. Ctrl+C to stop.")
    try:
        while True:
            t0 = time.perf_counter()

            frames = capture.grab_all()
            p_frac = health_fraction(frames["player_health"])
            o_frac = health_fraction(frames["opponent_health"])
            distance = estimate_distance(frames["play_area"])

            p_smoothed, p_delta = player_hp.update(p_frac)
            o_smoothed, o_delta = opp_hp.update(o_frac)

            # --- build sensory drive ---
            # Spread three scalar signals (own health, opp health, distance)
            # across the sensory pool with simple repetition/scaling; a real
            # connectome would map these onto actual visual-field neurons
            # instead, but this is enough to validate the loop end to end.
            sensory_values = np.zeros(len(sensory_idx))
            third = len(sensory_idx) // 3
            sensory_values[:third] = p_smoothed
            sensory_values[third:2 * third] = o_smoothed
            sensory_values[2 * third:] = 1.0 - distance  # closer = more drive

            ext_input = net.inject_sensory(sensory_values * 2.0)  # scale into useful current range

            # --- reward: took damage -> aversive pulse; dealt damage -> reward pulse ---
            if p_delta < -0.02:
                ext_input = net.reward_pulse(reward_idx, magnitude=-1.5, ext=ext_input)
            if o_delta < -0.02:
                ext_input = net.reward_pulse(reward_idx, magnitude=+1.5, ext=ext_input)

            net.step(FRAME_DT, ext_input)
            motor_activity = net.read_motor()
            controller.apply_motor_activity(motor_activity)

            elapsed = time.perf_counter() - t0
            sleep_time = FRAME_DT - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("Stopping, releasing controller inputs...")
        controller.release_all()


if __name__ == "__main__":
    main()
