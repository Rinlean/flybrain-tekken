"""
simulation.py

A leaky integrate-and-fire (LIF) simulator that runs the connectome's
neurons forward in time, one game-frame-tick at a time. This is the same
broad approach the Doom/Mario/Beat Saber hobbyist projects used: real
connectivity structure, simplified point-neuron dynamics (nobody is
running full compartmental Hodgkin-Huxley models on 166k neurons in
real time on a gaming PC).

Design notes:
  - Runs on scipy sparse matrices; this comfortably handles connectomes
    up to a few hundred thousand neurons / tens of millions of synapses
    per step on a modern CPU, since each step is one sparse matrix-vector
    product. If you outgrow this, the same update rule ports directly to
    a GPU sparse tensor (torch.sparse) with minimal changes.
  - "Reward" is modeled as a transient depolarizing pulse to designated
    reward/dopamine-like neurons, matching the Doom project's approach
    (pulse two dopaminergic neurons on taking damage). This is NOT real
    synaptic plasticity/learning -- it's a way to bias behavior after the
    fact by exciting neurons that (in the fly) modulate persistent state.
    True learning would require a proper plasticity rule; treat this as
    a v1 shortcut, not a claim about how real fly learning works.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from dataclasses import dataclass, field


@dataclass
class LIFParams:
    tau_mem: float = 0.02        # membrane time constant (s)
    v_rest: float = 0.0
    v_threshold: float = 1.0
    v_reset: float = 0.0
    refractory_steps: int = 2
    synaptic_gain: float = 1.0   # scales connectome weights -> instantaneous PSP jump
    input_gain: float = 100.0    # scales continuous sensory drive -> current
    substeps: int = 16           # internal sub-steps per frame (~1 ms at 60 Hz)

    # Tuning notes:
    # - synaptic_gain: a spike from a neuron with weight w delivers an
    #   instantaneous voltage jump of w * synaptic_gain to each postsynaptic
    #   neuron. With v_threshold=1.0 and normalized connectome weights,
    #   a handful of simultaneously-active presynaptic neurons should be
    #   enough to fire a downstream neuron -- if nothing downstream of
    #   your sensory layer ever spikes, raise this first.
    # - input_gain: for a constant continuous drive d, this neuron's
    #   steady-state voltage is v_ss = d * tau_mem (standard LIF fixed
    #   point). With tau_mem=0.02 and v_threshold=1.0, you need d >= 50 to
    #   spike at all. sensory injection is scaled by ~2.0 in main.py
    #   before input_gain is applied, so input_gain=100 -> drive up to 200.


class LIFNetwork:
    def __init__(self, n_neurons: int, weights: sp.csr_matrix,
                 sensory_idx: np.ndarray, motor_idx: np.ndarray,
                 params: LIFParams | None = None):
        self.n = n_neurons
        self.W = weights.tocsr()
        self.sensory_idx = sensory_idx
        self.motor_idx = motor_idx
        self.p = params or LIFParams()

        self.v = np.full(self.n, self.p.v_rest, dtype=np.float64)
        self.refractory = np.zeros(self.n, dtype=np.int32)
        self.spikes = np.zeros(self.n, dtype=bool)
        self.last_spike_count = 0

        # rolling motor "activity" so a single frame's spikes don't cause
        # jittery on/off button mashing -- exponential moving average
        self.motor_activity = np.zeros(len(motor_idx), dtype=np.float64)
        self.motor_ema_alpha = 0.3

    def step(self, dt: float, external_input: np.ndarray | None = None) -> np.ndarray:
        """Advance the network by one frame, using `p.substeps` internal steps
        of `dt / p.substeps` (~1 ms at 60 Hz with substeps=16).

        external_input: shape (n,) additive CONTINUOUS current injected
        this frame (typically nonzero only at sensory indices, and meant
        to represent a sustained drive like "opponent health is low" that
        persists across frames). Pass None for no external drive.

        Synaptic input from other neurons' spikes is handled separately
        as an instantaneous voltage jump (a standard simple current-based
        synapse model) rather than being integrated through the leaky
        dv/dt alongside external_input.

        Returns: boolean array of neurons that spiked at least once during
        this frame, shape (n,).
        """
        p = self.p
        substeps = max(1, int(p.substeps))
        sub_dt = dt / substeps
        drive = external_input * p.input_gain if external_input is not None else 0.0

        frame_spikes = np.zeros(self.n, dtype=bool)
        total_spikes = 0

        for _ in range(substeps):
            not_refractory = self.refractory <= 0
            self.refractory = np.maximum(self.refractory - 1, 0)

            # 1) synaptic input from previous substep's spikes -> instantaneous PSP jump
            if np.any(self.spikes):
                syn_input = self.spikes.astype(np.float64) @ self.W  # (n,) row-vec * (n,n)
                syn_input = np.asarray(syn_input).ravel() * p.synaptic_gain
                self.v = np.where(not_refractory, self.v + syn_input, self.v)

            # 2) leaky integration of continuous external drive (Euler step)
            dv = (-(self.v - p.v_rest) / p.tau_mem + drive) * sub_dt
            self.v = np.where(not_refractory, self.v + dv, self.v)

            self.spikes = (self.v >= p.v_threshold) & not_refractory
            self.v = np.where(self.spikes, p.v_reset, self.v)
            self.refractory = np.where(self.spikes, p.refractory_steps, self.refractory)

            frame_spikes |= self.spikes
            total_spikes += int(np.count_nonzero(self.spikes))

        self.last_spike_count = total_spikes

        motor_spikes = frame_spikes[self.motor_idx].astype(np.float64)
        self.motor_activity = (self.motor_ema_alpha * motor_spikes
                               + (1.0 - self.motor_ema_alpha) * self.motor_activity)

        return frame_spikes

    def mean_firing_rate_hz(self, dt: float) -> float:
        """Estimated population mean firing rate (Hz) over the last frame."""
        if self.n == 0 or dt <= 0.0:
            return 0.0
        return float(self.last_spike_count) / (self.n * dt)

    def inject_sensory(self, values: np.ndarray) -> np.ndarray:
        """Build an external_input array with `values` (same length as
        sensory_idx) placed at the sensory neuron indices, zero elsewhere.
        `values` should already be scaled to a sane current range (roughly
        0-2 works with default params; tune synaptic_gain/input_gain
        rather than blowing up these values)."""
        ext = np.zeros(self.n, dtype=np.float64)
        ext[self.sensory_idx] = values
        return ext

    def reward_pulse(self, reward_idx: np.ndarray, magnitude: float, ext: np.ndarray) -> np.ndarray:
        """Add a one-off depolarizing (magnitude > 0) or hyperpolarizing
        (magnitude < 0) pulse to specific neurons on top of an existing
        external_input array. Call this the same step you call
        inject_sensory, then pass the combined array into step()."""
        ext = ext.copy()
        ext[reward_idx] += magnitude
        return ext

    def read_motor(self) -> np.ndarray:
        """Returns smoothed [0,1]-ish activity per motor neuron, ready for
        thresholding into button presses in control/controller.py."""
        return self.motor_activity
