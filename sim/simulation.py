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
    tau_mem: float = 0.08        # membrane time constant (s) -- kept > 1 frame
                                  # (1/60s) so postsynaptic jumps from one
                                  # frame's spikes survive long enough to
                                  # summate with the next frame's, instead
                                  # of leaking away almost entirely between
                                  # steps (see step() docstring)
    v_rest: float = 0.0
    v_threshold: float = 1.0
    v_reset: float = 0.0
    refractory_steps: int = 2
    synaptic_gain: float = 1.0   # scales connectome weights -> instantaneous PSP jump
    input_gain: float = 40.0    # scales continuous sensory drive -> current
    leak_to_rest: bool = True

    # Tuning notes:
    # - synaptic_gain: a spike from a neuron with weight w delivers an
    #   instantaneous voltage jump of w * synaptic_gain to each postsynaptic
    #   neuron. With v_threshold=1.0 and typical connectome weights ~0.5,
    #   a handful of simultaneously-active presynaptic neurons should be
    #   enough to fire a downstream neuron -- if nothing downstream of
    #   your sensory layer ever spikes, raise this first.
    # - input_gain: for a constant continuous drive d, this neuron's
    #   steady-state voltage is v_ss = d * tau_mem (standard LIF fixed
    #   point). With tau_mem=0.02 and v_threshold=1.0, you need d >= 50 to
    #   spike at all. sensory injection is scaled by ~2.0 in main.py
    #   before input_gain is applied, so input_gain=40 -> drive up to 80.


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

        # rolling motor "activity" so a single frame's spikes don't cause
        # jittery on/off button mashing -- exponential moving average
        self.motor_activity = np.zeros(len(motor_idx), dtype=np.float64)
        self.motor_ema_alpha = 0.3

    def step(self, dt: float, external_input: np.ndarray | None = None) -> np.ndarray:
        """Advance the network by one tick.

        external_input: shape (n,) additive CONTINUOUS current injected
        this step (typically nonzero only at sensory indices, and meant
        to represent a sustained drive like "opponent health is low" that
        persists across frames). Pass None for no external drive.

        Synaptic input from other neurons' spikes is handled separately
        as an instantaneous voltage jump (a standard simple current-based
        synapse model) rather than being integrated through the leaky
        dv/dt alongside external_input -- if it were scaled by dt the way
        a continuous current is, a single incoming spike would barely
        nudge the membrane at all, and nothing would ever propagate past
        directly-driven sensory neurons.

        Returns: boolean spike array for this step, shape (n,)
        """
        p = self.p
        not_refractory = self.refractory <= 0

        # 1) synaptic input from LAST step's spikes -> instantaneous PSP jump
        syn_input = self.spikes.astype(np.float64) @ self.W  # (n,) row-vec * (n,n)
        syn_input = np.asarray(syn_input).ravel() * p.synaptic_gain
        self.v = np.where(not_refractory, self.v + syn_input, self.v)

        # 2) leaky integration of continuous external drive (Euler step)
        drive = external_input * p.input_gain if external_input is not None else 0.0
        dv = (-(self.v - p.v_rest) / p.tau_mem + drive) * dt
        self.v = np.where(not_refractory, self.v + dv, self.v)

        self.spikes = (self.v >= p.v_threshold) & not_refractory
        self.v = np.where(self.spikes, p.v_reset, self.v)
        self.refractory = np.where(self.spikes, p.refractory_steps, self.refractory)
        self.refractory = np.maximum(self.refractory - 1, 0)

        motor_spikes = self.spikes[self.motor_idx].astype(np.float64)
        self.motor_activity = (self.motor_ema_alpha * motor_spikes
                                + (1 - self.motor_ema_alpha) * self.motor_activity)

        return self.spikes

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
