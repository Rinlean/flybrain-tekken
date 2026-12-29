import numpy as np
import scipy.sparse as sp
from sim.simulation import LIFNetwork, LIFParams


def test_refractory_blocks_exact_number_of_substeps():
    W = sp.csr_matrix((1, 1), dtype=np.float64)
    params = LIFParams(refractory_steps=2, substeps=1, input_gain=200.0, tau_mem=0.02)
    net = LIFNetwork(1, W, np.array([0]), np.array([0]), params=params)
    ext = np.array([2.0])
    # Step 1: spikes; Steps 2 & 3: blocked by refractory_steps=2; Step 4: can spike again
    fired = [bool(net.step(1.0 / 60.0, ext)[0]) for _ in range(4)]
    assert fired == [True, False, False, True]


def test_substepping_propagates_multi_hop_within_frame():
    # Chain 0 -> 1 -> 2; with substeps=16, driving neuron 0 should reach neuron 2 in 1 frame
    W = sp.csr_matrix(([1.5, 1.5], ([0, 1], [1, 2])), shape=(3, 3), dtype=np.float64)
    params = LIFParams(substeps=16, input_gain=150.0, synaptic_gain=1.0, tau_mem=0.02)
    net = LIFNetwork(3, W, np.array([0]), np.array([2]), params=params)
    ext = net.inject_sensory(np.array([2.0]))
    spiked = net.step(1.0 / 60.0, ext)
    assert spiked[0] and spiked[1] and spiked[2]
    assert net.mean_firing_rate_hz(1.0 / 60.0) > 0.0


def test_default_params_and_zero_firing_rate():
    params = LIFParams()
    assert not hasattr(params, "leak_to_rest")
    assert params.substeps == 16
    W = sp.csr_matrix((4, 4), dtype=np.float64)
    net = LIFNetwork(4, W, np.array([0]), np.array([3]), params=params)
    spiked = net.step(1.0 / 60.0, None)
    assert not np.any(spiked)
    assert net.mean_firing_rate_hz(1.0 / 60.0) == 0.0
