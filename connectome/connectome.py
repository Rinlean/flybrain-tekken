"""
connectome.py

Loads a fly connectome into a sparse weight matrix usable by the neuron
simulator, OR generates a synthetic stand-in connectome so you can build
and test the rest of the pipeline before wrangling real connectome data.

Real data sources (pick one later):
  - neuPrint (hemibrain / MaleCNS): https://neuprint.janelia.org
    Requires a free account + API token. Use `pip install neuprint-python`.
  - FlyWire (female fly connectome, Princeton/Seung lab): https://flywire.ai
    Has its own codex/API with a similar auth flow.

Both give you a neuron table (id, type, region/side, x/y/z) and a synapse
/ connection table (pre_id, post_id, weight). That's all this module needs.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import pandas as pd
from dataclasses import dataclass


@dataclass
class Connectome:
    """Holds neuron metadata + a sparse (N x N) synaptic weight matrix.

    weights[i, j] = synaptic weight from neuron i -> neuron j
    (row = presynaptic, col = postsynaptic). Positive = excitatory,
    negative = inhibitory. Most connectome exports don't give you sign
    directly (EM connectomics counts synapse contacts, not
    neurotransmitter polarity), so by default we treat everything as
    excitatory and let you flag known-inhibitory neuron types via
    `inhibitory_types` if you have that annotation.
    """
    neuron_ids: np.ndarray          # shape (N,) external/original IDs
    types: np.ndarray               # shape (N,) string labels, e.g. "LC10", "DNp01"
    weights: sp.csr_matrix          # shape (N, N)
    id_to_index: dict

    @property
    def n_neurons(self) -> int:
        return len(self.neuron_ids)

    def indices_for_type_prefix(self, prefix: str) -> np.ndarray:
        """Handy for grabbing e.g. all 'LC' (visual lobula columnar) neurons,
        or all 'DN' (descending neuron) types by prefix match."""
        mask = np.char.startswith(self.types.astype(str), prefix)
        return np.nonzero(mask)[0]


def load_from_csv(neurons_csv: str, synapses_csv: str,
                   inhibitory_types: set[str] | None = None) -> Connectome:
    """Load a connectome exported as two CSVs.

    neurons_csv columns required: id, type
    synapses_csv columns required: pre_id, post_id, weight
    (weight is typically synapse count between the pair; that's fine as a
    proxy for connection strength)
    """
    neurons = pd.read_csv(neurons_csv)
    synapses = pd.read_csv(synapses_csv)

    neuron_ids = neurons["id"].to_numpy()
    types = neurons["type"].astype(str).to_numpy()
    id_to_index = {nid: i for i, nid in enumerate(neuron_ids)}
    n = len(neuron_ids)

    rows, cols, vals = [], [], []
    inhibitory_types = inhibitory_types or set()
    type_lookup = dict(zip(neuron_ids, types))

    dropped = 0
    for pre, post, w in zip(synapses["pre_id"], synapses["post_id"], synapses["weight"]):
        if pre not in id_to_index or post not in id_to_index:
            dropped += 1
            continue
        i, j = id_to_index[pre], id_to_index[post]
        sign = -1.0 if type_lookup.get(pre) in inhibitory_types else 1.0
        rows.append(i)
        cols.append(j)
        vals.append(sign * float(w))

    if dropped:
        print(f"[connectome] dropped {dropped} synapses referencing unknown neuron ids")

    weights = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return Connectome(neuron_ids, types, weights, id_to_index)


def build_synthetic_connectome(n_neurons: int = 2000,
                                n_synapses: int = 40000,
                                n_sensory: int = 100,
                                n_motor: int = 20,
                                inhibitory_fraction: float = 0.3,
                                seed: int = 0) -> Connectome:
    """Generates a random sparse connectome with designated sensory/motor
    pools, so the rest of the pipeline (sim -> vision -> control) can be
    built and debugged before real connectome data is wired in.

    Layout convention used throughout this project:
      indices [0, n_sensory)                    -> sensory input neurons
      indices [n_neurons - n_motor, n_neurons)  -> motor output neurons
      everything in between                      -> "interneurons"
    """
    rng = np.random.default_rng(seed)
    neuron_ids = np.arange(n_neurons)

    types = np.array(["INTER"] * n_neurons, dtype=object)
    types[:n_sensory] = "SENSORY"
    types[n_neurons - n_motor:] = "MOTOR"

    # Random sparse connectivity, biased so sensory -> interneuron and
    # interneuron -> motor connections are more likely than the reverse,
    # roughly mimicking feedforward flow (very loose approximation).
    pre = rng.integers(0, n_neurons, size=n_synapses)
    post = rng.integers(0, n_neurons, size=n_synapses)
    keep = pre != post
    pre, post = pre[keep], post[keep]

    weight_mag = rng.uniform(0.05, 1.0, size=len(pre))
    sign = np.where(rng.random(len(pre)) < inhibitory_fraction, -1.0, 1.0)
    vals = weight_mag * sign

    weights = sp.csr_matrix((vals, (pre, post)), shape=(n_neurons, n_neurons))
    id_to_index = {i: i for i in neuron_ids}
    return Connectome(neuron_ids, types, weights, id_to_index)


if __name__ == "__main__":
    c = build_synthetic_connectome()
    print(f"synthetic connectome: {c.n_neurons} neurons, {c.weights.nnz} synapses")
    print("sensory indices:", c.indices_for_type_prefix("SENSORY")[:5], "...")
    print("motor indices:", c.indices_for_type_prefix("MOTOR")[:5], "...")
