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


DROSOPHILA_INHIBITORY_NT: set[str] = {"GABA", "GLUT", "GLUTAMATE", "GLU"}


@dataclass
class Connectome:
    """Holds neuron metadata + a sparse (N x N) synaptic weight matrix.

    weights[i, j] = synaptic weight from neuron i -> neuron j
    (row = presynaptic, col = postsynaptic). Positive = excitatory,
    negative = inhibitory. When `nt_type` is present in `neurons.csv`,
    Drosophila neurotransmitter polarity (ACh excitatory; GABA and
    Glutamate inhibitory) is applied automatically, and `inhibitory_types`
    can flag additional known-inhibitory neuron types.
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
                  inhibitory_types: set[str] | None = None,
                  normalize: str | None = "log1p_row") -> Connectome:
    """Load a connectome exported as two CSVs.

    neurons_csv columns required: id, type (optional: nt_type)
    synapses_csv columns required: pre_id, post_id, weight
    (weight is typically synapse count between the pair)

    normalize:
      - "log1p_row": compress raw synapse counts with log1p(|w|) and
        L1-normalize each postsynaptic neuron's incoming weights so
        large raw synapse counts cannot cause runaway network seizure.
      - "none" or None: keep signed raw weights.
    """
    if normalize not in ("log1p_row", "none", None):
        raise ValueError(f"Unsupported normalize mode: {normalize!r}")

    neurons = pd.read_csv(neurons_csv)
    synapses = pd.read_csv(synapses_csv)

    neuron_ids = neurons["id"].to_numpy()
    types = neurons["type"].astype(str).to_numpy()
    id_to_index = {nid: i for i, nid in enumerate(neuron_ids)}
    n = len(neuron_ids)

    nt_lookup: dict = {}
    if "nt_type" in neurons.columns:
        nt_vals = neurons["nt_type"].fillna("").astype(str).str.strip().str.upper()
        nt_lookup = dict(zip(neuron_ids, nt_vals))

    rows, cols, vals = [], [], []
    inhibitory_types = inhibitory_types or set()
    type_lookup = dict(zip(neuron_ids, types))

    dropped = 0
    for pre, post, w in zip(synapses["pre_id"], synapses["post_id"], synapses["weight"]):
        if pre not in id_to_index or post not in id_to_index:
            dropped += 1
            continue
        i, j = id_to_index[pre], id_to_index[post]
        is_inh = (
            type_lookup.get(pre) in inhibitory_types
            or nt_lookup.get(pre, "") in DROSOPHILA_INHIBITORY_NT
        )
        raw_w = float(w)
        if normalize == "log1p_row":
            sign = -1.0 if is_inh else 1.0
            val = sign * float(np.log1p(abs(raw_w)))
        else:
            val = -abs(raw_w) if is_inh else raw_w
        rows.append(i)
        cols.append(j)
        vals.append(val)

    if dropped:
        print(f"[connectome] dropped {dropped} synapses referencing unknown neuron ids")

    weights = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    if normalize == "log1p_row" and weights.nnz > 0:
        col_l1 = np.asarray(np.abs(weights).sum(axis=0)).ravel()
        inv_l1 = np.where(col_l1 > 0.0, 1.0 / np.where(col_l1 > 0.0, col_l1, 1.0), 0.0)
        weights = (weights @ sp.diags(inv_l1, format="csr")).tocsr()

    return Connectome(neuron_ids, types, weights, id_to_index)


def build_synthetic_connectome(n_neurons: int = 2000,
                               n_synapses: int = 40000,
                               n_sensory: int = 100,
                               n_motor: int = 20,
                               n_reward: int = 10,
                               inhibitory_fraction: float = 0.3,
                               seed: int = 0) -> Connectome:
    """Generates a layered sparse connectome with designated sensory,
    reward, interneuron, and motor pools, so the rest of the pipeline
    (sim -> vision -> control) can be built and debugged before real
    connectome data is wired in.

    Layout convention:
      [0, n_sensory)                          -> SENSORY
      [n_sensory, n_sensory + n_reward)       -> REWARD
      [n_sensory + n_reward, n_neurons - n_motor) -> INTER
      [n_neurons - n_motor, n_neurons)        -> MOTOR
    """
    inter_start = n_sensory + n_reward
    inter_end = n_neurons - n_motor
    if inter_end <= inter_start:
        raise ValueError("n_neurons must exceed n_sensory + n_reward + n_motor")

    rng = np.random.default_rng(seed)
    neuron_ids = np.arange(n_neurons)

    types = np.array(["INTER"] * n_neurons, dtype=object)
    types[:n_sensory] = "SENSORY"
    types[n_sensory:inter_start] = "REWARD"
    types[inter_end:] = "MOTOR"

    # Layered feedforward + recurrent interneuron connectivity:
    # sensory -> inter, inter -> inter, inter -> motor, reward -> inter
    n_s_i = int(n_synapses * 0.20) if n_sensory > 0 else 0
    n_i_m = int(n_synapses * 0.20) if n_motor > 0 else 0
    n_r_i = int(n_synapses * 0.05) if n_reward > 0 else 0
    n_i_i = max(0, n_synapses - n_s_i - n_i_m - n_r_i)

    pre_parts, post_parts = [], []
    if n_s_i > 0:
        pre_parts.append(rng.integers(0, n_sensory, size=n_s_i))
        post_parts.append(rng.integers(inter_start, inter_end, size=n_s_i))
    if n_r_i > 0:
        pre_parts.append(rng.integers(n_sensory, inter_start, size=n_r_i))
        post_parts.append(rng.integers(inter_start, inter_end, size=n_r_i))
    if n_i_i > 0:
        pre_parts.append(rng.integers(inter_start, inter_end, size=n_i_i))
        post_parts.append(rng.integers(inter_start, inter_end, size=n_i_i))
    if n_i_m > 0:
        pre_parts.append(rng.integers(inter_start, inter_end, size=n_i_m))
        post_parts.append(rng.integers(inter_end, n_neurons, size=n_i_m))

    pre = np.concatenate(pre_parts) if pre_parts else np.array([], dtype=np.int64)
    post = np.concatenate(post_parts) if post_parts else np.array([], dtype=np.int64)
    keep = pre != post
    pre, post = pre[keep], post[keep]

    weight_mag = rng.uniform(0.05, 1.0, size=len(pre))
    sign = np.where(rng.random(len(pre)) < inhibitory_fraction, -1.0, 1.0)
    vals = weight_mag * sign

    weights = sp.csr_matrix((vals, (pre, post)), shape=(n_neurons, n_neurons), dtype=np.float64)
    if weights.nnz > 0:
        # Normalize per-postsynaptic L1 weight so recurrent interneurons and
        # high-fan-in motor pools stay in a healthy non-seizing firing band.
        col_l1 = np.asarray(np.abs(weights).sum(axis=0)).ravel()
        target_l1 = 2.0
        scale = np.where(col_l1 > 0.0, target_l1 / np.where(col_l1 > 0.0, col_l1, 1.0), 0.0)
        weights = (weights @ sp.diags(scale, format="csr")).tocsr()
    id_to_index = {int(i): int(i) for i in neuron_ids}
    return Connectome(neuron_ids, types, weights, id_to_index)


if __name__ == "__main__":
    c = build_synthetic_connectome()
    print(f"synthetic connectome: {c.n_neurons} neurons, {c.weights.nnz} synapses")
    print("sensory indices:", c.indices_for_type_prefix("SENSORY")[:5], "...")
    print("motor indices:", c.indices_for_type_prefix("MOTOR")[:5], "...")
