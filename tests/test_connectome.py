import numpy as np
from connectome.connectome import (
    DROSOPHILA_INHIBITORY_NT,
    build_synthetic_connectome,
    load_from_csv,
)


def test_load_from_csv_applies_drosophila_nt_polarity_and_normalization(tmp_path):
    neurons = tmp_path / "neurons.csv"
    synapses = tmp_path / "synapses.csv"
    neurons.write_text("id,type,nt_type\n1,LC10,ACH\n2,LN1,GABA\n3,LN2,GLUT\n4,DNp01,ACH\n")
    synapses.write_text("pre_id,post_id,weight\n1,4,500\n2,4,200\n3,4,100\n")

    conn = load_from_csv(str(neurons), str(synapses), normalize="log1p_row")
    col = conn.weights.toarray()[:, 3]
    assert col[0] > 0.0        # ACh excitatory
    assert col[1] < 0.0        # GABA inhibitory
    assert col[2] < 0.0        # Glutamate inhibitory in Drosophila
    assert np.sum(np.abs(col)) <= 1.01  # normalized per postsynaptic neuron
    assert {"GABA", "GLUT", "GLUTAMATE", "GLU"}.issubset(DROSOPHILA_INHIBITORY_NT)


def test_synthetic_connectome_has_feedforward_bias_and_reward_pool():
    conn = build_synthetic_connectome(
        n_neurons=500, n_synapses=10000, n_sensory=50, n_motor=8, n_reward=10, seed=42
    )
    assert len(conn.indices_for_type_prefix("REWARD")) == 10
    s_idx = set(conn.indices_for_type_prefix("SENSORY"))
    r_idx = set(conn.indices_for_type_prefix("REWARD"))
    m_idx = set(conn.indices_for_type_prefix("MOTOR"))
    assert s_idx.isdisjoint(r_idx)
    assert s_idx.isdisjoint(m_idx)
    assert r_idx.isdisjoint(m_idx)

    # Verify feedforward bias: sensory -> inter edges exist, motor -> sensory edges are absent
    W_coo = conn.weights.tocoo()
    s_to_inter = sum(1 for r, c in zip(W_coo.row, W_coo.col) if r in s_idx and c not in s_idx and c not in m_idx)
    m_to_s = sum(1 for r, c in zip(W_coo.row, W_coo.col) if r in m_idx and c in s_idx)
    assert s_to_inter > 0
    assert m_to_s == 0
