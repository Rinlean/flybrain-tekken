Exported connectome CSVs (`neurons.csv`, `synapses.csv`) and cached MaleCNS v1.0
Arrow Feather tables (`cache/`) live here (all gitignored).

Generate them with:
```bash
python scripts/fetch_connectome.py
```

Notes:
- `GABA` and `GLUT` are treated as inhibitory (`-`); `ACH` and neuromodulators (`DA`, `OA`, `5HT`, `UNCLEAR`) are treated as excitatory (`+`) in the current LIF scaffold.
- Postsynaptic L1 normalization is computed over the retained subgraph, so sweep `--synaptic-gain` when tuning a custom subnetwork.
