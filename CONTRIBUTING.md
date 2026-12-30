# Contributing to `flybrain-tekken`

Contributions, experiments, bug reports, and neuroscience/fighting-game insights are welcome!

## Scope & Rules of the Road

- **Offline only:** This project is strictly an offline experimental showcase for **Practice / Versus CPU / Local Versus** mode. Do not submit features targeting online play, memory reading, DLL injection, or anti-cheat bypasses.
- **Biological grounding:** Keep the connectome and spiking dynamics central to the project rather than replacing the network with a standard deep RL policy.

## Development Setup

1. Install the [Rust toolchain](https://rustup.rs/) (`stable`, edition 2021).
2. *(Optional, for Python helpers)* Install script dependencies:
   ```bash
   pip install -r scripts/requirements.txt
   ```
3. *(Optional, for live Tekken 8 mode on Windows)* Install the [ViGEmBus driver](https://github.com/nefarius/ViGEmBus/releases) and set Tekken 8 to **Borderless Windowed** mode.

## Verification Checklist

Before opening a pull request, run the full check suite from the repository root:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run --release -- --headless --steps 120
```

If your changes touch connectome loading, LIF dynamics, or sensory/motor pools, also verify against the real MaleCNS v1.0 subnetwork:

```bash
python scripts/fetch_connectome.py
cargo run --release -- --neurons data/neurons.csv --synapses data/synapses.csv --validate-impulse
cargo run --release -- --headless --neurons data/neurons.csv --synapses data/synapses.csv --steps 120
```

## Commit Style

We use concise [Conventional Commits](https://www.conventionalcommits.org/):
- `feat(vision): add retinotopic optical-flow encoder`
- `fix(connectome): validate duplicate neuron IDs`
- `docs: update roadmap progress`
- `test(sim): verify impulse decay after stimulus`

## Licensing

By contributing to `flybrain-tekken`, you agree that your contributions will be dual-licensed under both the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE).
