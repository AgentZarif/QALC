# QALC 1.0.0

QALC is a Python toolkit for constructing and auditing finite quantum model Hamiltonians, propagating states, and computing selected superconducting and real-space topology diagnostics.

> **Scientific scope:** QALC is a model-Hamiltonian research prototype. It is not an ab-initio electronic-structure package: it does not implement self-consistent DFT, Hartree–Fock, pseudopotentials, structural relaxation, or a materials database.

The complete source distribution, research data, technical documentation, examples, and validation reports are in [`QALC-1.0.0/`](QALC-1.0.0/). The detailed project README is [`QALC-1.0.0/README.md`](QALC-1.0.0/README.md).

## Install

Clone this repository, then run from its root:

```bash
python -m venv .venv
```

Activate the environment, then install the project:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -e ./QALC-1.0.0
```

Python 3.10+ is required. Python 3.11–3.13 are the configured CI targets.

## First commands

```bash
qalc --version
qalc models
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05
```

Save results as JSON:

```bash
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05 --output outputs/chain.json
```

Start the local HTTP API:

```bash
qalc serve
```

The API defaults to `127.0.0.1:8000`. Its interactive documentation is served at `http://127.0.0.1:8000/docs`. It is intended for local research use and is not hardened for public deployment.

## Documentation

- [Full project guide](QALC-1.0.0/README.md)
- [CLI usage and request files](QALC-1.0.0/docs/CLI.md)
- [HTTP API reference](QALC-1.0.0/docs/API.md)
- [Scientific scope and limitations](QALC-1.0.0/docs/SCIENTIFIC_SCOPE.md)
- [Reproducibility guide](QALC-1.0.0/docs/REPRODUCIBILITY.md)
- [Release audit](QALC-1.0.0/docs/RELEASE_AUDIT_1.0.0.md)

## Development

Run the unified regression suite from the release directory:

```bash
cd QALC-1.0.0
python test_qalc.py
```

The GitHub Actions matrix passed this suite on Python 3.10–3.13 and smoke-tested the installed `qalc` command in [run 47753704509](https://github.com/AgentZarif/QALC/actions/runs/47753704509).
