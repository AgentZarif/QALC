# QALC command-line interface

The `qalc` command provides a direct local workflow for the built-in finite-system models. It calls the same validated simulation path as the FastAPI endpoint, so the CLI does not implement a second numerical solver.

## Install

From the `QALC-1.0.0` project directory, install the project into an active Python 3.10+ environment:

```bash
python -m pip install -e .
```

The installation registers the `qalc` command.

## List models

```bash
qalc models
qalc models --json
```

The catalogue includes:

- `periodic_chain`: a one-dimensional periodic nearest-neighbour tight-binding chain. The current two-dimensional topology diagnostics are not defined for this model.
- `mackay_peierls`: a finite three-dimensional Mackay icosahedral graph with orbital Peierls phases. QALC does not report a full three-dimensional bulk Chern invariant for it.
- `surface_texture`: an adiabatically projected outer-surface spin-texture model. Its reported first Chern number belongs to the surface spinor line bundle, not the full three-dimensional cluster.

## Run a simulation

A small periodic-chain simulation:

```bash
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05
```

Write the strict-JSON result to a file:

```bash
qalc run --model periodic_chain --n-sites 16 --steps 100 --dt 0.05 --output outputs/chain.json
```

A JSON request file can also be used. Explicit CLI options override the corresponding values in the file:

```bash
qalc run --request examples/periodic_chain_request.json --output outputs/chain.json
```

The request schema is the same as `POST /simulate`; see [the API reference](API.md) for field ranges and model-specific parameters. Invalid requests or sentinel halts produce a nonzero exit code and a structured error on standard error. QALC never silently normalizes a user-supplied initial state.

## Start the local API

```bash
qalc serve
```

The default bind address is `127.0.0.1:8000`. The interactive API documentation is available at `http://127.0.0.1:8000/docs` while the service is running.

The service is a local research/development API, not a hardened public server. It does not provide authentication, rate limiting, TLS termination, durable job scheduling, or production resource isolation. Keep the default loopback bind unless those controls have been added and reviewed.

## Scope

The CLI exposes the three models supported by the current `/simulate` service. It does not make QALC an ab-initio DFT/Hartree–Fock package, and it does not expose every research-stage driver as a stable command. The research sweep scripts remain documented separately so their parameters and output contracts can mature before they are promoted to a public CLI.
