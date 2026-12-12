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

## Import external Hamiltonians

QALC can import one Wannier90 HR or combined TB Bloch matrix, a PythTB model matrix, a finalized Kwant finite-system matrix, or a dense matrix stored in a NumPy `.npz` file. Every import is checked for matrix structure and Hermiticity before it is saved as a portable `.qalc` bundle.

### Wannier90

```bash
qalc import --provider wannier90 --input silicon_hr.dat --k-point 0,0,0 --output silicon-Gamma.qalc
```

The k-point is in reduced reciprocal coordinates. One `seedname_hr.dat` file supplies the Hamiltonian and the requested k-point selects the single Bloch matrix saved in the bundle. For Wannier90 runs using Wigner-Seitz distance interpolation, pass the matching `seedname_wsvec.dat` with `--wsvec`:

```bash
qalc import --provider wannier90 --input lco_hr.dat --wsvec lco_wsvec.dat --k-point 0.25,-0.25,0.25 --output outputs/lco-k.qalc
```

When `write_ndegen_applied=.true.` appears, QALC records that Wannier90 has already applied degeneracy weights and avoids reapplying them. With `use_ws_distance=.true.`, the HR list is expanded; with `use_ws_distance=.false.`, it is not WS-expanded. The parser enforces a default total-translation limit of 1,000,000; use `--max-wsvec-shifts` to raise it deliberately. The file itself is limited to 256 MiB by default; `--max-wsvec-file-bytes` controls this input-size guard.

### Wannier90 combined TB file

Import the combined `seedname_tb.dat` file to retain the unit-cell lattice and all three real-space position-operator components alongside the selected Bloch Hamiltonian:

```bash
qalc import --provider wannier90_tb --input silicon_tb.dat --k-point 0,0,0 --output outputs/silicon-Gamma.qalc
```

For a source calculation with `use_ws_distance=.true.`, provide the matching WSVEC file unless the HR/TB matrices were already written with `write_ndegen_applied=.true.`:

```bash
qalc import --provider wannier90_tb --input model_tb.dat --wsvec model_wsvec.dat --k-point 0.25,-0.25,0.25 --output outputs/model-k.qalc
```

The bundle's `auxiliary_arrays` hold `position_operator_real_space_angstrom` and `position_operator_r_vectors`; lattice vectors are retained in import metadata. The Hamiltonian and position operator remain separate data. WSVEC file/shift limits are controlled by `--max-wsvec-file-bytes` and `--max-wsvec-shifts`.

### PythTB and Kwant

Create a Python factory that returns a PythTB 2.x `TBModel` or a finalized Kwant finite system, then point QALC at the callable:

```bash
qalc import --provider pythtb --factory examples/pythtb_cli_factory.py:build_model --k-point 0.237 --params '{"mass": 0.2}' --output outputs/pythtb-model.qalc
qalc import --provider kwant --factory examples/kwant_cli_factory.py:build_model --output outputs/kwant-system.qalc
```

The PythTB example defines an onsite parameter named `mass`; the command supplies its value. A factory callable takes no arguments. Scalar model parameters for the upstream Hamiltonian adapter can be passed as JSON:

```bash
qalc import --provider pythtb --factory examples/pythtb_cli_factory.py:build_model --k-point 0.237 --params '{"mass": 0.35}' --output model.qalc
```

A factory is ordinary Python code executed in the current Python process. Only point QALC at model files and modules you trust. QALC does not sandbox user code. PythTB and Kwant remain optional dependencies.

### Generic dense and sparse matrix import

Create an `.npz` file containing a dense array named `H` and, optionally, a same-dimension overlap array named `S`:

```bash
python examples/numpy_matrix_cli_quickstart.py
```

The script writes both `external-model.npz` and `model-metadata.json`. Then import them:

```bash
qalc import --provider matrix --input external-model.npz --metadata model-metadata.json --output external-model.qalc
```

The CLI checks the ZIP member list and total expanded array size before NumPy loads the matrices. The default expanded-size limit is 256 MiB; use `--max-uncompressed-bytes` to set a different positive limit deliberately.

The optional metadata file must contain a JSON object. The optional `--params` argument supplies scalar parameter metadata. When `S` is present, the bundle preserves the generalized eigenproblem `H c = E S c`.

For larger sparse models, QALC accepts SciPy CSR/CSC `save_npz` files and Matrix Market coordinate `.mtx` files. The runnable SciPy example creates a generalized two-orbital input with `H` stored as CSR and `S` stored as CSC:

```bash
python examples/scipy_sparse_matrix_cli_quickstart.py
```

Store `H` and optional `S` in separate files:

```python
from scipy import sparse

sparse.save_npz("hamiltonian.npz", sparse.csr_matrix(H))
sparse.save_npz("overlap.npz", sparse.csc_matrix(S))
```

Import them with:

```bash
qalc import --provider matrix --matrix-format scipy_sparse_npz --input sparse-hamiltonian.npz --overlap-input sparse-overlap.npz --metadata sparse-metadata.json --output sparse-model.qalc
```

The `--overlap-input` argument is optional. The existing dense `H`/`S` NPZ format remains the default and unchanged. Sparse archives must contain exactly the five CSR/CSC members emitted by SciPy (`format`, `shape`, `data`, `indices`, `indptr`); duplicate or extra members are rejected. `--max-uncompressed-bytes` is applied separately to each sparse archive before SciPy loads it.

Matrix Market coordinate files are the plain-text alternative. The runnable example writes H and S as separate `.mtx` files:

```bash
python examples/matrix_market_cli_quickstart.py
qalc import --provider matrix --matrix-format matrix_market --input matrix-market-hamiltonian.mtx --overlap-input matrix-market-overlap.mtx --metadata matrix-market-metadata.json --output matrix-market-model.qalc
```

Only square coordinate-format matrices are accepted; dense Matrix Market array files are rejected. The declared coordinate count is checked against a conservative limit derived from `--max-uncompressed-bytes` before SciPy parses the file. The byte limit is applied separately to H and S files. QALC then validates that each matrix is finite, correctly shaped and Hermitian (with positive-definite S checks where applicable).

### Export standard matrix formats

Export a validated bundle back to a standard H/S matrix format:

```bash
qalc export external-model.qalc --matrix-format scipy_sparse_npz \
  --output hamiltonian.npz --overlap-output overlap.npz \
  --metadata-output provenance.json
```

The available formats are:

- `scipy_sparse_npz` (default): writes H and optional S as separate SciPy CSR NPZ files. For a generalized problem, `--overlap-output` is required.
- `matrix_market`: writes H and optional S as separate coordinate-format `.mtx` files. For a generalized problem, `--overlap-output` is required.
- `dense_npz`: writes H and optional S together in one NumPy `.npz` file. Use `--max-dense-bytes` to cap the estimated dense allocation before conversion.

QALC refuses to export a generalized problem in a separate-file format unless the S destination is explicitly supplied. This prevents accidental loss of the overlap matrix. Existing destinations are not replaced unless `--overwrite` is supplied. Bundle loading remains subject to `--max-uncompressed-bytes`.

The optional JSON sidecar retains the bundle's JSON provenance and lists auxiliary arrays that are not included in generic matrix files. Matrix export does **not** serialize Wannier90/PythTB/Kwant source snapshots, geometry or auxiliary observables; keep the original `.qalc` bundle when those are needed. The sidecar can be passed back to `qalc import --metadata` to preserve the provenance record:

```bash
qalc import --provider matrix --matrix-format scipy_sparse_npz \
  --input hamiltonian.npz --overlap-input overlap.npz \
  --metadata provenance.json --output reimported.qalc
```

### Inspect and evaluate a saved bundle

```bash
qalc inspect external-model.qalc
qalc inspect external-model.qalc --output inspection.json
```

Inspection reloads the archive, checks its schema and hashes, reconstructs the matrices, and reruns the Hermiticity audit. The JSON report includes dimension, matrix sparsity, overlap presence, validation details, and retained import provenance.

Use `evaluate` to compute selected eigenpairs from a stored matrix, including generalized H/S problems:

```bash
qalc evaluate external-model.qalc --eigenpairs 8
```

For a reconstructable Bloch source model, supply a new reduced-coordinate k-point. This reevaluates the source model rather than reusing the single matrix saved at import:

```bash
qalc evaluate silicon-Gamma.qalc --k-point 0.25,0,0 --eigenpairs 8
qalc evaluate pythtb-model.qalc --k-point 0.431 --eigenpairs 6
```

Combined-TB evaluation also reports the shape and Frobenius norms of the three Cartesian position-operator components at that k-point. The JSON report includes the source energy-unit statement, basis order, matrix Hermiticity residual, eigensolver method, eigenpair residuals and orthogonality residual. If units were not supplied by the source, QALC reports that they remain unspecified; it does not relabel them as eV.

Without `--k-point`, the command evaluates the matrix already stored in the bundle. New k-point evaluation is available only for Wannier90 HR/combined-TB and reconstructable PythTB bundles; finite Kwant and generic matrix bundles remain finite-matrix evaluations.

These workflows do not infer missing units, reorder bases, or compute band topology automatically. See [external integrations](EXTERNAL_INTEGRATIONS.md) and [portable bundles](MODEL_BUNDLE.md) for provider-specific boundaries.


## Command reference

Use the built-in help for the exact options available in the installed version:

```bash
qalc --help
qalc import --help
qalc inspect --help
qalc evaluate --help
```

Import commands always validate the assembled matrix before writing the bundle. A failed import exits with status code 2 and does not report a successful bundle write. Inspection applies the same archive, checksum, matrix-shape and Hermiticity checks used by the Python bundle loader.

### Python quickstart with WSVEC

The Python example accepts the same optional paired WSVEC file:

```bash
python examples/wannier90_import_quickstart.py lco_hr.dat 0.25 -0.25 0.25 --wsvec lco_wsvec.dat
```