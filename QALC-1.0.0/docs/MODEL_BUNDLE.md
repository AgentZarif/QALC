# Portable QALC model bundles (QALC 2.0 development)

A QALC bundle is a versioned, checksummed ZIP file with the extension `.qalc`. It stores the assembled sparse Hamiltonian, an optional overlap matrix, import metadata, and the source validation report. Loading a bundle reconstructs the QALC Hamiltonian and performs a fresh Hermiticity audit.

## Save and reopen an imported model

```python
from qalc_bundle import load_model_bundle, save_model_bundle
from qalc_integrations import read_wannier90_hr

hr = read_wannier90_hr("seedname_hr.dat")
imported = hr.to_qalc([0.0, 0.0, 0.0])

save_model_bundle(imported, "models/example_gamma.qalc")
reopened = load_model_bundle("models/example_gamma.qalc")

print(reopened.metadata)
print(reopened.validation.to_dict())
print(reopened.hamiltonian.eigenpairs(k=min(6, reopened.hamiltonian.dimension)).eigenvalues)
```

## Bundle contents

The bundle currently contains:

- `manifest.json`: bundle schema version, model name/dimension, source metadata, previous validation summary and SHA-256 digests;
- `hamiltonian.npz`: assembled Hamiltonian stored as SciPy CSR sparse data;
- `overlap.npz`: optional generalized-eigenproblem overlap matrix \(S\).

The manifest uses fixed internal filenames. The loader rejects duplicate or unexpected archive members, unsupported schema versions, checksum mismatches, dimension mismatches and invalid Hermitian matrices. Its default uncompressed-size limit is 256 MiB for the outer archive and for each nested sparse NPZ payload; callers can raise that limit deliberately when they have sufficient memory.

## What is and is not preserved

Hamiltonian values, optional overlap data, model name and JSON-compatible import metadata are preserved. This includes the source provider, units where known, basis-order notes, parameter values and omissions recorded by the adapter.

The bundle does not recreate an upstream Wannier90 or Kwant object, reconstruct geometry not supplied to QALC, or infer missing units, orbital centres, boundary conditions, lead definitions, lattice vectors or physical observables. A single imported Wannier90 Bloch matrix remains a single-k-point matrix after bundling; it does not become a full Brillouin-zone model.

The saved validation report is provenance. Loading recomputes validation from the stored matrices and does not trust the saved report as proof.

See [External integrations](EXTERNAL_INTEGRATIONS.md) and the [QALC 2.0 roadmap](ROADMAP_2.0.md).
