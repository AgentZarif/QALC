# Portable QALC model bundles (QALC 2.0 development)

A QALC bundle is a versioned, checksummed ZIP file with the extension `.qalc`. Version 2 stores the assembled sparse Hamiltonian, an optional overlap matrix, import metadata, source validation report, and optional typed auxiliary arrays. The loader also reads version-1 bundles. Loading reconstructs the QALC Hamiltonian and performs a fresh Hermiticity audit.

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
- `auxiliary/<name>.npz`: optional named numeric arrays, each checksummed and described by shape/dtype in the manifest; used by the Wannier90 TB adapter to retain position-operator components and R vectors.

Core matrix member names are fixed; auxiliary array members must match the manifest's strict `auxiliary/<name>.npz` pattern. The loader rejects duplicate or undeclared members, unsupported schema versions, checksum mismatches, dimension mismatches, invalid dtypes/shapes and invalid Hermitian matrices. Its default expanded-size limit is 256 MiB for the outer archive, each nested payload, and the combined auxiliary-array data.

## What is and is not preserved

Hamiltonian values, optional overlap data, model name, JSON-compatible import metadata and declared auxiliary arrays are preserved. This includes the source provider, units where known, basis-order notes, parameter values and omissions recorded by the adapter. Wannier90 TB imports retain lattice vectors in metadata and the position-operator components plus R vectors in auxiliary arrays.

For a WSVEC-corrected Wannier90 TB import, the auxiliary members also retain the per-(R,m,n) integer shift vectors and their counts, so the position-operator interpolation convention can be reconstructed after the source files are no longer available.

For Wannier90 HR imports, the bundle stores numeric real-space Hamiltonian blocks, R vectors, degeneracy weights and (when used) per-element WSVEC translation vectors/counts. `reconstruct_wannier90_hr` restores the HR model so it can evaluate new k-points after the original source file is no longer available. Combined TB bundles also preserve lattice vectors and all position-operator components; `reconstruct_wannier90_tb` restores that combined numeric model.

For Kwant finite-system imports, public Cartesian site positions are stored when available. `reconstruct_kwant_system` rebuilds the finite-region numeric Hamiltonian as a generic Kwant graph using the stored site positions, per-site orbital counts and the matrix blocks preserved in the bundle. This is a finite graph representation, not the original Kwant model: site-family identity, original lattice generators, translational symmetry and attached leads are not reconstructed. Site names/tags are retained only as provenance. If site geometry is unavailable, the import remains matrix-only.

For PythTB 2.x imports, a numeric source-model snapshot is stored when the public onsite/hopping properties are available. It preserves onsite terms, hopping amplitudes, orbital pairs, full-dimensional lattice displacement vectors, and unit-cell geometry needed by `reconstruct_pythtb_model`. Components along open lattice directions must be zero. Reconstruction requires the optional PythTB package and verifies that the reconstructed object reproduces the imported matrix. Parameter callables and user code are not stored; parameterized models are materialized numerically with the supplied scalar values before the snapshot is written. The snapshot is a numeric single-particle Hamiltonian representation, not a complete clone of every upstream PythTB feature: separately attached position-operator/observable data are not included. The public `assume_position_operator_diagonal` flag is retained to prevent a reconstructed model from silently changing its declared approximation, but the flag does not restore missing operator matrices. If the source API is incomplete or parameters remain unresolved, the bundle is explicitly marked matrix-only for PythTB.

The bundle does not recreate an upstream Wannier90 or Kwant object, reconstruct geometry not supplied to QALC, or infer missing units, orbital centres, boundary conditions, lead definitions or physical observables. Lattice vectors and position matrices are retained only when an adapter explicitly supplies them. A single imported Wannier90 Bloch matrix remains a single-k-point matrix after bundling; it does not become a full Brillouin-zone model.

The saved validation report is provenance. Loading recomputes validation from the stored matrices and does not trust the saved report as proof.

See [External integrations](EXTERNAL_INTEGRATIONS.md) and the [QALC 2.0 roadmap](ROADMAP_2.0.md).
