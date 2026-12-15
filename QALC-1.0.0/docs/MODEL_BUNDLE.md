# Portable QALC model bundles (QALC 2.0 development)

A QALC bundle is a versioned, checksummed ZIP file with the extension `.qalc`. Version 2 stores the assembled sparse Hamiltonian, an optional overlap matrix, import metadata, source validation report, and optional typed auxiliary arrays. Newly saved bundles also include a SHA-256 digest of the canonical manifest content, excluding the integrity block itself. The digest covers model descriptors, provenance metadata, source validation and auxiliary-array declarations. The loader verifies it before accepting the manifest. For backward compatibility, version-1 bundles, earlier version-2 bundles with a metadata-only digest, and earlier version-2 bundles without a manifest digest remain readable. Loading reconstructs the QALC Hamiltonian and performs fresh Hermiticity and overlap positive-definiteness audits.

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

- `manifest.json`: bundle schema version, model name/dimension, source metadata, previous validation summary, a canonical whole-manifest SHA-256 digest (excluding the integrity block), and matrix/auxiliary SHA-256 digests;
- `hamiltonian.npz`: assembled Hamiltonian stored as SciPy CSR sparse data;
- `overlap.npz`: optional generalized-eigenproblem overlap matrix \(S\).
- `auxiliary/<name>.npz`: optional named numeric arrays, each checksummed and described by shape/dtype in the manifest; used by the Wannier90 TB adapter to retain position-operator components and R vectors.

Core matrix member names are fixed; auxiliary array members must match the manifest's strict `auxiliary/<name>.npz` pattern. The loader rejects duplicate or undeclared members, unsupported schema versions, stale manifest or payload checksums, dimension mismatches, malformed CSR indices/pointers, invalid dtypes/shapes, non-Hermitian matrices and overlap matrices that fail positive-definiteness validation. The default expanded-size limit is 256 MiB for the outer archive, each nested payload, and the combined auxiliary-array data; the saver enforces the same limits so it cannot create a bundle that the default loader rejects solely for size.

## What is and is not preserved

Hamiltonian values, optional overlap data, model name, JSON-compatible import metadata and declared auxiliary arrays are preserved. This includes the source provider, units where known, basis-order notes, parameter values and omissions recorded by the adapter. Wannier90 TB imports retain lattice vectors in metadata and the position-operator components plus R vectors in auxiliary arrays.

For a WSVEC-corrected Wannier90 TB import, the auxiliary members also retain the per-(R,m,n) integer shift vectors and their counts, so the position-operator interpolation convention can be reconstructed after the source files are no longer available.

The bundle does not recreate an upstream Wannier90 or Kwant object, reconstruct geometry not supplied to QALC, or infer missing units, orbital centres, boundary conditions, lead definitions or physical observables. Lattice vectors and position matrices are retained only when an adapter explicitly supplies them. A single imported Wannier90 Bloch matrix remains a single-k-point matrix after bundling; it does not become a full Brillouin-zone model.

The saved validation report is provenance. Loading recomputes validation from the stored matrices and does not trust the saved report as proof. The manifest SHA-256 value is an unkeyed integrity check: it can detect stale or accidental changes, but it is not a digital signature and cannot authenticate a bundle against an actor who can rewrite both the manifest and its digest.

See [External integrations](EXTERNAL_INTEGRATIONS.md) and the [QALC 2.0 roadmap](ROADMAP_2.0.md).
