# QALC 2.0.0 — external-model interoperability

**Release candidate date:** 2026-12-17  
**Python requirement:** 3.10+  
**License:** MIT

QALC 2.0.0 makes the finite-Hamiltonian toolkit interoperable with established external tight-binding and quantum-transport model providers. It is not a self-consistent ab-initio electronic-structure package.

## Highlights

- **Wannier90:** import HR and WSVEC data, plus combined TB files with lattice vectors and all three Cartesian position-operator matrices. Supported numeric source snapshots can be reconstructed for Bloch evaluation at new reduced-coordinate k-points.
- **PythTB 2.x:** import periodic and finite models. Numeric snapshots preserve supported onsite/hopping data, orbital pairs, lattice translations, geometry and spin layout; callable or symbolic source expressions are not serialized.
- **Kwant:** import finalized finite-system Hamiltonians with site-order orbital multiplicities and available parameter context. This does not reconstruct arbitrary source Python, leads, lead modes or translational symmetry.
- **Generic matrix interchange:** import/export dense NumPy H/S, SciPy sparse CSR/CSC NPZ, and Matrix Market coordinate matrices. A supplied overlap matrix is retained as a generalized eigenproblem; export refuses to silently discard it.
- **Portable bundles:** .qalc schema v2 stores sparse matrices, optional overlap, metadata, typed auxiliary arrays and integrity checks. Version-1 bundles remain readable.
- **CLI:** qalc import, inspect, export and evaluate provide reproducible workflows for supported models and matrix formats.

## Validation

The pre-release baseline on commit f621098be2598fbfcaaec99e1e1e76bb95bc7c1d passed all 14 jobs in [GitHub Actions run 49986846516](https://github.com/AgentZarif/QALC/actions/runs/49986846516): 447 tests (15 expected skips) on Python 3.10–3.13 and minimum dependencies, 170 targeted portability tests each on Windows and macOS, package-build and isolated install/round-trip tests, and live PythTB, Kwant, Wannier90, WannierBerri, TBmodels and Quimb checks. The versioned 2.0.0 release-candidate commit must pass the same workflow before publication; its run will be recorded in TESTED_ENVIRONMENT.md.

## Experimental preview modules

The distribution includes fixed-sector spin-1/2 XXZ-chain exact diagonalization and an optional, narrowly scoped Quimb DMRG2 bridge for even, open, zero-field isotropic antiferromagnetic chains. These are preview capabilities. They do not implement the Hubbard model, a general-purpose MPS/DMRG interface, or PEPS.

## Scientific scope and limitations

- QALC does **not** implement DFT, Hartree–Fock, pseudopotentials, Wannierization, structural relaxation, or a materials database.
- Imported Hamiltonians do not automatically imply a valid topological invariant. The appropriate basis, symmetry, gap, dimensionality and boundary assumptions remain the user's responsibility.
- A Kwant finalized finite matrix is not a reconstruction of the original transport problem.
- PythTB snapshots are numeric; arbitrary callables and symbolic parameter expressions are not serialized.
- Wannier90 reader cross-checks compare independent implementations on shared source models. They validate interoperability, not independent DFT or experimental accuracy.
- User-provided Python model factories execute in the user's process and are not sandboxed. Load only trusted code.
- Matrix export does not replace the authoritative .qalc bundle or guarantee a lossless source-object round trip for every provider-specific feature.

## Compatibility

Core QALC requires Python 3.10 or newer. PythTB, Numba and Quimb are optional extras. Quimb's optional extra is enabled only on Python 3.11+; the rest of QALC's core remains Python 3.10 compatible.

See README.md, docs/CLI.md, docs/EXTERNAL_INTEGRATIONS.md, docs/MODEL_BUNDLE.md, docs/MANY_BODY_SCOPE.md, and docs/RELEASE_AUDIT_2.0.0.md for implementation details and reproducibility boundaries.
