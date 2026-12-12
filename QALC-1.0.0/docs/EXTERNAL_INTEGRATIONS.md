# External model integrations (QALC 2.0 development)

This page documents the first external Hamiltonian adapters. They are development features on the QALC 2.0 branch, not yet part of the 1.0.0 stable release.

## Wannier90 real-space Hamiltonians

The reader follows the [official Wannier90 hr.dat file specification](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/). The reader accepts the standard Wannier90 seedname_hr.dat layout: number of Wannier functions, number of Wigner-Seitz vectors, the degeneracy block, then the matrix records R1 R2 R3 m n Re(H) Im(H).

```python
from qalc_integrations import read_wannier90_hr

hr = read_wannier90_hr("seedname_hr.dat")
print("Wannier orbitals:", hr.num_wann)
print("Wigner-Seitz vectors:", hr.nrpts)

# k is in reduced reciprocal coordinates, not Cartesian inverse-length units.
imported = hr.to_qalc([0.0, 0.0, 0.0])
print(imported.validation.to_dict())
print(imported.hamiltonian.eigenpairs(k=min(6, hr.num_wann)).eigenvalues)
```

The Bloch matrix is evaluated with

\[
H(\mathbf{k})=\sum_{\mathbf R}
\frac{e^{2\pi i\,\mathbf{k}\cdot\mathbf R}}{N_{\mathrm{deg}}(\mathbf R)}
H(\mathbf R),
\]

where the degeneracy factor is applied once. Wannier90 energy values are in eV. The adapter checks that the selected Bloch matrix is Hermitian before wrapping it in a QALC Hamiltonian.

The importer intentionally does not invent information absent from hr.dat. It does not infer lattice vectors, Wannier centres, orbital labels, spin labels, or a finite-sample geometry. It returns one Bloch Hamiltonian at the explicitly selected k-point; it does not compute a Brillouin-zone invariant from a single point or construct an open-boundary flake.

### Wannier90 combined tight-binding files

The official `seedname_tb.dat` output combines the real-space Hamiltonian and position-operator matrices with the three Cartesian lattice vectors. The lattice vectors are in Angstrom; the combined file's energy and position data are documented in eV and Angstrom. QALC parses both matrix sections and validates that the position-operator section repeats the Hamiltonian R-vector sequence exactly.

```python
from qalc_bundle import save_model_bundle
from qalc_integrations import read_wannier90_tb

tb = read_wannier90_tb("seedname_tb.dat")
imported = tb.to_qalc([0.0, 0.0, 0.0])
save_model_bundle(imported, "model-Gamma.qalc")

print(tb.lattice_vectors_angstrom)
print(tb.position_operator_bloch([0.0, 0.0, 0.0]).shape)  # (3, num_wann, num_wann)
```

The `.qalc` bundle stores the selected Bloch Hamiltonian, lattice vectors in metadata, the real-space position arrays, and their matching R vectors as checksummed auxiliary arrays. The position operator is not mixed into the Hamiltonian; its three Cartesian components remain separate.

`position_operator_bloch(k)` returns the Hermitian part of each Cartesian Bloch position matrix by default, matching the interpolation convention used by WannierBerri. Pass `hermitian=False` to retrieve the unprojected Fourier sum of the source TB position blocks for diagnostics. The real-space arrays stored in the model and bundle are never changed by this projection. This distinction matters: the direct convention-II Fourier sum can have a non-zero anti-Hermitian component even when the underlying real-space position blocks are parsed correctly.

The TB file stores the position data in Wannier90 convention II. This remains the default output convention. Pass `convention_ii_to_i=True` to `position_operator_bloch` to subtract the Wannier-centre vectors from the onsite diagonal and convert the Bloch matrices to convention I, matching WannierBerri's default `System_R.from_tb_dat` behavior. QALC infers those Cartesian centres from the real diagonal of the degeneracy-weighted R=0 position block; `wannier_centers_cart_angstrom()` exposes the inferred `(num_wann, 3)` array. If there is no unique R=0 block, the conversion is rejected rather than guessing. The stored real-space matrices remain in their original convention-II form.

The pinned real-material interoperability checks cover both Fe and Te from the official [Wannier tutorials snapshot](https://github.com/wannier-developers/wannier-tutorials/tree/1ea0739ca792092de14d492fe035a7f251c5f8d6/2022_05_Trieste/DAY2_WBERRI/advanced/symmetrization). Fe (18 Wannier functions, 27 R vectors) and Te (24 Wannier functions, 195 R vectors) are each compared with WannierBerri 26.11 on 37 points from their matching .win paths. The comparison checks the three Cartesian position components in convention II, their Hermitian-projected Bloch matrices, Wannier-centre inference and convention-I conversion. The Te Hamiltonian is also checked on the same 37 points: all 24 band energies agree within 1.86517468137e-14 eV and the directly interpolated Bloch matrices within 9.76998110138e-15 eV. A `.qalc` bundle round trip using the Te source file also preserves its Hamiltonian, Cartesian lattice metadata, 195 R vectors and the full `(195, 3, 24, 24)` position array; the 5,391,360-byte uncompressed array is stored in a 5,101,877-byte bundle. The values and exact residuals are recorded in [TESTED_ENVIRONMENT.md](../TESTED_ENVIRONMENT.md). These are cross-reader consistency checks using the same Wannier TB input, not comparisons against independent electronic-structure calculations or experimental measurements.

The WSVEC file is not embedded in `seedname_tb.dat`: when the source run used `use_ws_distance=.true.` without `write_ndegen_applied`, supply the matching `seedname_wsvec.dat` to `read_wannier90_tb(..., wsvec_path=...)` or the CLI `--wsvec` option. QALC applies the per-pair shifts to both H and the position-operator interpolation. When `write_ndegen_applied=.true.`, the HR/TB blocks already carry the expanded R list and weights, so the WSVEC file is informational only.

The live combined-TB/WSVEC test uses a Git-blob-pinned external pair from [mathunje/sbewh](https://github.com/mathunje/sbewh/tree/0f40ca05262372d1fee0851c3c9e9e9518d64f2e/code/tests/data): [example_tb.dat](https://github.com/mathunje/sbewh/blob/0f40ca05262372d1fee0851c3c9e9e9518d64f2e/code/tests/data/example_tb.dat) and [example_wsvec.dat](https://github.com/mathunje/sbewh/blob/0f40ca05262372d1fee0851c3c9e9e9518d64f2e/code/tests/data/example_wsvec.dat). It compares folded-grid QALC interpolation with an independently expanded R+T sum at seven generic k-points. Maximum H, raw-position and projected-position differences are 8.8822e-16 eV, 9.1189e-16 Angstrom and 8.8818e-16 Angstrom, respectively. A derived expanded-output regression also verifies that an informational write_ndegen_applied=true WSVEC file is not applied twice. This fixture's material identity is not documented; the test establishes file-format/interpolation consistency, not material accuracy. Detailed provenance and logs are in [TESTED_ENVIRONMENT.md](../TESTED_ENVIRONMENT.md).

See the [official Wannier90 `write_tb` parameter](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/parameters/) and [combined TB file specification](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/).

## Wannier90 Wigner-Seitz distance corrections

The WSVEC text reader also defaults to a 256 MiB file-size limit and checks the byte count before decoding/reading the full input. This can be raised with `max_file_bytes` in the Python API or `--max-wsvec-file-bytes` in the CLI.

For safety, the reader defaults to at most 1,000,000 total Wigner-Seitz translations (in addition to the per-element maximum of eight). Raise `max_total_shifts` in the Python reader or `--max-wsvec-shifts` in the CLI deliberately only when adequate memory is available.

For outputs generated with `use_ws_distance = .true.`, a Hamiltonian matrix element depends on its own Wannier-pair displacement. The paired `seedname_wsvec.dat` file records the superlattice translations `T` for each `(R,m,n)`. QALC applies the Fourier phase average over `R+T`, with each contribution weighted by `1 / (ndegen(R) * number_of_shifts)`. This is element-specific, not one phase factor per whole R-block. Import provenance distinguishes whether a WSVEC file was supplied (`wsvec_file_supplied`) from whether WS translations were applied or recorded as pre-applied (`wsvec_file_used`). With `use_ws_distance=.false.` and no pre-applied weights, the file is validated but the ordinary HR Fourier convention is retained.

```python
from qalc_integrations import read_wannier90_hr

hr = read_wannier90_hr(
    "seedname_hr.dat",
    wsvec_path="seedname_wsvec.dat",
)
print(hr.ws_distance_enabled, hr.wsvec_already_applied)
imported = hr.to_qalc([0.25, 0.0, 0.0])
print(imported.metadata["wsvec_file_used"])
```

When the WSVEC header contains `write_ndegen_applied=.true.`, Wannier90 has already applied the real-space degeneracy weights. If `use_ws_distance=.true.`, the HR output is on the expanded `R+T` list and QALC treats WSVEC as informational; if `use_ws_distance=.false.`, the HR list is not WS-expanded but its degeneracy weights are already applied. In both cases QALC records the flag and does not apply the weights or shifts a second time. The pinned LaCoO3 tutorial reference uses `use_ws_distance=.true.` without pre-applied weights; QALC validates its one-band dispersion at 371 k-points. See the [official WSVEC format](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/) and [Wannier90 implementation](https://github.com/wannier-developers/wannier90/blob/develop/src/ws_distance.F90).
### Wannier90 overlap-file semantics

The standard `seedname_hr.dat` Hamiltonian is expressed in the output Wannier-function basis. In the standard Wannier90 construction, the Wannier functions are formed from Bloch states using a unitary `U(k)` rotation; this basis is orthonormal, so the Hamiltonian imported from `seedname_hr.dat` is an ordinary eigenproblem, `H(k)c = E c`, not a generalized `H(k)c = E S(k)c` problem. The adapter therefore does not attach a separate overlap matrix.

Do not confuse the following Wannier90 files with a generalized-eigenproblem overlap matrix:

- `seedname.mmn` contains `M_mn(k,b) = <u_mk | u_n,k+b>`, overlaps between cell-periodic Bloch states at neighboring k-points used as input to the Wannierization procedure. These are not the `S(k)` matrix between the output Wannier orbitals.
- `seedname.r.dat` contains position-operator matrix elements `<m,0|r|n,R>`, not overlap elements.
- The official Wannier90 output-file guide documents `seedname_hr.dat`, `seedname.r.dat`, and `seedname.mmn` with these distinct meanings; it does not document a `seedname_sr.dat` output.

See the [Wannier90 methodology](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/methodology/), [file-format reference](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/), and [post-processing overlap definition](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/postproc/). For a different upstream code that genuinely exports a non-orthogonal-basis overlap matrix in the same basis as its Hamiltonian, use `from_external_matrix(H, overlap=S, ...)` or add a provider adapter only after that file/API contract has been verified.



For unusually large files, the parser defaults to a five-million-record allocation guard. A caller can raise max_records deliberately when adequate memory is available.


## End-to-end Wannier90 reference validation

The dedicated CI job downloads the official Wannier-tutorials silicon example at a pinned repository commit and verifies the Git blob IDs before reading the files. The dataset contains 8 Wannier functions, 93 Wigner-Seitz vectors, and a 190-point reciprocal-space path. QALC reconstructs all eight eigenvalues at every point and compares them with the bundled Wannier90 \`silicon_band.dat\` reference, in addition to checking Hermiticity and eigenpair residuals.

The tutorial data is not copied into the QALC repository. The pinned source is [the official Wannier-tutorials example directory](https://github.com/wannier-developers/wannier-tutorials/tree/1ea0739ca792092de14d492fe035a7f251c5f8d6/2022_05_Trieste/DAY4_PM_1_PythTB/A/example_a). The reference-format documentation is maintained by the [Wannier90 project](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/).

## Independent Wannier90 cross-reader validation with TBmodels

QALC's live validation suite also compares its Wannier90 HR interpolation with [TBmodels](https://tbmodels.greschd.ch/en/latest/), an independent tight-binding model reader/evaluator. This is a test-time cross-check, not a TBmodels adapter: TBmodels is not imported by QALC at runtime and is not required for normal installation.

The dedicated CI job pins TBmodels 1.4.3 and uses its documented [`Model.from_wannier_files`](https://tbmodels.greschd.ch/en/latest/reference.html) loader with `hr_file` and, where applicable, `wsvec_file`. It evaluates `hamilton(k, convention=2)` and `eigenval(k)` so QALC's complex Bloch matrices and spectra can be compared directly in the Wannier gauge. The fixtures are the same Git-blob-pinned Wannier90 files used by the QALC reference workflow.

Six generic reduced-coordinate k-points are checked for each model:
- Official tutorial silicon HR model: 8 Wannier orbitals; maximum absolute matrix difference `4.4409111567e-15` eV and maximum eigenvalue difference `7.1054273576e-15` eV.
- Spin-orbit-coupled CrI3 HR+WSVEC model: 56 spinor Wannier functions and 83 R vectors; maximum absolute matrix difference `3.55271370824e-15` eV and maximum eigenvalue difference `1.24344978758e-14` eV.

These results establish close agreement between two software implementations on identical input data. They do not establish independent DFT or experimental accuracy, and they do not make TBmodels a supported QALC runtime integration.

## Kwant finite systems

The adapter follows the [Kwant 1.5.0 FiniteSystem matrix API](https://kwant-project.org/doc/1/reference/generated/kwant.builder.FiniteSystem). Kwant is optional and is not imported by QALC itself. On Linux, the reproducible conda-forge environment for the live integration test is `conda env create -f QALC-1.0.0/environment-kwant.yml` (from the repository root), followed by `conda activate qalc-kwant`. Build and finalize a finite Kwant system with the upstream package, then pass that object to the adapter:

```python
import kwant
from qalc_integrations import from_kwant

# builder is a Kwant Builder constructed by the user's model code.
system = builder.finalized()
imported = from_kwant(system, params={"gate": 0.25})

print(imported.validation.to_dict())
print(imported.metadata["orbitals_per_site"])
spectrum = imported.hamiltonian.eigenpairs(k=6)
print(spectrum.eigenvalues)
```

The adapter requests a sparse Hamiltonian matrix and the row/column orbital counts from the finalized system. It verifies that both orbital layouts agree and that their total dimension matches the matrix. The imported basis order is Kwant's finalized-system site order.

When the finalized system exposes its public `sites` sequence and each site's `pos`, QALC also stores Cartesian site positions as a checksummed auxiliary array. The numeric Hamiltonian and these positions can be reconstructed as a generic finite Kwant graph with `reconstruct_kwant_system(imported)`. Reconstruction is verified against the original imported matrix and preserves nonuniform orbital counts. It does not recreate the original lattice primitive vectors, site-family identity, tags as executable site objects, translational symmetry, attached lead objects, or user functions. Site family names and tag representations are retained as provenance; a system with leads reconstructs only its finite region. If public site geometry is unavailable or inconsistent, QALC explicitly marks the import as matrix-only.

Kwant model units are user-defined, so QALC does not assign an energy unit or perform unit conversion. Parameter values supplied to `from_kwant` are retained in import metadata and must be JSON-compatible. The optional live tests in `test_kwant_live.py` construct real one- and multi-orbital finite models, including nonuniform site orbital counts, and compare reconstructed matrices against the imported Hamiltonian.

A finite-region round trip can be performed as follows:

```python
from qalc_bundle import save_model_bundle, load_model_bundle
from qalc_integrations import from_kwant, reconstruct_kwant_system

# finalized is a Kwant finalized finite system created by trusted model code.
imported = from_kwant(finalized, params={"gate": 0.25})
save_model_bundle(imported, "finite-system.qalc")
reopened = load_model_bundle("finite-system.qalc")
rebuilt = reconstruct_kwant_system(reopened)

# Confirm that the reconstructed graph has the saved finite Hamiltonian.
import numpy as np
np.testing.assert_allclose(
    rebuilt.hamiltonian_submatrix(sparse=True).toarray(),
    reopened.hamiltonian.assemble(format="dense"),
    atol=1e-10,
)
```

This round trip preserves the finite-region matrix and site positions, not the original lead objects or translational symmetry.


## Reconstructing Wannier90 real-space models

Wannier90 HR imports store real-space Hamiltonian blocks, R vectors, degeneracy weights and per-element WSVEC translation data (when present) in checksummed bundle arrays. After loading a `.qalc` file, call `reconstruct_wannier90_hr(imported)` to restore a `Wannier90HR` object that can evaluate H(k) at new reduced-coordinate k-points. Combined TB imports also preserve the lattice and all three Cartesian position-operator arrays; `reconstruct_wannier90_tb(imported)` restores that numeric Hamiltonian-plus-position model. These are numeric source snapshots, not preservation of the original input files or complete Wannierization workflow.

## PythTB 2.x tight-binding models

PythTB is optional. Install the extra with `python -m pip install 'qalc-research-prototype[pythtb]'` or install PythTB 2.x separately. The adapter calls the public `TBModel.hamiltonian` method and does not make PythTB a mandatory QALC dependency.

For a periodic model, provide one reduced-coordinate k-point. The adapter sets `flatten_spin_axis=True`, so spinful models are imported into a single matrix basis with the spin axis flattened. Scalar model parameters can be supplied through `params`; array-valued sweeps are rejected because this interface imports exactly one matrix.

```python
from pythtb import Lattice, TBModel
from qalc_integrations import from_pythtb

lattice = Lattice(
    lat_vecs=[[1.0]],
    orb_vecs=[[0.0], [0.5]],
    periodic_dirs=[0],
)
model = TBModel(lattice=lattice, spinful=False)
model.set_onsite([0.2, -0.1])
model.set_hop(-0.7, 0, 1, [0])
model.set_hop(0.25, 0, 1, [1])

imported = from_pythtb(model, k_point=[0.25])
print(imported.validation.to_dict())
print(imported.metadata['bloch_convention'])
print(imported.hamiltonian.eigenpairs(k=2).eigenvalues)

# Save the complete numeric Hamiltonian snapshot in the .qalc bundle.
from qalc_bundle import save_model_bundle, load_model_bundle
from qalc_integrations import reconstruct_pythtb_model

save_model_bundle(imported, "pythtb-model.qalc")
reopened = load_model_bundle("pythtb-model.qalc")
rebuilt_model = reconstruct_pythtb_model(reopened)

# Check a second k-point, not only the matrix used for import.
import numpy as np
expected = model.hamiltonian(
    k_pts=np.asarray([[0.431]]), flatten_spin_axis=True
)[0]
actual = rebuilt_model.hamiltonian(
    k_pts=np.asarray([[0.431]]), flatten_spin_axis=True
)[0]
np.testing.assert_allclose(actual, expected, atol=1e-12)
```

The adapter preserves PythTB's convention-I orbital-position phases. It also copies the public source-model descriptors `lat_vecs`, `orb_vecs`, `periodic_dirs`, `dim_r`, `dim_k`, `norb`, `spinful`, and `nspin` into the JSON-compatible `source_geometry` metadata when those properties are exposed. Lattice vectors are stored in Cartesian coordinates and orbital positions in reduced (fractional) coordinates, matching PythTB's definitions. For PythTB 2.x models exposing the documented numeric `onsite` and `hoppings` properties, QALC also stores onsite terms, hopping amplitudes, orbital pairs, and hopping displacement vectors as checksummed auxiliary arrays. Each displacement is stored in the full real-space dimension (`dim_r`); components along open directions are required to be zero. Parameterized models are copied through `with_parameters(**params)` and materialized into numeric terms; original Python callables are not stored. The snapshot can be reconstructed and matrix-checked with `reconstruct_pythtb_model` after installing PythTB. This snapshot represents the numeric single-particle Hamiltonian and unit-cell lattice/basis, not a byte-for-byte clone of the upstream object: it does not preserve callable definitions, user code, or independently attached position-operator/observable data. It also preserves the public `assume_position_operator_diagonal` flag so a reconstructed model does not silently revert to PythTB's default assumption, but the flag is not a substitute for the missing operator matrices. Models whose source API does not expose the required numeric data remain matrix-only and record why. For finite zero-dimensional PythTB models, omit `k_point`; the adapter calls `hamiltonian()` without a k-point axis. See the [PythTB TBModel documentation](https://pythtb.readthedocs.io/en/latest/generated/pythtb.TBModel.html) and [Lattice documentation](https://pythtb.readthedocs.io/en/latest/generated/pythtb.Lattice.html) for the property definitions.

## Generic external matrix import

When an upstream application can export a finite matrix but does not yet have a dedicated adapter, use the generic matrix interface. It accepts a dense NumPy array or SciPy sparse matrix and an optional overlap matrix.

```python
from qalc_integrations import from_external_matrix

imported = from_external_matrix(
    H_external,
    provider="my electronic-structure code",
    overlap=S_external,  # omit for an orthonormal basis
    metadata={
        "energy_unit": "eV",
        "basis_order": "site-major, then orbital, then spin",
        "parameters": {"fermi_energy_eV": 0.0},
    },
)
print(imported.validation.to_dict())
spectrum = imported.hamiltonian.eigenpairs(k=8)
```

The provider is mandatory. QALC supplies explicit “not supplied” metadata for units, basis ordering, geometry and boundary conditions unless the caller provides them. No automatic unit conversion or basis permutation occurs. For overlap matrices of dimension at most 256, QALC checks positive definiteness using a dense Hermitian eigensolve; for larger matrices the current Hamiltonian core reports that positive definiteness was not established rather than silently claiming it was proven.

## Sparse finite-matrix NPZ imports

The generic matrix interface also supports SciPy CSR/CSC NPZ files in the CLI. Use `--matrix-format scipy_sparse_npz` with a sparse Hamiltonian `--input` and optional separate `--overlap-input`. The loader accepts only the five standard CSR/CSC archive members, rejects duplicate or unexpected entries, and checks expanded archive size before SciPy loads it. The existing dense NumPy H/S NPZ format remains the default.

## Matrix Market sparse matrix imports

The CLI also accepts square Matrix Market coordinate files for sparse H and optional S. Set `--matrix-format matrix_market`, pass H through `--input`, and optionally pass S through `--overlap-input`. Dense Matrix Market array-format files are intentionally rejected. The loader validates the banner, field/symmetry declaration, square dimensions, file-byte limit and a conservative coordinate-entry limit before calling SciPy's parser; QALC then performs its normal matrix/Hermiticity and overlap checks.

## Common import result

All three import paths return an ImportedHamiltonian with:

- hamiltonian: a QALC sparse Hamiltonian, suitable for the existing validation and eigenpair APIs;
- metadata: provider, source description, basis/unit context and explicit omissions;
- validation: the QALC structural/Hermiticity report.

A successful Hermiticity audit is a matrix-consistency check. It does not prove that the external model's physical assumptions, units, basis construction, or boundary conditions are appropriate.

## Current boundaries

- Only Hermitian matrices are accepted by these initial wrappers.
- The generic matrix adapter accepts an explicit non-orthogonal overlap matrix. The standard Wannier90 `seedname_hr.dat` is already in the orthonormal Wannier-function basis; `seedname.mmn` and `seedname.r.dat` have different meanings and are not substitutes for generalized-eigenproblem S. The Kwant and PythTB adapters import their documented tight-binding Hamiltonian matrices and do not expose a separate S matrix through the current adapter contracts.
- Each Wannier90 import initially stores one selected Bloch matrix, but its `.qalc` source snapshot also preserves real-space HR/WSVEC data. `reconstruct_wannier90_hr` and `reconstruct_wannier90_tb` can therefore evaluate new k-points after import. This does not build finite supercells or calculate Chern numbers.
- The Kwant adapter currently imports finite-system matrices; lead scattering data and translationally infinite systems are not converted into QALC models.
- The PythTB adapter imports one selected matrix per call. Numeric PythTB 2.x onsite/hopping data and source geometry can additionally be retained and reconstructed from a bundle. Array-valued parameter sweeps, symbolic/callable source-code preservation, and serialization of a separately generated finite supercell/cut remain unsupported.
- Non-Hermitian, energy-dependent and time-dependent external models need separate interfaces.

See the [QALC 2.0.0 roadmap](ROADMAP_2.0.md) for the release plan.

### End-to-end LaCoO3 WSVEC reference

The official Wannier tutorials repository is pinned at commit `1ea0739ca792092de14d492fe035a7f251c5f8d6`. Its LaCoO3 directory supplies `lco_hr.dat`, `lco_wsvec.dat`, `lco_band.kpt` and `lco_band.dat`. QALC compares the imported single band at all 371 k-points to the tutorial reference; the maximum absolute energy error is 2.42905052357e-05 eV, with Hermiticity residual 8.9e-17 and eigenpair residual 2.23e-17. Git blob hashes are pinned and checked in the dedicated CI job. See [the source directory](https://github.com/wannier-developers/wannier-tutorials/tree/1ea0739ca792092de14d492fe035a7f251c5f8d6/2022_05_Trieste/DAY3_AM_TRIQS/QE/mlwf).