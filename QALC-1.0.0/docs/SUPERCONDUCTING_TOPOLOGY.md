# Two-dimensional chiral p-wave superconducting topology (0.8.7)

## Model and conventions

The model is a spinless square-lattice superconductor with nearest-neighbour
normal hopping `-t`, chemical potential `mu`, and oriented pairing links

\[
\Delta_{\mathbf r,\mathbf r+\hat x}=\Delta,\qquad
\Delta_{\mathbf r,\mathbf r+\hat y}=i\Delta,
\]
with the reversed links fixed by fermionic antisymmetry,
`Delta[j,i] = -Delta[i,j]`. The particle-first Nambu basis is

\[
\Psi=(c_1,\ldots,c_N,c_1^\dagger,\ldots,c_N^\dagger)^T,
\]

and QALC assembles

\[
H_{\rm BdG}=\begin{pmatrix}h&\Delta\\-\Delta^*&-h^*\end{pmatrix},
\qquad C=\tau_xK,
\qquad \tau_xH_{\rm BdG}^*\tau_x=-H_{\rm BdG}.
\]

With the Fourier convention used by the code, the Bloch matrix is

\[
H(k_x,k_y)=\begin{pmatrix}\xi(\mathbf k)&\Delta(\mathbf k)\\
\Delta(\mathbf k)^*&-\xi(\mathbf k)\end{pmatrix},
\]

where

\[
\xi(\mathbf k)=-2t(\cos k_x+\cos k_y)-\mu,
\qquad
\Delta(\mathbf k)=2i\Delta\sin k_x-2\Delta\sin k_y.
\]

For real nonzero `t` and `Delta`, gap closings occur at the four
particle-hole-invariant momenta and at `mu = -4t, 0, +4t`. The code checks
these conditions analytically before calling a discretized momentum-space
algorithm; this is important because a finite FHS mesh, especially an odd
mesh, can miss an exact transition momentum.

For `t > 0` and nonzero pairing, the clean phase regions in this convention
are:

| Chemical-potential interval | Occupied BdG Chern number |
|---|---:|
| `mu < -4t` | 0 |
| `-4t < mu < 0` | +1 |
| `0 < mu < 4t` | -1 |
| `mu > 4t` | 0 |

The Chern sign is convention-dependent; the explicit Fourier/pairing
orientation above fixes QALC's sign for this implementation.

## Numerical diagnostics

`chiral_pwave_bulk_topology()` calculates the occupied-band Chern number with
the FHS lattice-gauge method already used elsewhere in QALC. Its `mesh_size`
controls momentum resolution; `minimum_direct_band_gap` is the smallest
sampled direct band gap and is not a continuum minimization certificate.

`chiral_pwave_square_lattice()` builds sparse open or periodic matrices.
Periodic dimensions must each be at least three, avoiding ambiguous parallel
bonds on the smallest rings. Optional scalar onsite disorder is uniform in
`[-W,+W]` and reproducible from `disorder_seed`.

`bdg_bott_index()` duplicates physical coordinates for particle and hole
basis states and calculates the Bott index of the negative-energy BdG
projector on a periodic torus. It is a finite-size real-space invariant; a
resolved zero-energy occupied/unoccupied gap is required.

`bdg_local_chern_marker()` applies the open-boundary Bianco--Resta marker and
sums particle/hole contributions at each physical site. The total marker of a
finite open sample is expected to cancel; the interior-cell average is the
useful finite-size estimate. It should be checked for convergence with size
and boundary trimming.

`bdg_subgap_edge_diagnostics()` diagonalizes an open flake and reports
energies lying inside a supplied clean bulk gap together with their geometric
boundary weights. For large matrices the sparse solver returns only a finite
set of eigenpairs nearest zero and flags possible truncation. This routine
does not calculate edge group velocity, chirality, spectral flow, or a
Majorana invariant. Boundary localization alone is not proof of topological
protection.

## Reproduce the Stage 9 sweeps

From the project root:

```bash
python stage9_superconducting_topology.py --output-dir outputs/stage9
```

The script writes `phase_sweep.csv`, `disorder_sweep.csv`,
`stage9_validation.json`, `clean_phase_sweep.png`, and
`disorder_bott_sweep.png`. The default run compares the clean FHS integer with
the finite-torus Bott index at eight chemical potentials and examines three
seeded disorder realizations at each selected disorder amplitude.

## Interpretation limits

This is a non-interacting, static mean-field lattice model with externally
specified pairing. No gap self-consistency, competing-order calculation,
finite-temperature physics, Coulomb interaction, realistic material
parameterization, or experimental observable is calculated. The disorder
samples establish robustness only for the finite lattices and realizations
actually recorded; they do not define a universal critical disorder strength.
