# Many-body exact diagonalization: scope and next steps

## Why this is a separate layer

QALC's existing SiteBasis describes one-particle states (site × orbital/spin
labels). It is not the tensor product of local spin or occupation states.
Similarly, the generic sparse Hamiltonian can hold any finite matrix, but it
does not by itself construct a many-body Fock basis, apply creation/annihilation
operators, or store a tensor-network state.

The new qalc_manybody.py module is an intentionally narrow first many-body
step. It implements spin-1/2 nearest-neighbour XXZ chains in a fixed total
magnetization sector. It is separate from the one-particle basis and returns a
validated sparse QALC Hamiltonian, so QALC's existing sparse Lanczos solver
can be reused without conflating the two basis concepts.

## Implemented model

For local spin operators with \(\hbar=1\),

\[
H = \sum_{\langle i,j\rangle}
\left[J_{xy}(S_i^xS_j^x+S_i^yS_j^y)+J_zS_i^zS_j^z\right]
+h_z\sum_iS_i^z.
\]

The basis fixes \(N_\uparrow\), with each bit representing one up spin.
Therefore,

\[
\dim\mathcal H_{N_\uparrow}=\binom{N}{N_\uparrow},
\qquad
S^z_{\mathrm{tot}}=N_\uparrow-\frac{N}{2}.
\]

The exchange convention gives an off-diagonal spin-swap matrix element
\(J_{xy}/2\) and a diagonal bond contribution \(J_z/4\) for parallel spins
or \(-J_z/4\) for antiparallel spins. The uniform longitudinal field is
constant within a fixed-\(S^z\) sector.

Open chains are the default. Periodic chains add one closing bond and require
at least three sites so that the graph does not contain ambiguous duplicate
bonds. The default sector is the one nearest to zero magnetization.

## Resource guards and benchmark output

The default maximum basis dimension is 250,000 states. This is a deliberate
safety guard, not a universal exact-diagonalization limit. Users can raise it
explicitly after checking available memory. The builder reports:

- the exact sector dimension and number of nonzero matrix elements;
- the actual CSR data/index/row-pointer array bytes;
- the size of a hypothetical dense complex128 matrix;
- model-build and eigensolver wall times;
- the ground-state energy and normalized eigenpair residual.

The CSR byte count is only matrix-array storage. It does not include Python's
basis lookup dictionary, Lanczos work vectors, sparse-factorization workspace,
allocator overhead, or process peak RSS. Do not label it as total memory use.

Run a reproducible example from the project directory:

    python -m examples.heisenberg_ed_benchmark --sites 18 --n-up 9

The same command can be used with several sizes and sectors to measure how
the actual runtime and CSR storage scale on the machine performing the run.
The CI tests verify small-chain reference spectra and a 48,620-dimensional
sector with sparse Lanczos; CI timings are not published as hardware-independent
performance results.

## Ground-state observables and entanglement

The ED model accepts a normalized pure-state vector in the exact sector basis.
It does not silently normalize arbitrary input. The API now provides:

- \`spin_expectation(state, i, component)\` for local spin expectation values;
- \`spin_correlation(state, i, j, component)\` and
  \`spin_dot_correlation(state, i, j)\`;
- \`spin_correlation_matrix(state, component)\`;
- \`reduced_density_matrix(state, subsystem_sites)\`, which traces out the
  complement and respects the requested subsystem-site ordering;
- \`entanglement_spectrum(state, subsystem_sites)\` and
  \`entanglement_entropy(state, subsystem_sites, base=2)\`.

The API also provides `energy_expectation(state)` and
`energy_variance(state)` for energy and eigenstate-convergence checks, plus
`entanglement_profile(state)` for entropy across every contiguous open-chain
cut. The energy variance is evaluated as
`<H^2> - <H>^2 = ||H|psi>||^2 - <H>^2`. It is zero for an exact eigenstate
up to floating-point error and positive for a generic superposition of
eigenstates. It is useful when checking convergence of approximate variational
states, but does not replace energy and observable comparisons.

For a pure state, each cut's entropy can be calculated from the smaller side,
using equality of the two complementary entropies. The benchmark example now
prints energy variance, the full contiguous-cut entropy profile, half-chain
entropy, and nearest-neighbour spin-dot correlations.

For fixed total \(S^z\), one-point x/y magnetizations vanish within the selected
sector. For distinct sites, the x and y two-point correlators are equal in this
sector because the pair-creation and pair-annihilation parts leave the sector.
The code computes the remaining spin-exchange matrix elements exactly.

The reduced density matrix is dense. Its default maximum dimension is 1024
(\(2^{10}\)); increasing the guard is the caller's responsibility. The
implementation groups amplitudes by traced-out environment configurations
and does not construct a full \(2^N\)-component state vector.

For a two-site antiferromagnetic singlet, the tests verify
\(\langle S_i^\alpha S_j^\alpha\rangle=-1/4\) for each component,
\(\langle \mathbf S_i\cdot\mathbf S_j\rangle=-3/4\), and one-site entropy
\(S_A=\log_2 2=1\) bit. The benchmark example now prints half-chain entropy
and nearest-neighbour spin-dot correlations alongside its resource statistics.
These observables make matched ED/DMRG validation possible. An optional,
narrow Quimb bridge is provided for an initial ED-versus-DMRG comparison; the
bridge delegates tensor-network optimization to Quimb and is not an original
QALC DMRG algorithm.

## Why the 14–20-site rule is not universal

The Hilbert-space wall depends on local dimension and conserved quantities.
For a spin-1/2 Heisenberg chain in a fixed-\(S^z\) sector, the dimension is
\(\binom{N}{N_\uparrow}\). For the spin-conserving Hubbard model in a sector
with fixed \(N_\uparrow,N_\downarrow\), it is
\(\binom{N}{N_\uparrow}\binom{N}{N_\downarrow}\). At half filling, a 14-site
Hubbard sector with seven up and seven down electrons has 11,778,624 states,
whereas the 20-site balanced Heisenberg sector has 184,756 states. Sparse
matrix structure, nonzero count, symmetries, requested observables, and
available memory also matter. Site count alone is therefore an inadequate
benchmark specification.

The helper hubbard_sector_dimension currently reports this combinatorial
dimension only. It does not construct or solve a Hubbard Hamiltonian.

## Relationship to MPS, DMRG, and PEPS

Exact diagonalization (ED) is a valuable reference for small systems: it gives
the full spectrum when requested and numerically controlled low eigenpairs,
and it can validate approximate methods on matched finite models. It does not
remain efficient as the relevant many-body sector grows exponentially.

Matrix product states (MPS) provide a compressed representation particularly
effective for many one-dimensional low-energy states. DMRG is commonly
understood as a variational optimization within the MPS family. The area-law
picture explains why modest bond dimensions can work well for many gapped
one-dimensional ground states; critical systems can have logarithmic
corrections, and highly entangled excited states or real-time dynamics can
require rapidly growing bond dimensions. Area-law behaviour is a useful guide,
not a guarantee that any calculation is cheap or accurate.

PEPS is a natural tensor-network family for two-dimensional lattices, but its
contraction and optimization are substantially more demanding than the
one-dimensional MPS/DMRG workflow. A 4 x L cylinder represented as a
snake-ordered MPS is a useful later comparison, but its entanglement cost
grows with cylinder width. It should not be presented as a PEPS calculation.

## Benchmark plan

A defensible ED-versus-DMRG benchmark should use identical Hamiltonian
conventions, coupling values, boundaries, and quantum-number sectors.

1. Start with the isotropic spin-1/2 Heisenberg chain, Jxy=Jz=1, open
   boundaries, and the lowest-energy state in the same total-Sz sector.
2. Compare ground-state energy per site, selected spin correlations and
   entanglement profiles (now implemented for the initial isotropic-chain
   bridge), then add a validated energy-variance or residual diagnostic.
   Track convergence against DMRG bond dimension and discarded weight, wall
   time, and measured peak memory. The bridge now records actual final bond
   sizes and solver time, but does not yet record the full sweep-by-sweep
   discarded-weight history or process peak memory.
3. Use ED only where the selected sector remains manageable. Increase chain
   length and DMRG bond dimension separately; report the hardware and software
   versions so timing comparisons are interpretable.
4. After the isotropic-chain integration test, extend the adapter only with
   independent validation for XXZ couplings and nonzero fields, including an
   explicit sector-selection strategy. Then add the 1D Hubbard chain with
   fermionic sign tests, and only later a narrow 2D cylinder. Treat PEPS as a
   separate backend with separate contraction and convergence diagnostics.

QALC provides the spin-chain ED reference plus an optional Quimb DMRG2 adapter.
The adapter currently accepts only even-length, open-boundary, zero-field,
isotropic antiferromagnetic spin-1/2 chains in the balanced total-Sz=0 sector.
It initializes Quimb from a Néel product state, records the DMRG energy history,
measures the total-Sz expectation, adjacent-bond spin-dot correlations, and
the entropy at every contiguous open-chain cut. The correlation and entropy
observables are evaluated directly as MPS contractions (two-site reduced
expectations and Quimb's squared Schmidt weights), not by expanding the full
state vector.
The adapter compares those quantities with the ED reference in the example
and integration tests. It also records the requested bond-dimension schedule
separately from the actual final MPS bond size at every cut, and times the
DMRG solve separately from the full adapter call. These are descriptive
measurements from the run, not hardware-independent performance claims. It is
not a symmetry-blocked U(1) MPS implementation,
so the measured magnetization must not be confused with a structural
quantum-number constraint.

Install the optional dependency on Python 3.11 or newer with
`python -m pip install -e ".[tensornetwork]"`, then run
`python -m examples.heisenberg_dmrg_compare --sites 10`. The CI integration
tests compare Quimb DMRG2 ground-state energies, adjacent-bond spin-dot
correlations, and all contiguous-cut entropies with QALC fixed-sector ED for
small chains. Energy variance is now evaluated as
`<H^2> - <H>^2` using an MPS/MPO contraction. It is reported explicitly and
tested against small-system exact ground states; it should be used alongside,
not instead of, the DMRG convergence flag and independent observable checks.

There is still no native QALC MPS type, general anisotropic/finite-field DMRG
adapter, Hubbard Hamiltonian or fermionic operator algebra, PEPS solver, or
2D tensor-network implementation. The bridge is a controlled interoperability
layer, not an original DMRG method.

## References

- Quimb documentation, 1D algorithms and tensor-network DMRG API:
  https://quimb.readthedocs.io/en/latest/tensor/tensor-1d.html
- U. Schollwöck, "The density-matrix renormalization group in the age of
  matrix product states," Annals of Physics 326 (2011), 96–192,
  doi:10.1016/j.aop.2010.09.012.
- M. C. Bañuls, "Tensor Network Algorithms: a Route Map," Annual Review of
  Condensed Matter Physics 14 (2023), 173–197,
  doi:10.1146/annurev-conmatphys-040721-022705.
- M. Innerberger et al., "Electron-light interaction in nonequilibrium: exact
  diagonalization for time-dependent Hubbard Hamiltonians," Computer Physics
  Communications 252 (2020), 107055,
  doi:10.1016/j.cpc.2020.107055.
