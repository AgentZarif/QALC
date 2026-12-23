# Scientific scope, assumptions, and limitations

## What this software is

This document covers the QALC Core engine in the QALC 2.x package line and the QALC 3 unified-engine development branch. QALC Core is a finite-system model-Hamiltonian and computational-topology research prototype with numerical routines and benchmark tests. It does not describe the separate Furqan PDE engine or Superatom TI continuum solver. Version 0.8.1 added finite simple-graph geometries and graph tight-binding construction; version 0.8.2 adds explicit site/internal basis ordering, spin/orbital states, and block graph Hamiltonians, alongside the 0.8.0 matrix-level Hamiltonian interface. Its output is only as physically meaningful as the Hamiltonian, geometry, boundary conditions, units, and invariant supplied to it.

## What it is not

Despite the historical expansion of the project name, this release is **not an ab-initio electronic-structure engine**. It does not perform self-consistent DFT or Hartree–Fock, use a pseudopotential/PAW basis, relax atomic coordinates, include a chemical database, or produce material-specific Hamiltonians from atomic species. Current Hamiltonians are analytic or model tight-binding constructions.

## Dimensionality and invariant scope

### 1D periodic chain

The periodic chain is a tight-binding benchmark for the nearest-neighbor dispersion. QALC does not assign a 2D Chern invariant to this model.

### 2D QWZ and Haldane benchmarks

The Bott index, local Chern marker, periodic local Chern marker, and class-A spectral localizer are benchmarked on their specified 2D models. Sign conventions are documented in `STAGE4_SIGN_CONVENTION_AMENDMENT.md`. A user must preserve the declared orientation and convention when comparing signed values.

### Spinful models

Rashba, Kane–Mele, and Haldane-type models are implemented as controlled model Hamiltonians. The spin-Bott construction requires a projected-spin gap. A symmetry class alone does not guarantee that a particular finite sample is insulating or that a particular invariant is defined.

### Full 3D Mackay Peierls cluster

The finite Mackay graph is a 3D finite geometry with an orbital Peierls field. The 2D Bott/local-Chern/localizer implementations are **not** applied to the full 3D cluster. Its full 3D occupied-band Chern status is reported as `UNDEFINED` in the current model. Finite spectral gaps and radial localization metrics are not evidence of a topological phase by themselves.

### Outer-surface spin texture

The outer-shell triangulation supports a discrete spinor line bundle. The reported integer is the first Chern number / degree of the imposed local spin texture on that closed surface. It is **not** the occupied-band Chern number of the complete 3D cluster, is not a quantized Hall conductance, and does not establish a boundary mode. The surface is a closed sphere and has no physical edge.

## Numerical assumptions

- Natural units set `hbar = 1`; energy is in eV; length is in lattice units; time is in eV^-1.
- Hamiltonians used by the Cayley propagator are Hermitian and time independent in the validated use cases.
- The Cayley solver does not renormalize the state after each step; norm and energy sentinels audit the computed evolution.
- Initial states supplied by users are not silently normalized.
- Topological formulas have domain assumptions. The implementation should return or preserve `UNDEFINED` whenever a required gap, dimensionality, or symmetry condition is not satisfied.

## Scientific claims that are not established

This release does not establish:

- a full 3D Chern insulator in a Mackay cluster;
- a quantized Hall response for the surface texture model;
- robust topological edge/surface localization in the original finite Peierls sweep;
- material-specific predictions for Ag, Au, Al, or another chemical cluster;
- a new topological invariant or a first-in-literature result;
- a self-consistent ab-initio calculation.

The Stage 8 audit is a focused literature review, not proof of absence of prior art. A publication-level novelty claim requires a targeted review for the specific chemical composition, charge state, ligand environment, and invariant under study.
