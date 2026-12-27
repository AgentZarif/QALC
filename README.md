# QALC — Quantum Ab-initio Lattice Calculator

**Maintainer and author: Hasanul H. Zarif**  
**Current stable package release: 1.0.0**  
**Repository:** https://github.com/AgentZarif/QALC

QALC is an independent computational-physics research prototype for constructing and studying finite quantum Hamiltonians and lattice-model systems. The versioned package, its documentation, validation records, and release history are organized under the QALC-1.0.0 directory.

## Scientific scope

Despite the historical project name, QALC 1.0.0 is **not** an ab-initio electronic-structure package. It does not implement self-consistent density-functional theory, Hartree–Fock, atomic pseudopotentials, structural relaxation, or a materials database. Its current Hamiltonians are analytic/model tight-binding constructions.

The package includes a symbolic-law verifier, numerical sentinels, sparse Hamiltonian builders, Cayley time propagation, selected real-space topological diagnostics, superconducting Bogoliubov–de Gennes model support, finite-cluster models, statistical analysis tools, and a local API. Each feature has documented scope and limitations in the release documentation.

## Release status

- **1.0.0** is the current stable, versioned package release.
- Work toward **2.0 interoperability** is under development on the repository's main branch. It is not a released 2.0.0 package.
- The Kitaev–Anderson transfer-matrix mapping and generic weak-disorder Born coefficient used in the project are established prior results. QALC does not claim to have discovered them.
- No first-in-literature or new-physical-law claim is made by this repository.

Start with the detailed [QALC 1.0.0 README](QALC-1.0.0/README.md), [scientific scope and limitations](QALC-1.0.0/docs/SCIENTIFIC_SCOPE.md), [validation summary](QALC-1.0.0/docs/VALIDATION.md), and [2.0 interoperability roadmap](QALC-1.0.0/docs/ROADMAP_2.0.md).

## Reproducibility

The release directory contains setup instructions, tests, reference calculations, validation records, and instructions for reproducing selected sweeps. Use the documented Python version and commands in the release README. Optional integration paths have their own dependencies and validation notes.

## Contributing

Contributions are welcome, especially improvements to numerical validation, reproducibility, documentation, and scientific correctness. Please read the [contribution guidelines](QALC-1.0.0/CONTRIBUTING.md) before opening a pull request; they describe the conventions and validation evidence expected for changes to research code.

## Authorship and citation

This independent project is maintained by **Hasanul H. Zarif**. The versioned release retains its contributor attribution in its own CITATION.cff. The top-level CITATION.cff identifies the project maintainer and the contributor group for repository-level citation.

## License

Project source code and authored documentation are licensed under the MIT License; see [LICENSE](LICENSE). Third-party dependencies and independently licensed assets retain their own terms. The versioned release contains its own [third-party notices](QALC-1.0.0/THIRD_PARTY_NOTICES.md).
