# Class-D scattering diagnostics (0.9.3)

For a finite BdG Hamiltonian `H` and lead coupling matrix `W`, QALC uses the wide-band Mahaux-Weidenmuller form

`S(E) = I - 2 i W† [E I - H + i W W†]⁻¹ W`.

Two idealized leads couple to the left and right longitudinal boundaries. The full scattering matrix is checked for unitarity. At zero energy, particle-hole symmetry is checked in Nambu channel space. The left reflection block is transformed to a Majorana basis, where particle-hole symmetry requires it to be real.

The sign of its determinant is reported as a class-D reflection parity **only if the reflection block is itself unitary within tolerance**. A finite sample with appreciable transmission has a nonunitary reflection block; its parity is `None`, not guessed from the sign of a non-quantized determinant.

This is a finite-width, finite-length diagnostic. In a 2D chiral p-wave phase, chiral edge modes can mediate transmission between leads, so a reflection parity need not be available even when the bulk Chern number is nonzero. No automatic identification with the 2D bulk Chern invariant is made. Establish geometry, width/length convergence, and a mobility-gap argument before assigning a thermodynamic interpretation.

Run `python stage13_scattering_audit.py` to reproduce the seeded ensemble.


## One-dimensional Kitaev-chain validation (0.9.4)

`kitaev_chain_reflection_diagnostic` builds an open, spinless Kitaev chain in particle-first Nambu ordering, attaches idealized wide-band electron/hole channels to both ends, and applies the same conditional reflection-parity rule. For the clean gapped chain, the analytic criterion is `|mu| < 2|t|` (with nonzero pairing); the implementation's Majorana determinant convention gives `-1` in that topological regime and `+1` in the trivial regime. At the gap-closing points `|mu|=2|t|`, the clean criterion is left undefined.

The Stage 14 audit prefix-matches the disorder sequence used in finite chains to the sequence used by the existing width-one transfer-matrix calculation. It records parity at multiple lengths, transmission, reflection unitarity, the full Lyapunov spectrum, and its minimum absolute exponent. The clean gapped samples are checked against the analytic criterion; for disordered samples, length stability and undefined outcomes are reported without applying the clean criterion. The positive Lyapunov exponent estimates a localization scale but does not by itself encode the class-D topological sign.

Run `python stage14_kitaev_reflection_audit.py` to reproduce the ensemble. This is a 1D validation benchmark only; it does not establish a 2D bulk-boundary correspondence or a thermodynamic disordered phase diagram.
