# Stage 19: projective Riccati propagation and disorder ensembles

For a real nearest-neighbour Kitaev chain, the zero-energy Majorana recurrence is

\[ (|t|+|\Delta|)\psi_{j+1}+(\mu-V_j)\psi_j+(|t|-|\Delta|)\psi_{j-1}=0. \]

With `r_j = psi_j/psi_{j-1}`, it becomes the Möbius/Riccati map

\[ r_{j+1}=-\frac{\mu-V_j}{|t|+|\Delta|}-\frac{|t|-|\Delta|}{|t|+|\Delta|}\frac{1}{r_j}. \]

The implementation propagates the homogeneous pair `(psi_j, psi_{j-1})` and renormalizes it every step. This avoids explicit division by `psi_{j-1}` at projective poles. The accumulated logarithmic normalization estimates the growth rate of a generic solution. It does not estimate the second Lyapunov exponent.

The existing QR solver propagates a full 2x2 basis and returns both exponents. The projective implementation and QR method use the same recurrence and therefore are a numerical cross-check, not independent physical invariants. Agreement is expected when the propagated generic vector has converged to the dominant projective direction; at very short lengths finite-size differences can occur.

Stage 19 compares unit-theoretical-variance onsite disorder from box iid, Gaussian iid, binary iid, and stationary Gaussian AR(1) profiles with rho = +/-0.5 and +/-0.8. For each length, sigma crossing is linearly interpolated from the ensemble-mean largest exponent. Bootstrap intervals resample seed identities and are conditional on resolved crossings.

Limitations: only the real, spinless, nearest-neighbour Kitaev chain at mu=0 is studied. AR(1) correlations are short-range. Matching theoretical variance does not match higher moments or tails. Finite-size crossings do not establish a thermodynamic phase boundary or universality class.
