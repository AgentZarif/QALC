# Stage 16 — finite-size disorder scaling

`stage16_disorder_finite_size.py` runs a nested-prefix ensemble of iid uniform onsite-disorder profiles and evaluates the signed Majorana recurrence over a chemical-potential grid. `kitaev_majorana_transfer_lyapunov_grid` batches 2x2 QR factorizations over chemical potential; it uses the same recurrence and QR convention as the scalar solver.

For each disorder amplitude and length, the script reports seed-bootstrap intervals for the mean largest Lyapunov exponent. It estimates the positive-mu zero crossing by piecewise-linear interpolation, then bootstraps the crossing by resampling seed identities across the entire curve. The output separates actual positive-mu crossings from no-window and above-grid outcomes.

Selected samples compare the transfer result against the PBC/APBC real-space Majorana Pfaffian switch and the two-terminal zero-energy reflection determinant. The diagnostics are only compared when each is defined.

The method is restricted to the real-pairing nearest-neighbour spinless Kitaev chain with iid uniform scalar onsite disorder. It is a finite-size study; bootstrap intervals do not control all systematic errors, and no thermodynamic transition is asserted.
