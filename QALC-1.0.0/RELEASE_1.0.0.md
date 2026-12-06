# QALC 1.0.0 — stable release

QALC 1.0.0 is the first stable versioned release of the QALC finite-system quantum-modeling research prototype. This release packages the model-Hamiltonian, BdG, topology, finite-size disorder, and reproducibility capabilities documented in this repository.

## Highlights

- Preserves the 0.10.0 model-Hamiltonian, BdG, topology, and numerical toolkit.
- Documents the exact real Kitaev-to-Anderson similarity transformation, transfer-matrix identity, and Lyapunov offset.
- Includes explicit tests for random finite transfer products, the small-pairing limit, and the clean transition.
- Includes the complete Stage 20 dataset and reproducible numerical driver.
- Includes a separate independent Stage 20 audit script for selected raw samples and all 21 bootstrap comparisons.
- Includes a manuscript-style technical reproducibility note, API and model documentation, examples, citation metadata, contribution guidance, security guidance, and GitHub Actions CI.

## Scientific claim boundary

The Kitaev–Anderson transfer-matrix mapping and generic-energy weak-disorder Born/Thouless formula are established prior results. This release does not claim a new invariant, localization law, phase boundary, universality class, or material prediction. See `docs/RELEASE_AUDIT_1.0.0.md` and `paper/stage20_kitaev_anderson_reproducibility_note.md`.

## Validation summary

- Unified local regression suite: 284 tests passed; pytest also reports 53 subtests passed.
- Full Stage 20 rerun: preserved raw and summary CSVs reproduced exactly at serialized precision.
- Independent QR audit: 4,032 selected samples reproduced with maximum absolute difference approximately `4.86e-14`.
- Independent seed-bootstrap refit: 20/21 Born-coefficient interval containments reproduced.
- Wheel: isolated installation and functional smoke test passed in the recorded Python 3.13.5 environment.
- GitHub Actions matrix for Python 3.10–3.13 is configured but has not yet run on GitHub; hosted cross-version CI remains pending.

See `docs/RELEASE_AUDIT_1.0.0.md` and `TESTED_ENVIRONMENT.md` for the complete gate-by-gate assessment and environment details.
