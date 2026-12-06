# QALC 1.0.0-rc1

This is the first release candidate prepared for the QALC 1.0.0 release gate. It is not the final stable release.

## Highlights

- Preserves the 0.10.0 model-Hamiltonian, BdG, topology, and numerical toolkit.
- Documents the exact real Kitaev-to-Anderson similarity transformation, transfer-matrix identity, and Lyapunov offset.
- Adds explicit tests for random finite transfer products, the small-pairing limit, and the clean transition.
- Includes the complete Stage 20 dataset and reproducible numerical driver.
- Adds a separate independent Stage 20 audit script for selected raw samples and all 21 bootstrap comparisons.
- Adds a manuscript-style technical reproducibility note and a release-gate audit.
- Cleans the repository for GitHub use and adds CI, contribution guidance, security guidance, and `.gitignore`.

## Scientific claim boundary

The Kitaev–Anderson transfer-matrix mapping and generic-energy weak-disorder Born/Thouless formula are established prior results. This release does not claim a new invariant, localization law, phase boundary, universality class, or material prediction. See `docs/RELEASE_AUDIT_1.0.0-rc1.md` and `paper/stage20_kitaev_anderson_reproducibility_note.md`.

## Validation summary

- 0.10.0 baseline: 281 tests and 53 subtests passed under pytest.
- Release candidate: 284 tests passed under the complete stdlib runner and pytest; pytest also reports 53 subtests passed.
- Full Stage 20 rerun: preserved raw and summary CSVs reproduced exactly at serialized precision.
- Independent QR audit: 4,032 selected samples reproduced with maximum absolute difference approximately `4.86e-14`.
- Independent seed-bootstrap refit: 20/21 Born-coefficient interval containments reproduced.
- Wheel: isolated install and functional smoke test passed in Python 3.13.5 environment.
- The audit also fixed the legacy test runner omissions and the stale FastAPI version string.
- GitHub Actions matrix for Python 3.10–3.13 is configured but has not yet run on GitHub.

See `docs/RELEASE_AUDIT_1.0.0-rc1.md` for the complete gate-by-gate assessment.
