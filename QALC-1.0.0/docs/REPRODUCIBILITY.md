# Reproducibility guide

Run commands from the QALC project root after installing `requirements.txt`.

## 1. Unified tests

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_qalc.py
```

PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python test_qalc.py
```

The unified suite imports and runs the stage-specific test modules as well as API and figure checks. `unittest` is used; pytest is not required.

## 2. Regenerate figures

```bash
python stage7_figures.py
```

Writes `FIG1_architecture.png` through `FIG4_radial_probability_localization.png`, `FIG3_surface_sweep.csv`, and `stage7_figure_validation.json` in the project root.

## 3. Re-run the original 3D Mackay Peierls sweep

```bash
python stage6_sweep.py --output outputs/mackay --orders 1 2 3 --fields -1 -0.75 -0.5 -0.25 0 0.25 0.5 0.75 1
```

The output includes sweep data and near-Fermi state records. The full 3D occupied-band topology is explicitly undefined in this model; the sweep reports spectral and radial quantities instead.

## 4. Re-run the surface spin-texture sweep

```bash
python stage6_surface_sweep.py --output-dir outputs/surface
```

This is a separate outer-surface spinor line-bundle calculation. Its integer must not be relabelled as the full 3D cluster's occupied-band Chern number.

## 5. Validation artefacts

The release retains stage validation JSON, CSV raw measurements, test logs, and generated figures. These are recorded data from the packaged release. Regenerating them may update floating-point last bits or metadata depending on platform and numerical library versions; compare scientific tolerances and model scope rather than requiring byte-identical PNG files.

## 6. Environment record

`TESTED_ENVIRONMENT.md` records package versions used for the release validation. `requirements.txt` states supported minimum dependency versions; it is not a fully transitive lockfile. For a publication workflow, capture the exact platform, Python, BLAS/LAPACK implementation, package versions, command lines, and source revision used for each result.

## 7. Stage 20 Kitaev–Anderson benchmark

Re-run the complete Stage 20 dataset and figures:

```bash
python stage20_anderson_weak_disorder.py --output data/stage20 --length 16384 --seeds 64 --bootstrap 2000
```

Run the independent transfer-matrix and bootstrap audit:

```bash
python audit/independent_stage20_audit.py
```

The independent audit reproduces a selected 4,032-row subset using explicit Anderson transfer matrices and independently re-fits all 21 longest-length weak-disorder coefficients. Its output JSON records the maximum numerical differences and the 20/21 interval-containment count. See [the exact reduction and prior-art note](ANDERSON_REDUCTION.md), [the release-gate audit](RELEASE_AUDIT_1.0.0.md), and the technical note under `paper/`.
