"""Deterministic Stage 4 tests for QALC real-space topology.

Run: python -m unittest -v test_topology.py
The test suite validates a single explicitly documented orientation convention:
Bianco--Resta marker, Bott index, spectral localizer, and Bloch-space Chern number.
"""

from __future__ import annotations

import unittest

import numpy as np

from topology import (
    bianco_resta_local_chern_marker,
    bloch_chern_fhs,
    bott_index,
    build_haldane_model,
    build_qwz_model,
    bulk_average_marker,
    haldane_bloch_hamiltonian,
    periodic_local_chern_marker,
    qwz_bloch_hamiltonian,
    qwz_analytic_chern,
    run_stage4_validation,
    scan_localizer_kappa,
    spectral_localizer,
    validate_periodic_bloch_reconstruction,
)


class TopologyStage4Tests(unittest.TestCase):
    """Validate formulas, phase regions, finite-volume gaps, and sign audits."""

    def test_qwz_phase_boundaries_and_bott_localizer_sign(self) -> None:
        # The QWZ model is trivial outside |u|=2 and nontrivial between its gap closings.
        for mass, expected_index in ((-3.0, 0), (-1.0, 1), (1.0, -1), (3.0, 0)):
            model = build_qwz_model(10, 10, mass)
            bott = bott_index(model.hamiltonian_periodic, model.fractional_coordinates,
                              model.nx, model.ny)
            localizer = scan_localizer_kappa(
                model.hamiltonian_open, model.coordinates,
                np.mean(model.coordinates, axis=0), 0.0,
                (0.05, 0.1, 0.2, 0.3),
            )
            bloch_index, _, _ = bloch_chern_fhs(
                lambda kx, ky, u=mass: qwz_bloch_hamiltonian(kx, ky, u), 51
            )
            self.assertTrue(bott.defined)
            self.assertEqual(bott.index, expected_index)
            self.assertTrue(localizer.stable, localizer.reason)
            self.assertEqual(localizer.stable_index, expected_index)
            self.assertEqual(bloch_index, expected_index)
            self.assertEqual(qwz_analytic_chern(mass), expected_index)

    def test_bianco_resta_formula_and_boundary_compensation(self) -> None:
        # The exact Bianco-Resta marker is evaluated on a finite open QWZ patch.
        model = build_qwz_model(10, 10, -1.0)
        result = bianco_resta_local_chern_marker(
            model.hamiltonian_open, model.coordinates,
            unit_cell_area=model.unit_cell_area,
        )
        # Finite open samples must compensate the bulk marker at their boundary.
        self.assertLess(abs(result.total_marker), 1.0e-9)
        # The published marker is finite and its bulk average agrees in sign with the harmonized Bott convention.
        self.assertTrue(np.all(np.isfinite(result.marker)))
        bulk_value = bulk_average_marker(result.marker, model.cell_coordinates,
                                         model.nx, model.ny, trim_cells=2)
        self.assertAlmostEqual(bulk_value, 1.0, delta=0.02)

    def test_periodic_marker_is_not_a_sawtooth_position_implementation(self) -> None:
        # The periodic extension uses dual transported occupied frames on the supercell torus.
        model = build_qwz_model(10, 10, 1.0)
        result = periodic_local_chern_marker(
            model.hamiltonian_periodic, model.coordinates, model.nx, model.ny,
            model.lattice_vectors,
        )
        self.assertTrue(np.all(np.isfinite(result.marker)))
        self.assertLess(result.integrated_marker, 0.0)
        self.assertGreater(result.min_overlap_singular_value, 0.0)

    def test_haldane_analytic_mass_boundary_and_reconstruction(self) -> None:
        # For t2=0.15 and phi=pi/2, the analytic boundary is 3*sqrt(3)*|t2 sin(phi)|.
        t2 = 0.15
        phi = np.pi / 2.0
        critical_mass = 3.0 * np.sqrt(3.0) * abs(t2 * np.sin(phi))
        for mass, expected_index in ((0.2, 1), (1.0, 0)):
            model = build_haldane_model(12, 12, t2=t2, phi=phi, mass=mass)
            bloch_index, _, _ = bloch_chern_fhs(
                lambda k1, k2, m=mass: haldane_bloch_hamiltonian(
                    k1, k2, t1=1.0, t2=t2, phi=phi, mass=m
                ),
                51,
            )
            bott = bott_index(model.hamiltonian_periodic, model.fractional_coordinates,
                              model.nx, model.ny)
            localizer = scan_localizer_kappa(
                model.hamiltonian_open, model.coordinates,
                np.mean(model.coordinates, axis=0), 0.0,
                (0.05, 0.1, 0.2, 0.3),
            )
            reconstruction_error = validate_periodic_bloch_reconstruction(
                model,
                lambda k1, k2, m=mass: haldane_bloch_hamiltonian(
                    k1, k2, t1=1.0, t2=t2, phi=phi, mass=m
                ),
            )
            self.assertEqual(abs(mass) < critical_mass, expected_index != 0)
            self.assertEqual(bloch_index, expected_index)
            self.assertEqual(bott.index, expected_index)
            self.assertEqual(localizer.stable_index, expected_index)
            self.assertLess(reconstruction_error, 1.0e-10)

    def test_marker_normalization_converges_with_finite_size(self) -> None:
        # For both benchmark Hamiltonians, larger open and periodic samples approach the bulk integer.
        for builder, kwargs in (
            (build_qwz_model, {"mass": -1.0}),
            (build_haldane_model, {"t2": 0.15, "phi": np.pi / 2.0, "mass": 0.2}),
        ):
            errors_periodic = []
            errors_open = []
            for size in (6, 8, 10):
                model = builder(size, size, **kwargs)
                periodic = periodic_local_chern_marker(
                    model.hamiltonian_periodic, model.coordinates, size, size, model.lattice_vectors
                )
                opened = bianco_resta_local_chern_marker(
                    model.hamiltonian_open, model.coordinates, unit_cell_area=model.unit_cell_area
                )
                bulk = bulk_average_marker(opened.marker, model.cell_coordinates,
                                           size, size, trim_cells=2)
                errors_periodic.append(abs(1.0 - periodic.integrated_marker))
                errors_open.append(abs(1.0 - bulk))
            self.assertTrue(all(b < a for a, b in zip(errors_periodic, errors_periodic[1:])))
            self.assertTrue(all(b < a for a, b in zip(errors_open, errors_open[1:])))

    def test_localizer_returns_undefined_when_ungapped(self) -> None:
        # With H=0 and all position coordinates at the probe point, the localizer has zero modes.
        zero_hamiltonian = np.zeros((2, 2), dtype=np.complex128)
        zero_coordinates = np.zeros((2, 2), dtype=float)
        result = spectral_localizer(
            zero_hamiltonian, zero_coordinates, (0.0, 0.0), 0.0, 0.1
        )
        self.assertFalse(result.defined)
        self.assertIsNone(result.index)
        self.assertEqual(result.reason, "localizer is not spectrally gapped")

    def test_full_bloch_matrix_reconstruction_detects_orientation(self) -> None:
        # Full matrix comparison catches H(k) versus H(-k), unlike an energy-spectrum-only check.
        model = build_qwz_model(10, 10, -1.0)
        error = validate_periodic_bloch_reconstruction(
            model, lambda kx, ky: qwz_bloch_hamiltonian(kx, ky, -1.0)
        )
        self.assertLess(error, 1.0e-10)

    def test_haldane_bott_uses_physical_sublattice_positions(self) -> None:
        # The honeycomb B orbital is displaced inside the primitive cell and must enter torus position phases.
        model = build_haldane_model(12, 12, t2=0.15, phi=np.pi / 2.0, mass=0.2)
        fractional = model.fractional_coordinates
        displacement = fractional - model.cell_coordinates
        self.assertTrue(np.allclose(displacement[0::2], 0.0, atol=1.0e-12))
        self.assertTrue(np.allclose(displacement[1::2], (-1.0 / 3.0, -1.0 / 3.0), atol=1.0e-12))
        result = bott_index(model.hamiltonian_periodic, fractional, model.nx, model.ny)
        self.assertEqual(result.index, 1)

    def test_validation_report_passes_all_signed_benchmarks(self) -> None:
        # The gate passes only when analytic, reciprocal-space and all real-space diagnostics agree.
        report = run_stage4_validation(include_finite_size=False)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["discrepancies"], [])
        self.assertEqual(report["trivial_validation"]["QWZ_u_3_Bott"], 0)
        self.assertEqual(report["trivial_validation"]["QWZ_u_3_localizer"], 0)
        for mass, row in report["models"]["QWZ"].items():
            self.assertEqual(row["analytic_chern"], row["bloch_fhs_integer"])
            self.assertEqual(row["analytic_chern"], row["bott"]["index"])

        # At the exact Haldane t2=0 trivial limit, markers vanish to the dimension-scaled roundoff estimate.
        trivial = report["trivial_limit_t2_zero"]
        self.assertEqual(trivial["bloch_fhs"], 0)
        self.assertEqual(trivial["bott"], 0)
        self.assertEqual(trivial["localizer"], 0)
        self.assertLess(abs(trivial["periodic_marker"]), trivial["estimated_roundoff_scale"])
        self.assertLess(abs(trivial["open_bulk_marker"]), trivial["estimated_roundoff_scale"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
