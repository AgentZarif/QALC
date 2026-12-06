"""Deterministic Stage 6 acceptance tests for QALC Mackay clusters."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import linalg, sparse

from clusters import (
    build_mackay_icosahedron,
    build_peierls_hamiltonian,
    mackay_magic_number,
    time_reversal_breaking_residual,
    time_reversal_conjugation_residual,
)
from stage6_sweep import (
    radial_subspace_diagnostics,
    run_single_sweep_point,
    run_stage6_sweep,
    write_stage6_outputs,
)


class MackayGeometryTests(unittest.TestCase):
    def test_magic_numbers_match_closed_form(self) -> None:
        # The acceptance cluster sizes follow the closed-form Mackay shell polynomial.
        self.assertEqual([mackay_magic_number(n) for n in (1, 2, 3)], [13, 55, 147])

    def test_shell_counts_and_connected_graph(self) -> None:
        expected_shells = {
            1: (1, 12),
            2: (1, 12, 42),
            3: (1, 12, 42, 92),
        }
        for order, expected in expected_shells.items():
            with self.subTest(order=order):
                # Each shell has 10*s^2+2 sites, with one central atom in shell zero.
                cluster = build_mackay_icosahedron(order)
                self.assertEqual(cluster.shell_counts, expected)
                self.assertEqual(cluster.n_sites, mackay_magic_number(order))
                self.assertEqual(cluster.connected_component_count, 1)

    def test_coordinates_and_bonds_are_finite(self) -> None:
        for order in (1, 2, 3):
            with self.subTest(order=order):
                # The ideal cluster stores three Cartesian coordinates per atomic site.
                cluster = build_mackay_icosahedron(order)
                self.assertEqual(cluster.coordinates.shape, (mackay_magic_number(order), 3))
                self.assertTrue(np.all(np.isfinite(cluster.coordinates)))
                self.assertTrue(np.all(np.isfinite(cluster.edge_lengths)))
                self.assertLessEqual(float(np.max(cluster.edge_lengths)), 1.0 + 1.0e-10)
                self.assertTrue(np.all(cluster.edges[:, 0] < cluster.edges[:, 1]))


class PeierlsHamiltonianTests(unittest.TestCase):
    def test_hermiticity_and_zero_field_reality(self) -> None:
        # At zero magnetic flux, real hopping gives a real symmetric Hamiltonian.
        cluster = build_mackay_icosahedron(2)
        hamiltonian = build_peierls_hamiltonian(cluster, flux_density=0.0)
        self.assertLess(sparse.linalg.norm(hamiltonian - hamiltonian.getH()), 1.0e-13)
        self.assertLess(time_reversal_breaking_residual(hamiltonian), 1.0e-13)
        self.assertLess(sparse.linalg.norm(hamiltonian - hamiltonian.conjugate()), 1.0e-13)

    def test_field_breaks_trs_and_reverses_under_time_reversal(self) -> None:
        # Spinless time reversal conjugates the hopping phases and reverses the applied field.
        cluster = build_mackay_icosahedron(3)
        positive = build_peierls_hamiltonian(cluster, flux_density=0.4)
        negative = build_peierls_hamiltonian(cluster, flux_density=-0.4)
        self.assertGreater(time_reversal_breaking_residual(positive), 1.0e-6)
        self.assertLess(time_reversal_conjugation_residual(positive, negative), 1.0e-12)

    def test_spectrum_is_even_under_field_reversal(self) -> None:
        # Complex-conjugate Hamiltonians have identical spectra under spinless time reversal.
        cluster = build_mackay_icosahedron(2)
        positive = build_peierls_hamiltonian(cluster, flux_density=0.35).toarray()
        negative = build_peierls_hamiltonian(cluster, flux_density=-0.35).toarray()
        positive_spectrum = linalg.eigvalsh(positive)
        negative_spectrum = linalg.eigvalsh(negative)
        self.assertLess(float(np.max(np.abs(positive_spectrum - negative_spectrum))), 1.0e-12)


class Stage6SweepTests(unittest.TestCase):
    def test_radial_metrics_are_normalized_and_bounded(self) -> None:
        # The projector-derived shell distribution is normalized and invariant within degenerate subspaces.
        cluster = build_mackay_icosahedron(2)
        hamiltonian = build_peierls_hamiltonian(cluster, flux_density=0.2).toarray()
        eigenvalues, eigenvectors = linalg.eigh(hamiltonian)
        result = radial_subspace_diagnostics(
            eigenvectors, eigenvalues, cluster, fermi_energy=-0.15, target_state_count=4
        )
        self.assertAlmostEqual(sum(result["shell_weights"]), 1.0, places=12)
        self.assertGreaterEqual(result["radial_participation_ratio"], 1.0)
        self.assertLessEqual(result["radial_participation_ratio"], cluster.order + 1 + 1.0e-12)
        self.assertGreaterEqual(result["surface_weight"], 0.0)
        self.assertLessEqual(result["surface_weight"], 1.0)

    def test_2d_topological_diagnostics_are_explicitly_undefined(self) -> None:
        # The complete Mackay cluster has three spatial coordinates, so QALC's 2D invariants are not called.
        cluster = build_mackay_icosahedron(1)
        record, _ = run_single_sweep_point(
            cluster,
            0.2,
            hopping=1.0,
            fermi_energy=-0.15,
            onsite_energy=0.0,
            target_state_count=4,
            gap_tolerance=1.0e-10,
        )
        self.assertEqual(record["local_chern_marker"], "UNDEFINED")
        self.assertEqual(record["localizer_index"], "UNDEFINED")
        self.assertEqual(record["localizer_gap_eV"], "UNDEFINED")
        self.assertEqual(record["topology_status"], "UNDEFINED_3D_GEOMETRY")

    def test_full_sweep_has_expected_sizes_and_defined_spectral_data(self) -> None:
        # The sweep records every predeclared field value for N=13,55,147 without tuning.
        report = run_stage6_sweep(orders=(1, 2, 3), flux_values=(-0.5, 0.0, 0.5))
        self.assertEqual([item["N"] for item in report["cluster_summaries"]], [13, 55, 147])
        self.assertEqual(len(report["records"]), 9)
        self.assertTrue(all(row["topology_status"] == "UNDEFINED_3D_GEOMETRY" for row in report["records"]))
        self.assertTrue(all(row["spectral_gap_eV"] is not None for row in report["records"]))
        self.assertTrue(all(np.isfinite(row["radial_participation_ratio"]) for row in report["records"]))
        self.assertLess(report["time_reversal_sweep_checks"]["maximum_hamiltonian_covariance_residual"], 1.0e-12)
        self.assertLess(report["time_reversal_sweep_checks"]["maximum_paired_spectral_gap_error_eV"], 1.0e-12)
        self.assertLess(report["time_reversal_sweep_checks"]["maximum_paired_radial_metric_error"], 1.0e-12)

    def test_sweep_and_output_files_are_deterministic_and_strict_json(self) -> None:
        # Repeated runs use the same graph, field sequence, eigensolver, and no random numbers.
        first = run_stage6_sweep(orders=(1, 2), flux_values=(-0.25, 0.0, 0.25))
        second = run_stage6_sweep(orders=(1, 2), flux_values=(-0.25, 0.0, 0.25))
        self.assertEqual(first["records"], second["records"])
        with tempfile.TemporaryDirectory() as directory:
            write_stage6_outputs(first, directory)
            output_path = Path(directory)
            report_path = output_path / "stage6_validation.json"
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["status"], "PARTIAL_BLOCKED_TOPOLOGY_DIMENSION_MISMATCH")
            self.assertTrue((output_path / "stage6_sweep.csv").is_file())
            self.assertTrue((output_path / "stage6_near_gap_states.csv").is_file())
            self.assertGreater((output_path / "stage6_sweep.csv").stat().st_size, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
