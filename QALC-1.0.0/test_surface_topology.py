"""Acceptance tests for the curved-surface spin-texture topology addendum."""

from __future__ import annotations

import unittest

import numpy as np
from scipy import sparse

from surface_topology import (
    analyze_surface_texture,
    build_full_surface_exchange_hamiltonian,
    build_icosahedral_surface,
    build_projected_surface_hamiltonian,
    fhs_surface_chern,
    occupied_texture_spinors,
    random_gauge_transform,
    solid_angle_degree,
    texture_d_vectors,
    validate_surface_topology_against_qwz,
)


class SurfaceGeometryTests(unittest.TestCase):
    def test_closed_sphere_counts_and_euler_characteristic(self) -> None:
        for order in (1, 2, 3):
            with self.subTest(order=order):
                surface = build_icosahedral_surface(order)
                self.assertEqual(surface.n_sites, 10 * order**2 + 2)
                self.assertEqual(surface.edges.shape[0], 30 * order**2)
                self.assertEqual(surface.n_faces, 20 * order**2)
                self.assertEqual(
                    surface.n_sites - surface.edges.shape[0] + surface.n_faces, 2
                )
                self.assertTrue(np.all(surface.face_areas > 0.0))

    def test_each_surface_edge_belongs_to_two_faces(self) -> None:
        surface = build_icosahedral_surface(3)
        incidence: dict[tuple[int, int], int] = {}
        for face in surface.faces:
            for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge = tuple(sorted((int(first), int(second))))
                incidence[edge] = incidence.get(edge, 0) + 1
        self.assertEqual(len(incidence), surface.edges.shape[0])
        self.assertTrue(all(value == 2 for value in incidence.values()))


class SurfaceChernTests(unittest.TestCase):
    def test_qwz_sign_convention_reference(self) -> None:
        result = validate_surface_topology_against_qwz(mesh_size=25)
        self.assertEqual(result["qwz_reference"]["-1.0"]["analytic_chern"], 1)
        self.assertEqual(result["qwz_reference"]["-1.0"]["fhs_chern"], 1)
        self.assertEqual(result["qwz_reference"]["1.0"]["fhs_chern"], -1)
        self.assertEqual(result["qwz_reference"]["-3.0"]["fhs_chern"], 0)

    def test_texture_phase_diagram_on_all_shell_sizes(self) -> None:
        expected = {-1.5: 0, -0.5: 1, 0.0: 1, 0.5: 1, 1.5: 0}
        for order in (1, 2, 3):
            surface = build_icosahedral_surface(order)
            for mass, chern in expected.items():
                with self.subTest(order=order, mass=mass):
                    result = analyze_surface_texture(surface, mass, exchange=30.0)
                    self.assertEqual(result["status"], "DEFINED")
                    self.assertEqual(result["chern_number"], chern)
                    self.assertEqual(result["solid_angle_degree"], chern)
                    self.assertAlmostEqual(
                        result["total_emergent_berry_flux"], 2.0 * np.pi * chern, places=10
                    )

    def test_transition_points_are_reported_undefined(self) -> None:
        surface = build_icosahedral_surface(3)
        for mass in (-1.0, 1.0):
            with self.subTest(mass=mass):
                result = analyze_surface_texture(surface, mass)
                self.assertEqual(result["status"], "UNDEFINED_TEXTURE_GAP_CLOSING")
                self.assertIsNone(result["chern_number"])
                self.assertLess(result["minimum_local_exchange_gap_eV"], 1.0e-10)

    def test_spinor_fhs_matches_independent_solid_angle_degree(self) -> None:
        surface = build_icosahedral_surface(3)
        d_vectors = texture_d_vectors(surface, mass_offset=0.4)
        spinors, _ = occupied_texture_spinors(d_vectors)
        fhs = fhs_surface_chern(surface, spinors)
        degree = solid_angle_degree(surface, d_vectors)
        self.assertEqual(fhs["chern_number"], 1)
        self.assertEqual(degree["degree"], 1)
        self.assertAlmostEqual(fhs["raw_chern"], degree["raw_degree"], places=10)
        result = analyze_surface_texture(surface, 0.4)
        self.assertLess(result["face_flux_vs_half_solid_angle_residual"], 1.0e-12)

    def test_local_gauge_changes_do_not_change_surface_chern(self) -> None:
        surface = build_icosahedral_surface(2)
        d_vectors = texture_d_vectors(surface, mass_offset=-0.3)
        spinors, _ = occupied_texture_spinors(d_vectors)
        original = fhs_surface_chern(surface, spinors)
        gauged = fhs_surface_chern(surface, random_gauge_transform(spinors, seed=42))
        self.assertEqual(original["chern_number"], gauged["chern_number"])
        self.assertAlmostEqual(original["raw_chern"], gauged["raw_chern"], places=12)

    def test_orientation_reversal_and_smooth_deformation(self) -> None:
        surface = build_icosahedral_surface(3)
        reversed_texture = analyze_surface_texture(surface, 0.0, orientation=-1)
        deformed_texture = analyze_surface_texture(
            surface, 0.0, deformation=(1.5, 0.8, 1.2)
        )
        self.assertEqual(reversed_texture["chern_number"], -1)
        self.assertEqual(deformed_texture["chern_number"], 1)


class AdiabaticElectronTests(unittest.TestCase):
    def test_projected_hamiltonian_is_gauge_covariant(self) -> None:
        surface = build_icosahedral_surface(2)
        d_vectors = texture_d_vectors(surface, 0.25)
        spinors, _ = occupied_texture_spinors(d_vectors)
        transformed = random_gauge_transform(spinors, seed=7)
        hamiltonian = build_projected_surface_hamiltonian(
            surface, spinors, d_vectors, hopping=1.0, exchange=30.0
        ).toarray()
        transformed_hamiltonian = build_projected_surface_hamiltonian(
            surface, transformed, d_vectors, hopping=1.0, exchange=30.0
        ).toarray()
        phases = transformed[:, 0] / spinors[:, 0]
        gauge_matrix = np.diag(phases)
        expected = gauge_matrix.conjugate().T @ hamiltonian @ gauge_matrix
        self.assertLess(float(np.linalg.norm(transformed_hamiltonian - expected)), 1.0e-10)

    def test_full_and_projected_exchange_hamiltonians_are_hermitian(self) -> None:
        surface = build_icosahedral_surface(2)
        d_vectors = texture_d_vectors(surface, -0.4)
        spinors, _ = occupied_texture_spinors(d_vectors)
        projected = build_projected_surface_hamiltonian(
            surface, spinors, d_vectors, hopping=1.0, exchange=30.0
        )
        full = build_full_surface_exchange_hamiltonian(
            surface, d_vectors, hopping=1.0, exchange=30.0
        )
        self.assertLess(float(sparse.linalg.norm(projected - projected.getH())), 1.0e-12)
        self.assertLess(float(sparse.linalg.norm(full - full.getH())), 1.0e-12)

    def test_strong_exchange_projection_error_decreases(self) -> None:
        surface = build_icosahedral_surface(2)
        errors = []
        for exchange in (10.0, 30.0, 60.0):
            result = analyze_surface_texture(surface, 0.0, exchange=exchange)
            errors.append(result["full_vs_adiabatic_projection_max_error_eV"])
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
