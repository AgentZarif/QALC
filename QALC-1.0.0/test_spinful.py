"""Deterministic QALC Stage 5 acceptance tests.

Run: python -m unittest -v test_spinful.py
The tests cover spinful basis doubling, time reversal, charge Chern cancellation,
Kane-Mele spin Bott parity, and the TRS-breaking Haldane phase boundary.
"""

from __future__ import annotations

import unittest

import numpy as np

from spinful import (
    audit_time_reversal_charge_chern,
    build_kane_mele_model,
    build_rashba_only_model,
    build_spin_selective_haldane_model,
    build_spinful_honeycomb_model,
    classify_symmetry,
    run_stage5_validation,
    spin_bott_z2,
    spinful_bloch_time_reversal_residual,
    spinful_honeycomb_bloch,
    time_reversal_square_residual,
    time_reversal_symmetry_residual,
    validate_spinful_bloch_reconstruction,
)
from topology import bott_index, occupied_subspace


class SpinfulStage5Tests(unittest.TestCase):
    """Validate the three physically distinct spinful model families."""

    def test_spinful_dimension_hermiticity_and_bloch_reconstruction(self) -> None:
        # Two physical spin states double the spinless honeycomb basis dimension.
        model = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.05)
        self.assertEqual(model.dimension, 2 * model.n_spinless_sites)
        # The real-space Hamiltonian must be Hermitian before any invariant is evaluated.
        self.assertLess(
            np.linalg.norm(
                model.hamiltonian_periodic.toarray()
                - model.hamiltonian_periodic.toarray().conj().T,
                ord="fro",
            ),
            1.0e-12,
        )
        # The full matrix-valued Fourier reconstruction catches errors invisible to the spectrum.
        reconstruction_error = validate_spinful_bloch_reconstruction(
            model,
            lambda k1, k2: spinful_honeycomb_bloch(
                k1, k2, lambda_so=0.06, lambda_r=0.05
            ),
        )
        self.assertLess(reconstruction_error, 1.0e-10)

    def test_spinful_time_reversal_squares_to_minus_one(self) -> None:
        # Spin-one-half time reversal is T=U_T K with U_T U_T*=-I.
        model = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.05)
        self.assertLess(time_reversal_symmetry_residual(model.hamiltonian_periodic), 1.0e-10)
        self.assertLess(time_reversal_square_residual(model.n_spinless_sites), 1.0e-12)
        # The Bloch Hamiltonian must transform from k to -k under the same antiunitary operation.
        bloch_residual = spinful_bloch_time_reversal_residual(
            lambda k1, k2: spinful_honeycomb_bloch(
                k1, k2, lambda_so=0.06, lambda_r=0.05
            ),
            ((0.31, 1.11), (2.13, 0.72), (4.71, 5.13)),
        )
        self.assertLess(bloch_residual, 1.0e-10)
        self.assertEqual(classify_symmetry(model)["class"], "AII")

    def test_T11_rashba_only_charge_chern_is_zero(self) -> None:
        # The staggered mass opens a bulk gap while Rashba is the only spin-orbit term.
        for lambda_r in (0.0, 0.05, 0.2, 0.7, 1.5, 2.0):
            model = build_rashba_only_model(6, 6, lambda_r, mass=0.5)
            audit = audit_time_reversal_charge_chern(model)
            self.assertTrue(audit.defined)
            self.assertEqual(audit.chern, 0)
            self.assertLess(audit.time_reversal_residual, 1.0e-10)
            self.assertGreater(audit.spectral_gap, 0.0)
        # At zero staggered mass, pure NN Rashba graphene is gapless at half filling.
        gapless = build_rashba_only_model(6, 6, 0.2, mass=0.0)
        gapless_audit = audit_time_reversal_charge_chern(gapless)
        self.assertEqual(gapless_audit.chern, 0)
        self.assertFalse(gapless_audit.defined)
        self.assertIn("Fermi level", gapless_audit.reason)

    def test_T12_kane_mele_spin_bott_is_nontrivial(self) -> None:
        # Intrinsic Kane-Mele SOC opens the bulk gap at zero Semenoff mass.
        model = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.0, mass=0.0)
        occupied = occupied_subspace(model.hamiltonian_periodic, 0.0)
        self.assertGreater(occupied.spectral_gap, 0.0)
        # The Huang-Liu spin Bott construction uses positive/negative eigenstates of P S_z P.
        result = spin_bott_z2(model)
        self.assertTrue(result.defined, result.reason)
        self.assertEqual(result.spin_bott, 1)
        self.assertEqual(result.z2, 1)
        self.assertEqual(result.plus_bott.index, 1)
        self.assertEqual(result.minus_bott.index, -1)
        self.assertGreater(result.spin_gap, 0.0)
        # Weak Rashba mixing preserves the Z2 phase while the projected-spin gap remains open.
        mixed = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.05, mass=0.0)
        mixed_result = spin_bott_z2(mixed)
        self.assertTrue(mixed_result.defined, mixed_result.reason)
        self.assertEqual(mixed_result.z2, 1)
        self.assertGreater(mixed_result.spin_gap, 0.0)
        # A large Semenoff mass produces the trivial spin-Bott parity.
        trivial = build_kane_mele_model(6, 6, lambda_so=0.06, lambda_r=0.0, mass=0.5)
        trivial_result = spin_bott_z2(trivial)
        self.assertTrue(trivial_result.defined, trivial_result.reason)
        self.assertEqual(trivial_result.z2, 0)

    def test_T13_haldane_chern_jumps_at_analytic_boundary(self) -> None:
        # The Haldane critical mass is 3 sqrt(3) |t2 sin(phi)| for the honeycomb model.
        critical_mass = 3.0 * np.sqrt(3.0) * 0.15
        # Masses just below and above the analytic boundary sample opposite phases.
        for t2, expected_nontrivial in ((0.15, 1), (-0.15, -1)):
            for factor, expected in ((0.99, expected_nontrivial), (1.01, 0)):
                mass = factor * critical_mass
                model = build_spin_selective_haldane_model(
                    6, 6, t1=1.0, t2=t2, phi=np.pi / 2.0,
                    mass=mass, spectator_energy=5.0,
                )
                occupied = occupied_subspace(model.hamiltonian_periodic, 0.0)
                # The periodic Bott index is the total charge Chern number of the spinful system.
                result = bott_index(
                    model.hamiltonian_periodic,
                    model.fractional_coordinates,
                    model.nx,
                    model.ny,
                    0.0,
                )
                self.assertTrue(result.defined)
                self.assertEqual(result.index, expected)
                self.assertGreater(occupied.spectral_gap, 0.0)
                self.assertGreater(time_reversal_symmetry_residual(model.hamiltonian_periodic), 1.0e-2)
                self.assertEqual(classify_symmetry(model)["class"], "A")
        # With two equivalent active spin copies, a spin-independent Haldane term gives even Chern.
        for t2, expected in ((0.15, 2), (-0.15, -2)):
            model = build_spinful_honeycomb_model(
                6, 6, lambda_so=0.0, lambda_r=0.0,
                mass=0.2, haldane_t2=t2, haldane_phi=np.pi / 2.0,
            )
            result = bott_index(
                model.hamiltonian_periodic,
                model.fractional_coordinates,
                model.nx,
                model.ny,
                0.0,
            )
            self.assertTrue(result.defined)
            self.assertEqual(result.index, expected)

    def test_stage5_validation_report(self) -> None:
        # The complete validation report is the machine-readable acceptance record.
        report = run_stage5_validation()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["checks"]["T11_rashba_only"]["status"], "PASS")
        self.assertEqual(report["checks"]["T12_kane_mele"]["status"], "PASS")
        self.assertEqual(report["checks"]["T13_trs_breaking_haldane"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
