"""Deterministic QALC Stage 1-3 acceptance checks.

Units follow QALC: hbar = 1, energies in eV, and lengths in lattice units.
No wavefunction normalization correction is applied during propagation.
Run with: python test_stage3.py
"""

from __future__ import annotations

import json
import unittest

import numpy as np
from scipy.linalg import expm

from qalc_core import DummyDiagonalSolver, Orchestrator
from solvers import (
    CayleyTightBindingSolver,
    periodic_chain_reference_spectrum,
    periodic_chain_system,
)


class Stage1RegressionTests(unittest.TestCase):
    """Confirm the core verifier and sentinel still work with Stage 3 imports."""

    def test_t1_t2_t3_exact_diagonal_reference(self) -> None:
        # The chosen amplitudes have unit total probability.
        energies = np.array([0.3, 0.8, 1.2], dtype=float)
        psi0 = np.array([1.0, 2.0j, -1.0], dtype=np.complex128)
        psi0 = psi0 / np.linalg.norm(psi0)
        solver = DummyDiagonalSolver(energies, psi0)
        report = Orchestrator(solver).run(dt=0.001, steps=1000)
        self.assertTrue(report.completed, report.reason)
        # The analytic reference supplies the exact phase at the final simulated time.
        expected = solver.analytic_reference()(report.final_state.time)
        self.assertLess(float(np.max(np.abs(report.final_state.psi - expected))), 1.0e-12)
        # The initial probability and energy residuals remain at floating-point roundoff.
        self.assertLess(report.max_residuals["norm_conservation"], 1.0e-14)
        self.assertLess(report.max_residuals["energy_conservation"], 1.0e-12)

    def test_t4_norm_drift_halts(self) -> None:
        class DriftSolver(DummyDiagonalSolver):
            def step(self, dt: float) -> None:
                super().step(dt)
                # Deliberately corrupt one amplitude to inject a probability-norm violation.
                corrupted = self._state.psi.copy()
                corrupted[0] *= 1.0 + 1.0e-6
                self._state = self._make_state(corrupted, self._state.time)

        # The supplied state starts normalized so the deliberate step is the first violation.
        energies = np.array([0.4, 0.9], dtype=float)
        psi0 = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
        report = Orchestrator(DriftSolver(energies, psi0)).run(dt=0.01, steps=1)
        self.assertFalse(report.completed)
        self.assertEqual(report.halt_code, "norm_conservation")
        self.assertIn("norm_conservation", report.reason)

    def test_t5_nan_halts_and_serializes_strictly(self) -> None:
        class NonFiniteSolver(DummyDiagonalSolver):
            def step(self, dt: float) -> None:
                super().step(dt)
                # A non-finite amplitude emulates a solver arithmetic failure.
                corrupted = self._state.psi.copy()
                corrupted[0] = np.nan + 0.0j
                self._state = self._make_state(corrupted, self._state.time)

        # The injected NaN must be detected before symbolic auditing.
        psi0 = np.array([1.0, 0.0], dtype=np.complex128)
        report = Orchestrator(NonFiniteSolver(np.array([0.5, 0.8]), psi0)).run(
            dt=0.01, steps=1
        )
        self.assertFalse(report.completed)
        self.assertEqual(report.halt_code, "non_finite_state")
        encoded = report.to_json()
        self.assertNotIn("NaN", encoded)
        self.assertIsNone(json.loads(encoded)["final_state"])


class Stage2RegressionTests(unittest.TestCase):
    """Confirm the periodic-chain spectrum still matches its closed form."""

    def test_t6_periodic_chain_dispersion(self) -> None:
        # Several ring sizes test even, odd, and short periodic cells.
        for n_sites in (3, 8, 17, 32, 64):
            system = periodic_chain_system(
                n_sites=n_sites,
                hopping=0.7,
                lattice_spacing=1.0,
                onsite=0.25,
            )
            # Hermitian eigenvalues are compared with the analytical Bloch dispersion.
            numerical = np.linalg.eigvalsh(system.H.toarray())
            reference = periodic_chain_reference_spectrum(
                n_sites=n_sites,
                hopping=0.7,
                lattice_spacing=1.0,
                onsite=0.25,
            )
            self.assertLess(float(np.max(np.abs(numerical - reference))), 1.0e-12)


class Stage3AcceptanceTests(unittest.TestCase):
    """Validate conservation, matrix-exponential accuracy, and large-step behavior."""

    @staticmethod
    def _normalized_random_state(dimension: int, seed: int) -> np.ndarray:
        # A fixed seed makes every acceptance run reproducible.
        generator = np.random.default_rng(seed)
        vector = generator.normal(size=dimension) + 1j * generator.normal(size=dimension)
        # Unit total probability is required by the QuantumState contract.
        return np.asarray(vector / np.linalg.norm(vector), dtype=np.complex128)

    def test_t7_t8_long_run_conservation_and_single_factorization(self) -> None:
        # This nontrivial periodic chain has moderate energies for a stringent roundoff test.
        system = periodic_chain_system(n_sites=16, hopping=0.2, onsite=0.5)
        psi0 = self._normalized_random_state(16, 2026)
        solver = CayleyTightBindingSolver(system.H, psi0)
        initial_state = solver.get_state()
        # A fixed timestep is used for ten thousand consecutive Cayley updates.
        for _ in range(10_000):
            solver.step(0.001)
        final_state = solver.get_state()
        # T7 measures the raw probability drift without post-step renormalization.
        self.assertLess(abs(final_state.norm - 1.0), 1.0e-12)
        # T8 measures the absolute change in the conserved energy expectation.
        self.assertLess(abs(final_state.energy - initial_state.energy), 1.0e-10)
        # One fixed timestep should require exactly one sparse LU factorization.
        self.assertEqual(solver.factorization_count, 1)

    def test_t9_against_dense_matrix_exponential(self) -> None:
        # The reference system is small enough for a direct scipy.linalg.expm calculation.
        system = periodic_chain_system(n_sites=12, hopping=0.8, onsite=2.2)
        psi0 = self._normalized_random_state(12, 20261127)
        solver = CayleyTightBindingSolver(system.H, psi0)
        dt = 5.0e-5
        steps = 20_000
        for _ in range(steps):
            solver.step(dt)
        # The exact propagator is exp(-i H t) for a time-independent Hamiltonian.
        total_time = dt * steps
        exact_operator = expm((-1j * total_time) * system.H.toarray())
        exact_state = exact_operator @ psi0
        # The maximum absolute component error is the requested L-infinity wavefunction error.
        error = float(np.max(np.abs(solver.get_state().psi - exact_state)))
        self.assertLess(error, 1.0e-8)
        self.assertEqual(solver.factorization_count, 1)

    def test_t10_large_timestep_preserves_norm_but_worsens_phase(self) -> None:
        # The large-step test uses a chain with an order-one hopping energy.
        system = periodic_chain_system(n_sites=12, hopping=1.0, onsite=2.0)
        psi0 = self._normalized_random_state(12, 10)
        solver = CayleyTightBindingSolver(system.H, psi0)
        # Fifty characteristic inverse-spectral times deliberately exceeds the small-step regime.
        large_dt = 50.0 * solver.stability_dt()
        solver.step(large_dt)
        final_state = solver.get_state()
        # Unitarity is independent of timestep size for a Hermitian Hamiltonian.
        self.assertLess(abs(final_state.norm - 1.0), 1.0e-12)
        # The exact exponential is used to measure phase error at this same large elapsed time.
        exact_state = expm((-1j * large_dt) * system.H.toarray()) @ psi0
        large_step_error = float(np.max(np.abs(final_state.psi - exact_state)))
        # The chosen very large step must visibly lose phase accuracy while remaining norm-safe.
        self.assertGreater(large_step_error, 1.0e-1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
