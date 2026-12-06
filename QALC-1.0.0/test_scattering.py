import unittest
import numpy as np
from qalc_superconducting_topology import chiral_pwave_square_lattice
from qalc_scattering import ScatteringError, class_d_reflection_diagnostic

class ReflectionTests(unittest.TestCase):
    def test_zero_energy_scattering_is_unitary_and_majorana_real(self):
        model=chiral_pwave_square_lattice(4,3,boundary='open',chemical_potential=-2.0)
        out=class_d_reflection_diagnostic(model.hamiltonian,4,3,coupling=0.8)
        self.assertLess(out['scattering_unitarity_residual'],1e-10)
        self.assertLess(out['scattering_particle_hole_residual'],1e-10)
        self.assertLess(out['majorana_reality_residual'],1e-10)
        self.assertIn(out['reflection_parity'],(-1,1,None))
        if out['reflection_parity'] is None:
            self.assertGreater(out['reflection_unitarity_residual'],1e-8)
    def test_reproducible_disorder_reflection(self):
        model=chiral_pwave_square_lattice(4,3,boundary='open',chemical_potential=-2.0,disorder_amplitude=.2,disorder_seed=5)
        a=class_d_reflection_diagnostic(model.hamiltonian,4,3)
        b=class_d_reflection_diagnostic(model.hamiltonian,4,3)
        self.assertEqual(a['reflection_parity'],b['reflection_parity'])
        self.assertAlmostEqual(a['majorana_reflection_determinant'],b['majorana_reflection_determinant'],places=12)
    def test_gapped_trivial_strip_has_unitary_reflection_and_trivial_parity(self):
        model=chiral_pwave_square_lattice(12,4,boundary='open',chemical_potential=-6.0)
        out=class_d_reflection_diagnostic(model.hamiltonian,12,4)
        self.assertEqual(out['reflection_parity'],1)
        self.assertLess(out['reflection_unitarity_residual'],1e-8)

    def test_rejects_non_phs_matrix(self):
        with self.assertRaises(ScatteringError):
            class_d_reflection_diagnostic(np.eye(24),4,3)
    def test_rejects_wrong_dimension(self):
        with self.assertRaises(ScatteringError):
            class_d_reflection_diagnostic(np.eye(4),4,3)
