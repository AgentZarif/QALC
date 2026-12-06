import math
import tempfile
import unittest

import numpy as np

from qalc_anderson_perturbation import (
    AndersonReductionError,
    ar1_power_spectrum,
    kitaev_to_anderson_parameters,
    weak_disorder_born_prediction,
)
import stage20_anderson_weak_disorder as stage20
from stage20_anderson_weak_disorder import _batched_anderson_projective, run_stage20
from stage19_riccati_disorder import _standardized_profiles
from stage18_disorder_universality import _batched_profile_prefix_exponents


class AndersonReductionTests(unittest.TestCase):
    def test_effective_hopping_and_clean_offset(self):
        p = kitaev_to_anderson_parameters(hopping=1.0, pairing=0.5, chemical_potential=0.4)
        self.assertAlmostEqual(p["effective_anderson_hopping"], math.sqrt(0.75), places=14)
        self.assertAlmostEqual(p["clean_majorana_offset"], 0.5 * math.log(1.0/3.0), places=14)
        self.assertTrue(p["inside_clean_anderson_band"])

    def test_exact_one_step_similarity_relation(self):
        t, d, mu, potential = 1.0, 0.5, 0.43, -0.27
        p = kitaev_to_anderson_parameters(hopping=t, pairing=d, chemical_potential=mu)
        j = p["effective_anderson_hopping"]
        q = p["similarity_scale"]
        D = np.diag([1.0, 1.0/q])
        M = np.asarray([[(potential-mu)/(t+d), -(t-d)/(t+d)], [1.0, 0.0]])
        B = np.asarray([[(potential-mu)/j, -1.0], [1.0, 0.0]])
        np.testing.assert_allclose(M @ D, q * D @ B, rtol=0.0, atol=2e-15)

    def test_ar1_spectrum_special_values(self):
        for rho in (-0.8, -0.5, 0.5, 0.8):
            self.assertAlmostEqual(ar1_power_spectrum(rho, 0.0), (1+rho)/(1-rho), places=13)
            self.assertAlmostEqual(ar1_power_spectrum(rho, math.pi), (1-rho)/(1+rho), places=13)
        self.assertAlmostEqual(ar1_power_spectrum(0.0, 1.2), 1.0, places=14)

    def test_born_coefficient_has_expected_variance_and_spectrum_scaling(self):
        base = weak_disorder_born_prediction(disorder_std=0.1, chemical_potential=0.43)
        doubled = weak_disorder_born_prediction(disorder_std=0.2, chemical_potential=0.43)
        self.assertAlmostEqual(doubled["born_anderson_lyapunov_exponent"], 4*base["born_anderson_lyapunov_exponent"], places=14)
        rho = 0.5
        ar = weak_disorder_born_prediction(disorder_std=0.1, chemical_potential=0.43,
            normalized_spectral_density=ar1_power_spectrum(rho, 2*base["wave_number"]))
        self.assertLess(ar["born_anderson_lyapunov_exponent"], base["born_anderson_lyapunov_exponent"])

    def test_band_center_and_rational_anomalies_are_flagged(self):
        center = weak_disorder_born_prediction(disorder_std=0.1, chemical_potential=0.0)
        self.assertTrue(center["band_center_anomaly"])
        self.assertFalse(center["generic_energy_formula_applicable"])
        rational = weak_disorder_born_prediction(disorder_std=0.1, chemical_potential=-2*math.sqrt(0.75)*math.cos(math.pi/3))
        self.assertTrue(rational["low_denominator_commensurate_wave_number"])
        near_rational = weak_disorder_born_prediction(disorder_std=0.1, chemical_potential=-2*math.sqrt(0.75)*math.cos(math.pi*0.502))
        self.assertTrue(near_rational["low_denominator_commensurate_wave_number"])
        self.assertFalse(rational["generic_energy_formula_applicable"])

    def test_similarity_relation_for_full_random_transfer_products(self):
        rng = np.random.default_rng(731)
        t, d, mu = 1.3, 0.4, -0.27
        a, b = t + d, t - d
        q = math.sqrt(b / a)
        j_eff = math.sqrt(t * t - d * d)
        D = np.diag([1.0, 1.0 / q])
        majorana_product = np.eye(2)
        anderson_product = np.eye(2)
        for potential in rng.normal(size=37):
            majorana_step = np.asarray([
                [(potential - mu) / a, -b / a], [1.0, 0.0]
            ])
            anderson_step = np.asarray([
                [(potential - mu) / j_eff, -1.0], [1.0, 0.0]
            ])
            majorana_product = majorana_step @ majorana_product
            anderson_product = anderson_step @ anderson_product
        expected = (q ** 37) * D @ anderson_product @ np.linalg.inv(D)
        np.testing.assert_allclose(majorana_product, expected, rtol=2e-13, atol=2e-13)

    def test_small_pairing_limit_of_similarity_parameters(self):
        p = kitaev_to_anderson_parameters(hopping=1.0, pairing=1.0e-10)
        self.assertAlmostEqual(p["effective_anderson_hopping"], 1.0, places=9)
        self.assertAlmostEqual(p["similarity_scale"], 1.0, places=9)
        self.assertAlmostEqual(p["clean_majorana_offset"], -1.0e-10, delta=2.0e-10)

    def test_clean_analytic_transition_from_anderson_exponent(self):
        t, d = 1.0, 0.5
        p = kitaev_to_anderson_parameters(hopping=t, pairing=d, chemical_potential=2.0*t)
        j_eff = p["effective_anderson_hopping"]
        gamma = math.acosh(abs(2.0*t) / (2.0*j_eff))
        self.assertAlmostEqual(p["clean_majorana_offset"] + gamma, 0.0, places=14)
        inside = kitaev_to_anderson_parameters(hopping=t, pairing=d, chemical_potential=0.0)
        self.assertAlmostEqual(inside["clean_majorana_offset"], 0.5*math.log(1.0/3.0), places=14)

    def test_invalid_mapping_is_rejected(self):
        with self.assertRaises(AndersonReductionError):
            kitaev_to_anderson_parameters(hopping=0.5, pairing=1.0)
        with self.assertRaises(AndersonReductionError):
            ar1_power_spectrum(1.0, math.pi)

    def test_numpy_fallback_matches_optional_numba_kernel(self):
        base = _standardized_profiles((2, 3, 5), 96, "gaussian_ar1", 0.5, 3)
        kwargs = dict(disorder_std=(0.05, 0.10), chemical_potential=0.43,
                      effective_hopping=math.sqrt(0.75), lengths=(48, 96))
        accelerated = _batched_anderson_projective(base, **kwargs)
        original = stage20._anderson_projective_numba
        try:
            stage20._anderson_projective_numba = None
            fallback = _batched_anderson_projective(base, **kwargs)
        finally:
            stage20._anderson_projective_numba = original
        for n in kwargs["lengths"]:
            np.testing.assert_allclose(accelerated[n], fallback[n], rtol=0.0, atol=2e-13)

    def test_batched_kitaev_qr_uses_nonzero_chemical_potential(self):
        base = _standardized_profiles((1, 2, 3), 1024, "gaussian_iid", None, 1)
        sigma, mu = 0.12, 0.43
        zero_mu = _batched_profile_prefix_exponents(sigma*base, (1024,), hopping=1.0, pairing=0.5)[1024][:, 0]
        actual_mu = _batched_profile_prefix_exponents(sigma*base, (1024,), hopping=1.0, pairing=0.5, chemical_potential=mu)[1024][:, 0]
        direct = _batched_anderson_projective(base, disorder_std=(sigma,), chemical_potential=mu,
            effective_hopping=math.sqrt(0.75), lengths=(1024,))[1024][0]
        offset = 0.5*math.log(1/3)
        self.assertGreater(float(np.mean(np.abs(actual_mu-zero_mu))), 1e-8)
        np.testing.assert_allclose(actual_mu-offset, direct, rtol=0.0, atol=0.003)

    def test_direct_anderson_projective_matches_kitaev_qr_mapping(self):
        base = _standardized_profiles((4, 9, 12), 256, "gaussian_ar1", -0.5, 5)
        sigmas = (0.08, 0.14)
        mu = 0.43
        j = math.sqrt(0.75)
        direct = _batched_anderson_projective(base, disorder_std=sigmas,
            chemical_potential=mu, effective_hopping=j, lengths=(128, 256))
        for si, sigma in enumerate(sigmas):
            qr = _batched_profile_prefix_exponents(sigma*base, (128, 256), hopping=1.0, pairing=0.5, chemical_potential=mu)
            offset = 0.5*math.log(1/3)
            np.testing.assert_allclose(qr[256][:, 0]-offset, direct[256][si], rtol=0.0, atol=1.5e-2)

    def test_small_stage20_run_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_stage20(tmp, lengths=(128,),
                disorder_standard_deviations=(0.04, 0.06, 0.08, 0.10, 0.12),
                seeds=tuple(range(16)), k_over_pi_values=(0.655, 0.677),
                fit_sigma_max=0.12, bootstrap_samples=500)
        self.assertEqual(result["audit"]["counts"]["transfer_samples"], 7*2*5*16)
        self.assertTrue(result["audit"]["max_abs_mapping_residual"] < 0.02)
        for key in ("json", "raw_csv", "summary_csv", "theory_csv", "fit_csv", "profile_csv", "mapping_csv", "figure", "coefficient_figure"):
            self.assertTrue(result[key])


if __name__ == "__main__":
    unittest.main()
