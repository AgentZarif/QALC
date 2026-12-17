import json
import math
import unittest

from qalc_engines.superatom_ti import (
    __version__, TIModel, argument_principle_study, finite_difference_eigensystem, compare_sector_family, compare_spectra, convergence_study, determinant_residual, finite_difference_levels, scan_zero_mode_family,
    scan_energy_levels, scan_zero_modes, resolution_stability_study, signed_determinant_residual,
    validate_sign_change_bracket, scan_sign_change_candidates, validate_installation,
)


class ToolkitTests(unittest.TestCase):
    def setUp(self):
        self.model = TIModel(A=1.0, B=1.0, M=4.75)

    def test_package_version_and_public_api(self):
        self.assertEqual(__version__, "0.14.0")
        self.assertTrue(callable(determinant_residual))
        self.assertTrue(callable(scan_zero_modes))
        self.assertEqual(TIModel(1, 1, 4.75).q, 19.0)

    def test_model_parameter_validation(self):
        for values in ((0, 1, 1), (1, -1, 1), (1, 1, float("nan"))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TIModel(*values)

    def test_sector_validation(self):
        with self.assertRaises(ValueError):
            determinant_residual(self.model, 0.0, 1.0, 1, 1.5)
        with self.assertRaises(ValueError):
            determinant_residual(self.model, 0.0, 0.5, 0, 1.5)

    def test_known_zero_mode_roots_both_parities(self):
        roots = (1.5968885466001494, 1.9496794386208842)
        for parity in (-1, 1):
            for radius in roots:
                self.assertLess(
                    determinant_residual(self.model, 0.0, 0.5, parity, radius),
                    1e-10,
                )

    def test_repeated_root_residual_is_finite_and_positive(self):
        critical = TIModel(A=1.0, B=1.0, M=0.25)
        for j in (0.5, 1.5, 2.5, 5.5):
            for parity in (-1, 1):
                value = determinant_residual(critical, 0.0, j, parity, 1.7)
                self.assertTrue(math.isfinite(value))
                self.assertGreater(value, 0.0)

    def test_zero_mode_scan_recovers_benchmark_pair(self):
        result = scan_zero_modes(
            self.model, 0.5, 1, 1.45, 2.10, samples=401, tolerance=1e-7
        )
        self.assertEqual(result["tool"], "superatom-ti-toolkit")
        actual = [item["radius"] for item in result["candidates"]]
        expected = (1.5968885466001494, 1.9496794386208842)
        self.assertEqual(len(actual), 2)
        self.assertEqual(result["scan"]["strategy"], "adaptive")
        self.assertEqual(result["scan"]["effective_samples"], 8 * (401 - 1) + 1)
        self.assertFalse(result["scan"]["is_certified"])
        for value, target in zip(actual, expected):
            self.assertLess(abs(value - target), 2e-4)


    def test_spectrum_scan_accepts_negative_to_positive_energy_window(self):
        result = scan_energy_levels(
            self.model, 0.5, 1, 1.5968885466001494,
            -0.1, 0.1, samples=401, tolerance=1e-7,
        )
        candidates = result["candidates"]
        self.assertEqual(len(candidates), 1)
        self.assertLess(abs(candidates[0]["energy"]), 2e-4)


    def test_finite_difference_solver_recovers_near_zero_level(self):
        result = finite_difference_levels(
            self.model, 0.5, 1, 1.5968885466001494, -0.3, 0.3, n=120
        )
        self.assertEqual(result["method"], "independent_radial_finite_difference")
        self.assertEqual(len(result["energies"]), 1)
        self.assertLess(abs(result["energies"][0]), 2e-3)

    def test_grid_convergence_shows_second_order_trend(self):
        result = convergence_study(
            self.model, 0.5, 1, 1.5968885466001494, -0.3, 0.3,
            grid_sizes=(80, 160, 320),
        )
        self.assertEqual(result["status"], "converged_grid_comparison")
        self.assertEqual(result["level_counts"], [1, 1, 1])
        row = result["level_convergence"][0]
        self.assertLess(abs(row["energies_by_grid"][-1]), abs(row["energies_by_grid"][0]))
        self.assertIsNotNone(row["observed_order_estimate"])
        self.assertGreater(row["observed_order_estimate"], 1.2)
        self.assertLess(row["observed_order_estimate"], 2.8)
        self.assertIsNotNone(row["richardson_limit_estimate_assuming_second_order"])


    def test_exact_fd_comparison_matches_benchmark_level(self):
        result = compare_spectra(
            self.model, 0.5, 1, 1.5968885466001494, -0.3, 0.3,
            grid_sizes=(80, 160, 320), exact_samples=401,
        )
        self.assertEqual(result["status"], "matched_by_sorted_spectral_order")
        self.assertEqual(result["agreement"], "agreement_within_tolerance")
        self.assertEqual(result["counts"]["exact_determinant_candidates"], 1)
        self.assertEqual(
            [item["levels"] for item in result["counts"]["finite_difference_by_grid"]],
            [1, 1, 1],
        )
        self.assertLess(
            result["matches"][0]["absolute_richardson_difference"], 1e-3
        )
        self.assertLess(
            result["matches"][0]["exact_determinant_residual"], 1e-7
        )

    def test_exact_fd_comparison_reports_count_mismatch(self):
        result = compare_spectra(
            self.model, 0.5, 1, 1.5968885466001494, -1e-5, 1e-5,
            grid_sizes=(80, 160), exact_samples=401,
        )
        self.assertEqual(result["status"], "exact_fd_level_count_mismatch")
        self.assertEqual(result["agreement"], "level_counts_do_not_match")
        self.assertEqual(result["counts"]["exact_determinant_candidates"], 1)
        self.assertEqual(
            [item["levels"] for item in result["counts"]["finite_difference_by_grid"]],
            [0, 0],
        )


    def test_sector_family_comparison_reports_each_requested_sector(self):
        result = compare_sector_family(
            self.model, ((0.5, -1), (0.5, 1)), 1.5968885466001494,
            -0.3, 0.3, grid_sizes=(80, 160), exact_samples=401,
        )
        self.assertEqual(result["summary"]["sector_count"], 2)
        self.assertEqual(
            [item["sector"] for item in result["sector_reports"]],
            [{"j": 0.5, "parity": -1}, {"j": 0.5, "parity": 1}],
        )
        reports = result["sector_reports"]
        expected_mismatches = sum(
            item["status"] not in ("matched_by_sorted_spectral_order", "no_levels_in_window")
            for item in reports
        )
        self.assertEqual(result["summary"]["count_mismatch_sector_count"], expected_mismatches)
        self.assertEqual(result["counts_agree_in_all_sectors"], expected_mismatches == 0)
        self.assertEqual(
            result["summary"]["matched_rows_total"],
            sum(len(item["matches"]) for item in reports),
        )


    def test_sector_family_separates_energy_disagreement_from_count_mismatch(self):
        result = compare_sector_family(
            self.model, ((0.5, 1),), 1.5968885466001494,
            -0.3, 0.3, grid_sizes=(80, 160), exact_samples=401,
            comparison_tolerance=1e-15,
        )
        self.assertTrue(result["counts_agree_in_all_sectors"])
        self.assertEqual(result["summary"]["count_mismatch_sector_count"], 0)
        self.assertEqual(result["summary"]["energy_disagreement_sector_count"], 1)
        self.assertEqual(result["status"], "energy_agreement_requires_review")
        self.assertFalse(result["agreement_within_tolerance_in_all_matched_sectors"])

    def test_sector_family_rejects_empty_duplicate_and_invalid_sectors(self):
        with self.assertRaises(ValueError):
            compare_sector_family(self.model, (), 1.6, -0.3, 0.3)
        with self.assertRaises(ValueError):
            compare_sector_family(
                self.model, ((0.5, 1), (0.5, 1)), 1.6, -0.3, 0.3
            )
        with self.assertRaises(ValueError):
            compare_sector_family(self.model, ((1.0, 1),), 1.6, -0.3, 0.3)

    def test_convergence_rejects_nonincreasing_grid_sizes(self):
        with self.assertRaises(ValueError):
            convergence_study(
                self.model, 0.5, 1, 1.6, -1.0, 1.0, grid_sizes=(80, 80, 160)
            )


    def test_zero_mode_family_scans_both_parities_and_reports_empty_sector_window(self):
        result = scan_zero_mode_family(
            self.model, ((0.5, -1), (0.5, 1), (1.5, -1), (1.5, 1)),
            1.45, 2.10, samples=401, tolerance=1e-7,
        )
        self.assertEqual(result["status"], "candidates_found_in_some_sectors")
        self.assertEqual(result["summary"]["sector_count"], 4)
        self.assertEqual(result["summary"]["sectors_with_candidates"], 2)
        self.assertEqual(result["summary"]["sectors_without_candidates"], 2)
        self.assertEqual(result["summary"]["candidate_count_total"], 4)
        self.assertTrue(all(row["scan"]["strategy"] == "adaptive" for row in result["sector_results"]))
        for report in result["sector_results"][:2]:
            self.assertEqual(report["candidate_count"], 2)
            actual = [item["radius"] for item in report["candidates"]]
            for value, expected in zip(
                actual, (1.5968885466001494, 1.9496794386208842)
            ):
                self.assertLess(abs(value - expected), 2e-4)
        self.assertEqual(
            [report["candidate_count"] for report in result["sector_results"][2:]],
            [0, 0],
        )

    def test_zero_mode_family_rejects_empty_duplicate_and_invalid_sectors(self):
        with self.assertRaises(ValueError):
            scan_zero_mode_family(self.model, (), 1.45, 2.1)
        with self.assertRaises(ValueError):
            scan_zero_mode_family(self.model, ((0.5, 1), (0.5, 1)), 1.45, 2.1)
        with self.assertRaises(ValueError):
            scan_zero_mode_family(self.model, ((1.0, 1),), 1.45, 2.1)


    def test_adaptive_scan_finds_narrow_minimum_missed_by_coarse_grid(self):
        from qalc_engines.superatom_ti.api import _scan_minima, _scan_minima_adaptive

        center = 0.12345
        width = 1e-4

        def narrow_residual(value):
            delta = value - center
            return delta * delta / (width * width + delta * delta)

        coarse = _scan_minima(narrow_residual, 0.0, 1.0, 5, 1e-6)
        self.assertEqual(coarse, [])

        adaptive, diagnostics = _scan_minima_adaptive(
            narrow_residual, 0.0, 1.0, 5, 1e-6, max_samples=33
        )
        self.assertEqual(len(adaptive), 1)
        self.assertLess(abs(adaptive[0]["value"] - center), 1e-6)
        self.assertLess(adaptive[0]["residual"], 1e-10)
        self.assertEqual(diagnostics["scout_grid_samples"], 33)
        self.assertGreater(diagnostics["total_function_evaluations"], 33)
        self.assertFalse(diagnostics["is_certified"])

    def test_adaptive_scan_rejects_invalid_strategy_and_sample_budget(self):
        with self.assertRaises(ValueError):
            scan_zero_modes(self.model, 0.5, 1, 1.45, 2.1, strategy="mystery")
        with self.assertRaises(ValueError):
            scan_zero_modes(
                self.model, 0.5, 1, 1.45, 2.1,
                samples=10, strategy="adaptive", max_samples=9,
            )
        with self.assertRaises(ValueError):
            scan_zero_modes(
                self.model, 0.5, 1, 1.45, 2.1,
                samples=10, strategy="grid", max_samples=20,
            )

    def test_resolution_stability_study_tracks_zero_mode_candidates(self):
        result = resolution_stability_study(
            self.model, 0.5, 1, "radius", 1.45, 2.10,
            samples=101, sample_budgets=(101, 401, 1601),
            residual_tolerance=1e-7, position_tolerance=5e-4,
        )
        self.assertEqual(result["status"], "stable_under_refinement")
        self.assertEqual(result["summary"]["candidate_counts"], [2, 2, 2])
        self.assertFalse(result["summary"]["is_certified"])
        actual = [row["value"] for row in result["resolution_runs"][-1]["candidates"]]
        for value, expected in zip(actual, (1.5968885466001494, 1.9496794386208842)):
            self.assertLess(abs(value - expected), 2e-4)

    def test_resolution_stability_study_supports_energy_scan(self):
        result = resolution_stability_study(
            self.model, 0.5, 1, "energy", -0.1, 0.1,
            radius=1.5968885466001494, samples=101,
            sample_budgets=(101, 401), position_tolerance=5e-4,
        )
        self.assertEqual(result["status"], "stable_under_refinement")
        self.assertEqual(result["summary"]["candidate_counts"], [1, 1])
        self.assertLess(abs(result["resolution_runs"][-1]["candidates"][0]["value"]), 1e-5)

    def test_resolution_stability_labels_empty_scans_without_absence_claim(self):
        result = resolution_stability_study(
            self.model, 1.5, 1, "radius", 1.45, 2.10,
            samples=101, sample_budgets=(101, 401),
        )
        self.assertEqual(result["status"], "no_candidates_at_any_resolution_no_absence_proof")
        self.assertIsNone(result["summary"]["max_abs_candidate_shift"])

    def test_resolution_stability_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            resolution_stability_study(
                self.model, 0.5, 1, "momentum", 1.0, 2.0,
                samples=101, sample_budgets=(101, 401),
            )
        with self.assertRaises(ValueError):
            resolution_stability_study(
                self.model, 0.5, 1, "energy", -0.1, 0.1,
                samples=101, sample_budgets=(101, 401),
            )
        with self.assertRaises(ValueError):
            resolution_stability_study(
                self.model, 0.5, 1, "radius", 1.0, 2.0,
                samples=101, sample_budgets=(101, 101),
            )

    def test_signed_determinant_matches_absolute_residual_on_conjugate_branch(self):
        signed = signed_determinant_residual(self.model, 0.0, 0.5, 1, 1.5)
        residual = determinant_residual(self.model, 0.0, 0.5, 1, 1.5)
        self.assertAlmostEqual(abs(signed), residual, delta=1e-12)

    def test_signed_determinant_identity_across_sectors_energies_and_radii(self):
        energies = (-1.8, -0.4, 0.0, 0.9, 1.8)
        radii = (0.9, 1.6, 2.8)
        cases = 0
        for twice_j in (1, 3, 5, 7, 9):
            j = twice_j / 2
            for parity in (-1, 1):
                for energy in energies:
                    for radius in radii:
                        signed = signed_determinant_residual(
                            self.model, energy, j, parity, radius
                        )
                        residual = determinant_residual(
                            self.model, energy, j, parity, radius
                        )
                        self.assertAlmostEqual(
                            abs(signed), residual, delta=max(1e-12, 1e-9 * residual),
                            msg=(j, parity, energy, radius),
                        )
                        cases += 1
        self.assertEqual(cases, 150)

    def test_signed_determinant_identity_across_multiple_q_regimes(self):
        q_values = (1.001, 1.1, 2.0, 4.0, 19.0, 50.0)
        radii = (0.8, 1.7, 3.0)
        cases = 0
        for q in q_values:
            model = TIModel(A=1.0, B=1.0, M=q / 4.0)
            energies = (0.0, 0.25 * math.sqrt(q - 1.0), -0.25 * math.sqrt(q - 1.0))
            for j in (0.5, 1.5, 3.5):
                for parity in (-1, 1):
                    for energy in energies:
                        for radius in radii:
                            signed = signed_determinant_residual(
                                model, energy, j, parity, radius
                            )
                            residual = determinant_residual(
                                model, energy, j, parity, radius
                            )
                            self.assertAlmostEqual(
                                abs(signed), residual,
                                delta=max(1e-12, 1e-9 * residual),
                                msg=(q, j, parity, energy, radius),
                            )
                            cases += 1
        self.assertEqual(cases, 324)

    def test_signed_determinant_rejects_near_confluent_pair(self):
        near_critical = TIModel(A=1.0, B=1.0, M=(1.0 + 1e-12) / 4.0)
        with self.assertRaisesRegex(ValueError, "near-confluent"):
            signed_determinant_residual(near_critical, 0.0, 0.5, 1, 1.5)

    def test_sign_change_bracket_refines_known_radius_root(self):
        result = validate_sign_change_bracket(
            self.model, 0.5, 1, "radius", 1.596, 1.598,
        )
        self.assertEqual(result["status"], "sign_change_bracket_validated")
        self.assertTrue(result["sign_change_detected"])
        self.assertLess(abs(result["root"] - 1.5968885466001494), 1e-9)
        self.assertLess(result["root_residual"], 1e-10)
        self.assertFalse(result["is_certified"])

    def test_sign_change_bracket_refines_zero_energy_root(self):
        result = validate_sign_change_bracket(
            self.model, 0.5, 1, "energy", -0.1, 0.1,
            radius=1.5968885466001494,
        )
        self.assertEqual(result["status"], "sign_change_bracket_validated")
        self.assertLess(abs(result["root"]), 1e-9)
        self.assertLess(result["root_residual"], 1e-10)

    def test_bracket_without_sign_change_is_not_an_absence_proof(self):
        result = validate_sign_change_bracket(
            self.model, 0.5, 1, "radius", 1.7, 1.8,
        )
        self.assertEqual(result["status"], "no_sign_change_detected")
        self.assertIsNone(result["root"])
        with self.assertRaises(ValueError):
            signed_determinant_residual(self.model, 3.0, 0.5, 1, 1.6)

    def test_signed_scan_recovers_two_known_radius_crossings(self):
        result = scan_sign_change_candidates(
            self.model, 0.5, 1, "radius", 1.45, 2.10, samples=801,
        )
        self.assertEqual(result["status"], "sampled_sign_changing_candidates_found")
        self.assertEqual(result["summary"]["candidate_count"], 2)
        actual = [row["position"] for row in result["candidates"]]
        for value, expected in zip(actual, (1.5968885466001494, 1.9496794386208842)):
            self.assertLess(abs(value - expected), 1e-9)
        self.assertFalse(result["summary"]["is_certified"])

    def test_signed_scan_recovers_zero_energy_crossing(self):
        result = scan_sign_change_candidates(
            self.model, 0.5, 1, "energy", -0.1, 0.1,
            radius=1.5968885466001494, samples=401,
        )
        self.assertEqual(result["summary"]["candidate_count"], 1)
        self.assertLess(abs(result["candidates"][0]["position"]), 1e-9)

    def test_signed_scan_no_crossing_is_not_absence_proof(self):
        result = scan_sign_change_candidates(
            self.model, 0.5, 1, "radius", 1.7, 1.8, samples=101,
        )
        self.assertEqual(result["status"], "no_sampled_sign_changes_or_grid_zeros")
        self.assertEqual(result["summary"]["candidate_count"], 0)

    def test_signed_scan_rejects_unsupported_branch_and_invalid_settings(self):
        with self.assertRaises(ValueError):
            scan_sign_change_candidates(
                self.model, 0.5, 1, "energy", -3.0, 3.0,
                radius=1.6, samples=101,
            )
        with self.assertRaises(ValueError):
            scan_sign_change_candidates(
                self.model, 0.5, 1, "radius", 1.0, 2.0, samples=1,
            )
        with self.assertRaises(ValueError):
            scan_sign_change_candidates(
                self.model, 0.5, 1, "radius", 1.0, 2.0,
                radius=1.6, samples=101,
            )

    def test_argument_principle_count_matches_selected_q19_windows(self):
        for j, parity, expected_count in (
            (0.5, -1, 1), (0.5, 1, 1), (1.5, -1, 0), (1.5, 1, 0),
        ):
            result = argument_principle_study(
                self.model, j, parity, 1.5968885466001494,
                -0.8, 0.8, imaginary_height=0.2,
                contour_resolutions=(32, 64, 128),
            )
            self.assertEqual(
                result["status"], "stable_argument_principle_winding_count",
                result,
            )
            self.assertEqual(result["summary"]["estimated_zero_count"], expected_count)
            self.assertFalse(result["summary"]["is_certified"])

    def test_argument_principle_rejects_k_zero_band_edge_points(self):
        with self.assertRaisesRegex(ValueError, "k_i=0"):
            argument_principle_study(
                self.model, 0.5, 1, 1.6, -5.0, 5.0,
                imaginary_height=0.2, contour_resolutions=(32, 64),
            )
        with self.assertRaises(ValueError):
            argument_principle_study(
                self.model, 0.5, 1, 1.6, -0.8, 0.8,
                contour_resolutions=(64, 32),
            )

    def test_argument_principle_regularizes_q1_bulk_root_coalescence(self):
        critical = TIModel(A=1.0, B=1.0, M=0.25)
        result = argument_principle_study(
            critical, 0.5, 1, 1.5, -0.1, 0.1,
            imaginary_height=0.05, contour_resolutions=(32, 64, 128),
        )
        self.assertEqual(
            result["status"], "stable_argument_principle_winding_count", result
        )
        self.assertEqual(result["summary"]["estimated_zero_count"], 0)
        self.assertEqual(
            result["regularized_bulk_root_coalescence_points"],
            [{"real": 0.0, "imaginary": 0.0}, {"real": -0.0, "imaginary": -0.0}],
        )
        self.assertFalse(result["summary"]["is_certified"])
        self.assertLess(
            max(row["maximum_absolute_phase_step_radians"] for row in result["resolution_results"]),
            0.1,
        )

    def test_argument_principle_removes_individual_square_root_sign_jump(self):
        critical = TIModel(A=1.0, B=1.0, M=0.25)
        result = argument_principle_study(
            critical, 0.5, -1, 1.5, -0.1, 0.1,
            imaginary_height=0.05, contour_resolutions=(32, 64, 128, 256),
        )
        phase_steps = [
            row["maximum_absolute_phase_step_radians"]
            for row in result["resolution_results"]
        ]
        self.assertTrue(all(step < 0.1 for step in phase_steps), phase_steps)
        self.assertEqual(result["summary"]["winding_counts"], [0, 0, 0, 0])
        self.assertTrue(result["regularized_individual_sqrt_branch_changes"])

    def test_complex_confluent_divided_difference_matches_nearby_roots(self):
        from qalc_engines.superatom_ti import _exact

        critical_value = _exact._confluent_divided_difference(
            0.0, 1, 1, 0.25, 1.0, 1.0, 1.5, -0.25
        )
        self.assertTrue(math.isfinite(critical_value.real))
        self.assertTrue(math.isfinite(critical_value.imag))
        self.assertGreater(abs(critical_value), 0.0)

        nearby_model = TIModel(A=1.0, B=1.0, M=(1.0 + 1e-8) / 4.0)
        determinant, _, k_squared = _exact.det_parts(
            0.0, 1, 1, nearby_model.M, nearby_model.A, nearby_model.B, 1.5
        )
        nearby_value = determinant / (k_squared[1] - k_squared[0])
        self.assertLess(abs(nearby_value - critical_value), 1e-6)

    def test_three_route_energy_scan_agrees_for_benchmark_sectors(self):
        radius = 1.5968885466001494
        for j, parity, expected_count in (
            (0.5, -1, 1), (0.5, 1, 1), (1.5, -1, 0), (1.5, 1, 0),
        ):
            exact = scan_energy_levels(
                self.model, j, parity, radius, -0.8, 0.8,
                samples=201, tolerance=1e-7,
            )
            signed = scan_sign_change_candidates(
                self.model, j, parity, "energy", -0.8, 0.8,
                radius=radius, samples=201,
            )
            fd = finite_difference_levels(
                self.model, j, parity, radius, -0.8, 0.8, n=80,
            )
            self.assertEqual(len(exact["candidates"]), expected_count)
            self.assertEqual(signed["summary"]["candidate_count"], expected_count)
            self.assertEqual(len(fd["energies"]), expected_count)
            if expected_count:
                self.assertLess(
                    abs(exact["candidates"][0]["energy"] - signed["candidates"][0]["position"]),
                    1e-8,
                )
                self.assertLess(abs(fd["energies"][0] - exact["candidates"][0]["energy"]), 1e-3)


    def test_finite_difference_eigensystem_returns_normalized_states(self):
        result = finite_difference_eigensystem(
            self.model, 0.5, 1, 1.5968885466001494,
            -0.3, 0.3, n=80,
        )
        self.assertEqual(result["method"], "independent_radial_finite_difference_eigensystem")
        self.assertEqual(len(result["states"]), len(result["energies"]))
        self.assertEqual(len(result["radial_grid"]), 80)
        self.assertEqual(
            result["basis"]["ordering"],
            "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
        )
        self.assertIn("degenerate", result["basis"]["degeneracy_note"])
        self.assertEqual(
            result["grid"]["radius_unit"], "same unit as the radius input"
        )
        h = result["grid"]["spacing"]
        state = result["states"][0]
        self.assertEqual(len(state["component_a"]), 80)
        self.assertEqual(len(state["component_b"]), 80)
        calculated_norm = h * sum(
            a * a + b * b
            for a, b in zip(state["component_a"], state["component_b"])
        )
        self.assertAlmostEqual(calculated_norm, 1.0, delta=1e-10)
        eigenvalues = finite_difference_levels(
            self.model, 0.5, 1, 1.5968885466001494,
            -0.3, 0.3, n=80,
        )["energies"]
        self.assertEqual(len(result["energies"]), len(eigenvalues))
        for actual, expected in zip(result["energies"], eigenvalues):
            self.assertAlmostEqual(actual, expected, delta=1e-12)

    def test_finite_difference_eigensystem_limits_state_count(self):
        with self.assertRaisesRegex(ValueError, "max_states"):
            finite_difference_eigensystem(
                self.model, 0.5, 1, 1.5968885466001494,
                -1e6, 1e6, n=20, max_states=1,
            )

    def test_zero_mode_scan_rejects_nonpositive_radius(self):
        with self.assertRaises(ValueError):
            scan_zero_modes(self.model, 0.5, 1, -0.1, 2.0, samples=50)

    def test_self_validation(self):
        result = validate_installation()
        self.assertEqual(result["status"], "PASS", result)



class ResearchWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "schema_version": 1,
            "study": {
                "title": "q=19 spherical TI benchmark",
                "author": "Test run",
                "description": "A compact reproducibility smoke test",
                "tags": ["benchmark", "zero-mode"],
            },
            "model": {
                "A": 1.0,
                "B": 1.0,
                "M": 4.75,
                "units": {"energy": "eV", "length": "nm", "convention": "hbar=1"},
            },
            "calculations": [
                {
                    "id": "residual-at-benchmark",
                    "operation": "residual",
                    "parameters": {
                        "energy": 0.0, "j": 0.5, "parity": 1,
                        "radius": 1.5968885466001494,
                    },
                },
                {
                    "id": "zero-mode-radius-scan",
                    "operation": "zero_modes",
                    "parameters": {
                        "j": 0.5, "parity": 1,
                        "radius_min": 1.45, "radius_max": 2.10,
                        "samples": 201,
                    },
                },
            ],
        }

    def test_research_workflow_returns_reproducible_machine_readable_report(self):
        from qalc_engines.superatom_ti import execute_config

        report = execute_config(self.config)
        self.assertEqual(report["schema"], "superatom.run-results")
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["software"]["version"], __version__)
        self.assertEqual(report["model"]["dimensionless"]["q_4BM_over_A2"], 19.0)
        self.assertEqual(report["model"]["units"]["A"], "eV*nm")
        self.assertEqual(report["model"]["units"]["B"], "eV*nm^2")
        self.assertFalse(report["model"]["units"]["conversion_performed"])
        self.assertEqual(len(report["calculations"]), 2)
        self.assertEqual(report["calculations"][0]["id"], "residual-at-benchmark")
        self.assertLess(report["calculations"][0]["result"], 1e-10)
        self.assertEqual(
            report["calculations"][1]["scientific_status"], "candidates_found"
        )
        self.assertEqual(len(report["provenance"]["config_sha256"]), 64)
        self.assertEqual(report["provenance"]["input_configuration"]["schema_version"], 1)

    def test_research_workflow_rejects_unknown_keys_and_operations(self):
        from qalc_engines.superatom_ti import WorkflowConfigError, execute_config

        bad = dict(self.config)
        bad["unexpected"] = True
        with self.assertRaisesRegex(WorkflowConfigError, "unsupported field"):
            execute_config(bad)

        bad = json.loads(json.dumps(self.config))
        bad["calculations"][0]["operation"] = "make_a_phase_diagram"
        with self.assertRaisesRegex(WorkflowConfigError, "unsupported operation"):
            execute_config(bad)

    def test_research_workflow_rejects_duplicate_ids_and_incomplete_units(self):
        from qalc_engines.superatom_ti import WorkflowConfigError, execute_config

        bad = json.loads(json.dumps(self.config))
        bad["calculations"][1]["id"] = bad["calculations"][0]["id"]
        with self.assertRaisesRegex(WorkflowConfigError, "duplicate calculation id"):
            execute_config(bad)

        bad = json.loads(json.dumps(self.config))
        del bad["model"]["units"]["length"]
        with self.assertRaisesRegex(WorkflowConfigError, "model.units"):
            execute_config(bad)

    def test_research_workflow_supports_model_overrides_and_eigensystems(self):
        from qalc_engines.superatom_ti import execute_config

        config = json.loads(json.dumps(self.config))
        config["calculations"].append({
            "id": "radial-state-data",
            "operation": "fd_eigensystem",
            "parameters": {
                "j": 0.5, "parity": 1, "radius": 1.5968885466001494,
                "energy_min": -0.3, "energy_max": 0.3, "n": 40,
                "max_states": 4,
            },
        })
        config["calculations"].append({
            "id": "q20-variant",
            "operation": "residual",
            "model_overrides": {"M": 5.0},
            "parameters": {
                "energy": 0.0, "j": 0.5, "parity": 1,
                "radius": 1.5968885466001494,
            },
        })
        report = execute_config(config)
        state_result = report["calculations"][2]["result"]
        self.assertEqual(
            state_result["method"],
            "independent_radial_finite_difference_eigensystem",
        )
        self.assertGreater(len(state_result["states"]), 0)
        self.assertAlmostEqual(
            report["calculations"][3]["model"]["dimensionless"]["q_4BM_over_A2"],
            20.0,
        )
        self.assertEqual(
            report["calculations"][3]["model"]["parameters"]["M"], 5.0
        )

    def test_research_workflow_checks_json_parameter_types(self):
        from qalc_engines.superatom_ti import WorkflowConfigError, execute_config

        config = json.loads(json.dumps(self.config))
        config["calculations"][0]["parameters"]["j"] = "0.5"
        with self.assertRaisesRegex(WorkflowConfigError, "j must be a JSON number"):
            execute_config(config)

        config = json.loads(json.dumps(self.config))
        config["calculations"][0]["parameters"]["parity"] = True
        with self.assertRaisesRegex(WorkflowConfigError, "parity must be the integer"):
            execute_config(config)

    def test_research_workflow_rejects_unknown_or_empty_model_override(self):
        from qalc_engines.superatom_ti import WorkflowConfigError, execute_config

        config = json.loads(json.dumps(self.config))
        config["calculations"][0]["model_overrides"] = {"mass": 5.0}
        with self.assertRaisesRegex(WorkflowConfigError, "model_overrides"):
            execute_config(config)

        config = json.loads(json.dumps(self.config))
        config["calculations"][0]["model_overrides"] = {}
        with self.assertRaisesRegex(WorkflowConfigError, "must contain at least one"):
            execute_config(config)

    def test_research_workflow_runs_stability_and_contour_operations(self):
        from qalc_engines.superatom_ti import execute_config

        config = json.loads(json.dumps(self.config))
        config["calculations"] = [
            {
                "id": "resolution-check",
                "operation": "stability",
                "parameters": {
                    "j": 0.5, "parity": 1, "scan_variable": "radius",
                    "lower": 1.45, "upper": 2.10, "samples": 51,
                    "sample_budgets": [51, 101],
                },
            },
            {
                "id": "contour-check",
                "operation": "contour_count",
                "parameters": {
                    "j": 0.5, "parity": 1, "radius": 1.5968885466001494,
                    "energy_min": -0.8, "energy_max": 0.8,
                    "imaginary_height": 0.2, "contour_resolutions": [8, 16],
                },
            },
        ]
        report = execute_config(config)
        self.assertEqual(len(report["calculations"]), 2)
        self.assertIn("resolution_runs", report["calculations"][0]["result"])
        self.assertIn("resolution_results", report["calculations"][1]["result"])

    def test_research_workflow_reports_numerical_configuration_errors(self):
        from qalc_engines.superatom_ti import WorkflowConfigError, execute_config

        bad = json.loads(json.dumps(self.config))
        bad["calculations"][0]["parameters"]["parity"] = 0
        with self.assertRaisesRegex(WorkflowConfigError, "calculation"):
            execute_config(bad)


if __name__ == "__main__":
    unittest.main()
