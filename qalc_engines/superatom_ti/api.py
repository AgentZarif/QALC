"""Validated Python interface for the spherical hard-wall TI solver.

Finite-grid scans return numerical candidates; they are not certified root counts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.linalg import eig_banded

from . import _exact

__version__ = "0.14.0"


@dataclass(frozen=True)
class TIModel:
    """Continuum model parameters in one consistent unit system (hbar=1)."""
    A: float
    B: float
    M: float

    def __post_init__(self) -> None:
        for name in ("A", "B", "M"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
            object.__setattr__(self, name, value)

    @property
    def q(self) -> float:
        """Dimensionless parameter q=4BM/A^2."""
        return 4.0 * self.B * self.M / self.A**2

    def to_dict(self) -> dict:
        result = asdict(self)
        result["q_4BM_over_A2"] = self.q
        return result


def _sector(j: float, parity: int) -> tuple[int, int]:
    try:
        value = float(j)
    except (TypeError, ValueError) as exc:
        raise ValueError("j must be a positive half-integer") from exc
    if not math.isfinite(value):
        raise ValueError("j must be finite")
    twice = round(2 * value)
    if twice < 1 or twice % 2 != 1 or not math.isclose(2 * value, twice, abs_tol=1e-10, rel_tol=0):
        raise ValueError("j must be a positive half-integer: 0.5, 1.5, 2.5, ...")
    if parity not in (-1, 1):
        raise ValueError("parity must be +1 or -1")
    return int(twice), int(parity)



def signed_determinant_residual(
    model: TIModel, energy: float, j: float, parity: int, radius: float,
) -> float:
    """Return a signed normalized determinant on the conjugate-root branch.

    For real E and real model parameters, a negative bulk discriminant makes
    k_1^2 and k_2^2 complex conjugates. The two determinant terms are then
    conjugates, so D=t1-t2 is purely imaginary. Im(D)/(S*sep) is a real signed
    scalar whose absolute value is the existing residual F. This implementation
    deliberately rejects real-root and near-confluent regimes.
    """
    j2, p = _sector(j, parity)
    try:
        e, r = float(energy), float(radius)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("energy and radius must be finite numbers") from exc
    if not math.isfinite(e):
        raise ValueError("energy must be finite")
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")

    discriminant = (
        (2.0 * model.M * model.B - model.A**2) ** 2
        - 4.0 * model.B**2 * (model.M**2 - e**2)
    )
    if not math.isfinite(discriminant) or discriminant >= 0.0:
        raise ValueError(
            "signed residual is supported only when the bulk k^2 roots are a "
            "strict complex-conjugate pair"
        )

    determinant, scale_sum, k2 = _exact.det_parts(
        e, j2, p, model.M, model.A, model.B, r
    )
    denominator = abs(k2[0]) + abs(k2[1]) + 1e-300
    separation = abs(k2[0] - k2[1]) / denominator
    if separation <= 1e-5:
        raise ValueError(
            "signed residual is unavailable in the near-confluent regime "
            "(relative bulk-root separation <= 1e-5)"
        )
    scale = float(scale_sum) * separation
    if not math.isfinite(scale) or scale <= 1e-300:
        raise FloatingPointError("determinant normalization is singular")
    phase_error = abs(float(determinant.real))
    if phase_error > 1e-10 * max(float(scale_sum), 1e-300):
        raise FloatingPointError(
            "determinant is not numerically on the expected imaginary axis"
        )
    value = float(determinant.imag / (scale + 1e-300))
    if not math.isfinite(value):
        raise FloatingPointError("signed determinant residual is non-finite")
    return value


def validate_sign_change_bracket(
    model: TIModel, j: float, parity: int, scan_variable: str,
    lower: float, upper: float, radius: float | None = None,
    xtol: float = 1e-12,
) -> dict:
    """Independently refine a candidate bracket if its signed residual changes sign.

    This is available only on the complex-conjugate bulk-root branch. A sign
    change plus Brent refinement validates a simple local crossing; no sign
    change does not exclude an even-multiplicity or otherwise missed root.
    """
    j2, p = _sector(j, parity)
    if scan_variable not in ("radius", "energy"):
        raise ValueError("scan_variable must be 'radius' or 'energy'")
    try:
        lo, hi, tolerance = float(lower), float(upper), float(xtol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("bracket bounds and xtol must be finite numbers") from exc
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("bracket bounds must be finite and satisfy lower < upper")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("xtol must be finite and positive")

    fixed_radius = None
    if scan_variable == "radius":
        if radius is not None:
            raise ValueError("radius must be omitted when scan_variable='radius'")
        function = lambda value: signed_determinant_residual(
            model, 0.0, j2 / 2.0, p, value
        )
    else:
        if radius is None:
            raise ValueError("radius is required when scan_variable='energy'")
        try:
            fixed_radius = float(radius)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("radius must be finite and positive") from exc
        if not math.isfinite(fixed_radius) or fixed_radius <= 0:
            raise ValueError("radius must be finite and positive")
        function = lambda value: signed_determinant_residual(
            model, value, j2 / 2.0, p, fixed_radius
        )

    left_value, right_value = float(function(lo)), float(function(hi))
    root = None
    root_residual = None
    if left_value == 0.0:
        root = lo
        root_residual = 0.0
        status = "endpoint_zero_detected"
    elif right_value == 0.0:
        root = hi
        root_residual = 0.0
        status = "endpoint_zero_detected"
    elif (left_value < 0 < right_value) or (right_value < 0 < left_value):
        root = float(brentq(
            function, lo, hi, xtol=tolerance, rtol=4.0 * np.finfo(float).eps,
            maxiter=100,
        ))
        root_residual = abs(float(function(root)))
        status = "sign_change_bracket_validated"
    else:
        status = "no_sign_change_detected"

    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": status,
        "scan_variable": scan_variable,
        "sector": {"j": j2 / 2.0, "parity": p},
        "bracket": [lo, hi],
        "radius": fixed_radius,
        "signed_residual_endpoints": {
            "lower": left_value, "upper": right_value,
        },
        "sign_change_detected": (
            (left_value < 0 < right_value) or (right_value < 0 < left_value)
        ),
        "root": root,
        "root_residual": root_residual,
        "method": "signed_determinant_component_and_brentq",
        "is_certified": False,
        "warning": (
            "This validates a local simple sign-changing root in the supported "
            "branch; it is not a complete root count. No sign change is not "
            "proof that no root exists."
        ),
    }



def scan_sign_change_candidates(
    model: TIModel, j: float, parity: int, scan_variable: str,
    lower: float, upper: float, radius: float | None = None,
    samples: int = 801, xtol: float = 1e-12,
) -> dict:
    """Find and refine sampled sign-changing determinant intervals.

    This uses a finite uniform scout grid on the supported conjugate-root
    branch. It detects simple crossings only when sampled endpoint signs
    differ, and does not establish a complete root count.
    """
    j2, p = _sector(j, parity)
    if scan_variable not in ("radius", "energy"):
        raise ValueError("scan_variable must be 'radius' or 'energy'")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 2 <= samples <= 200_000:
        raise ValueError("samples must be an integer from 2 to 200000")
    try:
        lo, hi, tolerance = float(lower), float(upper), float(xtol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scan bounds and xtol must be finite numbers") from exc
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("scan bounds must be finite and satisfy lower < upper")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("xtol must be finite and positive")

    fixed_radius = None
    if scan_variable == "radius":
        if radius is not None:
            raise ValueError("radius must be omitted when scan_variable='radius'")
        function = lambda value: signed_determinant_residual(
            model, 0.0, j2 / 2.0, p, value
        )
    else:
        if radius is None:
            raise ValueError("radius is required when scan_variable='energy'")
        try:
            fixed_radius = float(radius)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("radius must be finite and positive") from exc
        if not math.isfinite(fixed_radius) or fixed_radius <= 0:
            raise ValueError("radius must be finite and positive")
        function = lambda value: signed_determinant_residual(
            model, value, j2 / 2.0, p, fixed_radius
        )

    evaluation_count = 0
    def evaluate(value: float) -> float:
        nonlocal evaluation_count
        result = float(function(float(value)))
        evaluation_count += 1
        if not math.isfinite(result):
            raise FloatingPointError("signed determinant scan returned a non-finite value")
        return result

    grid = np.linspace(lo, hi, samples)
    values = np.asarray([evaluate(float(value)) for value in grid], dtype=float)
    candidates = []
    exact_grid_zero_count = 0
    sign_change_bracket_count = 0
    for index, value in enumerate(values):
        if value == 0.0:
            position = float(grid[index])
            candidates.append({
                "position": position, "residual": 0.0,
                "bracket": [position, position], "kind": "exact_grid_zero",
                "endpoint_signed_values": [0.0, 0.0],
            })
            exact_grid_zero_count += 1

    for index in range(samples - 1):
        left_value, right_value = float(values[index]), float(values[index + 1])
        if (left_value < 0 < right_value) or (right_value < 0 < left_value):
            left, right = float(grid[index]), float(grid[index + 1])
            root = float(brentq(
                evaluate, left, right, xtol=tolerance,
                rtol=4.0 * np.finfo(float).eps, maxiter=100,
            ))
            residual = abs(evaluate(root))
            candidates.append({
                "position": root, "residual": residual,
                "bracket": [left, right], "kind": "sign_change_bracket",
                "endpoint_signed_values": [left_value, right_value],
            })
            sign_change_bracket_count += 1

    candidates.sort(key=lambda item: item["position"])
    grid_spacing = (hi - lo) / (samples - 1)
    dedup_tolerance = max(1e-12 * max(abs(lo), abs(hi), 1.0), grid_spacing * 1e-8)
    deduplicated = []
    for item in candidates:
        if not deduplicated or abs(item["position"] - deduplicated[-1]["position"]) > dedup_tolerance:
            deduplicated.append(item)
        elif item["residual"] < deduplicated[-1]["residual"]:
            deduplicated[-1] = item

    return {
        "tool": "superatom-ti-toolkit", "tool_version": __version__,
        "status": (
            "sampled_sign_changing_candidates_found" if deduplicated
            else "no_sampled_sign_changes_or_grid_zeros"
        ),
        "scan_variable": scan_variable,
        "sector": {"j": j2 / 2.0, "parity": p},
        "scan": {
            "lower": lo, "upper": hi, "radius": fixed_radius,
            "samples": samples, "grid_spacing": grid_spacing,
            "xtol": tolerance,
            "strategy": "uniform_signed_residual_sign_change_scan",
        },
        "summary": {
            "candidate_count": len(deduplicated),
            "sign_change_bracket_count": sign_change_bracket_count,
            "exact_grid_zero_count": exact_grid_zero_count,
            "function_evaluations": evaluation_count,
            "is_certified": False,
        },
        "candidates": deduplicated,
        "warning": (
            "Only sign changes or exact zeros sampled on this finite grid are "
            "reported. Two crossings inside one grid cell, even-multiplicity "
            "roots, and roots missed by every grid may be absent. This is not "
            "a complete root count or a proof of absence."
        ),
    }



def argument_principle_study(
    model: TIModel, j: float, parity: int, radius: float,
    energy_min: float, energy_max: float, imaginary_height: float = 0.2,
    contour_resolutions: Sequence[int] = (32, 64, 128, 256),
) -> dict:
    """Estimate an energy-root count from the winding of a complex secular function.

    The function uses the branch-regularized secular function
    G(E)=D(E)/[(x_2-x_1)(k_0 k_1)^la], where x_i=k_i^2 and la is the first
    spherical-Bessel order. The root-separation factor removes root-swap
    ambiguity; the k-product factor removes individual square-root sign
    changes. The confluent divided-difference formula analytically continues
    this function through bulk-root coalescence when k is nonzero. A
    rectangular contour must still exclude k_i=0 points. This is a sampled
    argument-principle diagnostic, not a certified zero count.
    """
    j2, p = _sector(j, parity)
    try:
        r = float(radius)
        elo, ehi = float(energy_min), float(energy_max)
        height = float(imaginary_height)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("radius, energy bounds, and contour height must be finite numbers") from exc
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    if not (math.isfinite(elo) and math.isfinite(ehi) and elo < ehi):
        raise ValueError("energy bounds must be finite and satisfy energy_min < energy_max")
    if not math.isfinite(height) or height <= 0:
        raise ValueError("imaginary_height must be finite and positive")

    try:
        resolutions = tuple(contour_resolutions)
    except TypeError as exc:
        raise ValueError("contour_resolutions must be a strictly increasing sequence") from exc
    if len(resolutions) < 2:
        raise ValueError("at least two contour resolutions are required")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        or value < 8 or value > 100_000 for value in resolutions
    ):
        raise ValueError("each contour resolution must be an integer from 8 to 100000")
    if any(right <= left for left, right in zip(resolutions, resolutions[1:])):
        raise ValueError("contour_resolutions must be strictly increasing")

    # Bulk-root coalescence is regularized by the analytic divided difference.
    # The remaining k_i=0 points at E=+/-M are outside the supported contour.
    branch_point_square = (
        4.0 * model.A**2 * model.B * model.M - model.A**4
    ) / (4.0 * model.B**2)
    branch_root = np.sqrt(complex(branch_point_square))
    coalescence_points = (complex(branch_root), complex(-branch_root))
    singular_points = (complex(model.M), complex(-model.M))
    boundary_tolerance = 1e-12 * max(abs(elo), abs(ehi), height, 1.0)

    def inside_contour(point: complex) -> bool:
        return (
            elo - boundary_tolerance <= point.real <= ehi + boundary_tolerance
            and -height - boundary_tolerance <= point.imag <= height + boundary_tolerance
        )

    enclosed_singularities = [point for point in singular_points if inside_contour(point)]
    if enclosed_singularities:
        raise ValueError(
            "contour contains or touches a k_i=0 point; "
            "choose an energy rectangle that excludes these band-edge singularities"
        )

    per_resolution = []
    for points_per_side in resolutions:
        bottom = np.linspace(elo, ehi, points_per_side, endpoint=False) - 1j * height
        right = ehi + 1j * np.linspace(-height, height, points_per_side, endpoint=False)
        top = np.linspace(ehi, elo, points_per_side, endpoint=False) + 1j * height
        left = elo + 1j * np.linspace(height, -height, points_per_side, endpoint=False)
        contour = np.concatenate((bottom, right, top, left))

        secular_values = []
        minimum_relative_root_separation = float("inf")
        minimum_absolute_k_squared = float("inf")
        for energy in contour:
            determinant, _, k_squared = _exact.det_parts(
                energy, j2, p, model.M, model.A, model.B, r
            )
            separation = abs(k_squared[1] - k_squared[0]) / (
                abs(k_squared[0]) + abs(k_squared[1]) + 1e-300
            )
            minimum_relative_root_separation = min(
                minimum_relative_root_separation, float(separation)
            )
            minimum_absolute_k_squared = min(
                minimum_absolute_k_squared,
                float(min(abs(k_squared[0]), abs(k_squared[1]))),
            )
            root_difference = k_squared[1] - k_squared[0]
            la = _exact.sector_case(j2, p)[0]
            if separation <= 1e-5:
                # The divided difference is analytic at coalescence. Its
                # coincident-root branch factor is (k^2)^la.
                common_k_squared = 0.5 * (k_squared[0] + k_squared[1])
                divided_difference = _exact._confluent_divided_difference(
                    energy, j2, p, model.M, model.A, model.B, r,
                    common_k_squared,
                )
                branch_factor = common_k_squared**la
            else:
                # The raw determinant also changes by (-1)^la if an
                # individual principal sqrt(k_i^2) changes sign. Divide by
                # (k_0 k_1)^la to obtain a branch-independent analytic factor.
                wave_numbers = np.sqrt(k_squared)
                branch_factor = (wave_numbers[0] * wave_numbers[1])**la
                divided_difference = determinant / root_difference
            if abs(branch_factor) <= 1e-280:
                raise FloatingPointError(
                    "branch-regularization factor is zero or numerically singular"
                )
            value = complex(divided_difference / branch_factor)
            if not (math.isfinite(value.real) and math.isfinite(value.imag)):
                raise FloatingPointError("complex secular determinant is non-finite on the contour")
            secular_values.append(value)

        values = np.asarray(secular_values, dtype=complex)
        magnitudes = np.abs(values)
        maximum_magnitude = float(np.max(magnitudes))
        minimum_magnitude = float(np.min(magnitudes))
        if maximum_magnitude <= 0 or minimum_magnitude <= 1e-280 * maximum_magnitude:
            raise FloatingPointError(
                "secular determinant is zero or numerically too close to zero on the contour"
            )

        phases = np.angle(values)
        phase_increments = np.angle(np.exp(1j * (np.roll(phases, -1) - phases)))
        total_phase_change = float(np.sum(phase_increments))
        winding_float = total_phase_change / (2.0 * math.pi)
        winding_integer = int(round(winding_float))
        integer_distance = abs(winding_float - winding_integer)
        maximum_phase_step = float(np.max(np.abs(phase_increments)))

        per_resolution.append({
            "points_per_side": points_per_side,
            "total_contour_points": int(len(contour)),
            "winding_float": winding_float,
            "winding_integer": winding_integer,
            "distance_from_integer": integer_distance,
            "maximum_absolute_phase_step_radians": maximum_phase_step,
            "minimum_secular_magnitude": minimum_magnitude,
            "maximum_secular_magnitude": maximum_magnitude,
            "minimum_relative_bulk_root_separation": minimum_relative_root_separation,
            "minimum_absolute_bulk_k_squared": minimum_absolute_k_squared,
        })

    winding_values = [row["winding_integer"] for row in per_resolution]
    winding_stable = len(set(winding_values)) == 1
    integer_accurate = all(row["distance_from_integer"] <= 1e-6 for row in per_resolution)
    phase_resolved = per_resolution[-1]["maximum_absolute_phase_step_radians"] < math.pi / 2
    contour_clear = all(
        row["minimum_secular_magnitude"] / row["maximum_secular_magnitude"] > 1e-12
        for row in per_resolution
    )
    status = (
        "stable_argument_principle_winding_count"
        if winding_stable and integer_accurate and phase_resolved and contour_clear
        else "contour_resolution_or_clearance_requires_review"
    )
    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": status,
        "model": model.to_dict(),
        "sector": {"j": j2 / 2.0, "parity": p},
        "radius": r,
        "energy_rectangle": {
            "real_min": elo, "real_max": ehi,
            "imaginary_min": -height, "imaginary_max": height,
            "orientation": "counterclockwise",
        },
        "secular_function": "G(E)=D(E)/[(x_2-x_1)(k_0*k_1)^la], with la the first spherical-Bessel order; invariant under root exchange and individual k_i sign changes",
        "excluded_singular_points": [
            {"real": point.real, "imaginary": point.imag}
            for point in singular_points
        ],
        "radial_bessel_order": _exact.sector_case(j2, p)[0],
        "regularized_individual_sqrt_branch_changes": True,
        "regularized_bulk_root_coalescence_points": [
            {"real": point.real, "imaginary": point.imag}
            for point in coalescence_points
        ],
        "resolution_results": per_resolution,
        "summary": {
            "winding_counts": winding_values,
            "winding_count_stable": winding_stable,
            "estimated_zero_count": winding_values[-1] if winding_stable else None,
            "integer_accuracy_passed": integer_accurate,
            "finest_contour_phase_resolution_passed": phase_resolved,
            "contour_clearance_passed": contour_clear,
            "is_certified": False,
        },
        "warnings": [
            "This is a discretized contour-phase estimate of the argument principle, not interval arithmetic or a certified root count.",
            "The divided-difference continuation regularizes bulk-root coalescence points; division by (k_0*k_1)^la removes individual square-root sign changes. k_i=0 band-edge singular points remain excluded.",
            "A stable integer across sampled contour resolutions does not provide a rigorous bound on unresolved phase variation between contour points.",
        ],
    }


def determinant_residual(model: TIModel, energy: float, j: float, parity: int, radius: float) -> float:
    """Evaluate the normalized exact hard-wall determinant residual F.

    A value approaching zero indicates a candidate eigenvalue; F is not an
    uncertainty estimate.
    """
    j2, p = _sector(j, parity)
    e, r = float(energy), float(radius)
    if not math.isfinite(e):
        raise ValueError("energy must be finite")
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    value = float(_exact.F(e, j2, p, model.M, model.A, model.B, r))
    if not math.isfinite(value):
        raise FloatingPointError("solver returned a non-finite residual")
    return value


def _scan_minima(function: Callable[[float], float], lower: float, upper: float,
                 samples: int, tolerance: float) -> list[dict]:
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("scan bounds must be finite and satisfy lower < upper")
    if not isinstance(samples, int) or not 5 <= samples <= 200_000:
        raise ValueError("samples must be an integer from 5 to 200000")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")

    grid = np.linspace(lower, upper, samples)
    values = np.asarray([function(float(x)) for x in grid], dtype=float)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("scan encountered a non-finite residual")

    found: list[dict] = []
    for i in range(1, samples - 1):
        is_minimum = (
            values[i] <= values[i - 1] and values[i] <= values[i + 1]
            and (values[i] < values[i - 1] or values[i] < values[i + 1])
        )
        if not is_minimum:
            continue
        left, right = float(grid[i - 1]), float(grid[i + 1])
        opt = minimize_scalar(
            function, bounds=(left, right), method="bounded",
            options={"xatol": max(1e-13, (right - left) * 1e-12)},
        )
        x, residual = float(opt.x), float(function(float(opt.x)))
        if opt.success and math.isfinite(residual) and residual <= tolerance:
            spacing = max(1e-9 * max(abs(lower), abs(upper), 1), (upper - lower) / samples * 1e-3)
            item = {"value": x, "residual": residual, "bracket": [left, right]}
            if not found or abs(x - found[-1]["value"]) > spacing:
                found.append(item)
            elif residual < found[-1]["residual"]:
                found[-1] = item
    return found



def _scan_minima_adaptive(function: Callable[[float], float], lower: float, upper: float,
                          samples: int, tolerance: float,
                          max_samples: int | None = None) -> tuple[list[dict], dict]:
    """Run a multiresolution scout scan and locally tighten each candidate bracket.

    The user-facing samples value defines the coarse request. Unless explicitly
    overridden, the scout grid uses up to eight times as many points. Detected
    minima are optimized and their brackets are repeatedly contracted around
    the best point. This reduces, but cannot eliminate, the chance of missing
    a narrow root between all sampled points.
    """
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("scan bounds must be finite and satisfy lower < upper")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 5 <= samples <= 200_000:
        raise ValueError("samples must be an integer from 5 to 200000")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if max_samples is None:
        max_samples = min(200_000, 8 * (samples - 1) + 1)
    if isinstance(max_samples, bool) or not isinstance(max_samples, int):
        raise ValueError("max_samples must be an integer")
    if not samples <= max_samples <= 200_000:
        raise ValueError("max_samples must be between samples and 200000")

    grid = np.linspace(lower, upper, max_samples)
    evaluation_count = 0

    def evaluate(point: float) -> float:
        nonlocal evaluation_count
        value = float(function(float(point)))
        evaluation_count += 1
        if not math.isfinite(value):
            raise FloatingPointError("adaptive scan encountered a non-finite residual")
        return value

    values = np.asarray([evaluate(float(x)) for x in grid], dtype=float)
    minima = []
    for i in range(1, max_samples - 1):
        is_minimum = (
            values[i] <= values[i - 1] and values[i] <= values[i + 1]
            and (values[i] < values[i - 1] or values[i] < values[i + 1])
        )
        if is_minimum:
            minima.append(i)

    found: list[dict] = []
    local_refinements = 0
    for index in minima:
        left, right = float(grid[index - 1]), float(grid[index + 1])
        opt = minimize_scalar(
            evaluate, bounds=(left, right), method="bounded",
            options={"xatol": max(1e-14, (right - left) * 1e-12)},
        )
        if not opt.success or not math.isfinite(float(opt.fun)):
            continue
        x, residual = float(opt.x), float(opt.fun)

        for _ in range(3):
            width = right - left
            new_left = max(lower, x - width * 0.25)
            new_right = min(upper, x + width * 0.25)
            if not new_left < new_right or new_right - new_left >= width:
                break
            refined = minimize_scalar(
                evaluate, bounds=(new_left, new_right), method="bounded",
                options={"xatol": max(1e-14, (new_right - new_left) * 1e-12)},
            )
            local_refinements += 1
            refined_x, refined_residual = float(refined.x), float(refined.fun)
            if refined.success and math.isfinite(refined_residual) and refined_residual <= residual:
                x, residual = refined_x, refined_residual
                left, right = new_left, new_right
            else:
                break

        if residual <= tolerance:
            found.append({"value": x, "residual": residual, "bracket": [left, right]})

    found.sort(key=lambda item: item["value"])
    spacing = max(
        1e-9 * max(abs(lower), abs(upper), 1.0),
        (upper - lower) / max(1, max_samples - 1) * 0.05,
    )
    deduplicated: list[dict] = []
    for item in found:
        if not deduplicated or abs(item["value"] - deduplicated[-1]["value"]) > spacing:
            deduplicated.append(item)
        elif item["residual"] < deduplicated[-1]["residual"]:
            deduplicated[-1] = item

    diagnostics = {
        "strategy": "adaptive",
        "algorithm": "multiresolution_local_minimum",
        "base_samples": samples,
        "scout_grid_samples": max_samples,
        "refinement_factor": (max_samples - 1) / (samples - 1),
        "scout_grid_evaluations": max_samples,
        "total_function_evaluations": evaluation_count,
        "local_minimum_brackets": len(minima),
        "candidate_brackets_refined": len(minima),
        "local_bracket_refinements": local_refinements,
        "deduplicated_candidates": len(deduplicated),
        "is_certified": False,
    }
    return deduplicated, diagnostics



def scan_zero_modes(model: TIModel, j: float, parity: int, radius_min: float,
                    radius_max: float, samples: int = 1200,
                    tolerance: float = 1e-7, strategy: str = "adaptive",
                    max_samples: int | None = None) -> dict:
    """Scan radius for E=0 candidates using grid or adaptive local-minimum search.

    Adaptive mode uses a multiresolution scout grid and contracts each detected
    candidate bracket. Neither strategy certifies that all roots are found.
    """
    j2, p = _sector(j, parity)
    if not math.isfinite(float(radius_min)) or float(radius_min) <= 0:
        raise ValueError("radius_min must be finite and positive")
    if strategy not in ("grid", "adaptive"):
        raise ValueError("strategy must be 'grid' or 'adaptive'")
    function = lambda r: determinant_residual(model, 0.0, j2 / 2, p, r)
    if strategy == "adaptive":
        candidates, diagnostics = _scan_minima_adaptive(
            function, float(radius_min), float(radius_max), samples,
            float(tolerance), max_samples=max_samples,
        )
    else:
        if max_samples is not None:
            raise ValueError("max_samples is only supported with strategy='adaptive'")
        candidates = _scan_minima(
            function, float(radius_min), float(radius_max), samples, float(tolerance),
        )
        diagnostics = {
            "strategy": "grid", "base_samples": samples,
            "scout_grid_samples": samples, "refinement_factor": 1.0,
            "total_function_evaluations": None, "local_minimum_brackets": None,
            "candidate_brackets_refined": 0, "local_bracket_refinements": 0,
            "deduplicated_candidates": len(candidates), "is_certified": False,
        }
    return {
        "tool": "superatom-ti-toolkit", "tool_version": __version__,
        "status": "candidates_found" if candidates else "no_candidate_within_tolerance",
        "search_type": "adaptive_multiresolution_local_minimum_non_certified" if strategy == "adaptive" else "finite_grid_local_minimum_non_certified",
        "model": model.to_dict(), "sector": {"j": j2 / 2, "parity": p},
        "scan": {
            "radius_min": float(radius_min), "radius_max": float(radius_max),
            "samples": samples, "effective_samples": diagnostics["scout_grid_samples"],
            "residual_tolerance": float(tolerance), **diagnostics,
        },
        "candidates": [
            {"radius": x["value"], "residual": x["residual"], "grid_bracket": x["bracket"]}
            for x in candidates
        ],
        "warning": "No candidates is not proof of absence. Adaptive mode reduces grid sensitivity but does not certify a complete root count.",
    }



def scan_zero_mode_family(model: TIModel, sectors: Sequence[tuple[float, int]],
                          radius_min: float, radius_max: float,
                          samples: int = 1200, tolerance: float = 1e-7,
                          strategy: str = "adaptive",
                          max_samples: int | None = None) -> dict:
    """Scan zero-mode radii independently across a requested sector family.

    Each sector uses scan_zero_modes and therefore a finite-grid local-minimum
    search. An empty result means no candidate passed the selected tolerance in
    this scan; it is not proof that the sector has no zero mode.
    """
    try:
        requested = tuple(sectors)
    except TypeError as exc:
        raise ValueError("sectors must be a non-empty sequence of (j, parity) pairs") from exc
    if not requested:
        raise ValueError("sectors must contain at least one (j, parity) pair")

    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for index, item in enumerate(requested):
        if isinstance(item, (str, bytes)):
            raise ValueError(f"sector {index} must be a (j, parity) pair")
        try:
            j, parity = item
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sector {index} must be a (j, parity) pair") from exc
        j2, p = _sector(j, parity)
        key = (j2, p)
        if key in seen:
            raise ValueError(f"duplicate sector requested: j={j2 / 2.0}, parity={p:+d}")
        seen.add(key)
        normalized.append(key)

    reports = [
        scan_zero_modes(
            model, j2 / 2.0, p, radius_min, radius_max,
            samples=samples, tolerance=tolerance,
            strategy=strategy, max_samples=max_samples,
        )
        for j2, p in normalized
    ]
    with_candidates = sum(bool(report["candidates"]) for report in reports)
    without_candidates = len(reports) - with_candidates
    total_candidates = sum(len(report["candidates"]) for report in reports)
    if with_candidates == len(reports):
        overall_status = "candidates_found_in_all_sectors"
    elif with_candidates:
        overall_status = "candidates_found_in_some_sectors"
    else:
        overall_status = "no_candidates_in_any_sector"

    sector_results = [
        {
            "sector": report["sector"],
            "status": report["status"],
            "scan": report["scan"],
            "candidate_count": len(report["candidates"]),
            "candidates": report["candidates"],
        }
        for report in reports
    ]
    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": overall_status,
        "model": model.to_dict(),
        "scan": {
            "radius_min": float(radius_min),
            "radius_max": float(radius_max),
            "samples": samples,
            "strategy": strategy,
            "max_samples": max_samples,
            "effective_samples": (
                max_samples if max_samples is not None
                else min(200_000, 8 * (samples - 1) + 1) if strategy == "adaptive"
                else samples
            ),
            "residual_tolerance": float(tolerance),
            "search_type": "adaptive_multiresolution_local_minimum_non_certified" if strategy == "adaptive" else "finite_grid_local_minimum_non_certified",
        },
        "summary": {
            "sector_count": len(reports),
            "sectors_with_candidates": with_candidates,
            "sectors_without_candidates": without_candidates,
            "candidate_count_total": total_candidates,
            "candidate_count_by_sector": [
                {"sector": row["sector"], "candidate_count": row["candidate_count"]}
                for row in sector_results
            ],
        },
        "sector_results": sector_results,
        "warnings": [
            "Each sector is scanned independently with the selected fixed-grid or adaptive multiresolution local-minimum strategy.",
            "No candidate within the selected radius interval and residual tolerance is not proof that no zero mode exists.",
            "Increase scan resolution and independently validate candidate radii before interpreting them physically.",
        ],
    }


def scan_energy_levels(model: TIModel, j: float, parity: int, radius: float,
                       energy_min: float, energy_max: float, samples: int = 1800,
                       tolerance: float = 1e-7, strategy: str = "adaptive",
                       max_samples: int | None = None) -> dict:
    """Scan an energy interval for candidate eigenvalues; not a certified count."""
    j2, p = _sector(j, parity)
    r = float(radius)
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    if strategy not in ("grid", "adaptive"):
        raise ValueError("strategy must be 'grid' or 'adaptive'")
    function = lambda e: determinant_residual(model, e, j2 / 2, p, r)
    if strategy == "adaptive":
        candidates, diagnostics = _scan_minima_adaptive(
            function, float(energy_min), float(energy_max), samples,
            float(tolerance), max_samples=max_samples,
        )
    else:
        if max_samples is not None:
            raise ValueError("max_samples is only supported with strategy='adaptive'")
        candidates = _scan_minima(
            function, float(energy_min), float(energy_max), samples, float(tolerance),
        )
        diagnostics = {
            "strategy": "grid", "base_samples": samples,
            "scout_grid_samples": samples, "refinement_factor": 1.0,
            "total_function_evaluations": None, "local_minimum_brackets": None,
            "candidate_brackets_refined": 0, "local_bracket_refinements": 0,
            "deduplicated_candidates": len(candidates), "is_certified": False,
        }
    return {
        "tool": "superatom-ti-toolkit", "tool_version": __version__,
        "status": "candidates_found" if candidates else "no_candidate_within_tolerance",
        "search_type": "adaptive_multiresolution_local_minimum_non_certified" if strategy == "adaptive" else "finite_grid_local_minimum_non_certified",
        "model": model.to_dict(), "sector": {"j": j2 / 2, "parity": p},
        "radius": r,
        "scan": {
            "energy_min": float(energy_min), "energy_max": float(energy_max),
            "samples": samples, "effective_samples": diagnostics["scout_grid_samples"],
            "residual_tolerance": float(tolerance), **diagnostics,
        },
        "candidates": [
            {"energy": x["value"], "residual": x["residual"], "grid_bracket": x["bracket"]}
            for x in candidates
        ],
        "warning": "Adaptive mode reduces grid sensitivity but does not certify a complete spectrum; compare with independent discretization and refined scans.",
    }




def resolution_stability_study(
    model: TIModel, j: float, parity: int, scan_variable: str,
    lower: float, upper: float, radius: float | None = None,
    samples: int = 401, sample_budgets: Sequence[int] | None = None,
    residual_tolerance: float = 1e-7, position_tolerance: float = 1e-5,
) -> dict:
    """Compare determinant candidates across increasing adaptive scout grids.

    This is a resolution-sensitivity diagnostic only. Agreement between finite
    scout grids does not establish that every root has been found.
    """
    j2, p = _sector(j, parity)
    if scan_variable not in ("radius", "energy"):
        raise ValueError("scan_variable must be 'radius' or 'energy'")
    if isinstance(samples, bool) or not isinstance(samples, int) or not 5 <= samples <= 200_000:
        raise ValueError("samples must be an integer from 5 to 200000")
    try:
        lo, hi = float(lower), float(upper)
        residual_tol, position_tol = float(residual_tolerance), float(position_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scan bounds and tolerances must be finite numbers") from exc
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("scan bounds must be finite and satisfy lower < upper")
    if not math.isfinite(residual_tol) or residual_tol <= 0:
        raise ValueError("residual_tolerance must be finite and positive")
    if not math.isfinite(position_tol) or position_tol <= 0:
        raise ValueError("position_tolerance must be finite and positive")

    radius_value = None
    if scan_variable == "radius":
        if radius is not None:
            raise ValueError("radius must be omitted when scan_variable='radius'")
    else:
        if radius is None:
            raise ValueError("radius is required when scan_variable='energy'")
        try:
            radius_value = float(radius)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("radius must be finite and positive") from exc
        if not math.isfinite(radius_value) or radius_value <= 0:
            raise ValueError("radius must be finite and positive")

    if sample_budgets is None:
        proposed = (
            samples, min(200_000, 8 * (samples - 1) + 1),
            min(200_000, 32 * (samples - 1) + 1),
        )
        budgets = tuple(dict.fromkeys(proposed))
    else:
        try:
            budgets = tuple(sample_budgets)
        except TypeError as exc:
            raise ValueError("sample_budgets must be an increasing sequence of integers") from exc
    if len(budgets) < 2:
        raise ValueError("at least two distinct sample budgets are required")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        or value < samples or value > 200_000 for value in budgets
    ):
        raise ValueError("each sample budget must be an integer between samples and 200000")
    if any(right <= left for left, right in zip(budgets, budgets[1:])):
        raise ValueError("sample_budgets must be strictly increasing")

    value_key = "radius" if scan_variable == "radius" else "energy"
    runs = []
    for budget in budgets:
        if scan_variable == "radius":
            report = scan_zero_modes(
                model, j2 / 2.0, p, lo, hi, samples=samples,
                tolerance=residual_tol, strategy="adaptive", max_samples=budget,
            )
        else:
            report = scan_energy_levels(
                model, j2 / 2.0, p, radius_value, lo, hi, samples=samples,
                tolerance=residual_tol, strategy="adaptive", max_samples=budget,
            )
        candidates = [
            {"value": float(row[value_key]), "residual": float(row["residual"]),
             "bracket": row["grid_bracket"]}
            for row in report["candidates"]
        ]
        runs.append({
            "sample_budget": budget,
            "effective_samples": report["scan"]["effective_samples"],
            "candidate_count": len(candidates),
            "total_function_evaluations": report["scan"].get("total_function_evaluations"),
            "candidates": candidates,
        })

    counts = [run["candidate_count"] for run in runs]
    counts_stable = len(set(counts)) == 1
    all_empty = all(count == 0 for count in counts)
    adjacent, shifts_all = [], []
    for previous, current in zip(runs, runs[1:]):
        equal = previous["candidate_count"] == current["candidate_count"]
        if equal and previous["candidate_count"] > 0:
            shifts = [
                abs(a["value"] - b["value"])
                for a, b in zip(previous["candidates"], current["candidates"])
            ]
            shifts_all.extend(shifts)
            max_shift = max(shifts, default=0.0)
            within = max_shift <= position_tol
        elif equal:
            shifts, max_shift, within = [], None, None
        else:
            shifts, max_shift, within = None, None, None
        adjacent.append({
            "from_sample_budget": previous["sample_budget"],
            "to_sample_budget": current["sample_budget"],
            "candidate_counts_equal": equal,
            "candidate_position_shifts": shifts,
            "max_abs_candidate_shift": max_shift,
            "within_position_tolerance": within,
        })

    if all_empty:
        status = "no_candidates_at_any_resolution_no_absence_proof"
    elif not counts_stable:
        status = "candidate_count_changed_with_resolution"
    else:
        status = (
            "stable_under_refinement"
            if max(shifts_all, default=0.0) <= position_tol
            else "candidate_locations_not_stable"
        )
    max_abs_shift = max(shifts_all, default=0.0) if counts_stable and not all_empty else None

    return {
        "tool": "superatom-ti-toolkit", "tool_version": __version__,
        "status": status, "model": model.to_dict(),
        "sector": {"j": j2 / 2.0, "parity": p},
        "scan": {
            "scan_variable": scan_variable, "lower": lo, "upper": hi,
            "radius": radius_value, "base_samples": samples,
            "sample_budgets": list(budgets),
            "residual_tolerance": residual_tol,
            "position_tolerance": position_tol, "strategy": "adaptive",
        },
        "resolution_runs": runs, "adjacent_comparisons": adjacent,
        "summary": {
            "candidate_counts": counts, "candidate_count_stable": counts_stable,
            "max_abs_candidate_shift": max_abs_shift,
            "candidate_positions_within_tolerance": (
                max_abs_shift <= position_tol if max_abs_shift is not None else None
            ),
            "is_certified": False,
        },
        "warnings": [
            "Stable means only that candidate counts and ordered positions persisted across the tested finite scout-grid budgets.",
            "Roots can be missed by every tested grid, and close roots can be merged; this is not a root-count proof.",
            "No candidates at any tested resolution is not proof that no root exists.",
            "Candidate pairing uses ascending scan coordinate when counts agree; this is a diagnostic convention.",
        ],
    }


def _finite_difference_banded(model: TIModel, j2: int, parity: int,
                               radius: float, n: int) -> tuple[np.ndarray, float]:
    """Build the independent radial finite-difference Hamiltonian in band form.

    Basis order is interleaved (a_1,b_1,a_2,b_2,...); the symmetric matrix
    has half-bandwidth three. This avoids allocating a dense 2n by 2n matrix.
    """
    h = radius / (n + 1)
    r = h * np.arange(1, n + 1, dtype=float)
    l = (j2 - 1) // 2
    kappa = (j2 + 1) / 2.0
    if (-1) ** l == parity:
        la, lb, sign = l, l + 1, 1.0
    else:
        la, lb, sign = l + 1, l, -1.0

    band = np.zeros((4, 2 * n), dtype=float)
    band[0, 0::2] = model.M - 2.0 * model.B / h**2 - model.B * la * (la + 1) / r**2
    band[0, 1::2] = -model.M + 2.0 * model.B / h**2 + model.B * lb * (lb + 1) / r**2
    band[1, 0::2] = model.A * sign * kappa / r

    # Lower diagonal entries of the interleaved symmetric Hamiltonian.
    for i in range(1, n):
        band[1, 2 * i - 1] = -model.A / (2.0 * h)
        band[2, 2 * i - 2] = model.B / h**2
        band[2, 2 * i - 1] = -model.B / h**2
    for i in range(n - 1):
        band[3, 2 * i] = model.A / (2.0 * h)
    return band, h


def finite_difference_levels(model: TIModel, j: float, parity: int, radius: float,
                             energy_min: float, energy_max: float,
                             n: int = 240) -> dict:
    """Compute eigenvalues using an independent radial finite-difference Hamiltonian.

    This discretizes the continuum radial operator directly and solves its
    real-symmetric band matrix. It does not use the exact Bessel determinant.
    """
    j2, p = _sector(j, parity)
    r = float(radius)
    elo, ehi = float(energy_min), float(energy_max)
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    if not (math.isfinite(elo) and math.isfinite(ehi) and elo < ehi):
        raise ValueError("energy bounds must be finite and satisfy energy_min < energy_max")
    if isinstance(n, bool) or not isinstance(n, int) or not 10 <= n <= 5000:
        raise ValueError("n must be an integer between 10 and 5000")

    band, h = _finite_difference_banded(model, j2, p, r, n)
    values = eig_banded(
        band, lower=True, eigvals_only=True, select="v",
        select_range=(elo, ehi), check_finite=True,
    )
    energies = [float(x) for x in np.asarray(values, dtype=float)]
    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "method": "independent_radial_finite_difference",
        "status": "levels_found" if energies else "no_levels_in_window",
        "model": model.to_dict(),
        "sector": {"j": j2 / 2.0, "parity": p},
        "radius": r,
        "grid": {"interior_points": n, "spacing": h, "boundary_condition": "Dirichlet hard wall"},
        "energy_window": [elo, ehi],
        "energies": energies,
        "warning": "These are discretized eigenvalues. Check grid convergence before interpreting them as continuum values.",
    }


def finite_difference_eigensystem(
    model: TIModel, j: float, parity: int, radius: float,
    energy_min: float, energy_max: float, n: int = 240,
    max_states: int = 64,
) -> dict:
    """Return finite-difference eigenvalues and their radial spinor components.

    Components are returned in the solver's interleaved basis
    (a(r_1), b(r_1), a(r_2), b(r_2), ...). They are scaled so that the
    interior-grid norm h*sum(|a|^2 + |b|^2) is one. The overall real sign of
    each eigenvector is fixed by making its largest-magnitude component
    non-negative. This sign convention is deterministic but has no physical
    significance.

    This returns eigenvectors of the discretized radial Hamiltonian, not
    exact continuum eigenfunctions. Check convergence with increasing n.
    """
    j2, p = _sector(j, parity)
    try:
        r = float(radius)
        elo, ehi = float(energy_min), float(energy_max)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("radius and energy bounds must be finite numbers") from exc
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    if not (math.isfinite(elo) and math.isfinite(ehi) and elo < ehi):
        raise ValueError("energy bounds must be finite and satisfy energy_min < energy_max")
    if isinstance(n, bool) or not isinstance(n, int) or not 10 <= n <= 5000:
        raise ValueError("n must be an integer between 10 and 5000")
    if (
        isinstance(max_states, bool) or not isinstance(max_states, int)
        or not 1 <= max_states <= 512
    ):
        raise ValueError("max_states must be an integer between 1 and 512")

    band, h = _finite_difference_banded(model, j2, p, r, n)
    # Count levels first so an overly broad window is rejected before the
    # potentially much larger eigenvector matrix is allocated.
    values = np.asarray(eig_banded(
        band, lower=True, eigvals_only=True, select="v",
        select_range=(elo, ehi), check_finite=True,
    ), dtype=float)
    if values.size > max_states:
        raise ValueError(
            f"energy window contains {values.size} states, exceeding max_states={max_states}; "
            "narrow the energy window or increase max_states (maximum 512)"
        )
    if values.size:
        values, vectors = eig_banded(
            band, lower=True, eigvals_only=False, select="v",
            select_range=(elo, ehi), check_finite=True,
        )
        values = np.asarray(values, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
    else:
        vectors = np.empty((2 * n, 0), dtype=float)

    radial_grid = h * np.arange(1, n + 1, dtype=float)
    states = []
    for index, energy in enumerate(values):
        vector = vectors[:, index].copy()
        pivot = int(np.argmax(np.abs(vector)))
        if vector[pivot] < 0.0:
            vector *= -1.0
        component_a = vector[0::2] / math.sqrt(h)
        component_b = vector[1::2] / math.sqrt(h)
        discrete_norm = float(h * np.sum(component_a**2 + component_b**2))
        if not math.isfinite(discrete_norm) or abs(discrete_norm - 1.0) > 1e-10:
            raise FloatingPointError(
                f"eigenstate {index} failed discrete normalization check: {discrete_norm}"
            )
        states.append({
            "spectral_index": index,
            "energy": float(energy),
            "component_a": [float(value) for value in component_a],
            "component_b": [float(value) for value in component_b],
            "discrete_radial_norm": discrete_norm,
        })

    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "method": "independent_radial_finite_difference_eigensystem",
        "status": "states_found" if states else "no_states_in_window",
        "model": model.to_dict(),
        "sector": {"j": j2 / 2.0, "parity": p},
        "radius": r,
        "energy_window": [elo, ehi],
        "grid": {
            "interior_points": n,
            "spacing": float(h),
            "radius_unit": "same unit as the radius input",
            "boundary_condition": "Dirichlet hard wall",
        },
        "basis": {
            "ordering": "(a(r_1), b(r_1), a(r_2), b(r_2), ...)",
            "radial_grid": "interior points r_i=i*h, i=1,...,n",
            "normalization": "h*sum_i(|a_i|^2+|b_i|^2)=1",
            "component_units": "length^(-1/2) when radius is expressed in a length unit",
            "global_sign": "largest-magnitude component is non-negative; sign has no physical significance",
            "degeneracy_note": (
                "Within exact or near-degenerate subspaces, individual eigenvectors "
                "are not canonical and may rotate between solver/library versions; "
                "compare the subspace or projector rather than raw vectors."
            ),
        },
        "radial_grid": [float(value) for value in radial_grid],
        "energies": [float(value) for value in values],
        "states": states,
        "warning": (
            "These are eigenvectors of the finite-difference radial Hamiltonian, "
            "not exact continuum eigenfunctions. Check grid convergence before "
            "interpreting their shapes or derived observables."
        ),
    }


def convergence_study(model: TIModel, j: float, parity: int, radius: float,
                      energy_min: float, energy_max: float,
                      grid_sizes: tuple[int, ...] = (80, 160, 320)) -> dict:
    """Compare finite-difference spectra at increasing radial resolutions.

    When all grids return the same number of levels, levels are matched by
    sorted spectral index. The last-pair Richardson estimate assumes O(h^2)
    convergence; it is diagnostic, not a rigorous error bound.
    """
    if len(grid_sizes) < 2:
        raise ValueError("grid_sizes must contain at least two resolutions")
    if any(isinstance(n, bool) or not isinstance(n, int) or not 10 <= n <= 5000 for n in grid_sizes):
        raise ValueError("each grid size must be an integer between 10 and 5000")
    if tuple(sorted(set(grid_sizes))) != tuple(grid_sizes):
        raise ValueError("grid_sizes must be strictly increasing with no duplicates")

    runs = [
        finite_difference_levels(model, j, parity, radius, energy_min, energy_max, n)
        for n in grid_sizes
    ]
    counts = [len(run["energies"]) for run in runs]
    same_count = len(set(counts)) == 1
    level_rows = []
    if same_count and counts[0] > 0:
        h_values = [run["grid"]["spacing"] for run in runs]
        for index in range(counts[0]):
            energies = [run["energies"][index] for run in runs]
            adjacent_differences = [
                abs(energies[i + 1] - energies[i]) for i in range(len(energies) - 1)
            ]
            observed_order = None
            if len(energies) >= 3 and adjacent_differences[0] > 0 and adjacent_differences[1] > 0:
                coarse_ratio = h_values[0] / h_values[1]
                fine_ratio = h_values[1] / h_values[2]
                effective_ratio = math.sqrt(coarse_ratio * fine_ratio)
                if effective_ratio > 1:
                    observed_order = math.log(
                        adjacent_differences[0] / adjacent_differences[1]
                    ) / math.log(effective_ratio)

            richardson = None
            if len(energies) >= 2:
                ratio = h_values[-2] / h_values[-1]
                if ratio > 1:
                    richardson = energies[-1] + (
                        energies[-1] - energies[-2]
                    ) / (ratio**2 - 1.0)

            level_rows.append({
                "spectral_index": index,
                "energies_by_grid": energies,
                "adjacent_absolute_differences": adjacent_differences,
                "observed_order_estimate": observed_order,
                "richardson_limit_estimate_assuming_second_order": richardson,
            })

    if not same_count:
        status = "level_count_changed_across_grids"
    elif counts[0] == 0:
        status = "no_levels_in_window"
    else:
        status = "converged_grid_comparison"

    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": status,
        "method": "independent_radial_finite_difference",
        "model": model.to_dict(),
        "sector": {"j": float(j), "parity": int(parity)},
        "radius": float(radius),
        "energy_window": [float(energy_min), float(energy_max)],
        "grid_sizes": list(grid_sizes),
        "level_counts": counts,
        "per_grid_results": runs,
        "level_convergence": level_rows,
        "warning": (
            "A stable level count and apparent O(h^2) trend are numerical diagnostics, "
            "not certified continuum error bounds. Ensure the energy window does not "
            "cut through a level and compare against the exact determinant where possible."
        ),
    }


def compare_spectra(model: TIModel, j: float, parity: int, radius: float,
                    energy_min: float, energy_max: float,
                    grid_sizes: tuple[int, ...] = (80, 160, 320),
                    exact_samples: int = 2401,
                    exact_residual_tolerance: float = 1e-7,
                    comparison_tolerance: float = 1e-3,
                    exact_strategy: str = "adaptive",
                    exact_max_samples: int | None = None) -> dict:
    """Cross-check exact determinant roots against independent FD spectra.

    Exact levels are located by finite-grid minimization of the normalized
    Bessel determinant. FD levels are obtained from the separately assembled
    radial band Hamiltonian. Levels are paired by sorted spectral index only
    when counts permit it; count mismatches are reported rather than hidden.

    The reported comparison tolerance is an absolute energy difference in
    the caller's unit system. It is a diagnostic threshold, not an error bar.
    """
    j2, p = _sector(j, parity)
    r = float(radius)
    elo, ehi = float(energy_min), float(energy_max)
    if not math.isfinite(r) or r <= 0:
        raise ValueError("radius must be finite and positive")
    if not (math.isfinite(elo) and math.isfinite(ehi) and elo < ehi):
        raise ValueError("energy bounds must be finite and satisfy energy_min < energy_max")
    if not math.isfinite(comparison_tolerance) or comparison_tolerance <= 0:
        raise ValueError("comparison_tolerance must be finite and positive")
    if not math.isfinite(exact_residual_tolerance) or exact_residual_tolerance <= 0:
        raise ValueError("exact_residual_tolerance must be finite and positive")

    exact_result = scan_energy_levels(
        model, j2 / 2.0, p, r, elo, ehi,
        samples=exact_samples, tolerance=exact_residual_tolerance,
        strategy=exact_strategy, max_samples=exact_max_samples,
    )
    convergence = convergence_study(
        model, j2 / 2.0, p, r, elo, ehi, grid_sizes=grid_sizes,
    )
    exact_levels = exact_result["candidates"]
    fd_counts = convergence["level_counts"]
    fd_stable = len(set(fd_counts)) == 1
    finest_count = fd_counts[-1]
    exact_count = len(exact_levels)

    if not fd_stable:
        status = "fd_level_count_changed_across_grids"
    elif exact_count != finest_count:
        status = "exact_fd_level_count_mismatch"
    elif exact_count == 0:
        status = "no_levels_in_window"
    else:
        status = "matched_by_sorted_spectral_order"

    # Produce partial matches when possible, but mark them as partial whenever
    # counts disagree or change with grid. Never imply a complete one-to-one map.
    common_count = min(exact_count, finest_count)
    matches = []
    for index in range(common_count):
        fd_by_grid = [
            run["energies"][index] if len(run["energies"]) > index else None
            for run in convergence["per_grid_results"]
        ]
        exact_energy = float(exact_levels[index]["energy"])
        fd_finest = float(fd_by_grid[-1])
        conv_row = (
            convergence["level_convergence"][index]
            if len(convergence["level_convergence"]) > index else {}
        )
        richardson = conv_row.get(
            "richardson_limit_estimate_assuming_second_order"
        )
        fd_residuals = [
            {
                "grid_points": grid_sizes[k],
                "energy": energy,
                "exact_determinant_residual": (
                    determinant_residual(model, energy, j2 / 2.0, p, r)
                    if energy is not None else None
                ),
            }
            for k, energy in enumerate(fd_by_grid)
        ]
        finest_difference = fd_finest - exact_energy
        extrapolated_difference = (
            float(richardson) - exact_energy if richardson is not None else None
        )
        matches.append({
            "spectral_index": index,
            "exact_energy": exact_energy,
            "exact_determinant_residual": float(exact_levels[index]["residual"]),
            "finite_difference_energies_by_grid": fd_by_grid,
            "finite_difference_finest_energy": fd_finest,
            "finite_difference_finest_minus_exact": finest_difference,
            "absolute_finest_difference": abs(finest_difference),
            "richardson_estimate_assuming_second_order": richardson,
            "richardson_minus_exact": extrapolated_difference,
            "absolute_richardson_difference": (
                abs(extrapolated_difference) if extrapolated_difference is not None else None
            ),
            "finite_difference_levels_evaluated_in_exact_determinant": fd_residuals,
        })

    if status == "matched_by_sorted_spectral_order":
        errors = [item["absolute_richardson_difference"] for item in matches
                  if item["absolute_richardson_difference"] is not None]
        if not errors:
            errors = [item["absolute_finest_difference"] for item in matches]
        maximum_error = max(errors) if errors else 0.0
        agreement = (
            "agreement_within_tolerance"
            if maximum_error <= comparison_tolerance
            else "disagreement_requires_review"
        )
    elif status == "no_levels_in_window":
        maximum_error = 0.0
        agreement = "both_methods_found_no_levels"
    else:
        maximum_error = None
        agreement = "level_counts_do_not_match"

    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": status,
        "agreement": agreement,
        "matching_rule": "ascending_energy_spectral_index; partial rows are explicitly marked",
        "model": model.to_dict(),
        "sector": {"j": j2 / 2.0, "parity": p},
        "radius": r,
        "energy_window": [elo, ehi],
        "methods": {
            "exact": "normalized Bessel hard-wall determinant; adaptive multiresolution local-minimum search" if exact_strategy == "adaptive" else "normalized Bessel hard-wall determinant; fixed-grid local-minimum search",
            "finite_difference": "independent radial Hamiltonian; compact real-symmetric band matrix",
        },
        "counts": {
            "exact_determinant_candidates": exact_count,
            "finite_difference_by_grid": [
                {"grid_points": n, "levels": count}
                for n, count in zip(grid_sizes, fd_counts)
            ],
            "counts_agree": status == "matched_by_sorted_spectral_order" or status == "no_levels_in_window",
        },
        "comparison_tolerance_absolute_energy": float(comparison_tolerance),
        "maximum_absolute_difference_used_for_agreement": maximum_error,
        "matches": matches,
        "exact_scan": exact_result["scan"],
        "finite_difference_convergence": {
            "grid_sizes": convergence["grid_sizes"],
            "level_counts": fd_counts,
            "level_convergence": convergence["level_convergence"],
        },
        "warnings": [
            "The exact determinant root search is a finite-grid scan and can miss narrow roots; adaptive mode reduces grid sensitivity but does not certify completeness.",
            "Finite-difference values are discretized eigenvalues; convergence and Richardson values are diagnostics, not rigorous error bounds.",
            "Roots at or extremely near the scan-window endpoints may not be detected as interior local minima.",
            "Matching by sorted spectral index is used only as a numerical ordering convention; count mismatches must be resolved before drawing physical conclusions.",
        ],
    }


def compare_sector_family(model: TIModel, sectors: Sequence[tuple[float, int]],
                          radius: float, energy_min: float, energy_max: float,
                          grid_sizes: tuple[int, ...] = (80, 160, 320),
                          exact_samples: int = 2401,
                          exact_residual_tolerance: float = 1e-7,
                          comparison_tolerance: float = 1e-3,
                          exact_strategy: str = "adaptive",
                          exact_max_samples: int | None = None) -> dict:
    """Compare exact and finite-difference spectra for several (j, parity) sectors.

    Each sector is evaluated independently through compare_spectra. Levels are
    matched only within the same sector; no cross-sector matching is attempted.
    Count mismatches and grid-dependent counts are preserved in the per-sector
    reports and reflected in the family summary.
    """
    try:
        requested = tuple(sectors)
    except TypeError as exc:
        raise ValueError("sectors must be a non-empty sequence of (j, parity) pairs") from exc
    if not requested:
        raise ValueError("sectors must contain at least one (j, parity) pair")

    normalized: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for index, item in enumerate(requested):
        if isinstance(item, (str, bytes)):
            raise ValueError(f"sector {index} must be a (j, parity) pair")
        try:
            j, parity = item
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sector {index} must be a (j, parity) pair") from exc
        j2, p = _sector(j, parity)
        key = (j2, p)
        if key in seen:
            raise ValueError(f"duplicate sector requested: j={j2 / 2.0}, parity={p:+d}")
        seen.add(key)
        normalized.append(key)

    reports = [
        compare_spectra(
            model, j2 / 2.0, p, radius, energy_min, energy_max,
            grid_sizes=grid_sizes, exact_samples=exact_samples,
            exact_residual_tolerance=exact_residual_tolerance,
            comparison_tolerance=comparison_tolerance,
            exact_strategy=exact_strategy, exact_max_samples=exact_max_samples,
        )
        for j2, p in normalized
    ]

    matched_count = sum(
        report["status"] == "matched_by_sorted_spectral_order" for report in reports
    )
    empty_count = sum(report["status"] == "no_levels_in_window" for report in reports)
    mismatch_count = len(reports) - matched_count - empty_count
    energy_review_count = sum(
        report["agreement"] == "disagreement_requires_review" for report in reports
    )
    status_counts = {
        status: sum(report["status"] == status for report in reports)
        for status in sorted({report["status"] for report in reports})
    }
    agreement_status_counts = {
        agreement: sum(report["agreement"] == agreement for report in reports)
        for agreement in sorted({report["agreement"] for report in reports})
    }
    if mismatch_count:
        overall_status = "sector_count_mismatch_requires_review"
    elif energy_review_count:
        overall_status = "energy_agreement_requires_review"
    elif matched_count:
        overall_status = "all_sector_counts_matched"
    else:
        overall_status = "no_levels_in_any_sector"

    summary = {
        "sector_count": len(reports),
        "matched_sector_count": matched_count,
        "no_levels_in_window_sector_count": empty_count,
        "count_mismatch_sector_count": mismatch_count,
        "energy_disagreement_sector_count": energy_review_count,
        "agreement_status_counts": agreement_status_counts,
        "exact_determinant_candidates_total": sum(
            report["counts"]["exact_determinant_candidates"] for report in reports
        ),
        "finite_difference_finest_grid_levels_total": sum(
            report["counts"]["finite_difference_by_grid"][-1]["levels"] for report in reports
        ),
        "matched_rows_total": sum(len(report["matches"]) for report in reports),
        "status_counts": status_counts,
    }
    return {
        "tool": "superatom-ti-toolkit",
        "tool_version": __version__,
        "status": overall_status,
        "counts_agree_in_all_sectors": mismatch_count == 0,
        "agreement_within_tolerance_in_all_matched_sectors": energy_review_count == 0,
        "model": model.to_dict(),
        "radius": float(radius),
        "energy_window": [float(energy_min), float(energy_max)],
        "comparison_settings": {
            "grid_sizes": list(grid_sizes),
            "exact_samples": exact_samples,
            "exact_strategy": exact_strategy,
            "exact_max_samples": exact_max_samples,
            "exact_residual_tolerance": float(exact_residual_tolerance),
            "comparison_tolerance_absolute_energy": float(comparison_tolerance),
            "matching_rule": "ascending spectral index within each sector only",
        },
        "summary": summary,
        "sector_reports": reports,
        "warnings": [
            "Each sector uses a finite-grid exact-determinant search; adaptive mode reduces grid sensitivity but roots can still be missed.",
            "Finite-difference levels are discretized values; convergence and Richardson diagnostics are not rigorous error bounds.",
            "A family-level pass means the reported counts agree under these numerical searches, not that every physical level has been certified.",
            "A sector with no candidates in the selected window is distinguished from a sector with mismatched counts.",
        ],
    }


def validate_installation() -> dict:
    """Fast smoke tests against selected archived numerical benchmarks."""
    checks = []
    benchmark = TIModel(1.0, 1.0, 4.75)  # q=19
    known = (1.5968885466001494, 1.9496794386208842)
    residuals = [
        determinant_residual(benchmark, 0.0, 0.5, parity, radius)
        for parity in (-1, 1) for radius in known
    ]
    checks.append({
        "name": "known_j_half_zero_mode_radii_both_parities",
        "passed": max(residuals) < 1e-10, "maximum_residual": max(residuals),
    })

    critical = TIModel(1.0, 1.0, 0.25)  # q=1
    values = [
        determinant_residual(critical, 0.0, j, parity, radius)
        for j in (0.5, 1.5, 2.5) for parity in (-1, 1) for radius in (0.7, 1.7, 5.0)
    ]
    checks.append({
        "name": "confluent_repeated_root_finite_and_positive",
        "passed": all(math.isfinite(x) and x > 0 for x in values),
        "cases": len(values), "minimum_residual": min(values), "maximum_residual": max(values),
    })

    errors = []
    for offset in (1e-5, 1e-7, 1e-9):
        for side in (-1.0, 1.0):
            near = TIModel(1.0, 1.0, (1.0 + side * offset) / 4.0)
            errors.append(abs(
                determinant_residual(near, 0.0, 0.5, 1, 1.7)
                - determinant_residual(critical, 0.0, 0.5, 1, 1.7)
            ))
    checks.append({
        "name": "continuity_across_q_equals_one",
        "passed": max(errors) < 1e-4, "maximum_absolute_difference": max(errors),
    })

    scan = scan_zero_modes(benchmark, 0.5, 1, 1.45, 2.10, 401, 1e-7)
    recovered = [x["radius"] for x in scan["candidates"]]
    scan_ok = len(recovered) == 2 and all(
        min(abs(x - target) for x in recovered) < 2e-4 for target in known
    )
    checks.append({
        "name": "zero_mode_scan_recovers_benchmark_pair",
        "passed": scan_ok, "recovered_radii": recovered, "expected_radii": list(known),
    })
    return {
        "tool": "superatom-ti-toolkit", "tool_version": __version__,
        "status": "PASS" if all(x["passed"] for x in checks) else "FAIL",
        "checks": checks,
        "scope": "Smoke tests validate selected software benchmarks, not global spectral completeness.",
    }
