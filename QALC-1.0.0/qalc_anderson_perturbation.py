"""Analytical reduction and generic-energy weak-disorder prediction for QALC's
real, nearest-neighbour Kitaev Majorana recurrence.

The similarity transform below maps the zero-energy Majorana recurrence to a
standard one-dimensional Anderson equation.  The Born/Thouless expression is
only advertised away from band edges and commensurate phase anomalies; in
particular it is *not* applied at the Anderson band centre (mu == 0).
"""
from __future__ import annotations

import math
from fractions import Fraction


class AndersonReductionError(ValueError):
    """Invalid parameters for the real Kitaev-to-Anderson reduction."""


def kitaev_to_anderson_parameters(*, hopping: float = 1.0, pairing: float = 0.5,
                                  chemical_potential: float = 0.0) -> dict:
    """Return the exact similarity-transform parameters.

    For |t| > |Delta|, set q=sqrt((|t|-|Delta|)/(|t|+|Delta|)) and
    J=sqrt(t^2-Delta^2).  With psi_j=q**j phi_j the Majorana recurrence

        (|t|+|Delta|) psi[j+1] + (mu-V[j]) psi[j]
          + (|t|-|Delta|) psi[j-1] = 0

    becomes

        J(phi[j+1]+phi[j-1]) + (mu-V[j]) phi[j] = 0.

    Thus Lambda_Majorana = log(q) + gamma_Anderson exactly in the infinite
    length limit (and the finite-product exponents obey the same similarity
    relation up to endpoint conditioning, which is O(1/N)).
    """
    t = float(hopping)
    d = float(pairing)
    mu = float(chemical_potential)
    if not all(math.isfinite(x) for x in (t, d, mu)):
        raise AndersonReductionError("hopping, pairing, and chemical_potential must be finite")
    ta, da = abs(t), abs(d)
    if ta <= 0.0 or da <= 0.0 or ta <= da:
        raise AndersonReductionError("the real reduction requires |hopping| > |pairing| > 0")
    j_eff = math.sqrt((ta - da) * (ta + da))
    q = math.sqrt((ta - da) / (ta + da))
    ratio = -mu / (2.0 * j_eff)
    in_band = abs(ratio) < 1.0
    k = math.acos(max(-1.0, min(1.0, ratio))) if in_band else None
    return {
        "hopping_abs": ta,
        "pairing_abs": da,
        "effective_anderson_hopping": j_eff,
        "similarity_scale": q,
        "clean_majorana_offset": math.log(q),
        "anderson_energy": -mu,
        "anderson_band_ratio": ratio,
        "inside_clean_anderson_band": bool(in_band),
        "wave_number": k,
        "wave_number_over_pi": (k / math.pi) if k is not None else None,
    }


def ar1_power_spectrum(rho: float, wave_number: float) -> float:
    """Unit-variance stationary AR(1) spectral density at angular wave number.

    S(Q) = sum_l rho**|l| exp(-i Q l)
         = (1-rho**2)/(1+rho**2-2 rho cos(Q)).
    The convention is normalized so white noise has S(Q)=1.
    """
    r = float(rho)
    q = float(wave_number)
    if not math.isfinite(r) or not -1.0 < r < 1.0:
        raise AndersonReductionError("rho must be finite and strictly between -1 and 1")
    if not math.isfinite(q):
        raise AndersonReductionError("wave_number must be finite")
    denominator = 1.0 + r * r - 2.0 * r * math.cos(q)
    return (1.0 - r * r) / denominator


def weak_disorder_born_prediction(*, disorder_std: float, hopping: float = 1.0,
                                  pairing: float = 0.5, chemical_potential: float = 0.0,
                                  normalized_spectral_density: float = 1.0) -> dict:
    """Generic-energy second-order Born/Thouless prediction for gamma.

    For unit-variance stationary disorder xi_j with spectral density S(Q),
    V_j=sigma*xi_j, and a clean wave number k satisfying
    cos(k)=-mu/(2J),

        gamma_A = sigma^2 S(2k) / (8 J^2 sin^2(k)) + o(sigma^2).

    This is deliberately marked invalid at the exact band centre, band edges,
    and low-denominator rational k/pi resonances.  The band-centre anomaly is
    the Kappus-Wegner phenomenon; users must not extrapolate this expression
    to mu=0 for the present symmetric chain.
    """
    sigma = float(disorder_std)
    spec = float(normalized_spectral_density)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise AndersonReductionError("disorder_std must be finite and nonnegative")
    if not math.isfinite(spec) or spec < 0.0:
        raise AndersonReductionError("normalized_spectral_density must be finite and nonnegative")
    p = kitaev_to_anderson_parameters(
        hopping=hopping, pairing=pairing, chemical_potential=chemical_potential
    )
    if not p["inside_clean_anderson_band"]:
        raise AndersonReductionError("weak in-band prediction requires |mu| < 2 J")
    j_eff = p["effective_anderson_hopping"]
    k = p["wave_number"]
    assert k is not None
    k_over_pi = k / math.pi
    frac = Fraction(k_over_pi).limit_denominator(16)
    rational_distance = abs(k_over_pi - float(frac))
    # Low-order commensurabilities are resonant; nearby values can show
    # substantial pre-asymptotic corrections at finite disorder as well.
    commensurate = rational_distance < 5.0e-3
    band_center = abs(float(chemical_potential)) < 1.0e-12 * max(1.0, j_eff)
    near_edge = abs(math.sin(k)) < 1.0e-6
    coefficient = spec / (8.0 * j_eff * j_eff * math.sin(k) ** 2)
    gamma = sigma * sigma * coefficient
    valid = not (band_center or near_edge or commensurate)
    return {
        **p,
        "disorder_std": sigma,
        "normalized_spectral_density_at_2k": spec,
        "born_coefficient_per_sigma_squared": coefficient,
        "born_anderson_lyapunov_exponent": gamma,
        "born_majorana_lyapunov_exponent": p["clean_majorana_offset"] + gamma,
        "band_center_anomaly": bool(band_center),
        "near_band_edge": bool(near_edge),
        "low_denominator_commensurate_wave_number": bool(commensurate),
        "nearest_rational_k_over_pi_denominator_le_16": str(frac),
        "distance_to_nearest_low_denominator_rational": float(rational_distance),
        "generic_energy_formula_applicable": bool(valid),
        "formula": "gamma_A = sigma^2 S(2k)/(8 J^2 sin(k)^2) + o(sigma^2)",
        "scope": "Generic-energy weak-disorder leading term only; not a strong-disorder or thermodynamic critical-point formula.",
    }
