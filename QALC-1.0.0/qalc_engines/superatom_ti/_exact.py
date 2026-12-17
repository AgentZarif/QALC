"""
ti_exact.py -- exact quantisation condition of the hard-wall sphere for
        H = (M - B k^2) tau_z + A tau_x (sigma.k)          (C = D = 0)

Derivation (see paper, Sec. 3.3):  at energy E the bulk plane-wave dispersion
        E^2 = (M - B k^2)^2 + A^2 k^2   <=>   B^2 k^4 - (2MB - A^2) k^2 + (M^2 - E^2) = 0
has two roots k_1^2, k_2^2.  In sector (j, P) the two components are  F_a = sum_i alpha_i c_a^i j_{l_a}(k_i r),
F_b = sum_i alpha_i c_b^i j_{l_b}(k_i r)  with spherical Bessel functions and amplitude ratios
        rho_i = c_b^i / c_a^i = (E - M + B k_i^2)/(A k_i)        (case 1: l_a = l,   l_b = l+1)
        rho_i = (M - B k_i^2 - E)/(A k_i)                         (case 2: l_a = l+1, l_b = l)
The hard-wall condition F_a(R) = F_b(R) = 0 has a non-trivial solution iff
        det(E, R) = j_{l_a}(k_1 R) rho_2 j_{l_b}(k_2 R) - j_{l_a}(k_2 R) rho_1 j_{l_b}(k_1 R) = 0.
Complex / imaginary k are handled by complex spherical Bessel functions.
"""
import numpy as np
from scipy.special import spherical_jn
from scipy.optimize import brentq, minimize_scalar


def sector_case(j2, P):
    l = (j2 - 1) // 2
    return (l, l + 1, 1) if (-1) ** l == P else (l + 1, l, 2)


def k_roots(E, M, A, B):
    a, b, c = B * B, -(2 * M * B - A * A), M * M - E * E
    disc = np.sqrt(complex(b * b - 4 * a * c))
    k2 = np.array([(-b + disc) / (2 * a), (-b - disc) / (2 * a)], dtype=complex)
    return k2, np.sqrt(k2)


def det_parts(E, j2, P, M, A, B, R):
    la, lb, case = sector_case(j2, P)
    k2, k = k_roots(E, M, A, B)
    if case == 1:
        rho = [(E - M + B * k2[i]) / (A * k[i]) for i in range(2)]
    else:
        rho = [(M - B * k2[i] - E) / (A * k[i]) for i in range(2)]
    ja = [spherical_jn(la, k[i] * R) for i in range(2)]
    jb = [spherical_jn(lb, k[i] * R) for i in range(2)]
    t1 = ja[0] * rho[1] * jb[1]
    t2 = ja[1] * rho[0] * jb[0]
    return t1 - t2, abs(t1) + abs(t2), k2


def _confluent_terms(E, j2, P, M, A, B, R, k2_value):
    """Return the complex divided-difference limit and its normalization terms.

    For x=k^2, f_a(x)=j_la(sqrt(x)R), and f_b(x)=j_lb(sqrt(x)R), the
    two-root hard-wall determinant obeys

        D/(x_2-x_1) -> f_a rho' f_b + rho(f_a f_b' - f_a' f_b).

    This expression is the analytic continuation through a repeated bulk
    characteristic root, provided the common k is nonzero.
    """
    la, lb, case = sector_case(j2, P)
    x = complex(k2_value)
    k = np.sqrt(x + 0j)
    if abs(k) < 1e-14 or abs(A) < 1e-300:
        # The zero-wave-number double-root corner is a separate band-edge
        # singularity; it is not the A^2=4BM, E=0 confluence treated here.
        raise FloatingPointError("Confluent determinant is singular at k=0 or A=0")

    if case == 1:
        rho = (E - M + B * x) / (A * k)
        rho_prime = (B * x - E + M) / (2.0 * A * k**3)
    else:
        rho = (M - B * x - E) / (A * k)
        rho_prime = (E - M - B * x) / (2.0 * A * k**3)

    za, zb = k * R, k * R
    fa = spherical_jn(la, za)
    fb = spherical_jn(lb, zb)
    dfa = spherical_jn(la, za, derivative=True) * R / (2.0 * k)
    dfb = spherical_jn(lb, zb, derivative=True) * R / (2.0 * k)

    divided_difference = (
        fa * rho_prime * fb + fa * rho * dfb - dfa * rho * fb
    )
    common_term = fa * rho * fb
    return complex(divided_difference), common_term, x


def _confluent_divided_difference(E, j2, P, M, A, B, R, k2_value):
    """Complex analytic continuation of D/(x_2-x_1) at x_1=x_2."""
    return _confluent_terms(E, j2, P, M, A, B, R, k2_value)[0]


def _confluent_F(E, j2, P, M, A, B, R, k2_value):
    """Confluent limit of the normalized non-negative determinant residual."""
    divided_difference, common_term, x = _confluent_terms(
        E, j2, P, M, A, B, R, k2_value
    )

    # Match the continuous limit of the pre-existing normalization. If
    # x_2-x_1 is the root separation, the scale tends to |f_a rho f_b|/|x|.
    limit_scale = abs(common_term) / abs(x)
    if limit_scale <= 1e-290:
        # At a zero of a common boundary factor, the old normalization
        # vanishes at higher order and the normalized residual diverges.
        # A large finite sentinel preserves log-scan compatibility.
        return float(1e290)
    return float(abs(divided_difference) / limit_scale)

def F(E, j2, P, M, A, B, R):
    """Normalized non-negative determinant residual (zero iff a level is present).

    Away from a repeated bulk root this is the two-root determinant divided
    by the relative root separation. At a coincident pair it uses the exact
    confluent divided-difference limit rather than returning a false zero.
    """
    d, S, k2 = det_parts(E, j2, P, M, A, B, R)
    denom = abs(k2[0]) + abs(k2[1]) + 1e-300
    sep = abs(k2[0] - k2[1]) / denom
    # Switch early enough to avoid catastrophic cancellation in d=t1-t2.
    # The divided-difference approximation has a symmetric O(sep^2) error.
    if sep <= 1e-5:
        return _confluent_F(E, j2, P, M, A, B, R, 0.5 * (k2[0] + k2[1]))
    return abs(d) / (S * sep + 1e-300)


def refine_level(E0, j2, P, M, A, B, R, width=None):
    """Polish an approximate eigenvalue E0 (e.g. from the finite-difference solver) to the exact root."""
    width = width if width is not None else max(0.02 * abs(E0), 1e-3)
    res = minimize_scalar(lambda E: F(E, j2, P, M, A, B, R), bounds=(E0 - width, E0 + width),
                          method='bounded', options=dict(xatol=1e-13))
    return res.x, res.fun


def scan_levels(j2, P, M, A, B, R, Elo, Ehi, n=1500):
    """All exact eigenvalues in (Elo,Ehi): local minima of log F polished by bounded search."""
    Es = np.linspace(Elo, Ehi, n)
    f = np.array([np.log10(F(E, j2, P, M, A, B, R) + 1e-300) for E in Es])
    out = []
    for i in range(1, n - 1):
        if f[i] < f[i - 1] and f[i] <= f[i + 1] and f[i] < -3.0:
            x, fv = refine_level(Es[i], j2, P, M, A, B, R, width=(Es[1] - Es[0]))
            if fv < 1e-7:
                out.append(x)
    return np.array(sorted(set(np.round(out, 10))))


def Rc_exact(j2, P, M, A, B, Rlo=0.05, Rhi=40.0, nscan=4000, eps=1e-9):
    """Smallest R at which the sector's level reaches the bulk band edge E = M (valid for A^2 > 2MB, M>0):
    at E = M(1-eps) both roots k^2 are negative -> det is real up to a fixed phase."""
    E = M * (1 - eps)
    Rs = np.linspace(Rlo, Rhi, nscan)

    def g(R):
        d, S, k2 = det_parts(E, j2, P, M, A, B, R)
        return d.real / (S + 1e-300) if abs(d.real) >= abs(d.imag) else d.imag / (S + 1e-300)
    vals = np.array([g(R) for R in Rs])
    for i in range(len(Rs) - 1):
        if vals[i] * vals[i + 1] < 0 and abs(vals[i]) < 0.5 and abs(vals[i + 1]) < 0.5:
            return brentq(g, Rs[i], Rs[i + 1], xtol=1e-12)
    return np.nan


def surface_depth(A, B, M):
    """Mean penetration depth <s> of the flat-surface (Jackiw-Rebbi) state, phi(s) = e^{-p1 s} - e^{-p2 s},
    B p^2 - A p + M = 0.  Closed form from the integrals of phi^2 and s phi^2."""
    disc = np.sqrt(complex(A * A - 4 * B * M))
    p1, p2 = (A + disc) / (2 * B), (A - disc) / (2 * B)
    if abs(p1 - p2) < 1e-9:                      # degenerate: phi = s e^{-p s}
        p = p1
        return float(((6 / (2 * p) ** 4) / (2 / (2 * p) ** 3)).real)
    n0 = 1 / (2 * p1) - 2 / (p1 + p2) + 1 / (2 * p2)
    n1 = 1 / (4 * p1 ** 2) - 2 / (p1 + p2) ** 2 + 1 / (4 * p2 ** 2)
    return float((n1 / n0).real)


def dirac_sphere_prediction(j2, R, A, B, M):
    """|E_j| = (A kappa / R) [ 1 + (<s> - B/A)/R ] + O(kappa^2/R^3)   (kappa = j + 1/2)"""
    kap = (j2 + 1) / 2.0
    return A * kap / R * (1 + (surface_depth(A, B, M) - B / A) / R)
