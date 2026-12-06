"""Zero-energy class-D scattering diagnostics for finite spinless BdG samples.

Uses a wide-band Mahaux-Weidenmuller scattering matrix S=I-2i W^†
(E-H+i W W^†)^-1 W. Leads couple to the left boundary electron/hole
channels. The determinant of the reflection matrix in a Majorana basis is
reported as a class-D reflection parity only when reflection is numerically
unitary and particle-hole symmetric. A finite sample with appreciable
transmission is explicitly not assigned a reflection invariant.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse

class ScatteringError(ValueError):
    pass

def _majorana_transform(n: int) -> np.ndarray:
    eye = np.eye(n, dtype=complex)
    return np.block([[eye, eye], [-1j*eye, 1j*eye]]) / np.sqrt(2.0)

def class_d_reflection_diagnostic(hamiltonian, nx: int, ny: int, *, coupling: float = 1.0,
                                  energy: float = 0.0, tolerance: float = 1e-8) -> dict:
    """Compute left-lead reflection matrix and conditional class-D parity.

    H uses particle-first Nambu ordering and C=tau_x K. Every transverse
    boundary site contributes one electron and one hole lead channel.
    """
    if isinstance(nx, bool) or isinstance(ny, bool) or not isinstance(nx, int) or not isinstance(ny, int) or min(nx,ny)<2:
        raise ScatteringError("nx and ny must be integers >= 2")
    if not np.isfinite(coupling) or coupling <= 0 or not np.isfinite(energy) or not np.isfinite(tolerance) or tolerance<=0:
        raise ScatteringError("coupling, energy, and tolerance must be finite; coupling/tolerance positive")
    H = sparse.csr_matrix(hamiltonian, dtype=complex).toarray() if sparse.issparse(hamiltonian) else np.asarray(hamiltonian,dtype=complex)
    n=nx*ny; dim=2*n
    if H.shape != (dim,dim) or not np.all(np.isfinite(H)):
        raise ScatteringError("Hamiltonian must be a finite (2*nx*ny)-square BdG matrix")
    hres=np.linalg.norm(H-H.conj().T)/max(np.linalg.norm(H),1.0)
    tau=np.block([[np.zeros((n,n)),np.eye(n)],[np.eye(n),np.zeros((n,n))]])
    phres=np.linalg.norm(tau@H.conj()@tau+H)/max(np.linalg.norm(H),1.0)
    if hres>tolerance or phres>tolerance:
        raise ScatteringError("Hamiltonian fails Hermiticity or particle-hole symmetry checks")
    # Electron/hole channels at both ends; site ordering is y*nx+x.
    left=[y*nx for y in range(ny)]; right=[y*nx+(nx-1) for y in range(ny)]
    channel_sites=left+right+[n+i for i in left]+[n+i for i in right]
    nch=4*ny
    W=np.zeros((dim,nch),complex)
    W[channel_sites,np.arange(nch)]=np.sqrt(coupling)
    gamma=W@W.conj().T
    resolvent=np.linalg.solve((energy*np.eye(dim)-H+1j*gamma),W)
    S=np.eye(nch)-2j*W.conj().T@resolvent
    # Channel order is (eL,eR,hL,hR); regroup as (eL,hL) for reflection.
    left_channels=list(range(ny))+list(range(2*ny,3*ny))
    r=S[np.ix_(left_channels,left_channels)]
    tau_c=np.block([[np.zeros((ny,ny)),np.eye(ny)],[np.eye(ny),np.zeros((ny,ny))]])
    p_res=float(np.linalg.norm(tau_c@r.conj()@tau_c-r)/max(np.linalg.norm(r),1.0))
    full_u_res=float(np.linalg.norm(S.conj().T@S-np.eye(nch)))
    reflection_u_res=float(np.linalg.norm(r.conj().T@r-np.eye(2*ny)))
    U=_majorana_transform(ny)
    r_M=U@r@U.conj().T
    real_res=float(np.linalg.norm(r_M.imag)/max(np.linalg.norm(r_M),1.0))
    det=float(np.linalg.det(r_M).real)
    parity=int(1 if det>=0 else -1) if max(reflection_u_res,p_res,real_res)<=tolerance else None
    return {"energy":float(energy),"coupling":float(coupling),"channels":nch,
            "hermiticity_residual":float(hres),"particle_hole_hamiltonian_residual":float(phres),
            "scattering_unitarity_residual":full_u_res,"reflection_unitarity_residual":reflection_u_res,
            "scattering_particle_hole_residual":p_res,
            "majorana_reality_residual":real_res,"majorana_reflection_determinant":det,
            "reflection_parity":parity,
            "classification": "CLASS_D_REFLECTION_PARITY" if parity is not None else "UNDEFINED",
            "scope_warning":"Finite-width, finite-length, two-lead reflection diagnostic. Its parity is not automatically the 2D bulk invariant; establish length/width convergence and a bulk mobility gap before interpreting it as a thermodynamic phase label."}


def kitaev_chain_reflection_diagnostic(
    n_sites: int,
    *,
    hopping: float = 1.0,
    chemical_potential: float = 0.0,
    pairing: complex = 0.5,
    disorder_amplitude: float = 0.0,
    disorder_seed: int = 20261130,
    disorder_profile=None,
    coupling: float = 1.0,
    energy: float = 0.0,
    tolerance: float = 1.0e-8,
) -> dict:
    """Compute a two-terminal class-D reflection diagnostic for a Kitaev chain.

    The Hamiltonian is built in QALC's particle-first Nambu convention.  The
    same onsite-disorder profile can be passed to the transfer-matrix solver
    to provide a matched independent localization diagnostic.  A reflection
    parity is emitted only when the left reflection block is PHS-compatible
    and unitary to ``tolerance``.

    With the Majorana transform used here, the clean gapped convention is
    ``det(r_M)=+1`` in the trivial phase and ``-1`` in the topological phase.
    This sign is a convention-dependent representation of the 1D class-D
    Z2 invariant, not a 2D Chern number.
    """
    from qalc_bdg import BdGError, kitaev_chain_bdg

    if isinstance(n_sites, (bool, np.bool_)) or not isinstance(n_sites, (int, np.integer)) or int(n_sites) < 2:
        raise ScatteringError("n_sites must be an integer >= 2")
    n_sites = int(n_sites)
    def finite_real(value, name):
        if isinstance(value, (bool, np.bool_)):
            raise ScatteringError(f"{name} must be finite and real")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ScatteringError(f"{name} must be finite and real") from exc
        if not np.isfinite(result):
            raise ScatteringError(f"{name} must be finite and real")
        return result

    hopping = finite_real(hopping, "hopping")
    chemical_potential = finite_real(chemical_potential, "chemical_potential")
    disorder_amplitude = finite_real(disorder_amplitude, "disorder_amplitude")
    coupling = finite_real(coupling, "coupling")
    energy = finite_real(energy, "energy")
    tolerance = finite_real(tolerance, "tolerance")
    if disorder_amplitude < 0 or coupling <= 0 or tolerance <= 0:
        raise ScatteringError("disorder amplitude must be non-negative; coupling/tolerance positive")
    if abs(energy) > tolerance:
        raise ScatteringError("class-D reflection parity is a zero-energy invariant; energy must be zero")
    if isinstance(pairing, (bool, np.bool_)):
        raise ScatteringError("pairing must be finite and complex")
    try:
        delta = complex(pairing)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScatteringError("pairing must be finite and complex") from exc
    if not np.isfinite(delta.real) or not np.isfinite(delta.imag):
        raise ScatteringError("pairing must be finite and complex")
    if isinstance(disorder_seed, (bool, np.bool_)) or not isinstance(disorder_seed, (int, np.integer)):
        raise ScatteringError("disorder_seed must be an integer")

    if disorder_profile is None:
        rng = np.random.default_rng(int(disorder_seed))
        profile = (rng.uniform(-float(disorder_amplitude), float(disorder_amplitude), size=n_sites)
                   if disorder_amplitude > 0 else np.zeros(n_sites, dtype=np.float64))
    else:
        profile = np.asarray(disorder_profile, dtype=np.float64)
        if profile.shape != (n_sites,) or not np.all(np.isfinite(profile)):
            raise ScatteringError("disorder_profile must be a finite vector with shape (n_sites,)")
        if np.max(np.abs(profile), initial=0.0) > disorder_amplitude + 1.0e-12 * max(1.0, disorder_amplitude):
            raise ScatteringError("disorder_profile exceeds disorder_amplitude")

    try:
        h_sparse = kitaev_chain_bdg(
            n_sites, hopping=float(hopping), chemical_potential=float(chemical_potential),
            pairing=delta, boundary="open",
        )
    except BdGError as exc:
        raise ScatteringError(str(exc)) from exc
    H = h_sparse.toarray().astype(np.complex128, copy=False)
    indices = np.arange(n_sites)
    H[indices, indices] += profile
    H[n_sites + indices, n_sites + indices] -= profile

    dim = 2 * n_sites
    tau = np.block([[np.zeros((n_sites, n_sites)), np.eye(n_sites)],
                    [np.eye(n_sites), np.zeros((n_sites, n_sites))]])
    hres = float(np.linalg.norm(H - H.conj().T) / max(np.linalg.norm(H), 1.0))
    phres = float(np.linalg.norm(tau @ H.conj() @ tau + H) / max(np.linalg.norm(H), 1.0))
    if hres > tolerance or phres > tolerance:
        raise ScatteringError("constructed Kitaev Hamiltonian failed Hermiticity/PHS checks")

    # Lead-channel order: (electron-left, electron-right, hole-left, hole-right).
    channel_sites = [0, n_sites - 1, n_sites, 2 * n_sites - 1]
    W = np.zeros((dim, 4), dtype=np.complex128)
    W[channel_sites, np.arange(4)] = np.sqrt(float(coupling))
    gamma = W @ W.conj().T
    effective = float(energy) * np.eye(dim) - H + 1.0j * gamma
    try:
        solved = np.linalg.solve(effective, W)
    except np.linalg.LinAlgError as exc:
        raise ScatteringError("effective scattering resolvent is singular") from exc
    S = np.eye(4, dtype=np.complex128) - 2.0j * W.conj().T @ solved

    left_channels = [0, 2]
    right_channels = [1, 3]
    r = S[np.ix_(left_channels, left_channels)]
    transmission = S[np.ix_(right_channels, left_channels)]
    tau_channel = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    p_res = float(np.linalg.norm(tau_channel @ r.conj() @ tau_channel - r)
                  / max(np.linalg.norm(r), 1.0))
    full_p_res = float(np.linalg.norm(
        np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]])
        @ S.conj() @ np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]]) - S
    ) / max(np.linalg.norm(S), 1.0))
    full_u_res = float(np.linalg.norm(S.conj().T @ S - np.eye(4)))
    r_u_res = float(np.linalg.norm(r.conj().T @ r - np.eye(2)))
    U = _majorana_transform(1)
    r_m = U @ r @ U.conj().T
    real_res = float(np.linalg.norm(r_m.imag) / max(np.linalg.norm(r_m), 1.0))
    determinant = complex(np.linalg.det(r_m))
    det_unit_res = abs(abs(determinant) - 1.0)
    checks = max(r_u_res, p_res, real_res, det_unit_res)
    parity = int(1 if determinant.real >= 0.0 else -1) if checks <= tolerance else None
    clean_topological = None
    if disorder_amplitude == 0.0 and np.max(np.abs(profile), initial=0.0) <= tolerance:
        abs_t = abs(hopping)
        abs_mu = abs(chemical_potential)
        gap_closing = ((abs_t > 0.0 and abs(abs_mu - 2.0 * abs_t) <= tolerance)
                       or (abs_t == 0.0 and abs_mu <= tolerance))
        clean_gapless_without_pairing = abs(delta) == 0.0 and abs_mu < 2.0 * abs_t
        if not gap_closing and not clean_gapless_without_pairing:
            clean_topological = bool(abs_t > 0.0 and abs(delta) > 0.0 and abs_mu < 2.0 * abs_t)
    return {
        "model": "finite_spinless_kitaev_chain_class_D",
        "n_sites": n_sites,
        "hopping": float(hopping),
        "chemical_potential": float(chemical_potential),
        "pairing": {"real": float(delta.real), "imag": float(delta.imag)},
        "disorder_amplitude": float(disorder_amplitude),
        "disorder_seed": int(disorder_seed),
        "disorder_profile": [float(x) for x in profile],
        "coupling": float(coupling),
        "energy": float(energy),
        "hermiticity_residual": hres,
        "particle_hole_hamiltonian_residual": phres,
        "scattering_unitarity_residual": full_u_res,
        "scattering_particle_hole_residual": full_p_res,
        "reflection_unitarity_residual": r_u_res,
        "reflection_particle_hole_residual": p_res,
        "majorana_reality_residual": real_res,
        "majorana_reflection_determinant": determinant.real,
        "majorana_reflection_determinant_imaginary": determinant.imag,
        "determinant_modulus_residual": float(det_unit_res),
        "left_to_right_transmission_probability_frobenius": float(np.linalg.norm(transmission) ** 2),
        "reflection_parity": parity,
        "classification": "CLASS_D_1D_REFLECTION_PARITY" if parity is not None else "UNDEFINED",
        "clean_analytic_topological_criterion": clean_topological,
        "invariant_sign_convention": "+1 trivial, -1 topological for a clean gapped Kitaev chain",
        "scope_warning": (
            "Finite 1D two-terminal diagnostic. Interpret parity only when left reflection is unitary; "
            "the clean criterion is not applied to disordered chains. This is not a 2D Chern invariant."
        ),
    }
