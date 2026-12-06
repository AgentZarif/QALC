"""Explicit site-major basis bookkeeping for QALC lattice models.

A SiteBasis separates the number of geometric sites from the internal states
attached to each site.  The global index convention is site-major:

    index(site, internal) = site * n_internal + internal_index

Optional spin pairs identify local internal-state pairs on which the standard
spin-1/2 operators act.  A basis can represent spin, orbitals, or both without
requiring downstream code to hard-code index arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy import sparse


class BasisError(ValueError):
    """Raised for invalid basis definitions or basis-index operations."""


def _positive_integer(value: int, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise BasisError(f"{label} must be a positive integer")
    return int(value)


@dataclass(frozen=True, init=False)
class SiteBasis:
    """A uniform internal-state basis attached to each finite geometry site."""

    _n_sites: int
    _internal_labels: tuple[str, ...]
    _spin_pairs: tuple[tuple[int, int], ...]

    def __init__(
        self,
        n_sites: int,
        internal_labels: Sequence[str] = ("state",),
        *,
        spin_pairs: Sequence[tuple[int, int]] = (),
    ) -> None:
        clean_n_sites = _positive_integer(n_sites, "n_sites")
        if isinstance(internal_labels, str):
            raise BasisError("internal_labels must be a sequence of labels, not one string")
        try:
            labels = tuple(internal_labels)
        except TypeError as exc:
            raise BasisError("internal_labels must be a non-empty sequence of strings") from exc
        if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise BasisError("internal_labels must contain non-empty strings")
        labels = tuple(label.strip() for label in labels)
        if len(set(labels)) != len(labels):
            raise BasisError("internal_labels must be unique")

        clean_pairs: list[tuple[int, int]] = []
        used: set[int] = set()
        try:
            raw_pairs = tuple(spin_pairs)
        except TypeError as exc:
            raise BasisError("spin_pairs must be a sequence of pairs of internal indices") from exc
        for pair in raw_pairs:
            try:
                pair_values = tuple(pair)
            except TypeError as exc:
                raise BasisError("each spin pair must contain exactly two internal indices") from exc
            if len(pair_values) != 2:
                raise BasisError("each spin pair must contain exactly two internal indices")
            up, down = pair_values
            for index in (up, down):
                if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
                    raise BasisError("spin-pair indices must be integers")
                if index < 0 or index >= len(labels):
                    raise BasisError("spin-pair index is outside the internal basis")
            up, down = int(up), int(down)
            if up == down:
                raise BasisError("spin-up and spin-down indices must differ")
            if up in used or down in used:
                raise BasisError("spin pairs must be disjoint")
            used.update((up, down))
            clean_pairs.append((up, down))

        object.__setattr__(self, "_n_sites", clean_n_sites)
        object.__setattr__(self, "_internal_labels", labels)
        object.__setattr__(self, "_spin_pairs", tuple(clean_pairs))

    @property
    def n_sites(self) -> int:
        return self._n_sites

    @property
    def internal_labels(self) -> tuple[str, ...]:
        return self._internal_labels

    @property
    def n_internal(self) -> int:
        return len(self._internal_labels)

    @property
    def dimension(self) -> int:
        return self._n_sites * self.n_internal

    @property
    def spin_pairs(self) -> tuple[tuple[int, int], ...]:
        return self._spin_pairs

    def internal_index(self, state: str | int) -> int:
        """Resolve an internal-state label or index."""
        if isinstance(state, str):
            try:
                return self._internal_labels.index(state)
            except ValueError as exc:
                raise BasisError(f"unknown internal state {state!r}") from exc
        if isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer)):
            raise BasisError("internal state must be a label or integer index")
        index = int(state)
        if index < 0 or index >= self.n_internal:
            raise BasisError("internal state index is outside the basis")
        return index

    def index(self, site: int, internal: str | int = 0) -> int:
        """Return the global site-major index for a site/internal-state pair."""
        if isinstance(site, (bool, np.bool_)) or not isinstance(site, (int, np.integer)):
            raise BasisError("site index must be an integer")
        site_index = int(site)
        if site_index < 0 or site_index >= self.n_sites:
            raise BasisError("site index is outside the geometry")
        return site_index * self.n_internal + self.internal_index(internal)

    def decode(self, global_index: int) -> tuple[int, str]:
        """Return ``(site, internal_label)`` for a global basis index."""
        if isinstance(global_index, (bool, np.bool_)) or not isinstance(global_index, (int, np.integer)):
            raise BasisError("global basis index must be an integer")
        value = int(global_index)
        if value < 0 or value >= self.dimension:
            raise BasisError("global basis index is outside the basis")
        site, internal = divmod(value, self.n_internal)
        return site, self._internal_labels[internal]

    def indices_for_site(self, site: int) -> tuple[int, ...]:
        """Return all global basis indices belonging to one site."""
        if isinstance(site, (bool, np.bool_)) or not isinstance(site, (int, np.integer)):
            raise BasisError("site index must be an integer")
        site_index = int(site)
        if site_index < 0 or site_index >= self.n_sites:
            raise BasisError("site index is outside the geometry")
        start = site_index * self.n_internal
        return tuple(range(start, start + self.n_internal))


def spinful_basis(n_sites: int) -> SiteBasis:
    """Construct one spin-1/2 degree of freedom per site, ordered up then down."""
    return SiteBasis(n_sites, ("up", "down"), spin_pairs=((0, 1),))


def orbital_spin_basis(n_sites: int, orbitals: Sequence[str]) -> SiteBasis:
    """Construct an orbital × spin product basis with one spin pair per orbital."""
    if isinstance(orbitals, str):
        raise BasisError("orbitals must be a sequence of labels, not one string")
    try:
        orbital_labels = tuple(orbitals)
    except TypeError as exc:
        raise BasisError("orbitals must be a non-empty sequence of labels") from exc
    if not orbital_labels or any(not isinstance(label, str) or not label.strip() for label in orbital_labels):
        raise BasisError("orbitals must be non-empty strings")
    orbital_labels = tuple(label.strip() for label in orbital_labels)
    if len(set(orbital_labels)) != len(orbital_labels):
        raise BasisError("orbital labels must be unique")
    labels: list[str] = []
    pairs: list[tuple[int, int]] = []
    for orbital in orbital_labels:
        up = len(labels)
        labels.extend((f"{orbital}|up", f"{orbital}|down"))
        pairs.append((up, up + 1))
    return SiteBasis(n_sites, labels, spin_pairs=pairs)


def spin_operator(
    basis: SiteBasis,
    component: str,
    *,
    hbar: float = 1.0,
) -> sparse.csr_matrix:
    """Return the total local spin operator Sx, Sy, or Sz in CSR form.

    The operator is a direct sum over every site's declared spin pair.  For an
    orbital×spin basis it is also a sum over orbitals, with no cross-orbital
    spin mixing.  The convention is S = hbar * sigma / 2.
    """
    if not isinstance(basis, SiteBasis):
        raise TypeError("basis must be a SiteBasis")
    if not isinstance(component, str) or component not in {"x", "y", "z"}:
        raise ValueError("component must be one of 'x', 'y', or 'z'")
    if isinstance(hbar, (bool, np.bool_)):
        raise ValueError("hbar must be finite and strictly positive")
    try:
        scale = float(hbar)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("hbar must be finite and strictly positive") from exc
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("hbar must be finite and strictly positive")
    if not basis.spin_pairs:
        raise BasisError("this basis has no declared spin pairs")

    half = 0.5 * scale
    rows: list[int] = []
    cols: list[int] = []
    data: list[complex] = []
    for site in range(basis.n_sites):
        offset = site * basis.n_internal
        for up, down in basis.spin_pairs:
            i, j = offset + up, offset + down
            if component == "x":
                rows.extend((i, j))
                cols.extend((j, i))
                data.extend((half, half))
            elif component == "y":
                rows.extend((i, j))
                cols.extend((j, i))
                data.extend((-1j * half, 1j * half))
            else:
                rows.extend((i, j))
                cols.extend((i, j))
                data.extend((half, -half))
    return sparse.coo_matrix(
        (np.asarray(data, dtype=np.complex128), (rows, cols)),
        shape=(basis.dimension, basis.dimension),
        dtype=np.complex128,
    ).tocsr()
