"""Quickstart for QALC 0.9.0 class-D diagnostics."""
import numpy as np

from qalc_class_d import (
    boundary_twist_spectral_flow,
    class_d_pfaffian_parity,
    finite_size_bott_scaling,
)

parameters = {"hopping": 1.0, "chemical_potential": -2.0, "pairing": 0.5}
parity = class_d_pfaffian_parity(**parameters)
print("Four-TRIM Pfaffian parity:", parity["class_d_pfaffian_parity"])
print("Chern parity:", parity["chern_parity"])

scaling = finite_size_bott_scaling((4, 6, 8), **parameters)
for row in scaling["size_summaries"]:
    print("L=", row["linear_size"], "Bott=", row["index_mode"],
          "minimum positive energy=", row["minimum_positive_energy_median"])

twist = boundary_twist_spectral_flow(
    6, 6, np.linspace(0.0, 2.0 * np.pi, 9), direction="x", **parameters
)
print("Minimum energy in twist scan:", twist["minimum_positive_energy_over_scan"])
print("2pi periodicity residual:", twist["two_pi_periodicity_relative_residual"])
print("Scope:", twist["interpretation"])
