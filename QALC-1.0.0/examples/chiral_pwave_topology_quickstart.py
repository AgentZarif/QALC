"""Small reproducible 2D chiral p-wave topology example for QALC 0.8.7."""
from qalc_superconducting_topology import (
    bdg_bott_index,
    bdg_subgap_edge_diagnostics,
    chiral_pwave_bulk_topology,
    chiral_pwave_square_lattice,
)

parameters = {"hopping": 1.0, "chemical_potential": -2.0, "pairing": 0.5}
bulk = chiral_pwave_bulk_topology(**parameters, mesh_size=31)
torus = chiral_pwave_square_lattice(8, 8, **parameters, boundary="periodic")
bott = bdg_bott_index(torus.hamiltonian, torus.coordinates, 8, 8)
flake = chiral_pwave_square_lattice(8, 8, **parameters, boundary="open")
edge = bdg_subgap_edge_diagnostics(
    flake.hamiltonian, flake.coordinates,
    bulk["minimum_positive_quasiparticle_energy"],
)

print("Bulk FHS Chern:", bulk["chern_number"])
print("Finite-torus Bott:", bott.index, "defined:", bott.defined)
print("Open-flake subgap states:", edge["in_gap_state_count"])
print("Mean edge weight:", edge["mean_edge_weight"])
print("Interpretation:", edge["interpretation"])
