"""Small, reproducible Stage 12 transfer-matrix example."""
from qalc_transfer_matrix import (
    chiral_pwave_transfer_matrix_lyapunov,
    clean_strip_bloch_gap,
)


if __name__ == "__main__":
    result = chiral_pwave_transfer_matrix_lyapunov(
        transverse_width=3,
        hopping=1.0,
        chemical_potential=-1.5,
        pairing=0.5,
        energy=0.0,
        disorder_amplitude=0.5,
        seed=29,
        iterations=1500,
        burn_in=200,
    )
    clean_gap = clean_strip_bloch_gap(
        transverse_width=3,
        hopping=1.0,
        chemical_potential=-1.5,
        pairing=0.5,
        mesh_size=2001,
    )
    print("smallest positive Lyapunov exponent:", result["smallest_positive_lyapunov_exponent"])
    print("quasi-1D localization length:", result["quasi_1d_localization_length"])
    print("normalized localization length:", result["normalized_localization_length_xi_over_width"])
    print("zero-energy exponent-pairing residual:", result["zero_energy_exponent_pairing_residual"])
    print("clean finite-width positive-energy gap:", clean_gap["minimum_positive_energy_sampled"])
    print(result["scope_warning"])
