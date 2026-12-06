"""Minimal programmatic example; run after `python -m pip install -e .`."""

import numpy as np

from qalc_core import Orchestrator, Sentinel, SentinelConfig
from solvers import CayleyTightBindingSolver, periodic_chain_system


def main() -> None:
    system = periodic_chain_system(n_sites=16, hopping=0.1, lattice_spacing=1.0)
    initial_state = np.zeros(system.H.shape[0], dtype=np.complex128)
    initial_state[0] = 1.0

    solver = CayleyTightBindingSolver(system.H, initial_state)
    orchestrator = Orchestrator(
        solver,
        sentinel=Sentinel(SentinelConfig()),
        time_independent_hamiltonian=True,
    )
    report = orchestrator.run(dt=0.05, steps=100)
    if not report.completed:
        raise SystemExit(f"QALC halted after {report.steps_completed} steps: {report.reason}")
    print(f"Completed: {report.completed}")
    print(f"Steps completed: {report.steps_completed}")
    print(f"Maximum residuals: {report.max_residuals}")


if __name__ == "__main__":
    main()
