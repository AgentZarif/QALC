"""PythTB 2.x factory example for the QALC import CLI.

Run from the QALC-1.0.0 project directory:
    qalc import --provider pythtb --factory examples/pythtb_cli_factory.py:build_model \
        --k-point 0.237 --params '{"mass": 0.2}' --output outputs/pythtb-example.qalc

Install the optional dependency first:
    python -m pip install 'qalc-research-prototype[pythtb]'
"""

from __future__ import annotations


def build_model():
    """Return a periodic two-orbital PythTB model in one dimension."""
    from pythtb import Lattice, TBModel

    lattice = Lattice(
        lat_vecs=[[1.0]],
        orb_vecs=[[0.0], [0.5]],
        periodic_dirs=[0],
    )
    model = TBModel(lattice=lattice, spinful=False)
    model.set_onsite("mass", ind_i=0)
    model.set_onsite(-0.1, ind_i=1)
    model.set_hop(-0.7, 0, 1, [0])
    model.set_hop(0.25, 0, 1, [1])
    return model
