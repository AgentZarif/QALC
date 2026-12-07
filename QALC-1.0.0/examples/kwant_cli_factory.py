"""Kwant finite-system factory example for the QALC import CLI.

Run from the QALC-1.0.0 project directory:
    qalc import --provider kwant --factory examples/kwant_cli_factory.py:build_model \
        --output outputs/kwant-example.qalc

Install Kwant in the optional conda environment:
    conda env create -f environment-kwant.yml
"""

from __future__ import annotations


def build_model():
    """Return a finalized two-site single-orbital Kwant chain."""
    import kwant

    lattice = kwant.lattice.chain(norbs=1)
    builder = kwant.Builder()
    builder[lattice(0)] = 0.3
    builder[lattice(1)] = -0.2
    builder[lattice.neighbors()] = -1.0
    return builder.finalized()
