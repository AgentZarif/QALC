"""Reproducible Stage 13 two-lead class-D reflection audit.

This is a diagnostic comparison, not a thermodynamic phase-diagram claim.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from qalc_superconducting_topology import chiral_pwave_square_lattice
from qalc_scattering import class_d_reflection_diagnostic

def run_stage13(output_dir: str | Path = "data/stage13") -> dict:
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for nx,ny in ((8,3),(12,3)):
        for mu,label in ((-6.0,"trivial"),(-2.0,"chern_nontrivial_clean")):
            for seed in (11,23,37):
                model=chiral_pwave_square_lattice(nx,ny,boundary="open",chemical_potential=mu,
                    disorder_amplitude=0.15,disorder_seed=seed)
                result=class_d_reflection_diagnostic(model.hamiltonian,nx,ny,coupling=1.0)
                rows.append({"nx":nx,"ny":ny,"mu":mu,"clean_regime_label":label,"seed":seed,
                    "reflection_parity":result["reflection_parity"],
                    "reflection_unitarity_residual":result["reflection_unitarity_residual"],
                    "full_scattering_unitarity_residual":result["scattering_unitarity_residual"],
                    "phs_residual":result["scattering_particle_hole_residual"],
                    "majorana_reality_residual":result["majorana_reality_residual"],
                    "majorana_reflection_determinant":result["majorana_reflection_determinant"]})
    with (out/"stage13_reflection_ensemble.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report={"stage":13,"name":"two-lead class-D reflection audit","samples":len(rows),
      "defined_reflection_parities":sum(r["reflection_parity"] is not None for r in rows),
      "undefined_due_to_nonunitary_reflection":sum(r["reflection_parity"] is None for r in rows),
      "max_full_scattering_unitarity_residual":max(r["full_scattering_unitarity_residual"] for r in rows),
      "max_particle_hole_residual":max(r["phs_residual"] for r in rows),
      "rows":rows,
      "interpretation":"The full two-lead scattering matrix is unitary and particle-hole symmetric. A left reflection parity is assigned only when the reflection block itself is unitary; finite transmission makes it undefined. The chiral p-wave regime may support edge-mediated transmission, so this finite-strip diagnostic is not assumed to reproduce the 2D Chern number.",
      "status":"NUMERICAL_DIAGNOSTIC_ONLY"}
    (out/"stage13_reflection_audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report

if __name__=="__main__":
    print(json.dumps(run_stage13(),indent=2))
