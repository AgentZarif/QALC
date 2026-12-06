# Independent Stage 20 audit

`independent_stage20_audit.py` is deliberately separate from QALC's Stage 20 propagation helper. It re-creates the documented seeded disorder profiles, forms the Anderson transfer matrix explicitly, evaluates selected trajectories using batched QR, and re-fits all 21 longest-length weak-disorder coefficients with a seed-level bootstrap.

Run from the repository root:

```bash
python audit/independent_stage20_audit.py
```

The script requires NumPy and the preserved Stage 20 CSV files. It writes `stage20_independent_audit_results.json` beside itself. The selected independent QR sample uses the first eight seeds from each ensemble, all three wave numbers, all eight disorder amplitudes, and all three lengths (4,032 observations). The bootstrap reanalysis uses all 64 seeds for all 21 model/wave-number pairs.

The result is an independent numerical implementation check. It does not create an independent physical invariant because the Majorana and Anderson transfer matrices are exactly related by similarity.
