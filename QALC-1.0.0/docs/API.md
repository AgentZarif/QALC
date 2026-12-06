# QALC API reference

Start the local development service from the project root:

```bash
uvicorn main_api:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs`.

## `GET /health`

Returns service status, API version, unit convention, and supported models.

## `POST /simulate`

Returns a finite simulation report. Requests reject unknown fields and non-finite numeric values. User-supplied initial-state amplitudes are checked by the sentinel; they are not silently normalized.

### Models

| `model` | Description | Topology returned |
|---|---|---|
| `periodic_chain` | 1D periodic nearest-neighbor chain | `UNDEFINED` for the implemented 2D diagnostics |
| `mackay_peierls` | Finite 3D Mackay graph with orbital Peierls field | `UNDEFINED` for the current 2D Bott/local-marker/localizer stack |
| `surface_texture` | Adiabatically projected hopping on the outer Mackay surface | First Chern number of the real-space spinor line bundle, with explicit scope warning |

### Request fields

Values below reflect the Pydantic validation model in `main_api.py`.

| Field | Type | Default | Accepted range / meaning |
|---|---|---:|---|
| `model` | string | `periodic_chain` | One of the three model names above |
| `steps` | integer | 100 | 1–10,000 |
| `dt` | finite float | 0.05 | `0 < dt <= 1` in eV^-1 |
| `hopping_eV` | finite float | 0.1 | `0 < t <= 10` eV |
| `onsite_eV` | finite float | 0 | -100 to +100 eV |
| `n_sites` | integer | 16 | 4–256; used by `periodic_chain` |
| `lattice_spacing` | finite float | 1 | `0 < a <= 100` lattice units |
| `order` | integer | 1 | 1–3; Mackay shell order |
| `flux_density` | finite float | 0 | -10 to +10 radians per lattice-area unit in the model convention |
| `mass_offset` | finite float | 0 | -5 to +5; surface texture parameter; critical gap closures are rejected |
| `exchange_eV` | finite float | 30 | `0 < J <= 500` eV |
| `norm_tolerance` | finite float | 1e-10 | Positive sentinel threshold |
| `relative_energy_tolerance` | finite float | 1e-8 | Positive relative energy-drift threshold |
| `initial_state_real` | array of finite floats | omitted | Optional real part of initial state |
| `initial_state_imag` | array of finite floats | omitted | Optional imaginary part; must be supplied together with real part and have same length |

### Example: periodic chain

```json
{
  "model": "periodic_chain",
  "n_sites": 16,
  "hopping_eV": 0.1,
  "steps": 100,
  "dt": 0.05
}
```

### Example: finite Mackay Peierls cluster

```json
{
  "model": "mackay_peierls",
  "order": 2,
  "flux_density": 0.3,
  "hopping_eV": 0.1,
  "steps": 20,
  "dt": 0.02
}
```

The response explicitly reports the full 3D topological invariant as undefined in the current implementation.

### Example: outer-surface texture model

```json
{
  "model": "surface_texture",
  "order": 2,
  "mass_offset": 0.5,
  "exchange_eV": 30.0,
  "hopping_eV": 0.1,
  "steps": 20,
  "dt": 0.02
}
```

At the texture's gap-closing values, the API responds with HTTP 422 rather than returning an invariant for a gapless line bundle.

## Error behaviour

- HTTP 422 is returned for schema errors, invalid physical parameters, incompatible initial-state dimensions, sentinel halts, non-finite inputs, and surface-texture gap closures.
- Sentinel errors include a machine-readable code and physical/numerical reason.
- Failed reports do not include a corrupt final state.
- Successful responses are serialized with strict JSON (`NaN` and infinity are disallowed).

## Deployment warning

The API is intended for local research use. It has no authentication, authorization, rate limiting, TLS termination, durable job queue, or production resource isolation. Bind to localhost unless you add and review those controls.
