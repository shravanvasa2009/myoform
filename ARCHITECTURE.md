# Architecture

```
design (lattice params) ─▶ fibers (orientation tensor) ─▶ lattice (homogenized moduli)
        │                                                    │
        ▼                                                    ▼
   constraints (MEW)                         mech (sheet solver, host motion + active tension)
                                                             │ cyclic fiber stretch s(x), force f2
                                                             ▼
                                   coupling (s -> Cx43 c(s) -> conductance g ~ c^alpha -> sigma(x))
                                                             │
                                                             ▼
                          ep (monodomain bilayer, cell models, S1-S2 protocol, detector) -> f1
                                                             │
                          pipeline (run registry, HDF5 fields, Parquet scalars) ◀────┘
                                                             │
              surrogate (deep ensemble, GP) ◀── data ── opt (qNEHVI loop, baselines, stopping)
                                                             │
                     stats / uq (unit of analysis, bootstrap, Sobol) ─▶ results/*.json ─▶ board, app
```

## Modules and owners

| Package | Track | Contract (src/myoform/contracts) |
|---|---|---|
| `contracts`, `registry` | 0 | dataclasses: Design, TissueFields, StrainField, EPConfig, EPResult, SimRecord, Prediction |
| `design`, `fibers`, `lattice`, `coupling` | B | `make_design()`, `fiber_field(design, grid)`, `moduli(design)`, `conductivity(strain, fibers, params)` |
| `mech` | A | `solve_sheet(moduli, fibers, loading) -> StrainField` |
| `ep` | A | `simulate(TissueFields, EPConfig) -> EPResult` (f1 and diagnostics) |
| `pipeline` | B | `run_design(design, params, seed) -> SimRecord` |
| `surrogate` | C | `fit(table) -> Surrogate`, `Surrogate.predict(X) -> Prediction (mean, std)` |
| `opt` | C | `propose(surrogate, history, q) -> designs`, `pareto(history)` |
| `uq`, `stats` | C | `sobol(...)`, `bootstrap_ci(...)`, `cliffs_delta(...)`, `holm(...)` |
| `imaging`, `patient` | E | `load_case(path) -> Substrate`, `patient_descriptor(substrate) -> p` |
| `myoform_app` | D | reads ONNX models + results/; queues full simulations through `pipeline` |

Every public function cites its equation ID (registries/equations.yaml) and decision ID (Dxx, registries/decisions.yaml) in a
why-comment. Units: mm, ms, mV, uA/cm^2, mS/cm.
