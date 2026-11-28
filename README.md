# Myoform

**Inverse Design of Arrhythmia-Resistant Scaffold Architecture for Engineered Heart Tissue**

Engineered heart tissue (EHT) patches can strengthen an infarcted heart, but grafts can also trigger
reentrant arrhythmias. Myoform asks which printed-scaffold fiber architecture lowers that risk while still
transmitting contractile force. It simulates the chain scaffold lattice -> cell fiber field -> patch
mechanics -> strain-regulated connexin-43 (Cx43) gap-junction coupling -> conductivity tensor ->
monodomain electrophysiology on a graft-on-host bilayer with scar -> S1-S2 inducibility and force, then
searches the design space with a deep-ensemble surrogate and multi-objective Bayesian optimization
(qNEHVI), and ships the result as an offline Windows app for tissue engineers.

> Computational study. The strain -> Cx43 coupling law is extrapolated from neonatal rat monolayer data
> and is swept over a wide range (including a reversed sign) in the sensitivity analysis.

## Reproduce

```text
uv sync                                   # exact versions from uv.lock
uv run python reproduce.py --check        # re-derive every number in results/ from the run records
uv run pytest                             # fast tests (GPU and slow tests: -m gpu / -m slow)
```

## Layout

| Path | What |
|---|---|
| `src/myoform/` | simulator, coupling, surrogate, optimizer, statistics (see ARCHITECTURE.md) |
| `src/myoform_app/` | Windows desktop app (PySide6 + PyVista) |
| `registries/` | single source of truth: parameters, equations, experiments, hypotheses and thresholds, claims, references |
| `verify/` | verification against external benchmarks (N-version, analytic mechanics, Zhuang 2000) |
| `experiments/` | run specifications, one per experiment in `registries/experiments.yaml` |
| `results/` | numbers and figures written only by code, each with a run ID and git hash |
| `models/` | exported surrogate models (ONNX) with a manifest |

Pre-registration: hypotheses and thresholds will be frozen with git tag `prereg-v1` before production runs.

## AI use

Built with Claude Code under owner-written specifications and rules; commits carry a Co-Authored-By
trailer. See the AI-use disclosure on the project board.
