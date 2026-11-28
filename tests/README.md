# tests

Mirrors `src/`. Markers: `gpu` (needs CUDA), `slow` (> 30 s), `redteam` (adversarial; written only by the
red-team agent under tests/redteam/). CI runs everything except gpu and slow; run those locally before a PR
that touches numerics: `uv run pytest -m "gpu or slow"`.
