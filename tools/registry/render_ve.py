#!/usr/bin/env python3
"""Render validation (V01-V16) and experiment (E01-E12) mini-PDF sources from
docs/methodology/_ve_specs.yaml plus registries/criteria.yaml and registries/experiments.yaml.

    python tools/registry/render_ve.py && python tools/docs/build_docs.py docs/methodology/validation docs/methodology/experiments
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from common.paths import registries_dir

ROOT = Path(__file__).resolve().parents[2]
SPEC = yaml.safe_load((ROOT / "docs/methodology/_ve_specs.yaml").read_text())
CRIT = yaml.safe_load((registries_dir() / "criteria.yaml").read_text())
EXPS = yaml.safe_load((registries_dir() / "experiments.yaml").read_text())


def slug(s: str, limit: int = 34) -> str:
    """Filename slug cut at a word boundary (keeps names readable in Explorer)."""
    import re

    words = [
        w
        for w in re.sub(r"[^a-z0-9]+", " ", s.lower()).split()
        if w not in {"the", "a", "of", "do", "our", "at"}
    ]
    out = ""
    for w in words:
        if len(out) + len(w) + 1 > limit:
            break
        out = f"{out}_{w}" if out else w
    return out or "doc"


def fig_md(figs):
    return "\n\n".join(f"![{cap}]({path}){{width=82%}}" for path, cap in figs)


def render_v(vid: str, v: dict) -> str:
    acc = CRIT["validation_acceptance"].get(vid, "see 00_Methodology")
    method = "\n".join(f"{i}. {m}" for i, m in enumerate(v["method"], 1))
    q, a = v["judge"]
    return f"""---
title: "{vid} · {v["title"]}"
subtitle: "{v["subtitle"]}"
series: "Myoform Methodology · Validation"
docid: "{vid}"
meta: "Credibility rung: {v["rung"]} · Acceptance from registries/criteria.yaml"
---

::: {{.keyidea title="What this proves"}}
{v["proves"]}
:::

# Where it sits

**Rung:** {v["rung"]}. See the credibility ladder in `00_Methodology` (validation strategy) and decision D41.

# Method

{method}

{fig_md(v.get("figures", []))}

# Acceptance threshold (pre-registered)

::: {{.decision title="Pass if"}}
{acc}
:::

# How to read the result

{v["read"]}

# What a failure would mean, and what we do

::: {{.warning title="If it fails"}}
{v["failure"]}
:::

# Result

::: {{.verify title="Filled in during Phase 2"}}
Result: `{{{{result:{vid.lower()}.summary}}}}`, written automatically from `results/` by the board renderer. Until then this section stays empty by design (no hand-typed numbers).
:::

::: {{.incode title="Where this lives"}}
`{v["code"]}`
:::

::: {{.judge title="Judge: '{q}'"}}
"{a}"
:::

# Sources

{v["sources"]}
"""


def render_e(eid: str, e: dict) -> str:
    reg = EXPS[eid]
    proc = "\n".join(f"{i}. {m}" for i, m in enumerate(e["procedure"], 1))
    hyps = ", ".join(reg.get("hypotheses", []))
    hyp_rows = "\n".join(
        f"- **{h}:** {CRIT['hypotheses'][h]['statement']}  \n  *Pass if:* {CRIT['hypotheses'][h]['threshold']}"
        for h in reg.get("hypotheses", [])
    )
    if not hyp_rows:
        hyp_rows = "None. This experiment is **exploratory** (D70, D72): it is reported descriptively with intervals and carries no pass/fail threshold or hypothesis claim."
    dvs = ", ".join(reg.get("dependent_variables", [])) or "see procedure"
    return f"""---
title: "{eid} · {reg["title"]}"
subtitle: "{reg.get("purpose", "")}"
series: "Myoform Methodology · Experiments"
docid: "{eid}"
meta: "Tier: {reg.get("tier", "")} · Tests: {hyps}"
---

# Purpose

{reg.get("purpose", "")}

# Hypotheses tested (pre-registered)

{hyp_rows}

# Design

| Element | Specification |
|-----------|----------------------------------------------|
| Independent variable | {reg.get("independent_variable", "see procedure")} |
| Dependent variables | {dvs} |
| Controls | {reg.get("controls", "all controlled variables fixed per registries/parameters.yaml")} |
| Unit and n | {reg.get("n", "see procedure")} |
| Analysis | {reg.get("analysis", "")} |

# Procedure

{proc}

{fig_md(e.get("figures", []))}

# Where it appears on the board

{e.get("board_use", "")}

# Results

::: {{.verify title="Filled in during Phase 2"}}
Results are rendered from `results/{eid.lower()}*.json` by `tools/board/render.py`. No hand-typed numbers.
:::

::: {{.incode title="Where this lives"}}
`experiments/{eid.lower()}_*.yaml` (run config), `results/{eid.lower()}*.json` (outputs), analysis in `src/myoform/stats/`.
:::
"""


def main() -> None:
    vdir = ROOT / "docs/methodology/validation"
    edir = ROOT / "docs/methodology/experiments"
    vdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)
    for d in (vdir, edir):  # sources are generated: clear stale ones (and their builds)
        for f in list(d.glob("[VE][0-9][0-9]_*.md")) + list(d.glob("pdf/*")) + list(d.glob("docx/*")):
            f.unlink()
    for vid, v in SPEC["validation"].items():
        (vdir / f"{vid}_{slug(v['title'])}.md").write_text(render_v(vid, v))
    for eid, e in SPEC["experiments"].items():
        (edir / f"{eid}_{slug(EXPS[eid]['title'])}.md").write_text(render_e(eid, e))
    print(f"rendered {len(SPEC['validation'])} validation and {len(SPEC['experiments'])} experiment sources")


if __name__ == "__main__":
    main()
