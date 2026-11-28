#!/usr/bin/env python3
"""Audit every decision record's scoring matrix (obstacle record OB004).

For each docs/methodology/decisions/D*.md it computes the weighted score of every option, the margin between
the chosen option and the best alternative, and how often the chosen option wins when the weights are perturbed
(20,000 Dirichlet draws centred on the default weights). Then it classifies the decision:

    clear       chosen option is the top score, margin >= 0.15, and it wins in >= 60% of perturbed weightings
    close call  chosen option is the top score but the margin or the robustness is below those limits
    override    chosen option is NOT the top score

Close calls and overrides must explain themselves in the record with a callout:
    ::: {.override title="Close call: why this one"}   or   ::: {.override title="Why we overrode the scores"}
The audit exits with status 1 if any close call or override lacks that callout, so CI and /claims catch it.

Usage:  python tools/registry/decision_audit.py [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEC = ROOT / "docs" / "methodology" / "decisions"
# The default weights used in every decision figure (tools/figures/lib/fig_decisions.py caption).
WEIGHTS = {
    "validity": 0.25,
    "defensibility": 0.20,
    "deadline": 0.20,
    "cost": 0.15,
    "ease": 0.10,
    "precedent": 0.10,
}
MARGIN_MIN = 0.15
ROBUST_MIN = 0.60
DRAWS = 20000
CONCENTRATION = 20.0
SEED = 11


def front_matter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text.split("---")[1]) or {}


def audit() -> list[dict]:
    crit = list(WEIGHTS)
    w = np.array(list(WEIGHTS.values()))
    rng = np.random.default_rng(SEED)
    wn = rng.dirichlet(CONCENTRATION * w, DRAWS)
    rows = []
    for path in sorted(DEC.glob("D*.md")):
        dec = front_matter(path).get("decision", {})
        opts = dec.get("options") or []
        names = [o["name"] for o in opts]
        chosen = dec.get("choice_option")
        if not opts or chosen not in names or any("scores" not in o for o in opts):
            rows.append({"id": dec.get("id", path.stem[:3]), "file": path.name, "status": "unscored"})
            continue
        s = np.array([[o["scores"][c] for c in crit] for o in opts], float)
        tot = s @ w
        ci = names.index(chosen)
        alt_i = int(np.argmax(np.where(np.arange(len(opts)) == ci, -np.inf, tot)))
        margin = float(tot[ci] - tot[alt_i])
        robust = float((np.argmax(wn @ s.T, axis=1) == ci).mean())
        if margin < 0:
            status = "override"
        elif margin < MARGIN_MIN or robust < ROBUST_MIN:
            status = "close call"
        else:
            status = "clear"
        text = path.read_text(encoding="utf-8")
        rows.append(
            {
                "id": dec["id"],
                "file": path.name,
                "title": dec.get("title", ""),
                "chosen": chosen,
                "chosen_score": round(float(tot[ci]), 3),
                "runner_up": names[alt_i],
                "runner_up_score": round(float(tot[alt_i]), 3),
                "margin": round(margin, 3),
                "robustness": round(robust, 3),
                "validity": float(s[ci, 0]),
                "status": status,
                "explained": "{.override" in text,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, help="also write the audit table to this JSON file")
    args = ap.parse_args()
    rows = audit()
    flagged = [r for r in rows if r["status"] in ("override", "close call")]
    missing = [r for r in flagged if not r["explained"]]
    counts = {k: sum(r["status"] == k for r in rows) for k in ("clear", "close call", "override", "unscored")}
    print(f"{len(rows)} decisions: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for r in flagged:
        mark = "ok  " if r["explained"] else "MISSING"
        print(
            f"  {mark} {r['id']} {r['status']:10s} chosen {r['chosen_score']:.2f} vs {r['runner_up_score']:.2f} "
            f"({r['runner_up'][:38]}), wins {r['robustness']:.0%} of perturbed weightings"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "weights": WEIGHTS,
                    "margin_min": MARGIN_MIN,
                    "robust_min": ROBUST_MIN,
                    "draws": DRAWS,
                    "concentration": CONCENTRATION,
                    "rows": rows,
                },
                indent=1,
            )
        )
    if missing:
        print(
            f"\n{len(missing)} flagged decision(s) need an override callout: "
            + ", ".join(r["id"] for r in missing),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
