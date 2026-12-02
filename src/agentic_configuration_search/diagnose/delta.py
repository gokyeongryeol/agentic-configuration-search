"""How the diagnosis changed across a champion change — material for the planner
prompt's "Error shift" block.

The diagnosis of round r is computed from the champion **at the start** of round r
(loop.runner). If round r adopted, round r+1's diagnosis belongs to the new
champion, so the difference of the two is how that adoption changed the errors —
the F before and after alone do not show what it fixed and what it broke.

Only the aggregates (summary, per_class) are compared. The holdout diagnosis is
anonymized aggregates by design, and the train split's individual error lists
(fp/fn) belong to sample selection (diagnose.sample). Counts are taken at each
champion's own thresholds (τ).
"""

from __future__ import annotations

SPLITS = ("train", "test")       # stored keys — "test" is the holdout diagnosis's legacy name
SIDES = ("fn", "fp")


def _count(kinds: dict | None) -> int:
    return sum(int(n) for n in (kinds or {}).values())


def _split_delta(b: dict, a: dict) -> dict:
    kinds = {}
    for side in SIDES:
        bs = (b.get("summary") or {}).get(side) or {}
        as_ = (a.get("summary") or {}).get(side) or {}
        moved = {k: [int(bs.get(k, 0)), int(as_.get(k, 0))]
                 for k in sorted(set(bs) | set(as_))
                 if int(bs.get(k, 0)) != int(as_.get(k, 0))}
        if moved:
            kinds[side] = moved
    classes = {}
    bp, ap = b.get("per_class") or {}, a.get("per_class") or {}
    for name in sorted(set(bp) & set(ap)):
        row = {}
        for side in SIDES:
            nb, na = _count(bp[name].get(side)), _count(ap[name].get(side))
            if nb != na:
                row[side] = [nb, na]
        mb, ma = bp[name].get("miss_rate"), ap[name].get("miss_rate")
        if mb is not None and ma is not None and mb != ma:
            row["miss_rate"] = [mb, ma]
        if row:
            classes[name] = row
    out = {}
    if kinds:
        out["kinds"] = kinds
    if classes:
        out["classes"] = classes
    return out


def diagnosis_delta(before: dict | None, after: dict | None) -> dict:
    """{split: {"kinds": {side: {kind: [before, after]}},
               "classes": {name: {"fn"|"fp": [before, after], "miss_rate": [before, after]}}}}.

    Only what changed is carried — a split with no change is left out. A split
    whose image count differs did not count the same thing, so it is not compared
    and is recorded as {"incomparable": True} (kept apart from "nothing changed")."""
    out = {}
    for split in SPLITS:
        b, a = (before or {}).get(split), (after or {}).get(split)
        if not isinstance(b, dict) or not isinstance(a, dict):
            continue
        if b.get("n_images") != a.get("n_images"):
            out[split] = {"incomparable": True}
            continue
        d = _split_delta(b, a)
        if d:
            out[split] = d
    return out
