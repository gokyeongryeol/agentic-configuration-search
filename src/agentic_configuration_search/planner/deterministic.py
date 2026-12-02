"""Deterministic planner — a rule implementation of the cause→remedy mapping.

It is the LLM planner's fallback, the A/B control, and the fixed execution
path for the guard test (test_decision_channel). REMEDY below is the canonical
cause→remedy mapping.
"""

from __future__ import annotations

from .axes import (BASELINE, TILING_GRIDS, DatasetFacts, axis_values, merge_onto,
                   uses_disabled_axes, validate_axes)
from .gates import tiling_gate

# Error kind → (axis, value) pairs that can address it, most promising first.
# If a value equals the champion's (already on), move to the next. exemplar
# steps up none → base → fn_arm.
#
# **This is a coverage relation, not a decision rule.** The deterministic
# planner uses the order as its policy, but the LLM prompt carries the same
# relation as "this round's count per cause and the axes that target it"
# (planner.llm._digest_lines). So each list must contain everything that
# *can* address the kind, not just what to try first.
REMEDY: dict[str, tuple] = {
    # For misses, tune comes before alias — if alias eats the candidate budget
    # first, tune gets pushed out, and alias is often rejected for empty material.
    "missed": (("exemplar", "base"), ("exemplar", "fn_arm"), ("tune", True),
               ("alias", "vlm")),
    # tiling raises grid g one step at a time — a g at or below the champion's is
    # not a remedy (propose's step-up rule). The first value is the cheapest zoom.
    "missed_small": tuple(("tiling", g) for g in TILING_GRIDS),
    # below_threshold = detected but did not clear τ_c. rescorer, the direct
    # remedy, goes first; the other score-raising paths (exemplar, tune,
    # crop_classifier) are listed too.
    "below_threshold": (("rescorer", True), ("exemplar", "base"),
                        ("exemplar", "fn_arm"), ("tune", True),
                        ("crop_classifier", True)),
    # The crop classifier lowers the scores of detections with a high background
    # probability — it suppresses background FPs too (λ blend; whether to drop is
    # left to the per-class thresholds). It costs the most (classifier fit +
    # detector state swap), so it goes after the remedies without training. The
    # negative axes take a value per mining source — the cause-specific visual
    # source (background FPs → background, class confusion → gt_crop) is the next
    # variant after the general fp_crop, at the end: fp_crop covers the same
    # errors more broadly, so it is measured first, and the cause-specific source
    # follows once it is the champion or has been tried.
    "background": (("visual_negatives", "fp_crop"),
                   ("text_negatives", "background"), ("rescorer", True),
                   ("crop_classifier", True), ("visual_negatives", "background")),
    "class_confusion": (("alias", "vlm"),
                        ("crop_classifier", True),
                        ("text_negatives", "gt_crop"),
                        ("visual_negatives", "fp_crop"),
                        ("visual_negatives", "gt_crop")),
    "localization": (("tune", True),),
    "duplicate": (),          # handled by gateway's per-class folding — no proposal
    "tiling_artifact": (),    # tiling merge params are not an axis — left to human-injected candidates
}
# class_off = misses of a class the micro F threshold rule turned off. Its GT mixes
# objects with a below-threshold candidate (a score to fix), with no candidate at
# all (detection to fix) and too small to catch (size to fix) — the three remedies
# are chained in that order
REMEDY["class_off"] = tuple(dict.fromkeys(REMEDY["below_threshold"] + REMEDY["missed"]
                                          + REMEDY["missed_small"]))


def _error_ranking(diagnosis: dict) -> list[str]:
    """Sum per-kind counts from the train and holdout ("test" key) diagnoses
    into a descending list of kinds."""
    counts: dict[str, int] = {}
    for split_key in ("train", "test"):
        d = diagnosis.get(split_key) or {}
        for side in ("fn", "fp"):
            for kind, n in (d.get("summary", {}).get(side) or {}).items():
                counts[kind] = counts.get(kind, 0) + int(n)
    return [k for k, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n > 0]


ERROR_RETRIES = 1                         # times a skipped=error combination is allowed again


def tried_combos(history: list[dict]) -> set[tuple]:
    """Set of **full axes combinations** tried in previous rounds.

    Keyed by combination because it carries the champion context — an axis
    rejected under an old champion must be retryable once the champion changes.
    Only exact retries of the same combination are blocked for good. The
    runner's shared filter uses this set too. A combination that failed with
    skipped=error is not blocked until it fails ERROR_RETRIES + 1 times.
    """
    out: set[tuple] = set()
    errors: dict[tuple, int] = {}
    for entry in history:
        for c in entry.get("candidates", []):
            # rows dropped by axis retirement were not measured — the combination
            # must be proposable again once the axis reopens
            if c.get("skipped") == "axis_retired":
                continue
            keys = set()
            # requested_axes: the original request of a candidate relabelled
            # after measurement — the requested combination was tried too
            # (blocking only the corrected axes lets the same request return)
            for axes in (c.get("axes"), c.get("requested_axes")):
                if not isinstance(axes, dict):
                    continue
                try:
                    axes = validate_axes(axes)
                except ValueError:
                    pass                  # a record that does not validate — key it as-is
                keys.add(tuple(sorted(axes.items())))
            for key in keys:
                if c.get("skipped") == "error":
                    # a transient error (OOM, worker failure) is not a
                    # measurement — allow it once more and block from the second
                    # failure on (so a deterministic failure does not repeat)
                    errors[key] = errors.get(key, 0) + 1
                    if errors[key] < ERROR_RETRIES + 1:
                        continue
                out.add(key)
    return out


def carryover(history: list[dict], disabled_axes=(), disabled_values=None, *,
              facts: DatasetFacts | None = None) -> list[dict]:
    """Carry over candidates that passed the gate last round but lost to the winner.

    A round adopts one candidate (largest Δ), so the other gate passers are
    dropped even though they beat the champion. The axes such a candidate
    changed relative to the previous champion are applied on top of the **new**
    champion and returned as next-round candidates — a single increment over the
    new champion keeps attribution clean, and nothing is merged within the round
    (which would reuse holdout). Pure function of history, so resume yields the
    same candidates. Skipped when the result equals the new champion, is blocked
    by the data (facts), or turns on a disabled axis/value.

    A carried candidate is a new row (id, axes, source, rationale only) — it
    carries none of the previous row's screen fields (prescreen, tiling_f,
    fit_dev_cmp, wall_min …) and goes through the tiling prescreen, screen and
    pre-holdout fit_dev verdict afresh like a planner candidate. Only the
    lost-value prescreen leaves carried candidates out (runner._filter), but a
    carry only arises when the previous round changed the champion, so the
    ledger at that point (under the current champion) is always empty and it
    makes no difference.
    """
    if len(history) < 2:
        return []
    last, prev = history[-1], history[-2]
    base = (prev.get("champion") or {}).get("axes") or BASELINE
    try:
        champ = validate_axes((last.get("champion") or {}).get("axes") or BASELINE)
    except ValueError:
        return []
    out = []
    for c in last.get("candidates", []):
        if not c.get("gate_passed_but_lost"):
            continue
        # if an unused axis got the label corrected, carry the requested
        # increment — reading the corrected label (exemplar=none, ...) as the
        # increment would turn the new champion's axis off
        asked = c.get("requested_axes") or c.get("axes") or {}
        delta = {k: v for k, v in asked.items() if base.get(k) != v}
        try:
            # an increment merge, not an overwrite — also clears champion axes
            # tied to an axis the increment turned off
            axes = validate_axes(merge_onto(champ, delta), facts=facts)
        except ValueError:
            continue
        if not delta or axes == champ:
            continue
        if uses_disabled_axes(axes, disabled_axes, disabled_values, base=champ):
            continue
        out.append({"id": f"carry_{c['id']}", "axes": axes, "source": "carryover",
                    "rationale": f"passed the gate in round {last.get('round')} but lost "
                                 "to the adopted candidate — carried onto the new champion"})
    return out


# outcomes of a row that reached tune wiring without an arm record — the arm gate
# (a failed margin or the tripwire), a run without the wiring, an error: the runner
# records these rows separately, without the decision. With the arm record
# (row["tune"] — the decision loop.runner keeps on the arm's screened row, also when
# that row is later skipped as fit_dev_lost / fit_dev_identical) they are what
# counts as "asked" for tune_first. A request dropped
# before wiring (filters, an unmeasurable combination, the candidate cap, another
# axis's empty material) says nothing about tune and does not count
_TUNE_REACHED = {"tune_gate", "tune_deps", "error"}


def _reached_tune(row: dict) -> bool:
    return "tune" in row or row.get("skipped") in _TUNE_REACHED


def _measures_tune(axes: dict, champ: dict) -> bool:
    """Would this candidate be wired as a tune arm on top of champ (which has no
    tune) — tune on, no newly enabled crop_classifier and the champion's
    classifier kept (the same rule as loop.runner._route_detector_state)."""
    if not axes.get("tune"):
        return False
    if champ.get("crop_classifier"):
        return bool(axes.get("crop_classifier"))
    return not axes.get("crop_classifier")


def tune_first(history: list[dict], candidates: list[dict], *,
               facts: DatasetFacts | None = None, disabled_axes=(),
               disabled_values=None) -> list[dict]:
    """One tune candidate if no tune request has reached tune wiring yet — otherwise [].

    Training the detector on the dataset is the axis most likely to change the
    result, yet planners tend to try the cheap inference axes first and reach it
    only after several rounds, by which time earlier adoptions are often left
    unused or dropped once tune lands. So it is measured at the first chance
    even when the planner does not propose it — adoption is still the gate's.

    candidates are this round's other candidates, after the shared filter — if
    one of them would be measured as a tune arm, nothing is added. If a candidate
    in history asked for tune and reached tune wiring (_reached_tune — measured,
    tripwire, no wiring, error), it is not added again; a request dropped before
    that (filters, an unmeasurable combination, the candidate cap, another axis's
    empty material) does not count. Blocked cases (a disabled axis, too little
    data to train — facts, a champion that already has tune) give [] too. A pure
    function of history, so resume yields the same candidate."""
    if "tune" in disabled_axes:
        return []
    champ = ((history[-1].get("champion") or {}).get("axes") if history else None) \
        or BASELINE
    if champ.get("tune") or True not in axis_values(facts).get("tune", ()):
        return []
    for e in history:
        for c in e.get("candidates", []):
            if ((c.get("requested_axes") or c.get("axes") or {}).get("tune")
                    and _reached_tune(c)):
                return []
    if any(_measures_tune(merge_onto(champ, c.get("axes") or {}), champ)
           for c in candidates):
        return []
    try:
        axes = validate_axes(merge_onto(champ, {"tune": True}), facts=facts)
    except ValueError:
        return []
    if uses_disabled_axes(axes, disabled_axes, disabled_values, base=champ):
        return []
    return [{"id": "tune_first", "axes": axes, "source": "rule",
             "rationale": "no tune request has been measured yet — measured at the first chance "
                          "(search.tune_first)"}]


def propose(history: list[dict], diagnosis: dict, *,
            max_candidates: int = 3, disabled_axes=(),
            disabled_values=None, facts: DatasetFacts | None = None) -> dict:
    """Candidates that each raise one axis from the champion's axes — single
    increments with clean attribution.

    Returns: {"planner": "deterministic", "candidates": [...]}. When the mapping is
    exhausted the candidates are empty and the round is an empty round — the run
    stops on saturation.empty_rounds (to continue, raise the saturation limits and
    resume with candidates.yaml — resume restores the counters from the history
    tail). disabled_axes / disabled_values (per-run bans) are
    excluded from remedies.
    """
    disabled_values = disabled_values or {}
    champion = validate_axes(
        (history[-1].get("champion", {}).get("axes") if history else None) or BASELINE)
    tried = tried_combos(history)
    gate = tiling_gate(history)

    def _applicable(kind) -> list[dict]:
        out = []
        for axis, value in REMEDY.get(kind, ()):
            if axis in disabled_axes or value in disabled_values.get(axis, ()):
                continue                      # banned axis/value — do not propose at all
            if champion.get(axis) == value:
                continue
            # exemplar step-up rule: fn_arm only after base
            if axis == "exemplar" and value == "fn_arm" \
                    and champion["exemplar"] == "none":
                continue
            # tiling step-up rule: only grids larger than the adopted one
            if axis == "tiling" and champion["tiling"] and value <= champion["tiling"]:
                continue
            try:
                axes = validate_axes({**champion, axis: value},
                                     facts=facts)
            except ValueError:
                continue                      # dependency rule violated (e.g. negatives without
                                              # exemplars, gt_crop on a single class, tune whose
                                              # training would be skipped — DatasetFacts)
            if tuple(sorted(axes.items())) in tried:
                continue                      # block only exact retries of the same combination
            if axis == "tiling" and gate.block(axes):
                continue                      # fold gate (planner.gates) — the runner blocks it too
            out.append({"axes": axes, "remedy": f"{kind}:{axis}={value}",
                        "rationale": f"{axis} axis remedy for {kind} errors"})
        return out

    # Pick **interleaved** across kinds — if the dominant kind's remedy list
    # took the whole budget, the next kind's top remedy (usually more
    # promising) would be crowded out. Go round by round from depth 0 (each
    # kind's top remedy).
    ranked = _error_ranking(diagnosis)
    per_kind = [(k, _applicable(k)) for k in ranked]
    candidates: list[dict] = []
    seen: set[tuple] = set()
    max_depth = max((len(lst) for _, lst in per_kind), default=0)
    for depth in range(max_depth):
        for _kind, lst in per_kind:
            if depth >= len(lst):
                continue
            c = lst[depth]
            key = tuple(sorted(c["axes"].items()))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(c)
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break
    # ids are cand_<i> like the LLM planner's (the loop adds the r<round>_ prefix) — the
    # material and arm folder names are the id as is. The remedy (kind:axis=value) stays
    # in the history row as remedy
    candidates = [{"id": f"cand_{i}", **c} for i, c in enumerate(candidates)]
    return {"planner": "deterministic", "candidates": candidates}
