"""Holdout evaluation — τ_c estimation, the decision metric F(β) (objective), adoption gate.

τ_c is the **single channel estimated on the holdout** (the explicit exception
to the materials-purity guard — tests/test_materialize_purity.py). The field is
named `tau_test`; the split it refers to is the holdout.
Adoption and saturation are decided by a paired bootstrap CI over the records
produced here.

The holdout is read only **after** the setting has been fixed by screen
(fit_dev). It changes only τ and the adoption decision, never the materials.
"""

from __future__ import annotations

import logging

from ..core import metrics
from ..fitting.materials import Materials
from .runner import chosen_groups, infer_for_groups, setting_records

log = logging.getLogger(__name__)


def refine_thresholds(cfg, floor_recs: list[dict], thresholds: dict[int, float],
                      cat_ids) -> dict[int, float]:
    """Refine the per-class F(β)-max τ for the decision metric (cfg.objective) when
    `search.tau_refine` is on; otherwise return them as is. Holdout scoring
    (tau_test), screen (fit_dev) and the rescorer all go through this — both sides
    of a comparison must use one rule.

    - micro: micro F(β) coordinate ascent (core.metrics.refine_micro_thresholds) —
      a class whose FPs drag the total down is turned off.
    - macro: the per-class τ is already optimal and stays; only a class with F = 0
      is turned off (core.metrics.refine_macro_thresholds)."""
    if not (cfg.search.tau_refine and thresholds):
        return thresholds
    if cfg.objective == "macro":
        return metrics.refine_macro_thresholds(floor_recs, thresholds,
                                               iou_thr=cfg.detector.iou_threshold,
                                               beta=cfg.beta)
    return metrics.refine_micro_thresholds(
        floor_recs, thresholds, [int(c) for c in cat_ids],
        iou_thr=cfg.detector.iou_threshold, beta=cfg.beta,
        max_candidates=cfg.search.max_threshold_candidates,
        min_gain=cfg.search.tau_tolerance)


def setting_thresholds(cfg, floor_recs: list[dict], class_ids, cat_ids) -> dict[int, float]:
    """A setting's per-class τ — the per-class F(β)-max
    (core.metrics.estimate_f_beta_threshold), refined by refine_thresholds."""
    thresholds: dict[int, float] = {}
    for cid in class_ids:
        thr, _f1 = metrics.estimate_f_beta_threshold(
            floor_recs, int(cid), floor=cfg.query.threshold_floor,
            max_candidates=cfg.search.max_threshold_candidates,
            iou_thr=cfg.detector.iou_threshold, beta=cfg.beta,
            tol=cfg.search.tau_tolerance)
        thresholds[int(cid)] = thr
    return refine_thresholds(cfg, floor_recs, thresholds, cat_ids)


def score_setting(cfg, client, split, ontology, setting: dict,
                  materials: Materials, *,
                  return_embeddings: bool = False) -> dict:
    """Infer the setting on `split` → re-estimate thresholds on that split → the decision metric F(β).

    The thresholds carried in per_class (used for fit_dev scoring) are
    **discarded**; thresholds are re-estimated on the target split
    (setting_thresholds). Applied to the holdout, these are `tau_test`.
    """
    per_class = setting["per_class"]
    if not per_class:
        raise ValueError("empty setting — screen adopted no classes")
    grid = {c["config_id"]: c for c in setting["configs"]}
    image_paths = [split.image_path(e) for e in split.images]
    groups = chosen_groups(per_class)
    passes = infer_for_groups(cfg, client, groups, grid, ontology,
                              image_paths, materials,
                              return_embeddings=return_embeddings)
    floor_recs, _ = setting_records(split, image_paths, passes, groups,
                                    thresholds=None)
    thresholds = setting_thresholds(cfg, floor_recs, list(per_class),
                                    [c.id for c in ontology.classes])
    _, records = setting_records(split, image_paths, passes, groups,
                                 thresholds=thresholds)
    cat_ids = [c.id for c in ontology.classes]
    iou = cfg.detector.iou_threshold
    score = float(metrics.records_objective_f(records, cat_ids, iou, beta=cfg.beta,
                                              objective=cfg.objective))
    per_class_prf = {cid: metrics.class_prf_at(records, cid, 0.0, iou, cfg.beta)
                     for cid in cat_ids}
    return {"thresholds": thresholds, "objective_f": score,
            "per_class_prf": per_class_prf,
            "records": records, "floor_records": floor_recs}


def evaluate_on_holdout(cfg, client, test_split, ontology, setting: dict,
                     materials: Materials) -> dict:
    """Infer the fixed setting on the holdout (test_split is the holdout split) →
    estimate `tau_test` → the decision metric F(β)."""
    out = score_setting(cfg, client, test_split, ontology, setting, materials)
    out["tau_test"] = out.pop("thresholds")
    return out


def objective_stat(cat_ids: list[int], iou_thr: float, beta: float = 1.0,
                   objective: str = "micro"):
    """Statistic factory for bootstrap_ci — re-matches the records each time and
    gives the decision metric (the gate gives the same value from reused counts —
    tests/test_metrics_counts.py)."""
    def stat(records: list[dict]) -> float:
        return metrics.records_objective_f(records, cat_ids, iou_thr, beta=beta,
                                           objective=objective)
    return stat


def gate(champion_records: list[dict], candidate_records: list[dict], *,
         cat_ids: list[int], iou_thr: float, margin: float,
         min_delta: float = 0.0, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
         beta: float = 1.0, objective: str = "micro") -> dict:
    """Adoption gate — adopt only if the paired-bootstrap one-sided lower bound
    of Δ decision-metric F(β) (objective: micro|macro) is ≥ margin, Δ > 0 and Δ ≥ min_delta. Otherwise the champion
    stays, unchanged.

    min_delta bounds the point estimate Δ itself — a noise-level gain (Δ ≈
    +0.001) with its lower bound stuck at 0 must not change the champion and
    reset the ledger and fold records. saturation already counts such an
    adoption as stagnant (lo ≤ ε).

    Both record lists must cover **the same holdout images in the same order**
    (paired) — metrics.bootstrap_ci raises on a length mismatch.
    """
    # One-sided — the gate only asks "lower bound ≥ margin". A two-sided bound (alpha/2)
    # halves the effective significance level and rejects real gains.
    # Count image × class (tp, fp, fn) once — re-matching on every resample makes
    # one gate n_boot times the matching. The decision metric is set by the image
    # sum of these counts, so it equals re-matching the records
    # (metrics.objective_f_counts)
    if len(champion_records) != len(candidate_records):
        raise ValueError(f"records length mismatch: {len(champion_records)} vs "
                         f"{len(candidate_records)} — a paired comparison requires "
                         "the same image set")
    out = metrics.bootstrap_ci(metrics.image_class_counts(champion_records, cat_ids, iou_thr),
                               metrics.image_class_counts(candidate_records, cat_ids, iou_thr),
                               lambda rows: metrics.objective_f_counts(rows, beta, objective),
                               n_boot=n_boot, seed=seed, alpha=alpha,
                               tail="lower")
    # Adopt when the lower bound is **≥** margin and the point estimate is a
    # real improvement. A one-sided lower bound of exactly margin (0) is common:
    # on a small holdout many resamples give both settings the same decision metric,
    # so the Δ distribution piles up at 0. A strict `>` alone would reject a
    # real gain (Δ>0) and no change (Δ=0) for the same reason, so delta breaks
    # the tie at the boundary.
    small = out["delta"] < min_delta
    adopted = out["lo"] >= margin and out["delta"] > 0 and not small
    return {**out, "margin": margin, "min_delta": min_delta, "adopted": adopted,
            "reason": (f"Δ {objective} F(β) {out['delta']:+.4f} ≥ min_delta {min_delta} and "
                       f"lower bound {out['lo']:+.4f} ≥ margin {margin}"
                       if adopted else
                       f"Δ {objective} F(β) {out['delta']:+.4f} / lower bound {out['lo']:+.4f} "
                       + (f"— Δ below min_delta {min_delta}, keeping champion"
                          if small and out["lo"] >= margin and out["delta"] > 0 else
                          f"— fails margin {margin}, keeping champion"))}
