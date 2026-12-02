"""metrics.py: FP/FN cause classification + F(β)-max threshold estimation."""

import pytest

from agentic_configuration_search.core import metrics

IOU = 0.5


def _rec(dets, gts, w=100, h=100):
    return {"detections": dets, "gts": gts, "width": w, "height": h}


def _d(box, score, cid, sources=None):
    d = {"box": box, "score": score, "category_id": cid}
    if sources:
        d["sources"] = sources
    return d


def test_estimate_f_beta_threshold_finds_correct_cut():
    """A distribution whose correct cut can be computed by hand: at thr=0.6, TP2/FP0/FN0 -> F1=1.0."""
    per_image = [_rec(
        dets=[_d([10, 10, 30, 30], 0.9, 1),   # matches GT A
              _d([50, 50, 70, 70], 0.6, 1),   # matches GT B
              _d([0, 80, 10, 95], 0.3, 1),    # FP
              _d([80, 0, 95, 10], 0.2, 1)],   # FP
        gts=[{"box": [10, 10, 30, 30], "category_id": 1},
             {"box": [50, 50, 70, 70], "category_id": 1}])]
    thr, f1 = metrics.estimate_f_beta_threshold(per_image, 1, floor=0.03,
                                            max_candidates=50, iou_thr=IOU)
    assert thr == pytest.approx(0.6)
    assert f1 == pytest.approx(1.0)


def test_estimate_threshold_no_detections_keeps_floor():
    per_image = [_rec([], [{"box": [1, 1, 5, 5], "category_id": 1}])]
    thr, f1 = metrics.estimate_f_beta_threshold(per_image, 1, floor=0.03,
                                            max_candidates=50, iou_thr=IOU)
    assert thr == 0.03 and f1 == 0.0


def test_estimate_threshold_subsamples_candidates():
    dets = [_d([10, 10, 30, 30], 0.5 + i * 0.001, 1) for i in range(200)]
    per_image = [_rec(dets, [{"box": [10, 10, 30, 30], "category_id": 1}])]
    thr, _ = metrics.estimate_f_beta_threshold(per_image, 1, floor=0.03,
                                           max_candidates=10, iou_thr=IOU)
    assert 0.5 <= thr <= 0.7  # still valid after candidate subsampling


def test_fp_classification_kinds():
    gt1 = {"box": [10, 10, 30, 30], "category_id": 1}
    per_image = [_rec(
        dets=[
            _d([10, 10, 30, 30], 0.9, 1),                    # TP
            _d([11, 11, 31, 31], 0.8, 1),                    # duplicate (re-matches the same GT)
            _d([18, 18, 38, 38], 0.7, 1),                    # localization (IoU≈0.22)
            _d([10, 10, 30, 30], 0.6, 2),                    # class_confusion
            _d([70, 70, 90, 90], 0.5, 1),                    # background
            _d([70, 10, 90, 30], 0.5, 1, sources=["tile"]),  # tiling_artifact
        ],
        gts=[gt1])]
    result = metrics.classify_errors(per_image, {1: 0.4, 2: 0.4}, iou_thr=IOU)
    summary = result["fp_summary"]
    assert summary["duplicate"] == 1
    assert summary["localization"] == 1
    assert summary["class_confusion"] == 1
    assert summary["background"] == 1
    assert summary["tiling_artifact"] == 1


def test_iom_matrix_detects_containment():
    import numpy as np
    big = np.array([[0.0, 0.0, 100.0, 100.0]])
    small = np.array([[10.0, 10.0, 20.0, 20.0]])   # fully contained
    far = np.array([[200.0, 200.0, 210.0, 210.0]])
    assert metrics.iom_matrix(small, big)[0, 0] == pytest.approx(1.0)
    assert metrics.iou_matrix(small, big)[0, 0] == pytest.approx(0.01)  # IoU is the area ratio
    assert metrics.iom_matrix(small, far)[0, 0] == 0.0


def test_fp_nested_on_object_not_background():
    """A small box on a large GT (IoU<0.1, IoM 1.0) is not background —
    localization if same class, class_confusion if a different class."""
    per_image = [_rec(
        dets=[_d([0, 0, 100, 100], 0.9, 1),      # TP
              _d([40, 40, 55, 55], 0.8, 1),      # small, inside — IoU 0.023
              _d([40, 40, 55, 55], 0.7, 2)],     # small, inside, different class
        gts=[{"box": [0, 0, 100, 100], "category_id": 1}])]
    summary = metrics.classify_errors(per_image, {1: 0.4, 2: 0.4}, iou_thr=IOU)["fp_summary"]
    assert summary["localization"] == 1
    assert summary["class_confusion"] == 1
    assert summary["background"] == 0


def test_fn_classification_kinds():
    thresholds = {1: 0.5}
    # 3 GTs: one has a floor detection below threshold (below_threshold),
    # one has no detection and is small (missed_small), one has no detection (missed)
    gts = [{"box": [10, 10, 40, 40], "category_id": 1},   # 900px²
           {"box": [60, 60, 63, 63], "category_id": 1},   # 9px² (bottom quantile)
           {"box": [70, 10, 95, 35], "category_id": 1}]   # 625px²
    per_image = [_rec([], gts)]
    floor = [_rec([_d([10, 10, 40, 40], 0.2, 1)], gts)]   # detection below threshold
    result = metrics.classify_errors(per_image, thresholds, iou_thr=IOU,
                                     floor_detections=floor)
    summary = result["fn_summary"]
    assert summary["below_threshold"] == 1
    assert summary["missed_small"] == 1
    assert summary["missed"] == 1


def test_coco_map_perfect_predictions():
    per_image = [_rec([_d([10, 10, 30, 30], 0.95, 1)],
                      [{"box": [10, 10, 30, 30], "category_id": 1}])]
    result = metrics.coco_map(per_image, [1, 2], {1: "cat a", 2: "cat b"})
    assert result["map"] == pytest.approx(1.0, abs=0.01)


def test_match_greedy_prefers_higher_score():
    import numpy as np
    preds = np.array([[10, 10, 30, 30], [12, 12, 32, 32]], dtype=float)
    scores = np.array([0.5, 0.9])
    gts = np.array([[10, 10, 30, 30]], dtype=float)
    matches, fps, fns = metrics.match_greedy(preds, scores, gts, IOU)
    assert matches == [(1, 0)]  # the higher-scoring box takes the GT
    assert fps == [0] and fns == []


# ------------------------------------------------------------- F-beta

def test_prf_fbeta_hand_values():
    """Hand-computed pin at P=1, R=0.5: F1=2/3, F2=5/9, ... (β>1 = recall-weighted)."""
    from agentic_configuration_search.core.metrics import prf

    base = prf(1, 0, 1)                      # P=1, R=0.5
    assert base["f_beta"] == pytest.approx(2 / 3)
    assert prf(1, 0, 1, beta=2.0)["f_beta"] == pytest.approx(5 * 0.5 / 4.5)   # 0.5556
    assert prf(1, 0, 1, beta=0.5)["f_beta"] == pytest.approx(1.25 * 0.5 / 0.75)  # 0.8333
    # β=1 is bit-identical to before
    assert prf(3, 2, 1, beta=1.0) == prf(3, 2, 1)


def test_threshold_estimation_follows_beta():
    """Recall-weighted (β=2) picks a low threshold (recovers recall); F1 picks a precise one."""
    # 10 GTs: thr 0.9 -> TP5/FP0 (P1, R.5) | thr 0.3 -> TP10/FP20 (P⅓, R1)
    gts = [{"box": [10 * i, 0, 10 * i + 8, 8], "category_id": 1} for i in range(10)]
    dets = [{"box": g["box"], "score": 0.9, "category_id": 1} for g in gts[:5]]
    dets += [{"box": g["box"], "score": 0.3, "category_id": 1} for g in gts[5:]]
    dets += [{"box": [500 + 9 * j, 0, 500 + 9 * j + 8, 8], "score": 0.3,
              "category_id": 1} for j in range(20)]
    recs = [{"detections": dets, "gts": gts, "width": 1000, "height": 100}]

    thr_f1, _ = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03,
                                              max_candidates=50, iou_thr=0.5)
    thr_f2, _ = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03,
                                              max_candidates=50, iou_thr=0.5,
                                              beta=2.0)
    assert thr_f1 == pytest.approx(0.9)      # F1: 0.667 > 0.5
    assert thr_f2 == pytest.approx(0.3)      # F2: 0.714 > 0.556


# --------------------------------------------------- τ selection: plateau and candidate grid
#
# Background: when reclassification makes scores bimodal, F(β) becomes nearly flat over a
# wide interval. τ could then land just above the noise cluster (margin ~0.002), so on unseen
# data the noise tail crossed it and FPs flooded through — a champion with holdout F(β) 0.98
# collapsed to 0.57. Moving τ to the middle of the same interval leaves holdout unchanged and
# restored it to 0.81.
#
# Two causes overlapped (the tests below pin the fixes):
#   (1) on ties/near-ties the **lowest** τ survived (recall-first rule).
#   (2) candidates were subsampled **rank-uniformly** (linspace over index). When unique scores
#       crowd the noise side, most of the 50 candidates fall in the noise interval and the
#       global optimum never enters the candidate set (e.g. all candidates: τ=0.0566/F=0.9886;
#       max_candidates=50: τ=0.0217/F=0.9831).


def test_threshold_unique_max_is_unchanged():
    """With a unique maximum, behavior must match the plain argmax — unchanged at the default tol."""
    per_image = [_rec(
        dets=[_d([10, 10, 30, 30], 0.9, 1),
              _d([50, 50, 70, 70], 0.6, 1),
              _d([0, 80, 10, 95], 0.3, 1)],
        gts=[{"box": [10, 10, 30, 30], "category_id": 1},
             {"box": [50, 50, 70, 70], "category_id": 1}])]
    thr, f1 = metrics.estimate_f_beta_threshold(per_image, 1, floor=0.03,
                                                max_candidates=50, iou_thr=IOU)
    assert thr == pytest.approx(0.6) and f1 == pytest.approx(1.0)


def _bimodal_records():
    """Of 21 GTs, 20 are hit at high scores and 1 at 0.20; noise FPs at 0.10–0.14.

    F(β) is 1.0 at τ=0.20 and 40/41≈0.9756 at τ=0.80 — a near-tie. There are no scores between
    the two candidates (0.20, 0.80): this empty gap is where τ can go, and holdout evidence
    cannot decide τ within it.
    """
    gts, dets = [], []
    for i in range(20):                                  # 20 high-score TPs
        box = [i * 5, 0, i * 5 + 4, 4]
        gts.append({"box": box, "category_id": 1})
        dets.append(_d(box, 0.80 + i * 0.005, 1))
    low = [0, 50, 4, 54]                                 # 1 low-score TP
    gts.append({"box": low, "category_id": 1})
    dets.append(_d(low, 0.20, 1))
    for i in range(5):                                   # 5 background FPs
        dets.append(_d([i * 6, 90, i * 6 + 4, 94], 0.10 + i * 0.01, 1))
    return [_rec(dets, gts, w=200, h=200)]


def test_threshold_picks_plateau_midpoint_under_tolerance():
    """On a near-tie (within tol), pick the **middle** of the empty gap — the only position biased
    toward neither failure. Flipping ties to "highest τ" merely moves the fragility to the other
    side (cutting real detections)."""
    recs = _bimodal_records()
    thr, _ = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03,
                                               max_candidates=200, iou_thr=IOU,
                                               tol=0.03)
    assert 0.20 < thr < 0.80, f"must lie inside the empty gap (got {thr})"
    assert thr == pytest.approx(0.50, abs=0.02), "center of the widest gap"


def test_threshold_tolerance_zero_keeps_strict_argmax():
    """With tol=0 (default), near-ties are not treated as ties — compatible with existing runs."""
    recs = _bimodal_records()
    thr, f1 = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03,
                                                max_candidates=200, iou_thr=IOU)
    assert thr == pytest.approx(0.20) and f1 == pytest.approx(1.0)


def test_threshold_candidates_are_not_rank_uniform():
    """With a rank-uniform candidate grid, the noise cluster eats the whole budget and the global
    optimum never enters the candidates. With 100 noise scores packed in [0.10,0.12] and the
    optimal τ in (0.25, 0.30], the optimum must be found even with a small budget."""
    gts, dets = [], []
    for i in range(20):
        box = [i * 5, 0, i * 5 + 4, 4]
        gts.append({"box": box, "category_id": 1})
        dets.append(_d(box, 0.80 + i * 0.005, 1))
    low = [0, 50, 4, 54]
    gts.append({"box": low, "category_id": 1})
    dets.append(_d(low, 0.30, 1))                        # the optimum keeps this one
    dets.append(_d([100, 90, 104, 94], 0.25, 1))         # this one must be cut
    for i in range(200):                                 # noise cluster
        dets.append(_d([(i % 40) * 4, 120 + (i // 40) * 6,
                        (i % 40) * 4 + 3, 123 + (i // 40) * 6],
                       0.10 + i * 0.0002, 1))
    recs = [_rec(dets, gts, w=300, h=300)]
    thr, f1 = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03,
                                                max_candidates=20, iou_thr=IOU)
    # Rank-uniform subsampling would place τ inside the noise cluster (≈0.139) and stop at F=0.913.
    assert f1 == pytest.approx(1.0), f"missed the global optimum (F={f1}, τ={thr})"
    assert 0.25 < thr <= 0.30


def test_threshold_is_deterministic():
    """Same input, same τ — a precondition of the replay contract."""
    recs = _bimodal_records()
    a = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03, max_candidates=37,
                                          iou_thr=IOU, tol=0.03)
    b = metrics.estimate_f_beta_threshold(recs, 1, floor=0.03, max_candidates=37,
                                          iou_thr=IOU, tol=0.03)
    assert a == b


# --- missed_small = object size relative to the image ---------------------------
# The cut is the object's **size relative to the image**, r = √(box area / image
# area) — the detector sees the image resized by its preprocessor, so the ratio,
# not the original px, sets how large an object looks.

def _miss_kinds(gts, w, h, **kw):
    per_image = [_rec([], gts, w=w, h=h)]
    return [r["kind"] for r in
            metrics.classify_errors(per_image, {1: 0.5}, iou_thr=IOU, **kw)["fn"]]


def test_missed_small_is_absolute_not_relative():
    """If every object is large, even the smallest is not small (a relative cut made
    the bottom 25% small)."""
    gts = [{"box": [0, 0, s, s], "category_id": 1} for s in (40, 50, 60, 70)]
    assert _miss_kinds(gts, 640, 640) == ["missed"] * 4      # r = 0.06–0.11


def test_missed_small_is_relative_to_image_size():
    """The same 40px box is r=0.012 (small) at 4000×3000 and r=0.0625 (missed) at
    640×640. The cut is an argument (config: diagnose.small_object_ratio)."""
    gt = [{"box": [0, 0, 40, 40], "category_id": 1}]
    assert _miss_kinds(gt, 4000, 3000) == ["missed_small"]
    assert _miss_kinds(gt, 640, 640) == ["missed"]
    assert _miss_kinds(gt, 640, 640, small_ratio=0.1) == ["missed_small"]


def test_fn_records_carry_size_ratio():
    """FN records carry the size ratio so the planner can judge how much zoom is needed."""
    per_image = [_rec([], [{"box": [0, 0, 40, 40], "category_id": 1}],
                      w=4000, h=3000)]
    fn = metrics.classify_errors(per_image, {1: 0.5}, iou_thr=IOU)["fn"][0]
    assert fn["size_ratio"] == pytest.approx(0.0115, abs=1e-4)


def _junk_class_image(i):
    """Class 1 is hit well. Class 2 has GT but is barely hit and gives many FPs."""
    gts = [{"box": [10, 10, 30, 30], "category_id": 1},
           {"box": [50, 50, 70, 70], "category_id": 2}]
    dets = [_d([10, 10, 30, 30], 0.9, 1)]
    dets += [_d([80 + k, 0, 90 + k, 10], 0.2, 2) for k in range(5)]        # 5 FPs per image
    if i == 0:
        dets.append(_d([50, 50, 70, 70], 0.2, 2))                           # a TP in one image only
    return _rec(dets, gts)


def test_micro_refinement_turns_off_a_class_whose_fps_sink_micro_f():
    """By per-class F alone, class 2 picks τ 0.2 with F > 0 and keeps 50 FPs — the
    micro F refinement turns that class off (OFF_THRESHOLD). Class 1, hit well, stays."""
    recs = [_junk_class_image(i) for i in range(10)]
    per_class = {c: metrics.estimate_f_beta_threshold(recs, c, floor=0.03, max_candidates=50,
                                                      iou_thr=IOU)[0] for c in (1, 2)}
    assert per_class[2] == pytest.approx(0.2)
    tau = metrics.refine_micro_thresholds(recs, per_class, [1, 2], iou_thr=IOU)
    assert tau[1] == per_class[1] and tau[2] == metrics.OFF_THRESHOLD

    def micro(t):
        cut = [_rec([d for d in r["detections"] if d["score"] >= t[d["category_id"]]], r["gts"])
               for r in recs]
        return metrics.records_objective_f(cut, [1, 2], iou_thr=IOU)
    assert micro(tau) > micro(per_class) + 0.2


def test_micro_refinement_keeps_thresholds_that_are_already_best():
    per_image = [_rec(
        dets=[_d([10, 10, 30, 30], 0.9, 1), _d([0, 80, 10, 95], 0.3, 1),
              _d([50, 50, 70, 70], 0.8, 2), _d([80, 0, 95, 10], 0.2, 2)],
        gts=[{"box": [10, 10, 30, 30], "category_id": 1},
             {"box": [50, 50, 70, 70], "category_id": 2}])]
    tau = {1: 0.9, 2: 0.8}
    assert metrics.refine_micro_thresholds(per_image, tau, [1, 2], iou_thr=IOU) == tau


def test_micro_refinement_ignores_threshold_classes_outside_the_micro_set():
    """A τ of a class outside category_ids is kept and left out of micro F."""
    rec = {"detections": [{"box": [0, 0, 10, 10], "score": 0.9, "category_id": 1}],
           "gts": [{"box": [0, 0, 10, 10], "category_id": 1}]}
    out = metrics.refine_micro_thresholds([rec], {1: 0.5, 9: 0.3}, [1], iou_thr=0.5)
    assert out[9] == 0.3 and out[1] == 0.5          # already the best — not moved


def test_misses_of_a_class_turned_off_are_class_off():
    """Misses of a class with τ > 1 (turned off by the micro F refinement) are
    class_off — not below_threshold (recoverable by lowering τ), even with a
    detection under the threshold."""
    gt = {"box": [0, 0, 10, 10], "category_id": 1}
    rec = {"width": 100, "height": 100, "detections": [], "gts": [gt]}
    floor = [{"detections": [{"box": [0, 0, 10, 10], "score": 0.4, "category_id": 1}]}]
    off = metrics.classify_errors([rec], {1: metrics.OFF_THRESHOLD}, iou_thr=0.5,
                                  floor_detections=floor)
    assert [r["kind"] for r in off["fn"]] == ["class_off"]
    assert off["fn_summary"]["class_off"] == 1 and off["fn_summary"]["below_threshold"] == 0
    on = metrics.classify_errors([rec], {1: 0.5}, iou_thr=0.5, floor_detections=floor)
    assert [r["kind"] for r in on["fn"]] == ["below_threshold"]


def test_class_off_misses_carry_whether_the_object_is_small():
    """class_off misses keep whether the object is small — the planner's small-object miss size distribution counts them (core.metrics.small_miss)."""
    tiny = {"box": [0, 0, 2, 2], "category_id": 1}
    big = {"box": [0, 0, 50, 50], "category_id": 1}
    rec = {"width": 100, "height": 100, "detections": [], "gts": [tiny, big]}
    out = metrics.classify_errors([rec], {1: metrics.OFF_THRESHOLD}, iou_thr=0.5)
    assert [(r["kind"], r["small"]) for r in out["fn"]] == [("class_off", True),
                                                          ("class_off", False)]
    assert metrics.small_miss(out["fn"][0]) and not metrics.small_miss(out["fn"][1])
    assert metrics.small_miss({"kind": "missed_small"})
    assert not metrics.small_miss({"kind": "below_threshold"})


def _two_class_records():
    """Class 1: all 4 ground truths hit. Class 2: misses its 1 ground truth, 3 false detections."""
    recs = []
    for i in range(4):
        recs.append({"width": 100, "height": 100,
                     "detections": [{"box": [0, 0, 10, 10], "score": 0.9, "category_id": 1},
                                    {"box": [50, 50, 60, 60], "score": 0.9,
                                     "category_id": 2}] if i < 3 else
                     [{"box": [0, 0, 10, 10], "score": 0.9, "category_id": 1}],
                     "gts": [{"box": [0, 0, 10, 10], "category_id": 1}]
                     + ([{"box": [80, 80, 90, 90], "category_id": 2}] if i == 3 else [])})
    return recs


def test_macro_averages_per_class_f_and_micro_pools_counts():
    recs = _two_class_records()
    micro = metrics.records_objective_f(recs, [1, 2], 0.5, objective="micro")
    macro = metrics.records_objective_f(recs, [1, 2], 0.5, objective="macro")
    assert micro == pytest.approx(2 * 4 / (2 * 4 + 3 + 1))        # tp 4, fp 3, fn 1
    assert macro == pytest.approx((1.0 + 0.0) / 2)                 # class 1 F=1, class 2 F=0


def test_macro_skips_classes_with_no_truth_and_no_detections():
    recs = _two_class_records()
    assert metrics.records_objective_f(recs, [1, 2, 7], 0.5, objective="macro") == \
        pytest.approx(0.5)
    with pytest.raises(ValueError):
        metrics.records_objective_f(recs, [1, 2], 0.5, objective="weighted")


def test_objective_from_image_class_counts_matches_records():
    """The value from the bootstrap's image × class counts equals the one from records."""
    recs = _two_class_records()
    rows = metrics.image_class_counts(recs, [1, 2, 7], 0.5)
    assert rows.shape == (4, 3, 3)
    for obj in metrics.OBJECTIVES:
        assert metrics.objective_f_counts(rows, objective=obj) == pytest.approx(
            metrics.records_objective_f(recs, [1, 2, 7], 0.5, objective=obj))


def test_macro_refinement_turns_off_only_classes_that_cannot_score():
    """macro: a class with F > 0 keeps its per-class τ; a class with F = 0 at every τ
    (ground truth it never hits, or only false detections) is turned off."""
    recs = [_junk_class_image(i) for i in range(10)]
    only_fp = [{**r, "detections": r["detections"] + [_d([0, 80, 10, 90], 0.5, 3)]}
               for r in recs]                                # class 3: false detections only
    th = {1: 0.5, 2: 0.2, 3: 0.4}
    out = metrics.refine_macro_thresholds(only_fp, th, iou_thr=0.5)
    assert out[1] == 0.5 and out[2] == 0.2 and out[3] == metrics.OFF_THRESHOLD
    no_tp = [{**r, "detections": [d for d in r["detections"]
                                  if not (d["category_id"] == 2 and d["box"][0] == 50)]}
             for r in recs]
    assert metrics.refine_macro_thresholds(no_tp, {1: 0.5, 2: 0.2},
                                           iou_thr=0.5)[2] == metrics.OFF_THRESHOLD
