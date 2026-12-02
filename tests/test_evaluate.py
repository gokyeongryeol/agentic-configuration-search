"""eval/evaluate — holdout τ estimation (tau_test: the holdout thresholds) and the adoption gate."""

import pytest

from agentic_configuration_search.config import config_from_dict
from agentic_configuration_search.core.data import load_dataset
from agentic_configuration_search.eval.evaluate import evaluate_on_holdout, gate
from agentic_configuration_search.fitting.materials import Materials
from agentic_configuration_search.infer import gateway
from agentic_configuration_search.infer.queries import config_grid

CFG = config_from_dict({"dataset": "x"})


def _setting(per_class):
    return {"configs": config_grid(), "per_class": per_class}


def test_tau_is_estimated_on_test_not_carried_from_screen(dataset_root, monkeypatch):
    """The fit_dev threshold carried in per_class is discarded; τ is re-estimated on the holdout."""
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    test = ds.holdout

    def fake_infer(ctx, client, config, queries, ontology, image_paths,
                   alias_to_name=None, **kw):
        # GT hit (0.6) + low-score FP (0.2) — the F1-max cut must be 0.6
        out = []
        for e in test.images:
            dets = [{"box": list(a.bbox_xyxy), "score": 0.6,
                     "category_id": a.category_id} for a in e.annotations]
            dets.append({"box": [70.0, 60.0, 90.0, 76.0], "score": 0.2,
                         "category_id": e.annotations[0].category_id})
            out.append(dets)
        return out

    monkeypatch.setattr(gateway, "infer_config", fake_infer)
    # the 0.9 threshold from screen (which would cut everything → F1 0) must be ignored
    setting = _setting({1: {"config_id": 0, "modality": "text", "threshold": 0.9,
                            "f_beta": 0.0},
                        2: {"config_id": 0, "modality": "text", "threshold": 0.9,
                            "f_beta": 0.0}})
    out = evaluate_on_holdout(CFG, object(), test, ds.ontology, setting, Materials())
    # Re-estimated on this split, not the 0.9 from screen. The exact point lies in
    # the empty gap between FP (0.2) and TP (0.6); where within it is set by
    # search.tau_tolerance (core.metrics._max_margin_threshold) —
    # this guards "re-estimates", not a specific value.
    assert 0.2 < out["tau_test"][1] <= 0.6
    assert 0.2 < out["tau_test"][2] <= 0.6
    assert out["objective_f"] == pytest.approx(1.0)
    assert len(out["records"]) == len(test.images)
    # floor records keep FPs below the cut (input for below_threshold diagnosis)
    n_floor = sum(len(r["detections"]) for r in out["floor_records"])
    n_kept = sum(len(r["detections"]) for r in out["records"])
    assert n_floor > n_kept


def test_empty_setting_errors(dataset_root):
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    with pytest.raises(ValueError, match="empty setting"):
        evaluate_on_holdout(CFG, object(), ds.holdout, ds.ontology, _setting({}),
                         Materials())


# ------------------------------------------------------------------- gate

GT = ([10, 10, 30, 30], 1)
HIT = ([10, 10, 30, 30], 0.9, 1)
MISS = ([60, 60, 80, 80], 0.9, 1)


def _rec(dets, gts):
    return {"file": "x", "width": 100, "height": 100,
            "detections": [{"box": b, "score": s, "category_id": c}
                           for b, s, c in dets],
            "gts": [{"box": b, "category_id": c} for b, c in gts]}


def test_gate_adopts_clear_improvement():
    champ = [_rec([MISS], [GT]) for _ in range(20)]
    cand = [_rec([HIT], [GT]) for _ in range(20)]
    out = gate(champ, cand, cat_ids=[1], iou_thr=0.5, margin=0.0,
               n_boot=200, seed=1)
    assert out["adopted"] is True and out["delta"] == pytest.approx(1.0)


def test_gate_holds_champion_when_no_gain():
    recs = [_rec([HIT], [GT]) for _ in range(10)]
    out = gate(recs, recs, cat_ids=[1], iou_thr=0.5, margin=0.0,
               n_boot=200, seed=1)
    assert out["adopted"] is False and "keeping champion" in out["reason"]


def test_gate_respects_margin():
    """Not adopted if the CI lower bound is positive but below margin."""
    champ = [_rec([MISS], [GT]) for _ in range(20)]
    cand = [_rec([HIT], [GT]) for _ in range(20)]
    out = gate(champ, cand, cat_ids=[1], iou_thr=0.5, margin=2.0,
               n_boot=200, seed=1)
    assert out["adopted"] is False


def test_gate_requires_paired_records():
    recs = [_rec([HIT], [GT])]
    with pytest.raises(ValueError, match="records length mismatch"):
        gate(recs, recs * 2, cat_ids=[1], iou_thr=0.5, margin=0.0)


def test_beta_flows_into_tau_and_micro(dataset_root, monkeypatch):
    """cfg.beta flows through τ estimation and micro — at β=2, micro is F2."""
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    test = ds.holdout

    def fake_infer(ctx, client, config, queries, ontology, image_paths,
                   alias_to_name=None, **kw):
        # only class 1 GT is hit — overall TP1 FN1 → P=1, R=0.5
        return [[{"box": list(a.bbox_xyxy), "score": 0.6,
                  "category_id": a.category_id}
                 for a in e.annotations if a.category_id == 1]
                for e in test.images]

    monkeypatch.setattr(gateway, "infer_config", fake_infer)
    setting = _setting({1: {"config_id": 0, "modality": "text", "threshold": 0.5,
                            "f_beta": 0.0},
                        2: {"config_id": 0, "modality": "text", "threshold": 0.5,
                            "f_beta": 0.0}})
    cfg2 = config_from_dict({"dataset": "x", "beta": 2.0})
    out1 = evaluate_on_holdout(CFG, object(), test, ds.ontology, setting, Materials())
    out2 = evaluate_on_holdout(cfg2, object(), test, ds.ontology, setting, Materials())
    assert out1["objective_f"] == pytest.approx(2 / 3)          # F1
    assert out2["objective_f"] == pytest.approx(5 * 0.5 / 4.5)  # F2 ≈ 0.5556


def test_eval_artifact_keeps_candidate_records(tmp_path):
    """Candidate records are kept in the artifact — re-judging past runs under a changed
    gate needs more than champion records."""
    import inspect

    from agentic_configuration_search.loop import runner
    src = inspect.getsource(runner.Loop.run_round)
    i = src.index('_write(rd / "eval.json"')
    block = src[i:i + 400]
    assert '"records"' in block, "eval.json has no candidate records"


def test_gate_boundary_requires_positive_delta():
    """Boundary rule: adopt when the lower bound is **>=** margin and the point estimate is a real gain.

    A one-sided lower bound of exactly 0 is common — on a small holdout many resamples
    give the same micro F(β) for both settings, so the Δ distribution piles up at 0.
    A strict `>` alone would reject a real gain (Δ>0) and no change (Δ=0) for the same reason."""
    import numpy as np

    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.eval.evaluate import gate

    def fake_ci(a, b, stat, **kw):
        return dict(fake_ci.out, n_images=8)

    real = metrics.bootstrap_ci
    metrics.bootstrap_ci = fake_ci
    try:
        fake_ci.out = {"delta": 0.029, "lo": 0.0, "hi": None}
        assert gate([], [], cat_ids=[1], iou_thr=0.5, margin=0.0)["adopted"] is True
        fake_ci.out = {"delta": 0.0, "lo": 0.0, "hi": None}      # no change
        assert gate([], [], cat_ids=[1], iou_thr=0.5, margin=0.0)["adopted"] is False
        fake_ci.out = {"delta": 0.03, "lo": -0.004, "hi": None}  # lower bound short
        assert gate([], [], cat_ids=[1], iou_thr=0.5, margin=0.0)["adopted"] is False
        fake_ci.out = {"delta": -0.01, "lo": 0.001, "hi": None}  # regression
        assert gate([], [], cat_ids=[1], iou_thr=0.5, margin=0.0)["adopted"] is False
    finally:
        metrics.bootstrap_ci = real


def test_gate_rejects_gain_under_min_delta():
    """Even with the lower bound past margin (0), a Δ below min_delta is not
    adopted — a noise-level adoption must not change the champion and reset the
    ledger and fold records."""
    champ = [_rec([HIT], [GT]) for _ in range(399)] + [_rec([MISS], [GT])]
    cand = [_rec([HIT], [GT]) for _ in range(400)]
    loose = gate(champ, cand, cat_ids=[1], iou_thr=0.5, margin=0.0,
                 min_delta=0.0, n_boot=200, seed=1)
    assert loose["adopted"] is True and 0 < loose["delta"] < 0.005
    strict = gate(champ, cand, cat_ids=[1], iou_thr=0.5, margin=0.0,
                  min_delta=0.005, n_boot=200, seed=1)
    assert strict["adopted"] is False and "min_delta" in strict["reason"]


def test_gate_min_delta_keeps_clear_improvement():
    champ = [_rec([MISS], [GT]) for _ in range(20)]
    cand = [_rec([HIT], [GT]) for _ in range(20)]
    out = gate(champ, cand, cat_ids=[1], iou_thr=0.5, margin=0.0,
               min_delta=0.005, n_boot=200, seed=1)
    assert out["adopted"] is True


def test_runner_gate_passes_min_delta():
    import inspect
    from agentic_configuration_search.loop import runner

    assert "min_delta=self.cfg.gate.min_delta" in inspect.getsource(runner.Loop._gate)


def test_gate_min_delta_config_default_and_validation():
    from agentic_configuration_search.config import ConfigError, config_from_dict

    assert config_from_dict({"dataset": "x"}).gate.min_delta == 0.005
    with pytest.raises(ConfigError, match="min_delta"):
        config_from_dict({"dataset": "x", "gate": {"min_delta": -0.001}})


def test_setting_thresholds_refines_by_micro_f_unless_turned_off():
    """The τ rule holdout scoring, screen and the rescorer share — with search.tau_refine
    it is refined on micro F and turns off a class that only gives FPs; with false it
    is the per-class F(β)-max as is."""
    from tests.test_metrics import _junk_class_image
    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.eval.evaluate import setting_thresholds
    recs = [_junk_class_image(i) for i in range(10)]
    on = setting_thresholds(CFG, recs, [1, 2], [1, 2])
    off = setting_thresholds(config_from_dict({"dataset": "x", "search": {"tau_refine": False}}),
                             recs, [1, 2], [1, 2])
    assert on[2] == metrics.OFF_THRESHOLD and off[2] <= 0.2        # not turned off: FPs stay
    assert on[1] == off[1]


def test_rescored_scoring_uses_the_same_threshold_rule(dataset_root, monkeypatch):
    """The rescorer's re-scoring (loop.rescore.rescored_split_score) re-estimates τ by
    setting_thresholds too — the junk class is turned off there as well."""
    from tests.test_screen import _junk_class2
    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.loop import rescore
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    split = ds.fit_dev
    preds = {f"{e.file_name}#{j}": {"image": e.file_name, **d}
             for e, dets in zip(split.images, _junk_class2(split))
             for j, d in enumerate(dets)}
    monkeypatch.setattr(rescore, "apply_to_preds", lambda cfg, ds, setting, r, p: p)
    setting = {"configs": [], "per_class": {1: {}, 2: {}}}
    out = rescore.rescored_split_score(CFG, ds, setting, None, preds, split)
    assert out["thresholds"][2] == metrics.OFF_THRESHOLD
    assert out["per_class"][2]["threshold"] == metrics.OFF_THRESHOLD


@pytest.mark.parametrize("objective", ["micro", "macro"])
def test_rescored_scoring_follows_the_objective(dataset_root, monkeypatch, objective):
    """The rescorer's re-scoring (rescored_split_score — its fit_dev screen and holdout
    eval) scores on the configured objective."""
    from tests.test_screen import _junk_class2
    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.loop import rescore
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    split = ds.fit_dev
    preds = {f"{e.file_name}#{j}": {"image": e.file_name, **d}
             for e, dets in zip(split.images, _junk_class2(split))
             for j, d in enumerate(dets)}
    monkeypatch.setattr(rescore, "apply_to_preds", lambda cfg, ds, setting, r, p: p)
    cfg = config_from_dict({"dataset": "x", "objective": objective,
                            "search": {"tau_refine": False}})
    out = rescore.rescored_split_score(cfg, ds, {"configs": [], "per_class": {1: {}, 2: {}}},
                                       None, preds, split)
    ids = [c.id for c in ds.ontology.classes]
    assert out["objective_f"] == pytest.approx(metrics.records_objective_f(
        out["records"], ids, CFG.detector.iou_threshold, objective=objective))
    other = "macro" if objective == "micro" else "micro"
    assert out["objective_f"] != pytest.approx(metrics.records_objective_f(
        out["records"], ids, CFG.detector.iou_threshold, objective=other))


def test_objective_macro_scores_holdout_by_the_class_mean(dataset_root, monkeypatch):
    """cfg.objective runs through holdout scoring — hitting only class 1 gives micro
    the F of TP 1 / FN 1, and macro the mean of (class 1 F = 1, class 2 F = 0)."""
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    test = ds.holdout

    def fake_infer(ctx, client, config, queries, ontology, image_paths,
                   alias_to_name=None, **kw):
        return [[{"box": list(a.bbox_xyxy), "score": 0.6, "category_id": a.category_id}
                 for a in e.annotations if a.category_id == 1]
                for e in test.images]

    monkeypatch.setattr(gateway, "infer_config", fake_infer)
    setting = _setting({1: {"config_id": 0, "modality": "text", "threshold": 0.5,
                            "f_beta": 0.0},
                        2: {"config_id": 0, "modality": "text", "threshold": 0.5,
                            "f_beta": 0.0}})
    macro = config_from_dict({"dataset": "x", "objective": "macro"})
    out_micro = evaluate_on_holdout(CFG, object(), test, ds.ontology, setting, Materials())
    out_macro = evaluate_on_holdout(macro, object(), test, ds.ontology, setting, Materials())
    assert out_micro["objective_f"] == pytest.approx(2 / 3)
    assert out_macro["objective_f"] == pytest.approx(0.5)


def test_objective_macro_keeps_classes_that_score_and_turns_off_those_that_cannot():
    """macro: the per-class F(β)-max τ is already optimal, so a class with F > 0 keeps
    it (micro would turn class 2 off). A class with F = 0 at every τ is turned off —
    macro stays the same and only its FPs go."""
    from tests.test_metrics import _junk_class_image
    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.eval.evaluate import setting_thresholds
    recs = [_junk_class_image(i) for i in range(10)]
    macro_cfg = config_from_dict({"dataset": "x", "objective": "macro"})
    per_class_cfg = config_from_dict({"dataset": "x", "search": {"tau_refine": False}})
    macro = setting_thresholds(macro_cfg, recs, [1, 2], [1, 2])
    assert macro == setting_thresholds(per_class_cfg, recs, [1, 2], [1, 2])
    assert macro[2] < 1.0                               # the micro refinement turns it off
    hopeless = [{**r, "detections": [d for d in r["detections"]
                                      if not (d["category_id"] == 2 and d["box"][0] == 50)]}
                for r in recs]                          # drop class 2's only TP
    out = setting_thresholds(macro_cfg, hopeless, [1, 2], [1, 2])
    assert out[2] == metrics.OFF_THRESHOLD and out[1] == macro[1]
    assert setting_thresholds(
        config_from_dict({"dataset": "x", "objective": "macro",
                          "search": {"tau_refine": False}}),
        hopeless, [1, 2], [1, 2])[2] < 1.0              # off: the per-class τ as is


def test_gate_judges_the_configured_objective():
    """The gate's Δ is measured on the objective — micro and macro Δ differ on the same records."""
    from tests.test_metrics import _two_class_records
    from agentic_configuration_search.core import metrics
    cand = _two_class_records()
    champ = [{**r, "detections": [d for d in r["detections"] if d["category_id"] == 1]}
             for r in cand]
    for obj in ("micro", "macro"):
        out = gate(champ, cand, cat_ids=[1, 2], iou_thr=0.5, margin=-1.0, objective=obj)
        want = (metrics.records_objective_f(cand, [1, 2], 0.5, objective=obj)
                - metrics.records_objective_f(champ, [1, 2], 0.5, objective=obj))
        assert out["delta"] == pytest.approx(want)
        assert obj in out["reason"]


def test_runner_gate_passes_the_objective():
    import inspect
    from agentic_configuration_search.loop import runner

    assert "objective=self.cfg.objective" in inspect.getsource(runner.Loop._gate)


def test_rescored_per_class_prf_uses_the_runs_beta(dataset_root, monkeypatch):
    """The rescorer's per_class_prf is F(β) with the run's β, like holdout scoring's."""
    from tests.test_screen import _junk_class2
    from agentic_configuration_search.core import metrics
    from agentic_configuration_search.loop import rescore
    ds = load_dataset(dataset_root, seed=0, fit_train_ratio=0.8)
    split = ds.fit_dev
    preds = {f"{e.file_name}#{j}": {"image": e.file_name, **d}
             for e, dets in zip(split.images, _junk_class2(split))
             for j, d in enumerate(dets)}
    monkeypatch.setattr(rescore, "apply_to_preds", lambda cfg, ds, setting, r, p: p)
    cfg = config_from_dict({"dataset": "x", "beta": 2.0, "search": {"tau_refine": False}})
    out = rescore.rescored_split_score(cfg, ds, {"configs": [], "per_class": {1: {}, 2: {}}},
                                       None, preds, split)
    for cid, prf in out["per_class_prf"].items():
        assert prf["f_beta"] == pytest.approx(metrics.class_prf_at(
            out["records"], cid, 0.0, cfg.detector.iou_threshold, 2.0)["f_beta"])
