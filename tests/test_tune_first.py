"""search.tune_first — if no tune request has reached tune wiring, the loop adds a tune candidate
(planner.deterministic.tune_first)."""

import json

import pytest

from agentic_configuration_search.infer import gateway
from agentic_configuration_search.planner.axes import DatasetFacts, validate_axes
from agentic_configuration_search.planner.deterministic import tune_first
from tests.test_loop import _fake_infer, _fakes, _gt_lookup, big_root  # noqa: F401
from tests.test_tune import root  # noqa: F401 — fixture reuse

FACTS = DatasetFacts(n_classes=2, n_fit_train=100, tune_min_images=20)


def _hist(*cands, champ=None):
    return [{"round": 0, "champion": {"axes": validate_axes(champ or {})},
             "candidates": [], "decision": {}},
            {"round": 1, "champion": {"axes": validate_axes(champ or {})},
             "candidates": list(cands), "decision": {"adopted": False}}]


def test_adds_tune_when_nobody_asked_for_it():
    out = tune_first(_hist({"id": "a", "axes": validate_axes({"alias": "vlm"})}),
                     [], facts=FACTS)
    assert [c["source"] for c in out] == ["rule"]
    assert out[0]["axes"] == validate_axes({"tune": True})


def test_rides_on_the_champion():
    champ = {"rescorer": True}
    out = tune_first(_hist(champ=champ), [], facts=FACTS)
    assert out[0]["axes"] == validate_axes({"rescorer": True, "tune": True})


def test_nothing_once_tune_was_requested_or_is_proposed_now():
    asked = {"id": "t", "axes": validate_axes({"exemplar": "none"}),
             "requested_axes": {"tune": True},       # the request stays even if the label was corrected
             "tune": {"adopted": False}}             # the arm record — it reached tune wiring
    assert tune_first(_hist(asked), [], facts=FACTS) == []
    now = [{"id": "x", "axes": validate_axes({"tune": True})}]
    assert tune_first(_hist(), now, facts=FACTS) == []


def test_nothing_when_tune_is_blocked():
    assert tune_first(_hist(), [], facts=FACTS, disabled_axes=("tune",)) == []
    small = DatasetFacts(n_classes=2, n_fit_train=5, tune_min_images=20)
    assert tune_first(_hist(), [], facts=small) == []
    assert tune_first(_hist(champ={"tune": True}), [], facts=FACTS) == []
    assert tune_first(_hist(), [], facts=FACTS,
                      disabled_values={"tune": [True]}) == []


def _run(root, out, monkeypatch, **search):
    from agentic_configuration_search.config import config_from_dict
    from agentic_configuration_search.loop.runner import run_rounds
    monkeypatch.setattr(gateway, "infer_config", _fake_infer(_gt_lookup(root)))
    cfg = config_from_dict({"dataset": str(root), "rounds": 1,
                            "planner": {"kind": "llm", "max_reasks": 0,
                                        "crop_notes": False},
                            "tune": {"min_images": 1}, "search": search})
    def chat(messages, **kw):          # a planner that never proposes tune
        return {"candidates": [{"id": "a", "axes": {"alias": "vlm"}, "rationale": "x"}]}
    run_rounds(root, out_dir=out, cfg=cfg, rounds=1, llm_chat=chat, **_fakes())
    hist = [json.loads(l) for l in (out / "history.jsonl").read_text().splitlines()]
    return {c["id"]: c for c in hist[1]["candidates"]}


def test_loop_adds_the_rule_candidate_when_the_planner_skips_tune(big_root, tmp_path,  # noqa: F811
                                                   monkeypatch):
    cands = _run(big_root, tmp_path / "on", monkeypatch)
    assert cands["r1_tune_first"]["source"] == "rule"
    assert cands["r1_tune_first"]["axes"]["tune"] is True
    off = _run(big_root, tmp_path / "off", monkeypatch, tune_first=False)
    assert not any(c.get("source") == "rule" for c in off.values())


def test_an_unmeasurable_tune_request_does_not_count_as_asked():
    """A tune request dropped for the combination it came in (tune with a newly
    enabled crop_classifier) says nothing about tune — it must not shut the rule
    off, in the same round or later."""
    both = validate_axes({"tune": True, "crop_classifier": True})
    assert tune_first(_hist(), [{"id": "x", "axes": both}], facts=FACTS) != []
    dropped = {"id": "x", "axes": both, "skipped": "compound_server_state"}
    assert tune_first(_hist(dropped), [], facts=FACTS) != []
    # a request that was wired but failed its gate does count
    gated = {"id": "y", "axes": validate_axes({"tune": True}), "skipped": "tune_gate"}
    assert tune_first(_hist(gated), [], facts=FACTS) == []


def test_turning_the_champions_classifier_off_is_not_a_tune_measurement():
    champ = {"crop_classifier": True}
    off = validate_axes({"tune": True})              # drops the champion's classifier
    assert tune_first(_hist(champ=champ), [{"id": "x", "axes": off}], facts=FACTS) != []
    keep = validate_axes({"tune": True, "crop_classifier": True})
    assert tune_first(_hist(champ=champ), [{"id": "x", "axes": keep}], facts=FACTS) == []



@pytest.mark.parametrize("skipped", ["tiling_blocked", "no_material", "combo_tried",
                                     "axis_retired", "max_candidates"])
def test_a_request_dropped_before_tune_wiring_does_not_count(skipped):
    row = {"id": "x", "axes": validate_axes({"tune": True, "tiling": 3}), "skipped": skipped}
    assert tune_first(_hist(row), [], facts=FACTS) != []


@pytest.mark.parametrize("row", [
    {"tune": {"adopted": False}},                 # wired and measured
    {"skipped": "tune_deps"}, {"skipped": "error"}])
def test_a_request_that_reached_tune_wiring_counts(row):
    asked = {"id": "x", "axes": validate_axes({"tune": True}), **row}
    assert tune_first(_hist(asked), [], facts=FACTS) == []


def test_loop_decides_on_the_filtered_candidates(big_root, tmp_path, monkeypatch):  # noqa: F811
    """tune_first sees the round's candidates after the shared filter: a repeat the
    filter drops (combo_tried, or champion_combo once adopted) never reaches it."""
    from agentic_configuration_search.config import config_from_dict
    from agentic_configuration_search.loop.runner import run_rounds
    from agentic_configuration_search.planner import deterministic as det
    seen = []
    real = det.tune_first

    def spy(history, candidates, **kw):
        seen.append(sorted(c["id"] for c in candidates))
        return real(history, candidates, **kw)
    monkeypatch.setattr(det, "tune_first", spy)
    monkeypatch.setattr(gateway, "infer_config", _fake_infer(_gt_lookup(big_root)))
    cfg = config_from_dict({"dataset": str(big_root), "rounds": 2,
                            "planner": {"kind": "llm", "max_reasks": 0, "crop_notes": False},
                            "tune": {"min_images": 1}})

    def chat(messages, **kw):          # proposes the same candidate every round
        return {"candidates": [{"id": "a", "axes": {"alias": "vlm"}, "rationale": "x"}]}
    run_rounds(big_root, out_dir=tmp_path / "run", cfg=cfg, rounds=2, llm_chat=chat,
               **_fakes())
    hist = [json.loads(line) for line in
            (tmp_path / "run" / "history.jsonl").read_text().splitlines()]
    assert any(c.get("skipped") in ("combo_tried", "champion_combo")
               and c["id"].endswith("_a") for c in hist[2]["candidates"])
    assert seen == [["a"], []]                       # round 2's repeat was filtered out first


def test_a_measured_tune_arm_in_real_history_counts(root, tmp_path, monkeypatch):  # noqa: F811
    """The arm's decision reaches history.jsonl on a screened row, so a tune arm that
    was actually measured counts as asked (not only hand-built rows)."""
    from pathlib import Path
    from agentic_configuration_search.config import config_from_dict
    from agentic_configuration_search.loop import tune_round
    from agentic_configuration_search.loop.runner import run_rounds
    from agentic_configuration_search.planner.deterministic import _reached_tune
    from tests.test_tune import FakeDetector, _fake_infer as tune_infer, _fakes as tune_fakes
    server = FakeDetector()
    monkeypatch.setattr(gateway, "infer_config", tune_infer(root, server))

    def fake_train(cfg, *, out_dir, **kw):
        p = Path(out_dir) / "tuned.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")
        return p
    monkeypatch.setattr(tune_round, "train_tune", fake_train)
    cfg = config_from_dict({"planner": {"kind": "deterministic"}, "dataset": str(root),
                            "tune": {"lambdas": [0.0, 0.5, 1.0], "margin": 0.01,
                                     "min_images": 4}})
    run_rounds(root, out_dir=tmp_path / "run", planner="deterministic", rounds=1, cfg=cfg,
               detector_hooks={"weights_ctl": server.ctl, "adapt_ctl": lambda r: None,
                               "repo_root": tmp_path, "base_weights": tmp_path / "y.pt"},
               **tune_fakes())
    hist = [json.loads(line) for line in
            (tmp_path / "run" / "history.jsonl").read_text().splitlines()]
    rows = [c for c in hist[1]["candidates"] if (c.get("axes") or {}).get("tune")]
    screened = [c for c in rows if not c.get("skipped")]
    assert screened, rows                            # the tune arm was screened
    assert all(_reached_tune(c) for c in screened)
