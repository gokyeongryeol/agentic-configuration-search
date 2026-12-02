"""The diagnosis change at an adoption (diagnose.delta) — the runner collects it from the
round directories (diagnosis_changes) into the planner prompt's Error shift block."""

import json

from agentic_configuration_search.diagnose.delta import diagnosis_delta
from agentic_configuration_search.infer import gateway
from agentic_configuration_search.loop.runner import diagnosis_changes, run_rounds
from tests.test_loop import _fake_infer, _fakes, _gt_lookup, big_root  # noqa: F401
from tests.test_planner_prompt import _history, _prompt


def _split(n=10, fn=None, fp=None, classes=None):
    return {"n_images": n, "summary": {"fn": fn or {}, "fp": fp or {}},
            "per_class": classes or {}}


def _cls(gt, fn=None, fp=None):
    fn = fn or {}
    return {"gt": gt, "fn": fn, "fp": fp or {},
            "miss_rate": round(sum(fn.values()) / gt, 4) if gt else 0.0}


BEFORE = {"train": _split(fn={"missed": 8, "missed_small": 3}, fp={"background": 5},
                          classes={"cat": _cls(10, {"missed": 8}),
                                   "dog": _cls(4, {"missed_small": 3}, {"background": 5})}),
          "test": _split(n=6, fn={"missed": 4}, fp={"background": 2},
                         classes={"cat": _cls(5, {"missed": 4}),
                                  "dog": _cls(2, None, {"background": 2})})}
AFTER = {"train": _split(fn={"missed": 2, "missed_small": 3}, fp={"background": 9},
                         classes={"cat": _cls(10, {"missed": 2}),
                                  "dog": _cls(4, {"missed_small": 3}, {"background": 9})}),
         "test": _split(n=6, fn={"missed": 4}, fp={"background": 2},
                        classes={"cat": _cls(5, {"missed": 4}),
                                 "dog": _cls(2, None, {"background": 2})})}


def test_delta_keeps_only_what_moved():
    d = diagnosis_delta(BEFORE, AFTER)
    assert d["train"]["kinds"] == {"fn": {"missed": [8, 2]}, "fp": {"background": [5, 9]}}
    assert d["train"]["classes"] == {"cat": {"fn": [8, 2], "miss_rate": [0.8, 0.2]},
                                     "dog": {"fp": [5, 9]}}
    assert "test" not in d                       # holdout unchanged — the split is left out
    assert diagnosis_delta(BEFORE, BEFORE) == {}


def test_delta_marks_a_split_whose_image_count_differs():
    """A different image count did not count the same thing — recorded as not compared."""
    after = {**AFTER, "train": {**AFTER["train"], "n_images": 11}}
    assert diagnosis_delta(BEFORE, after)["train"] == {"incomparable": True}


def _write_round(run, r, diag):
    rd = run / "rounds" / f"round_{r:03d}"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "diagnosis_train.json").write_text(json.dumps(diag["train"]))
    (rd / "diagnosis_test.json").write_text(json.dumps(diag["test"]))


def _hrow(r, adopted=None):
    return {"round": r, "decision": {"adopted": adopted is not None, "id": adopted}}


def test_changes_pair_the_adoption_round_with_the_next(tmp_path):
    """Before the adoption = that round's diagnosis, after = the next round's."""
    _write_round(tmp_path, 1, BEFORE)
    _write_round(tmp_path, 2, AFTER)
    hist = [_hrow(0), _hrow(1, "r1_x"), _hrow(2)]
    out = diagnosis_changes(tmp_path, hist)
    assert out == [{"round": 1, "id": "r1_x", "delta": diagnosis_delta(BEFORE, AFTER)}]


def test_changes_skip_a_missing_side_and_keep_the_latest(tmp_path):
    for r in (1, 2, 3):
        _write_round(tmp_path, r, BEFORE if r % 2 else AFTER)
    hist = [_hrow(0), _hrow(1, "a"), _hrow(2, "b"), _hrow(3, "c")]   # no round_004 diagnosis
    assert [c["id"] for c in diagnosis_changes(tmp_path, hist)] == ["a", "b"]
    assert [c["id"] for c in diagnosis_changes(tmp_path, hist, limit=1)] == ["b"]
    assert diagnosis_changes(tmp_path, hist, limit=0) == []


def test_prompt_shows_the_shift_of_an_adoption():
    changes = [{"round": 1, "id": "w", "delta": diagnosis_delta(BEFORE, AFTER)}]
    p = _prompt(_history(), changes=changes)
    block = p.split("## Error shift at recent adoptions", 1)[1].split("## Diagnosis digest")[0]
    assert "R1 adopted w (exemplar=base):" in block
    assert "- train FN missed 8->2; FP background 5->9" in block
    assert "- held_out" not in block             # an unchanged split has no line
    assert "cat FN 8->2, miss 0.800->0.200" in block and "dog FP 5->9" in block


def test_prompt_says_when_an_adoption_moved_nothing():
    p = _prompt(_history(), changes=[{"round": 1, "id": "w", "delta": {}}])
    assert "R1 adopted w (exemplar=base):\n- no change in error counts by kind" in p


def test_prompt_has_no_shift_block_without_changes():
    assert "## Error shift" not in _prompt(_history())


def test_shift_follows_the_history_window():
    """When the budget ladder lowers the history window to 0, the Error shift goes too."""
    from agentic_configuration_search.planner.llm import _shift_lines
    changes = [{"round": 1, "id": "w", "delta": {}}]
    assert _shift_lines(_history(), changes, 1)
    assert _shift_lines(_history(), changes, 0) == []


def test_loop_feeds_the_shift_of_round_one_into_round_two(big_root, tmp_path,  # noqa: F811
                                                          monkeypatch):
    """runner wiring — when round 1 adopts exemplar=base (class 2 is no longer missed),
    the round 2 prompt carries that adoption's diagnosis change."""
    monkeypatch.setattr(gateway, "infer_config", _fake_infer(_gt_lookup(big_root)))
    prompts = []

    def chat(messages, **kw):
        if kw.get("schema", {}).get("name") == "proposal":
            prompts.append(messages[-1]["content"])
        return {"candidates": [{"id": "ex", "axes": {"exemplar": "base"},
                                "rationale": "x"}]}

    out = run_rounds(big_root, out_dir=tmp_path / "run", planner="llm",
                     llm_chat=chat, rounds=2, **_fakes())
    assert out.decisions[1]["adopted"] is True
    assert "## Error shift" not in prompts[0]
    shift = prompts[1].split("## Error shift at recent adoptions", 1)[1]
    assert "R1 adopted r1_ex (exemplar=base):" in shift
    assert "->0" in shift.split("## Diagnosis digest")[0]   # the misses went to 0


def test_prompt_says_when_a_split_was_not_comparable():
    after = {**AFTER, "train": {**AFTER["train"], "n_images": 11}}
    changes = [{"round": 1, "id": "w", "delta": diagnosis_delta(BEFORE, after)}]
    p = _prompt(_history(), changes=changes)
    assert "- train not comparable (image count changed)" in p
    assert "no change in error counts" not in p


def test_prompt_says_no_kind_moved_when_only_held_out_classes_moved():
    """Only held_out class counts moved and the per-kind totals stayed — not a bare header."""
    changes = [{"round": 1, "id": "w",
                "delta": {"test": {"classes": {"cat": {"fn": [4, 3]}, "dog": {"fn": [0, 1]}}}}}]
    p = _prompt(_history(), changes=changes)
    assert "R1 adopted w (exemplar=base):\n- no change in error counts by kind" in p
