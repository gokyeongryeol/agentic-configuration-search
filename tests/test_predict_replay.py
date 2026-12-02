"""scripts/predict.py replays the champion's serving state — weights, classifier
artifact and its blend λ (the artifact alone would serve argmax reclassification,
which is not what won adoption)."""

import importlib.util
from pathlib import Path

import pytest

from agentic_configuration_search.infer import gateway

_SPEC = importlib.util.spec_from_file_location(
    "predict_script", Path(__file__).resolve().parents[1] / "scripts" / "predict.py")
predict = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(predict)


@pytest.fixture(autouse=True)
def _blend_off():
    gateway.set_classifier_blend(None)
    yield
    gateway.set_classifier_blend(None)


def _hooks(seen):
    return {"weights_ctl": lambda w: seen.append(("w", w)),
            "adapt_ctl": lambda p: seen.append(("a", p))}


def test_replay_applies_artifact_and_lambda():
    seen = []
    predict.apply_serving_state(_hooks(seen), {"weights": "/w/arm.json",
                                               "adapt_root": "/a", "adapt_lambda": 0.0})
    assert seen == [("w", Path("/w/arm.json")), ("a", Path("/a"))]
    assert gateway.classifier_blend() == 0.0               # relabel-only, not None


def test_replay_without_classifier_turns_the_blend_off():
    seen = []
    gateway.set_classifier_blend(0.5)
    predict.apply_serving_state(_hooks(seen), {"weights": None, "adapt_root": None,
                                               "adapt_lambda": None})
    assert seen == [("w", None), ("a", None)] and gateway.classifier_blend() is None


def test_replay_refuses_an_artifact_without_lambda():
    with pytest.raises(SystemExit, match="adapt_lambda"):
        predict.apply_serving_state(_hooks([]), {"weights": None, "adapt_root": "/a"})


def test_replay_loads_the_run_split_and_writes_original_names(tmp_path):
    """predict.py splits the dataset with the run's split.seed / fit_train_ratio and
    writes the dataset's original class names (the pipeline uses normalized ones)."""
    from agentic_configuration_search.config import config_from_dict
    from agentic_configuration_search.core.data import load_dataset
    from tests.test_class_names import _caps_dataset
    root = _caps_dataset(tmp_path / "caps")
    cfg = config_from_dict({"dataset": str(root),
                            "split": {"seed": 7, "fit_train_ratio": 0.6}})
    ds = predict.load_run_dataset(cfg)
    want = load_dataset(root, seed=7, fit_train_ratio=0.6)
    assert [e.file_name for e in ds.fit_dev.images] == \
        [e.file_name for e in want.fit_dev.images]
    assert [e.file_name for e in ds.fit_dev.images] != \
        [e.file_name for e in load_dataset(root).fit_dev.images]
    split = ds.holdout
    e = split.images[0]
    a = e.annotations[0]
    rows = predict.prediction_rows(split, [[{"category_id": a.category_id, "score": 0.9,
                                             "box": list(a.bbox_xyxy)}]],
                                   ds.ontology)
    assert rows[0]["category"] == ds.ontology.id_to_display[a.category_id]
    assert rows[0]["category"] in {"Cracks-Scratches", "Wheel"}
