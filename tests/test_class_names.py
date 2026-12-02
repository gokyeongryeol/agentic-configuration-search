"""Class-name normalization: strip capitals and special characters from the names
fed to the text encoder (YOLOE's CLIP text tower, trained on natural lowercase
text). Ids and slugs stay the same, so COCO joins and artifact paths do not change."""

import pytest

from agentic_configuration_search.core.coco import ClassDef, Ontology, normalize_aliases, prompt_name
from agentic_configuration_search.core.data import load_dataset
from tests.conftest import make_split


@pytest.mark.parametrize("raw, want", [
    ("Cracks-Scratches", "cracks scratches"),
    ("e-Clip Covered", "e clip covered"),
    ("Rail_Screw  Break", "rail screw break"),
    ("disconnector2", "disconnector2"),
    ("pointer tip", "pointer tip"),
    ("(Pot)hole/Crack.", "pot hole crack"),
    ("균열-A", "균열 a"),          # non-ASCII letters are kept
    ("!!!", "!!!"),               # if no character is left, the original name is used
])
def test_prompt_name(raw, want):
    assert prompt_name(raw) == want


def test_ontology_always_normalizes_and_keeps_raw_for_display():
    """The ontology normalizes names whatever path builds it. The original name stays for output only."""
    onto = Ontology.from_categories([{"id": 3, "name": "Corner-spalling", "supercategory": "none"},
                                     {"id": 5, "name": "Wheel", "supercategory": "none"}])
    assert onto.id_to_name == {3: "corner spalling", 5: "wheel"}
    assert onto.name_to_id == {"corner spalling": 3, "wheel": 5}
    assert onto.id_to_display == {3: "Corner-spalling", 5: "Wheel"}
    assert onto.id_to_slug == {3: "corner_spalling", 5: "wheel"}
    # a directly built ClassDef (tests, artifacts) follows the same rule
    direct = Ontology([ClassDef(id=1, name="Cat-A", slug="cat_a")])
    assert direct.id_to_name == {1: "cat a"} and direct.id_to_display == {1: "Cat-A"}
    # artifact round trip — the original name is preserved
    back = Ontology.from_dict(onto.to_dict())
    assert back.id_to_name == onto.id_to_name and back.id_to_display == onto.id_to_display


def test_ontology_normalization_collision_is_error():
    with pytest.raises(ValueError, match="pot hole"):
        Ontology.from_categories([{"id": 1, "name": "Pot-hole", "supercategory": "none"},
                                  {"id": 2, "name": "pot hole", "supercategory": "none"}])


def test_manual_aliases_are_normalized():
    assert normalize_aliases({"Cracks-Scratches": "Crack OR Scratch", "wheel": "train_wheel"}) == {
        "cracks scratches": "crack or scratch", "wheel": "train wheel"}
    assert normalize_aliases(None) == {}


CAPS = [{"id": 0, "name": "Defects", "supercategory": "none"},
        {"id": 1, "name": "Cracks-Scratches", "supercategory": "Defects"},
        {"id": 2, "name": "Wheel", "supercategory": "Defects"}]


def _caps_dataset(root):
    size = lambda i: 20 + (i % 3) * 10  # noqa: E731
    make_split(root / "train", [{"name": f"tr{i:02d}.png", "w": 100, "h": 80,
                                 "anns": [(1 if i % 2 else 2, 10, 10, size(i), size(i))]}
                                for i in range(12)], CAPS)
    make_split(root / "valid", [{"name": f"t{i}.png", "w": 100, "h": 80,
                                 "anns": [(1 if i < 4 else 2, 10, 10, size(i), size(i))]}
                                for i in range(8)], CAPS)
    make_split(root / "test", [{"name": "v.png", "w": 100, "h": 80,
                                "anns": [(1, 10, 10, 20, 20)]}], CAPS)
    return root


def test_load_dataset_uses_normalized_names_everywhere(tmp_path):
    ds = load_dataset(_caps_dataset(tmp_path / "ds"))
    want = {1: "cracks scratches", 2: "wheel"}
    for split in (ds.train, ds.fit_train, ds.fit_dev, ds.holdout):
        assert split.ontology.id_to_name == want
    assert ds.ontology.id_to_display == {1: "Cracks-Scratches", 2: "Wheel"}


def test_no_raw_class_name_reaches_the_detector(tmp_path, monkeypatch):
    """Guard: running the loop on class names with capitals and special characters,
    no unnormalized name appears in the prompt text sent to the detector (every
    text and visual query)."""
    import numpy as np
    from agentic_configuration_search.core.coco import Split
    from agentic_configuration_search.infer import gateway
    from agentic_configuration_search.loop.runner import run_rounds

    root = _caps_dataset(tmp_path / "caps")
    by_path = {}
    for name in ("train", "valid"):
        s = Split.load(root / name)
        for e in s.images:
            by_path[str(s.image_path(e))] = e
    texts: set[str] = set()

    def fake(ctx, client, config, queries, ontology, image_paths, alias_to_name=None, **kw):
        for q in queries or []:
            for p in q.get("prompts", []):
                texts.add(p["text"])
        return [[{"box": list(a.bbox_xyxy), "score": 0.9, "category_id": a.category_id,
                  "sources": ["full"]} for a in by_path[str(pth)].annotations] for pth in image_paths]

    monkeypatch.setattr(gateway, "infer_config", fake)
    run_rounds(root, out_dir=tmp_path / "run", planner="deterministic", rounds=2,
               encode_fn=lambda cid, paths: np.array([[float(i), 0.0] for i in range(len(paths))]),
               caption_fn=lambda rows: {r["id"]: ["a look"] for r in rows},
               vlm_caption_fn=lambda rows: {r["id"]: ["a look"] for r in rows},
               refine_alias_fn=lambda name, cn, pool, others: {"alias": pool[0], "reason": "t"},
               refine_negatives_fn=lambda name, cn, pool, mk, src: {"keep": pool[:1], "rejected": []},
               client=object())
    assert texts, "no query was recorded — the guard checks nothing"
    raw = {"Cracks-Scratches", "Wheel"}
    assert not texts & raw, texts
    assert all(t == prompt_name(t) for t in texts), texts
