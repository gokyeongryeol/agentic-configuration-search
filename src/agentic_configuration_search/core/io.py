"""Shared loader leaf — jsonl, prompt boxes, prompt safety guard.

Run/split loading lives in core/data.py.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

from .prompts import PromptBox


def data_uri(image: Image.Image) -> str:
    """PIL image -> JPEG base64 data URI (OpenAI multimodal image_url format)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

# Minimum prompt-box side length (px) — smaller boxes resize to a 0-pixel
# crop and fail. A safety guard applied always, independent of quality filters.
MIN_PROMPT_PX = 2.0


def promptable(bbox_xyxy) -> bool:
    """Whether this box can be used as a visual prompt (i.e. is croppable)."""
    x1, y1, x2, y2 = bbox_xyxy
    return (x2 - x1) >= MIN_PROMPT_PX and (y2 - y1) >= MIN_PROMPT_PX


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_prompt_boxes(path: Path) -> dict[str, list[PromptBox]]:
    data = json.loads(Path(path).read_text())
    return {name: [PromptBox(class_name=name, image=e["image"], bbox_xyxy=e["bbox_xyxy"])
                   for e in entries]
            for name, entries in data.items()}


# Score keys — the decision metric's (objective) value lives under `objective_f`-family
# keys. Artifacts written with `micro_f_beta`-family keys (runs with no objective
# record — their values are micro F(β)) are still read for display and aggregation.
_OLD_SCORE, _NEW_SCORE = "micro_f_beta", "objective_f"
# detection and count arrays — large and free of score keys; not walked
_SCORE_SKIP = ("records", "floor_records", "fit_dev_counts", "fit_dev_counts_raw")


def upgrade_score_keys(obj):
    """A run artifact (JSON) with `micro_f_beta`-family keys renamed to the
    `objective_f` family — returns a **new value**.

    Where the new key already exists in the same place, the new key wins. Those
    runs' values are micro F(β), and they record no objective (an unknown objective
    is micro). A read-only fallback — a resume requires the objective and β records."""
    if isinstance(obj, list):
        return [upgrade_score_keys(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        nk = k.replace(_OLD_SCORE, _NEW_SCORE) if isinstance(k, str) and _OLD_SCORE in k else k
        if nk != k and nk in obj:
            continue
        out[nk] = v if k in _SCORE_SKIP else upgrade_score_keys(v)
    return out
