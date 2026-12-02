"""One-shot worker that trains the SigLIP2+LoRA crop classifier.

**Runs with the worker venv python (`services.paths.VLLM_VENV`, env ACS_VLLM_VENV)**,
which must have torch, transformers and peft (Apache-2.0). The package proper
is torch-free, so in-process training is impossible; exiting also releases the
GPU entirely.
**Imports only stdlib + torch + transformers + peft + PIL.**

Hyperparameters are fixed universal-best constants — not a search axis. The
output checkpoint contract matches the loader in clients.yoloe._CropReclassifier:
    {"state_dict", "state_dict_format": "trainable", "num_classes",
     "classifier_model": "siglip"}
state_dict holds only the parameters training changes (LoRA adapter and the
classification head, a few MB). The backbone is rebuilt by the loader from the
same MODEL_NAME's pretrained weights (HF cache) — if those weights change, this
checkpoint becomes a different model.
label 0 = background, label i+1 = class_names[i] (ascending category id).

Input manifest (jsonl): rows of {"crop_path": str, "label": int}.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

# Universal-best — fixed constants, not a search axis
# (tests/test_crop_classifier.py keeps these in sync with the fitting-side copy)
MODEL_NAME = "google/siglip2-base-patch16-224"
LORA_R = 16
LORA_ALPHA = 32
LORA_TARGET = ["q_proj", "k_proj", "v_proj", "out_proj"]   # "qkvo"
LORA_DROPOUT = 0.05
LR = 5e-4
EPOCHS = 20                # training length without --max-steps — runs to the end and keeps the last weights
BATCH_SIZE = 8


def is_trainable_key(name: str) -> bool:
    """Parameters training changes — the LoRA adapter and the classification
    head. Must be the same rule as clients.yoloe._is_trainable_key so the
    loader puts every one of them back."""
    return "lora_" in name or "classifier" in name


def freeze_to_trainable(model) -> None:
    """Train only LoRA and the head (peft's default freezes the head)."""
    for name, p in model.named_parameters():
        p.requires_grad = is_trainable_key(name)


def save_checkpoint(model, num_classes: int, out) -> None:
    """Save only the trained parameters — the backbone is rebuilt from MODEL_NAME."""
    import torch

    state = {k: v for k, v in model.state_dict().items() if is_trainable_key(k)}
    torch.save({"state_dict": state,
                "state_dict_format": "trainable",
                "num_classes": num_classes,
                "classifier_model": "siglip"}, out)


def build_model(num_classes: int):
    """SigLIP2 classifier + LoRA (qkvo). Must match the rebuild in clients.yoloe
    for state_dict keys to line up (LoRA r/alpha/target determine key structure)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL_NAME, num_labels=num_classes, ignore_mismatched_sizes=True)
    lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                          target_modules=LORA_TARGET, bias="none")
    model = get_peft_model(model, lora_cfg)
    freeze_to_trainable(model)
    return model, processor


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="crop manifest jsonl")
    parser.add_argument("--num-classes", type=int, required=True, help="number of classes, including background")
    parser.add_argument("--out", required=True, help="output path for classifier.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="fix the training length in optimizer steps — trains exactly this "
                             "many steps instead of EPOCHS")
    args = parser.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit(f"--max-steps {args.max_steps} — must be at least 1")

    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    with open(args.manifest, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    if not records:
        raise SystemExit("manifest is empty — no crops to train on")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    # No early stopping — every crop goes into training, and the last weights after
    # the fixed length (EPOCHS or --max-steps) are saved. The loop decides adoption
    # with the fit_dev λ grid (loop.adapt_round)

    model, processor = build_model(args.num_classes)
    model = model.to(args.device)

    class CropDataset(Dataset):
        def __init__(self, recs):
            self.recs = recs

        def __len__(self):
            return len(self.recs)

        def __getitem__(self, i):
            r = self.recs[i]
            image = Image.open(r["crop_path"]).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt")["pixel_values"][0]
            return pixel_values, torch.tensor(int(r["label"]), dtype=torch.long)

    # Class imbalance is corrected by the sampler only (no loss weighting) so
    # minority classes learn when background dominates. Falls back to shuffle if
    # there is only one label
    labels = [int(r["label"]) for r in records]
    counts = Counter(labels)
    sampler = None
    if len(counts) > 1:
        weights = torch.as_tensor([1.0 / counts[l] for l in labels], dtype=torch.double)
        gen = torch.Generator()
        gen.manual_seed(args.seed)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                        replacement=True, generator=gen)
    train_loader = DataLoader(CropDataset(records), batch_size=BATCH_SIZE,
                              shuffle=sampler is None, sampler=sampler, num_workers=4)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR)

    def train_step(pixel_values, y) -> None:
        pixel_values, y = pixel_values.to(args.device), y.to(args.device)
        optimizer.zero_grad(set_to_none=True)
        out = model(pixel_values=pixel_values, labels=y)
        out.loss.backward()
        optimizer.step()

    total = args.max_steps if args.max_steps is not None else EPOCHS * len(train_loader)
    model.train()
    done = 0
    while done < total:                 # with a step budget the loader is cycled
        for pixel_values, y in train_loader:
            train_step(pixel_values, y)
            done += 1
            if done >= total:
                break
    print(f"step {done}/{total} done", flush=True)

    save_checkpoint(model, args.num_classes, args.out)
    print(f"saved: {args.out} (num_classes={args.num_classes}, "
          f"train={len(records)}, steps={done})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
