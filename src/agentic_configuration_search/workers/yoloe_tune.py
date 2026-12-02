"""YOLOE fine-tune worker — one-shot subprocess (torch allowed here).

Trainer for the `tune` axis (preset `bb-ft_neck-ft_head-ft`, fitting.tune.PRESET):
- **Training scope**: full fine-tuning of the whole detector — backbone, neck
  and head (YOLOESegment26). The backbone (the first `len(yaml["backbone"])`
  modules) trains at `lr0 × --backbone-lr-scale`, so the pretrained features move
  less than the layers above them. The text and visual prompt paths outside the
  trained loss stay as they are: text embeddings come from the frozen CLIP text
  tower, and the visual prompt encoder (SAVPE) gets no gradient from
  text-prompted training.
- **Preserve promptability**: the YOLOEPE (linear probing) trainer fuses text
  embeddings into the head, destroying open-vocab ability and parameter shapes.
  Use the non-fusing YOLOESegTrainer instead and feed txt_feats (without_reprta —
  reprta is trained inside the model) in the batch (same as
  WorldTrainer.preprocess_batch).
- **Start from the base exactly**: the released checkpoint is saved fused (each
  Conv's BatchNorm folded into the conv weight and a conv bias), while the
  trainer builds an unfused model from the yaml. Loading by key would keep the
  conv weights but drop every folded bias and leave BatchNorm at its fresh
  init. `restore_fused_bias` puts each folded bias into its BatchNorm's shift
  with an identity scale and statistics, so the trainer's model computes the
  base function, and `check_matches_base` refuses to train otherwise.
- **Frozen BatchNorm statistics**: every BatchNorm stays in eval mode
  (`FrozenStatsBatchNorm2d`) — it normalizes with the stored statistics, never
  the batch's, and only its scale and shift learn. The folded ones have no
  statistics to start from, normalizing with batch statistics would change the
  function at the first step, and the head's contrastive `norm` (stored in the
  base as is) would drift with the batches and shift the class logits.
- **Fixed length, no early stopping**: the caller turns the step budget into
  `--epochs` (fitting.tune.schedule). Training runs to the end with val=False and
  the last weights are used (the trainer's own check after the last epoch
  picks nothing).
- **Output**: the trained model is fused the same way as the base, and only the
  tensors that **differ from base** are kept, in float32 — the material for the
  interpolation θ_λ = (1−λ)·θ_base + λ·θ_tuned. Keys and meaning match the base
  checkpoint, tensors training left unchanged are dropped, so λ=0 is bit-exact
  base and the file is about the size of the trained parameters.
- Labels are boxes only, so seg labels are **box-rectangle polygons** (made on
  the export side). Mask quality is irrelevant — only boxes are consumed.

Path arguments crossing the process boundary must be absolute (the worker's cwd
may differ from the caller's).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn


class FrozenStatsBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm that always runs in eval mode — normalizes with the stored
    statistics and never updates them; weight and bias still learn. Defined at
    module level so the trainer's checkpoints can pickle it."""

    def train(self, mode: bool = True):
        return super().train(False)


def restore_fused_bias(model, base_sd: dict) -> int:
    """Make the unfused trainer model compute the fused base exactly.

    For every Conv/ConvTranspose with a BatchNorm whose folded bias the base
    holds (`<name>.conv.bias` / `<name>.conv_transpose.bias`), the BatchNorm
    becomes an identity with that bias as its shift: weight 1, bias = folded
    bias, running mean 0, running var 1 - eps (so var + eps is 1). The conv
    weights were already loaded by key. Every such BatchNorm also becomes a
    FrozenStatsBatchNorm2d. Returns the number of BatchNorms restored."""
    n = 0
    for name, m in model.named_modules():
        bn = getattr(m, "bn", None)
        if not isinstance(bn, nn.BatchNorm2d):
            continue
        key = next((f"{name}.{a}.bias" for a in ("conv", "conv_transpose")
                    if f"{name}.{a}.bias" in base_sd), None)
        if key is None:
            continue
        bias = base_sd[key]
        if bias.shape != bn.bias.shape:
            continue                    # nc-dependent layer — not served, see the output filter
        with torch.no_grad():
            bn.weight.fill_(1.0)
            bn.bias.copy_(bias.to(bn.bias))
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
        bn.__class__ = FrozenStatsBatchNorm2d
        n += 1
    return n


def freeze_batchnorm_stats(model) -> int:
    """Every BatchNorm2d still training its statistics becomes a
    FrozenStatsBatchNorm2d — including the ones no conv folds into (the head's
    contrastive `norm`), whose stored statistics would otherwise drift with the
    batches and shift the class logits. Returns how many were frozen."""
    n = 0
    for m in model.modules():
        if type(m) is nn.BatchNorm2d:
            m.__class__ = FrozenStatsBatchNorm2d
            n += 1
    return n


def fused_state(model) -> dict:
    """The model's float32 state_dict with every Conv/ConvTranspose + BatchNorm
    pair folded the way the released checkpoint is (the base key layout):
    w' = w·γ/√(var+eps) per output channel, b' = β − mean·γ/√(var+eps) (+ the
    conv's own bias, scaled). Folding is done on tensors only — the model's own
    `fuse()` also reshapes the head, which the base checkpoint does not."""
    sd = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    for name, m in model.named_modules():
        bn = getattr(m, "bn", None)
        if not isinstance(bn, nn.BatchNorm2d):
            continue
        attr = next((a for a in ("conv", "conv_transpose") if hasattr(m, a)), None)
        if attr is None:
            continue
        p = f"{name}.bn."
        gamma, beta = sd.pop(p + "weight"), sd.pop(p + "bias")
        mean, var = sd.pop(p + "running_mean"), sd.pop(p + "running_var")
        sd.pop(p + "num_batches_tracked", None)
        scale = gamma / torch.sqrt(var + bn.eps)
        w = sd[f"{name}.{attr}.weight"]
        shape = [1] * w.dim()
        shape[1 if attr == "conv_transpose" else 0] = -1
        sd[f"{name}.{attr}.weight"] = w * scale.view(shape)
        own = sd.get(f"{name}.{attr}.bias")
        sd[f"{name}.{attr}.bias"] = beta - mean * scale + (own * scale if own is not None else 0.0)
    return sd


def check_matches_base(model, base_sd: dict, atol: float = 1e-5) -> list[str]:
    """Fuse a copy and compare it with the base on every key of the same shape;
    raise on a missing key or a value off by more than atol. Returns the keys
    skipped for a shape difference (nc-dependent layers)."""
    fused = fused_state(model)
    skipped, bad = [], []
    for k, b in base_sd.items():
        v = fused.get(k)
        if v is None:
            bad.append(f"{k} (missing)")
        elif v.shape != b.shape:
            skipped.append(k)
        elif not torch.allclose(v.float().cpu(), b.float().cpu(), atol=atol, rtol=0):
            diff = (v.float().cpu() - b.float().cpu()).abs().max()
            bad.append(f"{k} (max diff {diff:.3g})")
    if bad:
        raise RuntimeError(f"the trainer's model does not start from the base — {len(bad)} "
                           f"tensors differ: {bad[:5]}")
    return skipped


def split_backbone_groups(optimizer, backbone_params: set[int], scale: float) -> None:
    """Split every param group into (non-backbone, backbone) groups, the backbone
    one at `lr × scale`. Each half keeps the group's options, its `param_group`
    tag included, so the trainer's per-tag rules (bias warmup, weight decay)
    apply to both halves. The scheduler reads each group's lr as its initial lr, so
    the scale holds through warmup and decay. scale 1.0 leaves the optimizer as is."""
    if scale == 1.0:
        return
    groups = []
    for g in optimizer.param_groups:
        rest = [p for p in g["params"] if id(p) not in backbone_params]
        bb = [p for p in g["params"] if id(p) in backbone_params]
        opts = {k: v for k, v in g.items() if k != "params"}
        if rest:
            groups.append({**opts, "params": rest})
        if bb:
            groups.append({**opts, "params": bb, "lr": g["lr"] * scale})
    optimizer.param_groups.clear()
    for g in groups:
        optimizer.add_param_group(g)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="base checkpoint (.pt, absolute path)")
    ap.add_argument("--data", required=True, help="data.yaml (absolute path)")
    ap.add_argument("--out", required=True, help="output path for the tuned state_dict delta (.pt)")
    ap.add_argument("--project", required=True, help="ultralytics run directory")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--nbs", type=int, default=8,
                    help="nominal batch — the trainer accumulates gradients over nbs / batch batches")
    ap.add_argument("--lr0", type=float, default=1e-3)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.1)
    ap.add_argument("--cos-lr", action="store_true", help="cosine schedule (default linear)")
    ap.add_argument("--warmup-epochs", type=float, default=None,
                    help="warmup length in epochs (default: the trainer's own)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from ultralytics import YOLOE
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.yoloe import YOLOESegTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    scale = args.backbone_lr_scale
    start: dict = {}                    # what get_model did, for the meta record

    class TuneSegTrainer(YOLOESegTrainer):
        """YOLOESegTrainer + txt_feats injection — promptable training without
        fusing — and a lower lr for the backbone."""

        _pe_cache: dict = {}

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if weights is not None:
                base_sd = {k: v.detach().float().cpu() for k, v in
                           unwrap_model(weights).state_dict().items()}
                start["restored_bn"] = restore_fused_bias(model, base_sd)
                start["frozen_other_bn"] = freeze_batchnorm_stats(model)
                start["start_shape_skipped"] = check_matches_base(model, base_sd)
            return model

        def build_optimizer(self, model, *a, **kw):
            optimizer = super().build_optimizer(model, *a, **kw)
            net = unwrap_model(model)
            n_bb = len(net.yaml["backbone"])
            backbone = {id(p) for m in net.model[:n_bb] for p in m.parameters()}
            split_backbone_groups(optimizer, backbone, scale)
            return optimizer

        def preprocess_batch(self, batch):
            batch = DetectionTrainer.preprocess_batch(self, batch)
            texts = list(itertools.chain(*batch["texts"]))
            missing = sorted({t for t in texts if t not in self._pe_cache})
            if missing:
                pe = unwrap_model(self.model).get_text_pe(
                    missing, batch=len(missing), without_reprta=True,
                    cache_clip_model=True)
                self._pe_cache.update(dict(zip(missing, pe.squeeze(0))))
            txt_feats = torch.stack([self._pe_cache[t] for t in texts]).to(
                self.device)
            batch["txt_feats"] = txt_feats.reshape(
                len(batch["texts"]), -1, txt_feats.shape[-1])
            # The (lazy) criterion snapshots head.nc — the pretrained head has
            # nc=80 (max text slots), but our batch's text slots equal the dataset
            # class count. Set it before the first loss so the BCE target width
            # matches pred.
            unwrap_model(self.model).model[-1].nc = batch["txt_feats"].shape[1]
            return batch

    model = YOLOE(args.model)
    base_state = {k: v.detach().clone().float()
                  for k, v in model.model.state_dict().items()}
    extra = {} if args.warmup_epochs is None else {"warmup_epochs": args.warmup_epochs}
    model.train(
        data=args.data, trainer=TuneSegTrainer,
        epochs=args.epochs, batch=args.batch, nbs=args.nbs, imgsz=args.imgsz,
        optimizer="AdamW", lr0=args.lr0,   # 'auto' ignores lr0 — pin explicitly
        # every group warms up from 0 — the trainer's bias warmup starts at 0.1, which it
        # turns off itself for Adam only under optimizer='auto' ("no higher than 0.01 for Adam")
        warmup_bias_lr=0.0,
        cos_lr=args.cos_lr, freeze=None,
        seed=args.seed, device=args.device,
        val=False, plots=False, amp=False, workers=args.workers, compile=False,
        project=args.project, name="train", exist_ok=True, verbose=False, **extra)

    if not start.get("restored_bn"):
        raise RuntimeError("no BatchNorm was restored from the base — not a fused checkpoint?")
    trained = fused_state(unwrap_model(model.trainer.model))
    delta: dict = {}
    skipped_shape: list[str] = []
    for k, v in trained.items():
        b = base_state.get(k)
        if b is None or b.shape != v.shape:
            # The trainer model is built with the data's nc, so nc-dependent
            # shapes (e.g. Proto26's semantic branch — training loss only; serving
            # uses return_semantic=False) differ from base (nc=80). These keys are
            # unused in serving, so drop them.
            skipped_shape.append(k)
            continue
        v = v.detach().float().cpu()
        if not torch.equal(v, b.cpu()):
            delta[k] = v.clone()
    if not delta:
        raise RuntimeError("tuned delta is empty — training changed no tensor")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(delta, out)
    (out.parent / "tune_meta.json").write_text(json.dumps({
        "backbone_modules": len(unwrap_model(model.trainer.model).yaml["backbone"]),
        "keys": len(delta), "base_keys": len(base_state), **start,
        "shape_skipped": skipped_shape,
        "epochs": args.epochs, "batch": args.batch, "nbs": args.nbs,
        "lr0": args.lr0, "backbone_lr_scale": scale, "cos_lr": args.cos_lr,
        "warmup_epochs": args.warmup_epochs, "seed": args.seed}, indent=1))
    print(f"saved tuned delta: {out} (keys={len(delta)}/{len(base_state)}, "
          f"shape_skipped={len(skipped_shape)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
