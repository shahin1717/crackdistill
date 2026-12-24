#!/usr/bin/env python3
"""
Fine-tune SAM 3's concept (text) mode on Crack500 crops with the prompt "crack" (Trello: Experiment 8, text mode).

SAM 3's concept mode is a DETR-style detector on top of a vision-language backbone:

  frozen    the ViT trunk and its neck (vision encoder) and the text encoder; at the pinned commit the ViT cannot run
            with gradients (sam3/perflib/fused.py: addmm_act raises "Expected grad to be disabled"), and the text
            features of the one prompt never change. The geometry encoder is frozen too (no box prompts are used).
  trained   the fusion encoder and the decoder (model.transformer), the score head (dot_prod_scoring) and the
            segmentation head (pixel decoder + mask predictor)
  loss      Meta's own detector loss at the pinned commit (sam3/train/loss): Hungarian matching
            (BinaryHungarianMatcherV2, focal), box L1 + GIoU, IABCEMdetr classification with the presence loss, and the
            mask loss (focal + Dice) that Meta's example config ships commented out. One-to-many (DAC) queries are
            supervised with the one-to-many matcher, weight 2. Weights as in the config's segmentation variant.
  targets   GT connected components >= 50 px of each crop, as boxes (normalised cx cy w h) and masks; crops without
            any are skipped, as in E8 box mode
  optimiser Meta's recipe for the transformer: AdamW lr 8e-5, weight decay 0.1 (0 for biases and norms), gradient
            clip 0.1, batch 1, inverse-square-root schedule (warm-up 20, timescale 20, cool-down 20)
  precision training forward and backward of the detector in float32 by default (--train-precision): run 1 trained
            under bfloat16 autocast and ~1% of the steps in its second epoch gave non-finite gradients from a finite
            loss, which stopped it after one epoch. A T4 has no bfloat16 units, so float32 costs memory, not much time.
            Validation and prediction keep crack_eval's bfloat16 autocast, the protocol's precision.

The trunk takes ~3 s per crop on a T4 and does not change, so its output (1024 x 72 x 72, stored losslessly) is cached
once (`cache`); training then runs the frozen neck, the trained detector and the loss on the cached trunk output.
Flips need one cache per flip (--variants, as in E8 box mode).

The validation map during training is built exactly as crack_eval.SAM3Text builds it: instance score
sigmoid(logit) x sigmoid(presence), instances above 0.05 kept, pixel-wise maximum of score x upsampled mask probability,
stored as uint8 (p * 255). Pooled F1 is computed on that map over the threshold grid of crack_eval.

Commands
  smoke    with N train crops in memory: (1) the cached-trunk path gives the same zero-shot map as crack_eval.SAM3Text,
           (2) training steps on those crops lower the loss and raise F1, (3) seconds per step and peak memory
  cache    trunk output of one split (and flip variants) to --cache-dir, optionally one shard per GPU (--shard k/n)
  verify   every expected cache file loads with the right shape and finite values; a random sample is recomputed
  train    the fine-tuning loop; writes sam3_text_ft.pt (best val F1 over the threshold grid) and history.json
  predict  crack_eval.py predict with the fine-tuned weights loaded (crack_eval.py itself is unchanged, so the frozen
           protocol's evaluator hash still holds): --model sam3_text --weights sam3_text_ft.pt, all other options as
           in crack_eval.py

Runs in the SAM 3 environment (python 3.12, sam3 pinned at the commit of E6b / E10, plus torchmetrics for Meta's loss).

Usage
  python scripts/sam3_text_finetune.py smoke --crack500 data/datasets/crack500 --revision REV --n 8 --steps 40
  python scripts/sam3_text_finetune.py cache --split traincrop --variants 2 --shard 0/2 --cache-dir /tmp/sam3_trunk
  python scripts/sam3_text_finetune.py train --cache-dir /tmp/sam3_trunk --variants 2 --epochs 8 --out runs/sam3_text_ft
  python scripts/sam3_text_finetune.py predict --model sam3_text --weights runs/sam3_text_ft/sam3_text_ft.pt \\
      --name sam3_text_ft --split valcrop --crack500 data/datasets/crack500 --out runs/eval
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import crack_eval
from scripts.crack_eval import THRESHOLDS, sha256
from scripts.sam2_teacher_finetune import instances, pairs, read_pair

VARIANTS = ("none", "h", "v", "hv")          # flips: none, horizontal, vertical, both
CONFIDENCE = crack_eval.SAM3Text.CONFIDENCE  # instances kept in the map, as in the shared protocol
TRUNK_SHAPE = (1, 1024, 72, 72)              # ViT-H/14 at 1008 px
TRAINED = ("transformer", "dot_prod_scoring", "segmentation_head")
RECIPE = "sam3_text_finetune: frozen ViT + neck + text encoder + geometry encoder; Meta's detector loss with masks"

# Meta's loss and matcher settings (sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml,
# segmentation variant) and its optimiser settings for the transformer.
LOSS_CFG = {"matcher": {"cost_class": 2.0, "cost_bbox": 5.0, "cost_giou": 2.0, "focal": True, "alpha": 0.25,
                        "gamma": 2.0, "stable": False},
            "o2m_matcher": {"alpha": 0.3, "threshold": 0.4, "topk": 4}, "o2m_weight": 2.0,
            "boxes": {"loss_bbox": 5.0, "loss_giou": 2.0},
            "ce": {"weight_dict": {"loss_ce": 20.0, "presence_loss": 20.0}, "pos_weight": 10.0, "alpha": 0.25,
                   "gamma": 2, "use_presence": True, "pos_focal": False, "pad_n_queries": 200, "pad_scale_pos": 1.0,
                   "weak_loss": False},
            "masks": {"weight_dict": {"loss_mask": 200.0, "loss_dice": 10.0}, "focal_alpha": 0.25, "focal_gamma": 2.0},
            "normalization": "local"}
OPT_CFG = {"lr": 8e-5, "weight_decay": 0.1, "clip": 0.1, "warmup": 20, "timescale": 20, "cooldown": 20}


# ─────────────────────────────── helpers without torch / sam3 ───────────────────────────────

def flip(a, variant):
    """Flip an HxW(xC) array as named by `variant` (a copy, contiguous)."""
    if "h" in variant:
        a = a[:, ::-1]
    if "v" in variant:
        a = a[::-1]
    return np.ascontiguousarray(a)


def targets_np(gt):
    """GT instances of one crop: masks (N x H x W bool) and boxes in normalised cx, cy, w, h (N x 4 float32).

    Components >= 50 px as in E8 box mode (sam2_teacher_finetune.instances). The box spans the component's pixels:
    x from xs.min() to xs.max() + 1, so a one-pixel-wide component has width 1 / W.
    """
    masks, boxes = instances(gt.astype(np.uint8))
    h, w = gt.shape
    if not masks:
        return np.zeros((0, h, w), bool), np.zeros((0, 4), np.float32)
    b = boxes.astype(np.float64)
    x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2] + 1, b[:, 3] + 1
    cxcywh = np.stack([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h], 1)
    return np.stack(masks).astype(bool), cxcywh.astype(np.float32)


def to_u8(prob):
    """A probability map as the shared protocol stores it (uint8, p * 255)."""
    return np.clip(np.round(prob * 255), 0, 255).astype(np.uint8)


def new_counts():
    return {t: np.zeros(3, np.int64) for t in THRESHOLDS}            # tp, fp, fn per threshold


def add_counts(acc, u8, gt):
    """Add one image's pixel counts at every threshold (map >= round(t * 255), as crack_eval)."""
    g = gt.astype(bool)
    for t in THRESHOLDS:
        p = u8 >= round(t * 255)
        acc[t] += (int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum()))


def summarize(acc):
    """Pooled F1 at 0.5 and at the best threshold of the grid."""
    f1 = {t: 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1) for t, c in acc.items()}
    best = max(f1, key=f1.get)
    c = acc[best]
    return {"f1": f1[best], "threshold": best, "f1_at_0.5": f1[0.5],
            "precision": c[0] / max(c[0] + c[1], 1), "recall": c[0] / max(c[0] + c[2], 1)}


def inv_sqrt_lr(step, total, base, warmup, timescale, cooldown):
    """Meta's InverseSquareRootParamScheduler (sam3/train/optim/schedulers.py) as a function of the step."""
    lr = base
    if warmup < step:
        lr = lr / math.sqrt((step + timescale - warmup) / timescale)
    if warmup:
        lr = lr * min(1.0, step / warmup)
    if cooldown:
        lr = lr * min(1.0, (total - step) / cooldown)
    return max(lr, 0.0)


def budget_epochs(budget_h, train_crops, s_per_step, val_crops, s_per_val, max_epochs=20, min_epochs=1):
    """How many epochs fit in `budget_h` hours: each epoch is one step per train crop plus one val pass."""
    per_epoch = train_crops * s_per_step + val_crops * s_per_val
    first_val = val_crops * s_per_val
    n = int((budget_h * 3600 - first_val) // per_epoch)
    return max(min_epochs, min(max_epochs, n))


# ─────────────────────────────── the model ───────────────────────────────

class TextModel:
    """SAM 3 concept mode split at the trunk: cached trunk output in, grounding outputs out.

    The frozen part (trunk, neck, text encoder) runs under no_grad; the detector (TRAINED modules) runs with gradients
    in train mode. Built without instance interactivity, so SAM 3's tracker (and its process-wide autocast) is not
    built.
    """

    def __init__(self, revision, prompt="crack", device="cuda", train_precision="fp32"):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch = torch
        self.ckpt = crack_eval.sam3_checkpoint(revision)
        _, self.sam3 = crack_eval.load_sam3(False, self.ckpt)
        self.sam3 = self.sam3.to(device).eval()
        self.device = torch.device(device)
        self.proc = Sam3Processor(self.sam3, device=device, confidence_threshold=CONFIDENCE)
        self.vb = self.sam3.backbone.vision_backbone
        self.prompt = prompt
        self.train_precision = train_precision
        with torch.no_grad(), self.autocast():
            self.text = {k: v.detach() for k, v in self.sam3.backbone.forward_text([prompt], device=device).items()
                         if torch.is_tensor(v)}

    def autocast(self):
        """bfloat16 autocast without the weight-cast cache (each forward casts the current weights)."""
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16, cache_enabled=False)

    def trunk(self, img):
        """Trunk output of one RGB uint8 image, preprocessed exactly as Sam3Processor.set_image (1 x 1024 x 72 x 72)."""
        from PIL import Image
        from torchvision.transforms import v2
        torch = self.torch
        with torch.no_grad(), self.autocast():
            image = v2.functional.to_image(Image.fromarray(img)).to(self.device)
            image = self.proc.transform(image).unsqueeze(0)
            return self.vb.trunk(image)[-1]

    @staticmethod
    def pack(x):
        """Trunk output as numpy for the cache: bfloat16 bits as int16 (lossless), else float16."""
        import torch
        x = x.detach().cpu()
        if x.dtype == torch.bfloat16:
            return {"x": x.view(torch.int16).numpy(), "dt": np.array("bf16")}
        return {"x": x.half().numpy(), "dt": np.array("f16")}

    def unpack(self, f):
        torch = self.torch
        x = torch.from_numpy(np.asarray(f["x"]))
        x = x.view(torch.bfloat16) if str(f["dt"]) == "bf16" else x
        return x.to(self.device)

    def backbone_out(self, x):
        """Sam3VLBackbone.forward_image after the trunk (neck convs + position encoding + scalp), plus the text."""
        torch = self.torch
        with torch.no_grad(), self.autocast():
            feats, pos = [], []
            for conv in self.vb.convs:
                f = conv(x)
                feats.append(f)
                pos.append(self.vb.position_encoding(f).to(f.dtype))
            scalp = self.sam3.backbone.scalp
            if scalp > 0:
                feats, pos = feats[:-scalp], pos[:-scalp]
        return {"vision_features": feats[-1], "vision_pos_enc": pos, "backbone_fpn": feats,
                "sam2_backbone_out": None, **self.text}

    def ground(self, bb, find_target=None):
        """forward_grounding on a backbone_out dict (matching is done inside in train mode).

        Inference (no target) runs under bfloat16 autocast as crack_eval.SAM3Text; a training forward runs in float32
        (frozen features cast up) unless train_precision is "bf16".
        """
        if find_target is not None and self.train_precision == "fp32":
            with self.torch.autocast("cuda", enabled=False):
                return self.sam3.forward_grounding(backbone_out=as_float(bb), find_input=self.proc.find_stage,
                                                   geometric_prompt=self.sam3._get_dummy_prompt(),
                                                   find_target=find_target)
        with self.autocast():
            return self.sam3.forward_grounding(backbone_out=bb, find_input=self.proc.find_stage,
                                               geometric_prompt=self.sam3._get_dummy_prompt(), find_target=find_target)

    def score_map(self, out, size):
        """The shared protocol's map (crack_eval.SAM3Text._run) from grounding outputs: H x W float32 numpy."""
        from sam3.model.data_misc import interpolate
        torch = self.torch
        with torch.no_grad():
            probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
            keep = probs > CONFIDENCE
            m = crack_eval.max_score_map(out["pred_masks"][keep], probs[keep], tuple(size), interpolate,
                                         crack_eval.SAM3Text.CHUNK)
        return m.float().cpu().numpy()

    def predict_cached(self, x, size):
        """Map of one image from its cached trunk output, model in eval mode."""
        self.sam3.eval()
        with self.torch.no_grad():
            return self.score_map(self.ground(self.backbone_out(x)), size)

    def find_target(self, masks, boxes):
        """BatchedFindTarget-like namespace for Sam3Image.back_convert (one image, one prompt)."""
        torch, d = self.torch, self.device
        n = len(boxes)
        b = torch.as_tensor(boxes, dtype=torch.float32, device=d).view(n, 4)
        return SimpleNamespace(
            boxes=b, boxes_padded=b.view(1, n, 4), repeated_boxes=b,
            num_boxes=torch.tensor([n], dtype=torch.long, device=d),
            segments=torch.as_tensor(masks, dtype=torch.bool, device=d),
            semantic_segments=None,
            is_valid_segment=torch.ones(n, dtype=torch.bool, device=d),
            is_exhaustive=torch.ones(1, dtype=torch.bool, device=d),
            object_ids=torch.arange(n, dtype=torch.long, device=d),
            object_ids_padded=torch.arange(n, dtype=torch.long, device=d).view(1, n))

    def trainable(self):
        """Freeze everything, unfreeze the TRAINED modules; parameter groups with and without weight decay."""
        torch = self.torch
        for p in self.sam3.parameters():
            p.requires_grad_(False)
        decay, no_decay = [], []
        for name in TRAINED:
            mod = getattr(self.sam3, name)
            norm_params = {id(p) for m in mod.modules() if isinstance(m, (torch.nn.LayerNorm, torch.nn.GroupNorm))
                           for p in m.parameters(recurse=False)}
            for pn, p in mod.named_parameters():
                p.requires_grad_(True)
                (no_decay if pn.endswith("bias") or id(p) in norm_params else decay).append(p)
        return decay, no_decay

    def train_mode(self):
        """Detector modules in train mode (dropout, one-to-many queries); frozen parts stay in eval mode."""
        self.sam3.train()
        self.sam3.backbone.eval()
        self.sam3.geometry_encoder.eval()

    def state(self):
        return {name: getattr(self.sam3, name).state_dict() for name in TRAINED}

    def load(self, state):
        for name in TRAINED:
            getattr(self.sam3, name).load_state_dict(state[name])


def focal_gamma0(inputs, targets, num_boxes, alpha, reduce=True):
    """Meta's sigmoid_focal_loss for gamma = 0 (alpha-weighted BCE), same value and reduction, finite gradient.

    Meta's Triton backward (sam3/train/loss/sigmoid_focal_loss.py, _inner_focal_loss_bwd) computes
    tmp = (1 - p_t) ** (gamma - 1) and then tmp * (1 - p_t) and gamma * tmp. With gamma = 0 (the presence loss) and a
    saturated logit (sigmoid exactly 1 in float32 above ~17) that is inf * 0 = NaN. Every Crack500 crop has a crack,
    so the presence target is always 1 and its logit saturates in epoch 2: runs 1 (bfloat16) and 2 (float32) both
    stopped there on non-finite gradients in every trained module.
    """
    import torch.nn.functional as F
    t = targets.to(inputs.dtype)
    loss = F.binary_cross_entropy_with_logits(inputs, t, reduction="none")
    if alpha >= 0:
        loss = (alpha * t + (1 - alpha) * (1 - t)) * loss
    return loss if not reduce else loss.mean(1).sum() / num_boxes


def patch_focal_gamma0():
    """Route Meta's sigmoid_focal_loss to focal_gamma0 when gamma == 0; every other call is unchanged."""
    import sam3.train.loss.loss_fns as lf
    if getattr(lf.sigmoid_focal_loss, "gamma0_safe", False):
        return
    orig = lf.sigmoid_focal_loss

    def safe(inputs, targets, num_boxes, alpha=0.25, gamma=2, loss_on_multimask=False, reduce=True, triton=True):
        if gamma == 0 and not loss_on_multimask:
            return focal_gamma0(inputs, targets, num_boxes, alpha, reduce)
        return orig(inputs, targets, num_boxes, alpha, gamma, loss_on_multimask, reduce, triton)

    safe.gamma0_safe, safe.orig = True, orig
    lf.sigmoid_focal_loss = safe


def build_loss():
    """Meta's matcher and loss wrapper with LOSS_CFG (presence focal loss patched, see focal_gamma0)."""
    patch_focal_gamma0()
    from sam3.train.loss.loss_fns import Boxes, IABCEMdetr, Masks
    from sam3.train.loss.sam3_loss import Sam3LossWrapper
    from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher
    c = LOSS_CFG
    matcher = BinaryHungarianMatcherV2(**c["matcher"])
    ce = dict(c["ce"])
    loss = Sam3LossWrapper(
        loss_fns_find=[Boxes(weight_dict=c["boxes"]), IABCEMdetr(**ce),
                       Masks(weight_dict=c["masks"]["weight_dict"], focal_alpha=c["masks"]["focal_alpha"],
                             focal_gamma=c["masks"]["focal_gamma"], compute_aux=False)],
        normalization=c["normalization"], matcher=matcher, o2m_matcher=BinaryOneToManyMatcher(**c["o2m_matcher"]),
        o2m_weight=c["o2m_weight"], use_o2m_matcher_on_o2m_aux=False, scale_by_find_batch_size=True)
    return matcher, loss


def as_float(o):
    """Floating tensors of a (nested) output dict in float32 for the loss; everything else unchanged."""
    import torch
    if torch.is_tensor(o):
        return o.float() if o.is_floating_point() else o
    if isinstance(o, dict):
        return {k: as_float(v) for k, v in o.items()}
    if isinstance(o, list):
        return [as_float(v) for v in o]
    return o


def step_loss(tm, loss_fn, x, gt):
    """Loss of one crop (cached trunk output x, GT mask gt); None if the crop has no instance >= 50 px."""
    from sam3.train.loss.loss_fns import CORE_LOSS_KEY
    masks, boxes = targets_np(gt)
    if not len(boxes):
        return None, {}
    ft = tm.find_target(masks, boxes)
    out = tm.ground(tm.backbone_out(x), find_target=ft)
    losses = loss_fn.compute_loss(as_float(out), tm.sam3.back_convert(ft))
    parts = {k: float(v.detach()) for k, v in losses.items() if k != CORE_LOSS_KEY and "_aux_" not in k and hasattr(v, "item")}
    return losses[CORE_LOSS_KEY], parts


def evaluate(tm, cache, split_dir, max_images=None):
    """Pooled val metrics of the shared-protocol map from the cached trunk output (no flip)."""
    acc = new_counts()
    for img_p, m_p in pairs(split_dir, max_images):
        _, gt = read_pair(img_p, m_p)
        x = tm.unpack(np.load(Path(cache) / f"{img_p.stem}_none.npz"))
        add_counts(acc, to_u8(tm.predict_cached(x, gt.shape)), gt)
    return summarize(acc)


def optimiser(tm):
    torch = tm.torch
    decay, no_decay = tm.trainable()
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": OPT_CFG["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=OPT_CFG["lr"])
    return opt, decay + no_decay


def set_lr(opt, step, total):
    lr = inv_sqrt_lr(step, total, OPT_CFG["lr"], OPT_CFG["warmup"], OPT_CFG["timescale"], OPT_CFG["cooldown"])
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


# ─────────────────────────────── commands ───────────────────────────────

def cmd_smoke(a):
    """Equivalence with the shared protocol, a short overfit, and timings, with features in memory."""
    import torch
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    root, out = Path(a.crack500), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tm = TextModel(a.revision, a.prompt, train_precision=a.train_precision)
    res = {"n": a.n, "steps": a.steps, "train_precision": a.train_precision}

    # (1) the cached-trunk path reproduces crack_eval.SAM3Text's zero-shot map (through the cache's storage format)
    # crack_eval.SAM3Text around the already loaded model (same pinned weights, no second download); _run reads only
    # torch, proc, prompt and amp
    ref = crack_eval.SAM3Text.__new__(crack_eval.SAM3Text)
    ref.torch, ref.proc, ref.prompt, ref.amp = torch, tm.proc, a.prompt, "bfloat16"
    # Gate on what the protocol reads (pooled F1 at the best threshold and at 0.5), not on single pixels: bfloat16
    # rounding differences between two otherwise identical passes move a few pixels by more than 2/255 (run 1 of the
    # smoke test: max 16/255 with the F1 unchanged). The reference is run twice to record SAM 3's own repeatability.
    acc_ref, acc_new, u8_diffs, u8_means, rep = new_counts(), new_counts(), [], [], []
    for img_p, m_p in pairs(root / "valcrop", a.n):
        img, gt = read_pair(img_p, m_p)
        u_ref = to_u8(ref.predict(img, None))
        rep.append(int(np.abs(u_ref.astype(int) - to_u8(ref.predict(img, None)).astype(int)).max()))
        x = tm.unpack(TextModel.pack(tm.trunk(img)))
        u_new = to_u8(tm.predict_cached(x, gt.shape))
        d = np.abs(u_ref.astype(int) - u_new.astype(int))
        u8_diffs.append(int(d.max()))
        u8_means.append(float(d.mean()))
        add_counts(acc_ref, u_ref, gt)
        add_counts(acc_new, u_new, gt)
    s_ref, s_new = summarize(acc_ref), summarize(acc_new)
    eq = {"val_crops": len(u8_diffs), "max_u8_diff": max(u8_diffs), "mean_u8_diff": float(np.mean(u8_means)),
          "ref_repeat_max_u8_diff": max(rep), "f1_ref": s_ref["f1"], "f1_new": s_new["f1"],
          "f1_at_0.5_ref": s_ref["f1_at_0.5"], "f1_at_0.5_new": s_new["f1_at_0.5"]}
    eq["ok"] = bool(abs(eq["f1_ref"] - eq["f1_new"]) <= 0.005 and abs(eq["f1_at_0.5_ref"] - eq["f1_at_0.5_new"]) <= 0.005
                    and eq["mean_u8_diff"] <= 0.5)
    res["equivalence"] = eq
    print(f"[smoke] cached path vs crack_eval.SAM3Text on {len(u8_diffs)} val crops: F1 {eq['f1_ref']:.4f} vs "
          f"{eq['f1_new']:.4f}, F1@0.5 {eq['f1_at_0.5_ref']:.4f} vs {eq['f1_at_0.5_new']:.4f}; uint8 diff mean "
          f"{eq['mean_u8_diff']:.3f}, max {eq['max_u8_diff']} (reference vs itself: max {eq['ref_repeat_max_u8_diff']}); "
          f"ok={eq['ok']}", flush=True)
    del ref

    # (1b) the presence-loss fix: at a saturated logit Meta's Triton backward is non-finite, the patched one is not
    patch_focal_gamma0()
    import sam3.train.loss.loss_fns as lf
    grads = {}
    for name, fn in (("meta_triton", lf.sigmoid_focal_loss.orig), ("patched", lf.sigmoid_focal_loss)):
        x = torch.tensor([[30.0], [5.0]], device="cuda", requires_grad=True)
        y = torch.ones_like(x)
        v = fn(x, y, num_boxes=2, alpha=0.5, gamma=0.0)
        v.backward()
        grads[name] = {"loss": float(v), "grad": [float(g) for g in x.grad.view(-1)]}
    res["presence_fix"] = {**grads, "ok": bool(all(math.isfinite(g) for g in grads["patched"]["grad"])
                                              and abs(grads["patched"]["loss"] - grads["meta_triton"]["loss"]) < 1e-5)}
    print(f"[smoke] presence loss at logits (30, 5), gamma 0: Meta's Triton grad {grads['meta_triton']['grad']}, "
          f"patched grad {grads['patched']['grad']}; same loss {grads['patched']['loss']:.6f} vs "
          f"{grads['meta_triton']['loss']:.6f}; ok={res['presence_fix']['ok']}", flush=True)

    # (2) overfit a few train crops: the loss falls and F1 on them rises
    items = []
    for img_p, m_p in pairs(root / "traincrop"):
        img, gt = read_pair(img_p, m_p)
        if len(targets_np(gt)[1]):
            items.append((tm.trunk(img), gt))
        if len(items) == a.n:
            break

    def f1_items():
        acc = new_counts()
        for x, gt in items:
            add_counts(acc, to_u8(tm.predict_cached(x, gt.shape)), gt)
        return summarize(acc)

    _, loss_fn = build_loss()
    tm.sam3.matcher = build_loss()[0]
    opt, params = optimiser(tm)
    res["trainable_params"] = sum(p.numel() for p in params)
    res["before"] = f1_items()
    tm.train_mode()
    with torch.no_grad():
        l0 = [float(step_loss(tm, loss_fn, x, gt)[0]) for x, gt in items]
    torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], time.time()
    for s in range(a.steps):
        tm.train_mode()
        x, gt = items[s % len(items)]
        set_lr(opt, s + 1, 10 ** 6)                   # no cool-down within the smoke test
        loss, parts = step_loss(tm, loss_fn, x, gt)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, OPT_CFG["clip"])
        opt.step()
        losses.append(float(loss))
        if s == 0:
            res["loss_parts_first_step"] = parts
            # modules this path never uses (e.g. instance-prompt heads) get no gradient; recorded, not an error
            named = [(f"{m}.{n}", p) for m in TRAINED for n, p in getattr(tm.sam3, m).named_parameters()]
            res["params_without_grad"] = [n for n, p in named if p.grad is None]
            res["params_with_grad"] = sum(p.numel() for _, p in named if p.grad is not None)
            assert res["params_with_grad"] > 0, "no trained parameter received a gradient"
    torch.cuda.synchronize()
    res["s_per_step"] = (time.time() - t0) / a.steps
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    tm.train_mode()
    with torch.no_grad():
        l1 = [float(step_loss(tm, loss_fn, x, gt)[0]) for x, gt in items]
    t0 = time.time()
    res["after"] = f1_items()
    res["s_per_val"] = (time.time() - t0) / len(items)
    res["loss_before"], res["loss_after"] = float(np.mean(l0)), float(np.mean(l1))
    res["loss_curve"] = losses
    res["ok"] = bool(res["loss_after"] < res["loss_before"] and res["after"]["f1"] > res["before"]["f1"]
                     and res["equivalence"]["ok"] and res["presence_fix"]["ok"])
    (out / "smoke.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[smoke] {res['params_with_grad']:,} of {res['trainable_params']:,} trained parameters get gradients; "
          f"without: {len(res['params_without_grad'])} tensors {res['params_without_grad'][:8]}", flush=True)
    print(f"[smoke] loss {res['loss_before']:.3f} -> {res['loss_after']:.3f}; F1 on the {a.n} crops "
          f"{res['before']['f1']:.3f} -> {res['after']['f1']:.3f}; {res['s_per_step']:.2f} s/step, "
          f"{res['s_per_val']:.2f} s/val image, peak {res['peak_gb']:.1f} GB; ok={res['ok']}", flush=True)
    if not res["ok"]:
        sys.exit(1)


def cmd_cache(a):
    """Write <stem>_<variant>.npz trunk outputs for one split (this shard's crops only)."""
    tm = TextModel(a.revision, a.prompt)
    items = pairs(Path(a.crack500) / a.split)
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        items = items[k::n]
    out = Path(a.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    variants = VARIANTS[:a.variants] if a.split == "traincrop" else ("none",)
    t0 = time.time()
    for i, (img_p, m_p) in enumerate(items, 1):
        img, _ = read_pair(img_p, m_p)
        for v in variants:
            dst = out / f"{img_p.stem}_{v}.npz"
            if not dst.exists():
                tmp = dst.with_suffix(".tmp.npz")
                np.savez(tmp, **TextModel.pack(tm.trunk(flip(img, v))))
                tmp.rename(dst)
        if i % 100 == 0:
            print(f"  [cache {a.split} {a.shard or ''}] {i}/{len(items)} {(time.time() - t0) / i:.2f} s/crop", flush=True)
    print(f"[cache] {a.split}: {len(items)} crops x {len(variants)} variants in {(time.time() - t0) / 60:.1f} min",
          flush=True)


def cmd_verify(a):
    """Check the cache: completeness, shape and finite values; recompute a random sample; SHA-256 manifest."""
    import hashlib
    root, cache, out = Path(a.crack500), Path(a.cache_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = [(p, v) for p, _ in pairs(root / "traincrop") for v in VARIANTS[:a.variants]]
    expected += [(p, "none") for p, _ in pairs(root / "valcrop")]
    problems, manifest = [], {}
    tm = TextModel(a.revision, a.prompt)
    for p, v in expected:
        f = cache / f"{p.stem}_{v}.npz"
        if not f.exists():
            problems.append(f"missing {f.name}")
            continue
        try:
            x = tm.unpack(np.load(f))
            if tuple(x.shape) != TRUNK_SHAPE or not bool(tm.torch.isfinite(x.float()).all()):
                problems.append(f"{f.name}: shape {tuple(x.shape)} or non-finite values")
        except Exception as e:                     # a truncated file must be reported, not crash the check
            problems.append(f"{f.name}: {type(e).__name__}: {e}")
        manifest[f.name] = {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    rng = random.Random(0)
    sample = rng.sample(expected, min(a.n, len(expected)))
    # The trunk output is bfloat16 (8 significant bits): two passes over the same crop can differ by one rounding
    # step, which is 0.0625 for values in [8, 16). An element agrees if it is within 2 steps (relative 2^-6) or 1e-2, and at most 1e-4 of the elements may not;
    # a wrong file (other crop, other flip) disagrees almost everywhere.
    worst, worst_rel, bad_frac = 0.0, 0.0, 0.0
    for p, v in sample:
        img, _ = read_pair(p, p.with_suffix(".png"))
        fresh = tm.trunk(flip(img, v)).float()
        cached = tm.unpack(np.load(cache / f"{p.stem}_{v}.npz")).float()
        d = (fresh - cached).abs()
        scale = tm.torch.maximum(fresh.abs(), cached.abs())
        worst = max(worst, float(d.max()))
        worst_rel = max(worst_rel, float((d / scale.clamp_min(1e-3)).max()))
        bad_frac = max(bad_frac, float((d > tm.torch.clamp(scale * 2 ** -6, min=1e-2)).float().mean()))
    if bad_frac > 1e-4:
        problems.append(f"recomputed sample differs from the cache beyond bfloat16 rounding in {bad_frac:.2e} of "
                        f"the values (max abs diff {worst:.3g})")
    (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=0) + "\n")
    check = {"expected": len(expected), "problems": problems, "recomputed": len(sample), "max_recompute_diff": worst,
             "max_recompute_rel_diff": worst_rel, "max_frac_beyond_bf16_rounding": bad_frac}
    (out / "cache_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(f"[verify] {len(expected)} files, {len(problems)} problems, recompute max diff {worst:.2e} (relative {worst_rel:.2e}), "
          f"beyond bfloat16 rounding {bad_frac:.1e}", flush=True)
    for p in problems[:20]:
        print("  ", p)
    if problems:
        sys.exit(1)


def cmd_train(a):
    """Meta's detector loss on cached trunk outputs; the best epoch by val F1 (threshold grid) is saved."""
    import torch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tm = TextModel(a.revision, a.prompt, train_precision=a.train_precision)
    matcher, loss_fn = build_loss()
    tm.sam3.matcher = matcher
    opt, params = optimiser(tm)
    root, cache, out = Path(a.crack500), Path(a.cache_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pairs(root / "traincrop", a.max)
    variants = VARIANTS[:a.variants]
    missing = [p.stem for p, _ in train for v in variants if not (cache / f"{p.stem}_{v}.npz").exists()]
    assert not missing, f"[FATAL] {len(missing)} train features missing from the cache, e.g. {missing[:3]}"
    total = a.epochs * len(train)
    config = {"recipe": RECIPE, "trained": list(TRAINED), "prompt": a.prompt, "loss": LOSS_CFG, "optimiser": OPT_CFG,
              "batch": 1, "flip_variants": list(variants), "epochs": a.epochs, "seed": a.seed,
              "train_crops": len(train), "trainable_params": sum(p.numel() for p in params),
              "checkpoint": str(tm.ckpt), "checkpoint_sha256": sha256(tm.ckpt), "hf_revision": a.revision,
              "autocast": "bfloat16, weight-cast cache off per forward (validation; training too if bf16)",
              "train_precision": a.train_precision, "confidence": CONFIDENCE,
              **crack_eval.sam3_package_info()}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print("[train] " + json.dumps(config), flush=True)
    history = [{"epoch": 0, **evaluate(tm, cache, root / "valcrop")}]
    best = history[0]["f1"]
    print(f"[epoch 0] zero-shot val {history[0]}", flush=True)
    step, bad = 0, []

    def check_bad(bad, step):
        """Stop if skipped steps are no longer rare (the model, not single crops, is the problem)."""
        (out / "skipped_steps.json").write_text(json.dumps(bad, indent=1) + "\n")
        if len(bad) > 20 and len(bad) > 0.01 * max(step, 1):
            raise SystemExit(f"[FATAL] {len(bad)} skipped steps after {step} steps; see skipped_steps.json")

    for epoch in range(1, a.epochs + 1):
        rng_order = list(train)
        random.shuffle(rng_order)
        t0, losses, skipped, parts_sum = time.time(), [], 0, {}
        for i, (img_p, m_p) in enumerate(rng_order, 1):
            tm.train_mode()
            v = random.choice(variants)
            _, gt = read_pair(img_p, m_p)
            gt = flip(gt, v)
            x = tm.unpack(np.load(cache / f"{img_p.stem}_{v}.npz"))
            try:
                loss, parts = step_loss(tm, loss_fn, x, gt)
            except ValueError as e:       # non-finite matching cost from this crop's forward pass (run 1, epoch 2)
                bad.append({"epoch": epoch, "i": i, "crop": f"{img_p.stem}_{v}", "where": "forward", "error": str(e)})
                print(f"  [skip] epoch {epoch} {i} {img_p.stem}_{v}: forward failed ({e})", flush=True)
                check_bad(bad, step)
                continue
            if loss is None:
                skipped += 1
                continue
            opt.zero_grad()
            if not math.isfinite(float(loss.detach())):
                bad.append({"epoch": epoch, "i": i, "crop": f"{img_p.stem}_{v}", "where": "loss"})
                print(f"  [skip] epoch {epoch} {i} {img_p.stem}_{v}: non-finite loss", flush=True)
                check_bad(bad, step)
                continue
            loss.backward()
            # A finite loss can still give a non-finite gradient (bfloat16 backward); clipping would spread it into
            # every weight and the next forward fails in the matcher (run 1). Such steps are skipped, as AMP's
            # GradScaler does, and recorded.
            norm = torch.nn.utils.clip_grad_norm_(params, OPT_CFG["clip"])
            if not bool(torch.isfinite(norm)):
                where = sorted({f"{m}.{n}".rsplit(".", 2)[0] for m in TRAINED
                                for n, q in getattr(tm.sam3, m).named_parameters()
                                if q.grad is not None and not bool(torch.isfinite(q.grad).all())})
                opt.zero_grad()
                bad.append({"epoch": epoch, "i": i, "crop": f"{img_p.stem}_{v}", "where": "gradient",
                            "loss": float(loss.detach()), "loss_parts": parts, "modules": where[:12]})
                print(f"  [skip] epoch {epoch} {i} {img_p.stem}_{v}: non-finite gradient", flush=True)
                check_bad(bad, step)
                continue
            step += 1
            lr = set_lr(opt, step, total)
            opt.step()
            losses.append(float(loss.detach()))
            for k, val in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + val
            if i % 400 == 0:
                print(f"  epoch {epoch} {i}/{len(train)} loss {np.mean(losses[-400:]):.3f} lr {lr:.2e} "
                      f"{(time.time() - t0) / i:.2f} s/crop", flush=True)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "skipped_no_instance": skipped,
               "skipped_nonfinite": sum(b["epoch"] == epoch for b in bad),
               "loss_parts": {k: v / max(len(losses), 1) for k, v in parts_sum.items()},
               "minutes_train": (time.time() - t0) / 60}
        t1 = time.time()
        row.update(evaluate(tm, cache, root / "valcrop"))
        row["minutes_val"] = (time.time() - t1) / 60
        history.append(row)
        print(f"[epoch {epoch}] {json.dumps(row)}", flush=True)
        if row["f1"] > best:
            best = row["f1"]
            torch.save({**tm.state(), "epoch": epoch, "val": row, "config": config}, out / "sam3_text_ft.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        epoch_s = (row["minutes_train"] + row["minutes_val"]) * 60
        if a.deadline and epoch < a.epochs and time.time() + 1.1 * epoch_s > a.deadline:
            print(f"[train] stopping after epoch {epoch}: another epoch (~{epoch_s / 60:.0f} min) would pass the "
                  f"session deadline", flush=True)
            history[-1]["stopped_by_deadline"] = True
            (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            break
    print(f"[train] best val F1 {best:.3f} (zero-shot {history[0]['f1']:.3f})", flush=True)


def check_weights(state, path=""):
    """A sam3_text_ft.pt file must hold every trained module and come from this script.

    Raises:
        ValueError: a module is missing or the recipe is not this script's.
    """
    missing = [k for k in TRAINED if k not in state]
    if missing:
        raise ValueError(f"{path}: not a SAM 3 text fine-tune file (missing {missing})")
    if not str(state.get("config", {}).get("recipe", "")).startswith("sam3_text_finetune"):
        raise ValueError(f"{path}: no sam3_text_finetune recipe in its config")


def cmd_predict(argv):
    """crack_eval.py predict with crack_eval.build_model patched to load the fine-tuned detector for sam3_text."""
    base_build = crack_eval.build_model

    class SAM3TextFT(crack_eval.SAM3Text):
        def __init__(self, device, prompt, revision, weights):
            super().__init__(device, prompt, revision)
            state = self.torch.load(weights, map_location="cpu", weights_only=False)
            check_weights(state, weights)
            model = self.proc.model
            for name in TRAINED:
                getattr(model, name).load_state_dict(state[name])
            model.eval()
            self.ckpts = tuple(self.ckpts) + (Path(weights),)
            self.ft = {"epoch": state.get("epoch"), "val_f1": state.get("val", {}).get("f1"),
                       "seed": state["config"].get("seed"), "recipe": state["config"]["recipe"]}

        def info(self):
            return {**super().info(), "sam3": "concept mode, fine-tuned detector (sam3_text_finetune.py)",
                    "finetune": self.ft}

    def build(a, device):
        if a.model == "sam3_text" and a.weights:
            return SAM3TextFT(device, a.prompt, a.sam3_revision, a.weights)
        return base_build(a, device)

    crack_eval.build_model = build
    sys.argv = ["crack_eval.py", "predict", *argv]
    crack_eval.main()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        return cmd_predict(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "cache", "verify", "train"):
        p = sub.add_parser(name)
        p.add_argument("--crack500", default="data/datasets/crack500")
        p.add_argument("--revision", default=None, help="facebook/sam3 Hugging Face revision")
        p.add_argument("--prompt", default="crack")
        p.add_argument("--out", default="runs/sam3_text_ft")
        if name in ("smoke", "train"):
            p.add_argument("--train-precision", default="fp32", choices=("fp32", "bf16"),
                           help="detector forward/backward in training (validation is always bfloat16 autocast)")
        if name == "smoke":
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--steps", type=int, default=40)
        if name in ("cache", "verify", "train"):
            p.add_argument("--cache-dir", required=True)
            p.add_argument("--variants", type=int, default=1, choices=(1, 2, 3, 4))
        if name == "cache":
            p.add_argument("--split", required=True, choices=("traincrop", "valcrop"))
            p.add_argument("--shard", default=None)
        if name == "verify":
            p.add_argument("--n", type=int, default=16)
        if name == "train":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--max", type=int, default=None)
            p.add_argument("--deadline", type=float, default=None,
                           help="unix time: no epoch is started that would end after it (Kaggle session limit)")
    a = ap.parse_args()
    {"smoke": cmd_smoke, "cache": cmd_cache, "verify": cmd_verify, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
