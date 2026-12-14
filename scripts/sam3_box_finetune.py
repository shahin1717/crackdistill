#!/usr/bin/env python3
"""
Fine-tune SAM 3's interactive (box-prompt) mode on Crack500 crops (Trello: Experiment 8), with the SAM 2.1 recipe.

SAM 3's box mode (`predict_inst`) has the SAM 2.1 mask decoder and prompt encoder on top of SAM 3's frozen ViT. Meta's
training code does not cover this mode, and at the pinned commit the ViT cannot run with gradients at all
(sam3/perflib/fused.py: addmm_act raises "Expected grad to be disabled"). So, as in scripts/sam2_teacher_finetune.py:

  frozen    the whole SAM 3 image backbone (features computed once, under no_grad, exactly as predict_inst does)
  trained   sam_mask_decoder + sam_prompt_encoder of the interactive predictor (conv_s0 / conv_s1 get no gradient)
  loss      BCE + Dice per GT instance, box prompts = GT components >= 50 px with 5% jitter
  schedule  AdamW lr 1e-4, weight decay 1e-4, gradient accumulation 4, cosine decay, clip 1.0, best val F1 kept

The backbone takes ~3 s per crop on a T4, so features are cached to disk once (`cache`) and training reads them
(`train`): an epoch then costs minutes instead of ~1.6 h. Flip augmentation needs one cache per flip, so --variants
chooses how many of (none, horizontal, vertical, both) are cached; the SAM 2.1 recipe flips on the fly.

Commands
  smoke   overfit N train crops for S steps with features in memory: loss and IoU before / after (feasibility)
  cache   features of one split (and flip variants) to --cache-dir, optionally one shard per GPU (--shard k/n)
  train   the fine-tuning loop from the cache; writes sam3_box_decoder.pt (best val F1) and history.json
  verify  cache integrity: every expected file loads with the expected shapes, dtype float16 and finite values; a
          random sample is recomputed with the backbone and must match the cache; writes cache_manifest.json
          (name, bytes, SHA-256 of every file) and cache_check.json

The saved weights load into crack_eval.py (`predict --model sam3_box --weights ...`) for the shared protocol.
Runs in the SAM 3 environment (python 3.12, sam3 pinned at the commit below).

Usage
  python scripts/sam3_box_finetune.py smoke --crack500 data/datasets/crack500 --n 8 --steps 50
  python scripts/sam3_box_finetune.py cache --split traincrop --variants 2 --shard 0/2 --cache-dir /tmp/sam3_feats
  python scripts/sam3_box_finetune.py train --cache-dir /tmp/sam3_feats --variants 2 --epochs 10 --out runs/sam3_box_ft
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.crack_eval import load_sam3, sam3_checkpoint, sam3_package_info, sha256
from scripts.sam2_teacher_finetune import accumulate, decode, instances, jitter, new_acc, pairs, read_pair, summarize

VARIANTS = ("none", "h", "v", "hv")          # flips: none, horizontal, vertical, both


def flip(a, variant):
    """Flip an HxW(xC) array as named by `variant` (a copy, contiguous)."""
    if "h" in variant:
        a = a[:, ::-1]
    if "v" in variant:
        a = a[::-1]
    return np.ascontiguousarray(a)


class BoxModel:
    """SAM 3 box mode as a predictor object for sam2_teacher_finetune.decode.

    decode() needs .model (with sam_prompt_encoder / sam_mask_decoder), ._prep_prompts, ._transforms, ._features and
    ._orig_hw; all but the features come from SAM 3's SAM3InteractiveImagePredictor.
    """

    def __init__(self, revision, device="cuda"):
        from sam3.model.sam3_image_processor import Sam3Processor
        self.ckpt = sam3_checkpoint(revision)
        _, self.sam3 = load_sam3(True, self.ckpt)
        self.sam3 = self.sam3.to(device).eval()
        self.proc = Sam3Processor(self.sam3, device=device)
        self.ip = self.sam3.inst_interactive_predictor
        self.model = self.ip.model
        self.device = torch.device(device)
        self._transforms, self._prep_prompts = self.ip._transforms, self.ip._prep_prompts
        self._features, self._orig_hw = None, None

    @torch.no_grad()
    def features(self, img):
        """Frozen backbone features of one RGB image, as in Sam3Image.predict_inst (fp16 numpy arrays, batch 1)."""
        from PIL import Image
        state = self.proc.set_image(Image.fromarray(img))            # also applies conv_s0 / conv_s1
        backbone_out = state["backbone_out"]["sam2_backbone_out"]
        _, vision_feats, _, _ = self.model._prepare_backbone_features(backbone_out)
        vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
        feats = [f.permute(1, 2, 0).view(1, -1, *s)
                 for f, s in zip(vision_feats[::-1], self.ip._bb_feat_sizes[::-1])][::-1]
        return {"e": feats[-1].clone().half().cpu().numpy(), "h0": feats[0].clone().half().cpu().numpy(),
                "h1": feats[1].clone().half().cpu().numpy()}

    def use(self, f, hw):
        """Set cached features (float32 on the device) and the original image size for decode()."""
        t = lambda a: torch.from_numpy(a).to(self.device).float()
        self._features = {"image_embed": t(f["e"]), "high_res_feats": [t(f["h0"]), t(f["h1"])]}
        self._orig_hw = [tuple(hw)]
        self.ip._orig_hw = self._orig_hw                              # read by _prep_prompts

    def state(self):
        """The trained modules, in the format crack_eval.py loads."""
        return {"sam_mask_decoder": self.model.sam_mask_decoder.state_dict(),
                "sam_prompt_encoder": self.model.sam_prompt_encoder.state_dict()}


def fresh_casts(device="cuda"):
    """Autocast without the weight-cast cache, for every forward of the trained modules.

    Building SAM 3's tracker enters a bfloat16 autocast for the whole process and never leaves it
    (sam3/model/sam3_tracking_predictor.py: `self.bf16_context.__enter__()  # keep using for the entire model
    process`). Autocast caches the bfloat16 copy of each fp32 weight at its first use and clears the cache only when
    the outermost autocast exits, which here never happens. So every forward after the first reused the weights as
    they were at the first forward: in E8 run 1 the epoch-0 validation cached the zero-shot decoder, training then ran
    its forwards with those stale Linear / conv copies (gradients still reached the fp32 weights through the cached
    cast), and the saved weights scored F1 0.14 when actually used (teacher_notebooks/runned/e8b-*). With the cache
    disabled each forward casts the current weights. The nested context leaves the global one in place.
    """
    return torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False)


def predict_masks(bm, boxes):
    """decode() with fresh casts: full-resolution logits, N x H x W."""
    with fresh_casts():
        return decode(bm, boxes)[1][:, 0]


def bce_dice(logits, masks):
    """The SAM 2.1 recipe's loss: BCE + Dice (per instance, averaged)."""
    target = torch.as_tensor(np.stack(masks), dtype=torch.float32, device=logits.device)
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * target).sum((1, 2)) + 1) / (prob.sum((1, 2)) + target.sum((1, 2)) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice.mean()


def trainable(bm):
    """Freeze everything, then unfreeze the interactive mask decoder and prompt encoder; returns their parameters."""
    params = [*bm.model.sam_mask_decoder.parameters(), *bm.model.sam_prompt_encoder.parameters()]
    for p in bm.sam3.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    return params


def evaluate(bm, cache_dir, split_dir, max_images=None):
    """Val F1 etc. from cached features (no flip), GT boxes as prompts, mask = logit > 0 (as sam2_teacher_finetune)."""
    acc = new_acc()
    bm.model.eval()
    with torch.no_grad():
        for img_path, mask_path in pairs(split_dir, max_images):
            _, gt = read_pair(img_path, mask_path)
            _, boxes = instances(gt)
            pred = np.zeros(gt.shape, bool)
            if len(boxes):
                bm.use(np.load(Path(cache_dir) / f"{img_path.stem}_none.npz"), gt.shape)
                pred = (predict_masks(bm, boxes) > 0).any(0).cpu().numpy()
            accumulate(acc, pred, gt)
    return summarize(acc)


def cmd_smoke(a):
    """Overfit a few crops with in-memory features: shows that gradients flow and the loss and IoU move."""
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    bm = BoxModel(a.revision)
    items = [x for x in pairs(Path(a.crack500) / "traincrop") if len(instances(read_pair(*x)[1])[1])][:a.n]
    data = []
    t0 = time.time()
    for img_p, m_p in items:
        img, gt = read_pair(img_p, m_p)
        data.append((bm.features(img), gt, *instances(gt)))
    print(f"[smoke] features of {len(data)} crops in {time.time() - t0:.0f} s, "
          f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

    def iou_all():
        acc = new_acc()
        with torch.no_grad():
            for f, gt, _, boxes in data:
                bm.use(f, gt.shape)
                accumulate(acc, (predict_masks(bm, boxes) > 0).any(0).cpu().numpy(), gt)
        return summarize(acc)

    params = trainable(bm)
    n_train = sum(p.numel() for p in params)
    before = iou_all()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    bm.model.sam_mask_decoder.train(); bm.model.sam_prompt_encoder.train()
    losses = []
    for step in range(a.steps):
        f, gt, masks, boxes = data[step % len(data)]
        bm.use(f, gt.shape)
        loss = bce_dice(predict_masks(bm, boxes), masks)
        opt.zero_grad(); loss.backward()
        grad = sum(p.grad.abs().sum().item() for p in params if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
        if step % 10 == 0:
            print(f"  step {step} loss {loss.item():.4f} grad|sum| {grad:.3e}", flush=True)
    bm.model.eval()
    after = iou_all()
    res = {"images": len(data), "steps": a.steps, "trainable_params": n_train,
           "total_params": sum(p.numel() for p in bm.sam3.parameters()),
           "loss_first10": float(np.mean(losses[:10])), "loss_last10": float(np.mean(losses[-10:])),
           "before": before, "after": after, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30}
    print("[smoke] " + json.dumps(res), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "smoke.json").write_text(json.dumps(res, indent=1) + "\n")
    ok = res["loss_last10"] < res["loss_first10"] and after["f1"] > before["f1"]
    print(f"[smoke] {'PASS' if ok else 'FAIL'}: loss {res['loss_first10']:.3f} -> {res['loss_last10']:.3f}, "
          f"F1 on the same crops {before['f1']:.3f} -> {after['f1']:.3f}", flush=True)
    sys.exit(0 if ok else 1)


def cmd_cache(a):
    """Write <stem>_<variant>.npz feature files for one split (this shard's crops only)."""
    bm = BoxModel(a.revision)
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
                np.savez(dst, **bm.features(flip(img, v)))
        if i % 100 == 0:
            print(f"  [cache {a.split} {a.shard or ''}] {i}/{len(items)} {(time.time() - t0) / i:.2f} s/crop", flush=True)
    print(f"[cache] {a.split}: {len(items)} crops x {len(variants)} variants in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_train(a):
    """The SAM 2.1 recipe (sam2_teacher_finetune.finetune) on cached SAM 3 features."""
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    bm = BoxModel(a.revision)
    params = trainable(bm)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    root, cache, out = Path(a.crack500), Path(a.cache_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pairs(root / "traincrop", a.max)
    variants = VARIANTS[:a.variants]
    missing = [p.stem for p, _ in train for v in variants if not (cache / f"{p.stem}_{v}.npz").exists()]
    assert not missing, f"[FATAL] {len(missing)} train features missing from the cache, e.g. {missing[:3]}"
    steps = a.epochs * math.ceil(len(train) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))))
    config = {"recipe": "sam2_teacher_finetune (decoder + prompt encoder, BCE + Dice, box jitter 5%)",
              "frozen": "SAM 3 image backbone (cached features, fp16 on disk)", "flip_variants": list(variants),
              "epochs": a.epochs, "lr": a.lr, "weight_decay": 1e-4, "accum": a.accum, "clip": 1.0, "seed": a.seed,
              "train_crops": len(train), "trainable_params": sum(p.numel() for p in params),
              "checkpoint": str(bm.ckpt), "checkpoint_sha256": sha256(bm.ckpt), "hf_revision": a.revision,
              "autocast": "bfloat16, weight-cast cache off per forward (fresh_casts)", **sam3_package_info()}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    print("[train] " + json.dumps(config), flush=True)
    history = [{"epoch": 0, **evaluate(bm, cache, root / "valcrop")}]
    best = history[0]["f1"]
    print(f"[epoch 0] zero-shot val {history[0]}", flush=True)
    for epoch in range(1, a.epochs + 1):
        bm.model.sam_mask_decoder.train(); bm.model.sam_prompt_encoder.train()
        random.shuffle(train)
        t0, losses = time.time(), []
        opt.zero_grad()
        for i, (img_p, m_p) in enumerate(train, 1):
            v = random.choice(variants)
            _, gt = read_pair(img_p, m_p)
            gt = flip(gt, v)
            masks, boxes = instances(gt)
            if not masks:
                continue
            bm.use(np.load(cache / f"{img_p.stem}_{v}.npz"), gt.shape)
            loss = bce_dice(predict_masks(bm, jitter(boxes, *gt.shape)), masks)
            (loss / a.accum).backward()
            losses.append(loss.item())
            if i % a.accum == 0 or i == len(train):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            if i % 400 == 0:
                print(f"  epoch {epoch} {i}/{len(train)} loss {np.mean(losses[-400:]):.4f}", flush=True)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "minutes": (time.time() - t0) / 60,
               **evaluate(bm, cache, root / "valcrop")}
        history.append(row)
        print(f"[epoch {epoch}] {row}", flush=True)
        if row["f1"] > best:
            best = row["f1"]
            torch.save({**bm.state(), "epoch": epoch, "val": row, "config": config}, out / "sam3_box_decoder.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"[train] best val F1 {best:.3f} (zero-shot {history[0]['f1']:.3f})", flush=True)


def cmd_verify(a):
    """Check the feature cache: completeness, shapes / dtype / finite values, and a recomputed random sample."""
    import hashlib
    root, cache, out = Path(a.crack500), Path(a.cache_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = [(p, m, v) for p, m in pairs(root / "traincrop") for v in VARIANTS[:a.variants]]
    expected += [(p, m, "none") for p, m in pairs(root / "valcrop")]
    missing, bad, shapes, manifest = [], [], {}, []
    for p, _, v in expected:
        f = cache / f"{p.stem}_{v}.npz"
        if not f.exists():
            missing.append(f.name)
            continue
        try:
            with np.load(f) as z:
                for k in ("e", "h0", "h1"):
                    shapes.setdefault(k, z[k].shape)
                    if z[k].shape != shapes[k] or z[k].dtype != np.float16 or not np.isfinite(z[k]).all():
                        bad.append(f"{f.name}:{k} {z[k].shape} {z[k].dtype}")
        except Exception as e:                       # a truncated or corrupt file
            bad.append(f"{f.name}: {e}")
        manifest.append({"file": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    extra = sorted({f.name for f in cache.glob("*.npz")} - {m["file"] for m in manifest})
    # recompute a random sample with the frozen backbone: the cache must hold what predict_inst would compute
    rng = random.Random(a.seed)
    present = [e for e in expected if (cache / f"{e[0].stem}_{e[2]}.npz").exists()]
    sample = rng.sample(present, min(a.n, len(present)))
    bm, diffs = BoxModel(a.revision), []
    for p, m, v in sample:
        img, _ = read_pair(p, m)
        fresh = bm.features(flip(img, v))
        with np.load(cache / f"{p.stem}_{v}.npz") as z:
            for k in ("e", "h0", "h1"):
                d = np.abs(z[k].astype(np.float32) - fresh[k].astype(np.float32))
                scale = float(np.abs(fresh[k].astype(np.float32)).mean()) or 1.0
                diffs.append({"file": f"{p.stem}_{v}", "key": k, "max_abs": float(d.max()), "mean_rel": float(d.mean() / scale)})
    worst = max(d["mean_rel"] for d in diffs) if diffs else float("nan")
    res = {"expected": len(expected), "present": len(manifest), "missing": missing[:20], "n_missing": len(missing),
           "bad": bad[:20], "n_bad": len(bad), "extra": extra[:20], "shapes": {k: list(v) for k, v in shapes.items()},
           "recomputed": len(sample), "worst_mean_rel_diff": worst, "tolerance": a.tol, "diffs": diffs,
           "ok": not missing and not bad and worst <= a.tol}
    (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=0) + "\n")
    (out / "cache_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[verify] {len(manifest)}/{len(expected)} files, {len(missing)} missing, {len(bad)} bad, {len(extra)} extra; "
          f"{len(sample)} recomputed, worst mean relative difference {worst:.2e} (tolerance {a.tol:.0e}) -> "
          f"{'OK' if res['ok'] else 'FAILED'}", flush=True)
    if not res["ok"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sm, ca, tr, ve = sub.add_parser("smoke"), sub.add_parser("cache"), sub.add_parser("train"), sub.add_parser("verify")
    ve.add_argument("--cache-dir", required=True)
    ve.add_argument("--variants", type=int, default=1, choices=(1, 2, 3, 4))
    ve.add_argument("--n", type=int, default=16, help="crops recomputed with the backbone")
    ve.add_argument("--tol", type=float, default=1e-2, help="max mean relative difference (fp16 storage, bf16 compute)")
    ve.add_argument("--seed", type=int, default=0)
    ve.add_argument("--out", default="runs/sam3_box_ft")
    for q in (sm, ca, tr, ve):
        q.add_argument("--crack500", default="data/datasets/crack500")
        q.add_argument("--revision", default=None, help="facebook/sam3 Hugging Face revision to pin")
    sm.add_argument("--n", type=int, default=8)
    sm.add_argument("--steps", type=int, default=50)
    sm.add_argument("--lr", type=float, default=1e-4)
    sm.add_argument("--out", default="runs/sam3_box_ft")
    ca.add_argument("--split", required=True, choices=("traincrop", "valcrop"))
    ca.add_argument("--variants", type=int, default=1, choices=(1, 2, 3, 4))
    ca.add_argument("--shard", default=None)
    ca.add_argument("--cache-dir", required=True)
    tr.add_argument("--cache-dir", required=True)
    tr.add_argument("--variants", type=int, default=1, choices=(1, 2, 3, 4))
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--lr", type=float, default=1e-4)
    tr.add_argument("--accum", type=int, default=4)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--max", type=int, default=None)
    tr.add_argument("--out", default="runs/sam3_box_ft")
    a = ap.parse_args()
    {"smoke": cmd_smoke, "cache": cmd_cache, "train": cmd_train, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
