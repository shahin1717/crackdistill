#!/usr/bin/env python3
"""
One evaluation protocol for every SAM and YOLO model on Crack500 (Trello card "Segmentation Metrics").

Two stages, so that every model is scored by the same code on the same images:

  predict   run one model on one split and save a probability map per image (uint8 PNG, p * 255) plus meta.json
            (model, prompt mode, checkpoint SHA-256, split manifest, ms per image)
  score     read the saved maps of one or more models, choose each model's threshold on the validation split only,
            and report every split at that threshold and at the fixed threshold 0.5; per-image metrics go to CSV
  examples  side-by-side panels of the validation images with the most thin and branching crack pixels

Splits
  valcrop, testcrop                 the official 348 / 1124 crops
  traincrop                         the 1896 train crops; --exclude-list removes the labelled ones (e.g. the 1418
                                    crops outside train_photos25.txt, held out from both the 10% and 25% teachers)
  valdata, testdata                 the 50 / 200 full-resolution photos (reported separately from crops)

Models (--model)
  sam1_vit_b | sam1_vit_l | sam1_vit_h        box prompts
  sam2.1_tiny | sam2.1_small | sam2.1_base_plus | sam2.1_large   box prompts; --weights = fine-tuned decoder
  sam3_box                                    SAM 3 interactive mode, box prompts
  sam3_text                                   SAM 3 concept mode, --prompt (no boxes, no GT used)
  yolo                                        --weights = YOLO-seg best.pt (crops: direct; photos: x0.8 tiling)

Box prompts are one box per GT connected component >= 50 px, as for the KD teacher. A box model's map is the
pixel-wise maximum of its per-box probabilities; a YOLO / SAM 3 text map is the maximum of mask probability x score.

Metrics (micro = pooled over all pixels of the split; mean = averaged over images)
  precision, recall, F1 (= Dice, micro), IoU (micro), mIoU and mean Dice (per image), clDice (skeleton based),
  boundary F-score (boundary pixels matched within 2 px), thin-crack recall (local width <= 4 px), and
  false positives per megapixel on crack-free images (Crack500 has none, so this is reported as unavailable).

Where it sits
  The teacher notebooks (teacher_notebooks/E6*, E7*, built by scripts/build_teacher_notebooks.py) call this script
  as a command-line tool, one `predict` per model and split, then one `score`. Box-prompted SAM 2.1 reuses the
  differentiable decoder path of scripts/sam2_teacher_finetune.py and the checkpoint download of scripts/sam_bakeoff.py,
  so the maps here are the same masks the distillation teacher produced. SAM 3 can run in a separate Python
  environment: `predict` only needs cv2, numpy, torch, PIL and the model's own package, and `score` needs no model at all.

Public interface
  Data       split_items, read_image, read_gt, gt_boxes, manifest, read_stems, sha256
  Metrics    image_counts, gt_aux_of, summarize, per_image_metrics, sweep_counts, best_threshold, thin_mask, skeleton,
             boundary, within
  Models     Model (base), SAM1, SAM2, SAM3Box, SAM3Text, YOLOSeg, build_model, load_sam3
  Commands   cmd_predict, cmd_score, cmd_examples, main

Dependencies and side effects
  numpy, OpenCV, scikit-image (skeletons); torch plus segment_anything / sam2 / sam3 / ultralytics only for the model
  that is loaded. Checkpoints are downloaded to --ckpt-dir when missing (network). Writes PNG maps, meta.json,
  per_image_thr*.csv, summary.json (merged with an existing one) and examples/*.jpg under --out.

Invariants
  - Thresholds are chosen on valcrop (crops) or valdata (photos) only, never on the split being reported.
  - Maps are stored as uint8 (p * 255); a threshold t is applied as map >= round(t * 255), here and in sweep_counts.
  - A box model gets no prompt for a GT component under MIN_AREA px, so such pixels count as missed.
  - METRIC_VERSION must change whenever a metric definition changes, so old and new summaries are not mixed.

Usage
  python scripts/crack_eval.py predict --model sam2.1_large --name sam2_zeroshot --split valcrop --out runs/eval
  python scripts/crack_eval.py predict --model sam2.1_large --weights runs/teacher_ft/sam2_crack_decoder.pt \\
      --name sam2_ft25 --split traincrop --exclude-list data/datasets/crack500_yolo/train_photos25.txt --out runs/eval
  python scripts/crack_eval.py score --out runs/eval --models sam2_zeroshot sam2_ft25
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CROP_SPLITS = ("traincrop", "valcrop", "testcrop")          # folders of <stem>.jpg + <stem>.png crops
PHOTO_SPLITS = ("valdata", "testdata")                      # folders of full photos + <stem>_mask.png
# the validation split whose threshold is applied to each split
VAL_OF = {"traincrop": "valcrop", "valcrop": "valcrop", "testcrop": "valcrop", "valdata": "valdata", "testdata": "valdata"}
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 ... 0.95, the grid searched on val
BOUNDARY_TOL = 2          # px
MIN_AREA = 50             # same as sam2_teacher_finetune.instances
THIN_PX = 4               # a GT pixel is thin if the local crack width is <= 4 px
METRIC_VERSION = 1        # bump when a metric definition changes


# ─────────────────────────────── data ───────────────────────────────

def sha256(path, chunk=1 << 20):
    """SHA-256 of a file, read in chunks.

    Args:
        path: file to hash (str or Path).
        chunk: bytes read per step.

    Returns:
        str: hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_stems(list_file):
    """Image stems listed in a text file (one path or stem per line, blank lines ignored).

    Returns:
        set[str]: the stems, e.g. from train_photos25.txt.
    """
    return {Path(line.strip()).stem for line in Path(list_file).read_text().splitlines() if line.strip()}


def split_items(crack500, split, exclude=None, max_images=None):
    """[(stem, image path, mask path)] in a fixed order."""
    d = Path(crack500) / split
    if split in PHOTO_SPLITS:
        items = []
        for m in sorted(d.glob("*_mask.png")):
            stem = m.name[:-len("_mask.png")]
            img = next((d / f"{stem}{e}" for e in (".jpg", ".JPG", ".png") if (d / f"{stem}{e}").exists()), None)
            assert img is not None, f"no image for {m}"
            items.append((stem, img, m))
    else:
        items = [(p.stem, p, p.with_suffix(".png")) for p in sorted(d.glob("*.jpg")) if p.with_suffix(".png").exists()]
    if exclude:
        items = [x for x in items if x[0] not in exclude]
    return items[:max_images] if max_images else items


def manifest(items):
    """Record of exactly which images a run used.

    Args:
        items: output of split_items.

    Returns:
        dict: {"n", "sha256" of the newline-joined stems in order, "stems"}.
    """
    stems = [s for s, _, _ in items]
    return {"n": len(stems), "sha256": hashlib.sha256("\n".join(stems).encode()).hexdigest(), "stems": stems}


def read_image(path):
    """Image as RGB uint8 (H, W, 3); EXIF rotation is ignored so it matches the mask."""
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)


def read_gt(path):
    """GT mask as bool (H, W): pixel value > 127 is crack; EXIF rotation is ignored as for the image."""
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION) > 127


def gt_boxes(gt):
    """xyxy boxes of the GT connected components >= MIN_AREA px, in label order."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    boxes = [[x, y, x + w - 1, y + h - 1] for i, (x, y, w, h, a) in enumerate(stats) if i and a >= MIN_AREA]
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


# ─────────────────────────────── metrics ───────────────────────────────

def thin_mask(gt):
    """GT pixels on thin cracks.

    The local width is twice the distance to the background, taken as the maximum over a 5 x 5 neighbourhood so
    that pixels at the crack edge get the width of the crack, not their own small distance.

    Args:
        gt: bool (H, W) mask.

    Returns:
        bool (H, W): GT pixels where the crack is at most THIN_PX wide.
    """
    dist = cv2.distanceTransform(gt.astype(np.uint8), cv2.DIST_L2, 3)
    local_width = 2 * cv2.dilate(dist, np.ones((5, 5), np.uint8))
    return gt & (local_width <= THIN_PX)


def skeleton(mask):
    """One-pixel-wide centre line of a bool mask (scikit-image); an empty mask is returned unchanged."""
    from skimage.morphology import skeletonize
    return skeletonize(mask) if mask.any() else mask


def boundary(mask):
    """Inner boundary of a bool mask: mask pixels with at least one background neighbour (3 x 3 erosion)."""
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def within(points, mask, tol=BOUNDARY_TOL):
    """How many of the True pixels of `points` lie within `tol` px of a True pixel of `mask`."""
    if not points.any():
        return 0
    if not mask.any():
        return 0
    dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    return int((points & (dist <= tol)).sum())


def image_counts(pred, gt, gt_aux=None):
    """All per-image counts the summary needs. gt_aux caches GT-only quantities (thin mask, skeleton, boundary)."""
    if gt_aux is None:
        gt_aux = gt_aux_of(gt)
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    ps, pb = skeleton(pred), boundary(pred)
    return {
        "tp": tp, "fp": fp, "fn": fn, "pixels": int(gt.size), "gt_pixels": int(gt.sum()),
        "skel_pred": int(ps.sum()), "skel_pred_in_gt": int((ps & gt).sum()),
        "skel_gt": gt_aux["skel"], "skel_gt_in_pred": int((gt_aux["skel_mask"] & pred).sum()),
        "bnd_pred": int(pb.sum()), "bnd_pred_hit": within(pb, gt_aux["bnd_mask"]),
        "bnd_gt": gt_aux["bnd"], "bnd_gt_hit": within(gt_aux["bnd_mask"], pb),
        "thin_gt": gt_aux["thin"], "thin_hit": int((gt_aux["thin_mask"] & pred).sum()),
    }


def gt_aux_of(gt):
    """GT-only quantities for image_counts, computed once per image and reused for every threshold.

    Returns:
        dict: skeleton, boundary and thin-crack masks ("skel_mask", "bnd_mask", "thin_mask") and their pixel counts.
    """
    s, b, t = skeleton(gt), boundary(gt), thin_mask(gt)
    return {"skel_mask": s, "skel": int(s.sum()), "bnd_mask": b, "bnd": int(b.sum()), "thin_mask": t, "thin": int(t.sum())}


def ratio(a, b):
    """a / b, or NaN when b is 0 (an undefined metric, e.g. precision with no predicted pixels)."""
    return a / b if b else float("nan")


def per_image_metrics(c):
    """Precision, recall, Dice and IoU of one image from its counts.

    Args:
        c: one row of image_counts.

    Returns:
        dict: per-image metrics; Dice and IoU are 1.0 when both the prediction and the GT are empty.
    """
    p, r = ratio(c["tp"], c["tp"] + c["fp"]), ratio(c["tp"], c["tp"] + c["fn"])
    union = c["tp"] + c["fp"] + c["fn"]
    return {"precision": p, "recall": r, "dice": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]) if union else 1.0,
            "iou": ratio(c["tp"], union) if union else 1.0}


def summarize(rows):
    """rows: per-image count dicts -> split metrics."""
    if not rows:
        return {"images": 0}
    s = {k: sum(r[k] for r in rows) for k, v in rows[0].items() if not isinstance(v, str)}
    p, r = ratio(s["tp"], s["tp"] + s["fp"]), ratio(s["tp"], s["tp"] + s["fn"])
    tprec, tsens = ratio(s["skel_pred_in_gt"], s["skel_pred"]), ratio(s["skel_gt_in_pred"], s["skel_gt"])
    bp, br = ratio(s["bnd_pred_hit"], s["bnd_pred"]), ratio(s["bnd_gt_hit"], s["bnd_gt"])
    per = [per_image_metrics(r) for r in rows]
    empty = [r for r in rows if r["gt_pixels"] == 0]
    return {
        "images": len(rows), "precision": p, "recall": r,
        "f1": ratio(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]), "iou": ratio(s["tp"], s["tp"] + s["fp"] + s["fn"]),
        "miou": float(np.mean([m["iou"] for m in per])), "mean_dice": float(np.mean([m["dice"] for m in per])),
        "cldice": ratio(2 * tprec * tsens, tprec + tsens) if tprec == tprec and tsens == tsens else float("nan"),
        "boundary_f": ratio(2 * bp * br, bp + br) if bp == bp and br == br else float("nan"),
        "thin_recall": ratio(s["thin_hit"], s["thin_gt"]),
        "crack_free_images": len(empty),
        "fp_per_mpx_crack_free": ratio(sum(r["fp"] for r in empty) * 1e6, sum(r["pixels"] for r in empty)),
    }


def sweep_counts(prob_u8, gt):
    """tp, fp, fn at every threshold of THRESHOLDS for one image (fast: two 256-bin histograms)."""
    hg = np.bincount(prob_u8[gt], minlength=256)[::-1].cumsum()[::-1]
    hb = np.bincount(prob_u8[~gt], minlength=256)[::-1].cumsum()[::-1]
    cut = [round(t * 255) for t in THRESHOLDS]
    tp, fp = hg[cut], hb[cut]
    return np.stack([tp, fp, gt.sum() - tp], 1)


def best_threshold(sweep):
    """Threshold with the best micro F1 on the summed sweep (val split only)."""
    tp, fp, fn = sweep[:, 0], sweep[:, 1], sweep[:, 2]
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i = int(np.argmax(f1))
    return THRESHOLDS[i], float(f1[i])


# ─────────────────────────────── models ───────────────────────────────

def sigmoid(x):
    """Logistic function on a numpy array, clipped to avoid overflow."""
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Model:
    """predict(img RGB uint8, boxes xyxy float32) -> probability map float32 in [0, 1], same size as img.

    Attributes:
        uses_boxes: True if the model is prompted with the GT boxes (the protocol then skips images without boxes).
        ckpts: checkpoint paths whose SHA-256 goes into meta.json.
    """
    uses_boxes = True
    ckpts = ()

    def info(self):
        """Extra model settings recorded in meta.json."""
        return {}


class SAM1(Model):
    """SAM 1 (ViT-B / L / H) with box prompts through segment_anything.SamPredictor."""

    def __init__(self, name, ckpt_dir, device):
        """Download the checkpoint if needed (Meta, then Hugging Face) and load the predictor.

        Args:
            name: "sam1_vit_b", "sam1_vit_l" or "sam1_vit_h".
            ckpt_dir: checkpoint folder.
            device: "cuda" or "cpu".
        """
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        from scripts.sam_bakeoff import SAM1_HF, SAM1_MODELS, SAM1_URL, fetch
        arch, fname = SAM1_MODELS[name]
        ckpt = fetch([SAM1_URL + fname, SAM1_HF + fname], Path(ckpt_dir) / fname)
        self.ckpts = (ckpt,)
        self.torch, self.device = torch, device
        self.p = SamPredictor(sam_model_registry[arch](checkpoint=str(ckpt)).to(device).eval())

    def predict(self, img, boxes):
        """Probability map of one image: pixel-wise maximum over its box prompts (16 boxes per decoder call)."""
        torch = self.torch
        with torch.no_grad():
            self.p.set_image(img)
            out = np.zeros(img.shape[:2], np.float32)
            for i in range(0, len(boxes), 16):
                b = self.p.transform.apply_boxes_torch(torch.as_tensor(boxes[i:i + 16], device=self.device), img.shape[:2])
                logits, _, _ = self.p.predict_torch(None, None, boxes=b, multimask_output=False, return_logits=True)
                np.maximum(out, logits[:, 0].amax(0).sigmoid().float().cpu().numpy(), out=out)
        return out


class SAM2(Model):
    """SAM 2.1 (tiny to large) with box prompts, optionally with a crack fine-tuned mask decoder."""

    def __init__(self, name, ckpt_dir, device, weights=None):
        """Load SAM 2.1; the Large checkpoint is reused under its historical name checkpoints/sam2_hiera_large.pt.

        Args:
            name: a key of sam2_teacher_finetune.SAM2_MODELS, e.g. "sam2.1_large".
            ckpt_dir: checkpoint folder.
            device: "cuda" or "cpu".
            weights: decoder + prompt-encoder state from sam2_teacher_finetune.py finetune, or None for zero-shot.
        """
        from scripts.sam2_teacher_finetune import SAM2_MODELS, load_predictor
        from scripts.sam_bakeoff import SAM2_HF, SAM2_URL, fetch
        import torch
        cfg, fname = SAM2_MODELS[name]
        old = Path(ckpt_dir) / "sam2_hiera_large.pt"   # the large checkpoint's historical name in this repo
        ckpt = old if name == "sam2.1_large" and old.exists() and old.stat().st_size > 8e8 else fetch(
            [SAM2_URL + fname, SAM2_HF.format(repo=fname[:-3].replace("_", "-")) + fname], Path(ckpt_dir) / fname)
        self.ckpts = (ckpt,) + ((Path(weights),) if weights else ())
        self.torch = torch
        self.p = load_predictor(ckpt, weights, device=device, cfg=cfg)

    def predict(self, img, boxes):
        """Probability map of one image: pixel-wise maximum over its box prompts (16 boxes per decoder call)."""
        from scripts.sam2_teacher_finetune import decode, set_image
        with self.torch.no_grad():
            set_image(self.p, img)
            out = np.zeros(img.shape[:2], np.float32)
            for i in range(0, len(boxes), 16):
                full = decode(self.p, boxes[i:i + 16])[1]
                np.maximum(out, full[:, 0].amax(0).sigmoid().float().cpu().numpy(), out=out)
        return out


def load_sam3(interactive):
    """Build the SAM 3 image model.

    Args:
        interactive: True to enable the SAM-1-style box mode (predict_inst).

    Returns:
        tuple: (the torch module, the model).
    """
    import torch
    import sam3
    from sam3 import build_sam3_image_model
    try:
        model = build_sam3_image_model(enable_inst_interactivity=interactive)
    except Exception as e:   # older installs need the BPE vocabulary path explicitly
        bpe = Path(sam3.__file__).parent.parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        print(f"[sam3] default build failed ({type(e).__name__}: {e}); retrying with bpe_path={bpe}", flush=True)
        model = build_sam3_image_model(bpe_path=str(bpe), enable_inst_interactivity=interactive)
    return torch, model


class SAM3Box(Model):
    """SAM 3 in its interactive (SAM-1 task) mode: one mask per box through model.predict_inst."""

    def __init__(self, device):
        """Build SAM 3 with instance interactivity (gated Hugging Face checkpoint, needs HF_TOKEN)."""
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch, self.model = load_sam3(True)
        self.proc = Sam3Processor(self.model, device=device)

    def predict(self, img, boxes):
        """Probability map of one image: pixel-wise maximum over its box prompts (16 boxes per decoder call)."""
        from PIL import Image
        with self.torch.no_grad():
            state = self.proc.set_image(Image.fromarray(img))
            out = np.zeros(img.shape[:2], np.float32)
            for i in range(0, len(boxes), 16):
                logits, _, _ = self.model.predict_inst(state, point_coords=None, point_labels=None, box=boxes[i:i + 16],
                                                       multimask_output=False, return_logits=True)
                logits = np.asarray(logits, dtype=np.float32).reshape(-1, *img.shape[:2])
                np.maximum(out, sigmoid(logits).max(0), out=out)
        return out

    def info(self):
        """Model settings recorded in meta.json."""
        return {"sam3": "interactive (predict_inst), box prompts"}


class SAM3Text(Model):
    """SAM 3 in its concept mode: all instances matching a text prompt, no boxes and no GT used."""
    uses_boxes = False

    def __init__(self, device, prompt):
        """Build SAM 3 for text prompts; instances scoring below 0.05 are dropped, the rest is thresholded later.

        Args:
            device: "cuda" or "cpu".
            prompt: the noun phrase, e.g. "crack".
        """
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch, model = load_sam3(False)
        self.proc = Sam3Processor(model, device=device, confidence_threshold=0.05)
        self.prompt = prompt

    # The concept (text) path mixes bfloat16 and float32 tensors unless it runs under autocast, as in Meta's own
    # example; on GPUs without native bfloat16 (T4) it falls back to float16 autocast if bfloat16 fails.
    amp = "bfloat16"

    def _run(self, img):
        """One forward pass under autocast with the current dtype; returns SAM 3's inference state."""
        from PIL import Image
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=getattr(torch, self.amp)):
            state = self.proc.set_image(Image.fromarray(img))
            return self.proc.set_text_prompt(prompt=self.prompt, state=state)

    def predict(self, img, boxes):
        """Map of one image: pixel-wise maximum of instance probability x instance score (boxes are ignored)."""
        try:
            state = self._run(img)
        except RuntimeError as e:
            if self.amp != "bfloat16":
                raise
            print(f"[sam3_text] bfloat16 autocast failed ({e}); switching to float16", flush=True)
            self.amp = "float16"
            state = self._run(img)
        probs, scores = state["masks_logits"], state["scores"]   # N x 1 x H x W sigmoid maps, N instance scores
        if len(scores) == 0:
            return np.zeros(img.shape[:2], np.float32)
        return (probs[:, 0].float() * scores.float()[:, None, None]).amax(0).cpu().numpy()

    def info(self):
        """Model settings recorded in meta.json."""
        return {"sam3": "concept mode (set_text_prompt)", "prompt": self.prompt, "confidence_threshold": 0.05,
                "autocast": self.amp}


class YOLOSeg(Model):
    """A YOLO-seg student: crops at the training size; full photos at the crop scale in overlapping tiles."""
    uses_boxes = False
    SCALE, TILE, STRIDE = 0.8, 512, 256

    def __init__(self, weights):
        """Load an Ultralytics segmentation checkpoint (best.pt)."""
        from ultralytics import YOLO
        self.m = YOLO(str(weights))
        self.ckpts = (Path(weights),)

    def _maps(self, imgs):
        """Score maps (max over instances of mask x confidence) for a batch of RGB images, resized to each image."""
        res = self.m.predict([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in imgs], imgsz=self.TILE, conf=0.05,
                             retina_masks=True, max_det=50, verbose=False)
        out = []
        for img, r in zip(imgs, res):
            if r.masks is None or len(r.boxes) == 0:
                out.append(np.zeros(img.shape[:2], np.float32))
                continue
            m = (r.masks.data.float() * r.boxes.conf.float()[:, None, None]).amax(0).cpu().numpy()
            out.append(m if m.shape == img.shape[:2] else cv2.resize(m, img.shape[1::-1], interpolation=cv2.INTER_LINEAR))
        return out

    def predict(self, img, boxes):
        """Map of one image; boxes are ignored. Images up to 800 px are treated as crops, larger ones as photos."""
        if max(img.shape[:2]) <= 800:          # a crop: the training scale
            return self._maps([img])[0]
        h0, w0 = img.shape[:2]                 # a full photo: x0.8 (the crops' scale), 512 tiles, 50% overlap
        small = cv2.resize(img, (round(w0 * self.SCALE), round(h0 * self.SCALE)), interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        T, S = self.TILE, self.STRIDE
        H, W = max(T, int(np.ceil((h - T) / S)) * S + T), max(T, int(np.ceil((w - T) / S)) * S + T)
        canvas = np.full((H, W, 3), 114, np.uint8)
        canvas[:h, :w] = small
        pos = [(y, x) for y in range(0, H - T + 1, S) for x in range(0, W - T + 1, S)]
        out = np.zeros((H, W), np.float32)
        for i in range(0, len(pos), 16):
            for (y, x), m in zip(pos[i:i + 16], self._maps([canvas[y:y + T, x:x + T] for y, x in pos[i:i + 16]])):
                np.maximum(out[y:y + T, x:x + T], m, out=out[y:y + T, x:x + T])
        return cv2.resize(out[:h, :w], (w0, h0), interpolation=cv2.INTER_LINEAR)

    def info(self):
        """Model settings recorded in meta.json."""
        return {"yolo": "crops at 512; photos x0.8 in 512 tiles, stride 256, max-combined", "conf": 0.05}


def build_model(a, device):
    """Instantiate the model named by --model.

    Args:
        a: parsed `predict` arguments (model, weights, prompt, ckpt_dir).
        device: "cuda" or "cpu".

    Returns:
        Model: a loaded model.

    Raises:
        ValueError: unknown --model name.
    """
    if a.model.startswith("sam1_"):
        return SAM1(a.model, a.ckpt_dir, device)
    if a.model.startswith("sam2.1_"):
        return SAM2(a.model, a.ckpt_dir, device, a.weights)
    if a.model == "sam3_box":
        return SAM3Box(device)
    if a.model == "sam3_text":
        return SAM3Text(device, a.prompt)
    if a.model == "yolo":
        return YOLOSeg(a.weights)
    raise ValueError(a.model)


# ─────────────────────────────── commands ───────────────────────────────

def cmd_predict(a):
    """`predict`: write one probability map per image of a split, then meta.json.

    Images without a GT component >= MIN_AREA get an all-zero map from a box model (it has no prompt).

    Args:
        a: parsed arguments (model, name, split, weights, prompt, exclude_list, max, ckpt_dir, crack500, out).
    """
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exclude = read_stems(a.exclude_list) if a.exclude_list else None
    items = split_items(a.crack500, a.split, exclude, a.max)
    out = Path(a.out) / a.name / a.split
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(a, device)
    seconds = 0.0
    for k, (stem, img_p, gt_p) in enumerate(items):
        img = read_image(img_p)
        boxes = gt_boxes(read_gt(gt_p)) if model.uses_boxes else np.zeros((0, 4), np.float32)
        t0 = time.time()
        prob = model.predict(img, boxes) if (len(boxes) or not model.uses_boxes) else np.zeros(img.shape[:2], np.float32)
        seconds += time.time() - t0
        cv2.imwrite(str(out / f"{stem}.png"), np.clip(np.round(prob * 255), 0, 255).astype(np.uint8))
        if (k + 1) % 200 == 0:
            print(f"  [{a.name}/{a.split}] {k + 1}/{len(items)}", flush=True)
    meta = {"name": a.name, "model": a.model, "split": a.split, "prompt": "box (GT components >= 50 px)"
            if model.uses_boxes else (f"text: {a.prompt!r}" if a.model == "sam3_text" else "none"),
            "weights": str(a.weights) if a.weights else None,
            "checkpoints": {str(p): sha256(p) for p in model.ckpts},
            "exclude_list": str(a.exclude_list) if a.exclude_list else None,
            "manifest": manifest(items), "ms_per_image": 1000 * seconds / max(len(items), 1), **model.info()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[{a.name}/{a.split}] {len(items)} maps, {meta['ms_per_image']:.0f} ms/image -> {out}", flush=True)


def score_split(crack500, pred_dir, thresholds):
    """Per-image counts at each threshold in `thresholds` and the threshold sweep for one model/split."""
    meta = json.loads((pred_dir / "meta.json").read_text())
    split = meta["split"]
    gt_dir = Path(crack500) / split
    rows = {t: [] for t in thresholds}
    sweep, stems = np.zeros((len(THRESHOLDS), 3), np.int64), meta["manifest"]["stems"]
    for stem in stems:
        gt = read_gt(gt_dir / (f"{stem}_mask.png" if split in PHOTO_SPLITS else f"{stem}.png"))
        prob = cv2.imread(str(pred_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        assert prob is not None and prob.shape == gt.shape, f"{pred_dir}/{stem}.png"
        sweep += sweep_counts(prob, gt)
        aux = gt_aux_of(gt)
        for t in thresholds:
            c = image_counts(prob >= round(t * 255), gt, aux)
            rows[t].append({"stem": stem, **c})
    return meta, rows, sweep


def cmd_score(a):
    """`score`: metrics for every model folder under --out (or only --models).

    For each model: choose the threshold on each validation split present, score every split at 0.5 and at the
    matching validation threshold, write per-image CSVs, merge the result into summary.json and print a table.

    Args:
        a: parsed arguments (crack500, out, models).
    """
    out = Path(a.out)
    names = a.models or sorted(p.name for p in out.iterdir() if p.is_dir() and any(p.glob("*/meta.json")))
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in names:
        splits = sorted(p.parent.name for p in (out / name).glob("*/meta.json"))
        # 1. thresholds from the validation splits only
        tuned = {}
        for v in ("valcrop", "valdata"):
            if v in splits:
                _, _, sw = score_split(a.crack500, out / name / v, [])
                tuned[v], f1 = best_threshold(sw)
                print(f"[{name}] threshold chosen on {v}: {tuned[v]:.2f} (val F1 {f1:.3f})", flush=True)
        # 2. every split at 0.5 and at its own val-chosen threshold
        res = {"metric_version": METRIC_VERSION, "thresholds": tuned, "splits": {}}
        for s in splits:
            ts = sorted({0.5, *([tuned[VAL_OF[s]]] if VAL_OF[s] in tuned else [])})
            meta, rows, _ = score_split(a.crack500, out / name / s, ts)
            entry = {"meta": {k: v for k, v in meta.items() if k != "manifest"},
                     "manifest": {k: v for k, v in meta["manifest"].items() if k != "stems"}}
            for t in ts:
                tag = "fixed_0.5" if t == 0.5 else "val_tuned"
                entry[tag] = {"threshold": t, **summarize(rows[t])}
                if VAL_OF[s] in tuned and t == tuned[VAL_OF[s]] and t == 0.5:
                    entry["val_tuned"] = entry[tag]
                with open(out / name / s / f"per_image_thr{t:.2f}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["stem", "precision", "recall", "dice", "iou", "thin_gt", "thin_hit", "tp", "fp", "fn"])
                    for r in rows[t]:
                        m = per_image_metrics(r)
                        w.writerow([r["stem"], *(f"{m[k]:.4f}" for k in ("precision", "recall", "dice", "iou")),
                                    r["thin_gt"], r["thin_hit"], r["tp"], r["fp"], r["fn"]])
            res["splits"][s] = entry
        summary[name] = res
        summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print_table(summary, names)


def print_table(summary, names):
    """Print one row per model, split and threshold (the val-tuned row is skipped when it equals 0.5)."""
    cols = ["precision", "recall", "f1", "iou", "miou", "mean_dice", "cldice", "boundary_f", "thin_recall"]
    head = f"{'model':<20}{'split':<11}{'thr':>5}" + "".join(f"{c[:8]:>9}" for c in cols)
    print("\n" + head + "\n" + "-" * len(head))
    for name in names:
        for s, e in summary[name]["splits"].items():
            for tag in ("fixed_0.5", "val_tuned"):
                if tag in e and not (tag == "val_tuned" and e[tag] is e.get("fixed_0.5")):
                    m = e[tag]
                    print(f"{name:<20}{s:<11}{m['threshold']:>5.2f}" + "".join(f"{m[c]:>9.3f}" for c in cols))


def cmd_examples(a):
    """Panels for the val crops with the most thin GT pixels and skeleton branch points: image | GT | each model."""
    out = Path(a.out)
    summary = json.loads((out / "summary.json").read_text())
    items = [x for x in split_items(a.crack500, "valcrop")
             if all((out / m / "valcrop" / f"{x[0]}.png").exists() for m in a.models)]

    def branchiness(gt):
        """Ranking score: skeleton branch points (weighted x 50) plus thin-crack pixels."""
        sk = skeleton(gt).astype(np.uint8)
        nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - 1
        return int(((nb >= 3) & (sk > 0)).sum()) * 50 + int(thin_mask(gt).sum())
    ranked = sorted(items, key=lambda x: -branchiness(read_gt(x[2])))[:a.n]
    fig_dir = out / "examples"
    fig_dir.mkdir(exist_ok=True)
    for stem, img_p, gt_p in ranked:
        img, gt = read_image(img_p), read_gt(gt_p)
        tiles = [img, np.dstack([gt * 255] * 3).astype(np.uint8)]
        labels = ["image", "GT"]
        for name in a.models:
            p = cv2.imread(str(out / name / "valcrop" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if p is None:
                continue
            t = summary[name]["thresholds"].get("valcrop", 0.5)
            pred = p >= round(t * 255)
            vis = np.zeros_like(img)
            vis[pred & gt] = (255, 255, 255)        # true positive
            vis[pred & ~gt] = (255, 64, 64)         # false positive (red)
            vis[~pred & gt] = (64, 128, 255)        # missed (blue)
            tiles.append(vis)
            labels.append(name)
        for t_, l in zip(tiles, labels):
            cv2.putText(t_, l, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imwrite(str(fig_dir / f"{stem}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    print(f"[examples] {len(ranked)} panels in {fig_dir} (white: hit, red: false positive, blue: missed)")


def main():
    """Parse the command line and run predict, score or examples."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True, help="output folder name, e.g. sam2_ft25")
    p.add_argument("--split", required=True, choices=CROP_SPLITS + PHOTO_SPLITS)
    p.add_argument("--weights", default=None)
    p.add_argument("--prompt", default="crack")
    p.add_argument("--exclude-list", default=None)
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--ckpt-dir", default="checkpoints")
    for q in (p, s := sub.add_parser("score"), e := sub.add_parser("examples")):
        q.add_argument("--crack500", default="data/datasets/crack500")
        q.add_argument("--out", default="runs/eval")
    s.add_argument("--models", nargs="*", default=None)
    e.add_argument("--models", nargs="+", required=True)
    e.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    {"predict": cmd_predict, "score": cmd_score, "examples": cmd_examples}[a.cmd](a)


if __name__ == "__main__":
    main()
