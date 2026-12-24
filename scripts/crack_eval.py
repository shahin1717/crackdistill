#!/usr/bin/env python3
"""
One evaluation protocol for every SAM and YOLO model on Crack500 (Trello card "Segmentation Metrics").

Two stages, so that every model is scored by the same code on the same images:

  predict   run one model on one split and save a probability map per image (uint8 PNG, p * 255) plus meta.json
            (model, prompt mode, checkpoint SHA-256, split manifest, ms per image)
  score     read the saved maps of one or more models, choose each model's threshold on the validation split only,
            and report every split at that threshold and at the fixed threshold 0.5; per-image metrics go to CSV
  examples  side-by-side panels of the validation images with the most thin and branching crack pixels
  merge     join the shards of one model/split (predict --shard k/n, one process per GPU) into meta.json
  paired    direct versus tiled maps of the same photos: F1 difference with a 95% interval over photos, also in
            the tile-seam bands, the interior and the image-edge band, and per camera subgroup
  context   the same crops scored with maps made on the crop and with windows of maps made on the parent photo
            (crop_origin), each with its own valcrop threshold; paired differences over parent photos
  compare   two scored models on the same images, each at its own val threshold: the difference in every pooled
            metric (F1, IoU, precision, recall, clDice, boundary F, thin recall, thin precision) with a paired 95%
            interval over parent photos
  dataset   integrity of the Crack500 copy: sizes, image / mask pairs, binary masks, duplicate files, parent photos
            across splits, nested labelled subsets; SHA-256 of every file to dataset_manifest.json

Full photos: direct or tiled (--mode)
  direct    the whole photo in one pass (each model applies its own resize, e.g. SAM to 1024 px)
  tiled     photo x0.8 (the crops' scale), 512 px tiles with stride 256, padded with grey 114 at the bottom / right,
            merged by the pixel-wise maximum and resized back (predict_tiled); box prompts are the GT boxes scaled
            and clipped to each tile (tile_boxes), and a tile without a box is not run
  auto      tiled for YOLO and direct for SAM, as in E6, E7, E10 and the YOLO reference

Splits
  valcrop, testcrop                 the official 348 / 1124 crops
  traincrop                         the 1896 train crops; --exclude-list removes the labelled ones (e.g. the 1418
                                    crops outside train_photos25.txt, held out from both the 10% and 25% teachers)
  valdata, testdata                 the 50 / 200 full-resolution photos (reported separately from crops)
  cfd, deepcrack, gaps384           external test sets (Cross-Dataset card), read from --ood-root as made by
                                    scripts/prepare_ood_datasets.py; crop-sized, so run whole, with the threshold
                                    chosen on the Crack500 val crops (never tuned on the external data)

Models (--model)
  sam1_vit_b | sam1_vit_l | sam1_vit_h        box prompts
  sam2.1_tiny | sam2.1_small | sam2.1_base_plus | sam2.1_large   box prompts; --weights = fine-tuned decoder
  sam3_box                                    SAM 3 interactive mode, box prompts
  sam3_text                                   SAM 3 concept mode, --prompt (no boxes, no GT used)
  yolo                                        --weights = YOLO-seg best.pt (crops: direct; photos: x0.8 tiling)

Box prompts are one box per GT connected component >= 50 px, as for the KD teacher. A box model's map is the
pixel-wise maximum of its per-box probabilities; a YOLO / SAM 3 text map is the maximum of mask probability x score.

Metrics (micro = pooled over all pixels of the split; mean / macro = averaged over images)
  precision, recall, F1 (= Dice, micro), IoU (micro), mIoU and mean Dice (per image), macro precision / recall,
  clDice (skeleton based), boundary F-score (boundary pixels matched within 2 px), thin-crack recall (local width
  <= 4 px), thin-crack precision (predicted pixels in the zone within 4 px of a thin crack and not nearer a thick one
  that are crack), false-positive pixels per megapixel over all images, and the same on crack-free images only
  (Crack500 has none, so that one is unavailable).
  Mask mAP50 / mAP50-95 are not computed here: SAM score maps have no instances that match YOLO's. The YOLO runs
  keep their Ultralytics mAP, and this script adds the pixel metrics that every model shares.

Definitions and policies
  Width       local crack width = 2 x (distance to background), dilated over 5 x 5 so edge pixels get the width of
              their crack (an approximation, exact for straight cracks); thin = width <= THIN_PX.
  Boundary    inner boundary from a 3 x 3 erosion; a boundary pixel is matched if one of the other mask's boundary
              pixels lies within BOUNDARY_TOL px (L2 distance transform with a 3 x 3 mask).
  clDice      skeleton precision (prediction skeleton inside the GT) and skeleton sensitivity (GT skeleton inside
              the prediction), pooled over the split, then their harmonic mean.
  Empty masks a ratio with a zero denominator is NaN (e.g. precision with no predicted pixels). Per-image Dice and
              IoU are 1.0 when both masks are empty, and 0.0 when only one is empty; pooled F1 and IoU are NaN when
              both foreground totals are zero. clDice and boundary F are 0 when there is structure but no matching
              structure (including one empty support), and NaN only when both respective supports are empty.
              Boundary F still allows the documented pixel tolerance. Undefined ratios are left out of macro means
              and undefined bootstrap resamples are excluded and counted in paired comparisons.
  Negatives   a box-prompted model gets no prompt on an image without GT components, so its map there is empty by
              construction. It is not an autonomous negative control: its crack-free false-positive density is
              reported as NaN with a note.
  Map type    every saved map is a SCORE map in [0, 1], quantised to uint8: sigmoid probabilities (box models) or
              mask probability x instance confidence (SAM 3 text, YOLO). Maps are not raw logits and are not meant
              for KD; the KD teacher maps (raw logits per instance) come from scripts/make_pseudo_labels.py.

Checks (score stops with an error rather than report a number that may be wrong)
  - the split has its expected size (EXPECTED_N) unless predict ran with --exclude-list or --max;
  - the stem list is unique and equals the current dataset's ordered list; when meta.json has content hashes
    (image and GT file SHA-256), those must match too (older maps without them are reported as "legacy");
  - the folder holds exactly one uint8 single-channel map per stem, no missing and no stale extra maps, each the
    size of its GT;
  - every split of a model was predicted with the same checkpoint hashes and inference settings as the validation
    split its threshold comes from;
  - all models scored together on a split used the same ordered image list.
  Checkpoints are checked when loaded: fine-tuned SAM 3 box weights must record training with fresh autocast casts
  (check_sam3_box_weights; E8 run 1 is refused) and a YOLO student must be a one-class segmentation model.

Where it sits
  The teacher notebooks (teacher_notebooks/E6*, E7*, built by scripts/build_teacher_notebooks.py) call this script
  as a command-line tool, one `predict` per model and split, then one `score`. Box-prompted SAM 2.1 reuses the
  differentiable decoder path of scripts/sam2_teacher_finetune.py and the checkpoint download of scripts/sam_bakeoff.py,
  so the maps here are the same masks the distillation teacher produced. SAM 3 can run in a separate Python
  environment: `predict` only needs cv2, numpy, torch, PIL and the model's own package, and `score` needs no model at all.

Public interface
  Data       split_items, read_image, read_gt, gt_boxes, manifest, read_stems, sha256, check_split, run_settings,
             crop_origin
  Tiling     tile_grid, tile_boxes, predict_tiled, seam_mask, edge_mask
  Metrics    image_counts, gt_aux_of, summarize, per_image_metrics, sweep_counts, best_threshold, thin_mask, skeleton,
             boundary, within
  Models     Model (base), SAM1, SAM2, SAM3Box, SAM3Text, YOLOSeg, build_model, load_sam3
  Commands   cmd_predict, cmd_score, cmd_examples, cmd_merge, cmd_paired, cmd_context, main

Dependencies and side effects
  numpy, OpenCV, scikit-image (skeletons); torch plus segment_anything / sam2 / sam3 / ultralytics only for the model
  that is loaded. Checkpoints are downloaded to --ckpt-dir when missing (network). Writes PNG maps, meta.json,
  per_image_thr*.csv, summary.json (merged with an existing one) and examples/*.jpg under --out.

Invariants
  - Thresholds are chosen on valcrop (crops) or valdata (photos) only, never on the split being reported.
  - Maps are stored as uint8 (p * 255); a threshold t is applied as map >= round(t * 255), here and in sweep_counts.
  - A box model gets no prompt for a GT component under MIN_AREA px, so such pixels count as missed.
  - METRIC_VERSION must change whenever a metric definition changes, so old and new summaries are not mixed:
    summary.json entries of another version are moved to summary_incompatible.json, never merged.
  - meta.json records the evaluator file's SHA-256, METRIC_VERSION, package versions, GPU, seed and precision.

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
OOD_SPLITS = ("cfd", "deepcrack", "gaps384")              # external test sets: <ood root>/<name>/images, masks (*.png)
OOD_ROOT = "data/ood"                                       # set by --ood-root; made by scripts/prepare_ood_datasets.py
VAL_OF = {"traincrop": "valcrop", "valcrop": "valcrop", "testcrop": "valcrop", "valdata": "valdata", "testdata": "valdata",
          **{s: "valcrop" for s in OOD_SPLITS}}            # external sets: crop-sized, thresholds from Crack500 val crops
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 ... 0.95, the grid searched on val
BOUNDARY_TOL = 2          # px
MIN_AREA = 50             # same as sam2_teacher_finetune.instances
THIN_PX = 4               # a GT pixel is thin if the local crack width is <= 4 px
METRIC_VERSION = 2        # structural zero-overlap / empty-mask policy and undefined intervals
TILE_SCALE, TILE, STRIDE = 0.8, 512, 256   # tiled photos: x0.8 (the crops' scale), 512 px tiles, 50% overlap
TILE_PAD = 114            # grey padding of the last row / column of tiles (Ultralytics' letterbox value)
TILE_MIN_BOX = 8          # a GT box clipped to a tile is kept if its longer side is >= 8 px (at tile scale)
SEAM_BAND, EDGE_BAND = 16, 32   # px at full resolution, for the seam and image-edge analysis of tiled maps
SEED = 0                  # set before predict; inference is deterministic, the seed only guards library sampling
EXPECTED_N = {"traincrop": 1896, "valcrop": 348, "testcrop": 1124, "valdata": 50, "testdata": 200,
              "cfd": 118, "deepcrack": 237, "gaps384": 509}
# meta.json keys that may differ between the splits of one model; every other key must match its validation split
PER_SPLIT_KEYS = {"name", "split", "manifest", "ms_per_image", "exclude_list", "max", "environment", "evaluator",
                  "weights", "checkpoints"}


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
    """[(stem, image path, mask path)] in a fixed order (external sets are read from OOD_ROOT, not crack500)."""
    d = Path(crack500) / split
    if split in OOD_SPLITS:
        d = Path(OOD_ROOT) / split
        items = [(p.stem, p, d / "masks" / p.name) for p in sorted((d / "images").glob("*.png"))]
        missing = [m for _, _, m in items if not m.exists()]
        assert not missing, f"{split}: {len(missing)} images without a mask, e.g. {missing[:2]}"
    elif split in PHOTO_SPLITS:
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


def manifest(items, files=False):
    """Record of exactly which images a run used.

    Args:
        items: output of split_items.
        files: also hash the image and GT file contents (one SHA-256 over "stem image_sha gt_sha" lines in order).

    Returns:
        dict: {"n", "sha256" of the newline-joined stems in order, "parents_sha256", "stems"} and, with files=True,
        "files_sha256".
    """
    stems = [s for s, _, _ in items]
    split = Path(items[0][1]).parent.name if items and items[0][1] else None
    if split == "images":                       # an external set: <root>/<name>/images/<stem>.png
        split = Path(items[0][1]).parent.parent.name
    parents = [parent_of(s, split) for s in stems]
    m = {"n": len(stems), "sha256": hashlib.sha256("\n".join(stems).encode()).hexdigest(),
         "parents_sha256": hashlib.sha256("\n".join(parents).encode()).hexdigest(), "stems": stems}
    if files:
        lines = (f"{s} {sha256(i)} {sha256(g)}" for s, i, g in items)
        m["files_sha256"] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return m


def crop_origin(stem):
    """Parent photo and top-left corner (x, y, 0-based) of a Crack500 crop: stems are <photo>_<x>_<y>, 1-based.

    Checked against the GT: the mask of every val and test crop equals the window of its photo's mask at this corner
    (1472 of 1472). The crop JPEGs were saved separately, so their pixels differ from the photo's by JPEG noise only.
    """
    photo, x, y = stem.rsplit("_", 2)
    return photo, int(x) - 1, int(y) - 1


PHOTO_OF = {"valcrop": "valdata", "testcrop": "testdata"}


def read_image(path):
    """Image as RGB uint8 (H, W, 3); EXIF rotation is ignored so it matches the mask."""
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)


def read_gt(path):
    """GT mask as bool (H, W): pixel value > 127 is crack; EXIF rotation is ignored as for the image."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if m is None:
        raise FileNotFoundError(f"cannot read GT mask {path}")
    return m > 127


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
        "thin_zone_pred": int((gt_aux["thin_zone"] & pred).sum()), "thin_zone_tp": int((gt_aux["thin_zone"] & pred & gt).sum()),
    }


def gt_aux_of(gt):
    """GT-only quantities for image_counts, computed once per image and reused for every threshold.

    Returns:
        dict: skeleton, boundary and thin-crack masks ("skel_mask", "bnd_mask", "thin_mask") and their pixel counts.
    """
    s, b, t = skeleton(gt), boundary(gt), thin_mask(gt)
    return {"skel_mask": s, "skel": int(s.sum()), "bnd_mask": b, "bnd": int(b.sum()), "thin_mask": t, "thin": int(t.sum()),
            "thin_zone": thin_zone(gt, t)}


def thin_zone(gt, thin):
    """Pixels attributed to thin cracks, for thin-crack precision.

    A pixel belongs to the zone if it lies within THIN_PX px of a thin GT pixel and is not closer to a thick GT pixel
    (ties go to thin). Predicted pixels far from every crack are outside all zones; they lower the overall
    precision, not the thin-crack precision.

    Args:
        gt: bool (H, W) mask.
        thin: thin_mask(gt).

    Returns:
        bool (H, W): the zone (empty when the image has no thin GT pixel).
    """
    if not thin.any():
        return np.zeros_like(gt)
    d_thin = cv2.distanceTransform((~thin).astype(np.uint8), cv2.DIST_L2, 3)
    thick = gt & ~thin
    d_thick = cv2.distanceTransform((~thick).astype(np.uint8), cv2.DIST_L2, 3) if thick.any() else np.full(gt.shape, np.inf, np.float32)
    return (d_thin <= THIN_PX) & (d_thin <= d_thick)


def ratio(a, b):
    """a / b, or NaN when b is 0 (an undefined metric, e.g. precision with no predicted pixels)."""
    return a / b if b else float("nan")


def per_image_metrics(c):
    """Precision, recall, Dice, IoU, clDice, boundary F and thin recall of one image from its counts.

    Args:
        c: one row of image_counts.

    Returns:
        dict: per-image metrics; Dice and IoU are 1.0 when both the prediction and the GT are empty.
    """
    p, r = ratio(c["tp"], c["tp"] + c["fp"]), ratio(c["tp"], c["tp"] + c["fn"])
    union = c["tp"] + c["fp"] + c["fn"]
    return {"precision": p, "recall": r, "dice": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]) if union else 1.0,
            "iou": ratio(c["tp"], union) if union else 1.0,
            "cldice": float(POOLED["cldice"](c)),
            "boundary_f": float(POOLED["boundary_f"](c)),
            "thin_recall": ratio(c["thin_hit"], c["thin_gt"]),
            "thin_precision": ratio(c.get("thin_zone_tp", 0), c["thin_zone_pred"]) if "thin_zone_pred" in c else float("nan")}


def summarize(rows):
    """rows: per-image count dicts -> split metrics."""
    if not rows:
        return {"images": 0}
    s = {k: sum(r[k] for r in rows) for k, v in rows[0].items() if not isinstance(v, str)}
    p, r = ratio(s["tp"], s["tp"] + s["fp"]), ratio(s["tp"], s["tp"] + s["fn"])
    per = [per_image_metrics(r) for r in rows]
    empty = [r for r in rows if r["gt_pixels"] == 0]
    return {
        "images": len(rows), "precision": p, "recall": r,
        "f1": ratio(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]), "iou": ratio(s["tp"], s["tp"] + s["fp"] + s["fn"]),
        "miou": float(np.mean([m["iou"] for m in per])), "mean_dice": float(np.mean([m["dice"] for m in per])),
        "macro_precision": float(np.nanmean([m["precision"] for m in per])) if any(m["precision"] == m["precision"] for m in per) else float("nan"),
        "macro_recall": float(np.nanmean([m["recall"] for m in per])) if any(m["recall"] == m["recall"] for m in per) else float("nan"),
        "cldice": float(POOLED["cldice"](s)),
        "boundary_f": float(POOLED["boundary_f"](s)),
        "thin_recall": ratio(s["thin_hit"], s["thin_gt"]),
        "thin_precision": ratio(s["thin_zone_tp"], s["thin_zone_pred"]) if "thin_zone_pred" in s else float("nan"),
        "fp_per_mpx": ratio(s["fp"] * 1e6, s["pixels"]),
        "crack_free_images": len(empty),
        "fp_per_mpx_crack_free": ratio(sum(r["fp"] for r in empty) * 1e6, sum(r["pixels"] for r in empty)),
    }


def parent_of(stem, split):
    """Parent photo of an image, the unit the bootstrap resamples.

    Crack500 and GAPs384 crop stems end in _<x>_<y>; DeepCrack crops of one photo are <photo>-<k>; full photos and
    CFD images are their own parent.
    """
    if split in PHOTO_SPLITS or split == "cfd":
        return stem
    if split == "deepcrack":
        return stem.rsplit("-", 1)[0]
    return stem.rsplit("_", 2)[0]


def subgroup_of(stem):
    """Camera subgroup of a full photo: Crack500's IMG_* photos come from other cameras than the cropped ones."""
    return "other_cameras" if stem.startswith("IMG_") else "crop_source"


def bootstrap_ci(rows, split, n_boot=1000, seed=0):
    """95% intervals of the pooled metrics, resampling parent photos with replacement.

    Crops of one photo are correlated, so the photo (not the crop) is the unit that is resampled.

    Args:
        rows: per-image count dicts with "stem" (from image_counts).
        split: split name, to find each image's parent.
        n_boot: number of bootstrap resamples.
        seed: random seed (fixed, so the intervals are reproducible).

    Returns:
        dict: {"parents": n, metric: [low, high]} for f1, iou, precision and recall.
    """
    parents = sorted({parent_of(r["stem"], split) for r in rows})
    idx = {p: i for i, p in enumerate(parents)}
    c = np.zeros((len(parents), 3))
    for r in rows:
        c[idx[parent_of(r["stem"], split)]] += (r["tp"], r["fp"], r["fn"])
    pick = np.random.default_rng(seed).integers(0, len(parents), (n_boot, len(parents)))
    tp, fp, fn = (c[pick, k].sum(1) for k in range(3))
    with np.errstate(invalid="ignore", divide="ignore"):
        stats = {"f1": 2 * tp / (2 * tp + fp + fn), "iou": tp / (tp + fp + fn), "precision": tp / (tp + fp),
                 "recall": tp / (tp + fn)}
    return {"parents": len(parents), **{k: percentile_ci(v) for k, v in stats.items()}}


def paired_diff_ci(ca, cb, groups, n_boot=1000, seed=0):
    """F1(b) - F1(a) of two methods scored on the same images, with a 95% interval by resampling groups (parents).

    Args:
        ca, cb: arrays (n_images, 3) of tp, fp, fn for method a and b, rows in the same image order.
        groups: n_images group ids (parent photo of each image).

    Returns:
        dict: {"f1_a", "f1_b", "diff", "ci95": [low, high], "groups"}.
    """
    ca, cb = np.asarray(ca, np.float64), np.asarray(cb, np.float64)
    ids = sorted(set(groups))
    idx = {g: i for i, g in enumerate(ids)}
    ga, gb = np.zeros((len(ids), 3)), np.zeros((len(ids), 3))
    for g, a_, b_ in zip(groups, ca, cb):
        ga[idx[g]] += a_
        gb[idx[g]] += b_
    f1 = lambda c: _r(2 * c[..., 0], 2 * c[..., 0] + c[..., 1] + c[..., 2])
    pick = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    d = f1(gb[pick].sum(1)) - f1(ga[pick].sum(1))
    fa, fb = float(f1(ga.sum(0))), float(f1(gb.sum(0)))
    return {"f1_a": fa, "f1_b": fb, "diff": fb - fa, "ci95": percentile_ci(d),
            "groups": len(ids), "nan_resamples": int((~np.isfinite(d)).sum())}



def _r(a, b):
    """Elementwise a / b with NaN where b == 0 (numpy arrays or scalars)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def structural_f(pred_hits, pred_total, gt_hits, gt_total):
    """Harmonic mean of structure precision/recall, shared by every scoring path.

    A missed or spurious structure has score 0, not NaN. Both structural supports
    empty is genuinely undefined. Counts may be scalars or bootstrap arrays.
    """
    p, r = _r(pred_hits, pred_total), _r(gt_hits, gt_total)
    has_support = (np.asarray(pred_total) > 0) | (np.asarray(gt_total) > 0)
    return np.where(has_support, np.where((p > 0) & (r > 0), _r(2 * p * r, p + r), 0.0), np.nan)


def percentile_ci(values):
    """95% percentile interval over defined resamples only; no interval if none."""
    values = np.asarray(values, np.float64)
    valid = values[np.isfinite(values)]
    return [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))] if valid.size else [float("nan")] * 2


# Pooled metrics from summed per-image counts (dict of arrays); the same definitions as summarize().
POOLED = {
    "f1": lambda c: _r(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
    "iou": lambda c: _r(c["tp"], c["tp"] + c["fp"] + c["fn"]),
    "precision": lambda c: _r(c["tp"], c["tp"] + c["fp"]),
    "recall": lambda c: _r(c["tp"], c["tp"] + c["fn"]),
    "cldice": lambda c: structural_f(c["skel_pred_in_gt"], c["skel_pred"], c["skel_gt_in_pred"], c["skel_gt"]),
    "boundary_f": lambda c: structural_f(c["bnd_pred_hit"], c["bnd_pred"], c["bnd_gt_hit"], c["bnd_gt"]),
    "thin_recall": lambda c: _r(c["thin_hit"], c["thin_gt"]),
    "thin_precision": lambda c: _r(c["thin_zone_tp"], c["thin_zone_pred"]),
}
POOLED_KEYS = {"f1": ("tp", "fp", "fn"), "iou": ("tp", "fp", "fn"), "precision": ("tp", "fp"), "recall": ("tp", "fn"),
               "cldice": ("skel_pred", "skel_pred_in_gt", "skel_gt", "skel_gt_in_pred"),
               "boundary_f": ("bnd_pred", "bnd_pred_hit", "bnd_gt", "bnd_gt_hit"),
               "thin_recall": ("thin_hit", "thin_gt"), "thin_precision": ("thin_zone_tp", "thin_zone_pred")}


def paired_metrics_ci(rows_a, rows_b, groups, metrics=None, n_boot=1000, seed=0):
    """metric(b) - metric(a) for two methods scored on the same images, every pooled metric, 95% intervals by groups.

    Generalises paired_diff_ci (F1 only) to the structural metrics. Images are summed within their group (parent
    photo), groups are resampled with replacement, and each metric is recomputed from the summed counts.

    Args:
        rows_a, rows_b: per-image count dicts (image_counts or the per-image CSV), the same images in the same order.
        groups: group id (parent photo) of each image.
        metrics: names from POOLED; default every metric whose counts are present in both row lists.
        n_boot: bootstrap resamples. seed: random seed.

    Returns:
        dict: {metric: {"a", "b", "diff", "ci95": [low, high], "nan_resamples"}, "groups": n, "images": n}. A metric
        that is undefined on the full set (zero denominator) has NaN values; resamples where it is undefined are
        left out of the interval and counted in nan_resamples.

    Raises:
        ValueError: different numbers of images, or no common metric.
    """
    if not (len(rows_a) == len(rows_b) == len(groups)):
        raise ValueError(f"paired rows differ in length: {len(rows_a)}, {len(rows_b)}, {len(groups)}")
    have = lambda rows, m: rows and all(k in rows[0] for k in POOLED_KEYS[m])
    metrics = [m for m in (metrics or POOLED) if have(rows_a, m) and have(rows_b, m)]
    if not metrics:
        raise ValueError("no metric with counts in both row lists")
    ids = sorted(set(groups))
    pos = {g: i for i, g in enumerate(ids)}
    idx = np.array([pos[g] for g in groups])
    keys = sorted({k for m in metrics for k in POOLED_KEYS[m]})

    def grouped(rows):
        out = {}
        for k in keys:
            out[k] = np.bincount(idx, weights=[float(r[k]) for r in rows], minlength=len(ids))
        return out

    ga, gb = grouped(rows_a), grouped(rows_b)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    res = {"groups": len(ids), "images": len(groups)}
    for m in metrics:
        fa, fb = float(POOLED[m]({k: v.sum() for k, v in ga.items()})), float(POOLED[m]({k: v.sum() for k, v in gb.items()}))
        d = POOLED[m]({k: v[pick].sum(1) for k, v in gb.items()}) - POOLED[m]({k: v[pick].sum(1) for k, v in ga.items()})
        ok = np.isfinite(d)
        ci = percentile_ci(d)
        res[m] = {"a": fa, "b": fb, "diff": fb - fa, "ci95": ci, "nan_resamples": int((~ok).sum())}
    return res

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

    def predict_tiles(self, tiles, boxes):
        """Maps of several tiles (a batch hook; the default runs predict on each)."""
        return [self.predict(t, b) for t, b in zip(tiles, boxes)]

    # Defaults recorded in meta.json; subclasses override what differs.
    map_type = "max over box prompts of sigmoid(mask logit)"
    precision = "float32"
    preprocessing = "model's own resize and normalisation of the full image"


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
    precision = "image encoder under float16 autocast on CUDA, mask decoder float32"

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


SAM3_REPO = "facebook/sam3"     # what build_sam3_image_model() downloads by default (file sam3.pt)


def sam3_checkpoint(revision):
    """Download sam3.pt (and its config.json) from Hugging Face at a fixed revision; needs HF_TOKEN (gated).

    Args:
        revision: a commit hash of the facebook/sam3 model repository, or None for its current main.

    Returns:
        Path: the local checkpoint file.
    """
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo_id=SAM3_REPO, filename="config.json", revision=revision)
    return Path(hf_hub_download(repo_id=SAM3_REPO, filename="sam3.pt", revision=revision))


def sam3_package_info():
    """Version and installed git commit of the sam3 package (from pip's direct_url.json), for meta.json."""
    from importlib import metadata
    info = {}
    try:
        dist = metadata.distribution("sam3")
        info["sam3_version"] = dist.version
        direct = dist.read_text("direct_url.json")
        if direct:
            vcs = json.loads(direct).get("vcs_info", {})
            info["sam3_commit"] = vcs.get("commit_id")
            info["sam3_url"] = json.loads(direct).get("url")
    except Exception as e:     # the record is best effort; never fail a run over it
        info["sam3_package_info_error"] = f"{type(e).__name__}: {e}"
    return info


def load_sam3(interactive, checkpoint=None):
    """Build the SAM 3 image model.

    Args:
        interactive: True to enable the SAM-1-style box mode (predict_inst).
        checkpoint: local sam3.pt to load (from sam3_checkpoint); None lets SAM 3 download its default.

    Returns:
        tuple: (the torch module, the model).
    """
    import torch
    import sam3
    from sam3 import build_sam3_image_model
    kw = {"checkpoint_path": str(checkpoint), "load_from_HF": False} if checkpoint else {}
    try:
        model = build_sam3_image_model(enable_inst_interactivity=interactive, **kw)
    except Exception as e:   # older installs need the BPE vocabulary path explicitly
        bpe = Path(sam3.__file__).parent.parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        print(f"[sam3] default build failed ({type(e).__name__}: {e}); retrying with bpe_path={bpe}", flush=True)
        model = build_sam3_image_model(bpe_path=str(bpe), enable_inst_interactivity=interactive, **kw)
    return torch, model


def check_sam3_box_weights(state, path=""):
    """Refuse fine-tuned SAM 3 box weights that cannot be trusted.

    Weights from scripts/sam3_box_finetune.py carry their training config. Runs before the autocast fix (E8 run 1)
    trained against stale bfloat16 casts of the zero-shot decoder, so their saved weights are not the model that was
    validated; their config has no "autocast" entry.

    Raises:
        ValueError: a module is missing, or the config shows training without fresh casts.
    """
    missing = [k for k in ("sam_mask_decoder", "sam_prompt_encoder") if k not in state]
    if missing:
        raise ValueError(f"{path}: not a SAM 3 box decoder file (missing {missing})")
    if "fresh_casts" not in state.get("config", {}).get("autocast", ""):
        raise ValueError(f"{path}: trained without the autocast fix (no 'autocast' in its config, e.g. E8 run 1): "
                         "its saved weights were never used in a training forward and are not the validated model")


def check_yolo_weights(task, names, path=""):
    """A student checkpoint must be a one-class (crack) segmentation model.

    Raises:
        ValueError: another task (detect, classify) or another class list.
    """
    if task != "segment":
        raise ValueError(f"{path}: task {task!r}, expected a segmentation model")
    if len(names) != 1:
        raise ValueError(f"{path}: {len(names)} classes {dict(names)}, expected one (crack)")


class SAM3Box(Model):
    """SAM 3 in its interactive (SAM-1 task) mode: one mask per box through model.predict_inst."""
    precision = "bfloat16 autocast, opened process-wide by SAM 3's tracker at build time"

    def __init__(self, device, revision=None, weights=None):
        """Build SAM 3 with instance interactivity (gated Hugging Face checkpoint, needs HF_TOKEN).

        Args:
            device: "cuda" or "cpu".
            revision: facebook/sam3 revision to pin, or None for SAM 3's default download.
            weights: fine-tuned mask decoder + prompt encoder of the interactive predictor (from
                scripts/sam3_box_finetune.py train), or None for zero-shot.
        """
        from sam3.model.sam3_image_processor import Sam3Processor
        ckpt = sam3_checkpoint(revision) if revision else None
        self.ckpts, self.revision = ((ckpt,) if ckpt else ()) + ((Path(weights),) if weights else ()), revision
        self.torch, self.model = load_sam3(True, ckpt)
        if weights:
            state = self.torch.load(weights, map_location="cpu")
            check_sam3_box_weights(state, weights)
            tracker = self.model.inst_interactive_predictor.model
            tracker.sam_mask_decoder.load_state_dict(state["sam_mask_decoder"])
            tracker.sam_prompt_encoder.load_state_dict(state["sam_prompt_encoder"])
        # SAM 3 keeps a process-wide bfloat16 autocast open, whose weight-cast cache is never cleared: drop any casts
        # made before these weights were loaded (see sam3_box_finetune.fresh_casts).
        self.torch.clear_autocast_cache()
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
        return {"sam3": "interactive (predict_inst), box prompts", "hf_repo": SAM3_REPO, "hf_revision": self.revision,
                **sam3_package_info()}


def max_score_map(masks, scores, size, interpolate, chunk=16):
    """Pixel-wise maximum over instances of (upsampled mask probability x instance score), a few instances at a time.

    Same result as SAM 3's own path (upsample all N low-resolution mask logits to the photo size, sigmoid, then the
    maximum), whose N x H x W tensors ran out of T4 memory on full test photos in E10 (~200 instances, 5.9 GB).

    Args:
        masks: N x h x w low-resolution mask logits (torch).
        scores: N instance scores (torch).
        size: (H, W) of the original image.
        interpolate: SAM 3's resize function (sam3.model.data_misc.interpolate), called as in Sam3Processor.
        chunk: instances per step; changes memory only.

    Returns:
        torch float32 H x W map on the masks' device; all zero if N = 0.
    """
    import torch
    out = torch.zeros(size, dtype=torch.float32, device=masks.device)
    for i in range(0, len(scores), chunk):
        m = interpolate(masks[i:i + chunk].unsqueeze(1), size, mode="bilinear", align_corners=False).sigmoid()
        out = torch.maximum(out, (m[:, 0].float() * scores[i:i + chunk].float()[:, None, None]).amax(0))
    return out


class SAM3Text(Model):
    """SAM 3 in its concept mode: all instances matching a text prompt, no boxes and no GT used."""
    uses_boxes = False
    map_type = "max over instances of sigmoid(mask logit) x instance score (score > CONFIDENCE)"
    preprocessing = "resize to 1008 x 1008, normalise to [-1, 1] (Sam3Processor); masks upsampled bilinearly"

    CONFIDENCE = 0.05   # instance score cutoff inside SAM 3 (frozen since E6b)
    CHUNK = 16          # instances per step of the upsampling and maximum (memory only, the map does not change)

    def __init__(self, device, prompt, revision=None):
        """Build SAM 3 for text prompts; instances scoring below CONFIDENCE are dropped, the rest is thresholded later.

        Args:
            device: "cuda" or "cpu".
            prompt: the noun phrase, e.g. "crack".
            revision: facebook/sam3 revision to pin, or None for SAM 3's default download.
        """
        from sam3.model.sam3_image_processor import Sam3Processor
        ckpt = sam3_checkpoint(revision) if revision else None
        self.ckpts, self.revision = ((ckpt,) if ckpt else ()), revision
        self.torch, model = load_sam3(False, ckpt)
        self.proc = Sam3Processor(model, device=device, confidence_threshold=self.CONFIDENCE)
        self.prompt = prompt

    # The concept (text) path mixes bfloat16 and float32 tensors unless it runs under autocast, as in Meta's own
    # example; on GPUs without native bfloat16 (T4) it falls back to float16 autocast if bfloat16 fails.
    amp = "bfloat16"

    def _run(self, img):
        """One forward pass under autocast with the current dtype; returns the H x W score map as numpy.

        Sam3Processor.set_text_prompt step by step (sam3@31cb7e6, _forward_grounding): text features, grounding,
        score = sigmoid(logit) x sigmoid(presence), instances above CONFIDENCE kept. Only the upsampling of the
        kept masks is done in chunks by max_score_map instead of all at once; boxes and binary masks are not built.
        """
        from PIL import Image
        from sam3.model.data_misc import interpolate
        torch, proc = self.torch, self.proc
        model = proc.model
        with torch.inference_mode(), torch.autocast("cuda", dtype=getattr(torch, self.amp)):
            state = proc.set_image(Image.fromarray(img))
            state["backbone_out"].update(model.backbone.forward_text([self.prompt], device=proc.device))
            out = model.forward_grounding(backbone_out=state["backbone_out"], find_input=proc.find_stage,
                                          geometric_prompt=model._get_dummy_prompt(), find_target=None)
            probs = (out["pred_logits"].sigmoid() * out["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
            keep = probs > proc.confidence_threshold
            score_map = max_score_map(out["pred_masks"][keep], probs[keep], tuple(img.shape[:2]), interpolate,
                                      self.CHUNK)
            del state, out
            score_map = score_map.cpu().numpy()
        torch.cuda.empty_cache()
        return score_map

    def predict(self, img, boxes):
        """Map of one image: pixel-wise maximum of instance probability x instance score (boxes are ignored)."""
        try:
            return self._run(img)
        except RuntimeError as e:
            # Only a dtype failure switches to float16; out of memory must stop the run, not change the settings.
            if self.amp != "bfloat16" or isinstance(e, self.torch.OutOfMemoryError):
                raise
            print(f"[sam3_text] bfloat16 autocast failed ({e}); switching to float16", flush=True)
            self.amp = "float16"
            return self._run(img)

    def info(self):
        """Model settings recorded in meta.json."""
        return {"sam3": "concept mode (Sam3Processor grounding, chunked upsampling)", "prompt": self.prompt,
                "confidence_threshold": self.CONFIDENCE, "autocast": self.amp, "precision": f"{self.amp} autocast",
                "hf_repo": SAM3_REPO,
                "hf_revision": self.revision, **sam3_package_info()}


class YOLOSeg(Model):
    """A YOLO-seg student; by default (--mode auto) full photos are tiled at the crop scale, crops run whole."""
    uses_boxes = False
    map_type = "max over instances of mask probability x box confidence (conf >= 0.05)"
    preprocessing = "each image or tile letterboxed to 512"

    def __init__(self, weights):
        """Load an Ultralytics segmentation checkpoint (best.pt)."""
        from ultralytics import YOLO
        self.m = YOLO(str(weights))
        self.ckpts = (Path(weights),)
        check_yolo_weights(self.m.task, self.m.names, weights)

    def _maps(self, imgs):
        """Score maps (max over instances of mask x confidence) for a batch of RGB images, resized to each image."""
        res = self.m.predict([cv2.cvtColor(i, cv2.COLOR_RGB2BGR) for i in imgs], imgsz=TILE, conf=0.05,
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
        """Map of one whole image (letterboxed to 512); boxes are ignored. Tiling is done by predict_tiled."""
        return self._maps([img])[0]

    def predict_tiles(self, tiles, boxes):
        """Maps of a batch of tiles in one Ultralytics call."""
        return self._maps(tiles)

    def info(self):
        """Model settings recorded in meta.json."""
        return {"yolo": "Ultralytics predict, imgsz 512, retina masks, max_det 50", "conf": 0.05}


# ─────────────────────────────── tiling ───────────────────────────────

def tile_grid(h, w, tile=TILE, stride=STRIDE):
    """Top-left corners of the tiles covering an h x w image, and the padded canvas size.

    Tiles start every `stride` px; the canvas is padded on the bottom / right so the last tile fits (the YOLO
    reference grid). Returns ([(y, x), ...] row by row, (H, W)).
    """
    H = max(tile, int(np.ceil((h - tile) / stride)) * stride + tile)
    W = max(tile, int(np.ceil((w - tile) / stride)) * stride + tile)
    return [(y, x) for y in range(0, H - tile + 1, stride) for x in range(0, W - tile + 1, stride)], (H, W)


def tile_boxes(boxes, y, x, tile=TILE, min_side=TILE_MIN_BOX):
    """GT boxes (pixel-inclusive xyxy, already at tile scale) clipped to the tile at (y, x), in tile coordinates.

    Only the boxes are clipped: no GT pixel mask is used, so a clipped box may hold a corner of a box without
    crack pixels. A clipped box whose longer side is under `min_side` px is dropped (a sliver at the tile edge).
    A tile without boxes gets no prompt and an empty map.
    """
    if not len(boxes):
        return np.zeros((0, 4), np.float32)
    b = boxes.copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]] - x, 0, tile - 1)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]] - y, 0, tile - 1)
    inside = (boxes[:, 2] >= x) & (boxes[:, 0] <= x + tile - 1) & (boxes[:, 3] >= y) & (boxes[:, 1] <= y + tile - 1)
    long_side = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) + 1
    return b[inside & (long_side >= min_side)].astype(np.float32)


def predict_tiled(model, img, boxes, scale=TILE_SCALE, tile=TILE, stride=STRIDE):
    """Tiled inference on one full photo; returns the map at the photo's size.

    1. resize the photo by `scale` (INTER_AREA) and pad it with TILE_PAD to the grid of tile_grid;
    2. run the model on every tile (box models: the GT boxes scaled by `scale` and clipped by tile_boxes; a tile
       without a box is not run and stays empty);
    3. merge overlapping tiles by the pixel-wise maximum (a crack seen by two tiles is not counted twice), drop the
       padding and resize back to the photo size (INTER_LINEAR).
    Each tile reaches the model at the model's own input size (SAM: resized to 1024 / 1008; YOLO: 512), so tiling
    gives every model the same scene coverage, not the same internal resolution.
    """
    h0, w0 = img.shape[:2]
    small = img if scale == 1 else cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    pos, (H, W) = tile_grid(h, w, tile, stride)
    canvas = np.full((H, W, 3), TILE_PAD, np.uint8)
    canvas[:h, :w] = small
    sb = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    if len(sb):                                # pixel-inclusive xyxy, scaled about pixel edges
        sb[:, :2] *= scale
        sb[:, 2:] = (sb[:, 2:] + 1) * scale - 1
    jobs = [(y, x, tile_boxes(sb, y, x, tile)) for y, x in pos]
    if model.uses_boxes:
        jobs = [j for j in jobs if len(j[2])]
    out = np.zeros((H, W), np.float32)
    for i in range(0, len(jobs), 16):
        part = jobs[i:i + 16]
        maps = model.predict_tiles([canvas[y:y + tile, x:x + tile] for y, x, _ in part], [b for _, _, b in part])
        for (y, x, _), m in zip(part, maps):
            np.maximum(out[y:y + tile, x:x + tile], m, out=out[y:y + tile, x:x + tile])
    out = out[:h, :w]
    return out if scale == 1 else cv2.resize(out, (w0, h0), interpolation=cv2.INTER_LINEAR)


def seam_mask(shape, scale=TILE_SCALE, tile=TILE, stride=STRIDE, band=SEAM_BAND):
    """Full-resolution pixels within `band` px of an inner tile edge of the tiled grid (image borders excluded)."""
    h0, w0 = shape
    pos, _ = tile_grid(round(h0 * scale), round(w0 * scale), tile, stride)
    m = np.zeros((h0, w0), bool)
    for c in {v for y, _ in pos for v in (y, y + tile)}:
        r = c / scale
        if 0 < r < h0:
            m[max(0, int(r - band)):int(r + band), :] = True
    for c in {v for _, x in pos for v in (x, x + tile)}:
        r = c / scale
        if 0 < r < w0:
            m[:, max(0, int(r - band)):int(r + band)] = True
    return m


def edge_mask(shape, band=EDGE_BAND):
    """Full-resolution pixels within `band` px of the image border."""
    m = np.ones(shape, bool)
    m[band:-band, band:-band] = False
    return m


def environment():
    """Versions of Python, the numeric stack and the model packages, and the GPU, for meta.json."""
    from importlib import metadata
    env = {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__}
    for pkg in ("torch", "torchvision", "scikit-image", "ultralytics", "sam2", "segment_anything", "sam3"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        pass
    return env


def evaluator():
    """Identity of this evaluator: METRIC_VERSION and the SHA-256 of this file."""
    return {"metric_version": METRIC_VERSION, "file_sha256": sha256(__file__)}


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
        return SAM3Box(device, a.sam3_revision, a.weights)
    if a.model == "sam3_text":
        return SAM3Text(device, a.prompt, a.sam3_revision)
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
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exclude = read_stems(a.exclude_list) if a.exclude_list else None
    items = split_items(a.crack500, a.split, exclude, a.max)
    mode = a.mode if a.mode != "auto" else ("tiled" if a.model == "yolo" and a.split in PHOTO_SPLITS else "direct")
    if mode == "tiled" and a.split not in PHOTO_SPLITS:
        raise ValueError("--mode tiled is for the full photos (valdata, testdata); crops are already at tile scale")
    full = manifest(items, files=True)
    shard = None
    if a.shard:                                # this process does every n-th image, starting at k
        k_, n_ = map(int, a.shard.split("/"))
        assert 0 <= k_ < n_, a.shard
        items, shard = items[k_::n_], {"k": k_, "n": n_}
    out = Path(a.out) / a.name / a.split
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(a, device)
    seconds = 0.0
    for k, (stem, img_p, gt_p) in enumerate(items):
        img = read_image(img_p)
        boxes = gt_boxes(read_gt(gt_p)) if model.uses_boxes else np.zeros((0, 4), np.float32)
        t0 = time.time()
        if mode == "tiled":                    # the timing includes tiling and merging
            prob = predict_tiled(model, img, boxes)
        elif len(boxes) or not model.uses_boxes:
            prob = model.predict(img, boxes)
        else:
            prob = np.zeros(img.shape[:2], np.float32)
        seconds += time.time() - t0
        cv2.imwrite(str(out / f"{stem}.png"), np.clip(np.round(prob * 255), 0, 255).astype(np.uint8))
        if (k + 1) % 200 == 0:
            print(f"  [{a.name}/{a.split}] {k + 1}/{len(items)}", flush=True)
    meta = {"name": a.name, "model": a.model, "split": a.split, "prompt": "box (GT components >= 50 px)"
            if model.uses_boxes else (f"text: {a.prompt!r}" if a.model == "sam3_text" else "none"),
            "weights": str(a.weights) if a.weights else None,
            "checkpoints": {str(p): sha256(p) for p in model.ckpts},
            "exclude_list": str(a.exclude_list) if a.exclude_list else None, "max": a.max,
            "map_type": model.map_type, "precision": model.precision, "preprocessing": model.preprocessing,
            "mode": mode, "tiling": ({"scale": TILE_SCALE, "tile": TILE, "stride": STRIDE, "pad": TILE_PAD,
                                      "min_box_side": TILE_MIN_BOX, "merge": "pixel-wise max",
                                      "resize": "INTER_AREA down, INTER_LINEAR back"} if mode == "tiled" else None),
            "seed": SEED, "manifest": full, "ms_per_image": 1000 * seconds / max(len(items), 1),
            **model.info(), "environment": environment(), "evaluator": evaluator()}
    if shard:
        meta["shard"] = {**shard, "stems": [x[0] for x in items], "seconds": seconds}
        (out / f"meta.shard{shard['k']}of{shard['n']}.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"[{a.name}/{a.split}] shard {shard['k']}/{shard['n']}: {len(items)} maps; run `merge` when all are done")
        return
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[{a.name}/{a.split}] {len(items)} maps, {meta['ms_per_image']:.0f} ms/image -> {out}", flush=True)


def check_split(crack500, pred_dir, meta):
    """Stop if a model's maps for one split are not exactly the expected, current images (see "Checks" above).

    Args:
        crack500: dataset root.
        pred_dir: folder of the maps and meta.json.
        meta: its parsed meta.json.

    Returns:
        str: "ok" or "legacy (no content hashes)" for maps made before content hashes were recorded.

    Raises:
        ValueError: wrong size, duplicate stems, a different or reordered image list, changed image or GT files,
            missing or stale maps.
    """
    split, m = meta["split"], meta["manifest"]
    stems = m["stems"]
    where = f"{pred_dir}"
    if len(set(stems)) != len(stems):
        raise ValueError(f"{where}: duplicate stems in meta.json")
    if m["n"] != len(stems):
        raise ValueError(f"{where}: manifest n {m['n']} != {len(stems)} stems")
    partial = meta.get("exclude_list") or meta.get("max")
    if not partial and split in EXPECTED_N and len(stems) != EXPECTED_N[split]:
        raise ValueError(f"{where}: {len(stems)} images, expected {EXPECTED_N[split]} for {split}")
    if not partial:
        items = split_items(crack500, split)
        now = manifest(items, files="files_sha256" in m)
        if now["stems"] != stems or now["sha256"] != m["sha256"]:
            raise ValueError(f"{where}: the image list differs from the dataset's ({now['n']} images now, "
                             f"{m['n']} in meta.json): maps are stale or from another dataset")
        if "files_sha256" in m and now["files_sha256"] != m["files_sha256"]:
            raise ValueError(f"{where}: image or GT files changed since the maps were made")
    maps = {p.stem for p in pred_dir.glob("*.png")}
    missing, stale = sorted(set(stems) - maps), sorted(maps - set(stems))
    if missing or stale:
        raise ValueError(f"{where}: {len(missing)} missing maps {missing[:3]}, {len(stale)} stale maps {stale[:3]}")
    return "ok" if "files_sha256" in m else "legacy (no content hashes)"


def run_settings(meta):
    """The inference settings of one split's meta.json that must equal those of its validation split.

    Checkpoints are compared by their SHA-256 values, not by path (paths change between sessions).
    """
    s = {k: v for k, v in meta.items() if k not in PER_SPLIT_KEYS}
    s["checkpoint_sha256"] = sorted(meta.get("checkpoints", {}).values())
    return s


def read_map(path, shape):
    """A saved score map, checked to be a single-channel uint8 image of the GT's size."""
    prob = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if prob is None or prob.dtype != np.uint8 or prob.ndim != 2 or prob.shape != shape:
        got = None if prob is None else (prob.dtype, prob.shape)
        raise ValueError(f"{path}: invalid map {got}, expected uint8 {shape}")
    return prob


def score_split(crack500, pred_dir, thresholds):
    """Per-image counts at each threshold in `thresholds` and the threshold sweep for one model/split."""
    meta = json.loads((pred_dir / "meta.json").read_text())
    split = meta["split"]
    gt_of = {st: g for st, _, g in split_items(crack500, split)}    # external sets live under OOD_ROOT
    rows = {t: [] for t in thresholds}
    sweep, stems = np.zeros((len(THRESHOLDS), 3), np.int64), meta["manifest"]["stems"]
    for stem in stems:
        gt = read_gt(gt_of[stem])
        prob = read_map(pred_dir / f"{stem}.png", gt.shape)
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
    old = {k: v for k, v in summary.items() if v.get("metric_version") != METRIC_VERSION}
    if old:                                   # never mix summaries of different metric definitions
        bad = out / "summary_incompatible.json"
        prev = json.loads(bad.read_text()) if bad.exists() else {}
        bad.write_text(json.dumps({**prev, **old}, indent=1) + "\n")
        summary = {k: v for k, v in summary.items() if k not in old}
        print(f"[score] moved {sorted(old)} (other metric version) to {bad}", flush=True)

    # 0. checks before any number is computed
    metas, status = {}, {}
    for name in names:
        for mp in sorted((out / name).glob("*/meta.json")):
            meta = json.loads(mp.read_text())
            metas[name, meta["split"]] = meta
            status[name, meta["split"]] = check_split(a.crack500, mp.parent, meta)
    for (name, s), meta in metas.items():
        v = metas.get((name, VAL_OF[s]))
        if v is not None and run_settings(meta) != run_settings(v):
            diff = {k for k in run_settings(meta).keys() | run_settings(v).keys()
                    if run_settings(meta).get(k) != run_settings(v).get(k)}
            raise ValueError(f"{name}: {s} and {VAL_OF[s]} were predicted with different settings: {sorted(diff)}")
    for s in {s for _, s in metas}:
        lists = {n: m["manifest"]["sha256"] for (n, s_), m in metas.items()
                 if s_ == s and not (m.get("exclude_list") or m.get("max"))}
        if len(set(lists.values())) > 1:
            raise ValueError(f"{s}: models were run on different image lists: {lists}")
    print("[score] checks passed: " + ", ".join(f"{n}/{s} {st}" for (n, s), st in sorted(status.items())), flush=True)

    for name in names:
        splits = sorted(p.parent.name for p in (out / name).glob("*/meta.json"))
        # 1. thresholds from the validation splits only
        tuned = {}
        for v in ("valcrop", "valdata"):
            if v in splits:
                _, _, sw = score_split(a.crack500, out / name / v, [])
                tuned[v], f1 = best_threshold(sw)
                print(f"[{name}] threshold chosen on {v}: {tuned[v]:.2f} (val F1 {f1:.3f})", flush=True)
        for v, t in (a.freeze or {}).items():     # thresholds fixed in advance replace the ones chosen above
            if tuned.get(v) is not None and abs(tuned[v] - t) > 1e-9:
                print(f"[{name}] {v}: using the frozen threshold {t:.2f} (the val optimum here is {tuned[v]:.2f})", flush=True)
            tuned[v] = t
        # 2. every split at 0.5 and at its own val-chosen threshold
        res = {"metric_version": METRIC_VERSION, "evaluator": evaluator(), "thresholds": tuned, "frozen": a.freeze or {},
               "splits": {}}
        for s in splits:
            ts = sorted({0.5, *([tuned[VAL_OF[s]]] if VAL_OF[s] in tuned else [])})
            meta, rows, _ = score_split(a.crack500, out / name / s, ts)
            entry = {"meta": {k: v for k, v in meta.items() if k != "manifest"},
                     "manifest": {k: v for k, v in meta["manifest"].items() if k != "stems"},
                     "checks": status[name, s]}
            box_model = str(meta.get("prompt", "")).startswith("box")
            for t in ts:
                tag = "fixed_0.5" if t == 0.5 else "val_tuned"
                entry[tag] = {"threshold": t, **summarize(rows[t]), "ci95": bootstrap_ci(rows[t], s)}
                if box_model:              # no prompt on a crack-free image: an empty map by construction
                    entry[tag]["fp_per_mpx_crack_free"] = float("nan")
                    entry[tag]["negative_control"] = "not autonomous: GT-box prompts, no prompt without GT"
                if s in PHOTO_SPLITS:
                    groups = sorted({subgroup_of(r["stem"]) for r in rows[t]})
                    entry[tag]["subgroups"] = {g: summarize([r for r in rows[t] if subgroup_of(r["stem"]) == g])
                                               for g in groups}
                if VAL_OF[s] in tuned and t == tuned[VAL_OF[s]] and t == 0.5:
                    entry["val_tuned"] = entry[tag]
                write_per_image_csv(out / name / s / f"per_image_thr{t:.2f}.csv", rows[t], s)
            res["splits"][s] = entry
        summary[name] = res
        summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print_table(summary, names)


def cmd_merge(a):
    """`merge`: join the shard metas of one model/split (predict --shard k/n) into meta.json after checking them."""
    d = Path(a.out) / a.name / a.split
    shards = [json.loads(p.read_text()) for p in sorted(d.glob("meta.shard*of*.json"))]
    if not shards:
        raise ValueError(f"{d}: no shard metas")
    n = shards[0]["shard"]["n"]
    if sorted(m["shard"]["k"] for m in shards) != list(range(n)) or any(m["shard"]["n"] != n for m in shards):
        raise ValueError(f"{d}: shards {[(m['shard']['k'], m['shard']['n']) for m in shards]}, need 0..{n - 1} of {n}")
    base = {k: v for k, v in run_settings(shards[0]).items() if k != "shard"}
    for m in shards[1:]:
        if {k: v for k, v in run_settings(m).items() if k != "shard"} != base or m["manifest"] != shards[0]["manifest"]:
            raise ValueError(f"{d}: shard {m['shard']['k']} was run with other settings or images")
    stems = shards[0]["manifest"]["stems"]
    done = [s for m in shards for s in m["shard"]["stems"]]
    if sorted(done) != sorted(stems) or len(done) != len(stems):
        raise ValueError(f"{d}: the shards cover {len(set(done))} of {len(stems)} images")
    meta = {k: v for k, v in shards[0].items() if k != "shard"}
    seconds = sum(m["shard"]["seconds"] for m in shards)
    meta["ms_per_image"] = 1000 * seconds / len(stems)          # GPU time per image, summed over the processes
    meta["shards"] = {"n": n, "gpus": sorted({m["environment"].get("gpu", "?") for m in shards})}
    (d / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[merge] {d}: {n} shards, {len(stems)} maps, {meta['ms_per_image']:.0f} ms/image")


def region_counts(pred, gt, mask):
    """tp, fp, fn of a binary prediction inside a region mask."""
    return np.array([(pred & gt & mask).sum(), (pred & ~gt & mask).sum(), (~pred & gt & mask).sum()], np.int64)


def f1_of(c):
    """Pooled F1 from (tp, fp, fn) counts; NaN when there is no positive pixel."""
    return ratio(2 * c[0], 2 * c[0] + c[1] + c[2])


def cmd_paired(a):
    """`paired`: direct versus tiled maps of the same photos, both at their own frozen thresholds.

    Per photo and threshold tag (val_tuned, fixed_0.5), the counts of both maps in four regions: the whole photo,
    the band within SEAM_BAND px of an inner tile edge, the rest ("interior"), and the band within EDGE_BAND px of
    the image border. Writes paired_<direct>_vs_<tiled>_<split>.json (pooled F1 per region, the F1 difference with a
    95% interval by resampling photos, the camera subgroups, ms per image) and a per-photo CSV.
    """
    out = Path(a.out)
    summary = json.loads((out / "summary.json").read_text())
    for split in a.split:
        metas = {n: json.loads((out / n / split / "meta.json").read_text()) for n in (a.direct, a.tiled)}
        if metas[a.direct]["manifest"]["sha256"] != metas[a.tiled]["manifest"]["sha256"]:
            raise ValueError(f"{split}: the direct and tiled maps are not of the same photos")
        regions = ("all", "seam", "interior", "edge")
        res = {"split": split, "direct": a.direct, "tiled": a.tiled,
               "ms_per_image": {n: m["ms_per_image"] for n, m in metas.items()}, "tags": {}}
        per_photo = []
        tags = {"val_tuned": {n: summary[n]["splits"][split]["val_tuned"]["threshold"] for n in metas},
                "fixed_0.5": {n: 0.5 for n in metas}}
        counts = {tag: {n: [] for n in metas} for tag in tags}
        stems = metas[a.direct]["manifest"]["stems"]
        for stem in stems:
            gt = read_gt(Path(a.crack500) / split / f"{stem}_mask.png")
            seam = seam_mask(gt.shape)
            masks = {"all": np.ones_like(gt), "seam": seam, "interior": ~seam, "edge": edge_mask(gt.shape)}
            maps = {n: read_map(out / n / split / f"{stem}.png", gt.shape) for n in metas}
            for tag, thr in tags.items():
                for n in metas:
                    pred = maps[n] >= round(thr[n] * 255)
                    c = np.stack([region_counts(pred, gt, masks[r]) for r in regions])
                    counts[tag][n].append(c)
                    if tag == "val_tuned":
                        per_photo.append({"stem": stem, "subgroup": subgroup_of(stem), "model": n,
                                          **{f"f1_{r}": f1_of(c[i]) for i, r in enumerate(regions)},
                                          **{f"{k}_all": int(c[0][j]) for j, k in enumerate(("tp", "fp", "fn"))}})
        rng = np.random.default_rng(SEED)
        pick = rng.integers(0, len(stems), (1000, len(stems)))
        for tag in tags:
            C = {n: np.stack(counts[tag][n]) for n in metas}          # photos x regions x 3
            e = {"thresholds": tags[tag]}
            for i, r in enumerate(regions):
                fd, ft = f1_of(C[a.direct][:, i].sum(0)), f1_of(C[a.tiled][:, i].sum(0))
                bd, bt = C[a.direct][pick, i].sum(1), C[a.tiled][pick, i].sum(1)      # 1000 x 3
                with np.errstate(invalid="ignore", divide="ignore"):
                    diff = (2 * bt[:, 0] / (2 * bt[:, 0] + bt[:, 1] + bt[:, 2])
                            - 2 * bd[:, 0] / (2 * bd[:, 0] + bd[:, 1] + bd[:, 2]))
                e[r] = {"f1_direct": fd, "f1_tiled": ft, "tiled_minus_direct": ft - fd,
                        "ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))],
                        "fp_direct": int(C[a.direct][:, i, 1].sum()), "fp_tiled": int(C[a.tiled][:, i, 1].sum())}
            e["subgroups"] = {}
            for g in sorted({subgroup_of(s_) for s_ in stems}):
                idx = [j for j, s_ in enumerate(stems) if subgroup_of(s_) == g]
                e["subgroups"][g] = {"images": len(idx), **{f"f1_{k}": f1_of(C[n][idx, 0].sum(0))
                                                            for k, n in (("direct", a.direct), ("tiled", a.tiled))}}
            res["tags"][tag] = e
        name = f"paired_{a.direct}_vs_{a.tiled}_{split}"
        (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_photo[0]))
            w.writeheader()
            w.writerows(per_photo)
        v = res["tags"]["val_tuned"]
        print(f"[paired] {split}: {a.direct} vs {a.tiled} at their val thresholds "
              f"({v['thresholds'][a.direct]:.2f} / {v['thresholds'][a.tiled]:.2f})")
        for r in regions:
            print(f"  {r:<9} F1 direct {v[r]['f1_direct']:.3f}  tiled {v[r]['f1_tiled']:.3f}  "
                  f"diff {v[r]['tiled_minus_direct']:+.3f} [{v[r]['ci95'][0]:+.3f}, {v[r]['ci95'][1]:+.3f}]")
        print(f"  ms/image direct {res['ms_per_image'][a.direct]:.0f}, tiled {res['ms_per_image'][a.tiled]:.0f}")



def read_per_image_csv(path):
    """Rows of a per_image_thr*.csv: stem, parent and the integer counts (CSV_COUNTS present in the file)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{"stem": r["stem"], "parent": r["parent"], **{k: int(r[k]) for k in CSV_COUNTS if k in r}} for r in rows]


def cmd_compare(a):
    """`compare`: two scored models on the same images, every pooled metric, paired 95% intervals over parent photos.

    Each model is read at its own threshold (--tag val_tuned: the one chosen on validation; fixed_0.5: 0.5) from
    summary.json and its per-image CSV. Stops if the two were not scored on the same ordered image list.
    """
    out = Path(a.out)
    summary = json.loads((out / "summary.json").read_text())
    res = {"a": a.a, "b": a.b, "tag": a.tag, "splits": {}}
    for split in a.split:
        rows, ent = {}, {}
        for n in (a.a, a.b):
            if n not in summary or split not in summary[n]["splits"]:
                raise ValueError(f"{n}/{split} is not in {out / 'summary.json'}: run score first")
            ent[n] = summary[n]["splits"][split]
            t = ent[n][a.tag]["threshold"]
            path = out / n / split / f"per_image_thr{t:.2f}.csv"
            if not path.exists():
                raise FileNotFoundError(f"{path} (score writes it)")
            rows[n] = read_per_image_csv(path)
        if ent[a.a]["manifest"]["sha256"] != ent[a.b]["manifest"]["sha256"]:
            raise ValueError(f"{split}: {a.a} and {a.b} were scored on different image lists")
        if [r["stem"] for r in rows[a.a]] != [r["stem"] for r in rows[a.b]]:
            raise ValueError(f"{split}: the per-image CSVs list different images")
        d = paired_metrics_ci(rows[a.a], rows[a.b], [r["parent"] for r in rows[a.a]], n_boot=a.n_boot)
        d["thresholds"] = {n: ent[n][a.tag]["threshold"] for n in (a.a, a.b)}
        res["splits"][split] = d
        print(f"[compare] {split}: {a.b} - {a.a} ({a.tag}; thresholds {d['thresholds'][a.b]:.2f} / {d['thresholds'][a.a]:.2f}; "
              f"{d['images']} images, {d['groups']} parent photos)")
        for m in POOLED:
            if m in d:
                e = d[m]
                print(f"  {m:<15} {e['b']:.3f} - {e['a']:.3f} = {e['diff']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]"
                      + (f"  ({e['nan_resamples']} undefined resamples)" if e["nan_resamples"] else ""))
    path = out / f"compare_{a.a}_vs_{a.b}_{a.tag}.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[compare] wrote {path}")


def cmd_dataset(a):
    """`dataset`: integrity of the Crack500 copy every run reads, written to dataset_manifest.json.

    Checks (any failure exits with status 1):
      - every split has its expected size (EXPECTED_N), every image has its mask, image and mask have the same size,
        masks are binary (only 0 and 255);
      - no image file appears twice (same SHA-256), within or across splits;
      - every val / test crop's parent is a val / test photo;
      - the labelled subsets (--subsets, e.g. train_photos10.txt train_photos25.txt) are train crops, are nested in the
        order given, and the held-out remainder of the largest one is reported.
    Warnings (reported and saved, not failures): parent photos shared between train, val and test crops. The official
    Crack500 split has 6 (5 train-test, 1 val-test); for 5 of them the train / val crops were cut from the photo rotated
    by 90 degrees (EXIF), so the same pixels appear rotated in two splits (results/integrity/crack500_split_overlap.json).
    The manifest has the SHA-256 of every image and mask, so a later copy can be compared file by file.
    """
    root, out = Path(a.crack500), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problems, warnings, man, by_hash = [], [], {"crack500": str(root), "splits": {}, "subsets": {}}, {}
    for split in CROP_SPLITS + PHOTO_SPLITS:
        items = split_items(root, split)
        if len(items) != EXPECTED_N[split]:
            problems.append(f"{split}: {len(items)} images, expected {EXPECTED_N[split]}")
        files = []
        for stem, img_p, gt_p in items:
            img = cv2.imread(str(img_p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            gt = cv2.imread(str(gt_p), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
            if img is None or gt is None:
                problems.append(f"{split}/{stem}: unreadable image or mask")
                continue
            if img.shape[:2] != gt.shape:
                problems.append(f"{split}/{stem}: image {img.shape[:2]} vs mask {gt.shape}")
            other = np.setdiff1d(np.unique(gt), [0, 255])
            if other.size:
                problems.append(f"{split}/{stem}: mask has values other than 0 / 255 ({other[:5].tolist()})")
            hi, hg = sha256(img_p), sha256(gt_p)
            by_hash.setdefault(hi, []).append(f"{split}/{stem}")
            files.append({"stem": stem, "image_sha256": hi, "mask_sha256": hg, "hw": list(gt.shape)})
        m = manifest(items)
        man["splits"][split] = {"n": len(items), "stems_sha256": m["sha256"],
                                "files_sha256": hashlib.sha256("\n".join(f"{f['stem']} {f['image_sha256']} {f['mask_sha256']}"
                                                                         for f in files).encode()).hexdigest(),
                                "parents": len({parent_of(f["stem"], split) for f in files}), "files": files}
    dups = {h: v for h, v in by_hash.items() if len(v) > 1}
    problems += [f"identical image files: {', '.join(v)}" for v in dups.values()]
    parents = {sp: {parent_of(f["stem"], sp) for f in man["splits"][sp]["files"]} for sp in CROP_SPLITS + PHOTO_SPLITS}
    for x, y in (("traincrop", "valcrop"), ("traincrop", "testcrop"), ("valcrop", "testcrop")):
        if shared := parents[x] & parents[y]:
            warnings.append(f"{x} and {y} share {len(shared)} parent photos: {sorted(shared)}")
    for crops, photos in PHOTO_OF.items():
        if missing := parents[crops] - parents[photos]:
            problems.append(f"{len(missing)} {crops} parents are not {photos} photos, e.g. {sorted(missing)[:3]}")
    train = {f["stem"] for f in man["splits"]["traincrop"]["files"]}
    prev = None
    for sub in a.subsets or []:
        st = read_stems(sub)
        if extra := st - train:
            problems.append(f"{sub}: {len(extra)} stems are not train crops, e.g. {sorted(extra)[:3]}")
        if prev is not None and not prev[1] <= st:
            problems.append(f"{sub} does not contain {prev[0]} ({len(prev[1] - st)} missing)")
        man["subsets"][Path(sub).name] = {"n": len(st), "parents": len({parent_of(x, "traincrop") for x in st}),
                                          "sha256": hashlib.sha256("\n".join(sorted(st)).encode()).hexdigest(),
                                          "held_out": len(train - st)}
        prev = (Path(sub).name, st)
    man["duplicates"], man["problems"], man["warnings"], man["ok"] = list(dups.values()), problems, warnings, not problems
    (out / "dataset_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    for sp, e in man["splits"].items():
        print(f"[dataset] {sp:<10} {e['n']:>5} images, {e['parents']:>4} parent photos, files {e['files_sha256'][:12]}")
    for n, e in man["subsets"].items():
        print(f"[dataset] subset {n}: {e['n']} crops from {e['parents']} photos, {e['held_out']} train crops held out")
    print(f"[dataset] {len(warnings)} warning(s)" + "".join(f"\n  - {x}" for x in warnings))
    print(f"[dataset] {len(problems)} problem(s)" + "".join(f"\n  - {x}" for x in problems[:30]))
    print(f"[dataset] wrote {out / 'dataset_manifest.json'}")
    if problems:
        sys.exit(1)

def cmd_context(a):
    """`context`: score the SAME crops with maps made on the crop and with maps made on the parent photo.

    Strategy "crop" reads the crop maps (--crop-maps DIR holding valcrop/ and testcrop/). Every --photo-maps
    LABEL=DIR (holding valdata/ and testdata/) gives a strategy whose crop map is the window of the photo map at
    crop_origin. The GT window of every crop must equal the crop's GT (geometry check), else the command stops.
    Each strategy gets its own threshold, chosen on valcrop; testcrop is descriptive. Differences against "crop" are
    paired on the same crops, with 95% intervals by resampling parent photos. Writes --report (JSON).
    """
    strategies = {"crop": Path(a.crop_maps), **{kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in a.photo_maps}}
    metas = {}
    for name, d in strategies.items():
        for split in ("valcrop", "testcrop"):
            sd = d / (split if name == "crop" else PHOTO_OF[split])
            metas[name, split] = json.loads((sd / "meta.json").read_text())
    keys = ("prompt", "hf_revision", "sam3_commit", "confidence_threshold")
    settings = {n: {k: metas[n, "valcrop"].get(k) for k in keys} for n in strategies}
    print("[context] settings per strategy:", json.dumps(settings))
    if len({json.dumps(v, sort_keys=True) for v in settings.values()}) > 1:
        raise ValueError(f"strategies were run with different model settings: {settings}")
    res = {"settings": settings, "splits": {}}
    rows, sweeps = {}, {}
    for split in ("valcrop", "testcrop"):
        items = split_items(a.crack500, split)
        cache = {}
        counts = {n: {t: [] for t in THRESHOLDS} for n in strategies}
        sw = {n: np.zeros((len(THRESHOLDS), 3), np.int64) for n in strategies}
        for stem, _, gt_p in items:
            gt = read_gt(gt_p)
            photo, x, y = crop_origin(stem)
            h, w = gt.shape
            for name, d in strategies.items():
                if name == "crop":
                    m = read_map(d / split / f"{stem}.png", gt.shape)
                else:
                    key = (name, photo)
                    if key not in cache:
                        if len(cache) > 8:         # crops come sorted by photo, so a small cache is enough
                            cache.clear()
                        pg = read_gt(Path(a.crack500) / PHOTO_OF[split] / f"{photo}_mask.png")
                        pm = read_map(d / PHOTO_OF[split] / f"{photo}.png", pg.shape)
                        cache[key] = (pm, pg)
                    pm, pg = cache[key]
                    if not np.array_equal(pg[y:y + h, x:x + w], gt):
                        raise ValueError(f"geometry: the GT of {stem} is not the window ({x}, {y}) of {photo}")
                    m = pm[y:y + h, x:x + w]
                sw[name] += sweep_counts(m, gt)
                for i, t in enumerate(THRESHOLDS):
                    p_ = m >= round(t * 255)
                    counts[name][t].append(((p_ & gt).sum(), (p_ & ~gt).sum(), (~p_ & gt).sum()))
        rows[split], sweeps[split] = counts, sw
    thr = {n: best_threshold(sweeps["valcrop"][n])[0] for n in strategies}
    for split in ("valcrop", "testcrop"):
        stems = [s_ for s_, _, _ in split_items(a.crack500, split)]
        parents = [crop_origin(s_)[0] for s_ in stems]
        e = {}
        for name in strategies:
            for tag, t in (("val_tuned", thr[name]), ("fixed_0.5", 0.5)):
                c = np.array(rows[split][name][t])
                tp, fp, fn = c.sum(0)
                e.setdefault(name, {})[tag] = {"threshold": t, "f1": ratio(2 * tp, 2 * tp + fp + fn),
                                                "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                                                "iou": ratio(tp, tp + fp + fn)}
            if name != "crop":
                e[name]["vs_crop"] = paired_diff_ci(np.array(rows[split]["crop"][thr["crop"]]),
                                                    np.array(rows[split][name][thr[name]]), parents)
        res["splits"][split] = e
        print(f"\n[context] {split} ({len(stems)} crops, {len(set(parents))} parent photos), threshold chosen on valcrop:")
        for name in strategies:
            v = e[name]["val_tuned"]
            line = f"  {name:<14} thr {v['threshold']:.2f}  P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}"
            if name != "crop":
                d_ = e[name]["vs_crop"]
                line += f"   vs crop {d_['diff']:+.3f} [{d_['ci95'][0]:+.3f}, {d_['ci95'][1]:+.3f}]"
            print(line)
    res["thresholds"] = thr
    Path(a.report).write_text(json.dumps(res, indent=1) + "\n")
    print(f"[context] -> {a.report}")


CSV_METRICS = ("precision", "recall", "dice", "iou", "cldice", "boundary_f", "thin_recall", "thin_precision")
CSV_COUNTS = ("gt_pixels", "tp", "fp", "fn", "skel_gt", "skel_gt_in_pred", "skel_pred", "skel_pred_in_gt",
              "bnd_gt", "bnd_gt_hit", "bnd_pred", "bnd_pred_hit", "thin_gt", "thin_hit", "thin_zone_pred", "thin_zone_tp")


def write_per_image_csv(path, rows, split):
    """One line per image: stem, parent photo, camera subgroup (photos), metrics and the topology / boundary counts."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "parent", "subgroup", "pred_pixels", *CSV_METRICS, *CSV_COUNTS])
        for r in rows:
            m = per_image_metrics(r)
            w.writerow([r["stem"], parent_of(r["stem"], split), subgroup_of(r["stem"]) if split in PHOTO_SPLITS else "",
                        r["tp"] + r["fp"], *(f"{m[k]:.4f}" for k in CSV_METRICS), *(r[k] for k in CSV_COUNTS)])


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
    """Panels image | GT | each model for --n images of --split.

    --rank thin (default): the images with the most thin GT pixels and branch points. --rank worst: the images where
    the first model of --models has the lowest Dice at its threshold (failure examples; images without GT are skipped).
    """
    out = Path(a.out)
    summary = json.loads((out / "summary.json").read_text())
    split = a.split
    items = [x for x in split_items(a.crack500, split)
             if all((out / m / split / f"{x[0]}.png").exists() for m in a.models)]

    def branchiness(gt):
        """Ranking score: skeleton branch points (weighted x 50) plus thin-crack pixels."""
        sk = skeleton(gt).astype(np.uint8)
        nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32)) - 1
        return int(((nb >= 3) & (sk > 0)).sum()) * 50 + int(thin_mask(gt).sum())
    if getattr(a, "rank", "thin") == "worst":
        first = a.models[0]
        t0 = round(summary[first]["thresholds"].get(VAL_OF[split], 0.5) * 255)

        def dice(x):
            gt = read_gt(x[2])
            pred = cv2.imread(str(out / first / split / f"{x[0]}.png"), cv2.IMREAD_GRAYSCALE) >= t0
            return 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
        ranked = sorted((x for x in items if read_gt(x[2]).any()), key=dice)[:a.n]
    else:
        ranked = sorted(items, key=lambda x: -branchiness(read_gt(x[2])))[:a.n]
    fig_dir = out / "examples"
    fig_dir.mkdir(exist_ok=True)
    for stem, img_p, gt_p in ranked:
        img, gt = read_image(img_p), read_gt(gt_p)
        tiles = [img, np.dstack([gt * 255] * 3).astype(np.uint8)]
        labels = ["image", "GT"]
        for name in a.models:
            p = cv2.imread(str(out / name / split / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if p is None:
                continue
            t = summary[name]["thresholds"].get(VAL_OF[split], 0.5)
            pred = p >= round(t * 255)
            vis = np.zeros_like(img)
            vis[pred & gt] = (255, 255, 255)        # true positive
            vis[pred & ~gt] = (255, 64, 64)         # false positive (red)
            vis[~pred & gt] = (64, 128, 255)        # missed (blue)
            tiles.append(vis)
            labels.append(name)
        if max(img.shape[:2]) > 800:              # full photos: shrink each tile to 640 px on the long side
            f = 640 / max(img.shape[:2])
            tiles = [cv2.resize(t_, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for t_ in tiles]
        for t_, l in zip(tiles, labels):
            cv2.putText(t_, l, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        tag = "" if getattr(a, "rank", "thin") == "thin" else f"worst_{a.models[0]}_"
        cv2.imwrite(str(fig_dir / f"{tag}{split}_{stem}.jpg"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    print(f"[examples] {len(ranked)} panels in {fig_dir} (white: hit, red: false positive, blue: missed)")


def main():
    """Parse the command line and run predict, score or examples."""
    global OOD_ROOT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True, help="output folder name, e.g. sam2_ft25")
    p.add_argument("--split", required=True, choices=CROP_SPLITS + PHOTO_SPLITS + OOD_SPLITS)
    p.add_argument("--weights", default=None)
    p.add_argument("--prompt", default="crack")
    p.add_argument("--exclude-list", default=None)
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--ckpt-dir", default="checkpoints")
    p.add_argument("--sam3-revision", default=None, help="pin the facebook/sam3 Hugging Face revision (commit hash)")
    p.add_argument("--mode", default="auto", choices=("auto", "direct", "tiled"),
                   help="photos: whole image or x0.8 512-px tiles; auto = tiled for yolo, direct for SAM (as before)")
    p.add_argument("--shard", default=None, help="k/n: do every n-th image from k (one process per GPU), then `merge`")
    mg, pr, cx = sub.add_parser("merge"), sub.add_parser("paired"), sub.add_parser("context")
    cx.add_argument("--crop-maps", required=True, help="model folder with valcrop/ and testcrop/ maps")
    cx.add_argument("--photo-maps", nargs="+", required=True, help="LABEL=model folder with valdata/ and testdata/ maps")
    cx.add_argument("--report", default="context_report.json")
    mg.add_argument("--name", required=True)
    mg.add_argument("--split", required=True, choices=CROP_SPLITS + PHOTO_SPLITS + OOD_SPLITS)
    pr.add_argument("--direct", required=True)
    pr.add_argument("--tiled", required=True)
    pr.add_argument("--split", nargs="+", default=["testdata"], choices=PHOTO_SPLITS)
    co, ds = sub.add_parser("compare"), sub.add_parser("dataset")
    co.add_argument("--a", required=True, help="reference model (summary.json name)")
    co.add_argument("--b", required=True, help="model compared with it: differences are b - a")
    co.add_argument("--split", nargs="+", default=["testcrop", "testdata"], choices=CROP_SPLITS + PHOTO_SPLITS + OOD_SPLITS)
    co.add_argument("--tag", default="val_tuned", choices=("val_tuned", "fixed_0.5"))
    co.add_argument("--n-boot", type=int, default=1000)
    ds.add_argument("--subsets", nargs="*", default=None, help="nested labelled-subset lists, smallest first")
    for q in (p, s := sub.add_parser("score"), e := sub.add_parser("examples"), mg, pr, cx, co, ds):
        q.add_argument("--crack500", default="data/datasets/crack500")
        q.add_argument("--out", default="runs/eval")
        q.add_argument("--ood-root", default=OOD_ROOT, help="folder of the external sets (cfd/, deepcrack/, gaps384/)")
    s.add_argument("--models", nargs="*", default=None)
    s.add_argument("--freeze", nargs="*", default=None, type=lambda kv: (kv.split("=")[0], float(kv.split("=")[1])),
                   help="fixed thresholds instead of choosing them on val, e.g. valcrop=0.20 valdata=0.40")
    e.add_argument("--models", nargs="+", required=True)
    e.add_argument("--n", type=int, default=8)
    e.add_argument("--rank", default="thin", choices=("thin", "worst"), help="worst: lowest Dice of the first model")
    e.add_argument("--split", default="valcrop", choices=CROP_SPLITS + PHOTO_SPLITS + OOD_SPLITS)
    a = ap.parse_args()
    OOD_ROOT = a.ood_root
    if getattr(a, "freeze", None) is not None:
        a.freeze = dict(a.freeze)
    {"predict": cmd_predict, "score": cmd_score, "examples": cmd_examples, "merge": cmd_merge,
     "paired": cmd_paired, "context": cmd_context, "compare": cmd_compare, "dataset": cmd_dataset}[a.cmd](a)


if __name__ == "__main__":
    main()
