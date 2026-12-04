#!/usr/bin/env python3
"""
Budgeted label distillation: build a Crack500 training set where only some crops keep their GT masks and the
rest get masks predicted from their boxes.

  labelled crops    (--labeled-list, e.g. train_photos25.txt)  -> GT label copied
  unlabelled crops  (everything else in train)                 -> boxes of the GT components (>= 50 px) only;
      --source sam      SAM 2.1 box prompts (zero-shot, or --weights from sam2_teacher_finetune.py finetune)
      --source student  a trained YOLO-seg student (--student best.pt), prediction kept inside the boxes
  --source maps         no boxes and no GT at all: the score maps of `crack_eval.py predict` (--maps DIR, e.g. SAM 3
      with the text prompt "crack") thresholded at --threshold (chosen on validation beforehand)

Conversion to YOLO polygons (all sources): connected components (8-connected) of the binary mask; components under
MIN_AREA (50 px) are dropped; each remaining contour is simplified (approxPolyDP, 0.2% of its length) and kept if it
has at least 3 points. A crop whose mask is empty, or whose components are all too small, gets an EMPTY label file and
stays in training as a background image: no crop is left out. label_manifest.csv lists, per predicted crop, the label
lines, mask pixels, components, dropped small components and the label file's SHA-256.

Val and test labels are always GT. The quality of the predicted masks against the hidden GT is saved in meta.json.

--kd-out DIR (SAM only) also caches what the KD losses need, for every train crop that has label lines:
  DIR/teacher_logits_ft/crack500_<stem>_logits.npy     K x 256 x 256 float16, one teacher map per label line
  DIR/teacher_features/crack500_<stem>_features.npz    image_embed, feat1 (float16), only with --features
Output: <out>/{images/{train,val,test} (links to the source images), labels/{train,val,test}, dataset.yaml, meta.json}

Usage:
  python scripts/make_pseudo_labels.py --source sam --weights runs/teacher_ft/sam2_crack_decoder.pt \\
      --labeled-list data/datasets/crack500_yolo/train_photos25.txt --out data/datasets/crack500_pseudo
  python scripts/make_pseudo_labels.py --source sam --out data/datasets/crack500_pseudo        # 0% masks, zero-shot
  python scripts/make_pseudo_labels.py --source maps --maps runs/eval/sam3_text_crack/traincrop --threshold 0.20 \
      --out data/datasets/crack500_pseudo                                                    # 0% masks, no boxes
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.convert_crack500 import MIN_AREA, binary_mask_to_yolo_instances
from scripts.sam2_teacher_finetune import (accumulate, decode, instances, jitter, load_predictor, new_acc, pairs,
                                           read_pair, read_stems, set_image, summarize)


def boxes_mask(boxes, shape):
    m = np.zeros(shape, bool)
    for x1, y1, x2, y2 in boxes.astype(int):
        m[y1:y2 + 1, x1:x2 + 1] = True
    return m


@torch.no_grad()
def sam_predict(predictor, img, boxes):
    """Union mask at full resolution and the per-box low-res logits (N x 256 x 256)."""
    set_image(predictor, img)
    low, full = decode(predictor, boxes)
    return (full[:, 0] > 0).any(0).cpu().numpy(), low[:, 0].float().cpu().numpy()


def sam_mask(predictor, img, boxes):
    return sam_predict(predictor, img, boxes)[0]


def teacher_maps(low, lines, size=256):
    """
    One teacher logit map per label line (K x size x size, float16), in label-file order, which is how the KD
    trainer pairs teacher maps with instances.

    low: N x size x size box-prompted logits spanning the whole image. Every map is their pixel-wise maximum,
    except that pixels inside another label's polygon are forced to background (-|logit|), so an instance is
    never taught the neighbouring crack as its own foreground.
    """
    union = low.max(0)
    regions = []
    for line in lines:
        pts = np.array(line.split()[1:], dtype=np.float32).reshape(-1, 2) * size
        r = np.zeros((size, size), np.uint8)
        cv2.fillPoly(r, [np.round(pts).astype(np.int32)], 1)
        regions.append(cv2.dilate(r, np.ones((3, 3), np.uint8)).astype(bool))
    maps = []
    for k, own in enumerate(regions):
        other = np.zeros_like(own)
        for j, r in enumerate(regions):
            if j != k:
                other |= r
        maps.append(np.where(other & ~own, -np.abs(union), union))
    return np.stack(maps).astype(np.float16)


def map_mask(maps_dir, stem, shape, threshold):
    """Binary mask of one crop from a saved uint8 score map (crack_eval.py predict): map >= round(threshold * 255)."""
    m = cv2.imread(str(Path(maps_dir) / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    if m is None or m.dtype != np.uint8 or m.shape != tuple(shape):
        raise ValueError(f"{maps_dir}/{stem}.png: missing or invalid map ({None if m is None else (m.dtype, m.shape)})")
    return m >= round(threshold * 255)


def mask_stats(pred):
    """Mask pixels, connected components (8-connected, as in the polygon conversion) and those under MIN_AREA."""
    _, _, st, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    return {"pred_pixels": int(pred.sum()), "components": int(len(areas)), "small_components": int((areas < MIN_AREA).sum())}


def student_mask(model, img_path, boxes, shape, imgsz=512, conf=0.25):
    res = model.predict(str(img_path), imgsz=imgsz, conf=conf, retina_masks=True, verbose=False)[0]
    if res.masks is None:
        return np.zeros(shape, bool)
    return res.masks.data.bool().any(0).cpu().numpy() & boxes_mask(boxes, shape)


def build(crack500, yolo, out, source="sam", ckpt="checkpoints/sam2_hiera_large.pt", weights=None, student=None,
          labeled_list=None, box_jitter=0.0, max_images=None, kd_out=None, features=False, maps=None, threshold=None):
    crack500, yolo, out = Path(crack500), Path(yolo).resolve(), Path(out)
    labeled = read_stems(labeled_list) if labeled_list else set()
    if out.exists():
        shutil.rmtree(out)
    for s in ("val", "test"):
        shutil.copytree(yolo / "labels" / s, out / "labels" / s, ignore=shutil.ignore_patterns("*.cache"))
    (out / "labels" / "train").mkdir(parents=True)
    # One link per image inside real folders: Ultralytics resolves a linked images/ folder back to the source
    # dataset and would then read the source (GT) labels instead of the ones written here
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        for img in (yolo / "images" / s).iterdir():
            os.symlink(img, out / "images" / s / img.name)

    assert not kd_out or source == "sam", "--kd-out caches SAM outputs: use --source sam"
    logits_dir = feats_dir = None
    if kd_out:
        logits_dir = Path(kd_out) / "teacher_logits_ft"
        feats_dir = Path(kd_out) / "teacher_features"
        for d in (logits_dir, feats_dir):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
    n_logits = 0
    if source == "maps":
        assert maps and threshold is not None, "--source maps needs --maps and --threshold"
        assert not box_jitter, "--box-jitter has no meaning without boxes"
    elif source == "sam":
        predictor = load_predictor(ckpt, weights)
    else:
        from ultralytics import YOLO
        model = YOLO(str(student))
    acc, n_gt, n_pseudo, n_empty = new_acc(), 0, 0, 0
    manifest_rows = []
    np.random.seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        todo = pairs(crack500 / "traincrop")
        for img_path, mask_path in todo:
            dst = out / "labels" / "train" / f"{img_path.stem}.txt"
            is_gt = img_path.stem in labeled
            if is_gt:
                shutil.copy2(yolo / "labels" / "train" / dst.name, dst)
                n_gt += 1
                if not kd_out:
                    continue
            elif max_images and n_pseudo >= max_images:   # smoke tests: the remaining crops get no label file
                continue
            img, gt = read_pair(img_path, mask_path)
            pred, low = np.zeros(gt.shape, bool), None
            # maps: the prediction never sees the GT (it is read below only to measure label quality)
            boxes = np.zeros((0, 4)) if source == "maps" else instances(gt)[1]
            if source == "maps":
                pred = map_mask(maps, img_path.stem, gt.shape, threshold)
            elif len(boxes):
                if box_jitter and not is_gt:
                    boxes = jitter(boxes, *gt.shape, frac=box_jitter)
                if source == "sam":
                    pred, low = sam_predict(predictor, img, boxes)
                else:
                    pred = student_mask(model, img_path, boxes, gt.shape)
            if is_gt:
                lines = dst.read_text().splitlines()
            else:
                accumulate(acc, pred, gt)
                png = Path(tmp) / "m.png"
                cv2.imwrite(str(png), pred.astype(np.uint8) * 255)
                lines = binary_mask_to_yolo_instances(str(png), gt.shape[1], gt.shape[0])
                dst.write_text("".join(f"{l}\n" for l in lines))
                manifest_rows.append({"stem": img_path.stem, "label_lines": len(lines), **mask_stats(pred),
                                      "label_sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
                n_pseudo += 1
                n_empty += not lines
                if n_pseudo % 200 == 0:
                    print(f"  {n_pseudo} pseudo-labelled", flush=True)
            lines = [l for l in lines if l.strip()]
            if kd_out and low is not None and lines:
                np.save(logits_dir / f"crack500_{img_path.stem}_logits.npy", teacher_maps(low, lines))
                n_logits += 1
                if features:
                    f = predictor._features
                    np.savez(feats_dir / f"crack500_{img_path.stem}_features.npz",
                             image_embed=f["image_embed"][0].half().cpu().numpy(),
                             feat1=f["high_res_feats"][1][0].half().cpu().numpy())
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n\n"
                                      "nc: 1\nnames:\n  0: crack\n")
    if manifest_rows:
        with open(out / "label_manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
            w.writeheader()
            w.writerows(manifest_rows)
    tot = lambda k: sum(r[k] for r in manifest_rows)
    stats = {"instances": tot("label_lines"), "instances_per_crop": tot("label_lines") / max(n_pseudo, 1),
             "components": tot("components"), "small_components_dropped": tot("small_components"),
             "mask_pixels": tot("pred_pixels"),
             "crops_with_mask_but_empty_label": sum(1 for r in manifest_rows if r["pred_pixels"] and not r["label_lines"]),
             "label_files_sha256": hashlib.sha256("".join(r["stem"] + r["label_sha256"] for r in manifest_rows).encode()).hexdigest()}
    maps_meta = None
    if source == "maps" and (Path(maps) / "meta.json").exists():
        mm = json.loads((Path(maps) / "meta.json").read_text())
        maps_meta = {k: mm.get(k) for k in ("name", "model", "prompt", "hf_revision", "sam3_commit", "confidence_threshold",
                                            "checkpoints", "autocast", "mode")}
        maps_meta["manifest_sha256"] = mm.get("manifest", {}).get("sha256")
    meta = {"source": source, "weights": str(weights or student or ("maps" if source == "maps" else "zero-shot")),
            "box_jitter": box_jitter, "maps": str(maps) if maps else None, "threshold": threshold, "maps_meta": maps_meta,
            "gt_crops": n_gt, "pseudo_crops": n_pseudo, "pseudo_empty": n_empty, "kd_logit_files": n_logits,
            "label_stats": stats, "pseudo_quality_vs_hidden_gt": summarize(acc) if n_pseudo else None}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["sam", "student", "maps"], default="sam")
    ap.add_argument("--maps", default=None, help="--source maps: folder of crack_eval.py score maps for traincrop")
    ap.add_argument("--threshold", type=float, default=None, help="--source maps: binarisation threshold (from val)")
    ap.add_argument("--crack500", default="data/datasets/crack500")
    ap.add_argument("--yolo", default="data/datasets/crack500_yolo")
    ap.add_argument("--out", default="data/datasets/crack500_pseudo")
    ap.add_argument("--ckpt", default="checkpoints/sam2_hiera_large.pt")
    ap.add_argument("--weights", default=None, help="fine-tuned SAM decoder; omit for zero-shot")
    ap.add_argument("--student", default=None, help="YOLO-seg best.pt (for --source student)")
    ap.add_argument("--labeled-list", default=None, help="crops that keep GT masks; omit for 0%% masks")
    ap.add_argument("--box-jitter", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=None, help="limit pseudo-labelled crops (smoke tests)")
    ap.add_argument("--kd-out", default=None, help="also cache teacher logits (and features) for the KD losses here")
    ap.add_argument("--features", action="store_true", help="with --kd-out: cache SAM encoder features too")
    a = ap.parse_args()
    print(json.dumps(build(a.crack500, a.yolo, a.out, a.source, a.ckpt, a.weights, a.student, a.labeled_list,
                           a.box_jitter, a.max, a.kd_out, a.features, a.maps, a.threshold), indent=2))


if __name__ == "__main__":
    main()
