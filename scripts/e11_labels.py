#!/usr/bin/env python3
"""
E11b: SAM 3 text pseudo-labels, with label generation and the GT audit as separate steps (Trello: Experiment 11).

  generate  score maps (crack_eval.py predict, SAM 3 text "crack") -> YOLO polygon labels. Reads only the image list
            and the maps; it takes no GT path and opens no mask file. Options: --min-area (drop connected components
            smaller than this, 0 keeps all) and --empty keep|drop (a crop whose label is empty stays as a background
            image, or is left out of training). Writes labels/*.txt, generate_manifest.csv and generate_meta.json.
  audit     the labels written by `generate` against the GT, AFTER generation: the polygons are rasterised exactly as
            the trainer will see them and scored with crack_eval's metrics. On the train crops this is reported only;
            on the val crops it is the selection criterion of `study`.
  study     val crops only: generate + audit for several --min-area values. Rule fixed in advance: keep E11's 50 px
            unless another value beats it by >= MARGIN (0.005) val label F1, then take the best. Pixel F1 barely moves
            with the filter, so without the margin the choice would follow noise. Train labels never take part.
  dataset   a YOLO dataset from generated train labels: images/train links (dropped crops are not linked), val/test
            GT labels copied from the converted Crack500, dataset.yaml.

Polygons: connected components (8-connected) of map >= threshold, components under --min-area dropped, each contour
simplified (approxPolyDP, 0.2% of its length), as scripts/convert_crack500.py. With --min-area 50 and --empty keep the
labels are those of E11 (make_pseudo_labels.py --source maps).

Usage
  python scripts/e11_labels.py generate --maps runs/eval/sam3_text_crack/traincrop --images data/datasets/crack500/traincrop \
      --threshold 0.20 --min-area 50 --empty keep --out runs/labels/min50_keep
  python scripts/e11_labels.py audit --labels runs/labels/min50_keep --gt data/datasets/crack500/traincrop
  python scripts/e11_labels.py study --maps runs/eval/sam3_text_crack/valcrop --images data/datasets/crack500/valcrop \
      --threshold 0.20 --min-areas 0 25 50 100 200 --out runs/labels/study
  python scripts/e11_labels.py dataset --labels runs/labels/min50_keep --yolo data/datasets/crack500_yolo --out data/datasets/e11_min50_keep
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.convert_crack500 import mask_array_to_yolo_instances
from scripts.crack_eval import gt_aux_of, image_counts, summarize


def image_stems(images):
    """Stems of the crop images (*.jpg) in a folder, sorted. Only file names are read."""
    return sorted(p.stem for p in Path(images).glob("*.jpg"))


def read_map(maps, stem):
    """uint8 score map of one crop (crack_eval.py predict)."""
    m = cv2.imread(str(Path(maps) / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    if m is None or m.dtype != np.uint8 or m.ndim != 2:
        raise ValueError(f"{maps}/{stem}.png: missing or invalid map")
    return m


def generate(maps, images, threshold, min_area, empty, out):
    """Labels from maps only (no GT). Returns the meta dict; see the module docstring."""
    assert empty in ("keep", "drop"), empty
    out = Path(out)
    lab = out / "labels"
    shutil.rmtree(out, ignore_errors=True)
    lab.mkdir(parents=True)
    rows = []
    cut = round(threshold * 255)
    for stem in image_stems(images):
        m = read_map(maps, stem)
        mask = m >= cut
        h, w = m.shape
        _, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        areas = st[1:, cv2.CC_STAT_AREA]
        lines = mask_array_to_yolo_instances(mask, w, h, min_area)
        text = "".join(f"{l}\n" for l in lines)
        used = bool(lines) or empty == "keep"
        if used:
            (lab / f"{stem}.txt").write_text(text)
        rows.append({"stem": stem, "h": h, "w": w, "used": int(used), "label_lines": len(lines),
                     "mask_pixels": int(mask.sum()), "components": int(len(areas)),
                     "dropped_components": int((areas < min_area).sum()),
                     "label_sha256": hashlib.sha256(text.encode()).hexdigest()})
    with open(out / "generate_manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    used = [r for r in rows if r["used"]]
    meta = {"maps": str(maps), "threshold": threshold, "min_area": min_area, "empty": empty, "crops": len(rows),
            "used": len(used), "dropped_crops": len(rows) - len(used),
            "empty_labels": sum(1 for r in rows if not r["label_lines"]),
            "instances": sum(r["label_lines"] for r in rows), "components": sum(r["components"] for r in rows),
            "dropped_components": sum(r["dropped_components"] for r in rows),
            "labels_sha256": hashlib.sha256("".join(r["stem"] + r["label_sha256"] for r in used).encode()).hexdigest(),
            "gt_read": False}
    mm = Path(maps) / "meta.json"
    if mm.exists():
        j = json.loads(mm.read_text())
        meta["maps_meta"] = {k: j.get(k) for k in ("model", "prompt", "hf_revision", "sam3_commit", "confidence_threshold")}
    (out / "generate_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def rasterize(lines, h, w):
    """The training mask of one crop: every polygon filled (what YOLO trains on)."""
    m = np.zeros((h, w), np.uint8)
    for line in lines:
        pts = np.array(line.split()[1:], dtype=np.float64).reshape(-1, 2) * [w, h]
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def audit(labels, gt):
    """Generated labels against the GT (after generation). Dropped crops count as empty predictions."""
    labels, gt = Path(labels), Path(gt)
    with open(labels / "generate_manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    counts, per = [], []
    for r in rows:
        g = cv2.imread(str(gt / f"{r['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(gt / f"{r['stem']}.png")
        g = g > 127
        if g.shape != (int(r["h"]), int(r["w"])):
            raise ValueError(f"{r['stem']}: GT {g.shape} vs map {(r['h'], r['w'])}")
        p = labels / "labels" / f"{r['stem']}.txt"
        pred = rasterize(p.read_text().splitlines() if p.exists() else [], *g.shape)
        c = image_counts(pred, g, gt_aux_of(g))
        counts.append({"stem": r["stem"], **c})
        per.append({"stem": r["stem"], "used": int(r["used"]), "label_lines": int(r["label_lines"]),
                    "gt_pixels": c["gt_pixels"], "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]})
    s = summarize(counts)
    empty_gt = sum(x["gt_pixels"] for x in per if not x["label_lines"])
    res = {"crops": len(per), **{k: s[k] for k in ("precision", "recall", "f1", "iou", "mean_dice", "cldice", "thin_recall",
                                                    "thin_precision")},
           "empty_label_crops": sum(1 for x in per if not x["label_lines"]),
           "empty_label_crops_with_gt": sum(1 for x in per if not x["label_lines"] and x["gt_pixels"]),
           "gt_pixels_in_empty_label_crops": empty_gt / max(sum(x["gt_pixels"] for x in per), 1)}
    (labels / "audit.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(labels / "audit_per_crop.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per[0]))
        wr.writeheader()
        wr.writerows(per)
    return res


DEFAULT_MIN_AREA, MARGIN = 50, 0.005


def study(maps, images, threshold, min_areas, out, default=DEFAULT_MIN_AREA, margin=MARGIN):
    """Val crops: label F1 for each --min-area; returns {"rows": [...], "chosen": min_area} (rule in the docstring)."""
    out = Path(out)
    rows = []
    for a in min_areas:
        d = out / f"min{a}"
        meta = generate(maps, images, threshold, a, "keep", d)
        r = audit(d, images)
        rows.append({"min_area": a, "instances": meta["instances"], "dropped_components": meta["dropped_components"], **r})
    f1 = {r["min_area"]: r["f1"] for r in rows}
    best = max(f1, key=lambda a: (f1[a], -a))
    chosen = best if default not in f1 or f1[best] - f1[default] >= margin else default
    res = {"threshold": threshold, "rule": f"keep {default} px unless another value gains >= {margin} val label F1",
           "rows": rows, "chosen": chosen}
    (out / "study.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def dataset(labels, yolo, out):
    """YOLO dataset: generated train labels (dropped crops left out), GT val / test labels."""
    labels, yolo, out = Path(labels), Path(yolo).resolve(), Path(out)
    shutil.rmtree(out, ignore_errors=True)
    for s in ("val", "test"):
        shutil.copytree(yolo / "labels" / s, out / "labels" / s, ignore=shutil.ignore_patterns("*.cache"))
    (out / "labels" / "train").mkdir(parents=True)
    # one link per image in real folders (Ultralytics resolves a linked images/ folder back to the source labels)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
    used = {p.stem for p in (labels / "labels").glob("*.txt")}
    n = 0
    for img in sorted((yolo / "images" / "train").iterdir()):
        if img.stem in used:
            os.symlink(img, out / "images" / "train" / img.name)
            shutil.copy2(labels / "labels" / f"{img.stem}.txt", out / "labels" / "train" / f"{img.stem}.txt")
            n += 1
    for s in ("val", "test"):
        for img in (yolo / "images" / s).iterdir():
            os.symlink(img, out / "images" / s / img.name)
    if n != len(used):
        raise ValueError(f"{len(used)} labels but {n} matching train images in {yolo}")
    (out / "dataset.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n\n"
                                      "nc: 1\nnames:\n  0: crack\n")
    return {"train_images": n, "yaml": str(out / "dataset.yaml")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g, a, s, d = (sub.add_parser(x) for x in ("generate", "audit", "study", "dataset"))
    for q in (g, s):
        q.add_argument("--maps", required=True)
        q.add_argument("--images", required=True)
        q.add_argument("--threshold", type=float, required=True)
        q.add_argument("--out", required=True)
    g.add_argument("--min-area", type=int, default=50)
    g.add_argument("--empty", choices=("keep", "drop"), default="keep")
    s.add_argument("--min-areas", type=int, nargs="+", default=[0, 25, 50, 100, 200])
    a.add_argument("--labels", required=True)
    a.add_argument("--gt", required=True, help="folder with the GT <stem>.png masks")
    d.add_argument("--labels", required=True)
    d.add_argument("--yolo", default="data/datasets/crack500_yolo")
    d.add_argument("--out", required=True)
    x = ap.parse_args()
    if x.cmd == "generate":
        r = generate(x.maps, x.images, x.threshold, x.min_area, x.empty, x.out)
    elif x.cmd == "audit":
        r = audit(x.labels, x.gt)
    elif x.cmd == "study":
        r = study(x.maps, x.images, x.threshold, x.min_areas, x.out)
    else:
        r = dataset(x.labels, x.yolo, x.out)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
