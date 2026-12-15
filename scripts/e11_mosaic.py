#!/usr/bin/env python3
"""
E11c: SAM 3 text labels with context, from photo mosaics stitched back together out of the Crack500 crops.

The official Crack500 release has no full train photos (its train.txt lists the 1896 crops only). Every crop name ends
in _<x>_<y>, its 1-based top-left corner in the original photo, and all crops of one photo share one size. Checked on the
50 val photos: each crop placed at (x-1, y-1) matches the photo it came from, up to JPEG noise, once the photo's stored
rotation is undone. So each photo can be rebuilt in part from its crops (median 7 of 16 grid cells for the train photos).
SAM 3 then sees the neighbouring crops, the context that labelling each crop alone lacks (E11a: +0.06 label F1 when
predicting on the full photo and cutting the crop out).

  build    crops (*.jpg only, no masks) -> one mosaic per photo: the bounding box of its crops, crops pasted at their
           offsets, uncovered cells filled with the mean colour of the photo's crops. Writes <photo>.png + layout.json.
  predict  SAM 3 text maps of the mosaics (run in the SAM 3 environment; --shard k/n for one process per GPU).
  cut      the mosaic maps cut back into one map per crop (<stem>.png, uint8, the crop's size), ready for
           e11_labels.py generate; checks that every crop of the layout gets exactly one map.
  compare  val check: two folders of crop maps at one fixed threshold against the GT, every pooled metric and the paired
           difference b - a with a 95% interval over parent photos (crack_eval's counts and bootstrap).
  labels   train audit: two generated label sets against the GT, paired the same way (reported only).

No step chooses anything with the GT: the threshold (0.20) and the label settings are fixed before the run.

Usage
  python scripts/e11_mosaic.py build --crops data/datasets/crack500/traincrop --out runs/mosaic/traincrop
  CUDA_VISIBLE_DEVICES=0 python scripts/e11_mosaic.py predict --mosaics runs/mosaic/traincrop \
      --out runs/mosaic_maps/traincrop --sam3-revision <rev> --shard 0/2
  python scripts/e11_mosaic.py cut --mosaics runs/mosaic/traincrop --maps runs/mosaic_maps/traincrop \
      --out runs/eval/sam3_text_mosaic/traincrop
  python scripts/e11_mosaic.py compare --a runs/eval/sam3_text_crack/valcrop --b runs/eval/sam3_text_mosaic/valcrop \
      --gt data/datasets/crack500/valcrop --threshold 0.20 --out runs/mosaic_val_check.json
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.crack_eval import gt_aux_of, image_counts, paired_metrics_ci, parent_of, summarize

METRICS = ("f1", "precision", "recall", "iou", "cldice", "boundary_f", "thin_recall", "thin_precision")


def crop_offset(stem):
    """(photo, x, y) of a crop stem <photo>_<x>_<y>; x, y are the 1-based top-left corner in the photo."""
    parts = stem.split("_")
    if len(parts) < 4 or not (parts[-1].isdigit() and parts[-2].isdigit()):
        raise ValueError(f"{stem}: not a Crack500 crop name <photo>_<x>_<y>")
    return "_".join(parts[:-2]), int(parts[-2]), int(parts[-1])


def build(crops, out):
    """One mosaic per photo from its crops (images only). Returns the layout dict also written to layout.json."""
    crops, out = Path(crops), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for p in sorted(crops.glob("*.jpg")):
        photo, x, y = crop_offset(p.stem)
        groups[photo].append((p, x - 1, y - 1))
    layout = {}
    for photo, items in sorted(groups.items()):
        imgs = [(p.stem, cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), x, y) for p, x, y in items]
        shapes = {im.shape for _, im, _, _ in imgs}
        if len(shapes) != 1:
            raise ValueError(f"{photo}: crops of different sizes {shapes}")
        h, w = imgs[0][1].shape[:2]
        x0, y0 = min(x for *_, x, _ in imgs), min(y for *_, y in imgs)
        W, H = max(x for *_, x, _ in imgs) + w - x0, max(y for *_, y in imgs) + h - y0
        fill = np.mean([im.reshape(-1, 3).mean(0) for _, im, _, _ in imgs], axis=0)
        canvas = np.empty((H, W, 3), np.uint8)
        canvas[:] = np.round(fill).astype(np.uint8)
        covered = np.zeros((H, W), bool)
        for stem, im, x, y in imgs:
            if covered[y - y0:y - y0 + h, x - x0:x - x0 + w].any():
                raise ValueError(f"{stem}: overlaps another crop of {photo}")
            canvas[y - y0:y - y0 + h, x - x0:x - x0 + w] = im
            covered[y - y0:y - y0 + h, x - x0:x - x0 + w] = True
        cv2.imwrite(str(out / f"{photo}.png"), canvas)
        layout[photo] = {"size": [W, H], "origin": [x0, y0], "crop_size": [w, h], "coverage": float(covered.mean()),
                         "crops": [{"stem": s, "x": x - x0, "y": y - y0} for s, _, x, y in imgs]}
    meta = {"crops_dir": str(crops), "photos": len(layout), "crops": sum(len(v["crops"]) for v in layout.values()),
            "fill": "mean colour of the photo's crops", "gt_read": False, "layout": layout}
    (out / "layout.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def predict(mosaics, out, revision, prompt="crack", shard=None):
    """SAM 3 text maps (uint8) of the mosaics, one process per GPU via shard "k/n"; writes meta.shard<k>of<n>.json."""
    import torch
    from types import SimpleNamespace
    from scripts.crack_eval import SEED, build_model, environment, read_image
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    mosaics, out = Path(mosaics), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    photos = sorted(json.loads((mosaics / "layout.json").read_text())["layout"])
    k, n = map(int, (shard or "0/1").split("/"))
    mine = photos[k::n]
    model = build_model(SimpleNamespace(model="sam3_text", prompt=prompt, sam3_revision=revision, weights=None,
                                        ckpt_dir="checkpoints"), "cuda" if torch.cuda.is_available() else "cpu")
    t = 0.0
    for photo in mine:
        img = read_image(mosaics / f"{photo}.png")
        t0 = time.time()
        prob = model.predict(img, np.zeros((0, 4), np.float32))
        t += time.time() - t0
        cv2.imwrite(str(out / f"{photo}.png"), np.clip(np.round(prob * 255), 0, 255).astype(np.uint8))
    meta = {"model": "sam3_text", "prompt": prompt, "photos": mine, "shard": f"{k}/{n}", "seconds": t,
            "ms_per_mosaic": 1000 * t / max(len(mine), 1), "map_type": model.map_type,
            "preprocessing": model.preprocessing, **model.info(), "environment": environment()}
    (out / f"meta.shard{k}of{n}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[mosaic predict] shard {k}/{n}: {len(mine)} mosaics, {meta['ms_per_mosaic']:.0f} ms each", flush=True)
    return meta


def cut(mosaics, maps, out):
    """Crop maps from the mosaic maps; meta.json records the SAM 3 settings (as crack_eval's) and the layout hash."""
    mosaics, maps, out = Path(mosaics), Path(maps), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lay_text = (mosaics / "layout.json").read_text()
    layout = json.loads(lay_text)["layout"]
    shards = [json.loads(p.read_text()) for p in sorted(maps.glob("meta.shard*.json"))]
    done = [ph for s in shards for ph in s["photos"]]
    if sorted(done) != sorted(layout) or len(done) != len(set(done)):
        raise ValueError(f"{maps}: shards cover {len(set(done))} of {len(layout)} mosaics (or repeat one)")
    n = 0
    for photo, L in layout.items():
        m = cv2.imread(str(maps / f"{photo}.png"), cv2.IMREAD_UNCHANGED)
        W, H = L["size"]
        if m is None or m.dtype != np.uint8 or m.shape != (H, W):
            raise ValueError(f"{maps}/{photo}.png: missing or not a uint8 {H}x{W} map")
        w, h = L["crop_size"]
        for c in L["crops"]:
            cv2.imwrite(str(out / f"{c['stem']}.png"), m[c["y"]:c["y"] + h, c["x"]:c["x"] + w])
            n += 1
    keep = ("model", "prompt", "hf_revision", "sam3_commit", "confidence_threshold", "map_type", "preprocessing")
    meta = {**{k: shards[0].get(k) for k in keep}, "source": "mosaic", "mosaics": len(layout), "crops": n,
            "layout_sha256": hashlib.sha256(lay_text.encode()).hexdigest(),
            "ms_per_mosaic": sum(s["seconds"] for s in shards) * 1000 / len(layout)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def _rows(pred_of, stems, gt):
    """Per-crop counts (crack_eval.image_counts) of a prediction function against the GT masks in folder gt."""
    rows = []
    for s in stems:
        g = cv2.imread(str(Path(gt) / f"{s}.png"), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(Path(gt) / f"{s}.png")
        g = g > 127
        p = pred_of(s, g.shape)
        rows.append({"stem": s, "parent": parent_of(s, "traincrop"), **image_counts(p, g, gt_aux_of(g))})
    return rows


def _paired(ra, rb, out, extra):
    sa, sb = summarize(ra), summarize(rb)
    d = paired_metrics_ci(ra, rb, [r["parent"] for r in ra])
    res = {**extra, "crops": len(ra), "parents": d["groups"], "a": {k: sa[k] for k in METRICS},
           "b": {k: sb[k] for k in METRICS}, "paired_b_minus_a": {k: d[k] for k in METRICS if k in d}}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def compare(a, b, gt, threshold, out=None):
    """Crop maps a and b at one fixed threshold against the GT: pooled metrics of each, paired b - a over photos."""
    a, b = Path(a), Path(b)
    stems = sorted(p.stem for p in Path(gt).glob("*.jpg"))
    cut_ = round(threshold * 255)

    def reader(d):
        def f(s, shape):
            m = cv2.imread(str(d / f"{s}.png"), cv2.IMREAD_UNCHANGED)
            if m is None or m.shape != shape:
                raise ValueError(f"{d}/{s}.png: missing or wrong size")
            return m >= cut_
        return f
    return _paired(_rows(reader(a), stems, gt), _rows(reader(b), stems, gt), out,
                   {"a_maps": str(a), "b_maps": str(b), "threshold": threshold})


def labels(a, b, gt, out=None):
    """Two label sets of e11_labels.py generate against the GT, rasterised as the trainer sees them; paired b - a."""
    from scripts.e11_labels import rasterize
    a, b = Path(a), Path(b)
    with open(a / "generate_manifest.csv", newline="") as f:
        stems = [r["stem"] for r in csv.DictReader(f)]

    def reader(d):
        def f(s, shape):
            p = d / "labels" / f"{s}.txt"
            return rasterize(p.read_text().splitlines() if p.exists() else [], *shape)
        return f
    return _paired(_rows(reader(a), stems, gt), _rows(reader(b), stems, gt), out, {"a_labels": str(a), "b_labels": str(b)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--crops", required=True)
    b.add_argument("--out", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--mosaics", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sam3-revision", required=True)
    p.add_argument("--prompt", default="crack")
    p.add_argument("--shard", default=None)
    c = sub.add_parser("cut")
    c.add_argument("--mosaics", required=True)
    c.add_argument("--maps", required=True)
    c.add_argument("--out", required=True)
    co = sub.add_parser("compare")
    co.add_argument("--a", required=True)
    co.add_argument("--b", required=True)
    co.add_argument("--gt", required=True)
    co.add_argument("--threshold", type=float, required=True)
    co.add_argument("--out", default=None)
    lb = sub.add_parser("labels")
    lb.add_argument("--a", required=True)
    lb.add_argument("--b", required=True)
    lb.add_argument("--gt", required=True)
    lb.add_argument("--out", default=None)
    x = ap.parse_args()
    if x.cmd == "build":
        m = build(x.crops, x.out)
        print(json.dumps({k: v for k, v in m.items() if k != "layout"}))
    elif x.cmd == "predict":
        predict(x.mosaics, x.out, x.sam3_revision, x.prompt, x.shard)
    elif x.cmd == "cut":
        print(json.dumps(cut(x.mosaics, x.maps, x.out)))
    else:
        r = compare(x.a, x.b, x.gt, x.threshold, x.out) if x.cmd == "compare" else labels(x.a, x.b, x.gt, x.out)
        print(json.dumps({k: r[k] for k in ("a", "b", "paired_b_minus_a")}, indent=1))


if __name__ == "__main__":
    main()
