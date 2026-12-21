#!/usr/bin/env python3
"""
Segmentation Metrics card: re-score scored models on the clean Crack500 test sets, check whether conclusions change, and
freeze the evaluation protocol.

The official split overlaps itself (results/integrity/crack500_split_overlap.json, report metrics_checks): five test
photos also appear, rotated by 90 degrees, in the train (4) or val (1) crops, and a sixth shares only its name with a
train photo. Two clean sets are scored, both decided before any score is seen:
  clean   without the 5 photos whose pixels are in train / val: test crops 1124 - 31 = 1093, test photos 200 - 5 = 195
  strict  without all 6 shared photos:                           test crops 1124 - 37 = 1087, test photos 200 - 6 = 194
The val split shares no photo with train or test, so the val-chosen thresholds stay as they are.

Input is what `crack_eval.py score` wrote: summary.json and the per-image CSVs at each model's val threshold. Nothing is
predicted again; the excluded images are only left out of the sums, and intervals resample parent photos as before.

  table    every model x {testcrop, testdata} x {standard, clean, strict}: pooled metrics with the 95% F1 interval,
           and the change clean - standard
  pairs    paired differences b - a on standard and clean, and whether the conclusion changes (the sign of a
           difference whose interval excludes zero, or an interval that starts or stops including zero)
  freeze   protocol_v1.json: metric version, evaluator hash, split manifests, the excluded stems, thresholds and
           checkpoint SHA-256 of every model

Usage
  python scripts/clean_rescore.py --out runs/eval --overlap results/integrity/crack500_split_overlap.json \
      --pairs yolo_R1_s0:yolo_R2_s0 sam2_ft100:sam3_box_ft --report runs/eval/clean_rescore.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.crack_eval import METRIC_VERSION, POOLED, POOLED_KEYS, paired_metrics_ci, parent_of, read_per_image_csv

SPLITS = ("testcrop", "testdata")
METRICS = ("f1", "iou", "precision", "recall", "cldice", "boundary_f", "thin_recall", "thin_precision")
NAME_ONLY = "20160328_154454"          # shares its name with a train photo, not its pixels (metrics_checks report)


def excluded(overlap_json):
    """{set: {split: stems to leave out}} from the overlap list; set is "clean" or "strict"."""
    rows = json.loads(Path(overlap_json).read_text())
    photos_all = sorted({r["photo"] for r in rows})
    photos_content = sorted(p for p in photos_all if p != NAME_ONLY)
    out = {}
    for name, photos in (("clean", photos_content), ("strict", photos_all)):
        out[name] = {"testcrop": sorted(r["test_crop"] for r in rows if r["photo"] in photos),
                     "testdata": photos, "photos": photos}
    return out


def pooled(rows, n_boot=1000, seed=0):
    """Pooled metrics of per-image count rows, with the 95% F1 interval over parent photos."""
    s = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("stem", "parent")}
    res = {m: float(POOLED[m](s)) for m in METRICS if all(k in s for k in POOLED_KEYS[m])}
    parents = sorted({r["parent"] for r in rows})
    idx = np.array([parents.index(r["parent"]) for r in rows])
    c = {k: np.bincount(idx, weights=[r[k] for r in rows], minlength=len(parents)) for k in ("tp", "fp", "fn")}
    pick = np.random.default_rng(seed).integers(0, len(parents), (n_boot, len(parents)))
    tp, fp, fn = (c[k][pick].sum(1) for k in ("tp", "fp", "fn"))
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    res["f1_ci95"] = [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]
    res["images"], res["parents"] = len(rows), len(parents)
    return res


def load(out, summary, name, split):
    """Per-image rows of one model and split at its val-chosen threshold (rows carry their parent photo)."""
    t = summary[name]["splits"][split]["val_tuned"]["threshold"]
    rows = read_per_image_csv(Path(out) / name / split / f"per_image_thr{t:.2f}.csv")
    for r in rows:
        r["parent"] = parent_of(r["stem"], split)
    return rows, t


def keep(rows, drop):
    drop = set(drop)
    return [r for r in rows if r["stem"] not in drop]


def table(out, models, ex):
    """{model: {split: {"threshold", "standard", "clean", "strict", "clean_minus_standard"}}}."""
    summary = json.loads((Path(out) / "summary.json").read_text())
    res = {}
    for n in models:
        res[n] = {}
        for sp in SPLITS:
            if sp not in summary.get(n, {}).get("splits", {}):
                continue
            rows, t = load(out, summary, n, sp)
            std = pooled(rows)
            e = {"threshold": t, "standard": std}
            for name in ("clean", "strict"):
                e[name] = pooled(keep(rows, ex[name][sp]))
            e["clean_minus_standard"] = {m: e["clean"][m] - std[m] for m in METRICS if m in std}
            res[n][sp] = e
    return res


def verdict(d):
    """'+' / '-' if the 95% interval excludes zero on that side, '0' if it includes zero."""
    lo, hi = d["ci95"]
    return "+" if lo > 0 else "-" if hi < 0 else "0"


def pairs(out, pair_list, ex):
    """Paired b - a on standard and clean for each pair; flags a changed conclusion (any metric)."""
    summary = json.loads((Path(out) / "summary.json").read_text())
    res = {}
    for a, b in pair_list:
        for sp in SPLITS:
            if not all(sp in summary.get(x, {}).get("splits", {}) for x in (a, b)):
                continue
            ra, _ = load(out, summary, a, sp)
            rb, _ = load(out, summary, b, sp)
            if [r["stem"] for r in ra] != [r["stem"] for r in rb]:
                raise ValueError(f"{a} and {b} on {sp}: different image lists")
            d = {}
            for name, drop in (("standard", []), ("clean", ex["clean"][sp]), ("strict", ex["strict"][sp])):
                xa, xb = keep(ra, drop), keep(rb, drop)
                p = paired_metrics_ci(xa, xb, [r["parent"] for r in xa], metrics=list(METRICS))
                d[name] = {m: {"diff": p[m]["diff"], "ci95": p[m]["ci95"]} for m in METRICS if m in p}
            changed = {m: [verdict(d["standard"][m]), verdict(d["clean"][m]), verdict(d["strict"][m])]
                       for m in d["standard"] if len({verdict(d[k][m]) for k in ("standard", "clean", "strict")}) > 1}
            res[f"{b} - {a} | {sp}"] = {**d, "conclusion_changed": changed}
    return res


def freeze(out, models, ex, path):
    """protocol_v1.json: what any later result must match to be comparable."""
    summary = json.loads((Path(out) / "summary.json").read_text())
    proto = {"metric_version": METRIC_VERSION, "metrics": list(METRICS),
             "threshold_rule": "chosen on valcrop for crops and valdata for photos (THRESHOLDS grid), never on test",
             "ci": "95% percentile bootstrap over parent photos, 1000 resamples, seed 0",
             "photos": "YOLO tiled at the crop scale; SAM models direct on the whole photo",
             "excluded": ex, "models": {}}
    for n in models:
        if n not in summary:
            continue
        m = summary[n]
        proto["evaluator"] = m.get("evaluator")
        sp = {k: {"threshold": v["val_tuned"]["threshold"], "manifest_sha256": v["manifest"]["sha256"],
                  "images": v["manifest"]["n"]} for k, v in m["splits"].items()}
        ck = {}
        for v in m["splits"].values():
            ck.update({Path(p).name: h for p, h in v["meta"].get("checkpoints", {}).items()})
        proto["models"][n] = {"splits": sp, "checkpoint_sha256": ck,
                              "prompt": m["splits"][next(iter(m["splits"]))]["meta"].get("prompt")}
    Path(path).write_text(json.dumps(proto, indent=1) + "\n")
    return proto


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="runs/eval")
    ap.add_argument("--overlap", default="results/integrity/crack500_split_overlap.json")
    ap.add_argument("--models", nargs="*", default=None, help="default: every model in summary.json with a test split")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b, differences are b - a")
    ap.add_argument("--report", default="runs/eval/clean_rescore.json")
    ap.add_argument("--protocol", default="runs/eval/protocol_v1.json")
    a = ap.parse_args()
    ex = excluded(a.overlap)
    summary = json.loads((Path(a.out) / "summary.json").read_text())
    models = a.models or [n for n in summary if any(s in summary[n].get("splits", {}) for s in SPLITS)]
    tab = table(a.out, models, ex)
    print(f"[clean] excluded: clean {len(ex['clean']['testcrop'])} crops / {len(ex['clean']['testdata'])} photos, "
          f"strict {len(ex['strict']['testcrop'])} / {len(ex['strict']['testdata'])}")
    print(f"{'model':<20} {'split':<9} {'F1 std':>7} {'F1 clean':>9} {'F1 strict':>10} {'clean-std':>10}  "
          f"{'thinR c-s':>9}  {'clDice c-s':>10}")
    for n, e in tab.items():
        for sp, v in e.items():
            print(f"{n:<20} {sp:<9} {v['standard']['f1']:7.3f} {v['clean']['f1']:9.3f} {v['strict']['f1']:10.3f} "
                  f"{v['clean_minus_standard']['f1']:+10.4f}  {v['clean_minus_standard'].get('thin_recall', float('nan')):+9.4f}  "
                  f"{v['clean_minus_standard'].get('cldice', float('nan')):+10.4f}")
    pr = pairs(a.out, [tuple(p.split(":")) for p in a.pairs], ex)
    for k, v in pr.items():
        s, c = v["standard"]["f1"], v["clean"]["f1"]
        print(f"[pair] {k}: F1 standard {s['diff']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]  "
              f"clean {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  "
              f"conclusion changed: {v['conclusion_changed'] or 'no'}")
    Path(a.report).write_text(json.dumps({"excluded": ex, "table": tab, "pairs": pr}, indent=1) + "\n")
    freeze(a.out, models, ex, a.protocol)
    print(f"[clean] wrote {a.report} and {a.protocol}")


if __name__ == "__main__":
    main()
