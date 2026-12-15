#!/usr/bin/env python3
"""
Train one YOLOv11n-seg student with the A4 recipe of the label-distillation runs (R0-R5b, E11), as a separate process.

Same settings as Step 3 of label_distill_notebooks/* (configs/config.yaml, no KD loss, 150 epochs, AMP off, spatial
augmentation on, Ultralytics defaults, deterministic), on one GPU: E11 trained on one T4 (119 iterations per epoch at
batch 16), so two students can run side by side with CUDA_VISIBLE_DEVICES=0 / 1 without changing the recipe.
Writes <out>/<name>.json with the best.pt path, its SHA-256 and the val mask mAP50 on the GT val crops.

Usage
  CUDA_VISIBLE_DEVICES=0 python scripts/train_student.py --data data/datasets/e11_min50_keep/dataset.yaml \
      --name e11_seed1 --seed 1 --out results
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def overrides(data, name, seed, epochs=150):
    """The Step-3 overrides of the label-distillation notebooks (KD off)."""
    return {
        "distillation.enabled": False,
        "distillation.losses.mask_kd.enabled": False,
        "distillation.losses.feature.enabled": False,
        "distillation.losses.boundary.enabled": False,
        "distillation.losses.affinity.enabled": False,
        "distillation.losses.tversky.enabled": False,
        "train.epochs": epochs,
        "train.amp": False,
        "train.allow_spatial_aug": True,
        "project.name": "crack_distill",
        "project.experiment": name,
        "project.seed": seed,
        "data.datasets": [{"name": "crack500", "path": data, "format": "yolo"}],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="dataset.yaml of the training labels")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--val-data", default="data/datasets/crack500_yolo/dataset.yaml", help="GT val set for mAP50")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    from distillation.kd_trainer import KDSegmentationTrainer
    from ultralytics import YOLO
    from utils.config_loader import load_config, override_config
    cfg = override_config(load_config("configs/config.yaml"), overrides(a.data, a.name, a.seed, a.epochs))
    trainer = KDSegmentationTrainer(cfg)
    trainer.train()
    best = Path(trainer.best)
    assert best.exists() and a.name in str(best), f"unexpected checkpoint {best}"
    m = YOLO(str(best)).val(data=a.val_data, split="val", verbose=False)
    res = {"name": a.name, "seed": a.seed, "data": a.data, "best_pt": str(best),
           "sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
           "val_mask_mAP50": float(m.seg.map50), "val_mask_mAP50_95": float(m.seg.map)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print("[student] " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
