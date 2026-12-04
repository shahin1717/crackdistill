#!/usr/bin/env python3
"""
Build the budgeted label-distillation notebooks in label_distill_notebooks/ (docs/report/plan.pdf).

Masks are kept for p% of the train photos; the other crops keep only boxes, and SAM 2.1 (or, as a control, the
student itself) turns those boxes into masks. Every run trains YOLOv11n-seg with the A4 recipe (Ultralytics
default augmentation) and is validated on the GT val set.

  R1  25% masks only                          lower bound
  R2  25% masks + SAM masks (SAM tuned on the 25%)   main result
  R3  0% masks, zero-shot SAM masks on all crops
  R4  25% masks + masks predicted by the R1 student  control: is SAM needed?
  R5a 10% masks only        R5b 10% masks + SAM masks
  E11 0% masks and no boxes: SAM 3 text prompt "crack" labels on all crops (Trello: Experiment 11)

Usage: python scripts/build_label_distill_notebooks.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.build_final_notebooks import (CFG_BASELINE, SUBSET_EXPECTED, ULTRA_AUG, generate_training_notebook,
                                           make_cell)

OUT = ROOT / "label_distill_notebooks"
PSEUDO = "data/datasets/crack500_pseudo"
CFG = {**CFG_BASELINE, **ULTRA_AUG}
N_TRAIN = 1896
R1_ARM = "baseline_ultra_aug_p25"

# (file, arm, title, mask fraction, label source for the rest: None = drop them, "sam", "student")
RUNS = [
    ("R1_baseline_p25", R1_ARM, "25% masks only (lower bound)", 0.25, None),
    ("R2_sam_labels_p25", "sam_labels_p25", "25% masks + SAM masks on the rest (main result)", 0.25, "sam"),
    ("R3_sam_labels_p0", "sam_labels_p0", "0% masks: zero-shot SAM masks on all crops", 0.0, "sam"),
    ("R4_self_labels_p25", "self_labels_p25", "25% masks + the R1 student's own masks on the rest (control)", 0.25, "student"),
    ("R5a_baseline_p10", "baseline_ultra_aug_p10", "10% masks only", 0.1, None),
    ("R5b_sam_labels_p10", "sam_labels_p10", "10% masks + SAM masks on the rest", 0.1, "sam"),
    ("E11_sam3_text_labels_p0", "sam3_text_p0", "Experiment 11: 0% masks and no boxes, SAM 3 text labels on all crops",
     0.0, "sam3_text"),
]
# Runs repeated with seeds 1 and 2 (the training seed changes; the labelled subset stays the seed-0 one)
SEEDED = {"R1_baseline_p25", "R2_sam_labels_p25", "R4_self_labels_p25"}


# Install SAM 2 and fetch the Large checkpoint (shared with scripts/build_loss_notebooks.py)
SAM_SETUP = """
!pip install -q SAM-2 || pip install -q git+https://github.com/facebookresearch/sam2.git
# SAM 2.1 checkpoint (~900 MB). A failed download leaves an empty file, so check the size and fall back to the HF hub.
import shutil
ckpt = Path("checkpoints/sam2_hiera_large.pt")
ckpt.parent.mkdir(exist_ok=True)
if not ckpt.exists() or ckpt.stat().st_size < 8e8:
    ckpt.unlink(missing_ok=True)
    !wget -nv https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -O {ckpt}
if not ckpt.exists() or ckpt.stat().st_size < 8e8:
    from huggingface_hub import hf_hub_download
    ckpt.unlink(missing_ok=True)
    shutil.copy(hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"), ckpt)
assert ckpt.stat().st_size > 8e8, f"[FATAL] SAM 2.1 checkpoint download failed ({ckpt.stat().st_size} bytes)"
print(f"[Teacher] checkpoint {ckpt} {ckpt.stat().st_size / 1e6:.0f} MB")
"""


def sam3_text_label_source():
    """Step 2b of E11: SAM 3 text maps for the train crops (no GT, no boxes), then YOLO polygons from them."""
    from scripts.build_teacher_notebooks import E10_FROZEN, E10_VAL, GPU_RUN, RUN, SAM3_COMMIT, SAM3_ENV, SAM3_HF_REVISION
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    assert env != SAM3_ENV
    thr = E10_FROZEN["valcrop"]
    return RUN + "\n" + env + "\n" + GPU_RUN + f"""
# Generator: SAM 3 text prompt "crack", pinned code and weights, cutoff 0.05, threshold {thr:.2f} (chosen on the val crops in E6b
# and frozen in E10). Strategy A (the crop itself): the original train photos are not in the dataset (no traindata/), so the
# full-photo strategy cannot be used for training; see E11a for the comparison on val / test crops.
!pip install -q scikit-image
CRACK500 = Path("data/datasets/crack500").resolve()
ARGS = "--model sam3_text --prompt crack --sam3-revision {SAM3_HF_REVISION}"
# 1. the generator must reproduce E10 on the val crops before any train crop is labelled
predict_all([(PY3, ARGS, "sam3_text_crack", "valcrop", "direct")])
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack --freeze valcrop={thr:.2f}")
f1 = json.loads(Path("runs/eval/summary.json").read_text())["sam3_text_crack"]["splits"]["valcrop"]["val_tuned"]["f1"]
print(f"[Confirm] SAM 3 text on the val crops: F1 {{f1:.3f}}, E10 {E10_VAL['valcrop']:.3f}")
assert abs(f1 - {E10_VAL['valcrop']}) < 0.01, "[STOP] the label generator does not reproduce E10"
# 2. maps for all 1896 train crops (no GT, no boxes), then their quality against the hidden GT (measured, never used)
predict_all([(PY3, ARGS, "sam3_text_crack", "traincrop", "direct")])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack --freeze valcrop={thr:.2f}")
!python scripts/make_pseudo_labels.py --source maps --maps runs/eval/sam3_text_crack/traincrop --threshold {thr} --out {PSEUDO}
"""


def label_cells(fraction, source, seed=0):
    """Cells that build crack500_pseudo: GT masks for the labelled crops, box-prompted masks for the rest."""
    pct = round(fraction * 100)
    labeled = f"data/datasets/crack500_yolo/train_photos{pct}.txt"
    src = """# ── Step 2b: budgeted label distillation: build the training labels ──
import json, sys
sys.path.insert(0, ".")
assert Path("data/datasets/crack500/traincrop").exists(), "[FATAL] raw Crack500 (traincrop/ with .png masks) is required: attach distill-datasetforme"
"""
    if fraction:
        exp = SUBSET_EXPECTED[fraction]
        src += f"""
# Crops that keep their GT masks: {pct}% of the train photos (same nested subset as the E runs)
from scripts.make_train_subset import write_subset
subset = write_subset("data/datasets/crack500_yolo", {fraction}, seed=0)
print(f"[Subset] {{subset['photos']}} photos, {{subset['crops']}} crops, sha256 {{subset['sha256'][:12]}}")
assert (subset["photos"], subset["crops"], subset["sha256"][:12]) == {exp!r}, f"[FATAL] unexpected subset: {{subset}}"
"""
    labeled_arg = f"--labeled-list {labeled} " if fraction else ""
    if source == "sam3_text":
        src += sam3_text_label_source()
    elif source == "sam":
        src += SAM_SETUP
        if fraction:
            src += f"""
# Teacher: SAM 2.1 decoder fine-tuned on the labelled crops only (best val F1 kept; zero-shot if tuning never helps)
!python scripts/sam2_teacher_finetune.py finetune --crack500 data/datasets/crack500 --train-list {labeled} --out runs/teacher_ft --epochs 10
assert Path("runs/teacher_ft/history.json").exists(), "[FATAL] teacher fine-tuning crashed: see the traceback above"
W = Path("runs/teacher_ft/sam2_crack_decoder.pt")
WEIGHTS = f"--weights {{W}}" if W.exists() else ""
print(f"[Teacher] {{'fine-tuned decoder ' + str(W) if W.exists() else 'fine-tuning never beat zero-shot on val: using zero-shot SAM'}}")
!python scripts/make_pseudo_labels.py --source sam {{WEIGHTS}} {labeled_arg}--out {PSEUDO}
"""
        else:
            src += f"""
# Teacher: zero-shot SAM 2.1 (no masks are used anywhere in training)
!python scripts/make_pseudo_labels.py --source sam --out {PSEUDO}
"""
    else:
        src += f"""
# Label source: the R1 student of the same seed ({R1_ARM}_seed{seed}); attach the R1 notebook output or a dataset holding its best.pt
pts = [p for p in Path("/kaggle/input").rglob("*.pt") if "sam2" not in p.name and not p.name.startswith("yolo")]
cands = sorted(p for p in pts if "{R1_ARM}_seed{seed}" in str(p) and p.name == "best.pt") or sorted(pts)
assert len(cands) == 1, f"[FATAL] need exactly one R1 checkpoint in /kaggle/input, found: {{cands}}"
STUDENT = cands[0]
print(f"[Student] {{STUDENT}}")
!python scripts/make_pseudo_labels.py --source student --student {{STUDENT}} {labeled_arg}--out {PSEUDO}
"""
    n_gt = SUBSET_EXPECTED[fraction][1] if fraction else 0
    src += f"""
meta = json.loads(Path("{PSEUDO}/meta.json").read_text())
n_labels = len(list(Path("{PSEUDO}/labels/train").glob("*.txt")))
print(f"[Labels] GT crops: {{meta['gt_crops']}}, predicted: {{meta['pseudo_crops']}} (empty: {{meta['pseudo_empty']}}), label files: {{n_labels}}")
print(f"[Labels] predicted-mask quality vs hidden GT: {{meta['pseudo_quality_vs_hidden_gt']}}")
print(f"[Labels] polygons: {{meta.get('label_stats')}}")
assert meta["gt_crops"] == {n_gt} and n_labels == {N_TRAIN}, f"[FATAL] unexpected label set: {{meta}}"
# The trainer must read the labels written above, not the GT labels of the source dataset
from ultralytics.data.utils import check_det_dataset
train_dir = check_det_dataset("{PSEUDO}/dataset.yaml")["train"]
print(f"[Labels] trainer reads images from {{train_dir}}")
assert str(Path("{PSEUDO}").resolve()) in str(train_dir), f"[FATAL] trainer resolved to another dataset: {{train_dir}}"
Path("/kaggle/working/results").mkdir(parents=True, exist_ok=True)
Path("/kaggle/working/results/label_meta.json").write_text(json.dumps(meta, indent=2))
"""
    files = (["sam2_teacher_finetune", "make_pseudo_labels"] + (["make_train_subset"] if fraction else [])
             + (["crack_eval"] if source == "sam3_text" else []))
    writes = [make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files]
    return writes + [make_cell("code", src)]


def notebook(arm, title, fraction, source, seed=0):
    if source is None:
        return generate_training_notebook(arm, title, "A4 recipe on the labelled crops only.", CFG, seed=seed,
                                          prompt_type="none", arm=arm, train_fraction=fraction)
    desc = ("A4 recipe on all 1896 train crops. GT masks are used only for the labelled crops; the other crops get "
            "masks predicted from their boxes (Step 2b). Val and test labels are GT.")
    nb = generate_training_notebook(arm, title, desc, CFG, seed=seed, prompt_type="none", arm=arm)
    cells, old = [], '"path": "data/datasets/crack500_yolo", "format"'
    for c in nb["cells"]:
        text = "".join(c["source"])
        if text.startswith("# ── Step 3"):
            assert old in text
            c = make_cell("code", text.replace(old, f'"path": "{PSEUDO}/dataset.yaml", "format"'))
        cells.append(c)
        if text.startswith("# ── Step 2"):
            cells += label_cells(fraction, source, seed)
    assert len(cells) > len(nb["cells"])
    if source == "sam3_text":
        cells.append(make_cell("code", STUDENT_EVAL))
        cells[0] = make_cell("markdown", E11_INTRO)
    nb["cells"] = cells
    return nb


E11_INTRO = """# Experiment 11: YOLOv11n-seg trained on SAM 3 text labels, without GT masks or boxes (seed 0)
**Question:** can SAM 3 with only the text prompt "crack" provide the training masks?

* **Labels:** every one of the 1896 official train crops gets the mask of SAM 3 text "crack" (pinned as in E10), thresholded
  at 0.20 (chosen on the val crops in E6b, frozen in E10). No GT mask, no box, no GT-based filtering or selection is used
  to make, pick or weight the labels. The GT of the train crops is read only to report label quality afterwards.
* **Not annotation-free as a whole:** the Crack500 crops themselves were cut where the original annotators marked cracks
  (GT-dependent curation), and the threshold and checkpoint choice use the validation annotations.
* **Polygons:** connected components >= 50 px, simplified contours; empty predictions keep an empty label file (background
  image, never dropped); counts and a per-crop manifest are saved (`label_manifest.csv`).
* **Student:** YOLOv11n-seg with the A4 recipe, the same as R3 (zero-shot SAM 2 masks from GT boxes, 0.335 val mAP50),
  R0/A4 (100% GT, 0.540) and R2 (25% GT + SAM 2, 0.531): same initialisation, augmentation, scale, 150 epochs, seed 0.
  No KD loss.
* **Evaluation:** val mask mAP50 (Ultralytics) and the shared protocol (`scripts/crack_eval.py`: F1, clDice, thin recall,
  crops and tiled full photos) next to the R0 / R1 / R2 / R5b references.

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~5 h (labels ~1 h on two GPUs, training ~3.5 h). **Download:** `results/`, `runs/eval*/summary.json`,
`data/datasets/crack500_pseudo/{meta.json,label_manifest.csv}`, the best.pt."""

STUDENT_EVAL = """# ── Step 5: the student under the shared protocol (scripts/crack_eval.py), next to the YOLO references ──
import shutil
for split in ("valcrop", "testcrop", "valdata", "testdata"):     # photos: x0.8 tiles, as for the references
    run(f"python scripts/crack_eval.py predict --model yolo --weights {best_pt_path} --name e11_student --split {split} "
        f"--crack500 {CRACK500} --out runs/eval_student")
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out runs/eval_student --models e11_student")
s = json.loads(Path("runs/eval_student/summary.json").read_text())["e11_student"]["splits"]
REF = {"R0: 100% GT masks": (0.731, 0.707), "R1: 25% GT masks": (0.724, 0.712), "R2: 25% GT + SAM 2 masks": (0.737, 0.711),
       "R5b: 10% GT + SAM 2 masks": (0.733, 0.709)}
print(f"Val mask mAP50 (Ultralytics): {results['metrics_indomain']['mask_mAP50']:.3f}   (R3 zero-shot SAM 2 labels 0.335, R0 0.540, R2 0.531)")
print("\\nTest F1 at the threshold chosen on validation (same script and splits as the references):")
print(f"  {'E11: SAM 3 text labels, 0 masks, 0 boxes':<44} crops {s['testcrop']['val_tuned']['f1']:.3f}   photos {s['testdata']['val_tuned']['f1']:.3f}")
for k, (c, ph) in REF.items():
    print(f"  {k:<44} crops {c:.3f}   photos {ph:.3f}")
for sp in ("testcrop", "testdata"):
    m = s[sp]["val_tuned"]
    print(f"  {sp}: clDice {m['cldice']:.3f}  thin recall {m['thin_recall']:.3f}  boundary F {m['boundary_f']:.3f}  "
          f"F1 95% CI {m['ci95']['f1'][0]:.3f}-{m['ci95']['f1'][1]:.3f}  ms/image {s[sp]['meta']['ms_per_image']:.0f}")
for f in ("meta.json", "label_manifest.csv"):
    shutil.copy(Path("data/datasets/crack500_pseudo") / f, Path("/kaggle/working/results") / f"labels_{f}")
shutil.copy("runs/eval/summary.json", "/kaggle/working/results/sam3_label_maps_summary.json")
shutil.copy("runs/eval_student/summary.json", "/kaggle/working/results/e11_student_summary.json")"""


README = f"""# Budgeted label distillation notebooks

Plan: `docs/report/plan.pdf`. Built by `scripts/build_label_distill_notebooks.py`; do not edit by hand.

**Question:** with masks for only p% of the train photos and boxes for the rest, how close does SAM bring
YOLOv11n-seg to the fully labelled model (A4: val mask mAP50 0.540)?

| Notebook | Training labels | Attach | ~T4 time |
| :--- | :--- | :--- | :---: |
| `R1_baseline_p25_seed0` | GT masks on 478 crops only | `distill-datasetforme` | ~1.5 h |
| `R2_sam_labels_p25_seed0` | GT on 478 + SAM masks on 1418 (SAM tuned on the 478) | `distill-datasetforme` | ~4 h |
| `R3_sam_labels_p0_seed0` | zero-shot SAM masks on all 1896 | `distill-datasetforme` | ~3.5 h |
| `R4_self_labels_p25_seed0` | GT on 478 + R1 student's masks on 1418 | `distill-datasetforme` + R1's `best.pt` | ~3.5 h |
| `R5a_baseline_p10_seed0` | GT masks on 201 crops only | `distill-datasetforme` | ~1 h |
| `R5b_sam_labels_p10_seed0` | GT on 201 + SAM masks on 1695 | `distill-datasetforme` | ~4 h |
| `E11_sam3_text_labels_p0_seed0` | SAM 3 text "crack" masks on all 1896 (no GT masks, no boxes) | `distill-datasetforme` + secret `HF_TOKEN`, GPU T4 x2 | ~5 h |

**Order:** R1, R2 and R3 first (independent, run in parallel). R4 after R1 (it needs R1's `best.pt`: attach the R1
notebook output, or upload the file as a dataset). R5a/R5b last.

**Seeds:** R1, R2 and R4 also exist as `_seed1` and `_seed2`. Only the training seed changes; the labelled subset is
the same. R4 of seed N needs the `best.pt` of R1 seed N, and only that one checkpoint attached.

**Check in the log**
- `[Dataset] crack500_yolo split sizes: {{'train': 1896, 'val': 348, 'test': 1124}}`
- `[Subset] 62 photos, 478 crops, sha256 a6ec6eb8eeee` (25%) or `25 photos, 201 crops, sha256 f36b958206f0` (10%)
- R2/R5b: `[epoch N] ... 'f1': ...` lines of the teacher, then `[Teacher] fine-tuned decoder ...`
- R2-R5b: `[Labels] GT crops: ..., predicted: ..., label files: 1896` and the predicted-mask quality line
- `FINAL EVALUATION SUMMARY` (val mask mAP50 on GT)

**Download from Output:** `results/*.json` (metrics + `label_meta.json`), `runs/crack_distill/<run>/weights/best.pt`,
and for R2/R5b `runs/teacher_ft/history.json`.

**Decision rule (fixed in advance):** positive if R2 beats R1 by >= 0.02 val mask mAP50 with the same sign on test
pixel F1, and R2 beats R4. Headline number: the gap between R2 and A4.
"""


def main():
    OUT.mkdir(exist_ok=True)
    for name, arm, title, fraction, source in RUNS:
        for seed in (0, 1, 2) if name in SEEDED else (0,):
            path = OUT / f"{name}_seed{seed}.ipynb"
            path.write_text(json.dumps(notebook(arm, title, fraction, source, seed), indent=1, ensure_ascii=False) + "\n")
            print(f"wrote {path.relative_to(ROOT)}")
    (OUT / "README.md").write_text(README)


if __name__ == "__main__":
    main()
