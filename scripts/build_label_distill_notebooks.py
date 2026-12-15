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


E11B_INTRO = """# E11b: SAM 3 text pseudo-labels: generation separate from the GT audit, filter study, seeds 1-2 (Trello: Experiment 11)
**Questions:** (1) is E11 reproducible over training seeds? (2) do the empty labels and the small-component filter matter?

* **Step 1, maps:** SAM 3 text "crack" on the val and train crops, pinned as in E10/E11 (`sam3@31cb7e6`, revision
  `3c879f3`, cutoff 0.05). The val crops must reproduce E10 (F1 0.728 at the frozen threshold 0.20) first.
* **Step 2, generation (no GT):** `scripts/e11_labels.py generate` reads the image list and the maps only; it takes no GT
  path. Train label sets: `min50_keep` (= E11: components >= 50 px, empty labels kept as background images; checked
  file by file against E11's manifest when the E11 output is attached), `min50_drop` (crops with an empty label left out)
  and `min{A}_keep` (see Step 3).
* **Step 3, audit (after generation):** `e11_labels.py audit` rasterises the polygons as the trainer sees them and scores
  them against the GT. **Val crops:** the filter study (min area 0 / 25 / 50 / 100 / 200 px); rule fixed in advance: keep
  50 px unless another value gains >= 0.005 val label F1. **Train crops:** reported only, never used for a choice.
  `A` = the study's choice if it is not 50, otherwise 0 (no filter), so the filter's effect on the student is measured.
* **Step 4, students** (A4 recipe as R0-R5b/E11, 150 epochs, one T4 each, two at a time):
  round 1: `min50_keep` seeds 1 and 2 (E11 repeats); round 2: `min50_drop` seed 0 and `min{A}_keep` seed 0 (vs E11 seed 0).
* **Step 5, shared protocol** (`crack_eval.py`, thresholds from val, photos tiled): the new students next to E11 seed 0,
  R0, R1 (3 seeds) and R3; paired differences of every metric with 95% intervals over parent photos; E11 pooled over its
  3 seeds against R0 / R1 / R3.

**Attach:** `distill-datasetforme`, `crackdistill-students`, and the output of the **E11** notebook (its `best.pt` and
`results/labels_label_manifest.csv`; optional but needed for the seed-0 comparisons). **Secret:** `HF_TOKEN`.
**Accelerator:** GPU T4 x2, Internet on. **Time:** ~7 h (maps ~1 h, two training rounds ~2.5 h each, scoring ~30 min).
**Download:** `e11b_eval.zip`."""


def e11b_cells():
    """Steps 1-5 of E11b (after the shared environment, file and dataset cells)."""
    from scripts.build_teacher_notebooks import (E10_FROZEN, E10_VAL, GPU_RUN, RUN, SAM3_COMMIT, SAM3_ENV,
                                                 SAM3_HF_REVISION)
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    assert env != SAM3_ENV
    thr = E10_FROZEN["valcrop"]
    files = ["sam2_teacher_finetune", "sam_bakeoff", "crack_eval", "e11_labels", "train_student"]
    writes = [make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files]
    setup = "!pip install -q scikit-image\nimport json, sys\nfrom pathlib import Path\nsys.path.insert(0, '.')\n" \
            "CRACK500 = Path('data/datasets/crack500').resolve()\n" \
            "assert (CRACK500 / 'traincrop').exists(), '[FATAL] attach distill-datasetforme'\n" + RUN + "\n" + env + "\n" + GPU_RUN
    step1 = f"""# ── Step 1: SAM 3 text maps of the val and train crops (no GT, no boxes) ──
assert HF_OK, "[STOP] no access to facebook/sam3: attach the HF_TOKEN secret to this notebook and re-run"
THR = {thr}
ARGS = "--model sam3_text --prompt crack --sam3-revision {SAM3_HF_REVISION}"
predict_all([(PY3, ARGS, "sam3_text_crack", "valcrop", "direct")])
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack --freeze valcrop={{THR:.2f}}")
f1 = json.loads(Path("runs/eval/summary.json").read_text())["sam3_text_crack"]["splits"]["valcrop"]["val_tuned"]["f1"]
print(f"[Confirm] SAM 3 text on the val crops: F1 {{f1:.3f}}, E10 {E10_VAL['valcrop']:.3f}")
assert abs(f1 - {E10_VAL['valcrop']}) < 0.01, "[STOP] the label generator does not reproduce E10"
predict_all([(PY3, ARGS, "sam3_text_crack", "traincrop", "direct")])
assert not FAILED, FAILED
MAPS = Path("runs/eval/sam3_text_crack")
print("[maps]", {{sp: len(list((MAPS / sp).glob("*.png"))) for sp in ("valcrop", "traincrop")}})"""
    step2 = """# ── Step 2: label generation from the maps only (the generator takes no GT path) ──
import csv
from scripts.e11_labels import generate
LAB = Path("runs/labels")
gen = {}
for name, area, empty in (("min50_keep", 50, "keep"), ("min50_drop", 50, "drop")):
    gen[name] = generate(MAPS / "traincrop", CRACK500 / "traincrop", THR, area, empty, LAB / name)
    print(f"[generate] {name}: " + json.dumps({k: v for k, v in gen[name].items() if k != "maps_meta"}))
# E11 reproduction: the min50_keep labels against E11's own label manifest, file by file (when its output is attached)
old = sorted(Path("/kaggle/input").rglob("labels_label_manifest.csv"))
if old:
    with open(old[0], newline="") as f:
        e11 = {r["stem"]: r["label_sha256"] for r in csv.DictReader(f)}
    with open(LAB / "min50_keep" / "generate_manifest.csv", newline="") as f:
        now = {r["stem"]: r["label_sha256"] for r in csv.DictReader(f)}
    same = sum(e11.get(k) == v for k, v in now.items())
    print(f"[E11 check] {same} of {len(now)} label files identical to E11's ({old[0]})")
else:
    print("[E11 check] E11 output not attached: label files not compared")"""
    step3 = """# ── Step 3: audit after generation. Val crops: filter study (selection); train crops: reported only ──
from scripts.e11_labels import audit, study
st = study(MAPS / "valcrop", CRACK500 / "valcrop", THR, [0, 25, 50, 100, 200], LAB / "val_study")
print(f"[study] val crops, rule: {st['rule']}")
for r in st["rows"]:
    print(f"  min area {r['min_area']:>3}: F1 {r['f1']:.4f}  P {r['precision']:.3f}  R {r['recall']:.3f}  thin R {r['thin_recall']:.3f}  "
          f"thin P {r['thin_precision']:.3f}  instances {r['instances']}  empty labels {r['empty_label_crops']}")
A = st["chosen"] if st["chosen"] != 50 else 0
print(f"[study] chosen {st['chosen']} px -> second variant min{A}_keep")
gen[f"min{A}_keep"] = generate(MAPS / "traincrop", CRACK500 / "traincrop", THR, A, "keep", LAB / f"min{A}_keep")
AUD = {}
for name in gen:
    AUD[name] = audit(LAB / name, CRACK500 / "traincrop")
    a = AUD[name]
    print(f"[audit, train, reported only] {name:<11} F1 {a['f1']:.3f}  P {a['precision']:.3f}  R {a['recall']:.3f}  "
          f"thin R {a['thin_recall']:.3f}  empty labels {a['empty_label_crops']} (holding {a['gt_pixels_in_empty_label_crops']:.1%} of the GT pixels)")"""
    step4 = """# ── Step 4: students, two at a time (one T4 each, same recipe as E11) ──
import subprocess, threading, time
from scripts.e11_labels import dataset
DS = {}
for name in gen:
    DS[name] = dataset(LAB / name, "data/datasets/crack500_yolo", f"data/datasets/e11_{name}")
    print(f"[dataset] {name}: {DS[name]}")
RES = Path("/kaggle/working/results")
RES.mkdir(parents=True, exist_ok=True)
def train_pair(jobs):
    def worker(g, name, data, seed):
        log = Path(f"runs/logs/train_{name}.log")
        t0 = time.time()
        ok = subprocess.run(f"CUDA_VISIBLE_DEVICES={g} python scripts/train_student.py --data {data} --name {name} "
                            f"--seed {seed} --out {RES} > {log} 2>&1", shell=True).returncode == 0
        print(f"[gpu{g}] {'done' if ok else 'FAILED'} {name} in {(time.time() - t0) / 3600:.2f} h", flush=True)
        if not ok:
            FAILED.append(name)
            print(log.read_text()[-3000:], flush=True)
    ts = [threading.Thread(target=worker, args=(g, *j)) for g, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
train_pair([("e11_min50_keep_s1", DS["min50_keep"]["yaml"], 1), ("e11_min50_keep_s2", DS["min50_keep"]["yaml"], 2)])
train_pair([("e11_min50_drop_s0", DS["min50_drop"]["yaml"], 0), (f"e11_min{A}_keep_s0", DS[f"min{A}_keep"]["yaml"], 0)])
assert not FAILED, FAILED
for p in sorted(RES.glob("e11_*.json")):
    print(p.read_text())"""
    step5 = """# ── Step 5: the students under the shared protocol, paired differences ──
import pandas as pd
from scripts.crack_eval import paired_metrics_ci, read_per_image_csv, POOLED
pd.set_option("display.width", 250)
inp = Path("/kaggle/input")
M = {n: json.loads((RES / f"{n}.json").read_text())["best_pt"] for n in
     ("e11_min50_keep_s1", "e11_min50_keep_s2", "e11_min50_drop_s0", f"e11_min{A}_keep_s0")}
e11 = sorted(q for q in inp.rglob("best.pt") if "sam3_text_p0_seed0" in str(q))
if e11:
    M["e11_min50_keep_s0"] = str(e11[0])
STU = {q.stem: q for q in inp.rglob("*.pt") if q.stem in ("R0_s0", "R1_s0", "R1_s1", "R1_s2", "R3_s0")}
M.update({k: str(v) for k, v in sorted(STU.items())})
print("[models]", json.dumps(M, indent=1))
SPLITS = ("valcrop", "testcrop", "valdata", "testdata")
predict_all([("python", f"--model yolo --weights {w}", n, sp, "auto") for n, w in M.items() for sp in SPLITS])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out runs/eval --models {' '.join(M)}")
s = json.loads(Path("runs/eval/summary.json").read_text())
rows = [{"model": n, **{f"{sp} F1": s[n]["splits"][sp]["val_tuned"]["f1"] for sp in SPLITS},
         "test crops thin R": s[n]["splits"]["testcrop"]["val_tuned"]["thin_recall"],
         "test crops clDice": s[n]["splits"]["testcrop"]["val_tuned"]["cldice"],
         "val mAP50": json.loads((RES / f"{n}.json").read_text())["val_mask_mAP50"] if (RES / f"{n}.json").exists() else None}
        for n in M]
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
df.to_csv(RES / "e11b_table.csv", index=False)
seeds = [n for n in ("e11_min50_keep_s0", "e11_min50_keep_s1", "e11_min50_keep_s2") if n in M]
for sp in ("testcrop", "testdata"):
    v = [s[n]["splits"][sp]["val_tuned"]["f1"] for n in seeds]
    print(f"[seeds] E11 {sp}: F1 " + " / ".join(f"{x:.3f}" for x in v) + f"  mean {sum(v) / len(v):.3f}  range {max(v) - min(v):.3f}")
# paired comparisons (b - a), each model at its own val threshold, 95% CI over parent photos
PAIRS = [("e11_min50_keep_s0", "e11_min50_drop_s0"), ("e11_min50_keep_s0", f"e11_min{A}_keep_s0"),
         ("e11_min50_keep_s0", "e11_min50_keep_s1"), ("e11_min50_keep_s0", "e11_min50_keep_s2")]
for a_, b_ in PAIRS:
    if a_ in M and b_ in M:
        run(f"python scripts/crack_eval.py compare --out runs/eval --a {a_} --b {b_} --split testcrop testdata")
# E11 pooled over its seeds (per-image counts summed over the seeds) against the references
def rows_of(n, sp):
    return read_per_image_csv(Path("runs/eval") / n / sp / f"per_image_thr{s[n]['splits'][sp]['val_tuned']['threshold']:.2f}.csv")
pooled = {}
for ref in ("R0_s0", "R1_s0", "R3_s0"):
    if ref not in M:
        continue
    for sp in ("testcrop", "testdata"):
        per = [rows_of(n, sp) for n in seeds]
        summed = [{k: (sum(r[k] for r in rs) if k not in ("stem", "parent") else rs[0][k]) for k in rs[0]} for rs in zip(*per)]
        ra = rows_of(ref, sp)
        assert [r["stem"] for r in ra] == [r["stem"] for r in summed]
        d = paired_metrics_ci(ra, summed, [r["parent"] for r in ra])     # ratios: summing over seeds pools them
        pooled[f"{ref}_vs_E11pooled_{sp}"] = d
        print(f"[pooled] E11 ({len(seeds)} seeds) - {ref} on {sp}: F1 {d['f1']['diff']:+.3f} [{d['f1']['ci95'][0]:+.3f}, {d['f1']['ci95'][1]:+.3f}]  "
              f"thin R {d['thin_recall']['diff']:+.3f}  clDice {d['cldice']['diff']:+.3f}")
(RES / "e11b_pooled.json").write_text(json.dumps(pooled, indent=1) + "\\n")
json.dump({"generate": gen, "audit_train": AUD, "study_val": st, "A": A}, open(RES / "e11b_labels.json", "w"), indent=1)
import shutil
for n in M:
    if n.startswith("e11_") and n != "e11_min50_keep_s0":
        shutil.copy(M[n], RES / f"{n}_best.pt")
!zip -qr e11b_eval.zip results runs/labels runs/eval runs/logs -x 'runs/eval/R*/*.png' 'runs/eval/e11_*/*.png' 'runs/labels/*/labels/*' && ls -lh e11b_eval.zip
print("Failed:", FAILED or "none")"""
    return writes + [make_cell("code", setup), make_cell("code", step1), make_cell("code", step2),
                     make_cell("code", step3), make_cell("code", step4), make_cell("code", step5)]


def e11b_notebook():
    """E11b: the shared environment, file and dataset cells of the training notebooks, then e11b_cells()."""
    nb = generate_training_notebook("sam3_text_p0", "E11b", "E11b", CFG, seed=0, prompt_type="none", arm="sam3_text_p0")
    cells = []
    for c in nb["cells"]:
        cells.append(c)
        if "".join(c["source"]).startswith("# ── Step 2"):
            break
    else:
        raise AssertionError("Step 2 cell not found")
    cells[0] = make_cell("markdown", E11B_INTRO)
    nb["cells"] = cells + e11b_cells()
    return nb


E11C_INTRO = """# E11c: SAM 3 text labels with context, from photo mosaics rebuilt out of the train crops (Trello: Experiment 11)
**Question:** does labelling with context help the student? E11a showed +0.06 label F1 on val / test crops when SAM 3
predicts on the full photo and the crop is cut out, but the official Crack500 release has no full train photos (its
`train.txt` lists the 1896 crops only). Each crop name holds its position in the photo (`<photo>_<x>_<y>`, checked on the
50 val photos), so each train photo is rebuilt in part from its own crops (median 75% of the crops' bounding box,
uncovered cells filled with the photo's mean colour) and SAM 3 labels the mosaic.

* **Step 1, mosaics** (`scripts/e11_mosaic.py build`, images only): 250 train and 50 val mosaics.
* **Step 2, maps:** SAM 3 text "crack" on the mosaics, pinned as in E10/E11 (`sam3@31cb7e6`, revision `3c879f3`,
  cutoff 0.05), then cut back into one map per crop.
* **Step 3, val check (reported, no selection):** mosaic maps against crop maps on the 348 val crops at the frozen
  threshold 0.20, paired over photos. The crop maps must reproduce E10's F1 0.728 first.
* **Step 4, labels (no GT):** `e11_labels.py generate`, settings fixed from E11b: 50 px components, crops with an empty
  label dropped. The crop-map labels must equal E11b's `min50_drop` set (same SHA-256). Train audit of both, paired
  (reported only).
* **Step 5, students** (E11 recipe, one T4 each): mosaic labels, seeds 0 and 1.
* **Step 6, shared protocol:** the two new students next to E11b's `min50_drop` seed 0 (crop labels, same recipe and
  seed: **the main comparison, only the labels differ**), R0 and R1 (3 seeds); paired differences with 95% intervals.

**Attach:** `distill-datasetforme`, `crackdistill-students`, and the output of the **E11b** notebook (its
`runs/eval/sam3_text_crack/` crop maps and `results/e11_min50_drop_s0_best.pt`). **Secret:** `HF_TOKEN`.
**Accelerator:** GPU T4 x2, Internet on. **Time:** ~3 h (setup ~15 min, maps ~15 min, training ~2 h, scoring ~20 min).
**Download:** `e11c_eval.zip`."""

E11B_DROP_SHA = "e14340d1d87c29834d5a7208e9ebaf0b39a3a696f19bf4df568a5f7e2dbdbfe0"   # E11b min50_drop labels


def e11c_cells():
    """Steps 1-6 of E11c (after the shared environment, file and dataset cells)."""
    from scripts.build_teacher_notebooks import E10_FROZEN, E10_VAL, GPU_RUN, RUN, SAM3_COMMIT, SAM3_ENV, SAM3_HF_REVISION
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    assert env != SAM3_ENV
    thr = E10_FROZEN["valcrop"]
    files = ["sam2_teacher_finetune", "sam_bakeoff", "crack_eval", "e11_labels", "e11_mosaic", "train_student"]
    writes = [make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files]
    setup = "!pip install -q scikit-image\nimport json, sys, subprocess\nfrom pathlib import Path\nsys.path.insert(0, '.')\n" \
            "CRACK500 = Path('data/datasets/crack500').resolve()\n" \
            "assert (CRACK500 / 'traincrop').exists(), '[FATAL] attach distill-datasetforme'\n" + RUN + "\n" + env + "\n" + GPU_RUN
    step1 = f"""# ── Step 1: inputs from E11b, then the mosaics (images only, no masks) ──
assert HF_OK, "[STOP] no access to facebook/sam3: attach the HF_TOKEN secret to this notebook and re-run"
THR = {thr}
REV = "{SAM3_HF_REVISION}"
inp = Path("/kaggle/input")
def find_dir(tail):
    hits = sorted(d for d in inp.rglob(tail.split("/")[-1]) if d.is_dir() and d.as_posix().endswith(tail))
    return hits[0] if hits else None
CROPMAPS = {{sp: find_dir(f"runs/eval/sam3_text_crack/{{sp}}") for sp in ("valcrop", "traincrop")}}
DROP0 = sorted(inp.rglob("e11_min50_drop_s0_best.pt"))
if not (DROP0 and all(CROPMAPS.values())):          # fall back to the E11b archive if the output folders are not there
    zips = sorted(inp.rglob("e11b_eval.zip"))
    if zips:
        !unzip -q -o "{{zips[0]}}" 'runs/eval/sam3_text_crack/*' 'results/e11_min50_drop_s0_best.pt' -d e11b_in
        CROPMAPS = {{sp: Path(f"e11b_in/runs/eval/sam3_text_crack/{{sp}}") for sp in ("valcrop", "traincrop")}}
        DROP0 = [Path("e11b_in/results/e11_min50_drop_s0_best.pt")]
        print(f"[E11b] taken from {{zips[0]}}")
assert DROP0 and all(CROPMAPS.values()), "[FATAL] attach the output of the E11b notebook (crop maps + e11_min50_drop_s0_best.pt)"
for sp, n in (("valcrop", 348), ("traincrop", 1896)):
    got = len(list(CROPMAPS[sp].glob("*.png")))
    assert got == n, f"[FATAL] {{CROPMAPS[sp]}}: {{got}} crop maps, expected {{n}}"
print("[E11b] crop maps", {{k: str(v) for k, v in CROPMAPS.items()}}, "\\n[E11b] drop seed 0:", DROP0[0])
from scripts.e11_mosaic import build, cut, compare, labels
MOS, MOSMAPS, CUT = Path("runs/mosaic"), Path("runs/mosaic_maps"), Path("runs/eval/sam3_text_mosaic")
for sp in ("valcrop", "traincrop"):
    m = build(CRACK500 / sp, MOS / sp)
    cov = sorted(v["coverage"] for v in m["layout"].values())
    print(f"[mosaic] {{sp}}: {{m['photos']}} photos from {{m['crops']}} crops, coverage of the bounding box median {{cov[len(cov) // 2]:.2f}}, min {{cov[0]:.2f}}")
assert json.loads((MOS / "traincrop" / "layout.json").read_text())["crops"] == 1896"""
    step2 = """# ── Step 2: SAM 3 text maps of the mosaics (one process per GPU), cut back into one map per crop ──
def mosaic_predict(sp):
    def worker(g):
        log = Path(f"runs/logs/mosaic_{sp}_gpu{g}.log")
        cmd = (f"CUDA_VISIBLE_DEVICES={g} {PY3} scripts/e11_mosaic.py predict --mosaics {MOS / sp} --out {MOSMAPS / sp} "
               f"--sam3-revision {REV} --shard {g}/{NGPU} > {log} 2>&1")
        t0 = time.time()
        ok = subprocess.run(cmd, shell=True).returncode == 0
        print(f"[gpu{g}] {'done' if ok else 'FAILED'} mosaics/{sp} in {(time.time() - t0) / 60:.1f} min", flush=True)
        if not ok:
            FAILED.append(cmd)
            print(log.read_text()[-3000:], flush=True)
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
    [t.start() for t in ts]
    [t.join() for t in ts]
for sp in ("valcrop", "traincrop"):
    mosaic_predict(sp)
    assert not FAILED, FAILED
    c = cut(MOS / sp, MOSMAPS / sp, CUT / sp)
    print(f"[cut] {sp}: {c['crops']} crop maps from {c['mosaics']} mosaics, {c['ms_per_mosaic']:.0f} ms per mosaic, "
          f"revision {c['hf_revision']}")"""
    step3 = f"""# ── Step 3: val check, mosaic maps vs crop maps on the same 348 val crops, frozen threshold (reported, no selection) ──
RES = Path("/kaggle/working/results")
RES.mkdir(parents=True, exist_ok=True)
vc = compare(CROPMAPS["valcrop"], CUT / "valcrop", CRACK500 / "valcrop", THR, RES / "e11c_val_maps.json")
print(f"[val maps] crop F1 {{vc['a']['f1']:.3f}} (E10 {E10_VAL['valcrop']:.3f})   mosaic F1 {{vc['b']['f1']:.3f}}")
assert abs(vc["a"]["f1"] - {E10_VAL['valcrop']}) < 0.01, "[STOP] the crop maps do not reproduce E10"
for k, v in vc["paired_b_minus_a"].items():
    print(f"  {{k:<15}} {{vc['b'][k]:.3f}} - {{vc['a'][k]:.3f}} = {{v['diff']:+.3f}} [{{v['ci95'][0]:+.3f}}, {{v['ci95'][1]:+.3f}}]")
print("  (E11a, full val photos instead of mosaics: F1 +0.058 [+0.030, +0.090])")"""
    step4 = f"""# ── Step 4: labels from the maps only (settings fixed from E11b: 50 px, empty crops dropped); train audit reported only ──
from scripts.e11_labels import generate, audit, dataset
LAB = Path("runs/labels")
gen = {{"crop_min50_drop": generate(CROPMAPS["traincrop"], CRACK500 / "traincrop", THR, 50, "drop", LAB / "crop_min50_drop"),
       "mosaic_min50_drop": generate(CUT / "traincrop", CRACK500 / "traincrop", THR, 50, "drop", LAB / "mosaic_min50_drop")}}
for n, g in gen.items():
    print(f"[generate] {{n}}: " + json.dumps({{k: v for k, v in g.items() if k != "maps_meta"}}))
assert gen["crop_min50_drop"]["labels_sha256"] == "{E11B_DROP_SHA}", "[STOP] the crop labels differ from E11b's min50_drop"
AUD = {{n: audit(LAB / n, CRACK500 / "traincrop") for n in gen}}
for n, a in AUD.items():
    print(f"[audit, train, reported only] {{n:<17}} F1 {{a['f1']:.3f}}  P {{a['precision']:.3f}}  R {{a['recall']:.3f}}  thin R {{a['thin_recall']:.3f}}  "
          f"empty labels {{a['empty_label_crops']}} (holding {{a['gt_pixels_in_empty_label_crops']:.1%}} of the GT pixels)")
tl = labels(LAB / "crop_min50_drop", LAB / "mosaic_min50_drop", CRACK500 / "traincrop", RES / "e11c_train_labels.json")
for k, v in tl["paired_b_minus_a"].items():
    print(f"  train labels, mosaic - crop {{k:<15}} {{v['diff']:+.3f}} [{{v['ci95'][0]:+.3f}}, {{v['ci95'][1]:+.3f}}]")"""
    step5 = """# ── Step 5: students on the mosaic labels, seeds 0 and 1 (one T4 each, E11 recipe) ──
DS = dataset(LAB / "mosaic_min50_drop", "data/datasets/crack500_yolo", "data/datasets/e11c_mosaic_min50_drop")
print(f"[dataset] {DS}")
def train_pair(jobs):
    def worker(g, name, data, seed):
        log = Path(f"runs/logs/train_{name}.log")
        t0 = time.time()
        ok = subprocess.run(f"CUDA_VISIBLE_DEVICES={g} python scripts/train_student.py --data {data} --name {name} "
                            f"--seed {seed} --out {RES} > {log} 2>&1", shell=True).returncode == 0
        print(f"[gpu{g}] {'done' if ok else 'FAILED'} {name} in {(time.time() - t0) / 3600:.2f} h", flush=True)
        if not ok:
            FAILED.append(name)
            print(log.read_text()[-3000:], flush=True)
    ts = [threading.Thread(target=worker, args=(g, *j)) for g, j in enumerate(jobs)]
    [t.start() for t in ts]
    [t.join() for t in ts]
train_pair([("e11c_mosaic_drop_s0", DS["yaml"], 0), ("e11c_mosaic_drop_s1", DS["yaml"], 1)])
assert not FAILED, FAILED
for p in sorted(RES.glob("e11c_mosaic_drop_s*.json")):
    print(p.read_text())"""
    step6 = """# ── Step 6: shared protocol; main comparison: mosaic labels vs crop labels, same recipe and seed ──
import pandas as pd, shutil
from scripts.crack_eval import paired_metrics_ci, read_per_image_csv
pd.set_option("display.width", 250)
M = {n: json.loads((RES / f"{n}.json").read_text())["best_pt"] for n in ("e11c_mosaic_drop_s0", "e11c_mosaic_drop_s1")}
M["e11_min50_drop_s0"] = str(DROP0[0])
STU = {q.stem: q for q in inp.rglob("*.pt") if q.stem in ("R0_s0", "R1_s0", "R1_s1", "R1_s2")}
M.update({k: str(v) for k, v in sorted(STU.items())})
print("[models]", json.dumps(M, indent=1))
SPLITS = ("valcrop", "testcrop", "valdata", "testdata")
predict_all([("python", f"--model yolo --weights {w}", n, sp, "auto") for n, w in M.items() for sp in SPLITS])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out runs/eval --models {' '.join(M)}")
s = json.loads(Path("runs/eval/summary.json").read_text())
rows = [{"model": n, **{f"{sp} F1": s[n]["splits"][sp]["val_tuned"]["f1"] for sp in SPLITS},
         "test crops thin R": s[n]["splits"]["testcrop"]["val_tuned"]["thin_recall"],
         "test crops P": s[n]["splits"]["testcrop"]["val_tuned"]["precision"],
         "val mAP50": json.loads((RES / f"{n}.json").read_text())["val_mask_mAP50"] if (RES / f"{n}.json").exists() else None}
        for n in M]
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
df.to_csv(RES / "e11c_table.csv", index=False)
for a_, b_ in (("e11_min50_drop_s0", "e11c_mosaic_drop_s0"), ("e11c_mosaic_drop_s0", "e11c_mosaic_drop_s1")):
    run(f"python scripts/crack_eval.py compare --out runs/eval --a {a_} --b {b_} --split testcrop testdata")
def rows_of(n, sp):
    return read_per_image_csv(Path("runs/eval") / n / sp / f"per_image_thr{s[n]['splits'][sp]['val_tuned']['threshold']:.2f}.csv")
def pooled_rows(names, sp):
    per = [rows_of(n, sp) for n in names]
    assert all([r["stem"] for r in p] == [r["stem"] for r in per[0]] for p in per)
    return [{k: (sum(r[k] for r in rs) if k not in ("stem", "parent") else rs[0][k]) for k in rs[0]} for rs in zip(*per)]
MOSAIC = ["e11c_mosaic_drop_s0", "e11c_mosaic_drop_s1"]
REFS = {"R0_s0": ["R0_s0"], "R1_3seeds": [n for n in ("R1_s0", "R1_s1", "R1_s2") if n in M]}
pooled = {}
for ref, names in REFS.items():
    if not names or not all(n in M for n in names):
        continue
    for sp in ("testcrop", "testdata"):
        ra, rb = pooled_rows(names, sp), pooled_rows(MOSAIC, sp)
        d = paired_metrics_ci(ra, rb, [r["parent"] for r in ra])
        pooled[f"{ref}_vs_mosaic2seeds_{sp}"] = d
        print(f"[pooled] mosaic (2 seeds) - {ref} on {sp}: F1 {d['f1']['diff']:+.3f} [{d['f1']['ci95'][0]:+.3f}, {d['f1']['ci95'][1]:+.3f}]  "
              f"P {d['precision']['diff']:+.3f}  thin R {d['thin_recall']['diff']:+.3f}")
(RES / "e11c_pooled.json").write_text(json.dumps(pooled, indent=1) + "\\n")
json.dump({"generate": gen, "audit_train": AUD}, open(RES / "e11c_labels.json", "w"), indent=1)
for n in MOSAIC:
    shutil.copy(M[n], RES / f"{n}_best.pt")
!zip -qr e11c_eval.zip results runs/labels runs/eval runs/logs runs/mosaic/*/layout.json -x 'runs/eval/R*/*.png' 'runs/eval/e11*/*.png' 'runs/labels/*/labels/*' && ls -lh e11c_eval.zip
print("Failed:", FAILED or "none")"""
    return writes + [make_cell("code", setup), make_cell("code", step1), make_cell("code", step2), make_cell("code", step3),
                     make_cell("code", step4), make_cell("code", step5), make_cell("code", step6)]


def e11c_notebook():
    """E11c: the shared environment, file and dataset cells of the training notebooks, then e11c_cells()."""
    nb = generate_training_notebook("sam3_text_p0", "E11c", "E11c", CFG, seed=0, prompt_type="none", arm="sam3_text_p0")
    cells = []
    for c in nb["cells"]:
        cells.append(c)
        if "".join(c["source"]).startswith("# ── Step 2"):
            break
    else:
        raise AssertionError("Step 2 cell not found")
    cells[0] = make_cell("markdown", E11C_INTRO)
    nb["cells"] = cells + e11c_cells()
    return nb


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
| `E11b_labels_filters_seeds` | E11 labels again (generation separate from the GT audit), val filter study, E11 seeds 1-2, empty-drop and filter variants | `distill-datasetforme`, `crackdistill-students`, E11 output + secret `HF_TOKEN`, GPU T4 x2 | ~7 h |
| `E11c_mosaic_context_labels` | SAM 3 text labels from photo mosaics rebuilt out of the train crops (context), empty crops dropped, seeds 0-1, vs E11b's crop-label student | `distill-datasetforme`, `crackdistill-students`, E11b output + secret `HF_TOKEN`, GPU T4 x2 | ~3 h |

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
    path = OUT / "E11b_labels_filters_seeds.ipynb"
    path.write_text(json.dumps(e11b_notebook(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    path = OUT / "E11c_mosaic_context_labels.ipynb"
    path.write_text(json.dumps(e11c_notebook(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
    (OUT / "README.md").write_text(README)


if __name__ == "__main__":
    main()
