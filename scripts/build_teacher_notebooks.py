#!/usr/bin/env python3
"""
Build the teacher notebooks in teacher_notebooks/ (separate from the student training notebooks).

  T0_sam_bakeoff.ipynb            zero-shot SAM 2.1 (4 sizes) and SAM 1 (3 sizes) on val, same box prompts
  T1_sam2_teacher_finetune.ipynb  SAM 2.1 zero-shot -> fine-tune decoder on cracks -> gate (val F1 > 0.80) -> re-cache logits
  T2_sam3_zeroshot.ipynb          SAM 3 zero-shot with the text prompt "crack", same metrics (bake-off; optional)
  E6_zero_shot_sam1_sam2_sam3.ipynb   Trello "Experiment 6": SAM 1 / 2.1 / 3 zero-shot under scripts/crack_eval.py
  E7_finetuned_sam2_eval.ipynb        Trello "Experiment 7": zero-shot vs 10% / 25% / 100% fine-tuned SAM 2.1 Large
  E10_sam3_text_test.ipynb            Trello "Experiment 10": frozen SAM 3 text prompt "crack" on the test crops and photos
  DT1_sam2_direct_vs_tiled.ipynb      Trello "Direct vs Tiled Inference": SAM 2.1 Large (zero-shot, 25%, 100%), photos
  DT2_sam3_direct_vs_tiled.ipynb      Trello "Direct vs Tiled Inference": SAM 3 text "crack" (and optionally SAM 3 box)
  DT3_sam3_box_direct_vs_tiled.ipynb  the same for SAM 3 box prompts (pinned as E10)
  E11a_context_comparison.ipynb       Trello "Experiment 11", first step: SAM 3 text on the crop vs on the full photo,
                                      scored on the same crops from the saved E10 / DT2 maps (CPU only)
  E8_sam3_box_finetune.ipynb          Trello "Experiment 8": SAM 3 box mode fine-tuned with the SAM 2.1 recipe (frozen
                                      backbone, cached features), smoke test first, then the shared protocol
  RS_rescore_archives.ipynb           Trello "Segmentation Metrics": re-score the saved E6 / E6b / E7 / E10 maps with the
                                      current checks (CPU only, no inference) and recover the E6 overlays

Usage: python scripts/build_teacher_notebooks.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.build_final_notebooks import make_cell, make_nb

OUT = ROOT / "teacher_notebooks"
GATE_F1 = 0.80
SPLITS = {"traincrop": 1896, "valcrop": 348, "testcrop": 1124}

DOWNLOAD = '# SAM 2.1 checkpoint (~900 MB). A failed download leaves an empty file, so check the size and fall back to the HF hub.\nimport shutil\nckpt = Path("checkpoints/sam2_hiera_large.pt")\nckpt.parent.mkdir(exist_ok=True)\nif not ckpt.exists() or ckpt.stat().st_size < 8e8:\n    ckpt.unlink(missing_ok=True)\n    !wget -nv https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -O {ckpt}\nif not ckpt.exists() or ckpt.stat().st_size < 8e8:\n    from huggingface_hub import hf_hub_download\n    ckpt.unlink(missing_ok=True)\n    shutil.copy(hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"), ckpt)\nassert ckpt.stat().st_size > 8e8, f"[FATAL] SAM 2.1 checkpoint download failed ({ckpt.stat().st_size} bytes)"\nprint(f"[Teacher] checkpoint {ckpt} {ckpt.stat().st_size / 1e6:.0f} MB")\n'

teacher_code = (ROOT / "scripts/sam2_teacher_finetune.py").read_text()

LINK = f"""# ── Link raw Crack500 (the folder holding traincrop/ valcrop/ testcrop/ with .jpg + .png masks) ──
import os, json, sys
from pathlib import Path
sys.path.insert(0, ".")
raw = sorted(Path(r) for r, d, f in os.walk("/kaggle/input", followlinks=True) if "traincrop" in d)
assert raw, "[FATAL] raw Crack500 (a folder containing traincrop/) not found in /kaggle/input: attach distill-datasetforme"
CRACK500 = raw[0]
counts = {{s: len(list((CRACK500 / s).glob("*.jpg"))) for s in {list(SPLITS)!r}}}
print(f"[Dataset] {{CRACK500}} {{counts}}")
assert counts == {SPLITS!r}, f"[FATAL] not the canonical Crack500 crops: {{counts}}"
"""


def t0():
    return make_nb([
        make_cell("markdown", """# T0: teacher bake-off, SAM models of different sizes (zero-shot)
Which SAM is the best teacher before any fine-tuning? Every model gets the same box prompts (one box per GT component)
on the 348 Crack500 val crops, and its masks are compared with the GT.

* **SAM 2.1:** tiny, small, base_plus, large. **SAM 1:** ViT-B, ViT-L, ViT-H. (SAM 3 is in T2; it needs a separate install.)
* **Metrics:** pixel precision / recall / F1, mean IoU, thin-crack recall, parameters, ms per image.
* **Next:** fine-tune the best one (T1) and compare it with its zero-shot version.

**Attach:** `distill-datasetforme`. **GPU:** T4. **Time:** ~20 min. **Download:** `runs/teacher_bakeoff/bakeoff_valcrop.json`."""),
        make_cell("code", """!mkdir -p scripts checkpoints runs
!pip install -q SAM-2 || pip install -q git+https://github.com/facebookresearch/sam2.git
!pip install -q segment-anything || pip install -q git+https://github.com/facebookresearch/segment-anything.git"""),
        make_cell("code", f"%%writefile scripts/sam2_teacher_finetune.py\n{teacher_code}"),
        make_cell("code", f"%%writefile scripts/sam_bakeoff.py\n{(ROOT / 'scripts/sam_bakeoff.py').read_text()}"),
        make_cell("code", LINK),
        make_cell("code", """!python scripts/sam_bakeoff.py --crack500 {CRACK500} --split valcrop --out runs/teacher_bakeoff"""),
    ])


def t1():
    return make_nb([
        make_cell("markdown", f"""# T1: SAM 2.1 teacher, zero-shot vs crack fine-tuned
Is the teacher better than the student? KD can only help if it is.

1. **Zero-shot** SAM 2.1 Hiera-L on Crack500 val crops, box-prompted per GT component (exactly how the KD logits were made).
2. **Fine-tune** the mask decoder + prompt encoder on the 1896 train crops (image encoder frozen, 6 epochs, flips, box jitter),
   keep the epoch with the best val pixel F1.
3. **Gate:** fine-tuned val pixel F1 must be **> {GATE_F1}** (student is ~0.73). Test crops are scored once, for the report.
4. **If the gate passes:** re-cache the train logits with the fine-tuned teacher (`teacher_logits_ft.zip`, same format as before).

**Attach:** `distill-datasetforme` (raw Crack500). **GPU:** T4. **Time:** ~1.5–2 h.
**Download from Output:** `teacher_ft/` (history.json, eval_*.json, sam2_crack_decoder.pt) and `teacher_logits_ft.zip` if written."""),
        make_cell("code", """!mkdir -p scripts checkpoints runs
!pip install -q SAM-2 || pip install -q git+https://github.com/facebookresearch/sam2.git
!nvidia-smi --query-gpu=name,memory.total --format=csv"""),
        make_cell("code", "from pathlib import Path\n" + DOWNLOAD),
        make_cell("code", f"%%writefile scripts/sam2_teacher_finetune.py\n{teacher_code}"),
        make_cell("code", LINK),
        make_cell("code", """# ── Step 1: zero-shot teacher on val ──
!python scripts/sam2_teacher_finetune.py eval --crack500 {CRACK500} --split valcrop --out runs/teacher_ft"""),
        make_cell("code", """# ── Step 2: fine-tune decoder + prompt encoder (best val F1 kept) ──
!python scripts/sam2_teacher_finetune.py finetune --crack500 {CRACK500} --out runs/teacher_ft --epochs 6 --lr 1e-4"""),
        make_cell("code", """# ── Step 3: score both teachers on test once (report only; selection used val) ──
W = "runs/teacher_ft/sam2_crack_decoder.pt"
!python scripts/sam2_teacher_finetune.py eval --crack500 {CRACK500} --split valcrop --weights {W} --out runs/teacher_ft
!python scripts/sam2_teacher_finetune.py eval --crack500 {CRACK500} --split testcrop --out runs/teacher_ft
!python scripts/sam2_teacher_finetune.py eval --crack500 {CRACK500} --split testcrop --weights {W} --out runs/teacher_ft"""),
        make_cell("code", f"""# ── Gate + summary ──
import pandas as pd
rows = {{p.stem.replace("eval_", ""): json.loads(p.read_text()) for p in sorted(Path("runs/teacher_ft").glob("eval_*.json"))}}
df = pd.DataFrame(rows).T[["images", "precision", "recall", "f1", "mean_iou", "thin_recall"]]
print(df.to_string(float_format=lambda x: f"{{x:.3f}}"))
print(pd.DataFrame(json.loads(Path("runs/teacher_ft/history.json").read_text())).to_string(float_format=lambda x: f"{{x:.3f}}"))
ft_val_f1 = rows["sam2_crack_decoder_valcrop"]["f1"]
GATE_PASSED = ft_val_f1 > {GATE_F1}
print(f"\\n[Gate] fine-tuned teacher val pixel F1 = {{ft_val_f1:.3f}} -> {{'PASS: re-cache logits and run KD' if GATE_PASSED else 'FAIL: teacher not clearly better than the student (~0.73); KD on this teacher is not worth running'}}")"""),
        make_cell("code", """# ── Step 4 (only if the gate passed): re-cache train logits with the fine-tuned teacher ──
if GATE_PASSED:
    !python scripts/sam2_teacher_finetune.py logits --crack500 {CRACK500} --weights {W} --out teacher_logits_ft
    n = len(list(Path("teacher_logits_ft").glob("crack500_*_logits.npy")))
    print(f"[Logits] {n} files (old cache: 1896 Crack500 train crops)")
    !cd teacher_logits_ft/.. && zip -qr teacher_logits_ft.zip teacher_logits_ft && ls -lh teacher_logits_ft.zip
else:
    print("[Logits] skipped: gate failed")"""),
    ])


def t2():
    return make_nb([
        make_cell("markdown", """# T2: SAM 3 zero-shot (teacher bake-off, optional)
SAM 3 segments by concept: the text prompt `"crack"` returns all crack instances, **no GT boxes needed**
(so it is a harder setting than T1's box prompts, but it is what pseudo-labelling unlabelled images would use).
Same metrics and val crops as T1, at several score thresholds.

**Before running:** request access to `facebook/sam3` on Hugging Face, then add a Kaggle secret `HF_TOKEN`
(Add-ons → Secrets). **Attach:** `distill-datasetforme`. **GPU:** T4. **Time:** ~20 min.
SAM 3 is new; if the install or API differs, the error will be in the first two cells. Send it back and I will fix it."""),
        make_cell("code", """!mkdir -p scripts runs
!pip install -q git+https://github.com/facebookresearch/sam3.git
!pip install -q einops decord pycocotools"""),
        make_cell("code", f"%%writefile scripts/sam2_teacher_finetune.py\n{teacher_code}"),
        make_cell("code", LINK),
        make_cell("code", """# ── Load SAM 3 ──
import torch, numpy as np, torch.nn.functional as F
from PIL import Image
from huggingface_hub import login
from kaggle_secrets import UserSecretsClient
login(UserSecretsClient().get_secret("HF_TOKEN"))
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.05)"""),
        make_cell("code", """# ── Zero-shot val: text prompt, union of instances above each score threshold ──
from scripts.sam2_teacher_finetune import pairs, read_pair, new_acc, accumulate, summarize
PROMPTS, THRESH = ("crack", "pavement crack"), (0.1, 0.2, 0.3, 0.5)
acc = {(p, t): new_acc() for p in PROMPTS for t in THRESH}
for i, (img_path, mask_path) in enumerate(pairs(CRACK500 / "valcrop"), 1):
    img, gt = read_pair(img_path, mask_path)
    state = processor.set_image(Image.fromarray(img))
    for p in PROMPTS:
        out = processor.set_text_prompt(state=state, prompt=p)
        scores = torch.as_tensor(out["scores"]).float().flatten().cpu()
        m = torch.as_tensor(out["masks"]).float().cpu()
        m = m.reshape(len(scores), 1, *m.shape[-2:]) if len(scores) else torch.zeros(0, 1, *gt.shape)
        if m.shape[-2:] != gt.shape:
            m = F.interpolate(m, size=gt.shape, mode="bilinear")
        m = m[:, 0] > 0.5
        for t in THRESH:
            keep = m[scores >= t]
            accumulate(acc[(p, t)], keep.any(0).numpy() if len(keep) else np.zeros(gt.shape, bool), gt)
    if i % 50 == 0:
        print(f"  {i} images", flush=True)

import pandas as pd
res = {f"{p} @ {t}": summarize(a) for (p, t), a in acc.items()}
df = pd.DataFrame(res).T[["images", "precision", "recall", "f1", "mean_iou", "thin_recall"]]
print(df.to_string(float_format=lambda x: f"{x:.3f}"))
Path("runs/teacher_sam3").mkdir(parents=True, exist_ok=True)
Path("runs/teacher_sam3/eval_sam3_valcrop.json").write_text(json.dumps(res, indent=2) + "\\n")
print("Compare against T1's zero-shot SAM 2 row (box prompts) and the gate (val F1 > 0.80).")"""),
    ])


EVAL_FILES = ["sam2_teacher_finetune", "sam_bakeoff", "crack_eval", "make_train_subset"]
EVAL_INSTALL = """!mkdir -p scripts checkpoints runs
!pip install -q SAM-2 || pip install -q git+https://github.com/facebookresearch/sam2.git
!pip install -q segment-anything scikit-image
!nvidia-smi --query-gpu=name,memory.total --format=csv"""
PHOTO_CHECK = """
photos = {s: len(list((CRACK500 / s).glob("*_mask.png"))) for s in ("valdata", "testdata")}
print(f"[Dataset] full photos {photos}")
assert photos == {"valdata": 50, "testdata": 200}, f"[FATAL] full-resolution photos missing: {photos}"
"""
# Zero-shot val pixel F1 from T0 (same box prompts, mask = logit > 0): used only when the protocol matches
T0_F1 = {"sam1_vit_b": 0.396, "sam1_vit_l": 0.396, "sam1_vit_h": 0.394, "sam2.1_tiny": 0.498, "sam2.1_small": 0.490,
         "sam2.1_base_plus": 0.506, "sam2.1_large": 0.518}
SAM3_PROMPTS = ["crack", "road crack", "pavement crack"]

RUN = """import subprocess, sys
FAILED = []
def run(cmd):
    \"\"\"Run one crack_eval command; a failing model is reported and skipped, never silently.\"\"\"
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        FAILED.append(cmd)
        print(f"[FAILED] exit {r.returncode}: {cmd}", flush=True)
    return r.returncode == 0
"""


# SAM 3 always gets its own Python 3.12 env: installing it into the kernel downgraded numpy (E6, 2026-11-24) and broke
# pandas in the same session. crack_eval.py predict runs there; scoring stays in the kernel.
SAM3_ENV = """# ── SAM 3 in its own Python 3.12 environment (keeps the kernel's numpy and torch untouched) ──
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("[SAM3] HF_TOKEN loaded from Kaggle secrets")
except Exception as e:
    print(f"[SAM3] no HF_TOKEN secret ({type(e).__name__}): SAM 3 checkpoints are gated and will not download")
# Check access now (one small file) instead of failing an hour later inside a script.
try:
    from huggingface_hub import hf_hub_download
    hf_hub_download("facebook/sam3", "config.json", revision="3c879f39826c281e95690f02c7821c4de09afae7",
                    token=os.environ.get("HF_TOKEN"))
    HF_OK = True
    print("[SAM3] access to facebook/sam3 confirmed")
except Exception as e:
    HF_OK = False
    print(f"[SAM3] NO ACCESS to facebook/sam3 ({type(e).__name__}). Fix: Add-ons -> Secrets -> tick HF_TOKEN for THIS "
          "notebook (secrets are per notebook), and the token's account must have access granted on the model page.")
PY3 = "/tmp/sam3env/bin/python"
run("pip install -q uv && uv venv /tmp/sam3env --python 3.12 -q")
run(f"uv pip install -q --python {PY3} torch torchvision")
run(f"uv pip install -q --python {PY3} 'git+https://github.com/facebookresearch/sam3.git' opencv-python-headless pillow huggingface_hub 'setuptools<75' einops pycocotools psutil scikit-image scipy")  # imported by sam3 but not declared (checked in a fresh env)
assert run(f"{PY3} -c \\"import torch, sam3; print('[SAM3] torch', torch.__version__, 'cuda', torch.cuda.is_available()); assert torch.cuda.is_available()\\""), "[FATAL] SAM 3 environment"
"""


def writefiles():
    return [make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in EVAL_FILES]


def e6():
    zs = [*T0_F1]
    return make_nb([
        make_cell("markdown", f"""# E6: SAM 1 vs SAM 2.1 vs SAM 3, zero-shot (Trello: Experiment 6)
Every model is run on the **same Crack500 validation images** and scored by the **same script**
(`scripts/crack_eval.py`, Trello: Segmentation Metrics).

* **Box prompts** (one box per GT component >= 50 px): SAM 1 ViT-B / L / H, SAM 2.1 Tiny / Small / Base+ / Large, SAM 3.
* **Text prompt** (no boxes, no GT): SAM 3 with {", ".join(repr(p) for p in SAM3_PROMPTS)}. The prompt and the threshold are
  chosen on the validation crops, and this mode is reported separately from the box-prompted comparison.
* **Splits:** 348 val crops and the 50 full-resolution val photos, reported separately.
* **Metrics:** precision, recall, F1 (Dice), IoU, mIoU, mean Dice, clDice, boundary F-score, thin-crack recall;
  at the fixed threshold 0.5 and at each model's threshold chosen on val. Per-image CSVs and the probability maps are saved.
* Crack500 has no crack-free crops, so false positives on crack-free pavement cannot be measured here.

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN` (Add-ons, Secrets) with access granted to `facebook/sam3` on
Hugging Face; without it the SAM 3 rows fail and everything else still runs. **GPU:** T4. **Time:** ~1.5 h.
**Download:** `e6_eval.zip`."""),
        make_cell("code", EVAL_INSTALL),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + f"""
# ── SAM 1 and SAM 2.1, box prompts ──
for m in {zs!r}:
    for split in ("valcrop", "valdata"):
        run(f"python scripts/crack_eval.py predict --model {{m}} --name {{m}} --split {{split}} --crack500 {{CRACK500}} --out runs/eval")"""),
        make_cell("code", SAM3_ENV),
        make_cell("code", f"""# ── SAM 3: box prompts, then the text prompts (chosen on val crops) ──
for split in ("valcrop", "valdata"):
    run(f"{{PY3}} scripts/crack_eval.py predict --model sam3_box --name sam3_box --split {{split}} --crack500 {{CRACK500}} --out runs/eval")
PROMPTS = {SAM3_PROMPTS!r}
text_names = []
for p in PROMPTS:
    name = "sam3_text_" + p.replace(" ", "_")
    if run(f"{{PY3}} scripts/crack_eval.py predict --model sam3_text --prompt '{{p}}' --name {{name}} --split valcrop --crack500 {{CRACK500}} --out runs/eval"):
        text_names.append(name)
if text_names:
    run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(text_names)}}")
    s = json.loads(Path("runs/eval/summary.json").read_text())
    BEST_TEXT = max(text_names, key=lambda n: s[n]["splits"]["valcrop"]["val_tuned"]["f1"])
    print(f"[SAM3 text] best prompt on val crops: {{BEST_TEXT}}")
    p = PROMPTS[[("sam3_text_" + q.replace(" ", "_")) for q in PROMPTS].index(BEST_TEXT)]
    run(f"{{PY3}} scripts/crack_eval.py predict --model sam3_text --prompt '{{p}}' --name {{BEST_TEXT}} --split valdata --crack500 {{CRACK500}} --out runs/eval")
else:
    BEST_TEXT = None"""),
        make_cell("code", f"""# ── Score everything with one protocol ──
run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval")
s = json.loads(Path("runs/eval/summary.json").read_text())

# Same protocol as T0 (box prompts, threshold 0.5): the val-crop F1 must reproduce it
T0 = {T0_F1!r}
for m, f1 in T0.items():
    if m in s:
        new = s[m]["splits"]["valcrop"]["fixed_0.5"]["f1"]
        print(f"[T0 check] {{m:<18}} T0 {{f1:.3f}}  now {{new:.3f}}  {{'OK' if abs(new - f1) < 0.01 else 'MISMATCH: protocols differ, do not compare'}}")

import pandas as pd
rows = []
for name, r in s.items():
    for split, e in r["splits"].items():
        m = e["val_tuned"] if "val_tuned" in e else e["fixed_0.5"]
        rows.append({{"model": name, "split": split, "prompt": e["meta"]["prompt"], "ms/img": e["meta"]["ms_per_image"],
                     **{{k: m[k] for k in ("threshold", "precision", "recall", "f1", "iou", "miou", "cldice", "boundary_f", "thin_recall")}}}})
df = pd.DataFrame(rows).sort_values(["split", "f1"], ascending=[True, False])
pd.set_option("display.width", 250)
print(df.to_string(index=False, float_format=lambda x: f"{{x:.3f}}"))
df.to_csv("runs/eval/e6_table.csv", index=False)

# Is SAM 3 worth fine-tuning? Box mode within 0.02 val F1 of SAM 2.1 Large (or better), or a useful text mode
f = lambda n: s[n]["splits"]["valcrop"]["val_tuned"]["f1"] if n in s else float("nan")
print(f"\\n[Decision] val-crop F1 (own threshold): SAM 2.1 Large {{f('sam2.1_large'):.3f}}, SAM 3 box {{f('sam3_box'):.3f}}, "
      f"SAM 3 text {{f(BEST_TEXT) if BEST_TEXT else float('nan'):.3f}}")
if "sam3_box" in s:
    print("[Decision] SAM 3 box is", "PROMISING: fine-tune it next" if f("sam3_box") >= f("sam2.1_large") - 0.02
          else "behind SAM 2.1 Large by more than 0.02: fine-tune only for the text-prompt use case")
print("Failed commands:", FAILED or "none")"""),
        make_cell("code", """# ── Visual examples (thin and branching cracks) and the output archive ──
panel = [m for m in ("sam1_vit_h", "sam2.1_large", "sam3_box", BEST_TEXT) if m and m in s]
run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --out runs/eval --models {' '.join(panel)} --n 10")
!cd runs && zip -qr ../e6_eval.zip eval && ls -lh ../e6_eval.zip"""),
    ])


def e7():
    return make_nb([
        make_cell("markdown", """# E7: standardized evaluation of the fine-tuned SAM 2.1 Large teachers (Trello: Experiment 7)
* **Teachers:** zero-shot, fine-tuned on 10% (201 crops, from R5b), on 25% (478 crops, from R2), and on 100% (1896 crops,
  fine-tuned here with the same recipe: decoder + prompt encoder, 10 epochs, best val F1 kept).
* **Held-out train crops:** the 10% subset is checked to lie inside the 25% subset, so the 1418 train crops outside the
  25% subset are unseen by the zero-shot, 10% and 25% teachers. All three are scored there with identical box prompts,
  threshold and metrics. The 100% teacher trained on them, so it is **not** scored there.
* **Official splits:** all four teachers on the 348 val and 1124 test crops and on the 50 / 200 full-resolution photos,
  with `scripts/crack_eval.py` (the same protocol as E6 and the YOLO students). Thresholds are chosen on val only.
* **Saved:** split manifests (stem lists + SHA-256), checkpoint hashes, per-image CSVs, probability maps, summary.json.

**Attach:** `distill-datasetforme`, the output of **R2 seed 0** (`r2-sam-labels-p25-seed0`) and of **R5b seed 0**
(`r5b-sam-labels-p10-seed0`). **GPU:** T4. **Time:** ~3 h (1.5 h of it is the 100% fine-tune). **Download:** `e7_eval.zip`."""),
        make_cell("code", EVAL_INSTALL),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", "from pathlib import Path\n" + DOWNLOAD),
        make_cell("code", """# ── Split manifests: the 10% and 25% subsets (whole photos, seed 0), nesting, and the 1418 held-out crops ──
import hashlib
from scripts.make_train_subset import parent_photo, select_photos
M = Path("runs/eval/manifests"); M.mkdir(parents=True, exist_ok=True)
train = sorted(p.stem for p in (CRACK500 / "traincrop").glob("*.jpg"))
subset = {}
for pct, exp in ((10, (25, 201, "f36b958206f0")), (25, (62, 478, "a6ec6eb8eeee"))):
    photos = select_photos(train, pct / 100, seed=0)
    stems = [t for t in train if parent_photo(t) in photos]
    sha = hashlib.sha256("\\n".join(stems).encode()).hexdigest()
    print(f"[Subset] {pct}%: {len(photos)} photos, {len(stems)} crops, sha256 {sha[:12]}")
    assert (len(photos), len(stems), sha[:12]) == exp, f"[FATAL] not the subset the teachers were trained on: {exp}"
    (M / f"train_photos{pct}.txt").write_text("".join(f"{t}\\n" for t in stems))
    subset[pct] = set(stems)
assert subset[10] <= subset[25], "[FATAL] the 10% subset is not inside the 25% subset"
heldout = [t for t in train if t not in subset[25]]
print(f"[Subset] 10% is inside 25%: OK. Held-out train crops (outside 25%): {len(heldout)}")
assert len(heldout) == 1418
(M / "train_heldout25.txt").write_text("".join(f"{t}\\n" for t in heldout))"""),
        make_cell("code", """# ── The fine-tuned decoders of R5b (10%) and R2 (25%), from the attached notebook outputs ──
from scripts.crack_eval import sha256
decs = sorted(Path("/kaggle/input").rglob("sam2_crack_decoder.pt"))
pick = lambda tag: [d for d in decs if tag in str(d)]
assert len(pick("p10")) == 1 and len(pick("p25")) == 1, f"[FATAL] attach the R5b seed-0 and R2 seed-0 outputs (one each): {decs}"
W = {"sam2_ft10": pick("p10")[0], "sam2_ft25": pick("p25")[0]}
for k, w in W.items():
    h = json.loads((w.parent / "history.json").read_text()) if (w.parent / "history.json").exists() else []
    best = max(h, key=lambda e: e.get("f1", 0)) if h else {}
    print(f"[Teacher] {k}: {w}  sha256 {sha256(w)[:12]}  best epoch {best.get('epoch')} val F1 {best.get('f1', float('nan')):.3f}")"""),
        make_cell("code", """# ── 100% teacher: same recipe on all 1896 train crops (best val F1 kept) ──
FT100 = Path("runs/teacher_ft100/sam2_crack_decoder.pt")
!python scripts/sam2_teacher_finetune.py finetune --crack500 {CRACK500} --out runs/teacher_ft100 --epochs 10
assert FT100.exists(), "[FATAL] the 100% fine-tune did not save a decoder: see the log above"
W["sam2_ft100"] = FT100
print(f"[Teacher] sam2_ft100: {FT100} sha256 {sha256(FT100)[:12]}")"""),
        make_cell("code", RUN + """
# ── Probability maps: held-out train crops (not the 100% teacher), then the official splits for all four ──
TEACHERS = {"sam2_zeroshot": None, **W}
for name, w in TEACHERS.items():
    wa = f"--weights {w}" if w else ""
    if name != "sam2_ft100":
        run(f"python scripts/crack_eval.py predict --model sam2.1_large {wa} --name {name} --split traincrop "
            f"--exclude-list {M}/train_photos25.txt --crack500 {CRACK500} --out runs/eval")
    for split in ("valcrop", "testcrop", "valdata", "testdata"):
        run(f"python scripts/crack_eval.py predict --model sam2.1_large {wa} --name {name} --split {split} --crack500 {CRACK500} --out runs/eval")
assert not FAILED, FAILED"""),
        make_cell("code", """# ── Score with one protocol and build the two tables ──
run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out runs/eval")
s = json.loads(Path("runs/eval/summary.json").read_text())
import pandas as pd
pd.set_option("display.width", 250)
cols = ["threshold", "precision", "recall", "f1", "iou", "miou", "cldice", "boundary_f", "thin_recall"]

# Table 1: the 1418 held-out train crops, identical prompts, threshold 0.5 (how the R2 / R5b labels were made)
t1 = pd.DataFrame({n: {k: s[n]["splits"]["traincrop"]["fixed_0.5"][k] for k in cols}
                   for n in ("sam2_zeroshot", "sam2_ft10", "sam2_ft25")}).T
for n in t1.index:
    assert s[n]["splits"]["traincrop"]["manifest"]["n"] == 1418, n
print("Held-out train crops (1418), threshold 0.5\\n" + t1.to_string(float_format=lambda x: f"{x:.3f}"))

# Table 2: official val / test crops and photos, threshold chosen on val
rows = [{"teacher": n, "split": sp, **{k: e["val_tuned"][k] for k in cols}}
        for n in TEACHERS for sp, e in s[n]["splits"].items() if sp != "traincrop"]
t2 = pd.DataFrame(rows).sort_values(["split", "teacher"])
print("\\nOfficial splits, threshold chosen on val\\n" + t2.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
t1.to_csv("runs/eval/e7_heldout_table.csv"); t2.to_csv("runs/eval/e7_official_table.csv", index=False)

# Manifests and checkpoint hashes in one file
man = {"subsets": {p.stem: {"n": len(p.read_text().split()), "sha256": hashlib.sha256("\\n".join(p.read_text().split()).encode()).hexdigest()}
                   for p in sorted(M.glob("*.txt"))},
       "teachers": {n: {"decoder": str(w) if w else None, "decoder_sha256": sha256(w) if w else None} for n, w in TEACHERS.items()},
       "base_checkpoint": {"path": "checkpoints/sam2_hiera_large.pt", "sha256": sha256("checkpoints/sam2_hiera_large.pt")},
       "splits": {n: {sp: e["manifest"] for sp, e in s[n]["splits"].items()} for n in TEACHERS}}
Path("runs/eval/e7_manifest.json").write_text(json.dumps(man, indent=1))
!cp -r runs/teacher_ft100 runs/eval/ && cd runs && zip -qr ../e7_eval.zip eval && ls -lh ../e7_eval.zip"""),
    ])


def e6b():
    """Rerun of E6's SAM 3 text-prompt part only (the box-prompt and SAM 1 / 2.1 rows of E6 are valid)."""
    return make_nb([
        make_cell("markdown", f"""# E6b: SAM 3 with a text prompt, zero-shot (rerun of the failed part of E6)
In E6 the SAM 3 text-prompt runs crashed (bfloat16 / float32 mismatch) and installing SAM 3 broke numpy in the kernel.
Both are fixed: the text mode now runs under autocast, as in Meta's example, and SAM 3 lives in its own Python 3.12 env.

* **Prompts:** {", ".join(repr(p) for p in SAM3_PROMPTS)}; the prompt and the threshold are chosen on the 348 val crops,
  then the chosen prompt is run on the 50 full val photos. No boxes and no GT are used to predict.
* **Same protocol as E6** (`scripts/crack_eval.py`). E6's numbers for comparison: SAM 2.1 Large val-crop F1 0.538,
  SAM 3 box 0.562 (thresholds chosen on val).

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN`. **GPU:** T4, Internet on. **Time:** ~1-1.5 h.
**Download:** `e6b_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + SAM3_ENV),
        make_cell("code", f"""# ── SAM 3 text prompts on val crops, best prompt then on the full val photos ──
PROMPTS = {SAM3_PROMPTS!r}
text_names = []
for p in PROMPTS:
    name = "sam3_text_" + p.replace(" ", "_")
    if run(f"{{PY3}} scripts/crack_eval.py predict --model sam3_text --prompt '{{p}}' --name {{name}} --split valcrop --crack500 {{CRACK500}} --out runs/eval"):
        text_names.append(name)
assert text_names, f"[FATAL] every SAM 3 text run failed: {{FAILED}}"
run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(text_names)}}")
s = json.loads(Path("runs/eval/summary.json").read_text())
BEST_TEXT = max(text_names, key=lambda n: s[n]["splits"]["valcrop"]["val_tuned"]["f1"])
p = PROMPTS[[("sam3_text_" + q.replace(" ", "_")) for q in PROMPTS].index(BEST_TEXT)]
print(f"[SAM3 text] best prompt on val crops: {{p!r}}")
run(f"{{PY3}} scripts/crack_eval.py predict --model sam3_text --prompt '{{p}}' --name {{BEST_TEXT}} --split valdata --crack500 {{CRACK500}} --out runs/eval")
run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(text_names)}}")
s = json.loads(Path("runs/eval/summary.json").read_text())
cols = ("threshold", "precision", "recall", "f1", "iou", "miou", "cldice", "boundary_f", "thin_recall")
print(f"\\n{{'model':<26}}{{'split':<10}}" + "".join(f"{{c[:9]:>10}}" for c in cols))
for n in text_names:
    for sp, e in s[n]["splits"].items():
        m = e["val_tuned"]
        print(f"{{n:<26}}{{sp:<10}}" + "".join(f"{{m[c]:>10.3f}}" for c in cols))
print("\\nE6 for comparison (val crops, own threshold): SAM 2.1 Large box 0.538, SAM 3 box 0.562")
run(f"python scripts/crack_eval.py examples --crack500 {{CRACK500}} --out runs/eval --models {{BEST_TEXT}} --n 10")
print("Failed commands:", FAILED or "none")
!cd runs && zip -qr ../e6b_eval.zip eval && ls -lh ../e6b_eval.zip"""),
    ])


# Experiment 10: everything that defines the SAM 3 text teacher is fixed before the test set is touched
SAM3_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"   # facebookresearch/sam3 main on 2026-11-17, used by E6b
SAM3_HF_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"   # facebook/sam3 (sam3.pt), unchanged since 2025-11-20
E10_FROZEN = {"valcrop": 0.20, "valdata": 0.40}           # chosen on validation in E6b
E10_VAL = {"valcrop": 0.728, "valdata": 0.782}            # E6b validation F1 at those thresholds
# E7, SAM 2.1 Large box prompts, threshold chosen on val: test F1 (crops, photos)
E7_TEST = {"SAM 2.1 L zero-shot (box)": (0.467, 0.147), "SAM 2.1 L ft 10% (box)": (0.748, 0.436),
           "SAM 2.1 L ft 25% (box)": (0.762, 0.536), "SAM 2.1 L ft 100% (box)": (0.777, 0.575)}


def e10():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    assert env != SAM3_ENV
    freeze = " ".join(f"{k}={v:.2f}" for k, v in E10_FROZEN.items())
    common = f"--model sam3_text --prompt crack --name sam3_text_crack --sam3-revision {SAM3_HF_REVISION} --crack500 {{CRACK500}} --out runs/eval"
    return make_nb([
        make_cell("markdown", f"""# E10: zero-shot SAM 3 text prompt on the test set (Trello: Experiment 10)
Can zero-shot SAM 3 segment cracks on unseen images without any box or mask? Everything is frozen from E6b:

* **SAM 3 code** `facebookresearch/sam3@{SAM3_COMMIT[:7]}`, **checkpoint** `facebook/sam3` `sam3.pt` at revision
  `{SAM3_HF_REVISION[:7]}`, in its own Python 3.12 env (package versions saved to `env_freeze.txt`).
* **Prompt** `"crack"`, instance confidence cutoff 0.05, score map = max over instances of mask probability x score.
* **Thresholds** 0.20 for crops and 0.40 for full photos (chosen on validation in E6b); threshold 0.5 is reported too.

**Order:** (1) re-run validation and confirm E6b (F1 0.728 crops, 0.782 photos, tolerance 0.01); the notebook stops here if it
does not match, before the test set is read. (2) 1124 test crops and 200 test photos. GT is used only for scoring.

**Reported:** pixel F1, IoU, precision / recall, macro metrics, clDice, boundary F-score, thin-crack recall, ms per image,
95% intervals by resampling parent photos, the other-camera subgroup of the photos, overlays, per-image CSVs and maps.

**Attach:** `distill-datasetforme`, and if available the output of the first E10 run (its maps are reused after a
check). **Secret:** `HF_TOKEN`. **GPU:** T4, Internet on. **Time:** ~2 h, ~30 min with the earlier crop maps. **Download:** `e10_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env + f"""
run(f"uv pip freeze --python {{PY3}} > runs/env_freeze.txt")
print("[SAM3] pinned:", [l for l in Path("runs/env_freeze.txt").read_text().splitlines() if "sam3" in l or l.startswith("torch==")])"""),
        make_cell("code", f"""# ── Maps of an earlier E10 run (optional) ──
# The first two E10 runs (2026-12-01) finished valcrop, valdata and testcrop, then ran out of GPU memory on a test photo.
# The photo path now upsamples the instance masks in chunks (same maps, less memory). If an earlier run's output is
# attached (Add input -> Your Work -> notebook output), its CROP maps are reused when they were made with the same
# pinned code, checkpoint, prompt, cutoff and image list. Photos are always predicted here, so the valdata check
# (E6b 0.782) tests the new code before the test photos are read.
import os, shutil, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "scripts")
from crack_eval import manifest, split_items
PIN = {{"prompt": "crack", "hf_revision": "{SAM3_HF_REVISION}", "sam3_commit": "{SAM3_COMMIT}", "confidence_threshold": 0.05}}
REUSED = {{}}

def earlier_maps(split):
    \"\"\"Folder of an attached earlier run's maps for `split` if they match the pinned settings, else None.\"\"\"
    want = manifest(split_items(CRACK500, split))["sha256"]
    for m in Path("/kaggle/input").rglob("sam3_text_crack/" + split + "/meta.json"):
        meta = json.loads(m.read_text())
        bad = {{k: meta.get(k) for k, v in PIN.items() if meta.get(k) != v}}
        if meta["manifest"]["sha256"] != want:
            bad["manifest"] = meta["manifest"]["n"]
        if not bad and all((m.parent / f"{{st}}.png").exists() for st in meta["manifest"]["stems"]):
            return m.parent
        print(f"[Reuse] {{m.parent}} does not match the pinned settings: {{bad}}")
    return None

def predict(split):
    \"\"\"Reuse matching earlier maps for `split`, or run SAM 3 on it. Returns True on success.\"\"\"
    src = earlier_maps(split) if split in ("valcrop", "testcrop") else None
    dst = Path("runs/eval/sam3_text_crack") / split
    if src is not None:
        shutil.copytree(src, dst, dirs_exist_ok=True)
        REUSED[split] = str(src)
        print(f"[Reuse] {{split}}: maps of the earlier run, {{src}}")
        return True
    return run(f"{{PY3}} scripts/crack_eval.py predict {common} --split {{split}}")"""),
        make_cell("code", f"""# ── Step 1: validation at the frozen settings must reproduce E6b before the test set is read ──
for split in ("valcrop", "valdata"):
    assert predict(split), f"[FATAL] SAM 3 on {{split}}"
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack --freeze {freeze}")
s = json.loads(Path("runs/eval/summary.json").read_text())["sam3_text_crack"]
E6B = {E10_VAL!r}
for split, f1_e6b in E6B.items():
    f1 = s["splits"][split]["val_tuned"]["f1"]
    print(f"[Confirm] {{split}}: F1 {{f1:.3f}} at threshold {{s['thresholds'][split]:.2f}}, E6b {{f1_e6b:.3f}}")
    assert abs(f1 - f1_e6b) < 0.01, f"[STOP] {{split}} does not reproduce E6b: the setup differs; do not run the test set"
print("[Confirm] validation reproduces E6b: the settings are frozen, going to the test set")"""),
        make_cell("code", f"""# ── Step 2: the test set, no change to any setting ──
for split in ("testcrop", "testdata"):
    assert predict(split), f"[FATAL] SAM 3 on {{split}}"
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack --freeze {freeze}")"""),
        make_cell("code", f"""# ── Results ──
import pandas as pd
pd.set_option("display.width", 250)
s = json.loads(Path("runs/eval/summary.json").read_text())["sam3_text_crack"]
cols = ["threshold", "precision", "recall", "f1", "iou", "miou", "mean_dice", "macro_precision", "macro_recall",
        "cldice", "boundary_f", "thin_recall"]
rows = []
for split in ("valcrop", "testcrop", "valdata", "testdata"):
    e = s["splits"][split]
    for tag in ("val_tuned", "fixed_0.5"):
        if tag == "fixed_0.5" and e["fixed_0.5"]["threshold"] == e["val_tuned"]["threshold"]:
            continue
        m = e[tag]
        rows.append({{"split": split, "thr": tag, **{{k: m[k] for k in cols}}, "F1 95% CI": "{{:.3f}}-{{:.3f}}".format(*m["ci95"]["f1"]),
                     "parents": m["ci95"]["parents"], "ms/img": e["meta"]["ms_per_image"]}})
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{{x:.3f}}"))
df.to_csv("runs/eval/e10_table.csv", index=False)

sub = s["splits"]["testdata"]["val_tuned"]["subgroups"]
print("\\nTest photos by camera (frozen threshold):", {{g: {{"images": v["images"], "f1": round(v["f1"], 3), "iou": round(v["iou"], 3)}} for g, v in sub.items()}})

t = s["splits"]
print("\\nTest F1, threshold chosen on validation (SAM 2.1 rows from E7, same script and splits):")
cmp = {{"SAM 3 text 'crack' (no boxes)": (t["testcrop"]["val_tuned"]["f1"], t["testdata"]["val_tuned"]["f1"]), **{E7_TEST!r}}}
print(pd.DataFrame(cmp, index=["test crops", "test photos"]).T.to_string(float_format=lambda x: f"{{x:.3f}}"))

meta = s["splits"]["testcrop"]["meta"]
settings = {{"prompt": "crack", "confidence_threshold": meta.get("confidence_threshold"), "thresholds": s["thresholds"],
            "frozen": s["frozen"], "sam3_commit": meta.get("sam3_commit"), "hf_repo": meta.get("hf_repo"),
            "hf_revision": meta.get("hf_revision"), "checkpoints": meta.get("checkpoints"), "autocast": meta.get("autocast"),
            "reused_maps": REUSED, "manifests": {{sp: e["manifest"] for sp, e in t.items()}}}}
Path("runs/eval/e10_settings.json").write_text(json.dumps(settings, indent=1))
print("\\n" + json.dumps({{k: v for k, v in settings.items() if k != "manifests"}}, indent=1))
assert settings["sam3_commit"] == "{SAM3_COMMIT}", "[CHECK] the installed sam3 commit is not the pinned one"
"""),
        make_cell("code", """# ── Overlays (white: hit, red: false positive, blue: missed) and the archive ──
run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --out runs/eval --models sam3_text_crack --split testcrop --n 12")
run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --out runs/eval --models sam3_text_crack --split testdata --n 8")
!cp runs/env_freeze.txt runs/eval/ && cd runs && zip -qr ../e10_eval.zip eval && ls -lh ../e10_eval.zip
print("Failed commands:", FAILED or "none")"""),
    ])


# ── Direct vs tiled inference on the full photos (Trello: "Direct vs Tiled Inference — SAM and YOLO") ──
# Every predict job runs as one shard per GPU (Kaggle "GPU T4 x2" gives two), then the shards are merged and checked.
GPU_RUN = """import threading, time, torch
NGPU = max(1, torch.cuda.device_count())
print(f"[GPU] {NGPU} x {torch.cuda.get_device_name(0)}")
Path("runs/logs").mkdir(parents=True, exist_ok=True)

def predict_all(jobs):
    \"\"\"jobs: (python, model args, name, split, mode). Each job runs as NGPU shards in parallel, then is merged.\"\"\"
    def worker(g):
        for py, args, name, split, mode in jobs:
            log = Path(f"runs/logs/{name}_{split}_gpu{g}.log")
            cmd = (f"CUDA_VISIBLE_DEVICES={g} {py} scripts/crack_eval.py predict {args} --name {name} --split {split} "
                   f"--mode {mode} --shard {g}/{NGPU} --crack500 {CRACK500} --out runs/eval > {log} 2>&1")
            t0 = time.time()
            ok = subprocess.run(cmd, shell=True).returncode == 0
            print(f"[gpu{g}] {'done' if ok else 'FAILED'} {name}/{split} in {(time.time() - t0) / 60:.1f} min", flush=True)
            if not ok:
                FAILED.append(cmd)
                print(log.read_text()[-3000:], flush=True)
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for py, args, name, split, mode in jobs:
        run(f"python scripts/crack_eval.py merge --out runs/eval --name {name} --split {split}")
"""

DT_RESULTS = """# ── Score (thresholds chosen on the 50 val photos, per model and mode), paired table, overlays ──
assert not FAILED, FAILED
names = [f"{b}_{m}" for b in BASES for m in ("direct", "tiled")]
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out runs/eval --models {' '.join(names)}")
for b in BASES:
    run(f"python scripts/crack_eval.py paired --crack500 {CRACK500} --out runs/eval --direct {b}_direct --tiled {b}_tiled --split valdata testdata")
import pandas as pd
pd.set_option("display.width", 250)
s = json.loads(Path("runs/eval/summary.json").read_text())
cols = ["threshold", "precision", "recall", "f1", "iou", "cldice", "boundary_f", "thin_recall"]
rows = []
for b in BASES:
    for m in ("direct", "tiled"):
        for tag in ("val_tuned", "fixed_0.5"):
            e = s[f"{b}_{m}"]["splits"]["testdata"]
            rows.append({"model": b, "mode": m, "thr": tag, **{k: e[tag][k] for k in cols},
                         "FP/Mpx": e[tag]["fp_per_mpx"], "F1 95% CI": "{:.3f}-{:.3f}".format(*e[tag]["ci95"]["f1"]),
                         "ms/photo": e["meta"]["ms_per_image"]})
df = pd.DataFrame(rows)
print("Test photos (200), threshold chosen on the 50 val photos per model and mode:")
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
df.to_csv("runs/eval/dt_table.csv", index=False)
for b in BASES:
    pj = json.loads(Path(f"runs/eval/paired_{b}_direct_vs_{b}_tiled_testdata.json").read_text())["tags"]["val_tuned"]
    print(f"\\n{b}: tiled - direct F1 on the same 200 photos (95% interval over photos), and false-positive pixels")
    for r in ("all", "seam", "interior", "edge"):
        e = pj[r]
        print(f"  {r:<9} direct {e['f1_direct']:.3f}  tiled {e['f1_tiled']:.3f}  diff {e['tiled_minus_direct']:+.3f} "
              f"[{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]  FP px {e['fp_direct']:,} -> {e['fp_tiled']:,}")
    print("  cameras:", {g: (round(v["f1_direct"], 3), round(v["f1_tiled"], 3)) for g, v in pj["subgroups"].items()})
Path("runs/eval/dt_settings.json").write_text(json.dumps({n: {"thresholds": s[n]["thresholds"],
    "meta": {k: v for k, v in s[n]["splits"]["testdata"]["meta"].items() if k not in ("environment",)}} for n in names}, indent=1))
for b in BASES:      # reconstruction overlays: image | GT | direct | tiled (white hit, red false positive, blue missed)
    run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --out runs/eval --models {b}_direct {b}_tiled --split testdata --n 6")
print("Failed commands:", FAILED or "none")"""

DT_INTRO = """**Question:** is SAM's weak full-photo score (E7: 0.58 F1 at best, YOLO 0.71) caused by the inference scale, by the
prompting, or by the model? Each model runs on the same 50 val and 200 test photos in two modes:

* **direct:** the whole photo in one pass (SAM resizes it to 1024 / 1008 px inside, so a 2560 px photo is shrunk ~2.5x);
* **tiled:** the YOLO reference grid: photo x0.8 (the crops' scale), 512 px tiles, stride 256 (50% overlap), grey
  padding (114) on the last row / column, tiles merged by the pixel-wise maximum, resized back (bilinear). Each tile
  then goes through the model's own resize, so the modes share scene coverage, not internal resolution.
* **Box prompts in tiles:** the GT component boxes (>= 50 px) are scaled by 0.8 and clipped to each tile; a clipped
  box under 8 px on its longer side is dropped; a tile without a box gets no prompt and an empty map. No GT pixel
  mask is used for prediction. Text and YOLO modes get no GT at all.
* **Thresholds:** chosen on the 50 val photos separately for every model and mode, then frozen for the 200 test photos;
  0.5 is reported too. Timing includes tiling and merging (GPU time per photo, summed over the two GPUs).
* **Reported:** F1, IoU, clDice, boundary F, thin recall, false positives, ms per photo; the paired tiled - direct
  difference with a 95% interval over photos; the same split into tile-seam bands, the interior and the image edge;
  the camera subgroups; overlays; checks of the maps, manifests and settings (scripts/crack_eval.py)."""


def dt1():
    return make_nb([
        make_cell("markdown", f"""# DT1: direct vs tiled inference, SAM 2.1 Large (Trello: Direct vs Tiled Inference)
{DT_INTRO}

**Models:** SAM 2.1 Large zero-shot, fine-tuned on 25% (the R2 teacher) and on 100% (E7), box prompts; and the YOLO
students R2 (`best.pt` from the R2 seed-0 output) and R0 (if its output is attached), with no GT.

**Attach:** `distill-datasetforme`, the output of **E7** (for the 100% decoder `runs/teacher_ft100/sam2_crack_decoder.pt`)
and of **R2 seed 0** (`r2-sam-labels-p25-seed0`, the 25% decoder and the R2 student). Optional, for YOLO R0: the A4
notebook output (`A4_baseline_ultra_aug_seed0`) or a small dataset holding `baseline_ultra_aug_seed0.pt`. **Accelerator:** GPU T4 x2. **Time:** ~1.5 h.
**Download:** `dt1_eval.zip`."""),
        make_cell("code", EVAL_INSTALL + "\n!pip install -q ultralytics"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", "from pathlib import Path\n" + DOWNLOAD),
        make_cell("code", """# ── Fine-tuned decoders from the attached outputs ──
from scripts.crack_eval import sha256
decs = sorted(Path("/kaggle/input").rglob("sam2_crack_decoder.pt"))
W = {"sam2_ft25": [d for d in decs if "p25" in str(d)], "sam2_ft100": [d for d in decs if "teacher_ft100" in str(d)]}
for k, v in W.items():
    print(f"[Teacher] {k}: {v[0] if v else 'NOT FOUND'}" + (f"  sha256 {sha256(v[0])[:12]}" if v else ""))
W = {k: v[0] for k, v in W.items() if v}
assert W, f"[FATAL] attach the E7 and / or R2 seed-0 outputs: {decs}"
# YOLO students (best.pt of the attached training outputs)
pts = sorted(q for q in Path("/kaggle/input").rglob("*.pt") if q.name == "best.pt" or q.stem.startswith(("sam_labels_p25_seed0", "baseline_ultra_aug_seed0")))
Y = {"yolo_R2": [q for q in pts if "sam_labels_p25_seed0" in str(q)], "yolo_R0": [q for q in pts if "baseline_ultra_aug_seed0" in str(q)]}
for k, v in Y.items():
    print(f"[Student] {k}: {v[0] if v else 'NOT FOUND'}" + (f"  sha256 {sha256(v[0])[:12]}" if v else ""))
Y = {k: v[0] for k, v in Y.items() if v}
"""),
        make_cell("code", RUN + "\n" + GPU_RUN + """
# ── All maps: three teachers x direct / tiled x val / test photos ──
TEACHERS = {"sam2_zeroshot": None, **W}
BASES = list(TEACHERS) + list(Y)
ARGS = {**{b: "--model sam2.1_large" + (f" --weights {w}" if w else "") for b, w in TEACHERS.items()},
        **{b: f"--model yolo --weights {w}" for b, w in Y.items()}}
jobs = [("python", ARGS[b], f"{b}_{m}", split, m) for split in ("valdata", "testdata") for b in BASES for m in ("direct", "tiled")]
predict_all(jobs)"""),
        make_cell("code", DT_RESULTS + f"""
E7 = {E7_TEST!r}
for b, label in (("sam2_zeroshot", "SAM 2.1 L zero-shot (box)"), ("sam2_ft25", "SAM 2.1 L ft 25% (box)"), ("sam2_ft100", "SAM 2.1 L ft 100% (box)")):
    if b in BASES:
        print(f"[Confirm] {{b}}_direct test photos F1 {{s[b + '_direct']['splits']['testdata']['val_tuned']['f1']:.3f}}, E7 {{E7[label][1]:.3f}}")
for b, ref in (("yolo_R2", 0.711), ("yolo_R0", 0.707)):     # tiled YOLO = the earlier shared-protocol reference
    if b in BASES:
        print(f"[Confirm] {{b}}_tiled test photos F1 {{s[b + '_tiled']['splits']['testdata']['val_tuned']['f1']:.3f}}, reference {{ref:.3f}}")
!cd runs && zip -qr ../dt1_eval.zip eval && ls -lh ../dt1_eval.zip"""),
    ])


def dt2():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    rev = f"--sam3-revision {SAM3_HF_REVISION}"
    return make_nb([
        make_cell("markdown", f"""# DT2: direct vs tiled inference, SAM 3 (Trello: Direct vs Tiled Inference)
{DT_INTRO}

**Models:** SAM 3 text prompt `"crack"` (frozen since E6b; no boxes, no GT), pinned as in E10
(`sam3@{SAM3_COMMIT[:7]}`, `facebook/sam3` revision `{SAM3_HF_REVISION[:7]}`). Set `WITH_BOX = True` to add SAM 3 box
prompts (about +3 h). The direct text maps must reproduce E10 on the val photos (F1 0.782) before the test photos are read.

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~4.5 h (SAM 3 needs ~3.3 s per 512 px tile on a T4; a test photo has 28-70 tiles). **Download:** `dt2_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", GPU_RUN + f"""
WITH_BOX = False
BASES = ["sam3_text_crack"] + (["sam3_box"] if WITH_BOX else [])
ARGS = {{"sam3_text_crack": "--model sam3_text --prompt crack {rev}", "sam3_box": "--model sam3_box {rev}"}}
# ── Step 1: val photos, and the direct text maps must reproduce E10 before the test photos are read ──
predict_all([(PY3, ARGS[b], f"{{b}}_{{m}}", "valdata", m) for b in BASES for m in ("direct", "tiled")])
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text_crack_direct")
f1 = json.loads(Path("runs/eval/summary.json").read_text())["sam3_text_crack_direct"]["splits"]["valdata"]["val_tuned"]["f1"]
print(f"[Confirm] direct SAM 3 text on val photos: F1 {{f1:.3f}}, E10 {E10_VAL['valdata']:.3f}")
assert abs(f1 - {E10_VAL['valdata']}) < 0.01, "[STOP] the direct maps do not reproduce E10"
# ── Step 2: test photos ──
predict_all([(PY3, ARGS[b], f"{{b}}_{{m}}", "testdata", m) for b in BASES for m in ("direct", "tiled")])"""),
        make_cell("code", DT_RESULTS + """
print(f"[Confirm] direct SAM 3 text test photos F1 {s['sam3_text_crack_direct']['splits']['testdata']['val_tuned']['f1']:.3f}, E10 0.695")
!cp runs/env_freeze.txt runs/eval/ 2>/dev/null; cd runs && zip -qr ../dt2_eval.zip eval && ls -lh ../dt2_eval.zip"""),
    ])


def dt3():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    rev = f"--sam3-revision {SAM3_HF_REVISION}"
    return make_nb([
        make_cell("markdown", f"""# DT3: direct vs tiled inference, SAM 3 box prompts (Trello: Direct vs Tiled Inference)
{DT_INTRO}

**Model:** SAM 3 in its interactive (box) mode, zero-shot, pinned as in E10 (`sam3@{SAM3_COMMIT[:7]}`, `facebook/sam3`
revision `{SAM3_HF_REVISION[:7]}`). Same GT component boxes as SAM 2.1 in DT1. E6 ran this model on the val photos with the
unpinned default checkpoint (F1 0.360); that number is printed for comparison, not enforced.

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~2.5 h (only tiles that contain a box are run). **Download:** `dt3_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", GPU_RUN + f"""
BASES = ["sam3_box"]
ARGS = {{"sam3_box": "--model sam3_box {rev}"}}
predict_all([(PY3, ARGS[b], f"{{b}}_{{m}}", split, m) for split in ("valdata", "testdata") for b in BASES for m in ("direct", "tiled")])"""),
        make_cell("code", DT_RESULTS + """
print(f"[Compare] direct SAM 3 box val photos F1 {s['sam3_box_direct']['splits']['valdata']['val_tuned']['f1']:.3f}, E6 (unpinned checkpoint) 0.360")
!cd runs && zip -qr ../dt3_eval.zip eval && ls -lh ../dt3_eval.zip"""),
    ])


def rs():
    return make_nb([
        make_cell("markdown", """# RS: re-score the saved maps of E6, E6b, E7 and E10 (Trello: Segmentation Metrics, acceptance)
No model is run. The probability maps saved by the earlier notebooks are scored again by the current
`scripts/crack_eval.py`, with all its checks (split sizes, ordered image lists, missing / stale / invalid maps, the same
settings for validation and test). The new numbers are compared with each notebook's own summary, and the E6 overlays that
were lost when E6 stopped at a pandas / NumPy error are made from its maps.

Maps made before the content hashes existed are checked as "legacy": their image lists are compared with the dataset, but the
image and GT files cannot be compared byte for byte.

**Attach:** `distill-datasetforme` and the outputs of the **E6**, **E6b**, **E7** and **E10** notebooks (E10: the version that
completed). **Accelerator:** none (CPU). **Time:** ~1 h. **Download:** `rs_rescore.zip`."""),
        make_cell("code", "!mkdir -p scripts runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + """
# ── Find every attached evaluation folder (<root>/<model>/<split>/meta.json) and copy it, maps included ──
import shutil
SPLIT_NAMES = {"traincrop", "valcrop", "testcrop", "valdata", "testdata"}
roots = sorted({m.parent.parent.parent for m in Path("/kaggle/input").rglob("meta.json") if m.parent.name in SPLIT_NAMES})
assert roots, "[FATAL] no evaluation output attached (E6, E6b, E7, E10)"
NAMES = {"e6-": "E6", "e6b": "E6b", "e7-": "E7", "e10": "E10"}
ARCH = {}
for r in roots:
    tag = next((v for k, v in sorted(NAMES.items(), key=lambda kv: -len(kv[0])) if k in str(r).lower()), r.parts[4] if len(r.parts) > 4 else str(r))
    dst = Path("runs/rescore") / tag
    if dst.exists():
        print(f"[RS] {tag}: {r} skipped, already have {ARCH[tag]}")
        continue
    shutil.copytree(r, dst, ignore=shutil.ignore_patterns("per_image_thr*.csv", "examples", "*.zip"))
    if (dst / "summary.json").exists():          # E6 stopped before writing one
        (dst / "summary.json").rename(dst / "summary_original.json")
    ARCH[tag] = r
    n = len(list(dst.glob("*/*/meta.json")))
    print(f"[RS] {tag}: {r} -> {dst} ({n} model/split folders)")"""),
        make_cell("code", """# ── Score again with the current checks, then compare with each notebook's own summary ──
import math
report = {}
for tag in ARCH:
    d = Path("runs/rescore") / tag
    ok = run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --out {d}")
    if not ok:
        report[tag] = "FAILED: see the error above (a check refused the maps)"
        continue
    new = json.loads((d / "summary.json").read_text())
    old = json.loads((d / "summary_original.json").read_text()) if (d / "summary_original.json").exists() else {}
    diffs = []
    for m, e in old.items():
        for sp, se in e.get("splits", {}).items():
            for tag_t in ("val_tuned", "fixed_0.5"):
                for k in ("f1", "iou", "precision", "recall", "cldice", "boundary_f", "thin_recall"):
                    a, b = se.get(tag_t, {}).get(k), new.get(m, {}).get("splits", {}).get(sp, {}).get(tag_t, {}).get(k)
                    if isinstance(a, float) and isinstance(b, float) and not (math.isnan(a) and math.isnan(b)):
                        diffs.append((abs(a - b), m, sp, tag_t, k, a, b))
    worst = max(diffs) if diffs else None
    checks = {f"{m}/{sp}": se.get("checks") for m, e in new.items() for sp, se in e["splits"].items()}
    report[tag] = {"values_compared": len(diffs), "max_abs_diff": worst[0] if worst else None,
                   "worst": worst[1:] if worst else None, "checks": checks}
    print(f"[RS] {tag}: {len(diffs)} values compared, largest difference {worst[0] if worst else float('nan'):.2e}"
          + (f" ({worst[1]} {worst[2]} {worst[3]} {worst[4]}: {worst[5]:.4f} -> {worst[6]:.4f})" if worst else ""))
Path("runs/rescore/rs_report.json").write_text(json.dumps(report, indent=1, default=str))"""),
        make_cell("code", """# ── E6 overlays (lost in the original run): image | GT | one column per model ──
if "E6" in ARCH:
    d = Path("runs/rescore/E6")
    have = {p.parent.parent.name for p in d.glob("*/valcrop/meta.json")}
    pick = [m for m in ("sam1_vit_h", "sam2.1_large", "sam3_box", "sam3_text_crack") if m in have]
    print("[RS] E6 overlay models:", pick)
    for split in ("valcrop", "valdata"):
        run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --out {d} --models {' '.join(pick)} --split {split} --n 8")
!cd runs && zip -qr ../rs_rescore.zip rescore -x "*.png" && ls -lh ../rs_rescore.zip
print("Failed commands:", FAILED or "none")"""),
    ])


def e11a():
    return make_nb([
        make_cell("markdown", """# E11a: does SAM 3 label a crop better when it sees the whole photo? (Trello: Experiment 11, step 1)
Two context strategies for SAM 3 text "crack" (pinned as in E10), scored on the **same crops**:

* **A, crop:** SAM 3 runs on the crop itself (E10 maps of the 348 val / 1124 test crops).
* **B, photo:** SAM 3 runs on the parent photo, directly (B1) or in x0.8 512-px tiles (B2) (DT2 maps), and the crop's
  window is cut out of the photo map.

Crop stems are `<photo>_<x>_<y>` (1-based corner, 640 x 360 crops). The notebook checks, for every crop, that the window of
the photo's GT equals the crop's GT before using it (checked locally: 1472 of 1472; the image pixels differ only by JPEG
re-encoding). Each strategy gets its own threshold, chosen on the val crops; the test crops are descriptive. Differences
are paired on the same crops, with 95% intervals by resampling parent photos. A difference in crop F1 versus full-photo F1
would not show a context benefit; only this same-crop comparison can.

The notebook also checks whether the original train photos are available: the full-photo strategy can only label the
train crops if they are.

**Attach:** `distill-datasetforme`, the output of **E10** (the run that completed) and of **DT2**. **Accelerator:** none
(CPU). **Time:** ~15 min. **Download:** `e11a_context.json`."""),
        make_cell("code", "!mkdir -p scripts runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + """
# ── Maps: crop maps from E10, photo maps (direct, tiled) from DT2 ──
def find(name, splits):
    hits = sorted({m.parent.parent for m in Path("/kaggle/input").rglob("meta.json")
                   if m.parent.parent.name == name and m.parent.name in splits})
    hits = [h for h in hits if all((h / sp / "meta.json").exists() for sp in splits)]
    print(f"[E11a] {name}: {hits[0] if hits else 'NOT FOUND'}")
    return hits[0] if hits else None
CROP = find("sam3_text_crack", ("valcrop", "testcrop"))
DIRECT = find("sam3_text_crack_direct", ("valdata", "testdata")) or find("sam3_text_crack", ("valdata", "testdata"))
TILED = find("sam3_text_crack_tiled", ("valdata", "testdata"))
assert CROP and DIRECT, "[FATAL] attach the E10 output (crop maps) and the DT2 output (photo maps)"
photo = f"photo_direct={DIRECT}" + (f" photo_tiled={TILED}" if TILED else "")
assert run(f"python scripts/crack_eval.py context --crack500 {CRACK500} --crop-maps {CROP} --photo-maps {photo} --report e11a_context.json")"""),
        make_cell("code", """# ── Can the full-photo strategy label the train crops? It needs the original train photos ──
train_photos = sorted(Path(r) for r, d, f in os.walk("/kaggle/input", followlinks=True)
                      if Path(r).name == "traindata" and any(x.lower().endswith(".jpg") for x in f))
parents = sorted({p.stem.rsplit("_", 2)[0] for p in (CRACK500 / "traincrop").glob("*.jpg")})
print(f"[E11a] train crops come from {len(parents)} photos; original train photos found: {train_photos or 'none'}")
r = json.loads(Path("e11a_context.json").read_text())
v = r["splits"]["valcrop"]
best = max(v, key=lambda k: v[k]["val_tuned"]["f1"])
print(f"[E11a] best strategy on the val crops: {best} (F1 {v[best]['val_tuned']['f1']:.3f}; crop {v['crop']['val_tuned']['f1']:.3f})")
for k in v:
    if k != "crop":
        d = v[k]["vs_crop"]
        print(f"[E11a] {k} - crop on the val crops: {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
if best != "crop" and not train_photos:
    print("[E11a] The full-photo strategy is better on val, but the train photos are missing: E11 must label the crops "
          "directly (strategy A) unless the original Crack500 train photos are obtained.")
else:
    print(f"[E11a] Strategy for the train labels: {'crop (A)' if best == 'crop' or not train_photos else best}")"""),
    ])


def e8(seed=0):
    zipname = "e8_eval.zip" if seed == 0 else f"e8_eval_seed{seed}.zip"
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    rev = SAM3_HF_REVISION
    files = EVAL_FILES + ["sam3_box_finetune"]
    return make_nb([
        make_cell("markdown", f"""# E8: fine-tuning SAM 3, box (interactive) mode (Trello: Experiment 8)
**Feasibility (read in Meta's code at the pinned commit `sam3@{SAM3_COMMIT[:7]}`):**
* Meta ships a trainer (`sam3/train/train.py`, Hydra configs) for the **concept / text detector** only. Its example config
  trains boxes; the mask loss is commented out. There is no freeze option, and full fine-tuning is reported to need
  ~18-20 GB at batch 1, more than a 16 GB T4.
* At this commit the ViT **cannot run with gradients**: `sam3/perflib/fused.py: addmm_act` raises "Expected grad to be
  disabled" (GitHub issue #613). Any SAM 3 fine-tuning here therefore keeps the image backbone frozen.
* The **box mode** (`predict_inst`) has no training code, but its mask decoder and prompt encoder are the SAM 2.1 design
  (two-way transformer, high-res features via conv_s0 / conv_s1). So our SAM 2.1 recipe applies: frozen image encoder,
  train mask decoder + prompt encoder on GT-box prompts with BCE + Dice.

**This notebook (box mode):**
1. **Smoke test:** 8 train crops, 50 steps, features in memory: the loss must fall and F1 on the same crops must rise.
2. **Feature cache:** the frozen backbone runs once per crop (~3 s on a T4, both GPUs); features go to local disk.
   Flip augmentation needs one cache per flip, so the number of flip variants follows the free disk (1-2).
3. **Fine-tune:** the SAM 2.1 recipe on all 1896 train crops (AdamW 1e-4, accumulation 4, cosine, box jitter 5%,
   10 epochs, seed {seed}), best epoch by val-crop F1. Config, seed, checkpoint hash and package versions are saved.
4. **Shared protocol:** zero-shot and fine-tuned SAM 3 box on val / test crops and photos with `scripts/crack_eval.py`
   (thresholds from val), next to fine-tuned SAM 2.1 (E7), SAM 3 text (E10) and YOLO. Both use GT boxes (oracle
   prompts), unlike SAM 3 text and YOLO.

The text (concept) mode is not trained here: it needs Meta's trainer with patches (frozen backbone, mask loss enabled,
presence loss gamma). That is a separate notebook.

**Run 2 (bug fix).** Building SAM 3's tracker opens a bfloat16 autocast for the whole process and never closes it, so
autocast's weight-cast cache is never cleared. In run 1 the epoch-0 validation cached the zero-shot decoder, every later
forward reused those stale bfloat16 weights, and the saved weights (which never reached a forward) scored val F1 0.36 in
`crack_eval` against 0.80 inside training (diagnosed in E8b). Every decoder forward now runs in a nested autocast with the
cache disabled (`sam3_box_finetune.fresh_casts`), `crack_eval` clears the cache after loading weights, and step 4 stops
if the shared protocol does not reproduce training's val F1.

Run 2 trained correctly (val F1 0.547 -> 0.837, every epoch above run 1) but stopped at a syntax error in step 4
before scoring; Kaggle kept no output of the failed run. Run 3 therefore found only run 1's weights, reused them, and the
step-4 check stopped it (shared protocol 0.354 vs training 0.804). **Run 4** retrains: weights are reused only when their
`config.json` shows they were trained with the fix.

**Attach:** `distill-datasetforme`, and the output of the previous E8 run (its zero-shot maps are reused, -1 h).
**Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on. **Time:** ~3.5 h (~4.5 h without the previous output).
**Download:** `{zipname}`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *[make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files],
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", GPU_RUN + f"""
REV = "{rev}"
assert HF_OK, "[STOP] no access to facebook/sam3: attach the HF_TOKEN secret to this notebook and re-run"
SEED = {seed}
FT = f"{{PY3}} scripts/sam3_box_finetune.py"
import shutil
# Reuse trained weights from an attached earlier E8 run only if they were trained with the fix: its config.json records
# "autocast" (run 1's buggy weights do not, and Kaggle keeps no output of a failed run).
def fixed(d):
    c = d / "config.json"
    cfg = json.loads(c.read_text()) if c.exists() else {{}}
    return "fresh_casts" in cfg.get("autocast", "") and cfg.get("seed") == SEED
prev = sorted((max(h["f1"] for h in json.loads((d / "history.json").read_text())[1:]), str(d))
              for d in {{p.parent for p in Path("/kaggle/input").rglob("sam3_box_decoder.pt")}}
              if (d / "history.json").exists() and fixed(d))
SKIP = bool(prev)
if SKIP:
    print("[E8] trained runs found (training val F1, path):", prev)
    shutil.copytree(prev[-1][1], "runs/sam3_box_ft", dirs_exist_ok=True)
    print("[E8] reusing", prev[-1][1], "-> steps 1-3 skipped")
else:
    # ── Step 1: smoke test (8 crops, 50 steps): gradients reach the decoder, loss falls, F1 rises ──
    assert run(f"{{FT}} smoke --crack500 {{CRACK500}} --revision {{REV}} --n 8 --steps 50 --out runs/sam3_box_ft"), "[STOP] smoke test failed"
    print(Path("runs/sam3_box_ft/smoke.json").read_text())"""),
        make_cell("code", """if not SKIP:
    # ── Step 2: cache the frozen backbone's features (both GPUs) ──
    import shutil
    CACHE = Path("/tmp/sam3_feats")
    CACHE.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(CACHE).free / 2**30
    PER_VARIANT, VAL = 1896 * 10.6 / 1024, 348 * 10.6 / 1024          # GB of fp16 features
    VARIANTS = 2 if free > 2 * PER_VARIANT + VAL + 8 else 1 if free > PER_VARIANT + VAL + 4 else 0
    print(f"[cache] {free:.0f} GB free -> {VARIANTS} flip variant(s): {['none', 'h'][:VARIANTS]}")
    assert VARIANTS, "[STOP] not enough local disk for the feature cache"

    def on_gpus(cmd):
        def worker(g):
            c = f"CUDA_VISIBLE_DEVICES={g} {cmd} --shard {g}/{NGPU} > runs/logs/cache_gpu{g}.log 2>&1"
            ok = subprocess.run(c, shell=True).returncode == 0
            print(f"[gpu{g}] {'done' if ok else 'FAILED'}: {cmd.split()[2:5]}", flush=True)
            if not ok:
                FAILED.append(c)
                print(Path(f"runs/logs/cache_gpu{g}.log").read_text()[-3000:])
        ts = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
        [t.start() for t in ts]
        [t.join() for t in ts]
    for split in ("valcrop", "traincrop"):
        on_gpus(f"{FT} cache --crack500 {CRACK500} --revision {REV} --split {split} --variants {VARIANTS} --cache-dir {CACHE}")
    assert not FAILED, FAILED
    print(f"[cache] {len(list(CACHE.glob('*.npz')))} feature files, {shutil.disk_usage(CACHE).free / 2**30:.0f} GB left")
    # integrity: every file complete and finite, 16 random crops recomputed must match the cache; SHA-256 manifest saved
    assert run(f"CUDA_VISIBLE_DEVICES=0 {FT} verify --crack500 {CRACK500} --revision {REV} --cache-dir {CACHE} "
               f"--variants {VARIANTS} --n 16 --out runs/sam3_box_ft"), '[STOP] feature cache failed verification'"""),
        make_cell("code", """if not SKIP:
    # ── Step 3: fine-tune (one GPU), best epoch by val-crop F1 ──
    assert run(f"CUDA_VISIBLE_DEVICES=0 {FT} train --crack500 {CRACK500} --revision {REV} --cache-dir {CACHE} "
               f"--variants {VARIANTS} --epochs 10 --seed {SEED} --out runs/sam3_box_ft"), "[STOP] training failed"
    hist = json.loads(Path("runs/sam3_box_ft/history.json").read_text())
    for h in hist:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()})
    W = Path("runs/sam3_box_ft/sam3_box_decoder.pt")
    assert W.exists(), "[STOP] no epoch beat zero-shot on val: nothing saved"
    shutil.rmtree(CACHE, ignore_errors=True)
W = Path("runs/sam3_box_ft/sam3_box_decoder.pt")
assert W.exists()
from scripts.crack_eval import sha256
print(f"[E8] seed {SEED} decoder {W} sha256 {sha256(W)}")"""),
        make_cell("code", f"""# ── Step 4: zero-shot vs fine-tuned SAM 3 box under the shared protocol ──
ARGS = {{"sam3_box_zs": f"--model sam3_box --sam3-revision {{REV}}",
        "sam3_box_ft": f"--model sam3_box --sam3-revision {{REV}} --weights {{W}}"}}
SPLITS = ("valcrop", "valdata", "testcrop", "testdata")
# Zero-shot maps do not depend on the bug (no weights change): reuse run 1's if its output is attached.
old = [p.parent for p in Path("/kaggle/input").rglob("sam3_box_zs/testdata/meta.json")]
if old and all((old[0].parent / sp / "meta.json").exists() for sp in SPLITS):
    shutil.copytree(old[0].parent, "runs/eval/sam3_box_zs", dirs_exist_ok=True)
    print("[E8] zero-shot maps reused from", old[0].parent)
    jobs = [(PY3, ARGS["sam3_box_ft"], "sam3_box_ft", sp, "direct") for sp in SPLITS]
else:
    jobs = [(PY3, ARGS[n], n, sp, "direct") for sp in SPLITS for n in ARGS]
# Check first, on the val crops only (~10 min): the shared protocol must reproduce training's val F1 (run 1 did not).
first = [j for j in jobs if j[2] == "sam3_box_ft" and j[3] == "valcrop"]
predict_all(first)
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_box_ft")
best = max(h["f1"] for h in json.loads(Path("runs/sam3_box_ft/history.json").read_text())[1:])
shared = json.loads(Path("runs/eval/summary.json").read_text())["sam3_box_ft"]["splits"]["valcrop"]["fixed_0.5"]["f1"]
print(f"\\n[Check] val-crop F1 at logit 0: training {{best:.3f}}, shared protocol {{shared:.3f}}")
assert abs(best - shared) <= 0.02, f"[STOP] shared protocol does not reproduce training's val F1 ({{shared:.3f}} vs {{best:.3f}})"
predict_all([j for j in jobs if j not in first])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_box_zs sam3_box_ft")
import pandas as pd
pd.set_option("display.width", 250)
s = json.loads(Path("runs/eval/summary.json").read_text())
cols = ["threshold", "precision", "recall", "f1", "iou", "cldice", "boundary_f", "thin_recall"]
rows = [{{"model": n, "split": sp, **{{k: s[n]["splits"][sp]["val_tuned"][k] for k in cols}},
         "F1 95% CI": "{{:.3f}}-{{:.3f}}".format(*s[n]["splits"][sp]["val_tuned"]["ci95"]["f1"]),
         "ms/img": s[n]["splits"][sp]["meta"]["ms_per_image"]}}
        for n in ARGS for sp in ("valcrop", "testcrop", "valdata", "testdata")]
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{{x:.3f}}"))
df.to_csv("runs/eval/e8_table.csv", index=False)
REF = {{"SAM 2.1 L fine-tuned 100% (box, E7)": (0.777, 0.575), "SAM 3 text 'crack' (no boxes, E10)": (0.631, 0.695),
       "YOLO R0, 100% masks": (0.731, 0.707), "YOLO R2, 25% + SAM 2 masks": (0.737, 0.711)}}
print("\\nTest F1, threshold from val (same script and splits):")
for n in ARGS:
    print(f"  {{n:<36}} crops {{s[n]['splits']['testcrop']['val_tuned']['f1']:.3f}}   photos {{s[n]['splits']['testdata']['val_tuned']['f1']:.3f}}")
for k, (c, p_) in REF.items():
    print(f"  {{k:<36}} crops {{c:.3f}}   photos {{p_:.3f}}")
d = s["sam3_box_ft"]["splits"]["testcrop"]["val_tuned"]
print(f"\\nThin cracks, test crops: fine-tuned recall {{d['thin_recall']:.3f}}, precision {{d['precision']:.3f}} (all pixels); "
      f"zero-shot recall {{s['sam3_box_zs']['splits']['testcrop']['val_tuned']['thin_recall']:.3f}}")
run(f"python scripts/crack_eval.py examples --crack500 {{CRACK500}} --out runs/eval --models sam3_box_zs sam3_box_ft --split testcrop --n 10")
!cp runs/sam3_box_ft/*.json runs/eval/ && cp {{W}} runs/eval/ && cd runs && zip -qr ../{zipname} eval logs && ls -lh ../{zipname}
print("Failed commands:", FAILED or "none")"""),
    ])


def e8b():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    files = EVAL_FILES + ["sam3_box_finetune", "sam3_box_debug"]
    return make_nb([
        make_cell("markdown", """# E8b: why does fine-tuned SAM 3 box score 0.80 in training but 0.36 in the shared protocol?
In E8 the fine-tuned decoder reached val-crop F1 0.804 inside the training script (cached fp16 features + our decode),
but 0.357 when `crack_eval.py` ran it through SAM 3's `predict_inst`. Zero-shot gave 0.547 in both, so the features,
boxes and decoding path agree for the original weights. This notebook runs the same 40 val crops through every step
between the two paths (fp16 vs float32 features, features recomputed after loading, `predict_inst`, a fresh
`crack_eval` model) and lists which tensors fine-tuning changed. The step where F1 drops is the bug.

**Run 1 result:** training path and SAM 3's own `predict_inst` on the training-side model both give F1 0.799; a fresh
`crack_eval.SAM3Box` with the same, verified decoder weights gives 0.232. **This run (`--compare`)** builds both models
and prints every weight, buffer, train/eval flag and intermediate tensor (prompt embeddings, features, decoder output)
that differs on one crop.

**Run 2 result:** the two models are identical, and SAM 3's `predict_inst` gives near-zero F1 on BOTH when the
fine-tuned weights are loaded before any forward pass, while in run 1 (where zero-shot forward passes came first) the
same call gave 0.799. **This run (`--warmup`)** tests the order of operations on the same crops in one process.

**Attach:** `distill-datasetforme` and the output of the **E8 notebook** (`e8-sam3-box-finetune`, for
`sam3_box_decoder.pt`). **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 (one is enough), Internet on. **Time:** ~15 min."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *[make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files],
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", f"""W = sorted(Path("/kaggle/input").rglob("sam3_box_decoder.pt"))
assert W, "[STOP] attach the output of the E8 notebook (it holds runs/sam3_box_ft/sam3_box_decoder.pt)"
print("[E8b] weights:", W[0])
assert run(f"{{PY3}} scripts/sam3_box_debug.py --crack500 {{CRACK500}} --weights {{W[0]}} --revision {SAM3_HF_REVISION} --warmup")"""),
    ])


STUDENTS = {"R0": "100% GT masks (1896 crops)", "R1": "25% GT masks only (478 crops)",
            "R2": "25% GT + SAM 2.1 ft25 masks on the rest (GT boxes)", "R4": "25% GT + R1 student masks on the rest",
            "R5a": "10% GT masks only (201 crops)", "R5b": "10% GT + SAM 2.1 ft10 masks on the rest (GT boxes)",
            "R3": "0% GT: SAM 2.1 zero-shot masks (GT boxes)", "E11": "0% GT: SAM 3 text masks (no boxes)"}
STUDENT_SHA = {'R0_s0': 'a5f2d124788d', 'R1_s0': 'd5997d5c3395', 'R1_s1': '73378f0555c7', 'R1_s2': '5cae8952ec21', 'R2_s0': '71d9cf26086c', 'R2_s1': '275832c68797', 'R2_s2': 'd1854ffc8028', 'R3_s0': 'bf1fd6b9b56e', 'R4_s0': 'bb23d5a0ee2e', 'R4_s1': '8e0189fd0c31', 'R4_s2': 'e015324759a2', 'R5a_s0': 'd884f2be29b1', 'R5b_s0': 'bfc8cc1ec51e'}
# shared-protocol scores from before (same weights, by SHA-256): test crops, test photos
STUDENT_REF = {"R0_s0": (0.731, 0.707), "R1_s0": (0.724, 0.712), "R2_s0": (0.737, 0.711), "R5b_s0": (0.733, 0.709),
               "E11_s0": (0.690, 0.691)}
PAIRS = [("R1", "R2", "SAM labels at 25%"), ("R1", "R4", "self labels at 25%"), ("R4", "R2", "SAM vs self labels at 25%"),
         ("R5a", "R5b", "SAM labels at 10%"), ("R0", "R1", "25% vs 100% GT"), ("R0", "R2", "25% + SAM vs 100% GT"),
         ("R0", "R5b", "10% + SAM vs 100% GT"), ("R3", "E11", "0% GT: SAM 3 text vs SAM 2.1 zero-shot labels")]


def e9():
    return make_nb([
        make_cell("markdown", f"""# E9: every YOLO student under the shared protocol (Trello: Experiment 9)
**Goal:** score all students with `scripts/crack_eval.py`, the same script, splits and threshold rule as the SAM teachers
(E6-E11), so teachers and students sit in one table.

**Students** (YOLO11n-seg, `best.pt` of each run; seeds 1-2 exist for R1, R2, R4):
""" + "\n".join(f"* **{k}**: {v}" for k, v in STUDENTS.items()) + f"""

R0, R1, R2 and R5b (seed 0) were scored once before (E10 period); the same files (checked by SHA-256) are re-scored here
as a reproducibility check, and because the paired tests need their per-image counts.

**Protocol:** crops whole at 512 px, photos x0.8 in 512 px tiles (stride 256, max-merged), Ultralytics conf 0.05; the
threshold on the map is chosen on val crops (for crops) and val photos (for photos) per student, then frozen for test.
**Reported:** F1, IoU, clDice, boundary F, thin recall, FP per megapixel, 95% interval over parent photos; mean and
spread over seeds; **paired differences** between regimes on the same test images (same seed), with a 95% interval
from resampling parent photos.

**Attach:** `distill-datasetforme` and the dataset **`crackdistill-students`** (13 files `R0_s0.pt` ... `R5b_s0.pt` +
`SHA256SUMS`). Optional: the E11 notebook output (adds the E11 student). **Accelerator:** GPU T4 x2.
**Time:** ~1.5 h. **Download:** `e9_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q ultralytics scikit-image\n"
                          "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", f"""# ── Student weights, checked against the hashes of the files that were uploaded ──
from scripts.crack_eval import sha256
STUDENTS = {STUDENTS!r}
SHA = {STUDENT_SHA!r}
found = {{q.stem: q for q in Path("/kaggle/input").rglob("*.pt") if q.stem in SHA}}
e11 = sorted(q for q in Path("/kaggle/input").rglob("best.pt") if "sam3_text_p0_seed0" in str(q))
if e11:
    found["E11_s0"] = e11[0]
W = {{}}
for k in sorted(set(SHA) | set(found)):
    if k not in found:
        print(f"[Student] {{k:<7}} NOT FOUND")
        continue
    h = sha256(found[k])
    ok = k not in SHA or h.startswith(SHA[k])
    print(f"[Student] {{k:<7}} {{h[:12]}} {{'ok' if ok else 'HASH MISMATCH'}}  {{found[k]}}")
    if ok:
        W[k] = found[k]
assert len(W) >= 13, f"[STOP] attach the crackdistill-students dataset ({{len(W)}} of 13 found)\""""),
        make_cell("code", RUN + "\n" + GPU_RUN + """
# ── Maps: every student on val / test crops (whole) and val / test photos (tiled) ──
ARGS = {f"yolo_{k}": f"--model yolo --weights {w}" for k, w in W.items()}
jobs = [("python", a, n, split, "tiled" if split.endswith("data") else "direct")
        for n, a in ARGS.items() for split in ("valcrop", "testcrop", "valdata", "testdata")]
predict_all(jobs)
assert not FAILED, FAILED"""),
        make_cell("code", f"""# ── Score, tables, seeds, paired differences ──
import csv, numpy as np, pandas as pd
from scripts.crack_eval import paired_diff_ci
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(ARGS)}}")
s = json.loads(Path("runs/eval/summary.json").read_text())
pd.set_option("display.width", 250)
cols = ["threshold", "precision", "recall", "f1", "iou", "cldice", "boundary_f", "thin_recall", "fp_per_mpx"]
rows = []
for n in ARGS:
    k = n[5:]
    for sp in ("valcrop", "testcrop", "valdata", "testdata"):
        e = s[n]["splits"][sp]["val_tuned"]
        rows.append({{"student": k, "regime": k.split("_")[0], "seed": int(k[-1]), "split": sp, **{{c: e[c] for c in cols}},
                     "F1 95% CI": "{{:.3f}}-{{:.3f}}".format(*e["ci95"]["f1"]),
                     "ms/img": s[n]["splits"][sp]["meta"]["ms_per_image"]}})
df = pd.DataFrame(rows)
df.to_csv("runs/eval/e9_students.csv", index=False)
print(df[df.split.str.startswith("test")].to_string(index=False, float_format=lambda x: f"{{x:.3f}}"))

REF = {STUDENT_REF!r}
print("\\n[Check] re-scored students vs the earlier shared-protocol scores (test crops / photos):")
for k, (c, p_) in REF.items():
    if f"yolo_{{k}}" in ARGS:
        t = {{sp: s[f"yolo_{{k}}"]["splits"][sp]["val_tuned"]["f1"] for sp in ("testcrop", "testdata")}}
        bad = abs(t["testcrop"] - c) > 0.005 or abs(t["testdata"] - p_) > 0.005
        print(f"  {{k:<7}} {{t['testcrop']:.3f}} / {{t['testdata']:.3f}}   before {{c:.3f}} / {{p_:.3f}}  {{'DIFFERENT' if bad else 'ok'}}")
        if bad:
            FAILED.append(f"{{k}} does not reproduce the earlier score")

print("\\nTest F1 by regime (mean +- sd over seeds; n = seeds):")
g = df[df.split.isin(["testcrop", "testdata"])].groupby(["regime", "split"])
agg = g.f1.agg(["mean", "std", "count"]).unstack("split")
agg["what"] = [STUDENTS.get(r, "") for r in agg.index]
print(agg.to_string(float_format=lambda x: f"{{x:.3f}}"))
agg.to_csv("runs/eval/e9_regimes.csv")

def counts(n, sp):
    t = s[n]["splits"][sp]["val_tuned"]["threshold"]
    with open(f"runs/eval/{{n}}/{{sp}}/per_image_thr{{t:.2f}}.csv") as f:
        return {{r["stem"]: (r["parent"], [int(r["tp"]), int(r["fp"]), int(r["fn"])]) for r in csv.DictReader(f)}}

PAIRS = {PAIRS!r}
out = []
print("\\nPaired test F1 differences, b - a (same seed, same images; 95% CI over parent photos):")
for a_, b_, what in PAIRS:
    for seed in (0, 1, 2):
        na, nb = f"yolo_{{a_}}_s{{seed}}", f"yolo_{{b_}}_s{{seed}}"
        if na not in ARGS or nb not in ARGS:
            continue
        for sp in ("testcrop", "testdata"):
            ca, cb = counts(na, sp), counts(nb, sp)
            stems = sorted(ca)
            assert stems == sorted(cb)
            d = paired_diff_ci([ca[x][1] for x in stems], [cb[x][1] for x in stems], [ca[x][0] for x in stems])
            out.append({{"a": a_, "b": b_, "what": what, "seed": seed, "split": sp, **{{k: d[k] for k in ("f1_a", "f1_b", "diff", "groups")}},
                        "ci_low": d["ci95"][0], "ci_high": d["ci95"][1]}})
            print(f"  {{b_:>4}} - {{a_:<4}} s{{seed}} {{sp:<9}} {{d['f1_b']:.3f}} - {{d['f1_a']:.3f}} = {{d['diff']:+.3f}} "
                  f"[{{d['ci95'][0]:+.3f}}, {{d['ci95'][1]:+.3f}}]  ({{what}})")
pd.DataFrame(out).to_csv("runs/eval/e9_paired.csv", index=False)

TEACHERS = {{**{E7_TEST!r}, "SAM 3 text 'crack' (no boxes, E10)": (0.631, 0.695)}}
print("\\nTeachers on the same protocol (test crops / photos):")
for k, (c, p_) in TEACHERS.items():
    print(f"  {{k:<36}} {{c:.3f}} / {{p_:.3f}}")
!cd runs && zip -qr ../e9_eval.zip eval -x '*.png' && ls -lh ../e9_eval.zip
print("Failed commands:", FAILED or "none")"""),
    ])


def e8c():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    rev = f"--sam3-revision {SAM3_HF_REVISION}"
    return make_nb([
        make_cell("markdown", f"""# E8c: direct vs tiled inference, fine-tuned SAM 3 box (Trello: Experiment 8)
{DT_INTRO}

**Model:** SAM 3 box mode fine-tuned on all 1896 train crops in E8 (seed 0, val-crop F1 0.837), GT component boxes as
prompts, pinned as in E8 (`sam3@{SAM3_COMMIT[:7]}`, `facebook/sam3` revision `{SAM3_HF_REVISION[:7]}`). The zero-shot model
was compared in DT3 (direct 0.179 > tiled 0.139 on the test photos). The direct run must reproduce E8 (test photos
F1 0.741) before the tiled result is read. The maps are kept in the zip so that thin-crack precision can be added
later from them without rerunning SAM.

**Attach:** `distill-datasetforme` and the output of the **E8** notebook (its decoder `runs/sam3_box_ft/sam3_box_decoder.pt`
with `config.json`). **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~3 h. **Download:** `e8c_eval.zip`."""),
        make_cell("code", "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", """# ── The fine-tuned decoder: only weights trained with the autocast fix (config.json "autocast"), seed 0 ──
from scripts.crack_eval import sha256
cands = []
for w in Path("/kaggle/input").rglob("sam3_box_decoder.pt"):
    c = w.parent / "config.json"
    cfg = json.loads(c.read_text()) if c.exists() else {}
    if "fresh_casts" in cfg.get("autocast", "") and cfg.get("seed") == 0:
        cands.append(w)
assert cands, "[STOP] attach the output of the fixed E8 run (runs/sam3_box_ft with config.json)"
W = cands[0]
print(f"[E8c] decoder {W}  sha256 {sha256(W)}")"""),
        make_cell("code", GPU_RUN + f"""
BASES = ["sam3_box_ft"]
ARGS = {{"sam3_box_ft": f"--model sam3_box {rev} --weights {{W}}"}}
predict_all([(PY3, ARGS[b], f"{{b}}_{{m}}", split, m) for split in ("valdata", "testdata") for b in BASES for m in ("direct", "tiled")])"""),
        make_cell("code", DT_RESULTS + """
f1d = s['sam3_box_ft_direct']['splits']['testdata']['val_tuned']['f1']
print(f"[Confirm] direct fine-tuned SAM 3 box test photos F1 {f1d:.3f}, E8 0.741")
if abs(f1d - 0.741) > 0.005:
    FAILED.append(f"direct run does not reproduce E8 ({f1d:.3f} vs 0.741)")
!cd runs && zip -qr ../e8c_eval.zip eval logs && ls -lh ../e8c_eval.zip
print("Failed commands:", FAILED or "none")"""),
    ])


def x1():
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    rev = f"--sam3-revision {SAM3_HF_REVISION}"
    return make_nb([
        make_cell("markdown", f"""# X1: cross-dataset generalization (Trello: Cross-Dataset Generalization)
**Question:** which models trained or selected on Crack500 still work on independent crack datasets?

**Test sets** (dataset `crack-ood-eval`, made by `scripts/prepare_ood_datasets.py`; images as stored, EXIF ignored):
* **CFD**: 118 city-asphalt images, 480 x 320, thin cracks (118 parent images).
* **DeepCrack**: 237 test images, 544 x 384, concrete / asphalt / stone (60 parent photos).
* **GAPs384**: 509 crops, 540 x 640 / 540 x 440, German asphalt (286 parent images).

Independence (checked locally, `results/integrity/ood_independence.json`): no external image is a copy or near-copy of a
Crack500 image or of another external set, in any rotation. Prior exposure of SAM's pre-training data to these sets
cannot be checked (SA-1B / SA-Co are not listed image by image) and is stated as unknown.

**Protocol:** every model and checkpoint fixed from Crack500. The images are crop-sized, so every model runs on the
whole image (direct). The map threshold is chosen on the **Crack500 val crops** in this notebook (SAM 3 text: frozen
at 0.20 from E6b, as in E10 / E11) and **never tuned on the external sets**. Box models (SAM 2.1, SAM 3 box) get one
GT box per crack component (oracle prompts); SAM 3 text and the YOLO students get nothing. F1, IoU, clDice, boundary F,
thin recall, thin precision, false positives, 95% intervals over parent images, paired differences, failure examples.

**Models** (each is used if its input is attached; missing ones are listed and skipped):
* YOLO students R0-R5b (dataset `crackdistill-students`) and E11 (output of the E11 notebook);
* SAM 2.1 Large zero-shot; fine-tuned 100% (output of **E7**), 25% (output of **R2 seed 0**), 10% (output of **R5b**);
* SAM 3 text "crack" zero-shot; SAM 3 box zero-shot and fine-tuned (output of the fixed **E8** run).

**Attach:** `distill-datasetforme`, `crack-ood-eval`, `crackdistill-students`, and the outputs of E7, E8, E11, R2 seed 0
and R5b (any subset works). **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~2.5 h. **Download:** `x1_eval.zip`."""),
        make_cell("code", EVAL_INSTALL + "\n!pip install -q ultralytics"),
        *writefiles(),
        make_cell("code", LINK + PHOTO_CHECK + """
# ── The external test sets ──
OOD_SETS = ("cfd", "deepcrack", "gaps384")
EXPECTED = {"cfd": 118, "deepcrack": 237, "gaps384": 509}
metas = sorted(Path("/kaggle/input").rglob("cfd/meta.json"))
assert metas, "[STOP] attach the crack-ood-eval dataset (folders cfd/, deepcrack/, gaps384/)"
OOD = metas[0].parent.parent
for d in OOD_SETS:
    n = len(list((OOD / d / "images").glob("*.png")))
    print(f"[OOD] {d}: {n} images")
    assert n == EXPECTED[d], f"[STOP] {d}: {n} images, expected {EXPECTED[d]}"
"""),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", "from pathlib import Path\n" + DOWNLOAD),
        make_cell("code", """# ── Models from the attached inputs ──
from scripts.crack_eval import sha256
inp = Path("/kaggle/input")
M = {}                       # name -> (python, model arguments, prompt)
STU = {q.stem: q for q in inp.rglob("*.pt") if q.parent.name == "crackdistill-students" or q.stem[:2] in ("R0", "R1", "R2", "R3", "R4", "R5")}
for k in sorted(STU):
    if k.endswith(("_s0", "_s1", "_s2")):
        M[f"yolo_{k}"] = ("python", f"--model yolo --weights {STU[k]}", "none")
e11 = sorted(q for q in inp.rglob("best.pt") if "sam3_text_p0_seed0" in str(q))
if e11:
    M["yolo_E11_s0"] = ("python", f"--model yolo --weights {e11[0]}", "none")
decs = sorted(inp.rglob("sam2_crack_decoder.pt"))
pick = lambda tag: [d for d in decs if tag in str(d)]
M["sam2_zeroshot"] = ("python", "--model sam2.1_large --ckpt-dir checkpoints", "GT boxes")
for name, tag in (("sam2_ft100", "teacher_ft100"), ("sam2_ft25", "p25"), ("sam2_ft10", "p10")):
    if pick(tag):
        M[name] = ("python", f"--model sam2.1_large --ckpt-dir checkpoints --weights {pick(tag)[0]}", "GT boxes")
M["sam3_text"] = (PY3, "--model sam3_text --prompt crack """ + rev + """", "text 'crack'")
M["sam3_box_zs"] = (PY3, "--model sam3_box """ + rev + """", "GT boxes")
for w in inp.rglob("sam3_box_decoder.pt"):
    c = w.parent / "config.json"
    cfg = json.loads(c.read_text()) if c.exists() else {}
    if "fresh_casts" in cfg.get("autocast", "") and cfg.get("seed") == 0:
        M["sam3_box_ft"] = (PY3, f"--model sam3_box """ + rev + """ --weights {w}", "GT boxes")
        break
WANTED = ["yolo_R0_s0", "yolo_R1_s0", "yolo_R2_s0", "yolo_R3_s0", "yolo_R4_s0", "yolo_R5a_s0", "yolo_R5b_s0", "yolo_E11_s0",
          "sam2_ft100", "sam2_ft25", "sam2_ft10", "sam3_box_ft"]
print("[Models]", len(M), "found:", ", ".join(M))
print("[Models] missing (input not attached):", [w for w in WANTED if w not in M] or "none")"""),
        make_cell("code", GPU_RUN + """
# ── Maps: every model on the Crack500 val crops (threshold) and the three external sets, whole images ──
splits = ("valcrop",) + OOD_SETS
jobs = [(py, f"{args} --ood-root {OOD}", n, sp, "direct") for n, (py, args, _) in M.items() for sp in splits]
predict_all(jobs)
assert not FAILED, FAILED"""),
        make_cell("code", """# ── Score: thresholds from Crack500 val crops only (SAM 3 text frozen at 0.20 as in E10 / E11) ──
import pandas as pd
pd.set_option("display.width", 250)
others = [n for n in M if n != "sam3_text"]
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --ood-root {OOD} --out runs/eval --models {' '.join(others)}")
assert run(f"python scripts/crack_eval.py score --crack500 {CRACK500} --ood-root {OOD} --out runs/eval --models sam3_text --freeze valcrop=0.20")
s = json.loads(Path("runs/eval/summary.json").read_text())
cols = ["f1", "iou", "precision", "recall", "cldice", "boundary_f", "thin_recall", "thin_precision", "fp_per_mpx"]
rows = []
for n, (_, _, prompt) in M.items():
    for sp in splits:
        e = s[n]["splits"][sp]["val_tuned"]
        rows.append({"model": n, "prompt": prompt, "split": sp, "threshold": e["threshold"], **{k: e[k] for k in cols},
                     "F1 95% CI": "{:.3f}-{:.3f}".format(*e["ci95"]["f1"]), "ms/img": s[n]["splits"][sp]["meta"]["ms_per_image"]})
df = pd.DataFrame(rows)
df.to_csv("runs/eval/x1_table.csv", index=False)
wide = df.pivot(index="model", columns="split", values="f1")[list(splits)]
wide["prompt"] = [M[n][2] for n in wide.index]
wide["mean external"] = wide[list(OOD_SETS)].mean(1)
print("F1 at the threshold chosen on Crack500 val crops (val crops shown for reference):")
print(wide.sort_values("mean external", ascending=False).to_string(float_format=lambda x: f"{x:.3f}"))
for sp in OOD_SETS:
    print(f"\\n{sp}:")
    print(df[df.split == sp].drop(columns="split").sort_values("f1", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"))"""),
        make_cell("code", """# ── Paired differences on the same external images (95% interval over parent images) ──
PAIRS = [("yolo_R1_s0", "yolo_R2_s0"), ("yolo_R5a_s0", "yolo_R5b_s0"), ("yolo_R3_s0", "yolo_E11_s0"), ("yolo_R0_s0", "yolo_R2_s0"),
         ("sam3_text", "yolo_E11_s0"), ("sam2_ft100", "sam3_box_ft"), ("sam3_box_zs", "sam3_box_ft"), ("yolo_R0_s0", "sam3_text")]
for a_, b_ in PAIRS:
    if a_ in M and b_ in M:
        run(f"python scripts/crack_eval.py compare --out runs/eval --a {a_} --b {b_} --split {' '.join(OOD_SETS)}")
# failure examples: per external set, the images where each of a student, SAM 3 text and the best box teacher does worst
show = [n for n in ("yolo_R2_s0", "sam3_text", "sam3_box_ft") if n in M]
for sp in OOD_SETS:
    for first in show:
        order = [first] + [n for n in show if n != first]
        run(f"python scripts/crack_eval.py examples --crack500 {CRACK500} --ood-root {OOD} --out runs/eval "
            f"--models {' '.join(order)} --split {sp} --n 4 --rank worst")
!cd runs && zip -qr ../x1_eval.zip eval logs && ls -lh ../x1_eval.zip
print("Failed commands:", FAILED or "none")"""),
    ])



SM1_INTRO = """# SM1: clean re-score of the main models on the Crack500 test sets (Trello: Segmentation Metrics)
**Question:** does the overlap in the official split (5 test photos also in train / val, rotated by 90 degrees; report
metrics_checks) change any result or conclusion? Then freeze the evaluation protocol.

* **Maps:** every main model on the val and test crops and photos, under the shared protocol (`crack_eval.py`): YOLO
  students R0-R5b and E11 (tiled at the crop scale on photos), SAM 2.1 zero-shot and fine-tuned 100 / 25 / 10%, SAM 3
  text "crack", SAM 3 box zero-shot and fine-tuned (direct on the whole photo; box models get GT boxes, an oracle prompt).
* **Thresholds:** chosen on the val crops (for crops) and val photos (for photos), never on test; SAM 3 text frozen at
  0.20 / 0.40 as in E10. One photo overlaps the official validation and test splits; the clean/strict test sets exclude it.
  Keep the original validation thresholds fixed to isolate the effect of excluding test images.
* **Clean sets** (fixed in advance from `results/integrity/crack500_split_overlap.json`): *clean* drops the 5 photos whose
  pixels are in train / val (test crops 1093, photos 195); *strict* also drops the photo that shares only its name
  (1087 / 194). Nothing is predicted twice: `scripts/clean_rescore.py` leaves the excluded images out of the sums.
* **Output:** standard / clean / strict for every model, paired differences of the main comparisons on each with 95%
  intervals over parent photos and whether any conclusion changes, and `protocol_v2.json` (metric version, evaluator
  hash, split manifests, excluded stems, thresholds, checkpoint SHA-256).

**Attach:** `distill-datasetforme`, `crackdistill-students`, and the outputs of **E7**, **E8** (fixed run), **E11**,
**R2 seed 0** and **R5b** (as for X1). **Secret:** `HF_TOKEN`. **Accelerator:** GPU T4 x2, Internet on.
**Time:** ~3.5 h (SAM 3 ~50 min per model). **Download:** `sm1_eval.zip`."""

SM1_PAIRS = [("yolo_R0_s0", "yolo_R1_s0"), ("yolo_R1_s0", "yolo_R2_s0"), ("yolo_R2_s0", "yolo_R4_s0"), ("yolo_R5a_s0", "yolo_R5b_s0"),
             ("yolo_R0_s0", "yolo_E11_s0"), ("yolo_R1_s0", "yolo_E11_s0"), ("yolo_R3_s0", "yolo_E11_s0"),
             ("sam3_text", "yolo_E11_s0"), ("yolo_R0_s0", "sam3_text"), ("sam2_zeroshot", "sam2_ft100"),
             ("sam2_ft25", "sam2_ft100"), ("sam2_ft100", "sam3_box_ft"), ("sam3_box_zs", "sam3_box_ft"), ("sam3_text", "sam3_box_zs")]


def sm1():
    """SM1: every main model on val / test, scored standard and on the clean test sets, then the frozen protocol."""
    base = x1()["cells"]
    find = lambda start: next(i for i, c in enumerate(base) if "".join(c["source"]).lstrip().startswith(start))
    link_i = next(i for i, c in enumerate(base) if "OOD_SETS = " in "".join(c["source"]))
    link_src = "".join(base[link_i]["source"]).split("# ── The external test sets ──")[0]
    models_i = find("# ── Models from the attached inputs ──")
    overlap = (ROOT / "results/integrity/crack500_split_overlap.json").read_text()
    pairs = " ".join(f"{a}:{b}" for a, b in SM1_PAIRS)
    cells = [make_cell("markdown", SM1_INTRO)] + base[1:link_i] + [
        make_cell("code", f"%%writefile scripts/clean_rescore.py\n{(ROOT / 'scripts' / 'clean_rescore.py').read_text()}"),
        make_cell("code", f"%%writefile crack500_split_overlap.json\n{overlap}"),
        make_cell("code", link_src),
    ] + base[link_i + 1:models_i + 1] + [
        make_cell("code", GPU_RUN + """
# ── Maps: every model on the val and test crops and photos (YOLO tiled on photos, SAM direct) ──
SPLITS = ("valcrop", "testcrop", "valdata", "testdata")
order = sorted(M, key=lambda n: (M[n][0] != "python", n))          # fast models first
predict_all([(M[n][0], M[n][1], n, sp, "auto") for n in order for sp in SPLITS])
assert not FAILED, FAILED"""),
        make_cell("code", f"""# ── Score: thresholds from validation only (SAM 3 text frozen as in E10) ──
import pandas as pd
pd.set_option("display.width", 250)
others = [n for n in M if n != "sam3_text"]
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(others)}}")
if "sam3_text" in M:
    assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models sam3_text --freeze valcrop=0.20 valdata=0.40")
s = json.loads(Path("runs/eval/summary.json").read_text())
rows = []
for n, (_, _, prompt) in M.items():
    for sp in SPLITS:
        e = s[n]["splits"][sp]["val_tuned"]
        rows.append({{"model": n, "prompt": prompt, "split": sp, "thr": e["threshold"], **{{k: e[k] for k in
                     ("f1", "precision", "recall", "iou", "cldice", "boundary_f", "thin_recall", "thin_precision")}},
                     "F1 95% CI": "{{:.3f}}-{{:.3f}}".format(*e["ci95"]["f1"]), "ms/img": s[n]["splits"][sp]["meta"]["ms_per_image"]}})
df = pd.DataFrame(rows)
df.to_csv("runs/eval/sm1_standard_table_v2.csv", index=False)
print(df.pivot(index="model", columns="split", values="f1")[list(SPLITS)].to_string(float_format=lambda x: f"{{x:.3f}}"))"""),
        make_cell("code", f"""# ── Clean re-score, paired comparisons, frozen protocol ──
pairs = " ".join(p for p in "{pairs}".split() if all(x in M for x in p.split(":")))
assert run(f"python scripts/clean_rescore.py --out runs/eval --overlap crack500_split_overlap.json --models {{' '.join(M)}} "
           f"--pairs {{pairs}} --report runs/eval/clean_rescore_v2.json --protocol runs/eval/protocol_v2.json")
cr = json.loads(Path("runs/eval/clean_rescore_v2.json").read_text())
changed = {{k: v["conclusion_changed"] for k, v in cr["pairs"].items() if v["conclusion_changed"]}}
print("[conclusions] changed on the clean / strict sets:", json.dumps(changed, indent=1) if changed else "none")
!cd runs && zip -qr ../sm1_eval.zip eval logs -x 'eval/*/*/*.png' && ls -lh ../sm1_eval.zip
print("Failed commands:", FAILED or "none")"""),
    ]
    return make_nb(cells)


# Test F1 (crops, photos) of the references under protocol v1, standard test sets (SM1, 2026-12-21)
SM1_REF = {"SAM 3 text 'crack', zero-shot (E10)": (0.631, 0.695), "SAM 3 box ft (GT boxes, E8)": (0.774, 0.741),
           "SAM 2.1 L ft 100% (GT boxes, E7)": (0.777, 0.575), "YOLO R0, 100% GT": (0.732, 0.708),
           "YOLO E11, SAM 3 text labels": (0.689, 0.691),
           "E8t run 1, 1 epoch (bf16), seed 0": (0.740, 0.715), "E8t run 1, 1 epoch (bf16), seed 1": (0.743, 0.702),
           "E8t run 2, 1 epoch (fp32), seed 0": (0.740, 0.720), "E8t run 2, 1 epoch (fp32), seed 1": (0.738, 0.702)}
E8T_SEEDS = (0, 1)
E8T_INTRO = f"""# E8t: fine-tuning SAM 3's text (concept) mode, prompt "crack" (Trello: Experiment 8)
SAM 3 text is the only teacher that needs neither GT masks nor GT boxes at test time (zero-shot test F1 0.631 crops,
0.695 photos). This run fine-tunes its detector on the 1896 train crops.

**Run 3.** Runs 1 (bfloat16) and 2 (float32) both stopped in epoch 2 on non-finite gradients in every trained module,
so their results are one-epoch checkpoints. Cause, found from run 2's logs: the presence loss is a focal loss with
gamma = 0, and Meta's Triton backward computes (1 - p_t) ** (gamma - 1), which is inf * 0 = NaN once the presence logit
saturates. Every Crack500 crop has a crack, so the presence target is always 1 and the logit saturates in epoch 2.
Run 3 computes that one loss with the same formula in plain PyTorch (`focal_gamma0`, identical value, finite gradient);
the smoke test shows Meta's kernel giving NaN and the patched loss not. Training stays in float32 (faster on a T4 than
bfloat16: 1.37 vs 2.1 s per step); validation and prediction keep `crack_eval.py`'s bfloat16 autocast. The evaluator is
metric version 2 (protocol v2, clean test sets primary).

**What is trained** (read in Meta's code at `sam3@{SAM3_COMMIT[:7]}`): the fusion encoder and decoder, the score head
and the segmentation head. **Frozen:** the ViT and its neck (the ViT cannot run with gradients at this commit), the
text encoder (one fixed prompt) and the geometry encoder (no boxes). **Loss:** Meta's own detector loss imported from
`sam3/train/loss`: Hungarian matching, box L1 + GIoU, classification with presence loss, and the mask loss (focal + Dice)
that Meta's example config ships commented out; one-to-many queries with weight 2. **Optimiser:** Meta's transformer
settings (AdamW 8e-5, weight decay 0.1, clip 0.1, batch 1, inverse-square-root schedule), float32 training.
**Targets:** GT components >= 50 px as boxes + masks.

**Steps**
1. **Smoke test (gate):** the cached-ViT path must give the same zero-shot val F1 as `crack_eval.py` (within 0.005),
   and 40 steps on 8 crops must lower the loss and raise F1. Also measures seconds per step.
2. **Cache** the frozen ViT output once per crop on both GPUs (1-2 flip variants, by free disk), then verify it.
3. **Train seeds 0 and 1 in parallel** (one per GPU). The number of epochs is set from the measured speed to fit the
   session (at most 20, Meta's setting). Best epoch by val-crop F1 over the threshold grid.
4. **Check:** the shared protocol must reproduce training's val F1 at 0.5 within 0.02 (the E8 lesson).
5. **Shared protocol v1:** both seeds on val / test crops and photos (direct), thresholds from val; `crack_eval.py` is
   unchanged (the weights are loaded through `sam3_text_finetune.py predict`), so the evaluator hash of protocol v1 holds.
   Paired comparisons with the SM1 per-image results are done afterwards.

**Attach:** `distill-datasetforme`. **Secret:** `HF_TOKEN` (tick it, then restart). **Accelerator:** GPU T4 x2,
Internet on. **Time:** the notebook sizes training to finish in ~11.5 h. **Download:** `e8t_eval.zip`."""


def e8t():
    """E8t: SAM 3 text-mode fine-tuning (frozen ViT + text encoder, Meta's loss with masks), two seeds, protocol v1."""
    env = SAM3_ENV.replace("git+https://github.com/facebookresearch/sam3.git'",
                           f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}'")
    env += 'assert run(f"uv pip install -q --python {PY3} torchmetrics"), "[FATAL] torchmetrics (imported by Meta\'s loss)"\n'
    files = EVAL_FILES + ["sam3_text_finetune"]
    ref = {k: list(v) for k, v in SM1_REF.items()}
    return make_nb([
        make_cell("markdown", E8T_INTRO),
        make_cell("code", "import time\nSTART = time.time()          # the session budget counts from here\n"
                          "!mkdir -p scripts checkpoints runs\n!pip install -q scikit-image\n"
                          "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        *[make_cell("code", f"%%writefile scripts/{f}.py\n{(ROOT / 'scripts' / f'{f}.py').read_text()}") for f in files],
        make_cell("code", LINK + PHOTO_CHECK),
        make_cell("code", RUN + "\n" + env),
        make_cell("code", GPU_RUN + f"""
REV = "{SAM3_HF_REVISION}"
assert HF_OK, "[STOP] no access to facebook/sam3: attach the HF_TOKEN secret to this notebook and re-run"
FT = f"{{PY3}} scripts/sam3_text_finetune.py"
SEEDS = {E8T_SEEDS!r}
# ── Step 1: smoke test (gate) ──
assert run(f"CUDA_VISIBLE_DEVICES=0 {{FT}} smoke --crack500 {{CRACK500}} --revision {{REV}} --n 8 --steps 40 "
           f"--out runs/sam3_text_ft"), "[STOP] smoke test failed: see the output above"
SMOKE = json.loads(Path("runs/sam3_text_ft/smoke.json").read_text())
print(json.dumps({{k: v for k, v in SMOKE.items() if k != "loss_curve"}}, indent=1))"""),
        make_cell("code", """# ── Step 2: cache the frozen ViT output (both GPUs), then verify it ──
import shutil
CACHE = Path("/tmp/sam3_trunk")
CACHE.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(CACHE).free / 2**30
PER_VARIANT, VAL = 1896 * 10.6 / 1024, 348 * 10.6 / 1024          # GB (1024 x 72 x 72, 2 bytes)
VARIANTS = 2 if free > 2 * PER_VARIANT + VAL + 8 else 1 if free > PER_VARIANT + VAL + 4 else 0
print(f"[cache] {free:.0f} GB free -> {VARIANTS} flip variant(s): {['none', 'h'][:VARIANTS]}")
assert VARIANTS, "[STOP] not enough local disk for the cache"

def on_gpus(cmd, tag):
    def worker(g):
        log = Path(f"runs/logs/{tag}_gpu{g}.log")
        c = f"CUDA_VISIBLE_DEVICES={g} {cmd} --shard {g}/{NGPU} > {log} 2>&1"
        ok = subprocess.run(c, shell=True).returncode == 0
        print(f"[gpu{g}] {'done' if ok else 'FAILED'}: {tag}", flush=True)
        if not ok:
            FAILED.append(c)
            print(log.read_text()[-3000:])
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
    [t.start() for t in ts]
    [t.join() for t in ts]
t0 = time.time()
for split in ("valcrop", "traincrop"):
    on_gpus(f"{FT} cache --crack500 {CRACK500} --revision {REV} --split {split} --variants {VARIANTS} --cache-dir {CACHE}",
            f"cache_{split}")
assert not FAILED, FAILED
print(f"[cache] {len(list(CACHE.glob('*.npz')))} files in {(time.time() - t0) / 60:.0f} min, "
      f"{shutil.disk_usage(CACHE).free / 2**30:.0f} GB left")
assert run(f"CUDA_VISIBLE_DEVICES=0 {FT} verify --crack500 {CRACK500} --revision {REV} --cache-dir {CACHE} "
           f"--variants {VARIANTS} --n 16 --out runs/sam3_text_ft"), "[STOP] cache failed verification"
"""),
        make_cell("code", """# ── Step 3: train seeds in parallel (one GPU each); epochs sized to the session ──
import sys
sys.path.insert(0, ".")
from scripts.sam3_text_finetune import budget_epochs
elapsed_h = (time.time() - START) / 3600
PREDICT_H = 0.3 + 1.0 * len(SEEDS) / NGPU * 2              # run 1: 1722 maps per seed at 3.4 s/image, 2.1 h for 2 seeds
BUDGET_H = min(7.0, 11.4 - elapsed_h - PREDICT_H)
EPOCHS = budget_epochs(BUDGET_H, 1896, SMOKE["s_per_step"] * 1.1, 348, SMOKE["s_per_val"] * 1.1)
print(f"[train] {elapsed_h:.1f} h used, training budget {BUDGET_H:.1f} h -> {EPOCHS} epochs "
      f"({SMOKE['s_per_step']:.2f} s/step, {SMOKE['s_per_val']:.2f} s/val image in the smoke test)")
assert EPOCHS >= 2, "[STOP] not enough session time left for 2 epochs"
DEADLINE = START + (11.4 - PREDICT_H) * 3600     # training stops between epochs before this (the estimate can be off)

def train(seed, g):
    log = Path(f"runs/logs/train_s{seed}.log")
    c = (f"CUDA_VISIBLE_DEVICES={g} {FT} train --crack500 {CRACK500} --revision {REV} --cache-dir {CACHE} "
         f"--variants {VARIANTS} --epochs {EPOCHS} --seed {seed} --deadline {DEADLINE} "
         f"--out runs/sam3_text_ft_s{seed} > {log} 2>&1")
    ok = subprocess.run(c, shell=True).returncode == 0
    print(f"[gpu{g}] seed {seed} {'done' if ok else 'FAILED'}", flush=True)
    if not ok:
        # a seed that crashed after saving a best epoch is still evaluated (recorded as incomplete in the zip)
        TRAIN_FAILED.append(c)
        print(log.read_text()[-4000:])
TRAIN_FAILED = []
ts = [threading.Thread(target=train, args=(s, i % NGPU)) for i, s in enumerate(SEEDS)]
[t.start() for t in ts]
[t.join() for t in ts]
for s in SEEDS:
    for line in Path(f"runs/logs/train_s{s}.log").read_text().splitlines():
        if line.startswith(("[epoch", "[train] best")):
            print(f"s{s}", line[:400])
W = {s: Path(f"runs/sam3_text_ft_s{s}/sam3_text_ft.pt") for s in SEEDS}
W = {s: w for s, w in W.items() if w.exists()}
assert W, "[STOP] no seed beat zero-shot on val: nothing saved"
if TRAIN_FAILED:
    Path("runs/logs/train_failed.txt").write_text("\\n".join(TRAIN_FAILED) + "\\n")
    print(f"[WARN] {len(TRAIN_FAILED)} training run(s) stopped early; their best saved epoch is evaluated")
from scripts.crack_eval import sha256
for s, w in W.items():
    print(f"[E8t] seed {s}: {w} ({w.stat().st_size / 1e6:.0f} MB) sha256 {sha256(w)}")
shutil.rmtree(CACHE, ignore_errors=True)
print(f"[time] {(time.time() - START) / 3600:.1f} h used")"""),
        make_cell("code", f"""# ── Steps 4-5: shared protocol v1 (crack_eval.py unchanged; weights loaded by sam3_text_finetune.py predict) ──
def predict_ft(jobs):
    \"\"\"jobs: (name, weights, split). Each job runs as NGPU shards in parallel, then is merged.\"\"\"
    def worker(g):
        for name, w, split in jobs:
            log = Path(f"runs/logs/{{name}}_{{split}}_gpu{{g}}.log")
            cmd = (f"CUDA_VISIBLE_DEVICES={{g}} {{FT}} predict --model sam3_text --prompt crack --sam3-revision {{REV}} "
                   f"--weights {{w}} --name {{name}} --split {{split}} --mode direct --shard {{g}}/{{NGPU}} "
                   f"--crack500 {{CRACK500}} --out runs/eval > {{log}} 2>&1")
            t0 = time.time()
            ok = subprocess.run(cmd, shell=True).returncode == 0
            print(f"[gpu{{g}}] {{'done' if ok else 'FAILED'}} {{name}}/{{split}} in {{(time.time() - t0) / 60:.1f}} min", flush=True)
            if not ok:
                FAILED.append(cmd)
                print(log.read_text()[-3000:], flush=True)
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(NGPU)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for name, _, split in jobs:
        run(f"python scripts/crack_eval.py merge --out runs/eval --name {{name}} --split {{split}}")

NAMES = {{s: f"sam3_text_ft_s{{s}}" for s in W}}
# Check first on the val crops: the shared protocol must reproduce training's val F1 at 0.5
predict_ft([(NAMES[s], W[s], "valcrop") for s in W])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(NAMES.values())}}")
s_ = json.loads(Path("runs/eval/summary.json").read_text())
for s in W:
    import torch
    best = torch.load(W[s], map_location="cpu", weights_only=False)["val"]
    shared = s_[NAMES[s]]["splits"]["valcrop"]["fixed_0.5"]["f1"]
    print(f"[Check] seed {{s}}: val-crop F1 at 0.5, training {{best['f1_at_0.5']:.3f}}, shared protocol {{shared:.3f}}")
    assert abs(best["f1_at_0.5"] - shared) <= 0.02, "[STOP] the shared protocol does not reproduce training's val F1"
predict_ft([(NAMES[s], W[s], sp) for s in W for sp in ("valdata", "testcrop", "testdata")])
assert not FAILED, FAILED
assert run(f"python scripts/crack_eval.py score --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(NAMES.values())}}")
import pandas as pd
pd.set_option("display.width", 250)
s_ = json.loads(Path("runs/eval/summary.json").read_text())
SPLITS = ("valcrop", "testcrop", "valdata", "testdata")
cols = ["threshold", "f1", "precision", "recall", "iou", "cldice", "boundary_f", "thin_recall", "thin_precision"]
rows = [{{"model": n, "split": sp, **{{k: s_[n]["splits"][sp]["val_tuned"][k] for k in cols}},
         "F1 95% CI": "{{:.3f}}-{{:.3f}}".format(*s_[n]["splits"][sp]["val_tuned"]["ci95"]["f1"]),
         "ms/img": s_[n]["splits"][sp]["meta"]["ms_per_image"]}} for n in NAMES.values() for sp in SPLITS]
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format=lambda x: f"{{x:.3f}}"))
df.to_csv("runs/eval/e8t_table.csv", index=False)
REF = {ref!r}
print("\\nTest F1, threshold from val, protocol v1 standard test sets:")
for n in NAMES.values():
    print(f"  {{n:<40}} crops {{s_[n]['splits']['testcrop']['val_tuned']['f1']:.3f}}   photos {{s_[n]['splits']['testdata']['val_tuned']['f1']:.3f}}")
for k, (c, p_) in REF.items():
    print(f"  {{k:<40}} crops {{c:.3f}}   photos {{p_:.3f}}   (SM1)")
run(f"python scripts/crack_eval.py examples --crack500 {{CRACK500}} --out runs/eval --models {{' '.join(NAMES.values())}} --split testcrop --n 10")
for s in W:
    d = Path(f"runs/eval/train_s{{s}}"); d.mkdir(exist_ok=True)
    for f in Path(f"runs/sam3_text_ft_s{{s}}").glob("*.json"):
        shutil.copy(f, d / f.name)
    (d / "weights.sha256").write_text(f"{{sha256(W[s])}}  sam3_text_ft.pt\\n")
for f in ("smoke.json", "cache_check.json"):
    if Path(f"runs/sam3_text_ft/{{f}}").exists():
        shutil.copy(f"runs/sam3_text_ft/{{f}}", f"runs/eval/{{f}}")
!cd runs && zip -qr ../e8t_eval.zip eval logs -x 'eval/*/*/*.png' && ls -lh ../e8t_eval.zip
print(f"[time] {{(time.time() - START) / 3600:.1f}} h used")
print("Failed commands:", FAILED or "none")"""),
    ])


def main():
    OUT.mkdir(exist_ok=True)
    for name, nb in [("T0_sam_bakeoff.ipynb", t0()), ("T1_sam2_teacher_finetune.ipynb", t1()), ("T2_sam3_zeroshot.ipynb", t2()),
                     ("E6_zero_shot_sam1_sam2_sam3.ipynb", e6()), ("E6b_sam3_text_prompt.ipynb", e6b()), ("E7_finetuned_sam2_eval.ipynb", e7()), ("E10_sam3_text_test.ipynb", e10()),
                     ("DT1_sam2_direct_vs_tiled.ipynb", dt1()), ("DT2_sam3_direct_vs_tiled.ipynb", dt2()),
                     ("DT3_sam3_box_direct_vs_tiled.ipynb", dt3()), ("RS_rescore_archives.ipynb", rs()),
                     ("E11a_context_comparison.ipynb", e11a()), ("E8_sam3_box_finetune.ipynb", e8()),
                     ("E8b_sam3_box_debug.ipynb", e8b()), ("E8_sam3_box_finetune_seed1.ipynb", e8(seed=1)), ("E8c_sam3_box_ft_direct_vs_tiled.ipynb", e8c()), ("X1_cross_dataset.ipynb", x1()), ("SM1_clean_rescore.ipynb", sm1()), ("E8t_sam3_text_finetune.ipynb", e8t()), ("E9_students_shared_protocol.ipynb", e9())]:
        (OUT / name).write_text(json.dumps(nb, indent=1) + "\n")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
