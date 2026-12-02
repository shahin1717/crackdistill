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


def main():
    OUT.mkdir(exist_ok=True)
    for name, nb in [("T0_sam_bakeoff.ipynb", t0()), ("T1_sam2_teacher_finetune.ipynb", t1()), ("T2_sam3_zeroshot.ipynb", t2()),
                     ("E6_zero_shot_sam1_sam2_sam3.ipynb", e6()), ("E6b_sam3_text_prompt.ipynb", e6b()), ("E7_finetuned_sam2_eval.ipynb", e7()), ("E10_sam3_text_test.ipynb", e10()),
                     ("DT1_sam2_direct_vs_tiled.ipynb", dt1()), ("DT2_sam3_direct_vs_tiled.ipynb", dt2())]:
        (OUT / name).write_text(json.dumps(nb, indent=1) + "\n")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
