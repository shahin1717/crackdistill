#!/usr/bin/env python3
"""
Build the teacher notebooks in teacher_notebooks/ (separate from the student training notebooks).

  T0_sam_bakeoff.ipynb            zero-shot SAM 2.1 (4 sizes) and SAM 1 (3 sizes) on val, same box prompts
  T1_sam2_teacher_finetune.ipynb  SAM 2.1 zero-shot -> fine-tune decoder on cracks -> gate (val F1 > 0.80) -> re-cache logits
  T2_sam3_zeroshot.ipynb          SAM 3 zero-shot with the text prompt "crack", same metrics (bake-off; optional)
  E6_zero_shot_sam1_sam2_sam3.ipynb   Trello "Experiment 6": SAM 1 / 2.1 / 3 zero-shot under scripts/crack_eval.py
  E7_finetuned_sam2_eval.ipynb        Trello "Experiment 7": zero-shot vs 10% / 25% / 100% fine-tuned SAM 2.1 Large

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


def main():
    OUT.mkdir(exist_ok=True)
    for name, nb in [("T0_sam_bakeoff.ipynb", t0()), ("T1_sam2_teacher_finetune.ipynb", t1()), ("T2_sam3_zeroshot.ipynb", t2()),
                     ("E6_zero_shot_sam1_sam2_sam3.ipynb", e6()), ("E6b_sam3_text_prompt.ipynb", e6b()), ("E7_finetuned_sam2_eval.ipynb", e7())]:
        (OUT / name).write_text(json.dumps(nb, indent=1) + "\n")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
