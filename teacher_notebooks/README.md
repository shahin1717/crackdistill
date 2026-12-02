# Teacher notebooks

Is the teacher better than the student? KD is worth running only if it is. Built by `scripts/build_teacher_notebooks.py`.

| Notebook | Does | Attach | Time (T4) | Download |
| :--- | :--- | :--- | :---: | :--- |
| `T0_sam_bakeoff.ipynb` | Zero-shot SAM 2.1 (tiny, small, base_plus, large) and SAM 1 (ViT-B, L, H) on val, same box prompts | `distill-datasetforme` | ~20 min | `runs/teacher_bakeoff/bakeoff_valcrop.json` |
| `T1_sam2_teacher_finetune.ipynb` | SAM 2.1 zero-shot → fine-tune decoder on cracks → gate → re-cache logits | `distill-datasetforme` | ~1.5–2 h | `runs/teacher_ft/`, `teacher_logits_ft.zip` (if gate passed) |
| `T2_sam3_zeroshot.ipynb` | SAM 3 zero-shot, text prompt "crack" (bake-off, optional) | `distill-datasetforme` + secret `HF_TOKEN` | ~20 min | printed table, `runs/teacher_sam3/` |
| `E6_zero_shot_sam1_sam2_sam3.ipynb` | Trello Experiment 6: SAM 1 (B, L, H), SAM 2.1 (4 sizes) and SAM 3 (box, and text prompts) zero-shot on val crops + full val photos, one protocol | `distill-datasetforme` + secret `HF_TOKEN` (access to `facebook/sam3`) | ~1.5 h | `e6_eval.zip` |
| `E7_finetuned_sam2_eval.ipynb` | Trello Experiment 7: SAM 2.1 Large zero-shot vs fine-tuned on 10% / 25% / 100%; the 1418 held-out train crops + val / test crops and photos | `distill-datasetforme` + outputs of R2 seed 0 and R5b seed 0 | ~3 h | `e7_eval.zip` |
| `E10_sam3_text_test.ipynb` | Trello Experiment 10: frozen SAM 3 text prompt "crack" (pinned code + checkpoint, thresholds 0.20 crops / 0.40 photos) on the 1124 test crops and 200 test photos; validation must reproduce E6b first | `distill-datasetforme` + secret `HF_TOKEN` | ~2 h | `e10_eval.zip` |
| `DT1_sam2_direct_vs_tiled.ipynb` | Trello "Direct vs Tiled Inference": SAM 2.1 Large zero-shot / ft 25% / ft 100% and the YOLO students R2 (and R0 if attached) on the 50 val and 200 test photos, whole photo vs x0.8 512-px tiles (stride 256), thresholds per model and mode from val; paired table, seam / edge bands, overlays | `distill-datasetforme` + E7 output + R2 seed-0 output; GPU T4 x2 | ~1.5 h | `dt1_eval.zip` |
| `DT2_sam3_direct_vs_tiled.ipynb` | Same for SAM 3 text "crack" (pinned as E10; `WITH_BOX = True` adds SAM 3 box); direct val photos must reproduce E10 (0.782) first | `distill-datasetforme` + secret `HF_TOKEN`; GPU T4 x2 | ~4.5 h | `dt2_eval.zip` |

**Gate:** fine-tuned teacher val pixel F1 > 0.80 (the student is ~0.73). If it fails, KD on this teacher is not worth running.

**Metrics** (val crops, prompts = one box per GT component ≥ 50 px, exactly as the KD logits were made):
pixel precision / recall / F1, mean per-image IoU, thin-crack recall (local width ≤ 4 px).

**Check in the log:** `[Dataset] ... {'traincrop': 1896, 'valcrop': 348, 'testcrop': 1124}` and the `[Gate]` line.

**E6 / E7 protocol** (Trello: Segmentation Metrics): `scripts/crack_eval.py` saves a probability map per image, then scores
every model the same way: precision, recall, F1 (Dice), IoU, mIoU, mean Dice, clDice, boundary F-score (2 px), thin-crack
recall; at threshold 0.5 and at a threshold chosen on val only; crops and full photos separately; per-image CSVs.
Crack500 has no crack-free crops, so false positives on crack-free pavement are reported as unavailable.
