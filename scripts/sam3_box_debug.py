#!/usr/bin/env python3
"""
E8 check: the fine-tuned SAM 3 box decoder scored val-crop F1 0.804 inside sam3_box_finetune.py (cached features +
decode) but 0.357 in crack_eval.py (SAM3Box -> predict_inst), while zero-shot gave 0.547 in both. This script runs the
same val crops through every step between the two paths and prints F1 (logit > 0) for each, so the step that changes
the result is visible:

  A  training path: features cached as fp16 with the ZERO-SHOT model, fine-tuned decoder      (= training's evaluate)
  B  as A, features kept in float32                                                          (fp16 cache effect)
  C  features recomputed AFTER loading the fine-tuned weights (set_image uses conv_s0/conv_s1 of the loaded decoder)
  D  predict_inst on the same model object, fine-tuned weights                               (SAM 3's own path)
  E  crack_eval.SAM3Box(weights=...).predict, a fresh model                                  (= the E8 shared-protocol run)

It also lists which tensors of the decoder / prompt encoder differ from the zero-shot checkpoint, and the decoder's
train/eval flags. Runs in the SAM 3 environment, one GPU, a few minutes.

Usage: python scripts/sam3_box_debug.py --crack500 DIR --weights sam3_box_decoder.pt --revision REV [--n 40]
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.crack_eval import SAM3Box, sigmoid
from scripts.sam2_teacher_finetune import accumulate, decode, instances, new_acc, pairs, read_pair, summarize
from scripts.sam3_box_finetune import BoxModel


def load_into(bm, state):
    bm.model.sam_mask_decoder.load_state_dict(state["sam_mask_decoder"])
    bm.model.sam_prompt_encoder.load_state_dict(state["sam_prompt_encoder"])


def f1_of(fn, items):
    acc = new_acc()
    for img, gt, boxes in items:
        accumulate(acc, fn(img, gt, boxes), gt)
    s = summarize(acc)
    return {k: round(s[k], 4) for k in ("precision", "recall", "f1")}


def capture(model):
    """Forward hooks on the interactive prompt encoder and mask decoder; returns the dict they fill."""
    tr, got = model.inst_interactive_predictor.model, {}
    def enc(_, args, kwargs, out):
        got["points"] = [t.detach().float().cpu() for t in kwargs["points"]]
        got["sparse"], got["dense"] = out[0].detach().float().cpu(), out[1].detach().float().cpu()
    def dec(_, args, kwargs, out):
        for k in ("image_embeddings", "image_pe", "sparse_prompt_embeddings", "dense_prompt_embeddings"):
            got[k] = kwargs[k].detach().float().cpu()
        got["high_res_0"], got["high_res_1"] = [t.detach().float().cpu() for t in kwargs["high_res_features"]]
        got["multimask_output"], got["repeat_image"] = kwargs["multimask_output"], kwargs["repeat_image"]
        got["low_res_masks"], got["iou_pred"] = out[0].detach().float().cpu(), out[1].detach().float().cpu()
    got["_hooks"] = [tr.sam_prompt_encoder.register_forward_hook(enc, with_kwargs=True),
                     tr.sam_mask_decoder.register_forward_hook(dec, with_kwargs=True)]
    return got


def run_one(model, proc, img, boxes):
    """predict_inst on one crop with hooks attached; returns the captured tensors and the final logits."""
    got = capture(model)
    with torch.no_grad():
        st = proc.set_image(Image.fromarray(img))
        logits, _, _ = model.predict_inst(st, point_coords=None, point_labels=None, box=boxes,
                                          multimask_output=False, return_logits=True)
    got["logits"] = torch.from_numpy(np.asarray(logits, np.float32))
    for h in got.pop("_hooks"):
        h.remove()
    return got


def compare(a):
    """Keep everything of the training-side model (BoxModel + fine-tuned weights) on the CPU, build crack_eval's
    SAM3Box, and print every weight, buffer, train flag and intermediate tensor that differs."""
    img_p, m_p = next(x for x in pairs(Path(a.crack500) / "valcrop") if len(instances(read_pair(*x)[1])[1]))
    img, gt = read_pair(img_p, m_p)
    _, boxes = instances(gt)
    state = torch.load(a.weights, map_location="cpu")
    bm = BoxModel(a.revision)
    load_into(bm, state)
    bm.sam3.eval()
    ref = run_one(bm.sam3, bm.proc, img, boxes)
    crops = []
    for ip_, mp_ in pairs(Path(a.crack500) / "valcrop")[:12]:
        im, g = read_pair(ip_, mp_)
        bx = instances(g)[1]
        if len(bx):
            crops.append((ip_.stem, im, g, bx, run_one(bm.sam3, bm.proc, im, bx)["logits"].reshape(-1, *g.shape) > 0))
    sd_ref = {k: v.detach().cpu().clone() for k, v in bm.sam3.state_dict().items()}
    buf_ref = {k: v.detach().cpu().clone() for k, v in bm.sam3.named_buffers() if k not in sd_ref}
    train_ref = sorted(n for n, m in bm.sam3.named_modules() if m.training)
    del bm
    torch.cuda.empty_cache()

    ce = SAM3Box("cuda", a.revision, a.weights)
    sd = ce.model.state_dict()
    only = sorted(set(sd) ^ set(sd_ref))
    diff = sorted(((float((sd[k].detach().float().cpu() - sd_ref[k].float()).abs().max()), k) for k in sd if k in sd_ref
                   and sd[k].shape == sd_ref[k].shape and not torch.equal(sd[k].detach().cpu(), sd_ref[k])), reverse=True)
    print(f"\n[compare] crop {img_p.stem}, {len(boxes)} boxes", flush=True)
    print(f"[compare] state_dict keys only in one model: {only[:10] or 'none'}")
    print(f"[compare] tensors that differ: {len(diff)} of {len(sd)}")
    for d, k in diff[:25]:
        print(f"    {k}  max |diff| {d:.3e}")
    bufs = {k: v.detach().cpu() for k, v in ce.model.named_buffers() if k not in sd}
    bdiff = [k for k in bufs if k not in buf_ref or bufs[k].shape != buf_ref[k].shape or not torch.equal(bufs[k], buf_ref[k])]
    print(f"[compare] non-persistent buffers (not in any checkpoint): {len(bufs)}, differing: {bdiff[:20] or 'none'}")
    train_ce = sorted(n for n, m in ce.model.named_modules() if m.training)
    print(f"[compare] modules in train mode: training-side {len(train_ref)} {train_ref[:8]}, crack_eval {len(train_ce)} {train_ce[:8]}")
    out = run_one(ce.model, ce.proc, img, boxes)
    print("[compare] intermediate tensors, training-side vs crack_eval (max |diff|):")
    for k, v in ref.items():
        w = out.get(k)
        if isinstance(v, list):
            print(f"    {k:<26} " + ", ".join(f"{float((x - y).abs().max()):.3e}" for x, y in zip(v, w)))
        elif torch.is_tensor(v):
            same_shape = w is not None and v.shape == w.shape
            print(f"    {k:<26} {tuple(v.shape)} vs {tuple(w.shape) if w is not None else None}  "
                  + (f"{float((v - w).abs().max()):.3e}" if same_shape else "SHAPE DIFFERS"))
        else:
            print(f"    {k:<26} {v} vs {w}")
    print("[compare] per crop: boxes | GT px | training-side predict_inst | crack_eval model predict_inst | "
          "crack_eval SAM3Box.predict (pixels, F1 vs GT)")
    f1 = lambda p, g: 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
    for stem, im, g, bx, mref in crops:
        mref = mref.numpy().any(0)
        mce = (run_one(ce.model, ce.proc, im, bx)["logits"].reshape(-1, *g.shape) > 0).numpy().any(0)
        mpr = ce.predict(im, bx) > 0.5
        gb = g.astype(bool)
        print(f"    {stem:<28} {len(bx):>3} {gb.sum():>6} | {mref.sum():>6} {f1(mref, gb):.3f} | {mce.sum():>6} "
              f"{f1(mce, gb):.3f} | {mpr.sum():>6} {f1(mpr, gb):.3f}", flush=True)
    print(f"[compare] pixels > 0: training-side {int((ref['logits'] > 0).sum())}, crack_eval {int((out['logits'] > 0).sum())}",
          flush=True)


def warmup(a):
    """Same crops, one process, per crop F1 for each order of operations, plus the dtypes seen by the decoder:
      1 fresh model, fine-tuned weights loaded first, SAM 3 predict_inst                       (= crack_eval)
      2 the same model, our training path: BoxModel.features + decode
      3 the same model, predict_inst again (after step 2 ran)
      4 a NEW model: one zero-shot predict_inst first, then fine-tuned weights, predict_inst   (= order of training)
      5 a NEW model: zero-shot BoxModel.features + decode first, then fine-tuned weights, predict_inst
    """
    state = torch.load(a.weights, map_location="cpu")
    crops = []
    for ip_, mp_ in pairs(Path(a.crack500) / "valcrop")[:14]:
        im, g = read_pair(ip_, mp_)
        bx = instances(g)[1]
        if len(bx):
            crops.append((ip_.stem, im, g.astype(bool), bx))
    f1 = lambda p, g: 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)

    def inst(bm, im, bx):
        got = capture(bm.sam3)
        with torch.no_grad():
            st = bm.proc.set_image(Image.fromarray(im))
            dt = {k: str(v.dtype) for k, v in zip(("fpn0", "fpn1", "fpn2"), st["backbone_out"]["sam2_backbone_out"]["backbone_fpn"])}
            lg, _, _ = bm.sam3.predict_inst(st, point_coords=None, point_labels=None, box=bx, multimask_output=False,
                                            return_logits=True)
        for h in got.pop("_hooks"):
            h.remove()
        return (np.asarray(lg, np.float32).reshape(-1, *im.shape[:2]) > 0).any(0), dt

    def dec(bm, im, bx):
        with torch.no_grad():
            bm.use(bm.features(im), im.shape[:2])
            return (decode(bm, bx)[1][:, 0] > 0).any(0).cpu().numpy()

    rows = {c[0]: [] for c in crops}
    bm = BoxModel(a.revision)
    load_into(bm, state); bm.sam3.eval()
    for stem, im, g, bx in crops:
        m, dt = inst(bm, im, bx); rows[stem].append(f1(m, g))
    print(f"[warmup] dtypes of the set_image features: {dt}", flush=True)
    for stem, im, g, bx in crops:
        rows[stem].append(f1(dec(bm, im, bx), g))
    for stem, im, g, bx in crops:
        rows[stem].append(f1(inst(bm, im, bx)[0], g))
    del bm; torch.cuda.empty_cache()

    bm = BoxModel(a.revision); bm.sam3.eval()
    inst(bm, crops[0][1], crops[0][3])
    load_into(bm, state); bm.sam3.eval()
    for stem, im, g, bx in crops:
        rows[stem].append(f1(inst(bm, im, bx)[0], g))
    del bm; torch.cuda.empty_cache()

    bm = BoxModel(a.revision); bm.sam3.eval()
    dec(bm, crops[0][1], crops[0][3])
    load_into(bm, state); bm.sam3.eval()
    for stem, im, g, bx in crops:
        rows[stem].append(f1(inst(bm, im, bx)[0], g))

    print("[warmup] F1 per crop: 1 fresh predict_inst | 2 training path | 3 predict_inst after 2 | "
          "4 zero-shot predict_inst first | 5 zero-shot decode first")
    for stem, v in rows.items():
        print(f"    {stem:<28} " + "  ".join(f"{x:.3f}" for x in v))
    print("    mean" + " " * 25 + "  ".join(f"{x:.3f}" for x in np.mean(list(rows.values()), 0)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crack500", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--compare", action="store_true", help="find where the two models differ (one crop)")
    ap.add_argument("--warmup", action="store_true", help="does the order of operations change the result?")
    a = ap.parse_args()
    if a.compare:
        return compare(a)
    if a.warmup:
        return warmup(a)

    items = []
    for img_p, m_p in pairs(Path(a.crack500) / "valcrop"):
        img, gt = read_pair(img_p, m_p)
        _, boxes = instances(gt)
        if len(boxes):
            items.append((img, gt, boxes))
        if len(items) == a.n:
            break
    state = torch.load(a.weights, map_location="cpu")
    print(f"[debug] {len(items)} val crops; checkpoint epoch {state.get('epoch')}, its val F1 "
          f"{state.get('val', {}).get('f1')}", flush=True)

    bm = BoxModel(a.revision)
    zs = {k: copy.deepcopy(getattr(bm.model, k).state_dict()) for k in ("sam_mask_decoder", "sam_prompt_encoder")}

    # Which tensors did fine-tuning change?
    for mod in ("sam_mask_decoder", "sam_prompt_encoder"):
        diffs = sorted(((float((state[mod][k].float() - v.float().cpu()).abs().max()), k) for k, v in zs[mod].items()),
                       reverse=True)
        changed = [(k, d) for d, k in diffs if d > 0]
        print(f"[debug] {mod}: {len(changed)}/{len(diffs)} tensors changed; largest: "
              + ", ".join(f"{k} {d:.2e}" for k, d in changed[:5]), flush=True)
        conv = [(k, d) for d, k in diffs if k.startswith(("conv_s0", "conv_s1"))]
        if conv:
            print(f"[debug]   conv_s0 / conv_s1: " + ", ".join(f"{k} {d:.2e}" for k, d in conv), flush=True)
    missing = set(zs["sam_mask_decoder"]) ^ set(state["sam_mask_decoder"])
    print(f"[debug] key mismatch decoder: {sorted(missing) or 'none'}", flush=True)

    def train_path(fp16):
        def fn(img, gt, boxes):
            f = feats[id(img)]
            if not fp16:
                f = f32[id(img)]
            bm.use(f, gt.shape)
            with torch.no_grad():
                return (decode(bm, boxes)[1][:, 0] > 0).any(0).cpu().numpy()
        return fn

    # Features with the zero-shot model, as cached in E8 (fp16) and in float32.
    feats, f32 = {}, {}
    with torch.no_grad():
        for img, gt, _ in items:
            feats[id(img)] = bm.features(img)              # fp16, exactly as cmd_cache wrote them

    def features_f32(self, img):
        state_ = self.proc.set_image(Image.fromarray(img))
        bo = state_["backbone_out"]["sam2_backbone_out"]
        _, vf, _, _ = self.model._prepare_backbone_features(bo)
        vf[-1] = vf[-1] + self.model.no_mem_embed
        fs = [x.permute(1, 2, 0).view(1, -1, *s) for x, s in zip(vf[::-1], self.ip._bb_feat_sizes[::-1])][::-1]
        return {"e": fs[-1].float().cpu().numpy(), "h0": fs[0].float().cpu().numpy(), "h1": fs[1].float().cpu().numpy()}
    with torch.no_grad():
        for img, gt, _ in items:
            f32[id(img)] = features_f32(bm, img)

    bm.model.eval()
    res = {"zero-shot, training path (fp16 features)": f1_of(train_path(True), items)}

    load_into(bm, state)
    bm.model.eval()
    print(f"[debug] decoder training flag after eval(): {bm.model.sam_mask_decoder.training}", flush=True)
    res["A fine-tuned, fp16 zero-shot features (training's evaluate)"] = f1_of(train_path(True), items)
    res["B fine-tuned, float32 zero-shot features"] = f1_of(train_path(False), items)

    with torch.no_grad():
        for img, gt, _ in items:
            f32[id(img)] = features_f32(bm, img)          # set_image now uses the loaded conv_s0 / conv_s1
    res["C fine-tuned, features recomputed after loading"] = f1_of(train_path(False), items)

    def inst_path(model, proc):
        def fn(img, gt, boxes):
            with torch.no_grad():
                st = proc.set_image(Image.fromarray(img))
                logits, _, _ = model.predict_inst(st, point_coords=None, point_labels=None, box=boxes,
                                                  multimask_output=False, return_logits=True)
            return (np.asarray(logits, np.float32).reshape(-1, *gt.shape) > 0).any(0)
        return fn
    res["D fine-tuned, predict_inst on the same model"] = f1_of(inst_path(bm.sam3, bm.proc), items)
    del bm
    torch.cuda.empty_cache()

    ce = SAM3Box("cuda", a.revision, a.weights)
    dec = ce.model.inst_interactive_predictor.model.sam_mask_decoder
    same = all(torch.equal(v.cpu(), state["sam_mask_decoder"][k].cpu()) for k, v in dec.state_dict().items())
    print(f"[debug] crack_eval model: decoder equals checkpoint {same}, training flag {dec.training}", flush=True)
    res["E crack_eval.SAM3Box.predict (fresh model)"] = f1_of(lambda img, gt, boxes: ce.predict(img, boxes) > 0.5, items)

    print("\n[debug] F1 on the same val crops (logit > 0):")
    for k, v in res.items():
        print(f"  {k:<62} P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}")
    Path("runs").mkdir(exist_ok=True)
    Path("runs/e8_debug.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
