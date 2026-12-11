"""
Unit tests for scripts/crack_eval.py, the shared evaluation protocol of the teacher notebooks (E6, E7).

They pin the metric definitions on small synthetic masks, without any model or dataset: perfect and empty
predictions, a one-pixel shift (boundary F tolerates it, IoU does not), a gap in a crack (clDice), false positives
on a crack-free image, pooled IoU against per-image mIoU, the threshold sweep against direct thresholding, the
order and size filter of the GT boxes, and the image-list hash. Needs numpy, OpenCV and scikit-image.
"""

import numpy as np

from scripts.crack_eval import (THRESHOLDS, best_threshold, gt_boxes, image_counts, manifest, summarize,
                                sweep_counts)


def _crack(h=64, w=64, rows=slice(30, 33), cols=slice(5, 60)):
    m = np.zeros((h, w), bool)
    m[rows, cols] = True
    return m


def test_perfect_prediction_scores_one_everywhere():
    gt = _crack()
    s = summarize([image_counts(gt.copy(), gt)])
    for k in ("precision", "recall", "f1", "iou", "miou", "mean_dice", "cldice", "boundary_f", "thin_recall"):
        assert abs(s[k] - 1) < 1e-9, k
    assert s["crack_free_images"] == 0 and s["fp_per_mpx_crack_free"] != s["fp_per_mpx_crack_free"]   # nan


def test_empty_prediction():
    gt = _crack()
    s = summarize([image_counts(np.zeros_like(gt), gt)])
    assert s["recall"] == 0 and s["f1"] == 0 and s["thin_recall"] == 0 and s["miou"] == 0


def test_one_pixel_shift_keeps_boundary_f_but_lowers_iou():
    gt = _crack()
    pred = np.roll(gt, 1, axis=0)
    s = summarize([image_counts(pred, gt)])
    assert s["boundary_f"] == 1.0           # every boundary pixel is within 2 px
    assert 0.4 < s["iou"] < 0.6             # 3-px wide crack shifted by 1 px: IoU 2/4
    assert s["cldice"] > 0.9                # the centre line still lies inside the GT


def test_cldice_penalises_a_broken_crack_more_than_dice():
    gt = _crack()
    pred = gt.copy()
    pred[:, 30:34] = False                  # a gap of 4 px in a 55 px crack
    s = summarize([image_counts(pred, gt)])
    assert s["precision"] == 1 and s["recall"] < 1 and s["cldice"] < 1


def test_crack_free_images_give_false_positive_density():
    gt = np.zeros((100, 100), bool)
    pred = np.zeros_like(gt)
    pred[:2, :5] = True                     # 10 false-positive pixels on a 10 000 px crack-free image
    s = summarize([image_counts(pred, gt)])
    assert s["crack_free_images"] == 1 and abs(s["fp_per_mpx_crack_free"] - 1000) < 1e-6


def test_mean_iou_is_per_image_and_iou_is_pooled():
    big, small = _crack(), _crack(rows=slice(10, 11), cols=slice(10, 15))
    rows = [image_counts(big.copy(), big), image_counts(np.zeros_like(small), small)]
    s = summarize(rows)
    assert abs(s["miou"] - 0.5) < 1e-9 and s["iou"] > 0.9


def test_sweep_matches_direct_thresholding_and_picks_the_best():
    rng = np.random.default_rng(0)
    gt = _crack()
    prob = np.where(gt, rng.integers(120, 256, gt.shape), rng.integers(0, 140, gt.shape)).astype(np.uint8)
    sw = sweep_counts(prob, gt)
    for i, t in enumerate(THRESHOLDS):
        p = prob >= round(t * 255)
        assert sw[i].tolist() == [(p & gt).sum(), (p & ~gt).sum(), (~p & gt).sum()]
    t, f1 = best_threshold(sw)
    assert 0.45 <= t <= 0.55 and f1 > 0.9


def test_gt_boxes_skip_small_components_and_keep_label_order():
    gt = np.zeros((40, 60), bool)
    gt[5:15, 10:30] = True                  # 200 px
    gt[30:33, 50:53] = True                 # 9 px: dropped
    gt[20:25, 40:55] = True                 # 75 px
    assert gt_boxes(gt).tolist() == [[10, 5, 29, 14], [40, 20, 54, 24]]


def test_manifest_hash_depends_on_order_and_content():
    items = [("a", None, None), ("b", None, None)]
    assert manifest(items)["n"] == 2
    assert manifest(items)["sha256"] != manifest(items[::-1])["sha256"]


def test_parent_and_camera_subgroup():
    from scripts.crack_eval import parent_of, subgroup_of
    assert parent_of("20160222_080933_361_1281", "testcrop") == "20160222_080933"
    assert parent_of("IMG_1234", "testdata") == "IMG_1234"
    assert subgroup_of("IMG_1234") == "other_cameras" and subgroup_of("20160222_080933") == "crop_source"


def test_bootstrap_interval_resamples_parents_and_contains_the_point_estimate():
    from scripts.crack_eval import bootstrap_ci
    rows = [{"stem": f"photo{p}_{x}_{y}", "tp": tp, "fp": 10, "fn": 10}
            for p, tp in enumerate([20, 40, 60, 80, 100]) for x, y in ((0, 0), (1, 1))]
    ci = bootstrap_ci(rows, "testcrop", n_boot=500)
    tp, fp, fn = sum(r["tp"] for r in rows), 100, 100
    f1 = 2 * tp / (2 * tp + fp + fn)
    assert ci["parents"] == 5 and ci["f1"][0] < f1 < ci["f1"][1]
    same = [{"stem": f"p{i}_0_0", "tp": 50, "fp": 10, "fn": 10} for i in range(4)]
    lo, hi = bootstrap_ci(same, "testcrop", n_boot=50)["f1"]
    assert abs(lo - hi) < 1e-12        # identical parents: no spread



def test_chunked_score_map_equals_sam3s_one_shot_path():
    """max_score_map (added after E10 ran out of GPU memory on test photos) must give SAM 3's map exactly."""
    import torch
    import torch.nn.functional as F
    from scripts.crack_eval import max_score_map
    g = torch.Generator().manual_seed(0)
    for n in (0, 1, 15, 16, 17, 203):
        masks = torch.randn(n, 18, 18, generator=g) * 4
        scores = torch.rand(n, generator=g)
        got = max_score_map(masks, scores, (37, 53), F.interpolate, chunk=16)
        if n == 0:
            assert got.shape == (37, 53) and not got.any()
            continue
        full = F.interpolate(masks.unsqueeze(1), (37, 53), mode="bilinear", align_corners=False).sigmoid()  # Sam3Processor
        ref = (full[:, 0].float() * scores.float()[:, None, None]).amax(0)
        assert torch.equal(got, ref), n


# ── checks added for the "Segmentation Metrics" card: empty / disjoint masks, maps, manifests, settings ──

def test_all_empty_and_disjoint_masks():
    from scripts.crack_eval import per_image_metrics
    empty = np.zeros((32, 32), bool)
    c = image_counts(empty, empty)
    m, s = per_image_metrics(c), summarize([c])
    assert m["dice"] == 1.0 and m["iou"] == 1.0 and m["precision"] != m["precision"]   # both empty: 1, P is NaN
    assert s["f1"] != s["f1"] and s["miou"] == 1.0                                       # pooled F1 undefined
    gt, pred = np.zeros((64, 64), bool), np.zeros((64, 64), bool)
    gt[5:8, 5:30], pred[50:53, 30:60] = True, True                                       # far apart
    s = summarize([image_counts(pred, gt)])
    assert s["f1"] == 0 and s["iou"] == 0 and s["boundary_f"] != s["boundary_f"] or s["boundary_f"] == 0
    assert s["thin_recall"] == 0


def _fake_split(tmp_path, n=3, split="valcrop"):
    """A tiny dataset split and a model folder with valid maps and meta.json written by the real helpers."""
    import json
    import cv2
    from scripts.crack_eval import manifest, split_items
    d = tmp_path / "crack500" / split
    d.mkdir(parents=True)
    for i in range(n):
        cv2.imwrite(str(d / f"20160222_08093{i}_0_0.jpg"), np.full((16, 16, 3), 100, np.uint8))
        cv2.imwrite(str(d / f"20160222_08093{i}_0_0.png"), (_crack(16, 16, slice(6, 9), slice(2, 14)) * 255).astype(np.uint8))
    out = tmp_path / "eval" / "m" / split
    out.mkdir(parents=True)
    items = split_items(tmp_path / "crack500", split)
    for stem, _, _ in items:
        cv2.imwrite(str(out / f"{stem}.png"), np.full((16, 16), 200, np.uint8))
    meta = {"name": "m", "model": "yolo", "split": split, "prompt": "none", "checkpoints": {"a.pt": "h"},
            "exclude_list": None, "max": None, "manifest": manifest(items, files=True)}
    (out / "meta.json").write_text(json.dumps(meta))
    return tmp_path / "crack500", out, meta


def test_check_split_accepts_a_clean_split_and_rejects_bad_ones(tmp_path, monkeypatch):
    import json
    import cv2
    import pytest
    import scripts.crack_eval as ce
    monkeypatch.setitem(ce.EXPECTED_N, "valcrop", 3)
    root, out, meta = _fake_split(tmp_path)
    assert ce.check_split(root, out, meta) == "ok"
    monkeypatch.setitem(ce.EXPECTED_N, "valcrop", 4)                     # wrong split size
    with pytest.raises(ValueError, match="expected 4"):
        ce.check_split(root, out, meta)
    monkeypatch.setitem(ce.EXPECTED_N, "valcrop", 3)
    cv2.imwrite(str(out / "stale_0_0.png"), np.zeros((16, 16), np.uint8))   # a map that is not in the manifest
    with pytest.raises(ValueError, match="stale"):
        ce.check_split(root, out, meta)
    (out / "stale_0_0.png").unlink()
    gt = next((root / "valcrop").glob("*.png"))                           # GT changed after prediction
    cv2.imwrite(str(gt), np.zeros((16, 16), np.uint8))
    with pytest.raises(ValueError, match="changed"):
        ce.check_split(root, out, meta)
    bad = json.loads(json.dumps(meta))
    bad["manifest"]["stems"] = bad["manifest"]["stems"][::-1]              # reordered list
    with pytest.raises(ValueError, match="differs"):
        ce.check_split(root, out, bad)
    bad["manifest"]["stems"] = [meta["manifest"]["stems"][0]] * 3          # duplicates
    with pytest.raises(ValueError, match="duplicate"):
        ce.check_split(root, out, bad)


def test_invalid_map_geometry_is_rejected(tmp_path):
    import cv2
    import pytest
    from scripts.crack_eval import read_map
    p = tmp_path / "m.png"
    cv2.imwrite(str(p), np.zeros((16, 15), np.uint8))
    with pytest.raises(ValueError, match="invalid map"):
        read_map(p, (16, 16))
    cv2.imwrite(str(p), np.zeros((16, 16, 3), np.uint8))                  # three channels
    with pytest.raises(ValueError, match="invalid map"):
        read_map(p, (16, 16))
    cv2.imwrite(str(p), np.zeros((16, 16), np.uint8))
    assert read_map(p, (16, 16)).shape == (16, 16)


def test_val_and_test_must_share_settings_but_not_paths():
    from scripts.crack_eval import run_settings
    val = {"name": "m", "split": "valcrop", "prompt": "crack", "checkpoints": {"/a/sam3.pt": "h1"}, "ms_per_image": 3}
    test = {**val, "split": "testcrop", "checkpoints": {"/b/sam3.pt": "h1"}, "ms_per_image": 9}
    assert run_settings(val) == run_settings(test)                        # same weights, other path and speed
    assert run_settings(val) != run_settings({**test, "checkpoints": {"/b/sam3.pt": "h2"}})
    assert run_settings(val) != run_settings({**test, "prompt": "road crack"})


def test_per_image_csv_has_topology_and_boundary_counts(tmp_path):
    import csv
    from scripts.crack_eval import write_per_image_csv
    gt = _crack()
    rows = [{"stem": "20160222_080933_0_0", **image_counts(gt.copy(), gt)}]
    write_per_image_csv(tmp_path / "x.csv", rows, "testcrop")
    r = next(csv.DictReader(open(tmp_path / "x.csv")))
    assert r["parent"] == "20160222_080933" and float(r["cldice"]) == 1 and float(r["boundary_f"]) == 1
    assert int(r["skel_gt"]) > 0 and int(r["bnd_gt"]) > 0 and int(r["pred_pixels"]) == gt.sum()


# ── tiled inference ("Direct vs Tiled Inference" card): grid, stitching, box clipping, seams, shards ──

class _Channel:
    """Stub model: the map of a tile is its red channel / 255, so stitching can be checked pixel by pixel."""
    uses_boxes = False

    def __init__(self):
        self.calls = 0

    def predict(self, img, boxes):
        self.calls += 1
        return img[..., 0].astype(np.float32) / 255

    def predict_tiles(self, tiles, boxes):
        return [self.predict(t, b) for t, b in zip(tiles, boxes)]


class _BoxPainter(_Channel):
    """Stub box model: 1 inside each (tile-coordinate) box prompt, 0 elsewhere."""
    uses_boxes = True

    def predict(self, img, boxes):
        self.calls += 1
        m = np.zeros(img.shape[:2], np.float32)
        for x0, y0, x1, y1 in boxes.astype(int):
            m[y0:y1 + 1, x0:x1 + 1] = 1
        return m


def test_tile_grid_covers_the_image_with_the_yolo_reference_layout():
    from scripts.crack_eval import tile_grid
    pos, (H, W) = tile_grid(1152, 2048)                  # a 1440 x 2560 photo at x0.8
    assert (H, W) == (1280, 2048) and len(pos) == 4 * 7 and pos[0] == (0, 0) and pos[-1] == (768, 1536)
    pos, (H, W) = tile_grid(300, 400)                    # smaller than one tile: one padded tile
    assert pos == [(0, 0)] and (H, W) == (512, 512)


def test_tiled_stitching_reproduces_the_image_exactly():
    from scripts.crack_eval import predict_tiled
    img = np.random.default_rng(0).integers(0, 256, (700, 1100, 3)).astype(np.uint8)
    out = predict_tiled(_Channel(), img, np.zeros((0, 4)), scale=1)
    assert out.shape == (700, 1100) and np.array_equal(out, img[..., 0] / np.float32(255))


def test_tiled_box_prompts_are_clipped_translated_and_reassembled():
    from scripts.crack_eval import predict_tiled
    img = np.zeros((700, 1100, 3), np.uint8)
    boxes = np.array([[100, 120, 160, 140],              # inside the first tile
                      [480, 300, 620, 330]], np.float32)  # crosses tile edges at x = 512 and y = 512 / 256
    model = _BoxPainter()
    out = predict_tiled(model, img, boxes, scale=1)
    want = np.zeros((700, 1100), np.float32)
    for x0, y0, x1, y1 in boxes.astype(int):
        want[y0:y1 + 1, x0:x1 + 1] = 1
    assert np.array_equal(out, want)
    assert model.calls < 2 * 4                            # tiles without a box are not run (2 x 4 tiles here)


def test_tile_boxes_drop_slivers_and_outside_boxes():
    from scripts.crack_eval import tile_boxes
    b = np.array([[500, 10, 515, 40],                    # 4 px x 31 px inside the tile at x=512: long side 31, kept
                  [508, 10, 515, 12],                    # 4 x 3 px after clipping: dropped
                  [1100, 10, 1150, 40]], np.float32)     # right of the tile (512..1023)
    t = tile_boxes(b, 0, 512)
    assert t.tolist() == [[0, 10, 3, 40]]


def test_tiled_matches_the_previous_yolo_tiling():
    """predict_tiled reproduces the tiling YOLOSeg used before it was made generic (x0.8, 512, 256, pad 114)."""
    import cv2
    from scripts.crack_eval import predict_tiled
    img = np.random.default_rng(1).integers(0, 256, (1440, 2560, 3)).astype(np.uint8)
    m = _Channel()
    h0, w0 = img.shape[:2]                                # the old YOLOSeg.predict body for a full photo
    small = cv2.resize(img, (round(w0 * 0.8), round(h0 * 0.8)), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    T, S = 512, 256
    H, W = max(T, int(np.ceil((h - T) / S)) * S + T), max(T, int(np.ceil((w - T) / S)) * S + T)
    canvas = np.full((H, W, 3), 114, np.uint8)
    canvas[:h, :w] = small
    old = np.zeros((H, W), np.float32)
    for y in range(0, H - T + 1, S):
        for x in range(0, W - T + 1, S):
            np.maximum(old[y:y + T, x:x + T], m.predict(canvas[y:y + T, x:x + T], None), out=old[y:y + T, x:x + T])
    old = cv2.resize(old[:h, :w], (w0, h0), interpolation=cv2.INTER_LINEAR)
    assert np.array_equal(predict_tiled(m, img, np.zeros((0, 4))), old)


def test_seam_band_lies_on_inner_tile_edges_only():
    from scripts.crack_eval import edge_mask, seam_mask
    m = seam_mask((1440, 2560))
    assert m[:, 320].all() and m[:, 640].all()          # tile edges at 256 / 512 px of the x0.8 image
    assert not m[100:200, 100:200].any()                # between seams
    assert not m[100:200, :8].any() and not m[:8, 100:200].any()   # no seam band at the image border
    e = edge_mask((100, 120), band=10)
    assert e[0].all() and e[:, -1].all() and not e[10:90, 10:110].any()


def test_merge_joins_shards_and_refuses_gaps(tmp_path):
    import json
    import types
    import pytest
    from scripts.crack_eval import cmd_merge
    d = tmp_path / "m" / "testdata"
    d.mkdir(parents=True)
    stems = ["a", "b", "c", "d", "e"]
    base = {"name": "m", "split": "testdata", "prompt": "crack", "checkpoints": {"x": "h"}, "environment": {"gpu": "T4"},
            "manifest": {"n": 5, "sha256": "s", "stems": stems}}
    for k in range(2):
        (d / f"meta.shard{k}of2.json").write_text(json.dumps(
            {**base, "ms_per_image": 1, "shard": {"k": k, "n": 2, "stems": stems[k::2], "seconds": 10.0}}))
    args = types.SimpleNamespace(out=tmp_path, name="m", split="testdata")
    cmd_merge(args)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["ms_per_image"] == 4000 and "shard" not in meta and meta["shards"]["n"] == 2
    (d / "meta.shard1of2.json").unlink()
    with pytest.raises(ValueError, match="need 0..1"):
        cmd_merge(args)


# ── Experiment 11: crop-to-photo geometry, the context comparison and labels from score maps ──

def test_crop_origin_parses_one_based_corner():
    from scripts.crack_eval import crop_origin
    assert crop_origin("20160222_080850_1281_361") == ("20160222_080850", 1280, 360)
    assert crop_origin("20160222_080933_1_1") == ("20160222_080933", 0, 0)


def test_paired_diff_ci_is_zero_for_identical_methods_and_signed():
    from scripts.crack_eval import paired_diff_ci
    a = np.array([[50, 10, 10], [40, 5, 20], [30, 10, 5], [60, 20, 10]])
    same = paired_diff_ci(a, a, ["p", "p", "q", "r"], n_boot=200)
    assert same["diff"] == 0 and same["ci95"] == [0.0, 0.0] and same["groups"] == 3
    better = a.copy()
    better[:, 1] = 0                                         # b removes every false positive
    d = paired_diff_ci(a, better, ["p", "p", "q", "r"], n_boot=200)
    assert d["diff"] > 0 and d["ci95"][0] > 0


def _context_fixture(tmp_path, shift_gt=False):
    """One photo (720 x 1280, two 360 x 640 crops), crop maps, and a photo map that is better on the second crop."""
    import json
    import cv2
    from scripts.crack_eval import manifest, split_items
    root = tmp_path / "crack500"
    photo = np.zeros((720, 1280), np.uint8)
    photo[100:104, 50:600] = 255                             # crack in the crop at (0, 0)
    photo[500:503, 700:1250] = 255                           # crack in the crop at (640, 360)
    for split, psplit in (("valcrop", "valdata"), ("testcrop", "testdata")):
        (root / split).mkdir(parents=True)
        (root / psplit).mkdir(parents=True)
        cv2.imwrite(str(root / psplit / "P1.jpg"), np.zeros((720, 1280, 3), np.uint8))
        cv2.imwrite(str(root / psplit / "P1_mask.png"), photo)
        for x, y in ((0, 0), (640, 360)):
            g = photo[y:y + 360, x:x + 640].copy()
            if shift_gt and (x, y) == (640, 360):
                g = np.roll(g, 3, axis=0)
            cv2.imwrite(str(root / split / f"P1_{x + 1}_{y + 1}.jpg"), np.zeros((360, 640, 3), np.uint8))
            cv2.imwrite(str(root / split / f"P1_{x + 1}_{y + 1}.png"), g)
    crop, ph = tmp_path / "crop", tmp_path / "photo"
    for split, psplit in (("valcrop", "valdata"), ("testcrop", "testdata")):
        (crop / split).mkdir(parents=True)
        (ph / psplit).mkdir(parents=True)
        for stem, _, gt_p in split_items(root, split):
            g = cv2.imread(str(gt_p), 0)
            m = np.zeros_like(g)
            if stem.endswith("_1_1"):
                m[g > 0] = 200                               # crop map finds the first crack only
            cv2.imwrite(str(crop / split / f"{stem}.png"), m)
        cv2.imwrite(str(ph / psplit / "P1.png"), (photo > 0).astype(np.uint8) * 200)   # photo map finds both
        meta = {"prompt": "crack", "hf_revision": "r", "sam3_commit": "c", "confidence_threshold": 0.05}
        (crop / split / "meta.json").write_text(json.dumps(meta))
        (ph / psplit / "meta.json").write_text(json.dumps(meta))
    return root, crop, ph


def test_context_scores_the_same_crops_and_finds_the_better_strategy(tmp_path):
    import json
    import types
    from scripts.crack_eval import cmd_context
    root, crop, ph = _context_fixture(tmp_path)
    rep = tmp_path / "r.json"
    cmd_context(types.SimpleNamespace(crack500=root, crop_maps=str(crop), photo_maps=[f"photo={ph}"], report=str(rep)))
    r = json.loads(rep.read_text())["splits"]["valcrop"]
    assert r["photo"]["val_tuned"]["f1"] == 1.0 and r["crop"]["val_tuned"]["recall"] < 0.6
    assert r["photo"]["vs_crop"]["diff"] > 0


def test_context_stops_when_a_crop_is_not_the_photo_window(tmp_path):
    import types
    import pytest
    from scripts.crack_eval import cmd_context
    root, crop, ph = _context_fixture(tmp_path, shift_gt=True)
    with pytest.raises(ValueError, match="geometry"):
        cmd_context(types.SimpleNamespace(crack500=root, crop_maps=str(crop), photo_maps=[f"photo={ph}"],
                                          report=str(tmp_path / "r.json")))


def test_labels_from_score_maps_threshold_and_count_fragments(tmp_path):
    import cv2
    import pytest
    from scripts.make_pseudo_labels import map_mask, mask_stats
    m = np.zeros((40, 60), np.uint8)
    m[5:8, 5:50] = 60                                        # 135 px at score 60/255 ~ 0.235
    m[30:33, 30:33] = 255                                    # 9 px fragment, under MIN_AREA
    cv2.imwrite(str(tmp_path / "a.png"), m)
    pred = map_mask(tmp_path, "a", (40, 60), 0.20)
    assert pred.sum() == 135 + 9
    assert mask_stats(pred) == {"pred_pixels": 144, "components": 2, "small_components": 1}
    assert map_mask(tmp_path, "a", (40, 60), 0.30).sum() == 9
    with pytest.raises(ValueError, match="missing or invalid"):
        map_mask(tmp_path, "b", (40, 60), 0.2)
    with pytest.raises(ValueError, match="missing or invalid"):
        map_mask(tmp_path, "a", (40, 61), 0.2)


# ── Experiment 8: helpers of scripts/sam3_box_finetune.py that run without SAM 3 ──

def test_sam3_box_flip_variants_and_loss():
    import torch
    from scripts.sam3_box_finetune import VARIANTS, bce_dice, flip
    a = np.arange(12).reshape(3, 4)
    assert np.array_equal(flip(a, "none"), a) and np.array_equal(flip(a, "h"), a[:, ::-1])
    assert np.array_equal(flip(a, "v"), a[::-1]) and np.array_equal(flip(a, "hv"), a[::-1, ::-1])
    assert VARIANTS[:2] == ("none", "h") and flip(a, "h").flags["C_CONTIGUOUS"]
    m = np.zeros((1, 8, 8), np.uint8)
    m[0, 2:5, 2:6] = 1
    good = torch.where(torch.as_tensor(m, dtype=torch.bool), 20.0, -20.0)
    bad = -good
    assert bce_dice(good, list(m)).item() < 0.01 < bce_dice(bad, list(m)).item()


def test_sam3_box_fresh_casts_see_weight_updates():
    """E8 bug: inside a never-closed bfloat16 autocast (as SAM 3's tracker leaves it), the weight-cast cache keeps the
    weights of the first forward; fresh_casts() must make a later forward use the updated weights."""
    import torch
    from scripts.sam3_box_finetune import fresh_casts
    torch.manual_seed(0)
    lin, x = torch.nn.Linear(4, 3), torch.randn(2, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):          # stands for SAM 3's process-wide context
        with torch.no_grad():
            before = lin(x).float()                             # first forward fills the cast cache
            lin.weight.zero_(); lin.bias.fill_(1.0)             # what load_state_dict / optimizer.step do
            stale = lin(x).float()
            with fresh_casts("cpu"):
                fresh = lin(x).float()
    assert torch.allclose(stale, before)                        # the bug: the update is invisible
    assert torch.allclose(fresh, torch.ones(2, 3))              # the fix: the current weights are used
