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
