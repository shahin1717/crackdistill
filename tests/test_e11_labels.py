"""E11b label generation (no GT), audit (after), filter study and dataset building."""
import json

import cv2
import numpy as np
import pytest

from scripts import e11_labels as el
from scripts.convert_crack500 import binary_mask_to_yolo_instances


def _crops(tmp_path, with_gt=True):
    """Three crops: a 30x6 crack plus a 3x3 speck, a crack only, and an empty map."""
    imgs, maps = tmp_path / "imgs", tmp_path / "maps"
    imgs.mkdir()
    maps.mkdir()
    shapes = {}
    for stem, rects in {"a": [(10, 10, 40, 16), (50, 50, 53, 53)], "b": [(5, 20, 45, 25)], "c": []}.items():
        cv2.imwrite(str(imgs / f"{stem}.jpg"), np.zeros((64, 64, 3), np.uint8))
        m = np.zeros((64, 64), np.uint8)
        for x1, y1, x2, y2 in rects:
            m[y1:y2, x1:x2] = 230
        cv2.imwrite(str(maps / f"{stem}.png"), m)
        shapes[stem] = m
        if with_gt:
            cv2.imwrite(str(imgs / f"{stem}.png"), np.where(m > 0, 255, 0).astype(np.uint8))
    return imgs, maps, shapes


def test_generate_needs_no_gt_files(tmp_path):
    imgs, maps, _ = _crops(tmp_path, with_gt=False)         # no mask file exists at all
    meta = el.generate(maps, imgs, 0.2, 50, "keep", tmp_path / "out")
    assert meta["gt_read"] is False and meta["crops"] == 3 and meta["used"] == 3 and meta["empty_labels"] == 1


def test_min_area_and_empty_policy(tmp_path):
    imgs, maps, _ = _crops(tmp_path)
    keep0 = el.generate(maps, imgs, 0.2, 0, "keep", tmp_path / "k0")
    keep50 = el.generate(maps, imgs, 0.2, 50, "keep", tmp_path / "k50")
    drop = el.generate(maps, imgs, 0.2, 50, "drop", tmp_path / "d50")
    assert keep0["instances"] == 3 and keep50["instances"] == 2 and keep50["dropped_components"] == 1
    assert (tmp_path / "k50/labels/c.txt").read_text() == ""            # kept as a background image
    assert not (tmp_path / "d50/labels/c.txt").exists() and drop["dropped_crops"] == 1


def test_min50_keep_reproduces_the_e11_conversion(tmp_path):
    imgs, maps, shapes = _crops(tmp_path)
    el.generate(maps, imgs, 0.2, 50, "keep", tmp_path / "out")
    for stem, m in shapes.items():
        png = tmp_path / f"{stem}_bin.png"
        cv2.imwrite(str(png), (m >= round(0.2 * 255)).astype(np.uint8) * 255)
        e11 = binary_mask_to_yolo_instances(str(png), 64, 64)
        assert (tmp_path / "out/labels" / f"{stem}.txt").read_text() == "".join(f"{l}\n" for l in e11)


def test_audit_scores_the_rasterised_labels_against_gt(tmp_path):
    imgs, maps, _ = _crops(tmp_path)
    el.generate(maps, imgs, 0.2, 50, "drop", tmp_path / "out")
    r = el.audit(tmp_path / "out", imgs)
    assert r["precision"] > 0.9 and 0.9 < r["recall"] < 1.0                 # the dropped 3x3 speck is a miss
    assert r["empty_label_crops"] == 1 and r["empty_label_crops_with_gt"] == 0
    assert json.loads((tmp_path / "out/audit.json").read_text())["f1"] == r["f1"]


def test_study_keeps_the_default_unless_another_filter_gains_the_margin(tmp_path):
    imgs, maps, _ = _crops(tmp_path)
    res = el.study(maps, imgs, 0.2, [0, 5, 50], tmp_path / "study")
    f1 = {r["min_area"]: r["f1"] for r in res["rows"]}
    assert f1[0] == f1[5] > f1[50]
    assert res["chosen"] == (0 if f1[0] - f1[50] >= el.MARGIN else 50)
    assert el.study(maps, imgs, 0.2, [0, 5, 50], tmp_path / "s2", margin=1.0)["chosen"] == 50


def test_dataset_leaves_dropped_crops_out(tmp_path):
    imgs, maps, _ = _crops(tmp_path)
    el.generate(maps, imgs, 0.2, 50, "drop", tmp_path / "lab")
    yolo = tmp_path / "yolo"
    for s in ("train", "val", "test"):
        (yolo / "images" / s).mkdir(parents=True)
        (yolo / "labels" / s).mkdir(parents=True)
    for stem in "abc":
        cv2.imwrite(str(yolo / "images/train" / f"{stem}.jpg"), np.zeros((4, 4, 3), np.uint8))
    r = el.dataset(tmp_path / "lab", yolo, tmp_path / "ds")
    assert r["train_images"] == 2 and sorted(p.stem for p in (tmp_path / "ds/images/train").iterdir()) == ["a", "b"]
    with pytest.raises(ValueError):
        el.read_map(maps, "missing")
