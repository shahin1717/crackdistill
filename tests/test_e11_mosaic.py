"""E11c mosaics: placement from the crop names, cut back exactly, paired comparisons, no GT in build."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import e11_mosaic as em


def _photo_with_crops(tmp, photo="20160101_000001", cells=((1, 1), (641, 1), (641, 361)), with_gt=True):
    """A random 'photo', crops cut from it at 640 x 360 grid offsets (1-based, as Crack500 names them)."""
    yy, xx = np.mgrid[:1440, :2560]                 # smooth, so JPEG keeps it close (random noise would not survive)
    full = np.stack([xx * 255 // 2559, yy * 255 // 1439, (xx + yy) * 255 // 3998], -1).astype(np.uint8)
    gt = np.zeros((1440, 2560), np.uint8)
    cv2.line(gt, (0, 100), (2559, 700), 255, 5)
    d = tmp / "crops"
    d.mkdir(parents=True, exist_ok=True)
    for x, y in cells:
        s = f"{photo}_{x}_{y}"
        cv2.imwrite(str(d / f"{s}.jpg"), full[y - 1:y - 1 + 360, x - 1:x - 1 + 640], [cv2.IMWRITE_JPEG_QUALITY, 100])
        if with_gt:
            cv2.imwrite(str(d / f"{s}.png"), gt[y - 1:y - 1 + 360, x - 1:x - 1 + 640])
    return d, full, gt


def test_crop_offset_parses_and_rejects():
    assert em.crop_offset("20160222_081011_1281_721") == ("20160222_081011", 1281, 721)
    with pytest.raises(ValueError):
        em.crop_offset("IMG_5752")


def test_build_places_crops_at_their_offsets_and_reads_no_masks(tmp_path, monkeypatch):
    d, full, _ = _photo_with_crops(tmp_path)
    opened = []
    real = cv2.imread
    monkeypatch.setattr(em.cv2, "imread", lambda p, *a: (opened.append(str(p)), real(p, *a))[1])
    meta = em.build(d, tmp_path / "mos")
    assert not [p for p in opened if p.endswith(".png")], "build must not open mask files"
    L = meta["layout"]["20160101_000001"]
    assert L["size"] == [1280, 720] and L["origin"] == [0, 0] and abs(L["coverage"] - 0.75) < 1e-9
    m = real(str(tmp_path / "mos" / "20160101_000001.png"))
    assert np.abs(m[:360, :640].astype(int) - full[:360, :640]).mean() < 3        # pasted crop (JPEG noise only)
    assert np.abs(m[360:, 640:].astype(int) - full[360:720, 640:1280]).mean() < 3
    assert len(np.unique(m[360:, :640].reshape(-1, 3), axis=0)) == 1              # the uncovered cell is one fill colour
    assert meta["gt_read"] is False and meta["crops"] == 3


def test_build_rejects_mixed_sizes(tmp_path):
    d, *_ = _photo_with_crops(tmp_path, cells=((1, 1),))
    cv2.imwrite(str(d / "20160101_000001_641_1.jpg"), np.zeros((640, 360, 3), np.uint8))
    with pytest.raises(ValueError, match="different sizes"):
        em.build(d, tmp_path / "mos")


def _fake_maps(mos, maps, shards=2):
    """Mosaic maps = the mosaic's first channel, written by fake shards as predict would."""
    lay = json.loads((mos / "layout.json").read_text())["layout"]
    maps.mkdir(parents=True)
    photos = sorted(lay)
    for k in range(shards):
        for p in photos[k::shards]:
            cv2.imwrite(str(maps / f"{p}.png"), cv2.imread(str(mos / f"{p}.png"))[:, :, 0])
        (maps / f"meta.shard{k}of{shards}.json").write_text(json.dumps(
            {"model": "sam3_text", "prompt": "crack", "photos": photos[k::shards], "seconds": 1.0}))


def test_cut_returns_each_crop_region_exactly(tmp_path):
    d, *_ = _photo_with_crops(tmp_path)
    d2, *_ = _photo_with_crops(tmp_path, photo="20160101_000002", cells=((1281, 721), (1921, 721)))
    em.build(d, tmp_path / "mos")
    _fake_maps(tmp_path / "mos", tmp_path / "mm")
    meta = em.cut(tmp_path / "mos", tmp_path / "mm", tmp_path / "cm")
    assert meta["crops"] == 5 and meta["mosaics"] == 2 and meta["source"] == "mosaic"
    for p in sorted(d.glob("*.jpg")):
        crop_map = cv2.imread(str(tmp_path / "cm" / f"{p.stem}.png"), cv2.IMREAD_UNCHANGED)
        assert crop_map.shape == (360, 640)
        assert np.array_equal(crop_map, cv2.imread(str(p))[:, :, 0])                # same pixels as the crop itself


def test_cut_stops_on_a_missing_shard(tmp_path):
    d, *_ = _photo_with_crops(tmp_path)
    _photo_with_crops(tmp_path, photo="20160101_000002", cells=((1, 1),))
    em.build(d, tmp_path / "mos")
    _fake_maps(tmp_path / "mos", tmp_path / "mm")
    (tmp_path / "mm" / "meta.shard1of2.json").unlink()
    with pytest.raises(ValueError, match="shards cover"):
        em.cut(tmp_path / "mos", tmp_path / "mm", tmp_path / "cm")


def test_compare_identical_maps_gives_zero_difference(tmp_path):
    d, _, gt = _photo_with_crops(tmp_path)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for p in d.glob("*.png"):
            cv2.imwrite(str(tmp_path / name / p.name), cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
    r = em.compare(tmp_path / "a", tmp_path / "b", d, 0.2, tmp_path / "c.json")
    assert r["a"]["f1"] == pytest.approx(1.0) and r["paired_b_minus_a"]["f1"]["diff"] == 0
    assert json.loads((tmp_path / "c.json").read_text())["crops"] == 3


def test_labels_pairs_two_label_sets(tmp_path):
    from scripts.e11_labels import generate
    d, *_ = _photo_with_crops(tmp_path)
    good, empty = tmp_path / "good", tmp_path / "empty"
    for p in d.glob("*.png"):
        good.mkdir(exist_ok=True)
        empty.mkdir(exist_ok=True)
        cv2.imwrite(str(good / p.name), cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
        cv2.imwrite(str(empty / p.name), np.zeros((360, 640), np.uint8))
    generate(good, d, 0.2, 0, "keep", tmp_path / "Lg")
    generate(empty, d, 0.2, 0, "keep", tmp_path / "Le")
    r = em.labels(tmp_path / "Le", tmp_path / "Lg", d)
    assert r["b"]["f1"] > 0.9 and r["paired_b_minus_a"]["f1"]["diff"] > 0.9
