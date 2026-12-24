"""Clean re-score: the excluded sets, pooled metrics, unchanged standard numbers, paired verdicts, the frozen protocol."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import clean_rescore as cr
from scripts.crack_eval import CSV_COUNTS, evaluator

ROOT = Path(__file__).resolve().parent.parent


def test_excluded_sets_match_the_metrics_checks_report():
    ex = cr.excluded(ROOT / "results/integrity/crack500_split_overlap.json")
    assert (len(ex["clean"]["testcrop"]), len(ex["clean"]["testdata"])) == (31, 5)
    assert (len(ex["strict"]["testcrop"]), len(ex["strict"]["testdata"])) == (37, 6)
    assert cr.NAME_ONLY in ex["strict"]["photos"] and cr.NAME_ONLY not in ex["clean"]["photos"]
    assert all(s.rsplit("_", 2)[0] in ex["clean"]["photos"] for s in ex["clean"]["testcrop"])


def _write_model(out, name, split, rows, thr=0.3):
    d = out / name / split
    d.mkdir(parents=True)
    with open(d / f"per_image_thr{thr:.2f}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "parent", *CSV_COUNTS])
        w.writeheader()
        for r in rows:
            w.writerow({"stem": r["stem"], "parent": r["stem"].rsplit("_", 2)[0], **{k: r.get(k, 0) for k in CSV_COUNTS}})
    digest = hashlib.sha256("\n".join(r["stem"] for r in rows).encode()).hexdigest()
    return {"val_tuned": {"threshold": thr}, "manifest": {"sha256": digest, "n": len(rows)},
            "meta": {"checkpoints": {f"/k/{name}.pt": f"sha-{name}"}, "prompt": "none"}}


def _rows(tp_bad):
    """10 photos x 2 crops; photo 'p0' is the overlapping one and can be made much better than the rest."""
    rows = []
    for i in range(10):
        for j in range(2):
            good = i == 0
            rows.append({"stem": f"p{i}_1_{j * 361 + 1}", "tp": 90 if good else tp_bad, "fp": 10, "fn": 10,
                         "gt_pixels": 100})
    return rows


@pytest.fixture
def run(tmp_path):
    out = tmp_path / "eval"
    summary = {"a": {"splits": {"testcrop": _write_model(out, "a", "testcrop", _rows(50))}},
               "b": {"splits": {"testcrop": _write_model(out, "b", "testcrop", _rows(60))}}}
    (out / "summary.json").write_text(json.dumps(summary))
    ex = {k: {"testcrop": ["p0_1_1", "p0_1_362"], "testdata": [], "photos": ["p0"]} for k in ("clean", "strict")}
    return out, ex


def test_pooled_metrics_and_standard_unchanged(run):
    out, ex = run
    t = cr.table(out, ["a", "b"], ex)
    a = t["a"]["testcrop"]
    assert a["standard"]["images"] == 20 and a["clean"]["images"] == 18 and a["clean"]["parents"] == 9
    tp, fp, fn = 90 * 2 + 50 * 18, 20 * 10, 20 * 10
    assert a["standard"]["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    assert a["clean"]["f1"] < a["standard"]["f1"]            # the excluded photo was the easy one
    assert a["standard"]["f1_ci95"][0] <= a["standard"]["f1"] <= a["standard"]["f1_ci95"][1]


def test_pairs_report_differences_and_verdicts(run):
    out, ex = run
    p = cr.pairs(out, [("a", "b")], ex)["b - a | testcrop"]
    assert p["standard"]["f1"]["diff"] > 0 and p["clean"]["f1"]["diff"] > 0
    assert cr.verdict({"ci95": [0.01, 0.02]}) == "+" and cr.verdict({"ci95": [-0.01, 0.02]}) == "0"
    assert cr.verdict({"ci95": [-0.03, -0.01]}) == "-"
    assert cr.verdict({"diff": float("nan"), "ci95": [float("nan"), float("nan")]}) == "undefined"
    assert p["clean"]["f1"]["nan_resamples"] == 0
    assert p["clean"]["cldice"]["nan_resamples"] == 1000
    assert cr.verdict(p["clean"]["cldice"]) == "undefined"


def test_pairs_refuse_different_image_lists(run):
    out, ex = run
    s = json.loads((out / "summary.json").read_text())
    s["c"] = {"splits": {"testcrop": _write_model(out, "c", "testcrop", _rows(50)[:-1])}}
    (out / "summary.json").write_text(json.dumps(s))
    with pytest.raises(ValueError, match="different image lists"):
        cr.pairs(out, [("a", "c")], ex)


def test_freeze_records_thresholds_checkpoints_and_exclusions(run, tmp_path):
    out, ex = run
    p = cr.freeze(out, ["a", "b"], ex, tmp_path / "proto.json")
    assert p["evaluator"] == evaluator()
    assert p["primary_test_set"] == "clean"
    assert p["models"]["a"]["splits"]["testcrop"]["threshold"] == 0.3
    assert p["models"]["b"]["checkpoint_sha256"] == {"b.pt": "sha-b"}
    assert json.loads((tmp_path / "proto.json").read_text())["excluded"]["clean"]["photos"] == ["p0"]


def test_archived_roster_and_standard_table(run, tmp_path):
    out, ex = run
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"table": {"a": {}, "b": {}},
                               "pairs": {"b - a | testcrop": {}, "b - a | testdata": {}}}))
    assert cr.archived_pairs(old, ["a", "b"]) == [("a", "b")]
    with pytest.raises(ValueError, match="roster"):
        cr.archived_pairs(old, ["a"])
    dest = tmp_path / "standard.csv"
    cr.standard_table(out, ["a", "b"], dest)
    with dest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and float(rows[0]["f1"]) == pytest.approx(cr.table(out, ["a"], ex)["a"]["testcrop"]["standard"]["f1"])
    assert rows[0]["cldice"] == "nan"


def test_reject_counts_with_wrong_manifest(run):
    out, ex = run
    p = out / "a" / "testcrop" / "per_image_thr0.30.csv"
    p.write_text(p.read_text().replace("p0_1_1,", "wrong_1_1,", 1))
    with pytest.raises(ValueError, match="image manifest"):
        cr.table(out, ["a"], ex)


def test_pooled_f1_interval_is_undefined_when_all_foreground_is_empty():
    row = {"stem": "empty", "parent": "empty", **{k: 0 for k in CSV_COUNTS}}
    s = cr.pooled([row], n_boot=20)
    assert s["f1"] != s["f1"] and all(v != v for v in s["f1_ci95"])
