#!/usr/bin/env python3
"""
Record what the reported results rest on (Trello card "Segmentation Metrics": preserve archives, summaries, environments).

Writes results/integrity/archive_manifest.json with
  files        SHA-256, size and modification time of every result summary, report, executed notebook and evaluator
               script (results/, docs/report/*.pdf, */runned/*.ipynb, scripts/crack_eval.py and the fine-tuning scripts)
  pins         the SAM 3 commit and checkpoint revision used by the teacher notebooks
  environment  python, platform and the installed package versions of the local evaluation environment
  git          the commit the manifest was made at, and whether the tree had uncommitted changes

A later copy is checked with --check: every listed file must still exist with the same hash.

Usage
  python scripts/archive_manifest.py                  # write the manifest
  python scripts/archive_manifest.py --check          # compare the tree against it; exit 1 on any difference
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "integrity" / "archive_manifest.json"
PATTERNS = ["results/**/*.json", "results/**/*.csv", "docs/report/*.pdf", "docs/report/*.tex",
            "teacher_notebooks/runned/*.ipynb", "label_distill_notebooks/runned/*.ipynb",
            "scripts/crack_eval.py", "scripts/sam3_box_finetune.py", "scripts/sam2_teacher_finetune.py",
            "scripts/build_teacher_notebooks.py"]


def sha256(path):
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def listed():
    """Files covered by the manifest (the manifest itself excluded), sorted."""
    files = {p for pat in PATTERNS for p in ROOT.glob(pat) if p.is_file()}
    return sorted(p for p in files if p != OUT)


def git(*args):
    """Output of a git command in the repo, or None outside a repository."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build():
    """The manifest as a dict."""
    sys.path.insert(0, str(ROOT))
    from scripts.build_teacher_notebooks import SAM3_COMMIT, SAM3_HF_REVISION
    pkgs = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))},
        "pins": {"sam3_commit": SAM3_COMMIT, "sam3_hf_revision": SAM3_HF_REVISION},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "packages": dict(sorted(pkgs.items(), key=lambda kv: kv[0].lower()))},
        "files": [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p),
                   "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))} for p in listed()],
    }


def check():
    """Compare the tree with the saved manifest; return the list of differences."""
    old = json.loads(OUT.read_text())
    diffs = []
    for f in old["files"]:
        p = ROOT / f["path"]
        if not p.exists():
            diffs.append(f"missing: {f['path']}")
        elif sha256(p) != f["sha256"]:
            diffs.append(f"changed: {f['path']}")
    new = {str(p.relative_to(ROOT)) for p in listed()} - {f["path"] for f in old["files"]}
    diffs += [f"not in manifest: {n}" for n in sorted(new)]
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the tree against the saved manifest")
    a = ap.parse_args()
    if a.check:
        diffs = check()
        print(f"[archive] {len(diffs)} difference(s)" + "".join(f"\n  - {d}" for d in diffs))
        sys.exit(1 if diffs else 0)
    m = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(m, indent=1) + "\n")
    print(f"[archive] {len(m['files'])} files, {len(m['environment']['packages'])} packages, git {str(m['git']['commit'])[:7]}"
          f"{' (uncommitted changes)' if m['git']['dirty'] else ''} -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
