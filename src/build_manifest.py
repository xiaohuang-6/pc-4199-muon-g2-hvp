#!/usr/bin/env python3
"""Build/verify deterministic SHA-256 manifest.json for the PC-4199 submission repo."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    raise SystemExit("ERROR: Refusing to run under python -O / PYTHONOPTIMIZE.")

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "manifest.json"
EXCLUDE = {"manifest.json", "check_output.txt"}


def compute_manifest() -> dict:
    entries = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(".git/") or rel in EXCLUDE or rel.endswith(".pyc") or "__pycache__" in rel:
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        entries.append({"path": rel, "bytes": p.stat().st_size, "sha256": h})
    return {"schema": "pc-4199-manifest/1", "file_count": len(entries), "files": entries}


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--build"
    payload = compute_manifest()
    if mode == "--verify":
        assert MANIFEST.is_file(), f"Missing {MANIFEST}"
        ref = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert ref == payload, "manifest.json mismatch detected!"
        print(f"MANIFEST_VERIFY=PASS files={payload['file_count']}")
    else:
        MANIFEST.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"MANIFEST_BUILD=PASS files={payload['file_count']}")


if __name__ == "__main__":
    main()
