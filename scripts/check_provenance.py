"""Provenance check: release integrity, and shipped files vs. the experiments' own run-time freeze records.

Two kinds of information are kept apart:
  * RELEASE integrity: docs/release/RELEASE_MANIFEST.json and docs/release/SHA256SUMS.txt were written when this
    package was assembled. They are packaging records, not experiment freeze records.
  * ORIGINAL provenance: the experiments recorded SHA-256 hashes of code, configuration and inputs at run time
    (FROZEN*.json, PRE_RUN_MANIFEST.json, *FREEZE*.json). These files are shipped as they are listed in the manifest
    ("original (byte-identical)" or "review-safe derivative").

For every 64-hex hash in the shipped freeze records this script reports
  VERIFIABLE   a file in this package has exactly that hash (anyone can check it);
  ATTESTED     only the packaging manifest's source_sha256 matches: the original was replaced by a documented
               derivative in this package, so the match rests on the packager's record;
  NOT-SHIPPED  no shipped file corresponds (object deliberately not redistributed; see docs/RELEASE_PROVENANCE.md).
It never edits any file.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"^[0-9a-f]{64}$")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    files = json.loads((ROOT / "docs" / "release" / "RELEASE_MANIFEST.json").read_text())["files"]
    bad = [m["artifact_path"] for m in files if sha(ROOT / m["artifact_path"]) != m["artifact_sha256"]]
    n_orig = sum(m["artifact_sha256"] == m["source_sha256"] for m in files)
    print(f"release integrity: {len(files) - len(bad)}/{len(files)} manifest files unchanged since packaging; "
          f"{n_orig} byte-identical to the original research files, {len(files) - n_orig} derivatives/excerpts")
    for b in bad:
        print("  CHANGED SINCE PACKAGING:", b)
    shipped = defaultdict(list)
    attested = defaultdict(list)
    for m in files:
        shipped[sha(ROOT / m["artifact_path"])].append(m["artifact_path"])
        if m["artifact_sha256"] != m["source_sha256"]:
            attested[m["source_sha256"]].append(m["artifact_path"])
    records = sorted(set(glob.glob(str(ROOT / "results/**/FROZEN*.json"), recursive=True)
                         + glob.glob(str(ROOT / "results/**/PRE_RUN_MANIFEST.json"), recursive=True)
                         + glob.glob(str(ROOT / "results/**/*FREEZE*.json"), recursive=True)))
    total = Counter()
    for rf in records:
        pairs = []

        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, str) and HEX.match(v):
                        pairs.append((f"{path}/{k}", v))
                    else:
                        walk(v, f"{path}/{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o):
                    walk(v, f"{path}[{i}]")
        walk(json.loads(Path(rf).read_text()))
        c = Counter()
        for _key, h in pairs:
            c["VERIFIABLE" if h in shipped else "ATTESTED" if h in attested else "NOT-SHIPPED"] += 1
        total.update(c)
        print(f"{Path(rf).relative_to(ROOT)}: {dict(c)}")
    print(f"\nTOTAL: {dict(total)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
