#!/usr/bin/env python3
"""Verify a MARBLE evidence bundle on the H100 host BEFORE any evidence is consumed. Refuses (non-zero exit / exception) on:
missing files, sha256 mismatch, task ids or schema/init_sql not matching the pinned MARBLE tasks, anomaly parameters
differing from the pinned tasks, MARBLE commit mismatch, query-battery version/hash inconsistent with the local battery
file, per-query hashes inconsistent, or (confirm phase) a draft battery, a mixed host, or missing confirmatory tasks.

Usage: verify_evidence.py <bundle_dir> [--phase dev|confirm]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from config import MARBLE_COMMIT  # noqa: E402
from marble_tasks import load_tasks, schema_split  # noqa: E402

ROLES = ["I1", "I2", "I3", "I4", "I5"]
REQUIRED_HOST = ["host_fingerprint", "hostname", "os", "kernel", "cpu", "ram_bytes", "docker_version", "python_version", "generated_utc"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify(bundle: Path, phase: str, battery_path: Path = HERE / "query_batteries.json") -> dict:
    m = json.loads((bundle / "manifest.json").read_text())
    assert m.get("manifest_version") == 1
    assert m["phase"] == phase, f"bundle phase {m['phase']} != requested {phase}"
    assert m["marble_commit"] == MARBLE_COMMIT, "MARBLE commit mismatch"
    assert all(k in m["host"] for k in REQUIRED_HOST), "incomplete host manifest"
    assert m["images"] and all("@sha256:" in v for v in m["images"].values()), f"image digests missing: {m['images']}"
    bb = battery_path.read_bytes(); battery = json.loads(bb)
    assert m["query_battery"]["version"] == battery["version"], "query-battery version inconsistent with local battery"
    assert m["query_battery"]["sha256"] == sha(bb), "query-battery sha256 inconsistent with local battery"
    for r in ROLES:
        assert m["query_battery"]["query_sha256"][r] == [sha(q.encode()) for q in battery["batteries"][r]], r
    if phase == "confirm":
        assert not battery["version"].endswith("draft"), "confirmatory evidence from a draft battery"
    tasks = {t["task_id"]: t for t in load_tasks()}
    for e in m["tasks"]:
        t = tasks[e["task_id"]]                                            # KeyError = unknown task id
        assert e["schema_id"] == t["schema_id"] and e["init_sql_sha256"] == t["init_sql_sha256"], e["task_id"]
        assert e["anomalies"] == t["anomalies"], f"anomaly parameters differ for task {e['task_id']}"
        assert set(e["files"]) == set(ROLES), e["task_id"]
        for role, f in e["files"].items():
            p = bundle / f["path"]
            assert p.exists(), f"missing evidence file {p}"
            data = p.read_bytes()
            assert sha(data) == f["sha256"], f"sha256 mismatch: {p}"
            d = json.loads(data)
            assert d["task_id"] == e["task_id"] and d["role"] == role and d["battery_version"] == battery["version"]
            assert [x["sql_sha256"] for x in d["results"]] == m["query_battery"]["query_sha256"][role]
    split = schema_split(list(tasks.values()))
    fam = split["confirm_families"] if phase == "confirm" else split["dev_families"]
    need = {tid for tid, t in tasks.items() if t["family_id"] in fam}
    have = {e["task_id"] for e in m["tasks"]}
    assert need <= have, f"{phase} evidence missing tasks: {sorted(need - have, key=int)}"
    assert not (have - need), f"{phase} bundle contains tasks from the other phase: {sorted(have - need, key=int)}"
    return {"phase": phase, "n_tasks": len(have), "host_fingerprint": m["host"]["host_fingerprint"], "images": m["images"],
            "battery_version": battery["version"], "postgres_server_version": m.get("postgres_server_version")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("bundle"); ap.add_argument("--phase", default="confirm", choices=["dev", "confirm"])
    a = ap.parse_args()
    print(json.dumps(verify(Path(a.bundle), a.phase), indent=1))
