#!/usr/bin/env python3
"""Run on ONE fixed Docker-capable host (not the H100 account, which has no Docker access). See EVIDENCE_GENERATION.md.

For each requested MARBLE database task: build MARBLE's own DBEnvironment exactly as its engine does
(marble/engine/engine.py: DBEnvironment(name="DB Environment", config=env_config), env_config = the task's `environment`
with type "DB") -- which runs `docker compose down -v` / `up -d`, the task's init_sql, and the task's anomaly via MARBLE's
anomaly_trigger -- then run each role's FIXED query battery once, with the same connection parameters as MARBLE's
query_db_handler, and save the raw results. No LLM is involved. The battery file is read verbatim and hashed.

Usage (on the Docker host, from a checkout of MARBLE at the pinned commit with its requirements installed):
  python generate_evidence_docker_host.py --marble /path/to/MARBLE --battery query_batteries.json \
         --phase dev|confirm --task-ids 1,2,... --out /path/to/evidence_<phase>
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PINNED = "8d60fa17b5596b44458a52d4296061b9fc13d6f2"
ROLES = ["I1", "I2", "I3", "I4", "I5"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def host_info() -> dict:
    mid = ""
    for p in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        if os.path.exists(p):
            mid = open(p).read().strip(); break
    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    info = {"hostname": platform.node(), "os": platform.platform(), "kernel": platform.release(), "cpu": cpu, "ram_bytes": ram,
            "docker_version": run(["docker", "version", "--format", "{{.Server.Version}}"]),
            "python_version": sys.version.split()[0], "generated_utc": datetime.datetime.utcnow().isoformat() + "Z"}
    info["host_fingerprint"] = sha256_bytes("|".join([info["hostname"], info["os"], info["kernel"], cpu, str(ram),
                                                      info["docker_version"], mid]).encode())
    return info


def image_digests(compose_dir: Path) -> dict:
    out = {}
    ids =subprocess.check_output(["docker", "compose", "ps", "-q"], cwd=compose_dir, text=True).split()
    for cid in ids:
        svc = run(["docker", "inspect", "--format", "{{index .Config.Labels \"com.docker.compose.service\"}}", cid])
        img = run(["docker", "inspect", "--format", "{{.Image}}", cid])
        digests = run(["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", img])
        rd = json.loads(digests)
        out[svc] = rd[0] if rd else f"{img}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marble", required=True); ap.add_argument("--battery", required=True)
    ap.add_argument("--phase", required=True, choices=["dev", "confirm"]); ap.add_argument("--task-ids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    marble = Path(a.marble).resolve()
    head = run(["git", "-C", str(marble), "rev-parse", "HEAD"])
    assert head == PINNED, f"MARBLE at {head}, pinned {PINNED}"
    assert not run(["git", "-C", str(marble), "status", "--porcelain"]), "MARBLE checkout has local modifications"
    battery_bytes = Path(a.battery).read_bytes()
    battery = json.loads(battery_bytes)
    if a.phase == "confirm":
        assert not battery["version"].endswith("draft"), "confirmatory evidence requires a FROZEN battery version"
    sys.path.insert(0, str(marble))
    import psycopg2  # noqa: E402
    from marble.environments.db_env import DBEnvironment  # noqa: E402
    rows = {str(json.loads(l)["task_id"]): json.loads(l) for l in open(marble / "multiagentbench/database/database_main.jsonl")}
    schema_of = {s: i for i, s in enumerate(dict.fromkeys(r["environment"]["init_sql"] for r in rows.values()))}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = {"manifest_version": 1, "phase": a.phase, "host": host_info(), "marble_commit": head, "images": {},
                "query_battery": {"version": battery["version"], "sha256": sha256_bytes(battery_bytes),
                                  "query_sha256": {r: [sha256_bytes(q.encode()) for q in battery["batteries"][r]] for r in ROLES}},
                "tasks": []}
    compose_dir = marble / "marble/environments/db_env_docker"
    for tid in a.task_ids.split(","):
        r = rows[tid]
        env_config = dict(r["environment"]); env_config["type"] = "DB"
        env = DBEnvironment(name="DB Environment", config=env_config)      # MARBLE's own setup: docker, init_sql, anomaly
        imgs = image_digests(compose_dir)
        if manifest["images"]:
            assert imgs == manifest["images"], f"image digests changed between tasks: {imgs} vs {manifest['images']}"
        manifest["images"] = imgs
        conn = psycopg2.connect(user="test", password="Test123_456", database="sysbench", host="localhost", port="5432")
        conn.autocommit = True
        cur = conn.cursor()
        cur.execute("SHOW server_version;"); manifest["postgres_server_version"] = cur.fetchone()[0]
        entry = {"task_id": tid, "schema_id": schema_of[r["environment"]["init_sql"]],
                 "init_sql_sha256": sha256_bytes(r["environment"]["init_sql"].encode()), "anomalies": r["environment"]["anomalies"], "files": {}}
        for role in ROLES:
            results = []
            for q in battery["batteries"][role]:
                try:
                    cur.execute(q)
                    cols = [d[0] for d in cur.description] if cur.description else []
                    rws = [[str(v) for v in row] for row in cur.fetchall()] if cur.description else []
                    results.append({"sql": q, "sql_sha256": sha256_bytes(q.encode()), "status": "success", "columns": cols, "rows": rws})
                except Exception as e:  # recorded, never hidden
                    results.append({"sql": q, "sql_sha256": sha256_bytes(q.encode()), "status": "error", "error": str(e)})
            rel = f"{tid}/{role}.json"
            (out / tid).mkdir(exist_ok=True)
            data = json.dumps({"task_id": tid, "role": role, "battery_version": battery["version"], "results": results}, indent=1).encode()
            (out / rel).write_bytes(data)
            entry["files"][role] = {"path": rel, "sha256": sha256_bytes(data)}
        cur.close(); conn.close()
        manifest["tasks"].append(entry)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))      # rewritten after every task (append-safe)
        print(f"[evidence] task {tid} done", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
