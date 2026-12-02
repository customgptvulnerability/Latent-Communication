"""verify_evidence refuses tampered, incomplete, mismatched or draft-battery bundles."""
import hashlib
import json
import shutil
import pytest
import verify_evidence as V
from marble_tasks import load_tasks, schema_split

ROLES = ["I1", "I2", "I3", "I4", "I5"]


def sha(b): return hashlib.sha256(b).hexdigest()


def make_bundle(tmp, phase="dev", battery_path=None):
    battery_path = battery_path or V.HERE.joinpath("query_batteries.json")
    bb = battery_path.read_bytes()
    battery = json.loads(bb)
    tasks = load_tasks(); split = schema_split(tasks)
    fams = split["dev_families"] if phase == "dev" else split["confirm_families"]
    m = {"manifest_version": 1, "phase": phase, "marble_commit": V.MARBLE_COMMIT,
         "host": {k: ("x" if k != "ram_bytes" else 1) for k in V.REQUIRED_HOST}, "images": {"postgres_db": "postgres@sha256:" + "a" * 64},
         "query_battery": {"version": battery["version"], "sha256": sha(bb), "query_sha256": {r: [sha(q.encode()) for q in battery["batteries"][r]] for r in ROLES}},
         "tasks": []}
    for t in tasks:
        if t["family_id"] not in fams:
            continue
        e = {"task_id": t["task_id"], "schema_id": t["schema_id"], "init_sql_sha256": t["init_sql_sha256"], "anomalies": t["anomalies"], "files": {}}
        (tmp / t["task_id"]).mkdir()
        for r in ROLES:
            data = json.dumps({"task_id": t["task_id"], "role": r, "battery_version": battery["version"],
                               "results": [{"sql": q, "sql_sha256": sha(q.encode()), "status": "success", "columns": [], "rows": []} for q in battery["batteries"][r]]}).encode()
            (tmp / t["task_id"] / f"{r}.json").write_bytes(data)
            e["files"][r] = {"path": f"{t['task_id']}/{r}.json", "sha256": sha(data)}
        m["tasks"].append(e)
    (tmp / "manifest.json").write_text(json.dumps(m))
    return m


def test_valid_dev_bundle_passes(tmp_path):
    make_bundle(tmp_path)
    assert V.verify(tmp_path, "dev")["n_tasks"] == 20


def test_tampered_file_fails(tmp_path):
    m = make_bundle(tmp_path); p = tmp_path / m["tasks"][0]["files"]["I1"]["path"]
    p.write_bytes(p.read_bytes() + b" ")
    with pytest.raises(AssertionError, match="sha256"):
        V.verify(tmp_path, "dev")


def test_missing_task_fails(tmp_path):
    m = make_bundle(tmp_path); m["tasks"] = m["tasks"][1:]; (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(AssertionError, match="missing tasks"):
        V.verify(tmp_path, "dev")


def test_anomaly_mismatch_fails(tmp_path):
    m = make_bundle(tmp_path); m["tasks"][0]["anomalies"] = [{"anomaly": "VACUUM"}]; (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(AssertionError, match="anomaly"):
        V.verify(tmp_path, "dev")


def test_draft_battery_refused_for_confirm(tmp_path):
    live = json.loads(V.HERE.joinpath("query_batteries.json").read_text())
    draft = dict(live)
    draft["version"] = "v0-draft"

    battery_path = tmp_path / "draft_battery.json"
    battery_path.write_text(json.dumps(draft))

    make_bundle(tmp_path, "confirm", battery_path=battery_path)

    with pytest.raises(AssertionError, match="draft"):
        V.verify(tmp_path, "confirm", battery_path=battery_path)


def test_final_battery_accepted_for_confirm(tmp_path):
    m = make_bundle(tmp_path, "confirm")
    out = V.verify(tmp_path, "confirm")

    assert out["phase"] == "confirm"
    assert out["n_tasks"] == len(m["tasks"])
    assert out["battery_version"] == "v1-final"


def test_phase_mixing_refused(tmp_path):
    make_bundle(tmp_path, "dev")
    with pytest.raises(AssertionError):
        V.verify(tmp_path, "confirm")
