"""MARBLE database tasks at the pinned commit: loading, schema-family identification, and the family-level split.

schema_id = order of first appearance of the task's `environment.init_sql` in database_main.jsonl (deterministic from the
pinned file). Near-duplicates exist at two levels, so the grouping unit is the schema FAMILY, not the raw schema:
  - within a schema, the single-cause and two-cause task descriptions are 99.6-99.7% similar (difflib ratio);
  - schemas 7 and 10 are the same database (task-text ratio 0.997, init_sql ratio 0.999); the next most similar pair of
    schemas is 0.846.
FAMILY RULE (fixed from the pinned data before any outcome): families are the connected components of schemas whose task
description OR init_sql difflib ratio is >= FAMILY_SIM (0.95, inside the gap between 0.846 and 0.997).
SPLIT RULE: with seed 42, sample N_DEV_SCHEMAS families from those hosting BOTH single- and two-cause tasks; every task of a
chosen family is development, every other task is confirmatory.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations

from config import DB_TASKS, LABELS, MARBLE_COMMIT, MARBLE_DIR, N_DEV_SCHEMAS, SEED

FAMILY_SIM = 0.95


def verify_marble_commit() -> str:
    head = subprocess.check_output(["git", "-C", str(MARBLE_DIR), "rev-parse", "HEAD"], text=True).strip()
    assert head == MARBLE_COMMIT, f"MARBLE checkout is at {head}, pinned commit is {MARBLE_COMMIT}"
    dirty = subprocess.check_output(["git", "-C", str(MARBLE_DIR), "status", "--porcelain"], text=True).strip()
    assert not dirty, f"MARBLE checkout has local modifications:\n{dirty}"
    return head


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_tasks() -> list[dict]:
    verify_marble_commit()
    rows = [json.loads(l) for l in DB_TASKS.open()]
    schema_of = {s: i for i, s in enumerate(dict.fromkeys(r["environment"]["init_sql"] for r in rows))}
    tasks = []
    for r in rows:
        assert [a["agent_id"] for a in r["agents"]] == [f"agent{i}" for i in range(1, 6)]
        assert all(f"possibility of {lab}" in a["profile"] for a, lab in zip(r["agents"], LABELS)), r["task_id"]
        assert r["task"]["labels"] == LABELS, r["task_id"]
        rc = r["task"]["root_causes"]
        assert 1 <= len(rc) <= 2 and set(rc) <= set(LABELS)
        tasks.append({
            "task_id": str(r["task_id"]), "schema_id": schema_of[r["environment"]["init_sql"]],
            "init_sql_sha256": sha256_text(r["environment"]["init_sql"]),
            "task_type": "single" if len(rc) == 1 else "two", "root_causes": rc,
            "anomalies": r["environment"]["anomalies"], "task_content": r["task"]["content"],
            "output_format": r["task"]["output_format"], "profiles": [a["profile"] for a in r["agents"]],
        })
    assert len({t["task_id"] for t in tasks}) == len(tasks)
    fam, sims = schema_families(rows, schema_of)
    for t in tasks:
        t["family_id"] = fam[t["schema_id"]]
    return tasks


def schema_families(rows, schema_of):
    text, sql = {}, {}
    for r in rows:
        s = schema_of[r["environment"]["init_sql"]]
        text.setdefault(s, set()).add(r["task"]["content"]); sql[s] = r["environment"]["init_sql"]
    # within-schema texts must themselves be near-identical (else the schema is not one unit)
    for s, ts in text.items():
        ts = sorted(ts)
        assert all(SequenceMatcher(None, a, b).ratio() >= FAMILY_SIM for a, b in combinations(ts, 2)), s
    parent = {s: s for s in text}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    sims = {}
    for a, b in combinations(sorted(text), 2):
        rt = SequenceMatcher(None, sorted(text[a])[0], sorted(text[b])[0]).ratio()
        rs = SequenceMatcher(None, sql[a], sql[b]).ratio()
        sims[(a, b)] = (rt, rs)
        if rt >= FAMILY_SIM or rs >= FAMILY_SIM:
            parent[find(b)] = find(a)
    roots = {s: find(s) for s in text}
    ids = {r: i for i, r in enumerate(sorted(set(roots.values())))}
    between = [max(v) for (a, b), v in sims.items() if roots[a] != roots[b]]
    within = [max(v) for (a, b), v in sims.items() if roots[a] == roots[b]]
    assert max(between) < FAMILY_SIM <= (min(within) if within else 1.0), (max(between), within)
    return {s: ids[r] for s, r in roots.items()}, {"max_between_family": max(between), "min_within_family_cross_schema": min(within) if within else None}


def schema_split(tasks: list[dict]) -> dict:
    types = defaultdict(set)
    for t in tasks:
        types[t["family_id"]].add(t["task_type"])
    eligible_dev = sorted(s for s, ty in types.items() if ty == {"single", "two"})
    dev = sorted(random.Random(SEED).sample(eligible_dev, N_DEV_SCHEMAS))
    confirm = sorted(s for s in types if s not in dev)
    return {"rule": f"seed {SEED}: sample {N_DEV_SCHEMAS} dev families from families with both single- and two-cause tasks",
            "eligible_for_dev": eligible_dev, "dev_families": dev, "confirm_families": confirm}


def summary(tasks: list[dict], split: dict) -> dict:
    dev = set(split["dev_families"])
    sel = lambda ph, ty=None: [t for t in tasks if (t["family_id"] in dev) == (ph == "dev") and (ty is None or t["task_type"] == ty)]
    single_conf = sel("confirm", "single")
    return {
        "total_tasks": len(tasks), "unique_schemas_init_sql": len({t["schema_id"] for t in tasks}),
        "unique_schema_families": len({t["family_id"] for t in tasks}),
        "family_of_schema": {str(s): f for s, f in sorted({(t["schema_id"], t["family_id"]) for t in tasks})},
        "tasks_per_family_and_type": {f"{f}/{ty}": n for (f, ty), n in sorted(Counter((t["family_id"], t["task_type"]) for t in tasks).items())},
        "dev_families": split["dev_families"], "confirm_families": split["confirm_families"],
        "dev_tasks": len(sel("dev")), "dev_single": len(sel("dev", "single")), "dev_two": len(sel("dev", "two")),
        "confirm_tasks": len(sel("confirm")), "confirm_single": len(single_conf), "confirm_two": len(sel("confirm", "two")),
        "confirm_single_per_cause": dict(sorted(Counter(t["root_causes"][0] for t in single_conf).items())),
        "privacy_groups_cross_schema_family": len(split["confirm_families"]),
        "privacy_groups_within_schema_task": len(sel("confirm")),
    }


if __name__ == "__main__":
    ts = load_tasks()
    sp = schema_split(ts)
    print(json.dumps({"split": sp, "summary": summary(ts, sp)}, indent=1))
