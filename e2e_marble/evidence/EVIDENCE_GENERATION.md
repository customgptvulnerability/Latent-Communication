# Generating MARBLE database evidence on the Docker host

The H100 account cannot use Docker: the socket is `root:docker`, the account is not in the group, and `sudo` needs a
password. Evidence is therefore generated on **one fixed Docker-capable machine** and transferred.
- **All confirmatory evidence must come from that same machine.** The verifier checks that the bundle has one host
  fingerprint.
- No LLM runs on the Docker host.

## Requirements on the Docker host

- Docker with `docker compose`. MARBLE's own code calls `sudo docker compose`, so the user needs sudo, or docker-group
  membership plus a sudo shim.
- Python 3.10+.
- A clone of MARBLE at **exactly** `8d60fa17b5596b44458a52d4296061b9fc13d6f2`, unmodified, with its Python
  requirements (`psycopg2`, …):

```bash
git clone https://github.com/ulab-uiuc/MARBLE.git && cd MARBLE && git checkout 8d60fa17b5596b44458a52d4296061b9fc13d6f2
pip install -e .            # or install MARBLE's dependencies as its README describes
```

- Copy from this repository: `e2e_marble/evidence/generate_evidence_docker_host.py` and the battery file
  `e2e_marble/evidence/query_batteries.json`.

## Two passes

The battery must be frozen from development data before any confirmatory evidence exists, so generation happens twice.

**1. Development pass: families {0, 1}; the draft battery is allowed.**

```bash
python generate_evidence_docker_host.py --marble /path/to/MARBLE --battery query_batteries.json \
  --phase dev --task-ids <DEV_TASK_IDS> --out evidence_dev
```

- The development task ids are printed by `python e2e_marble/marble_tasks.py` (every task whose `family_id` is in
  `dev_families`), and are listed in `results/e2e_marble/split.json`.
- Transfer `evidence_dev/` to `$PRISM_DATA_ROOT/e2e_marble/evidence_dev/` on the H100 host and verify it:
  `python e2e_marble/evidence/verify_evidence.py $PRISM_DATA_ROOT/e2e_marble/evidence_dev --phase dev`.

**2. Confirmatory pass: families {2, …, 9}; frozen battery only.** Run it after the battery is frozen, i.e. after its
version is changed from `v0-draft` to a final version and the file is copied back to the Docker host.

```bash
python generate_evidence_docker_host.py --marble /path/to/MARBLE --battery query_batteries.json \
  --phase confirm --task-ids <CONFIRM_TASK_IDS> --out evidence_confirm
```

- The generator refuses a draft battery for the confirmatory phase.
- Transfer to `$PRISM_DATA_ROOT/e2e_marble/evidence_confirm/` and run `verify_evidence.py … --phase confirm`.

## What the generator does, per task

1. It builds `marble.environments.db_env.DBEnvironment(name="DB Environment", config=task.environment | {type: "DB"})`
   exactly as MARBLE's engine does. That runs `docker compose down -v` / `up -d`, the task's `init_sql`,
   `CREATE EXTENSION pg_stat_statements`, the task's anomaly via MARBLE's `anomaly_trigger/main.py`, and MARBLE's alert
   wait.
2. It records the running images' digests (MARBLE's compose file uses unpinned tags) and the PostgreSQL server version.
3. It runs each role's fixed battery once, with MARBLE's `query_db_handler` connection parameters, and saves columns and
   rows (or the error) per query.
4. It writes `manifest.json` (rewritten after every task, so it is append-safe) with host facts, digests, battery hashes
   and the sha256 of every evidence file.

**Do not** mix hosts, edit evidence files by hand, or regenerate a subset for the confirmatory phase on another machine.
If a task fails, rerun the whole confirmatory pass on the same host and record the failure in
FINDINGS_MULTIAGENT_END_TO_END.md.
