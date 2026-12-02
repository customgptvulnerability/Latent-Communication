"""Offline artifact tests (no GPU, no model weights, no network). Not executed during release packaging.

    pytest -q tests/                      # artifact-level checks (this file)
    pytest -q e2e_marble/tests            # original unit tests of the end-to-end workflow (needs the Qwen3 tokenizer
                                          # and the pinned MARBLE clone; see docs/REPRODUCIBILITY.md)
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_python_file_parses():
    bad = []
    for p in ROOT.rglob("*.py"):
        try:
            ast.parse(p.read_text())
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}: {e}")
    assert not bad, bad


def test_no_machine_specific_absolute_paths_in_code():
    # absolute home/scratch paths, and absolute /data/<user>/ paths (artifact-relative data/e2e_marble etc. are fine)
    pat = re.compile(r"/home/[\w.-]+/|/var/tmp/\w|(?<![\w.$}])/data/(?!e2e_marble|scratch|ext)\w+/")
    hits = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.suffix in {".py", ".sh", ".md", ".cff", ".txt"}
            and p.is_file() and pat.search(p.read_text(errors="ignore"))]
    assert not hits, hits


def test_packaged_files_match_release_manifest():
    man = json.loads((ROOT / "docs" / "release" / "RELEASE_MANIFEST.json").read_text())["files"]
    bad = [m["artifact_path"] for m in man
           if hashlib.sha256((ROOT / m["artifact_path"]).read_bytes()).hexdigest() != m["artifact_sha256"]]
    assert not bad, bad


def test_vendored_library_imports():
    sys.path.insert(0, str(ROOT))
    from prism_ai.privacy.rdp_accountant import compute_gaussian_dp_accounting  # noqa: F401
    from prism_ai.privacy.gaussian_mechanism import compute_noise_std
    from prism_ai.evaluation.adversaries.adversary_metrics import distinguishing_advantage_from_auroc
    assert compute_noise_std(1.0, 2.0, sensitivity_mode="diameter") == 4.0
    assert abs(distinguishing_advantage_from_auroc(0.75) - 0.5) < 1e-12


def test_manuscript_claims_verify():
    pytest.importorskip("sklearn")
    pytest.importorskip("threadpoolctl")
    v = _load("verify_manuscript_claims", ROOT / "scripts" / "verify_manuscript_claims.py")
    v.RESULTS.clear()
    for fn in (v.verify_locality, v.verify_structural, v.verify_gaussian, v.verify_calibration, v.verify_e2e):
        fn()
    failed = [r for r in v.RESULTS if not r["pass"]]
    assert not failed, failed
    assert len(v.RESULTS) >= 70


def test_provenance_integrity_script():
    p = _load("check_provenance", ROOT / "scripts" / "check_provenance.py")
    assert p.main() == 0
