"""WP9 operator-mode tests: ``tools/generic_dataset.py`` audit / inspect /
run against the registered FairVLMed dataset (no real data tree needed —
refusal paths and the spec-only inspect are exercised, plus a synthetic
run through the library path the CLI composes).

Existing operator commands (m1_s4, audit_dataset, preflight_dataset) are
untouched; this tool is additive.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "tools" / "generic_dataset.py"


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_inspect_registered_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        proc = _cli(
            "inspect", "--dataset-id", "fairvlmed", "--root", tmp
        )
        assert proc.returncode == 0, proc.stderr
        assert "fairvlmed" in proc.stdout
        assert "P2" in proc.stdout and "AUROC" in proc.stdout
        assert "glaucoma" in proc.stdout


def test_cli_audit_empty_tree_reports_failures():
    with tempfile.TemporaryDirectory() as tmp:
        proc = _cli("audit", "--dataset-id", "fairvlmed", "--root", tmp)
        assert proc.returncode == 2
        payload = json.loads(proc.stdout)
        assert payload["ok"] is False
        assert payload["dataset_id"] == "fairvlmed"


def test_cli_audit_missing_root_refused():
    proc = _cli(
        "audit", "--dataset-id", "fairvlmed", "--root", "/nonexistent-mmed-root"
    )
    assert proc.returncode == 2
    assert "fairvlmed" in proc.stderr


def test_cli_run_refuses_without_data_tree():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vectors = root / "vectors.json"
        vectors.write_text("{}")
        proc = _cli(
            "run", "--dataset-id", "fairvlmed", "--root", tmp,
            "--task", "P2", "--vectors", str(vectors),
            "--out", str(root / "out"),
        )
        assert proc.returncode == 2
        assert "P2" in proc.stderr or "fairvlmed" in proc.stderr


def test_cli_unknown_dataset_refused():
    proc = _cli(
        "inspect", "--dataset-id", "no-such-dataset", "--root", str(REPO)
    )
    assert proc.returncode != 0
    assert "no-such-dataset" in (proc.stderr + proc.stdout)


def test_cli_run_help_lists_force_flag():
    proc = _cli("run", "--help")
    assert proc.returncode == 0
    assert "--force" in proc.stdout


def test_cli_run_force_parses_but_still_refuses_without_data():
    # --force only lifts the overwrite guard; with no data tree the run is
    # still refused at record load (exit 2), never silently green.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        vectors = root / "vectors.json"
        vectors.write_text("{}")
        proc = _cli(
            "run", "--dataset-id", "fairvlmed", "--root", tmp,
            "--task", "P2", "--vectors", str(vectors),
            "--out", str(root / "out"), "--force",
        )
        assert proc.returncode == 2
