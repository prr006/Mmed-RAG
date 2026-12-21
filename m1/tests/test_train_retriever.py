"""`tools/train_retriever.py` CLI tests — dry-run, gates, named refusals.

GATE: G-TRAIN. Stdlib harness (no pytest, no fixtures): temp dirs come from
``tempfile``, captured output from ``redirect_stdout``/``redirect_stderr``.
Every path here is reachable without torch: execute() performs its cheap
integrity checks (spec, pairs, base-checkpoint digest) *before* the
environment probe, so the refusal the suite sees is deterministic anywhere.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

from m1 import config
from m1.tests.s4_fixtures import records_rows
from tools.train_retriever import AUTHORIZE_PHRASE, main

GATE = "G-TRAIN"


@contextlib.contextmanager
def _module_blocked(name: str):
    """Make ``name`` behave exactly as if it were not installed, then restore.

    Same ``sys.modules[name] = None`` idiom as the suite's numpy blocker:
    ``import`` raises ``ImportError`` and ``find_spec`` reports ``None``.
    Used to simulate a missing training stack deterministically — on a
    machine *with* torch the execute path must still refuse before any
    trainer is constructed (actually training inside the gate suite would
    be the failure this guards against).
    """
    saved = {n: sys.modules.pop(n) for n in list(sys.modules)
             if n == name or n.startswith(name + ".")}
    sys.modules[name] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.modules.pop(name, None)
        sys.modules.update(saved)


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:               # argparse or a _fail() path
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


def _fixture(root: Path, **spec_over) -> Path:
    rows = records_rows(20, 3, 0)                # 20 training rows ≥ N_FOLDS
    records_path = root / "records.json"
    records_body = json.dumps(rows)
    records_path.write_text(records_body, encoding="utf-8")
    records_sha = hashlib.sha256(records_body.encode("utf-8")).hexdigest()

    lines = ["filename,use,glaucoma,gpt4_summary"]
    for row in rows:
        use = "training" if row["split"] == config.TRAIN else "validation"
        index = int(row["filename"].split("_")[-1].split(".")[0])
        lines.append(f"{row['filename']},{use},{index % 2},text {row['filename']}")
    annotations = root / "annotations.csv"
    annotations.write_text("\n".join(lines) + "\n", encoding="utf-8")

    base = root / "base.safetensors"
    base.write_bytes(b"pretend-weights")
    digest = hashlib.sha256(base.read_bytes()).hexdigest()

    spec = {"fold": 0, "temperature": 0.07, "checkpoint_sha256": digest}
    spec.update(spec_over)
    spec_path = root / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "spec": spec,
                "records": str(records_path),
                "records_sha256": records_sha,
                "annotations": str(annotations),
                "image_root": str(root / "images"),
                "work_dir": str(root / "work"),
                "base_checkpoint": str(base),
            }
        ),
        encoding="utf-8",
    )
    return spec_path


def test_dry_run_validates_and_preflights_without_torch() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    code, out, _err = _run(["--spec", str(spec_path), "--dry-run"])
    assert code == 0, _err
    payload = json.loads(out)
    assert payload["ok"] is True and payload["mode"] == "dry-run"
    assert payload["n_train_pairs"] > 0
    assert payload["n_eval_queries"] > 0
    assert payload["spec_digest"]
    assert "probes" in payload["preflight"]
    # dry-run succeeds even when the S3 stack is absent — it reports, not fails
    if importlib.util.find_spec("torch") is None:
        assert "torch" in payload["preflight"]["missing"]


def test_dry_run_refuses_an_undeclared_deviation() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root, epochs=5)
    code, _out, err = _run(["--spec", str(spec_path), "--dry-run"])
    assert code == 2
    assert "deviation" in err


def test_dry_run_refuses_missing_inputs() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    payload["records"] = str(root / "ghost.jsonl")
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    code, _out, err = _run(["--spec", str(spec_path), "--dry-run"])
    assert code == 2
    assert "records not found" in err

    code, _out, err = _run(["--spec", str(root / "absent.json"), "--dry-run"])
    assert code == 2
    assert "spec not found" in err


def test_execute_requires_the_authorization_phrase() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    code, _out, err = _run(["--spec", str(spec_path), "--execute"])
    assert code == 2
    assert AUTHORIZE_PHRASE in err and "trains" in err


def test_execute_refuses_an_unpinned_base_checkpoint() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    payload["spec"] = {"fold": 0, "temperature": 0.07}   # no checkpoint_sha256
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    code, _out, err = _run(
        ["--spec", str(spec_path), "--execute", "--authorize", AUTHORIZE_PHRASE]
    )
    assert code == 2
    assert "K15" in err


def test_execute_refuses_a_base_checkpoint_with_the_wrong_digest() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    payload["spec"]["checkpoint_sha256"] = "0" * 64
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    code, _out, err = _run(
        ["--spec", str(spec_path), "--execute", "--authorize", AUTHORIZE_PHRASE]
    )
    assert code == 2
    assert "K15" in err


def test_execute_names_the_missing_training_stack() -> None:
    # Simulated absence, deterministic on every machine: bare interpreters,
    # partial stacks and full S3 stacks all take the same named-refusal path
    # here, and execute can never reach trainer construction in the suite.
    # (The previous version returned early whenever torch was installed,
    # silently testing nothing on exactly those machines.)
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    with _module_blocked("torch"):
        code, _out, err = _run(
            ["--spec", str(spec_path), "--execute", "--authorize", AUTHORIZE_PHRASE]
        )
    assert code == 2
    assert "nothing was trained" in err and "torch" in err


def test_execute_refuses_before_touching_a_missing_records_file() -> None:
    root = Path(tempfile.mkdtemp(prefix="m1-tr-cli-"))
    spec_path = _fixture(root)
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    payload["records"] = str(root / "ghost.jsonl")
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    code, _out, err = _run(
        ["--spec", str(spec_path), "--execute", "--authorize", AUTHORIZE_PHRASE]
    )
    assert code == 2
    assert "records not found" in err
