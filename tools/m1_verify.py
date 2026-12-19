"""M1 verification harness — stdlib only, because pytest is not installed.

Runs every ``test_*`` function in ``m1/tests/test_*.py`` and prints a gate table.
Each test module declares the gate it discharges via a module-level ``GATE``.

Usage:  python3 tools/m1_verify.py [-v]
Exit:   0 = all gates green, 1 = at least one failure.
"""

from __future__ import annotations

import importlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST_DIR = ROOT / "m1" / "tests"


def discover() -> list[tuple[str, object]]:
    modules: list[tuple[str, object]] = []
    for path in sorted(TEST_DIR.glob("test_*.py")):
        modules.append((path.stem, importlib.import_module(f"m1.tests.{path.stem}")))
    if not modules:
        raise SystemExit("no test modules found — refusing to report a green gate")
    return modules


def main(argv: list[str]) -> int:
    verbose = "-v" in argv or "--verbose" in argv
    print(f"MMed-RAG M1 verification  ·  python {sys.version.split()[0]}  ·  {TEST_DIR}")
    print("-" * 78)

    rows: dict[str, dict[str, float]] = {}
    failures: list[tuple[str, str, str]] = []
    total = 0

    for stem, module in discover():
        gate = getattr(module, "GATE", "UNASSIGNED")
        tests = [(name, fn) for name, fn in vars(module).items()
                 if name.startswith("test_") and callable(fn)]
        if not tests:
            failures.append((stem, "<module>", "module contains no tests"))
            continue
        bucket = rows.setdefault(gate, {"tests": 0.0, "pass": 0.0, "fail": 0.0, "seconds": 0.0})
        for name, fn in tests:
            total += 1
            started = time.perf_counter()
            try:
                fn()
                ok, detail = True, ""
            except BaseException:  # noqa: BLE001 - a harness must never crash mid-run
                ok, detail = False, traceback.format_exc()
            elapsed = time.perf_counter() - started

            bucket["tests"] += 1
            bucket["seconds"] += elapsed
            bucket["pass" if ok else "fail"] += 1
            if not ok:
                failures.append((stem, name, detail))
            if verbose or not ok:
                print(f"  {'PASS' if ok else 'FAIL'}  {stem}::{name}  ({elapsed * 1000:.0f} ms)")

    print("-" * 78)
    print(f"{'GATE':<14}{'TESTS':>7}{'PASS':>7}{'FAIL':>7}{'TIME':>10}")
    for gate in sorted(rows):
        row = rows[gate]
        print(f"{gate:<14}{int(row['tests']):>7}{int(row['pass']):>7}{int(row['fail']):>7}"
              f"{row['seconds']:>9.2f}s")
    print("-" * 78)

    if failures:
        print(f"{len(failures)} FAILURE(S) of {total} tests\n")
        for stem, name, detail in failures:
            print(f"### {stem}::{name}")
            print(detail)
        print("GATE RESULT: FAIL — stop and report, do not adjust the protocol (condition 6)")
        return 1

    print(f"GATE RESULT: PASS — {total} tests, {len(rows)} gates, 0 failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
