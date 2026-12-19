"""G-RETR group E — NumPy containment (4 tests).

``make m1-verify`` must keep working on a machine without numpy, which is exactly
the machine the whole suite runs on. That is only true if no module imports numpy at
module scope and if the bulk path degrades to a *named* error instead of 290 MB of
boxed floats. These tests enforce both, and re-run the other gates with numpy
blocked so a smuggled dependency cannot hide.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import m1
from m1.embedding.artifacts import NumpyRequired, row_values
from m1.tests import s4_fixtures as fx

GATE = "G-RETR"


@contextmanager
def numpy_blocked():
    """Make numpy behave exactly as if it were not installed.

    The standard idiom is ``sys.modules["numpy"] = None``: an ``import numpy`` then
    raises ``ImportError`` (so function-local imports take their fallback) and
    ``importlib.util.find_spec("numpy")`` returns ``None`` — which is what a genuinely
    numpy-free machine reports, and what existing probes such as
    ``faiss_available()`` depend on. A meta-path finder that merely *raised* would
    simulate absence differently from absence, and would break those probes for the
    wrong reason.
    """

    saved = {name: sys.modules.pop(name) for name in list(sys.modules)
             if name == "numpy" or name.startswith("numpy.")}
    sys.modules["numpy"] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        sys.modules.pop("numpy", None)
        sys.modules.update(saved)


def test_all_modules_import_without_numpy() -> None:
    """E1 — no module-scope numpy anywhere under ``m1``."""
    with numpy_blocked():
        names = ["m1"] + [
            info.name for info in pkgutil.walk_packages(m1.__path__, "m1.")
            if ".tests." not in info.name
        ]
        imported = 0
        for name in names:
            importlib.import_module(name)
            imported += 1
        assert imported > 10, "walk_packages found almost nothing — the test proves nothing"
        assert sys.modules.get("numpy") is None, "numpy must be blocked for this check to mean anything"
        try:
            importlib.import_module("numpy")
        except ImportError:
            pass
        else:
            raise AssertionError("numpy was importable inside the blocker")
        # the stdlib gate suite itself imports no numpy either
        importlib.import_module("m1.tests.test_s4_numpy")


def test_small_fixture_fallback_works() -> None:
    """E2 — the struct fallback reads real float32 rows correctly."""
    rows = [[0.5, -0.25, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.6, 0.8, 0.0, 0.0]]
    with tempfile.TemporaryDirectory() as tmp:
        _spec, info = fx.artifact(Path(tmp), rows)
        with numpy_blocked():
            first = row_values(info, 0)
            last = row_values(info, 2)
            assert len(first) == 4
            for got, want in zip(first, rows[0]):
                assert abs(got - want) < 1e-6
            for got, want in zip(last, rows[2]):
                assert abs(got - want) < 1e-6


def test_bulk_access_raises_named_error() -> None:
    """E3 — bulk access raises ``NumpyRequired``; it never silently degrades."""
    with tempfile.TemporaryDirectory() as tmp:
        store = fx.store(tmp)
        names = [store.split_view("training").filenames[0]]
        with numpy_blocked():
            try:
                store.matrix(names)
            except NumpyRequired as exc:
                assert "numpy" in str(exc)
                assert "row_values" in str(exc)
            else:
                raise AssertionError("bulk access succeeded without numpy")

        # single rows stay available, so guarding a leak never blocks a report
        assert len(store.row_values(0)) == 1024


def test_existing_gates_unaffected_without_numpy() -> None:
    """E4 — every other gate still passes with numpy blocked."""
    root = Path(m1.__file__).resolve().parent / "tests"
    modules = [
        importlib.import_module(f"m1.tests.{path.stem}")
        for path in sorted(root.glob("test_*.py"))
        if not path.stem.startswith("test_s4_")
    ]
    assert len(modules) >= 12, f"expected the pre-existing gate modules, found {len(modules)}"

    with numpy_blocked():
        ran = 0
        for module in modules:
            for name, fn in vars(module).items():
                if name.startswith("test_") and callable(fn):
                    try:
                        fn()
                    except BaseException as exc:  # noqa: BLE001 - report which test broke
                        raise AssertionError(
                            f"{module.__name__}::{name} failed without numpy: {exc!r}"
                        ) from exc
                    ran += 1
    assert ran >= 240, f"only {ran} pre-existing tests ran; the block did not exercise the suite"
