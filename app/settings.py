"""Environment-driven settings (stdlib; no pydantic, no import-time I/O)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class SettingsError(RuntimeError):
    """A setting is present but unusable (bad URL, missing directory)."""


#: Windows defaults matching the documented M1 layout on the operator's
#: machine, so launching on that machine needs zero configuration.
WINDOWS_DEFAULTS: dict[str, str] = {
    "dataset_root": r"D:\data\FairVLMed",
    "records_path": r"D:\data\FairVLMed\derived\RN50_CC12M_FP32\records.json",
    "embeddings_path": r"D:\data\FairVLMed\derived\RN50_CC12M_FP32\embeddings.npy",
    "p2_run_dir": r"runs\p2-full-20261220",
    "p2_provenance": r"provenance\p2_provenance.json",
    # P1 is optional: empty means "auto-discover under the artifact root".
    "p1_run_dir": "",
}

#: Environment variable for each explorer knob (``demo_mode`` is boolean,
#: ``dataset_id`` selects a registered dataset — Phase 2).
EXPLORER_ENV: dict[str, str] = {
    "dataset_root": "M1_APP_DATASET_ROOT",
    "records_path": "M1_APP_RECORDS",
    "embeddings_path": "M1_APP_EMBEDDINGS",
    "p2_run_dir": "M1_APP_P2_RUN",
    "p2_provenance": "M1_APP_P2_PROVENANCE",
    "p1_run_dir": "M1_APP_P1_RUN",
    "demo_mode": "M1_APP_DEMO",
    "dataset_id": "M1_APP_DATASET",
}


@dataclass(frozen=True, slots=True)
class Settings:
    #: Result-history database. ``sqlite:///...`` works everywhere (the
    #: groundwork default); production is expected to pass a ``postgresql://``
    #: URL once the operator provisions it.
    database_url: str = "sqlite:///runs.db"
    #: Content-addressed artifact root (rankings, summaries, reports).
    artifact_root: str = "artifacts"
    #: Refuse writes when the volume has less free space than this (bytes).
    min_free_bytes: int = 2 * 1024**3
    #: Bind address for `uvicorn app.api:create_app --factory`.
    host: str = "0.0.0.0"
    port: int = 8000

    # --- Explorer (read-only viewer) knobs ------------------------------
    #: Dataset root; record paths resolve inside it and nowhere else.
    dataset_root: str = ""
    #: ``records.json`` (the row → file map; row order is authoritative).
    records_path: str = ""
    #: Precomputed embeddings ``.npy`` — header-probed for the dashboard only.
    embeddings_path: str = ""
    #: P2 run directory holding ``rankings.jsonl`` + ``summary.json``.
    p2_run_dir: str = ""
    #: Frozen P2 provenance JSON (displayed verbatim, never modified).
    p2_provenance: str = ""
    #: Optional P1 run directory (``summary.json`` + ``report.md``).
    p1_run_dir: str = ""
    #: Synthetic-fixture banner flag (tests and the local demo only).
    demo_mode: bool = False
    #: Registered dataset this instance serves (Phase 2). Resolved through
    #: ``m1.dataset.REGISTRY`` at service construction — an unknown id is
    #: refused by name, never defaulted to another dataset.
    dataset_id: str = "fairvlmed"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://"))

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite://")

    def artifact_path(self) -> Path:
        path = Path(self.artifact_root)
        if not path.is_absolute() and not path.parts:
            raise SettingsError(f"unusable artifact_root {self.artifact_root!r}")
        return path

    def explorer_files(self) -> dict[str, str]:
        """Effective explorer paths, exactly as configured.

        Default resolution (environment → Windows default) happens once, in
        :func:`load_settings`, so a loaded ``Settings`` already carries the
        effective value. An explicitly empty path — ``Settings(embeddings_path=
        "")`` or ``M1_APP_EMBEDDINGS=""`` — means *disabled* and is preserved
        verbatim; it must never fall back to a real artifact path (a fallback
        here would silently point synthetic fixtures at the production
        embeddings file). Bare ``Settings()`` carries no paths at all.
        """
        return {
            "dataset_root": self.dataset_root,
            "records_path": self.records_path,
            "embeddings_path": self.embeddings_path,
            "p2_run_dir": self.p2_run_dir,
            "p2_provenance": self.p2_provenance,
            "p1_run_dir": self.p1_run_dir,
        }


def _as_bool(name: str, raw: str) -> bool:
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("", "0", "false", "no", "off"):
        return False
    raise SettingsError(f"{name}={raw!r} is not a boolean (use 1/0, true/false)")


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Build settings from the environment; validate, never guess.

    Missing ``M1_APP_*`` variables fall back to the documented defaults
    (Windows paths for the explorer knobs — see :data:`WINDOWS_DEFAULTS`),
    so the operator's machine works without any configuration at all.
    """
    source = os.environ if env is None else env
    defaults = Settings()                 # slots dataclass: no class-level defaults
    database_url = source.get("M1_APP_DATABASE_URL", defaults.database_url)
    artifact_root = source.get("M1_APP_ARTIFACT_ROOT", defaults.artifact_root)
    if not database_url.startswith(("sqlite://", "postgresql://", "postgres://")):
        raise SettingsError(
            f"M1_APP_DATABASE_URL must be sqlite:// or postgresql://, got {database_url!r}"
        )
    explorer: dict[str, object] = {}
    for field, default in WINDOWS_DEFAULTS.items():
        explorer[field] = source.get(EXPLORER_ENV[field], default)
    explorer["demo_mode"] = _as_bool(
        EXPLORER_ENV["demo_mode"], source.get(EXPLORER_ENV["demo_mode"], "")
    )
    explorer["dataset_id"] = source.get(
        EXPLORER_ENV["dataset_id"], defaults.dataset_id
    )
    settings = Settings(
        database_url=database_url,
        artifact_root=artifact_root,
        host=source.get("M1_APP_HOST", defaults.host),
        port=int(source.get("M1_APP_PORT", str(defaults.port))),
        **explorer,  # type: ignore[arg-type]
    )
    settings.artifact_path()          # raises SettingsError on nonsense
    return settings
