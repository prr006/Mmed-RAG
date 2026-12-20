"""Environment-driven settings (stdlib; no pydantic, no import-time I/O)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class SettingsError(RuntimeError):
    """A setting is present but unusable (bad URL, missing directory)."""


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


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Build settings from the environment; validate, never guess."""
    source = os.environ if env is None else env
    defaults = Settings()                 # slots dataclass: no class-level defaults
    database_url = source.get("M1_APP_DATABASE_URL", defaults.database_url)
    artifact_root = source.get("M1_APP_ARTIFACT_ROOT", defaults.artifact_root)
    if not database_url.startswith(("sqlite://", "postgresql://", "postgres://")):
        raise SettingsError(
            f"M1_APP_DATABASE_URL must be sqlite:// or postgresql://, got {database_url!r}"
        )
    settings = Settings(database_url=database_url, artifact_root=artifact_root)
    settings.artifact_path()          # raises SettingsError on nonsense
    return settings
