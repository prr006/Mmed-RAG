"""Content-addressed artifact storage (stdlib).

Same discipline as the pipeline's K15 checks: the address *is* the digest, a
write never overwrites different content under the same digest, and a read
recomputes the digest before returning — so a tampered artifact on disk is
refused at the service boundary too.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class ArtifactError(RuntimeError):
    """An artifact is missing, tampered with, or would be silently replaced."""


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        digest = digest.lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ArtifactError(f"not a sha256 digest: {digest!r}")
        return self.root / digest[:2] / digest

    def put(self, payload: bytes) -> str:
        """Store bytes; returns the digest. Refuses digest collisions."""
        digest = hashlib.sha256(payload).hexdigest()
        target = self._path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != payload:
                raise ArtifactError(
                    f"artifact {digest[:12]}… exists with different content — "
                    "refusing to overwrite"
                )
            return digest
        # write-then-rename: a crash never leaves a half-written artifact
        fd, tmp = tempfile.mkstemp(dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return digest

    def get(self, digest: str) -> bytes:
        """Read bytes and re-verify the digest (tamper detection on read)."""
        target = self._path(digest)
        if not target.is_file():
            raise ArtifactError(f"artifact {digest[:12]}… not found")
        payload = target.read_bytes()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != digest.lower():
            raise ArtifactError(
                f"artifact {digest[:12]}… tampered: content hashes to {actual[:12]}…"
            )
        return payload

    def exists(self, digest: str) -> bool:
        return self._path(digest).is_file()
