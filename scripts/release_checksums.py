"""Write and verify a SHA-256 manifest for a built Phase 4 release."""

import hashlib
from pathlib import Path


MANIFEST = "SHA256SUMS"


def inventory(root: Path) -> str:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in release: {path}")
        if path.is_file() and path != root / MANIFEST:
            relative = path.relative_to(root).as_posix()
            if "\n" in relative or "\r" in relative or "\\" in relative:
                raise ValueError(f"Unsupported filename in release: {relative!r}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            rows.append(f"{digest}  {relative}\n")
    return "".join(rows)


def verify(root: Path) -> None:
    if inventory(root) != (root / MANIFEST).read_text(encoding="utf-8"):
        raise ValueError("Phase 4 release content differs from SHA256SUMS")
