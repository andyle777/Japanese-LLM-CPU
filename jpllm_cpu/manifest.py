"""Model manifest parsing and verification.

A manifest describes the expected files of a model directory: for each
file a required ``size`` and an optional ``sha256``. Verification never
trusts the manifest or the disk alone -- it compares the two and reports
every discrepancy as a human-readable problem string.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK = 1024 * 1024  # 1 MiB streaming chunks for hashing large files


class ManifestError(ValueError):
    """Raised when a manifest itself is malformed."""


def load_manifest(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load a manifest from a dict, a JSON file path, or a JSON string."""
    if isinstance(source, dict):
        manifest = source
    elif isinstance(source, Path):
        manifest = json.loads(source.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        text = source.strip()
        if text.startswith("{"):
            manifest = json.loads(text)
        else:
            manifest = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raise ManifestError(f"unsupported manifest source: {type(source).__name__}")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ManifestError("manifest must be an object with a 'files' object")
    for name, entry in manifest["files"].items():
        if not isinstance(entry, dict) or "size" not in entry:
            raise ManifestError(f"manifest entry for {name!r} must include 'size'")
        if not isinstance(entry["size"], int) or entry["size"] < 0:
            raise ManifestError(f"manifest entry for {name!r} has an invalid size")
    return manifest


def sha256_file(path: Path) -> str:
    """Streamed SHA-256 of a file (never loads the whole file)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(model_dir: str | Path, manifest: dict[str, Any]) -> list[str]:
    """Return a list of problems; an empty list means verified."""
    manifest = load_manifest(manifest)
    root = Path(model_dir)
    problems: list[str] = []
    if not root.is_dir():
        return [f"model directory does not exist: {root}"]
    for name, entry in sorted(manifest["files"].items()):
        target = root / name
        if not target.is_file():
            problems.append(f"missing file: {name}")
            continue
        actual_size = target.stat().st_size
        if actual_size != entry["size"]:
            problems.append(
                f"size mismatch for {name}: expected {entry['size']} bytes, "
                f"found {actual_size} bytes"
            )
            continue
        expected_hash = entry.get("sha256")
        if expected_hash:
            actual_hash = sha256_file(target)
            if actual_hash.lower() != str(expected_hash).lower():
                problems.append(
                    f"sha256 mismatch for {name}: expected {expected_hash}, "
                    f"found {actual_hash}"
                )
    return problems


def build_manifest(model_dir: str | Path, names: list[str], with_hashes: bool = True) -> dict[str, Any]:
    """Build a manifest dict from files currently on disk."""
    root = Path(model_dir)
    files: dict[str, Any] = {}
    for name in names:
        target = root / name
        entry: dict[str, Any] = {"size": target.stat().st_size}
        if with_hashes:
            entry["sha256"] = sha256_file(target)
        files[name] = entry
    return {"files": files}
