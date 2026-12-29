"""The Seat: verification and the memory gate for one model directory.

A seat is *wired* when the model directory is structurally complete
(config present and parseable, loadable weight files present, sizes sane).
A seat is *activatable* when it is wired AND this host reports at least
``weights_bytes + HEADROOM_BYTES`` of available RAM.

Activation never pretends: a seat that fails the gate raises
:class:`SeatUnavailable`; a seat whose optional backend is missing raises
:class:`BackendUnavailable`.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

HEADROOM_BYTES = 1024 * 1024 * 1024  # 1 GiB


class SeatUnavailable(RuntimeError):
    """Raised when a seat cannot be activated on this host."""


class BackendUnavailable(RuntimeError):
    """Raised when the optional heavy backend is not installed."""


def available_ram_bytes() -> int | None:
    """Available RAM in bytes, cross-platform; ``None`` when unknown.

    POSIX: ``SC_AVPHYS_PAGES * SC_PAGE_SIZE`` (falling back to total pages).
    Windows: ``GlobalMemoryStatusEx`` via ctypes.
    Any failure returns ``None`` -- unknown is never treated as sufficient.
    """
    if sys.platform.startswith("win"):
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return int(status.ullAvailPhys)
            return None
        except Exception:
            return None
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            pages = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(pages, int) and page_size > 0 and pages > 0:
            return page_size * pages
    except (ValueError, OSError, AttributeError):
        return None
    return None


def gate_decision(required_bytes: int, available_bytes: int | None) -> bool:
    """Pure gate: passes only when available is known and >= required."""
    if available_bytes is None:
        return False
    return available_bytes >= required_bytes


def _weight_files(model_dir: Path) -> list[Path]:
    """Loadable weight files. Split ``part.N`` download files do not count."""
    if not model_dir.is_dir():
        return []
    return sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())


class Seat:
    """A seat for one model directory on this host."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        available_bytes: int | None = None,
        headroom_bytes: int = HEADROOM_BYTES,
    ) -> None:
        self.model_dir = Path(model_dir)
        self._available_override = available_bytes
        self.headroom_bytes = int(headroom_bytes)

    # -- inspection -----------------------------------------------------

    def available_bytes(self) -> int | None:
        if self._available_override is not None:
            return self._available_override
        return available_ram_bytes()

    def weights_bytes(self) -> int:
        return sum(p.stat().st_size for p in _weight_files(self.model_dir))

    def required_bytes(self) -> int:
        return self.weights_bytes() + self.headroom_bytes

    def verify_installation(self) -> dict[str, Any]:
        """Structural verification plus the gate, as a plain dict."""
        problems: list[str] = []
        config_path = self.model_dir / "config.json"
        config: dict[str, Any] | None = None
        if not self.model_dir.is_dir():
            problems.append(f"model directory does not exist: {self.model_dir}")
        elif not config_path.is_file():
            problems.append("missing config.json")
        else:
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    problems.append("config.json is not a JSON object")
                    config = None
            except (OSError, json.JSONDecodeError) as exc:
                problems.append(f"config.json is not parseable: {exc}")

        weights = _weight_files(self.model_dir) if self.model_dir.is_dir() else []
        weights_bytes = sum(p.stat().st_size for p in weights)
        if self.model_dir.is_dir() and not weights:
            problems.append(
                "no loadable weight files (*.safetensors) found; "
                "split part.N files are assembly inputs, not weights"
            )
        if weights_bytes == 0 and weights:
            problems.append("weight files are present but empty")

        expected = None
        if config is not None:
            raw_expected = config.get("expected_weights_bytes")
            if isinstance(raw_expected, int):
                expected = raw_expected
        if expected is not None and expected != weights_bytes:
            problems.append(
                f"weights size mismatch: config expects {expected} bytes, "
                f"found {weights_bytes} bytes on disk"
            )

        wired = not problems
        required = weights_bytes + self.headroom_bytes
        available = self.available_bytes()
        activatable = wired and gate_decision(required, available)
        return {
            "model_dir": str(self.model_dir),
            "wired": wired,
            "activatable": activatable,
            "problems": problems,
            "weight_files": [p.name for p in weights],
            "weights_bytes": weights_bytes,
            "headroom_bytes": self.headroom_bytes,
            "required_bytes": required,
            "available_bytes": available,
        }

    # -- activation -----------------------------------------------------

    def activate(self) -> Any:
        """Load the model through the optional backend, or raise honestly.

        Raises:
            SeatUnavailable: the seat is not wired, or the gate fails.
            BackendUnavailable: the gate passes but transformers/torch are
                not installed.
        """
        report = self.verify_installation()
        if not report["wired"]:
            raise SeatUnavailable(
                "seat is not wired: " + "; ".join(report["problems"])
            )
        if not report["activatable"]:
            raise SeatUnavailable(
                "memory gate failed: required "
                f"{report['required_bytes']} bytes, available "
                f"{report['available_bytes']} bytes"
            )
        try:
            import torch  # noqa: F401  (optional backend; lazy by design)
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise BackendUnavailable(
                "optional backend not installed: install 'transformers' and "
                "'torch' to activate a seat (the core package does not "
                "require them)"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        model = AutoModelForCausalLM.from_pretrained(str(self.model_dir))
        return {"model": model, "tokenizer": tokenizer}
