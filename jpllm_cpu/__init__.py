"""Japanese-LLM-CPU: a CPU-first seat/runner for Japanese LLMs.

Standard library only. Heavy backends (transformers/torch) are optional
lazy imports and are never required to import this package.
"""

from .backend import Backend, FakeBackend, TransformersBackend
from .manifest import ManifestError, verify_manifest
from .seat import BackendUnavailable, Seat, SeatUnavailable, available_ram_bytes, gate_decision
from .tokenizer_iface import FallbackTokenizer, Tokenizer

__version__ = "0.2.0"

__all__ = [
    "Backend",
    "BackendUnavailable",
    "FakeBackend",
    "FallbackTokenizer",
    "ManifestError",
    "Seat",
    "SeatUnavailable",
    "Tokenizer",
    "TransformersBackend",
    "__version__",
    "available_ram_bytes",
    "gate_decision",
    "verify_manifest",
]
