"""Backends: the real generation path behind the runner.

A backend knows how to load one model directory and generate from a
prompt. Two implementations ship here:

- :class:`TransformersBackend` -- the real path. ``torch``/``transformers``
  are imported lazily, inside :meth:`TransformersBackend.load` only; this
  module is importable with neither installed.
- :class:`FakeBackend` -- a deterministic stand-in used by the tests (and
  usable for pipeline plumbing). It performs no model inference and its
  output is a fixed transform of the prompt; it exists so the full
  gate -> load -> generate path is exercisable without torch.

The memory gate is enforced in two places, deliberately:

1. The runner checks the seat gate *before* it constructs or loads any
   backend, so a gate refusal never touches a backend factory.
2. :meth:`TransformersBackend.load` re-checks the gate itself (through an
   internal :class:`~jpllm_cpu.seat.Seat`) before importing the heavy
   libraries or loading anything, so direct backend users get the same
   refusal. Gate failure, import failure and load failure all surface as
   :class:`BackendUnavailable` carrying a plain reason -- never a raw
   traceback.

Generation results are plain dicts with keys ``text``,
``prompt_tokens``, ``completion_tokens`` and ``elapsed_seconds``
(``None`` when a backend cannot time itself).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .seat import HEADROOM_BYTES, BackendUnavailable, Seat
from .tokenizer_iface import FallbackTokenizer

__all__ = [
    "Backend",
    "BackendUnavailable",
    "FakeBackend",
    "TransformersBackend",
]


@runtime_checkable
class Backend(Protocol):
    """Minimal backend interface used by the runner."""

    name: str

    def load(self, model_dir: str | Path) -> None:
        ...

    def generate(self, prompt: str, max_new_tokens: int = 64) -> dict[str, Any]:
        ...


class TransformersBackend:
    """Real backend: a causal LM loaded on CPU via transformers/torch.

    The seat gate is re-checked inside :meth:`load` before any heavy
    import or load is attempted. ``available_bytes`` may be injected
    (tests do this); ``None`` reads the host's real available RAM.
    """

    name = "transformers"

    def __init__(
        self,
        *,
        available_bytes: int | None = None,
        headroom_bytes: int = HEADROOM_BYTES,
    ) -> None:
        self._available_override = available_bytes
        self._headroom_bytes = int(headroom_bytes)
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_dir: Path | None = None

    def load(self, model_dir: str | Path) -> None:
        model_dir = Path(model_dir)
        seat = Seat(
            model_dir,
            available_bytes=self._available_override,
            headroom_bytes=self._headroom_bytes,
        )
        report = seat.verify_installation()
        if not report["wired"]:
            raise BackendUnavailable(
                "model directory is not wired: " + "; ".join(report["problems"])
            )
        if not report["activatable"]:
            raise BackendUnavailable(
                "memory gate failed: required "
                f"{report['required_bytes']} bytes, available "
                f"{report['available_bytes']} bytes"
            )
        try:
            import torch  # noqa: F401  (optional backend; lazy by design)
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise BackendUnavailable(
                "optional backend not installed: install the 'backend' "
                "extra (torch and transformers) to load a model "
                "(the core package does not require them)"
            ) from exc
        try:
            # trust_remote_code is deliberate, not a default to copy: the
            # reference model's tokenizer_config.json carries an auto_map
            # to a tokenizer class shipped inside the model directory
            # itself (llmjp4_tokenizer.Llmjp4Tokenizer). Verified locally
            # (transformers 5.27.1, 1 Jan 2027): without this flag,
            # AutoTokenizer silently substitutes a generic tokenizers
            # backend built from tokenizer.json; with it, the model's
            # own Llmjp4Tokenizer loads. This project's contract is that
            # a real backend uses the model's own tokenizer, so the
            # flag is required for the load to be the load it claims
            # to be. The directory is local and is expected to have
            # been hash-verified before load (see manifest.py);
            # trusting its code is the documented trade.
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                str(model_dir), trust_remote_code=True
            )
            model.eval()
        except Exception as exc:
            raise BackendUnavailable(
                f"backend failed to load model from {model_dir}: {exc}"
            ) from exc
        self._tokenizer = tokenizer
        self._model = model
        self._model_dir = model_dir

    def generate(self, prompt: str, max_new_tokens: int = 64) -> dict[str, Any]:
        if self._model is None or self._tokenizer is None:
            raise BackendUnavailable("transformers backend used before load()")
        import torch

        started = time.perf_counter()
        input_ids = self._tokenizer(prompt, return_tensors="pt").input_ids
        prompt_tokens = int(input_ids.shape[1])
        generate_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        pad_token_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_token_id is not None:
            # Stated explicitly: open-ended generation otherwise guesses
            # the pad token from the EOS token, which mislabels padding
            # for tokenizers (like the reference model's) whose pad
            # token is a distinct id.
            generate_kwargs["pad_token_id"] = pad_token_id
        with torch.no_grad():
            output_ids = self._model.generate(input_ids, **generate_kwargs)
        new_ids = output_ids[0][prompt_tokens:]
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True)
        elapsed = time.perf_counter() - started
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(new_ids.shape[0]),
            "elapsed_seconds": elapsed,
        }


class FakeBackend:
    """Deterministic fake backend for tests and plumbing (NOT a model).

    ``load`` only records the model directory. ``generate`` tokenizes the
    prompt with the labelled fallback tokenizer and returns the prompt's
    token pieces in reverse order, capped at ``max_new_tokens`` -- a fixed
    transform, so the same prompt always yields the same completion.
    """

    name = "fake"

    def __init__(self) -> None:
        self._tokenizer = FallbackTokenizer()
        self._model_dir: Path | None = None
        self.load_count = 0
        self.generate_count = 0

    def load(self, model_dir: str | Path) -> None:
        self._model_dir = Path(model_dir)
        self.load_count += 1

    def generate(self, prompt: str, max_new_tokens: int = 64) -> dict[str, Any]:
        if self._model_dir is None:
            raise BackendUnavailable("fake backend used before load()")
        self.generate_count += 1
        started = time.perf_counter()
        token_ids = self._tokenizer.encode(prompt)
        completion_ids = list(reversed(token_ids))[:max_new_tokens]
        text = self._tokenizer.decode(completion_ids)
        elapsed = time.perf_counter() - started
        return {
            "text": text,
            "prompt_tokens": len(token_ids),
            "completion_tokens": len(completion_ids),
            "elapsed_seconds": elapsed,
        }
