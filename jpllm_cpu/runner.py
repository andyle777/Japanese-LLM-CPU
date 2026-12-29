"""Programme runner: real backend when present, honest dry run otherwise.

Every result dict states plainly how it was produced:

- ``dry_run``: True when no backend served the programme.
- ``served_by_backend``: True only when the optional backend ran it.
- ``served_by_fallback_tokenizer``: True when the fallback tokenizer
  (not the model's real tokenizer) was used.
"""

from __future__ import annotations

from typing import Any

from .seat import Seat
from .tokenizer_iface import FallbackTokenizer


def backend_available() -> bool:
    """True when the optional transformers/torch backend is importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def run_programme(
    prompt: str,
    *,
    seat: Seat | None = None,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """Run a prompt/programme, or dry-run it honestly.

    With a seat whose gate passes and a backend installed, the programme is
    routed to the backend. In every other case a dry run is performed and
    labelled as such -- it never fabricates model output.
    """
    if seat is not None and backend_available():
        report = seat.verify_installation()
        if report["activatable"]:
            loaded = seat.activate()
            model = loaded["model"]
            tokenizer = loaded["tokenizer"]
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids
            output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
            text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
            return {
                "prompt": prompt,
                "output_text": text,
                "dry_run": False,
                "served_by_backend": True,
                "served_by_fallback_tokenizer": False,
            }

    tokenizer = FallbackTokenizer()
    token_ids = tokenizer.encode(prompt)
    reason = "no backend available"
    if seat is not None and not backend_available():
        reason = "optional backend (transformers/torch) not installed"
    elif seat is not None:
        reason = "seat is not activatable on this host"
    return {
        "prompt": prompt,
        "output_text": "",
        "completion_marker": "[dry-run: no model output produced]",
        "token_count": len(token_ids),
        "dry_run": True,
        "served_by_backend": False,
        "served_by_fallback_tokenizer": True,
        "reason": reason,
    }
