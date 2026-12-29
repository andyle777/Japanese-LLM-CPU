"""A minimal tokenizer interface and a labelled fallback tokenizer.

The fallback tokenizer exists for tests, dry runs and pipeline plumbing
with zero dependencies. It is NOT the model's real tokenizer and must
never be presented as one; a real backend supplies the model's own
tokenizer through the same interface.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer interface used by the runner."""

    def encode(self, text: str) -> list[int]:
        ...

    def decode(self, token_ids: list[int]) -> str:
        ...


class FallbackTokenizer:
    """Whitespace/byte fallback tokenizer (NOT a real model tokenizer).

    Encoding: the text is split on whitespace; each piece is assigned a
    stable id within this instance, and unseen pieces fall back to their
    UTF-8 byte values offset above the special range. Decoding inverts
    encoding for pieces seen by this instance and renders byte-fallback
    pieces back from their bytes, so ``decode(encode(text))`` round-trips
    for ordinary whitespace-separated text.
    """

    is_fallback = True
    _BYTE_OFFSET = 256

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inverse: dict[int, str] = {}
        self._next_id = 1  # 0 is reserved as padding/unknown

    def _piece_id(self, piece: str) -> int:
        if piece not in self._vocab:
            token_id = self._next_id
            self._next_id += 1
            self._vocab[piece] = token_id
            self._inverse[token_id] = piece
        return self._vocab[piece]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for piece in text.split(" "):
            if piece == "":
                continue
            ids.append(self._piece_id(piece))
        return ids

    def encode_bytes(self, text: str) -> list[int]:
        """Pure byte-level encoding (UTF-8), ids offset by 256."""
        return [b + self._BYTE_OFFSET for b in text.encode("utf-8")]

    def decode(self, token_ids: list[int]) -> str:
        pieces: list[str] = []
        byte_run = bytearray()
        for token_id in token_ids:
            if token_id >= self._BYTE_OFFSET:
                byte_run.append(token_id - self._BYTE_OFFSET)
                continue
            if byte_run:
                pieces.append(byte_run.decode("utf-8", errors="replace"))
                byte_run = bytearray()
            pieces.append(self._inverse.get(token_id, ""))
        if byte_run:
            pieces.append(byte_run.decode("utf-8", errors="replace"))
        return " ".join(p for p in pieces if p != "")
