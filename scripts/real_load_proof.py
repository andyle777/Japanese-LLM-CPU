#!/usr/bin/env python3
"""Real-load proof: load a real model through TransformersBackend and
generate from it, printing a structured verdict.

This is the proof event the README's Status section has always pointed
at. It exists so that "a real load works" is a claim with a log behind
it, produced by the package's own backend path -- not by FakeBackend
(which is not a model and is never used here) and not by ad-hoc
transformers calls that bypass the seat gate.

What it does, in order:

1. Optionally verifies the weights file(s) in --model-dir against an
   expected total size and SHA-256 (streamed; the file never loads
   into memory). Any mismatch aborts before load: VERIFY_FAILED.
2. Prints the seat's verify_installation report (wired / activatable,
   required vs available bytes).
3. Loads through jpllm_cpu.backend.TransformersBackend (which
   re-checks the memory gate itself) and generates a short completion
   for --prompt.

Verdict lines (grep-able, one per line):

    VERIFY_OK ...            weights matched the expected size/sha256
    REAL_LOAD_OK ...         backend loaded the model
    GENERATED text=...       the model's actual generated text
    REAL_LOAD_PROOF_DONE     success; exit code 0
    VERIFY_FAILED ...        weights mismatch; exit code 1
    REAL_LOAD_FAILED ...     gate/import/load/generate refusal; exit 1

Usage:

    python3 scripts/real_load_proof.py --model-dir /path/to/model \
        [--expect-size 17180435832] [--expect-sha256 <hex>] \
        [--prompt 'こんにちは'] [--max-new-tokens 16]

The Kaggle kernel in the project's proof run calls exactly this
script against the assembled, hash-verified LLM-jp-4.2-8b-thinking
directory, with this repository attached as a dataset -- so the code
under proof is the code in this repo, byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jpllm_cpu.backend import TransformersBackend  # noqa: E402
from jpllm_cpu.seat import BackendUnavailable, Seat  # noqa: E402

DEFAULT_PROMPT = "こんにちは、今日は"


def stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(model_dir: Path, expect_size: int | None,
                   expect_sha256: str | None) -> bool:
    weight_files = sorted(model_dir.glob("*.safetensors"))
    total = sum(p.stat().st_size for p in weight_files)
    if expect_size is not None and total != expect_size:
        print(f"VERIFY_FAILED size: expected {expect_size} bytes, "
              f"found {total} bytes")
        return False
    if expect_sha256 is not None:
        if len(weight_files) != 1:
            print("VERIFY_FAILED sha256: expected exactly one weights "
                  f"file, found {len(weight_files)}")
            return False
        actual = stream_sha256(weight_files[0])
        if actual != expect_sha256:
            print(f"VERIFY_FAILED sha256: expected {expect_sha256}, "
                  f"found {actual}")
            return False
    if expect_size is not None or expect_sha256 is not None:
        print(f"VERIFY_OK size={total} sha256_checked="
              f"{expect_sha256 is not None}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--expect-size", type=int, default=None)
    parser.add_argument("--expect-sha256", default=None)
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir)
    if not verify_weights(model_dir, args.expect_size, args.expect_sha256):
        return 1

    seat = Seat(model_dir)
    report = seat.verify_installation()
    print(f"SEAT wired={report['wired']} "
          f"activatable={report['activatable']} "
          f"required_bytes={report['required_bytes']} "
          f"available_bytes={report['available_bytes']}")
    if report["problems"]:
        print("SEAT problems: " + "; ".join(report["problems"]))

    backend = TransformersBackend()
    try:
        backend.load(model_dir)
    except BackendUnavailable as exc:
        print(f"REAL_LOAD_FAILED load: {exc}")
        return 1
    print("REAL_LOAD_OK backend=transformers")

    try:
        result = backend.generate(args.prompt,
                                  max_new_tokens=args.max_new_tokens)
    except BackendUnavailable as exc:
        print(f"REAL_LOAD_FAILED generate: {exc}")
        return 1
    print(f"GENERATED prompt_tokens={result['prompt_tokens']} "
          f"completion_tokens={result['completion_tokens']} "
          f"elapsed_seconds={result['elapsed_seconds']:.3f}")
    print(f"GENERATED_TEXT {result['text']}")
    print("REAL_LOAD_PROOF_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
