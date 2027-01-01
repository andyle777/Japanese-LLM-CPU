# Japanese-LLM-CPU

A standalone, CPU-first runner/seat for Japanese large language models —
designed concretely around **LLM-jp-4.2-8b-thinking**, but written as its own
clean, self-contained project.

Most local-LLM tooling assumes a GPU. This project assumes the opposite:
a plain CPU host, limited RAM, and a model whose weights may be larger than
the machine trying to load them. Its first job is therefore not generation —
it is *honest verification*: is the model installed correctly, and can this
host actually hold it?

## Design

- **Pure Python 3.11+, standard library only** for the core. The package and
  its tests run fully with no third-party packages installed.
- **Optional backend, lazy import.** If `transformers`/`torch` are present
  (install the `backend` extra), the runner loads the model on CPU through
  `jpllm_cpu.backend.TransformersBackend` and generates for real. If they
  are absent, importing this package still works and activation fails with
  a clear, named error (`BackendUnavailable`) — never an opaque
  `ImportError` traceback from deep inside a call.
- **Memory gate before load.** Required bytes = weights bytes + 1 GiB
  headroom. Available RAM is read cross-platform (POSIX `sysconf`,
  Windows `GlobalMemoryStatusEx`, graceful unknown otherwise). A seat that
  cannot fit reports `activatable: False`; `activate()` raises
  `SeatUnavailable` rather than pretending.
- **Manifest verification.** File sizes and optional SHA-256 hashes are
  checked against a manifest before anything is trusted.
- **Honest dry runs.** With no backend, `runner` performs a dry run and
  says so in its result: `served_by_backend: False`, `dry_run: True`.
  When a backend was attempted and refused (gate, missing backend, load
  failure), the result carries the refusal reason verbatim.
- **Cross-platform paths.** `pathlib` everywhere; no POSIX-only assumptions
  in shipped code paths.

See `DESIGN.md` for the architecture notes and gate arithmetic.

## Quickstart

```bash
# Verify a model directory (config + weights present, sizes sane)
python -m jpllm_cpu verify /path/to/llm-jp-4.2-8b-thinking

# Show the memory gate: required vs available, with units
python -m jpllm_cpu gate /path/to/llm-jp-4.2-8b-thinking

# Dry run (no backend needed; result is labelled as a dry run)
python -m jpllm_cpu dry-run --prompt "こんにちは"

# Real run through the backend (requires the optional backend extra
# and a host that passes the memory gate; refuses plainly otherwise)
pip install "japanese-llm-cpu[backend]"
python -m jpllm_cpu run --model-dir /path/to/llm-jp-4.2-8b-thinking \
    --prompt "こんにちは" --max-new-tokens 64
```

Run the tests:

```bash
python3 -m pytest tests/ -q
# or, stdlib only:
python3 -m unittest discover -s tests -t .
```

## Status

**v0.3 — a real LLM-jp load is proven.** Test suite: 36 tests,
passing.

- Verification, manifest checking, memory gate and fallback tokenizer:
  implemented and tested (as in v0.1).
- **Backend path: code-complete.** `backend.py` defines the backend
  interface, a `TransformersBackend` (lazy torch/transformers import,
  CPU load, gate re-checked inside `load()`), and the runner routes to
  a backend whenever the seat gate passes, falling back to a labelled
  dry run — with the refusal reason included — whenever it does not.
  The full gate → load → generate path is exercised end-to-end in the
  test suite via a deterministic `FakeBackend`.
- **Real load proven on Kaggle, 1 Jan 2027.** Kernel
  `andyle777/japanese-llm-cpu-real-load-proof` v2, running this repo's
  own `scripts/real_load_proof.py` against the hash-verified
  LLM-jp-4.2-8b-thinking weights (17,180,435,832 bytes, sha256
  `0d575a77…c5063ccce`): `VERIFY_OK`, seat wired and activatable
  (required 18,254,177,656 bytes vs 32,406,478,848 available),
  `REAL_LOAD_OK`, and a real 16-token generation (prompt
  「こんにちは、今日は」, 30.5 s on the Kaggle CPU host) ending in
  `REAL_LOAD_PROOF_DONE`. The v1 run of the same kernel is also part
  of the record: it failed at the gate because the Linux
  available-RAM reader counted free pages only, which collapse after
  assembling a 17 GB file; the reader now uses `MemAvailable` (see
  DESIGN.md), and v2 passed with that fix as the only change.
- **Two v0.3 backend fixes came out of the proof work:**
  `from_pretrained` now passes `trust_remote_code=True` (without it,
  transformers silently substitutes a generic tokenizer backend for
  the model's own `Llmjp4Tokenizer` — verified locally), and
  generation passes the tokenizer's `pad_token_id` explicitly.
- **Still true: no real load on the development VM.** The reference
  model's gate requirement exceeds this host's RAM, and a 29 Dec 2026
  attempt record shows the BF16 artefact cannot be resident,
  swap-backed or mmap-streamed there. The proof host is Kaggle; the
  claim is exactly as large as that evidence and no larger.
- **No model weights are in this repo, ever.** Weights are obtained
  separately (e.g. from Hugging Face, at a pinned revision, hash-verified
  with the manifest tools here) and live outside the repo tree.
- The fallback tokenizer is a whitespace/byte tokenizer for tests and dry
  runs only. It is **not** the model's real tokenizer.

## Layout

```
jpllm_cpu/
  __init__.py        package surface + version
  __main__.py        python -m jpllm_cpu entry point
  seat.py            Seat: verify installation, memory gate, activate()
  manifest.py        manifest parsing + size/SHA-256 verification
  tokenizer_iface.py tokenizer protocol + labelled fallback tokenizer
  backend.py         backend interface, TransformersBackend, FakeBackend
  runner.py          programme runner: backend path or honest dry run
  cli.py             verify / gate / dry-run / run subcommands
tests/
  test_manifest.py
  test_seat.py
  test_tokenizer.py
  test_runner.py
  test_backend.py
scripts/
  real_load_proof.py the real-load proof event (verify + seat + load
                     + generate, structured verdict lines; run by the
                     Kaggle proof kernel against this exact tree)
DESIGN.md
pyproject.toml
```

## License

MIT — see `LICENSE`. Copyright (c) 2026 Andy.
