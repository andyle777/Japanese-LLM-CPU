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
- **Optional backend, lazy import.** If `transformers`/`torch` are present,
  the runner can route to them. If they are absent, importing this package
  still works and activation fails with a clear, named error
  (`BackendUnavailable`) — never an opaque `ImportError` traceback from deep
  inside a call.
- **Memory gate before load.** Required bytes = weights bytes + 1 GiB
  headroom. Available RAM is read cross-platform (POSIX `sysconf`,
  Windows `GlobalMemoryStatusEx`, graceful unknown otherwise). A seat that
  cannot fit reports `activatable: False`; `activate()` raises
  `SeatUnavailable` rather than pretending.
- **Manifest verification.** File sizes and optional SHA-256 hashes are
  checked against a manifest before anything is trusted.
- **Honest dry runs.** With no backend, `runner` performs a dry run and
  says so in its result: `served_by_backend: False`, `dry_run: True`.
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
```

Run the tests:

```bash
python3 -m pytest tests/ -q
# or, stdlib only:
python3 -m unittest discover -s tests -v
```

## Status

**v0.1 — honest scaffolding, not a serving engine.**

- Verification, manifest checking, memory gate, fallback tokenizer and
  dry-run runner: implemented and tested.
- Real generation requires the optional backend (`transformers` + `torch`),
  which is **not bundled** and not a hard dependency.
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
  runner.py          dry-run programme runner (+ optional backend route)
  cli.py             verify / gate / dry-run subcommands
tests/
  test_manifest.py
  test_seat.py
  test_tokenizer.py
  test_runner.py
DESIGN.md
pyproject.toml
```

## License

MIT — see `LICENSE`. Copyright (c) 2026 Andy.
