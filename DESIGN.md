# Design — Japanese-LLM-CPU

## Why CPU-first

The reference model, LLM-jp-4.2-8b-thinking, is an ~8B-parameter Japanese
model. In BF16 its single assembled `model.safetensors` is
17,180,435,832 bytes (~16.0 GiB). Hosts that could serve it from a GPU are
common in datacentres and rare on a desk. A CPU-first seat has to answer a
harder, more useful question than "how fast is generation": **can this host
hold this model at all, and can we prove the files on disk are the files we
think they are before we try?**

CPU-first also keeps the project honest about its environment: no CUDA
assumption, no driver matrix, and a memory model that is just arithmetic.

## Architecture

```
model_dir ──► manifest.verify ──► seat.verify_installation ──► gate
                                                                │
                                          activatable? ── no ──► SeatUnavailable
                                                │ yes
                                          activate() ──► optional backend
                                                │ absent
                                          BackendUnavailable (named, clear)

prompt ──► runner.run_programme ──► backend present? ──► backend result
                                  └─ no ──► dry-run result (labelled)
```

Modules are deliberately small and stdlib-only. The heavy backend is a lazy
import inside `runner.load_backend()` / `seat.activate()`; nothing at
package import time touches `torch` or `transformers`.

## Memory gate arithmetic

```
weights_bytes   = sum of sizes of weight files in the model directory
                  (model.safetensors, or model-*.safetensors shards,
                   or *.safetensors generally — see seat._weight_files)
headroom_bytes  = 1 GiB = 1,073,741,824 bytes (fixed constant, HEADROOM_BYTES)
required_bytes  = weights_bytes + headroom_bytes
activatable     = wired AND available_bytes is not None
                  AND available_bytes >= required_bytes
```

For the reference model: 17,180,435,832 + 1,073,741,824 =
**18,254,143,488 bytes required**. A host reporting less available RAM than
that is not activatable, full stop — no swap tricks, no mmap optimism are
counted toward the gate, because both have failure modes that only appear
mid-load. The gate is a pre-flight check, not a promise that a backend load
will succeed for other reasons (fragmentation, backend overhead); the
headroom exists to absorb exactly that uncertainty, and its size is a named
constant so it can be argued with.

Available RAM is read as follows:

- **POSIX:** `os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")`
  for total, and `SC_AVPHYS_PAGES` for available where present.
- **Windows:** `ctypes.windll.kernel32.GlobalMemoryStatusEx` with a
  `MEMORYSTATUSEX` structure; `ullAvailPhys` is the available figure.
- **Anything else / any failure:** `None` — the gate reports
  `available_bytes: None` and `activatable: False`. Unknown is never
  treated as sufficient.

Tests never depend on the host's real RAM: `Seat` accepts an injected
`available_bytes` value, and the gate is a pure function
(`gate_decision(required, available)`) that is tested directly.

## Weight-format handling

- Preferred: a single assembled `model.safetensors`.
- Sharded: `model-00001-of-0000N.safetensors` style files are summed.
- Split part files (`part.0` … `part.N`, as produced by some download
  routes) are **not** counted as weights: they are an assembly input, not a
  loadable artefact. A directory containing only part files is reported as
  not wired, with the reason stated.
- `config.json` must exist and parse as JSON. If the config (or an
  accompanying manifest) declares an expected total size, the on-disk total
  is compared against it and any mismatch is reported, not silently passed.

## Manifest verification

A manifest is a JSON object (or dict) of the form:

```json
{
  "files": {
    "config.json":        {"size": 1234},
    "model.safetensors":  {"size": 17180435832, "sha256": "<hex>"}
  }
}
```

`sha256` is optional per file; `size` is required. Verification reports
every discrepancy (missing file, size mismatch, hash mismatch) as a list of
human-readable problem strings; an empty list means verified. Hashing is
streamed in 1 MiB chunks so a 17 GB file never loads into memory.

## Tokenizer

`tokenizer_iface` defines a minimal protocol (`encode`/`decode`) and a
`FallbackTokenizer`: whitespace splitting over UTF-8 bytes with a stable
vocabulary built per-instance. It exists so tests, dry runs and pipeline
plumbing can run end-to-end with zero dependencies. It is labelled as a
fallback in code, in its class name, and in every dry-run result. It must
never be presented as the model's real tokenizer; a real backend supplies
the model's own tokenizer through the same interface.

## Runner honesty contract

Every result dict carries:

- `dry_run: bool`
- `served_by_backend: bool`
- `served_by_fallback_tokenizer: bool` (when tokenization happened)

A dry run echoes the prompt's token count and a deterministic placeholder
completion marker. It never fabricates model output.

## Non-goals for v0.1

- No serving API, no server, no streaming generation.
- No quantization, no GGUF conversion, no weight surgery.
- No downloading of weights (fetch + hash-verify is a separate, explicit
  step performed outside this package).
