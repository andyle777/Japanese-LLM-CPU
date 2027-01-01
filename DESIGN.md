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

prompt ──► runner.run_programme ──► seat gate ──► backend.load ──► backend.generate
                                  │        │             │
                                  │        │             └─ BackendUnavailable ──► dry-run result (reason carried)
                                  │        └─ gate fails ──► dry-run result (reason carried; factory never called)
                                  └─ no backend path ──► dry-run result (labelled)
```

Modules are deliberately small and stdlib-only. The heavy backend is a lazy
import inside `backend.TransformersBackend.load()` / `seat.activate()`;
nothing at package import time touches `torch` or `transformers`.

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

- **Linux:** `MemAvailable` from `/proc/meminfo` — the kernel's own
  estimate of memory available for new workloads without swapping
  (free pages plus reclaimable page cache). Free pages alone
  (`SC_AVPHYS_PAGES`) are *not* used on Linux: they collapse after any
  large file write because the written data sits in page cache. That
  measurement error decided a real run — the first Kaggle real-load
  proof (1 Jan 2027) assembled the 17 GB weights file, then read
  ~5.1 GB "available" by free pages and refused, on a host whose
  MemAvailable was ~28 GB. The gate arithmetic did not change; the
  measurement became the honest one. (The Cell-DNA seat this project
  was designed alongside reads MemAvailable the same way, and its
  31 Dec 2026 Kaggle proof passed its gate post-assembly with
  32,622,018,560 B reported.)
- **Other POSIX:** `os.sysconf("SC_AVPHYS_PAGES") *
  os.sysconf("SC_PAGE_SIZE")` for available (falling back to total
  pages) — no /proc/meminfo exists there to do better.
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

## Backend path (v0.2)

`backend.py` defines the generation interface:

```python
class Backend(Protocol):
    name: str
    def load(self, model_dir) -> None: ...
    def generate(self, prompt, max_new_tokens=64) -> dict: ...
    # returns {"text", "prompt_tokens", "completion_tokens", "elapsed_seconds"}
```

Two implementations:

- **`TransformersBackend`** — the real path. Loads the model's own
  tokenizer and a causal LM from the model directory, on CPU, via
  `AutoTokenizer` / `AutoModelForCausalLM`. `torch`/`transformers` are
  imported lazily inside `load()` and nowhere else. Generation decodes
  only the newly produced tokens, under `torch.no_grad()`, and reports
  prompt/completion token counts plus wall-clock elapsed seconds.
  Both `from_pretrained` calls pass `trust_remote_code=True`
  (v0.3): the reference model's `tokenizer_config.json` carries an
  `auto_map` to a tokenizer class shipped inside the model directory
  (`llmjp4_tokenizer.Llmjp4Tokenizer`), and without the flag
  transformers silently substitutes a generic tokenizers backend —
  verified locally on transformers 5.27.1 against the real model
  directory (generic `TokenizersBackend` without the flag,
  `Llmjp4Tokenizer` with it). A backend that tokenizes with a
  substitute is not serving the model's own tokenizer, whatever it
  calls itself; the model directory is local and hash-verified
  before load, so trusting its code is the documented trade.
  Generation also passes the tokenizer's `pad_token_id` explicitly
  when it has one, rather than letting generation guess it from EOS.
- **`FakeBackend`** — a deterministic stand-in for tests and plumbing.
  Its completion is the prompt's fallback-tokenizer pieces in reverse
  order. It is not a model and is never presented as one; it exists so
  the gate → load → generate path is exercised end-to-end in the test
  suite on hosts (like the development VM) where the real model cannot
  be loaded.

### Where the gate is enforced, and why twice

The gate is checked at two points, on purpose:

1. **In the runner, before any backend exists.** `run_programme` verifies
   the seat first. If the seat is not wired or not activatable, it
   returns a dry run carrying the gate's numbers as the reason — the
   backend factory is never called, so a refusal cannot half-load
   anything or spend minutes importing torch for a load that is known
   in advance to be refused.
2. **Inside `TransformersBackend.load()`, again.** A caller using the
   backend directly (bypassing the runner) gets the same refusal: the
   backend builds an internal `Seat` for the model directory and raises
   `BackendUnavailable` if it is not wired or not activatable, before
   importing the heavy libraries. When the runner uses the default
   factory, it passes the seat's own available-bytes reading and
   headroom into the backend, so both checks use identical inputs
   (including values injected by tests).

Import failure and load failure inside the backend are likewise wrapped
in `BackendUnavailable` with a plain reason; the CLI prints that reason
and exits non-zero rather than surfacing a traceback.

`Seat.activate()` (v0.1) remains the seat-level equivalent: same gate,
same named errors, returning the raw model/tokenizer pair. The runner's
backend path is the structured-result route built on top of the same
rules.

## Real-load proof (v0.3)

`scripts/real_load_proof.py` is the proof event as a programme: it
verifies the weights (size + streamed SHA-256) when given the expected
values, prints the seat report, then loads and generates through
`TransformersBackend` — the same code path a user runs, never
`FakeBackend` — and prints grep-able verdict lines (`VERIFY_OK`,
`REAL_LOAD_OK`, `GENERATED` / `GENERATED_TEXT`,
`REAL_LOAD_PROOF_DONE`, or a `*_FAILED` line with the reason).

The proof host is a Kaggle CPU kernel
(`andyle777/japanese-llm-cpu-real-load-proof`) because the
development VM cannot hold the model (see the 29 Dec 2026 attempt
record: resident, swap and mmap routes all closed by the host). The
kernel attaches this repository as a dataset (so the code under proof
is this tree, byte for byte), assembles the weights from the nine
part datasets of the verified artefact, and invokes the script with
the expected size and SHA-256. Run history: v1 (1 Jan 2027) failed at
the gate on the free-pages measurement error described in the gate
section above; v2, with the `MemAvailable` reader as the only change,
completed — `VERIFY_OK`, seat activatable (18,254,177,656 required
vs 32,406,478,848 available), 291 weight tensors loaded, 16 tokens
generated in 30.5 s, `REAL_LOAD_PROOF_DONE`.

## Runner honesty contract

Every result dict carries:

- `dry_run: bool`
- `served_by_backend: bool`
- `served_by_fallback_tokenizer: bool` (when tokenization happened)
- `backend: str | None` — the serving backend's name, or None (v0.2)
- `backend_attempted: bool` — True when a backend path was tried (v0.2)

A served result additionally carries `model_dir`, `prompt_tokens`,
`completion_tokens` and `elapsed_seconds`. A dry run echoes the prompt's
token count and a deterministic placeholder completion marker, and its
`reason` states why — including, when a backend was attempted, the
backend's refusal reason verbatim. It never fabricates model output.
The v0.1 keys are unchanged; v0.2 only adds keys.

## Non-goals

- No serving API, no server, no streaming generation.
- No quantization, no GGUF conversion, no weight surgery.
- No downloading of weights (fetch + hash-verify is a separate, explicit
  step performed outside this package).
