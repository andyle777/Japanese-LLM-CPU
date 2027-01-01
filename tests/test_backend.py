import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from jpllm_cpu.backend import FakeBackend, TransformersBackend
from jpllm_cpu.cli import build_parser, main as cli_main
from jpllm_cpu.runner import backend_available, run_programme
from jpllm_cpu.seat import HEADROOM_BYTES, BackendUnavailable, Seat
from jpllm_cpu.tokenizer_iface import FallbackTokenizer


def make_model_dir(root: Path, weights_size: int = 2048) -> Path:
    model_dir = root / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "llama"}), encoding="utf-8"
    )
    (model_dir / "model.safetensors").write_bytes(b"\x00" * weights_size)
    return model_dir


class RecordingFactory:
    """Backend factory that records how often it was called."""

    def __init__(self, backend=None, error: Exception | None = None):
        self.calls = 0
        self._backend = backend if backend is not None else FakeBackend()
        self._error = error

    def __call__(self):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._backend


class ExplodingLoadBackend:
    """Backend whose load() always refuses with BackendUnavailable."""

    name = "exploding"

    def load(self, model_dir):
        raise BackendUnavailable("load exploded on purpose")

    def generate(self, prompt, max_new_tokens=64):  # pragma: no cover
        raise AssertionError("generate must not be reached")


class TestFakeBackend(unittest.TestCase):
    def test_deterministic_reversed_completion(self):
        first, second = FakeBackend(), FakeBackend()
        first.load("unused")
        second.load("unused")
        a = first.generate("one two three")
        b = second.generate("one two three")
        self.assertEqual(a["text"], "three two one")
        self.assertEqual(a["text"], b["text"])
        self.assertEqual(a["prompt_tokens"], 3)
        self.assertEqual(a["completion_tokens"], 3)

    def test_completion_capped_at_max_new_tokens(self):
        backend = FakeBackend()
        backend.load("unused")
        result = backend.generate("one two three four", max_new_tokens=2)
        self.assertEqual(result["completion_tokens"], 2)
        self.assertEqual(result["text"], "four three")

    def test_generate_before_load_raises_backend_unavailable(self):
        with self.assertRaises(BackendUnavailable):
            FakeBackend().generate("hello")


class TestRunnerBackendPath(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = make_model_dir(self.root, weights_size=2048)

    def tearDown(self):
        self._tmp.cleanup()

    def _seat(self, available: int) -> Seat:
        return Seat(self.model_dir, available_bytes=available)

    def test_full_backend_path_serves_with_fake_backend(self):
        backend = FakeBackend()
        factory = RecordingFactory(backend)
        seat = self._seat(2048 + HEADROOM_BYTES)
        result = run_programme(
            "one two three", seat=seat, backend_factory=factory
        )
        self.assertTrue(result["served_by_backend"], result)
        self.assertFalse(result["dry_run"], result)
        self.assertFalse(result["served_by_fallback_tokenizer"], result)
        self.assertEqual(result["backend"], "fake")
        self.assertEqual(result["output_text"], "three two one")
        self.assertEqual(factory.calls, 1)
        self.assertEqual(backend.load_count, 1)
        self.assertEqual(backend.generate_count, 1)
        expected_prompt_tokens = len(FallbackTokenizer().encode("one two three"))
        self.assertEqual(result["prompt_tokens"], expected_prompt_tokens)
        self.assertEqual(result["completion_tokens"], expected_prompt_tokens)
        self.assertIsInstance(result["elapsed_seconds"], float)

    def test_factory_refusal_becomes_dry_run_with_reason(self):
        factory = RecordingFactory(error=BackendUnavailable("no fake today"))
        seat = self._seat(2048 + HEADROOM_BYTES)
        result = run_programme("hello", seat=seat, backend_factory=factory)
        self.assertTrue(result["dry_run"], result)
        self.assertFalse(result["served_by_backend"], result)
        self.assertTrue(result["backend_attempted"], result)
        self.assertIn("no fake today", result["reason"])
        self.assertEqual(factory.calls, 1)

    def test_load_refusal_becomes_dry_run_with_reason(self):
        factory = RecordingFactory(ExplodingLoadBackend())
        seat = self._seat(2048 + HEADROOM_BYTES)
        result = run_programme("hello", seat=seat, backend_factory=factory)
        self.assertTrue(result["dry_run"], result)
        self.assertFalse(result["served_by_backend"], result)
        self.assertIn("load exploded on purpose", result["reason"])

    def test_gate_refusal_never_touches_factory(self):
        factory = RecordingFactory()
        seat = self._seat(1)  # 1 byte of RAM: the gate must refuse
        result = run_programme("hello", seat=seat, backend_factory=factory)
        self.assertTrue(result["dry_run"], result)
        self.assertFalse(result["served_by_backend"], result)
        self.assertTrue(result["backend_attempted"], result)
        self.assertIn("memory gate failed", result["reason"])
        self.assertEqual(factory.calls, 0)


class TestTransformersBackendGate(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = make_model_dir(self.root, weights_size=2048)

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_refuses_at_gate_with_tiny_ram(self):
        backend = TransformersBackend(available_bytes=1)
        with self.assertRaises(BackendUnavailable) as caught:
            backend.load(self.model_dir)
        self.assertIn("memory gate failed", str(caught.exception))

    def test_load_refuses_unwired_directory(self):
        backend = TransformersBackend(available_bytes=10**12)
        with self.assertRaises(BackendUnavailable) as caught:
            backend.load(self.root / "does-not-exist")
        self.assertIn("not wired", str(caught.exception))

    def test_load_reports_missing_backend_when_gate_passes(self):
        if backend_available():
            self.skipTest("torch/transformers installed on this host")
        backend = TransformersBackend(available_bytes=10**12)
        with self.assertRaises(BackendUnavailable) as caught:
            backend.load(self.model_dir)
        self.assertIn("not installed", str(caught.exception))


class TestCliRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = make_model_dir(self.root, weights_size=2048)

    def tearDown(self):
        self._tmp.cleanup()

    def test_run_arg_parsing(self):
        args = build_parser().parse_args(
            ["run", "--model-dir", "x", "--prompt", "y", "--max-new-tokens", "5"]
        )
        self.assertEqual(args.command, "run")
        self.assertEqual(args.model_dir, "x")
        self.assertEqual(args.prompt, "y")
        self.assertEqual(args.max_new_tokens, 5)

    def test_run_serves_with_fake_backend(self):
        backend = FakeBackend()
        factory = RecordingFactory(backend)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = cli_main(
                ["run", "--model-dir", str(self.model_dir), "--prompt", "one two three"],
                backend_factory=factory,
                available_bytes=10**12,
            )
        self.assertEqual(code, 0)
        result = json.loads(stdout.getvalue())
        self.assertTrue(result["served_by_backend"], result)
        self.assertEqual(result["backend"], "fake")
        self.assertEqual(result["output_text"], "three two one")
        self.assertEqual(factory.calls, 1)

    def test_run_gate_refusal_exits_nonzero_and_skips_factory(self):
        factory = RecordingFactory()
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = cli_main(
                ["run", "--model-dir", str(self.model_dir), "--prompt", "hello"],
                backend_factory=factory,
                available_bytes=1,
            )
        self.assertEqual(code, 1)
        self.assertIn("memory gate refused", stderr.getvalue())
        self.assertEqual(factory.calls, 0)


class _FakeRow(list):
    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if isinstance(index, slice):
            return _FakeRow(result)
        return result


class _FakeIds:
    def __init__(self, rows):
        self._rows = [_FakeRow(r) for r in rows]

    @property
    def shape(self):
        return (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def __getitem__(self, index):
        return self._rows[index]


class _FakeTokenizer:
    pad_token_id = 4

    def __init__(self):
        self.load_kwargs = None

    def __call__(self, prompt, return_tensors=None):
        return types.SimpleNamespace(input_ids=_FakeIds([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens=True):
        return "生成テキスト"


class _FakeModel:
    def __init__(self):
        self.load_kwargs = None
        self.generate_kwargs = None

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        self.generate_kwargs = kwargs
        return _FakeIds([[1, 2, 3, 9, 9]])


def _fake_heavy_modules():
    """Fake torch/transformers modules recording from_pretrained kwargs."""
    tokenizer = _FakeTokenizer()
    model = _FakeModel()

    def tokenizer_from_pretrained(path, **kwargs):
        tokenizer.load_kwargs = kwargs
        return tokenizer

    def model_from_pretrained(path, **kwargs):
        model.load_kwargs = kwargs
        return model

    torch_mod = types.ModuleType("torch")
    torch_mod.no_grad = contextlib.nullcontext
    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=tokenizer_from_pretrained
    )
    transformers_mod.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=model_from_pretrained
    )
    return {"torch": torch_mod, "transformers": transformers_mod}, tokenizer, model


class TestTransformersBackendRemoteCode(unittest.TestCase):
    """The reference model's tokenizer ships as code inside the model
    directory (auto_map in tokenizer_config.json); load() must pass
    trust_remote_code=True or transformers silently substitutes a
    generic tokenizers backend for the model's own tokenizer class
    (verified locally against the real model directory, 1 Jan 2027)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.model_dir = make_model_dir(self.root, weights_size=2048)

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_trusts_model_dir_code_and_generates(self):
        modules, tokenizer, model = _fake_heavy_modules()
        backend = TransformersBackend(available_bytes=10**12)
        with mock.patch.dict(sys.modules, modules):
            backend.load(self.model_dir)
            result = backend.generate("こんにちは", max_new_tokens=2)
        self.assertEqual(tokenizer.load_kwargs, {"trust_remote_code": True})
        self.assertEqual(model.load_kwargs, {"trust_remote_code": True})
        self.assertEqual(model.generate_kwargs["max_new_tokens"], 2)
        self.assertEqual(model.generate_kwargs["pad_token_id"], 4)
        self.assertEqual(result["text"], "生成テキスト")
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertEqual(result["completion_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
