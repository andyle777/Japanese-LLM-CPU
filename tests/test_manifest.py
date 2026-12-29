import hashlib
import tempfile
import unittest
from pathlib import Path

from jpllm_cpu.manifest import build_manifest, verify_manifest


class TestManifest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        (self.dir / "config.json").write_bytes(b'{"model_type": "llama"}')
        (self.dir / "model.safetensors").write_bytes(b"\x00" * 128)

    def tearDown(self):
        self._tmp.cleanup()

    def test_good_manifest_verifies(self):
        manifest = build_manifest(self.dir, ["config.json", "model.safetensors"])
        self.assertEqual(verify_manifest(self.dir, manifest), [])

    def test_tampered_size_detected(self):
        manifest = build_manifest(self.dir, ["config.json", "model.safetensors"])
        manifest["files"]["model.safetensors"]["size"] += 1
        problems = verify_manifest(self.dir, manifest)
        self.assertTrue(any("size mismatch" in p for p in problems), problems)

    def test_tampered_hash_detected(self):
        manifest = build_manifest(self.dir, ["model.safetensors"])
        manifest["files"]["model.safetensors"]["sha256"] = hashlib.sha256(b"other").hexdigest()
        problems = verify_manifest(self.dir, manifest)
        self.assertTrue(any("sha256 mismatch" in p for p in problems), problems)

    def test_missing_file_detected(self):
        manifest = {"files": {"nope.safetensors": {"size": 1}}}
        problems = verify_manifest(self.dir, manifest)
        self.assertTrue(any("missing file" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
