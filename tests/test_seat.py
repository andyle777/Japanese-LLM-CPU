import json
import tempfile
import unittest
from pathlib import Path

from jpllm_cpu.seat import (
    HEADROOM_BYTES,
    Seat,
    SeatUnavailable,
    _linux_memavailable_bytes,
    gate_decision,
)


def make_model_dir(root: Path, weights_size: int = 2048) -> Path:
    model_dir = root / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x00" * weights_size)
    return model_dir


class TestGateArithmetic(unittest.TestCase):
    def test_gate_passes_when_available_above_required(self):
        self.assertTrue(gate_decision(1000, 1001))
        self.assertTrue(gate_decision(1000, 1000))

    def test_gate_fails_when_available_below_required(self):
        self.assertFalse(gate_decision(1000, 999))

    def test_gate_fails_when_available_unknown(self):
        self.assertFalse(gate_decision(1000, None))


class TestSeat(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_wired_and_activatable_with_injected_ram(self):
        model_dir = make_model_dir(self.root, weights_size=2048)
        seat = Seat(model_dir, available_bytes=2048 + HEADROOM_BYTES)
        report = seat.verify_installation()
        self.assertTrue(report["wired"], report)
        self.assertTrue(report["activatable"], report)
        self.assertEqual(report["required_bytes"], 2048 + HEADROOM_BYTES)
        self.assertEqual(report["weights_bytes"], 2048)

    def test_not_activatable_when_ram_too_small(self):
        model_dir = make_model_dir(self.root, weights_size=2048)
        seat = Seat(model_dir, available_bytes=1024)
        report = seat.verify_installation()
        self.assertTrue(report["wired"], report)
        self.assertFalse(report["activatable"], report)

    def test_activate_raises_seat_unavailable_when_too_small(self):
        model_dir = make_model_dir(self.root, weights_size=4096)
        seat = Seat(model_dir, available_bytes=1024)
        with self.assertRaises(SeatUnavailable):
            seat.activate()

    def test_missing_config_is_not_wired(self):
        model_dir = self.root / "model"
        model_dir.mkdir()
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 16)
        seat = Seat(model_dir, available_bytes=10**12)
        report = seat.verify_installation()
        self.assertFalse(report["wired"], report)
        with self.assertRaises(SeatUnavailable):
            seat.activate()

    def test_part_files_alone_are_not_weights(self):
        model_dir = self.root / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        (model_dir / "part.0").write_bytes(b"\x00" * 16)
        seat = Seat(model_dir, available_bytes=10**12)
        report = seat.verify_installation()
        self.assertFalse(report["wired"], report)
        self.assertEqual(report["weights_bytes"], 0)


class TestLinuxMemAvailable(unittest.TestCase):
    """The Linux available-RAM figure is MemAvailable (free + reclaimable
    cache), not free pages alone -- a free-pages reading collapses after
    any large file write and refused a fittable load on Kaggle
    (1 Jan 2027 proof run v1)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_meminfo(self, text: str) -> str:
        path = self.root / "meminfo"
        path.write_text(text, encoding="ascii")
        return str(path)

    def test_parses_memavailable_kib_to_bytes(self):
        path = self._write_meminfo(
            "MemTotal:       33000000 kB\n"
            "MemFree:         5000000 kB\n"
            "MemAvailable:   28000000 kB\n"
        )
        self.assertEqual(_linux_memavailable_bytes(path), 28000000 * 1024)

    def test_missing_memavailable_returns_none(self):
        path = self._write_meminfo("MemTotal:       33000000 kB\n")
        self.assertIsNone(_linux_memavailable_bytes(path))

    def test_missing_file_returns_none(self):
        self.assertIsNone(
            _linux_memavailable_bytes(str(self.root / "does-not-exist"))
        )


if __name__ == "__main__":
    unittest.main()
