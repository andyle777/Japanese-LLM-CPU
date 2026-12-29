"""Command line interface: verify / gate / dry-run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .runner import run_programme
from .seat import Seat

_UNITS = ["B", "KiB", "MiB", "GiB", "TiB"]


def format_bytes(value: int | None) -> str:
    """Human-readable bytes with an explicit unit."""
    if value is None:
        return "unknown"
    size = float(value)
    unit = "B"
    for unit in _UNITS:
        if size < 1024.0 or unit == _UNITS[-1]:
            break
        size /= 1024.0
    if unit == "B":
        return f"{value} B"
    return f"{value} B ({size:.2f} {unit})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jpllm-cpu",
        description="CPU-first seat/runner for Japanese LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="verify a model directory")
    p_verify.add_argument("model_dir")

    p_gate = sub.add_parser("gate", help="show the memory gate for a model directory")
    p_gate.add_argument("model_dir")

    p_dry = sub.add_parser("dry-run", help="dry-run a prompt (no backend needed)")
    p_dry.add_argument("--prompt", required=True)
    p_dry.add_argument("--model-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "verify":
        seat = Seat(Path(args.model_dir))
        report = seat.verify_installation()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["wired"] else 1

    if args.command == "gate":
        seat = Seat(Path(args.model_dir))
        report = seat.verify_installation()
        print(f"model_dir:       {report['model_dir']}")
        print(f"weights:         {format_bytes(report['weights_bytes'])}")
        print(f"headroom:        {format_bytes(report['headroom_bytes'])}")
        print(f"required:        {format_bytes(report['required_bytes'])}")
        print(f"available:       {format_bytes(report['available_bytes'])}")
        print(f"wired:           {report['wired']}")
        print(f"activatable:     {report['activatable']}")
        if report["problems"]:
            print("problems:")
            for problem in report["problems"]:
                print(f"  - {problem}")
        return 0 if report["activatable"] else 1

    if args.command == "dry-run":
        seat = Seat(Path(args.model_dir)) if args.model_dir else None
        result = run_programme(args.prompt, seat=seat)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    return 2  # pragma: no cover - argparse enforces a valid subcommand


if __name__ == "__main__":
    sys.exit(main())
