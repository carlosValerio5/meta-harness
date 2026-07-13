"""Minimal CLI: inspect an existing run directory.

The loop itself is meant to be driven from Python (you must supply an
Objective), but the archive and memory are plain files, so the CLI can show
the state of any run: the Pareto front, the best harness, and the traces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from meta_harness.archive import HarnessArchive
from meta_harness.memory import TraceMemory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meta-harness", description="Inspect a meta-harness run directory."
    )
    parser.add_argument("run_dir", type=Path, help="Directory containing harnesses/ and memory.jsonl")
    parser.add_argument(
        "command",
        choices=["summary", "best", "front", "traces"],
        help="What to show",
    )
    args = parser.parse_args(argv)

    archive = HarnessArchive(args.run_dir)
    memory = TraceMemory(args.run_dir / "memory.jsonl")

    if args.command == "summary":
        print(archive.summary())
    elif args.command == "best":
        best = archive.best()
        if best is None:
            print("(archive is empty)")
            return 1
        print(best.harness.to_json())
    elif args.command == "front":
        for entry in archive.pareto_front():
            print(entry.harness.to_json())
    elif args.command == "traces":
        print(memory.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
