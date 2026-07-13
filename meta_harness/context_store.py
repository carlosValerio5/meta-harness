"""ContextStore: file-system backed context larger than the context window.

The store never loads everything at once. It exposes three narrow operations —
list, read (with byte offsets), and grep — that the proposer agent invokes as
tools to pull in only the slices of context it actually needs.
"""

from __future__ import annotations

import re
from pathlib import Path


class ContextStore:
    # Caps keep any single tool result comfortably inside the model's context.
    MAX_READ_CHARS = 20_000
    MAX_GREP_MATCHES = 50

    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"path escapes the context store: {relative!r}")
        return path

    def list_files(self, prefix: str = "") -> list[dict[str, object]]:
        """Relative paths and sizes of files under ``prefix``."""
        base = self._resolve(prefix) if prefix else self.root
        if not base.exists():
            return []
        files = base.rglob("*") if base.is_dir() else [base]
        return [
            {"path": str(p.relative_to(self.root)), "bytes": p.stat().st_size}
            for p in sorted(files)
            if p.is_file()
        ]

    def read(self, relative: str, offset: int = 0, limit: int | None = None) -> str:
        """Read a slice of one file, capped at MAX_READ_CHARS."""
        limit = min(limit or self.MAX_READ_CHARS, self.MAX_READ_CHARS)
        text = self._resolve(relative).read_text(errors="replace")
        chunk = text[offset : offset + limit]
        if offset + limit < len(text):
            chunk += f"\n... [truncated; file continues at offset {offset + limit} of {len(text)}]"
        return chunk

    def grep(self, pattern: str, prefix: str = "") -> list[dict[str, object]]:
        """Regex search across the store; returns file, line number, and line."""
        rx = re.compile(pattern)
        matches: list[dict[str, object]] = []
        for info in self.list_files(prefix):
            path = self._resolve(str(info["path"]))
            try:
                lines = path.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for lineno, line in enumerate(lines, start=1):
                if rx.search(line):
                    matches.append(
                        {"path": info["path"], "line": lineno, "text": line.strip()[:500]}
                    )
                    if len(matches) >= self.MAX_GREP_MATCHES:
                        return matches
        return matches

    def write(self, relative: str, content: str) -> None:
        """Host-side helper for seeding the store (not exposed to the agent)."""
        path = self._resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
