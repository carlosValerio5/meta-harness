"""ContextStore: file-system backed context larger than the context window.

The store never loads everything at once. It exposes narrow operations —
list, read (with byte offsets), grep, and (for writable stores such as code
workspaces) write / str_replace — that agents invoke as tools to pull in only
the slices of context they actually need.

The same class doubles as the rooted file-system accessor for a git workspace:
point it at the worktree with ``ignore_dirs={".git"}`` and the proposer's file
tools all route through it, containment-checked.
"""

from __future__ import annotations

import re
from pathlib import Path


class ContextStore:
    # Caps keep any single tool result comfortably inside the model's context.
    MAX_READ_CHARS = 20_000
    MAX_GREP_MATCHES = 50
    MAX_LIST_FILES = 500

    def __init__(self, root: Path | str, ignore_dirs: set[str] | None = None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.ignore_dirs = ignore_dirs or set()

    def _resolve(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"path escapes the store root: {relative!r}")
        return path

    def _ignored(self, path: Path) -> bool:
        parts = path.relative_to(self.root).parts
        return any(part in self.ignore_dirs for part in parts)

    def list_files(self, prefix: str = "") -> list[dict[str, object]]:
        """Relative paths and sizes of files under ``prefix`` (capped)."""
        base = self._resolve(prefix) if prefix else self.root
        if not base.exists():
            return []
        candidates = base.rglob("*") if base.is_dir() else [base]
        files: list[dict[str, object]] = []
        truncated = False
        for p in sorted(candidates):
            if not p.is_file() or self._ignored(p):
                continue
            if len(files) >= self.MAX_LIST_FILES:
                truncated = True
                break
            files.append(
                {"path": str(p.relative_to(self.root)), "bytes": p.stat().st_size}
            )
        if truncated:
            files.append(
                {"note": f"listing truncated at {self.MAX_LIST_FILES} files; narrow with prefix"}
            )
        return files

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
            if "path" not in info:
                continue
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
        """Create or overwrite a file (parents created as needed)."""
        path = self._resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def str_replace(self, relative: str, old: str, new: str) -> None:
        """Replace exactly one occurrence of ``old`` with ``new`` in a file."""
        path = self._resolve(relative)
        text = path.read_text()
        count = text.count(old)
        if count != 1:
            raise ValueError(
                f"old_str occurs {count} times in {relative!r}; it must occur exactly once"
            )
        path.write_text(text.replace(old, new, 1))
