"""Lightweight in-memory dependency graph for cross-file code reasoning.

Persisted as /data/graphs/<project>.json between restarts.
"""

from __future__ import annotations

import json
from pathlib import Path


class DependencyGraph:
    def __init__(self) -> None:
        # file (relative) → list of imported module names
        self._imports: dict[str, list[str]] = {}
        # symbol_name → file (most recent definition wins)
        self._symbols: dict[str, str] = {}

    def add_file(self, filename: str, imports: list[str], symbols: list[str]) -> None:
        self._imports[filename] = list(set(imports))
        for sym in symbols:
            self._symbols[sym] = filename

    def get_related_files(self, filename: str, all_files: list[str]) -> list[str]:
        """Files in the project that this file imports."""
        imported = set(self._imports.get(filename, []))
        related = []
        for f in all_files:
            if f == filename:
                continue
            stem = Path(f).stem
            # Match module name or file path fragment
            if stem in imported or f in imported or any(i.endswith(stem) for i in imported):
                related.append(f)
        return related

    def get_dependents(self, filename: str) -> list[str]:
        """Files in the project that import this file."""
        stem = Path(filename).stem
        return [
            f
            for f, imps in self._imports.items()
            if f != filename and any(stem in i for i in imps)
        ]

    def find_symbol(self, symbol: str) -> str | None:
        """Return the file that defines this symbol, or None."""
        return self._symbols.get(symbol)

    def expand_context(
        self, seed_files: list[str], all_files: list[str], depth: int = 1
    ) -> list[str]:
        """
        BFS from seed_files following import edges up to `depth` hops.
        Returns the full expanded set of file names (seeds included).
        """
        seen: set[str] = set(seed_files)
        frontier = list(seed_files)
        for _ in range(depth):
            next_frontier: list[str] = []
            for f in frontier:
                for rel in self.get_related_files(f, all_files):
                    if rel not in seen:
                        seen.add(rel)
                        next_frontier.append(rel)
            frontier = next_frontier
            if not frontier:
                break
        return list(seen)

    def to_dict(self) -> dict:
        return {"imports": self._imports, "symbols": self._symbols}

    @classmethod
    def from_dict(cls, data: dict) -> "DependencyGraph":
        g = cls()
        g._imports = data.get("imports", {})
        g._symbols = data.get("symbols", {})
        return g

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "DependencyGraph":
        if path.exists():
            try:
                return cls.from_dict(json.loads(path.read_text()))
            except Exception:
                pass
        return cls()
