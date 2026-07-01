"""AST-aware code chunker.

Python → full ast module analysis (function + class level, with imports).
JS/TS  → regex-based function/class detection.
Go     → regex-based func detection.
Other  → file-level overlapping chunks.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Optional

SUPPORTED_LANGS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".sh": "bash",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".md": "markdown",
    ".txt": "text",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
}

_CHUNK = 1200
_OVERLAP = 150


def detect_language(filename: str) -> Optional[str]:
    return SUPPORTED_LANGS.get(Path(filename).suffix.lower())


def parse_file(code: str, filename: str) -> tuple[list[dict], list[str]]:
    """
    Returns (chunks, imports).

    Each chunk dict has:
        code       : str   — the source text to embed
        chunk_type : str   — "function" | "class" | "file"
        symbol     : str   — function/class name or filename
        line_start : int
        line_end   : int
        imports    : list[str]
    """
    ext = Path(filename).suffix.lower()
    if ext == ".py":
        return _parse_python(code, filename)
    if ext in {".js", ".ts", ".jsx", ".tsx"}:
        return _parse_js_ts(code, filename)
    if ext == ".go":
        return _parse_go(code, filename)
    return _parse_generic(code, filename), []


# ── Python ────────────────────────────────────────────────────────────────────

def _parse_python(code: str, filename: str) -> tuple[list[dict], list[str]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return _parse_generic(code, filename), []

    lines = code.splitlines()

    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)

    chunks: list[dict] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno + 20)
            source = "\n".join(lines[node.lineno - 1 : end])
            chunks.append(
                {
                    "code": source,
                    "chunk_type": "function",
                    "symbol": node.name,
                    "line_start": node.lineno,
                    "line_end": end,
                    "imports": imports,
                }
            )
        elif isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno + 80)
            source = "\n".join(lines[node.lineno - 1 : end])
            # Also add individual methods so they're independently retrievable
            chunks.append(
                {
                    "code": source[:_CHUNK * 2],  # cap class bodies
                    "chunk_type": "class",
                    "symbol": node.name,
                    "line_start": node.lineno,
                    "line_end": end,
                    "imports": imports,
                }
            )
            for item in ast.iter_child_nodes(node):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    m_end = getattr(item, "end_lineno", item.lineno + 20)
                    m_src = "\n".join(lines[item.lineno - 1 : m_end])
                    chunks.append(
                        {
                            "code": m_src,
                            "chunk_type": "method",
                            "symbol": f"{node.name}.{item.name}",
                            "line_start": item.lineno,
                            "line_end": m_end,
                            "imports": imports,
                        }
                    )

    if not chunks:
        return _parse_generic(code, filename), imports
    return chunks, imports


# ── JavaScript / TypeScript ───────────────────────────────────────────────────

_JS_FUNC = re.compile(
    r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(?:function\s+(\w+)|class\s+(\w+))"
    r"|^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\()",
    re.MULTILINE,
)
_JS_IMPORT = re.compile(r"""from\s+['"]([^'"]+)['"]|require\(['"]([^'"]+)['"]\)""")


def _parse_js_ts(code: str, filename: str) -> tuple[list[dict], list[str]]:
    lines = code.splitlines()
    imports = [m.group(1) or m.group(2) for m in _JS_IMPORT.finditer(code)]

    chunks: list[dict] = []
    for m in _JS_FUNC.finditer(code):
        symbol = m.group(1) or m.group(2) or m.group(3) or "anonymous"
        line_start = code[: m.start()].count("\n") + 1
        line_end = min(line_start + 59, len(lines))
        source = "\n".join(lines[line_start - 1 : line_end])
        chunks.append(
            {
                "code": source,
                "chunk_type": "function",
                "symbol": symbol,
                "line_start": line_start,
                "line_end": line_end,
                "imports": imports,
            }
        )

    if not chunks:
        return _parse_generic(code, filename), imports
    return chunks, imports


# ── Go ────────────────────────────────────────────────────────────────────────

_GO_FUNC = re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\(", re.MULTILINE)
_GO_IMPORT = re.compile(r'"([^"]+)"')


def _parse_go(code: str, filename: str) -> tuple[list[dict], list[str]]:
    lines = code.splitlines()
    # Rough import block is within the first 50 lines
    preamble = "\n".join(lines[:50])
    imports = _GO_IMPORT.findall(preamble)

    chunks: list[dict] = []
    for m in _GO_FUNC.finditer(code):
        symbol = m.group(1)
        line_start = code[: m.start()].count("\n") + 1
        line_end = min(line_start + 49, len(lines))
        source = "\n".join(lines[line_start - 1 : line_end])
        chunks.append(
            {
                "code": source,
                "chunk_type": "function",
                "symbol": symbol,
                "line_start": line_start,
                "line_end": line_end,
                "imports": imports,
            }
        )

    if not chunks:
        return _parse_generic(code, filename), imports
    return chunks, imports


# ── Generic (file-level chunks) ───────────────────────────────────────────────

def _parse_generic(code: str, filename: str) -> list[dict]:
    """Overlapping character-level chunks for files without structural parsing."""
    out: list[dict] = []
    start = 0
    while start < len(code):
        piece = code[start : start + _CHUNK].strip()
        if len(piece) > 30:
            line_start = code[:start].count("\n") + 1
            out.append(
                {
                    "code": piece,
                    "chunk_type": "file",
                    "symbol": Path(filename).name,
                    "line_start": line_start,
                    "line_end": line_start + piece.count("\n"),
                    "imports": [],
                }
            )
        start += _CHUNK - _OVERLAP

    if not out and code.strip():
        out.append(
            {
                "code": code.strip()[:_CHUNK],
                "chunk_type": "file",
                "symbol": Path(filename).name,
                "line_start": 1,
                "line_end": code.count("\n") + 1,
                "imports": [],
            }
        )
    return out
