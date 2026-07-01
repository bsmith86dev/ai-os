#!/usr/bin/env python3
"""Obsidian vault -> fusion memory sync (Phase 7).

Walks an Obsidian vault (or any folder of markdown/text notes) and pushes
each note through the orchestrator's /v1/memory/ingest endpoint, which
dual-writes to vector (rag-worker) + graph (graph-memory) memory. This makes
the vault your human-editable "source of truth" while the AI gets a queryable
index of it.

Usage:
  ./scripts/obsidian_sync.py --vault /path/to/Vault
  ./scripts/obsidian_sync.py --vault ~/notes --orch http://127.0.0.1:8001 --dry-run

Notes:
  - Only files newer than the last sync are sent, tracked in a small state
    file (.obsidian_sync_state.json) inside the vault, so re-running is cheap.
    Use --full to ignore the state file and re-ingest everything.
  - Each note is chunked by the rag-worker on the vector side; the graph side
    extracts entities from the whole note (truncated to the model's window).
  - This is an operational script (lives in scripts/), not a service. It does
    NOT watch the vault; schedule it (cron / `make`) if you want continuous sync.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

STATE_FILENAME = ".obsidian_sync_state.json"
TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


def load_state(vault: Path) -> dict:
    p = vault / STATE_FILENAME
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(vault: Path, state: dict) -> None:
    (vault / STATE_FILENAME).write_text(
        json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
    )


def iter_notes(vault: Path):
    for p in sorted(vault.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES:
            # Skip Obsidian's own config/plugin dir.
            if ".obsidian" in p.parts:
                continue
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync an Obsidian vault into fusion memory")
    ap.add_argument("--vault", required=True, help="Path to the Obsidian vault / notes folder")
    ap.add_argument("--orch", default="http://127.0.0.1:8001", help="Orchestrator base URL")
    ap.add_argument("--full", action="store_true", help="Ignore sync state; re-ingest all notes")
    ap.add_argument("--dry-run", action="store_true", help="List what would be sent, send nothing")
    ap.add_argument("--min-chars", type=int, default=20, help="Skip notes shorter than this")
    args = ap.parse_args()

    vault = Path(args.vault).expanduser().resolve()
    if not vault.is_dir():
        print(f"error: vault not found: {vault}", file=sys.stderr)
        return 2

    state = {} if args.full else load_state(vault)
    endpoint = f"{args.orch.rstrip('/')}/v1/memory/ingest"

    sent = skipped = failed = 0
    for note in iter_notes(vault):
        rel = str(note.relative_to(vault))
        mtime = note.stat().st_mtime
        if not args.full and state.get(rel, 0) >= mtime:
            skipped += 1
            continue

        text = note.read_text(encoding="utf-8", errors="ignore").strip()
        if len(text) < args.min_chars:
            skipped += 1
            continue

        if args.dry_run:
            print(f"[dry-run] would sync: {rel} ({len(text)} chars)")
            sent += 1
            continue

        try:
            r = requests.post(
                endpoint,
                json={
                    "text": text,
                    "metadata": {
                        "type": "note",
                        "source_name": f"obsidian:{rel}",
                        "path": rel,
                    },
                },
                timeout=180,
            )
            r.raise_for_status()
            state[rel] = mtime
            sent += 1
            print(f"  ✓ {rel}")
        except Exception as e:
            failed += 1
            print(f"  ✗ {rel}: {e}", file=sys.stderr)

    if not args.dry_run:
        save_state(vault, state)

    print(f"\nDone. sent={sent} skipped={skipped} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
