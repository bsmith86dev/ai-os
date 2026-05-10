"""Append-only JSONL event log.

Lower-frequency than turns: orchestrator startup/shutdown, permission
denials, model errors, anything you'd want in a `tail -f` view.

One JSON object per line. Never raises.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

EVENTS_PATH = Path(os.getenv("MEMORY_EVENTS_PATH", "/memory/events.jsonl"))


def log_event(event: str, **fields: Any) -> None:
    """Append a JSON line for `event`. Extra fields are merged in."""
    try:
        EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "event": event,
        }
        record.update(fields)
        with EVENTS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    except Exception:
        pass


def tail_events(limit: int = 100) -> list[dict[str, Any]]:
    """Return the last N parsed events. Reads the whole file — fine for
    typical sizes (KB-MB), not a hot-path API."""
    try:
        if not EVENTS_PATH.exists():
            return []
        with EVENTS_PATH.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
    except Exception:
        return []
