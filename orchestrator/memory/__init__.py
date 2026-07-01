"""Memory subsystem for the orchestrator.

Three layers, each separately useful:

  - qdrant_init.init_qdrant()  bootstraps the legacy 'long_term_memory'
                                collection. Kept for back-compat with
                                existing callers.

  - episodic                    SQLite store of every chat turn / agent
                                run. Schema: turns(id, ts, kind, actor,
                                model, input_text, output_text,
                                latency_ms, meta_json).

  - events                      Append-only JSONL log for orchestrator
                                lifecycle events (startup, errors,
                                permission denials).

`from memory import init_qdrant` still works because we re-export it
here. Existing main.py imports do not need to change.
"""
from .episodic import recent_turns, record_turn
from .events import log_event, tail_events
from .fusion import run_fusion, write_memory
from .qdrant_init import init_qdrant

__all__ = [
    "init_qdrant",
    "record_turn",
    "recent_turns",
    "log_event",
    "tail_events",
    "run_fusion",
    "write_memory",
]
