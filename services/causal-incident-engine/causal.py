"""Causal chain builder and root-cause inference.

Builds a human-readable causal chain from a chronological list of events by
applying a rule table of known cause→effect pairs in this stack. Unknown
transitions fall back to temporal adjacency ("followed by").

Root cause = the earliest "initiating" event: user-triggered (job.queued),
external (auth.failure, security.*), or infrastructure anomaly.
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Causal rules specific to this stack
# Tuples of (from_type, to_type, relation_label)
# ---------------------------------------------------------------------------
_RULES: list[tuple[str, str, str]] = [
    # Job lifecycle
    ("job.queued",   "gpu.acquired",  "triggers"),
    ("gpu.acquired", "job.running",   "enables"),
    ("job.running",  "job.done",      "completes_as"),
    ("job.running",  "job.error",     "fails_as"),
    ("job.running",  "gpu.spike",     "causes"),
    ("job.done",     "gpu.released",  "releases"),
    ("job.error",    "gpu.released",  "releases"),
    # GPU resource
    ("gpu.spike",    "gpu.error",     "escalates_to"),
    ("gpu.error",    "job.error",     "propagates_to"),
    ("gpu.evicted",  "gpu.acquired",  "followed_by"),
    # Security
    ("auth.failure", "auth.failure",  "repeated"),
    ("auth.failure", "security.brute_force", "escalates_to"),
    ("auth.failure", "security.intrusion",   "escalates_to"),
    # Resource → service
    ("resource.anomaly", "service.error",  "causes"),
    ("resource.oom",     "service.crash",  "causes"),
    ("service.error",    "service.crash",  "escalates_to"),
]

# Event types that represent the start of a new causal chain — the root.
_ROOT_TYPES = {
    "job.queued",
    "auth.failure",
    "security.intrusion",
    "security.brute_force",
    "resource.anomaly",
    "resource.oom",
    "gpu.spike",
    "service.start",
}


def _find_relation(from_type: str, to_type: str) -> str:
    for rule_from, rule_to, relation in _RULES:
        if rule_from == from_type and rule_to == to_type:
            return relation
    return "followed_by"


def build_causal_chain(events: list[dict[str, Any]]) -> list[str]:
    """Return a human-readable ordered list of causal steps.

    Each step describes the event and, after the first, how it relates to the
    previous step. The chain reads as a narrative of what happened.
    """
    if not events:
        return []

    sorted_evs = sorted(events, key=lambda e: e.get("ts", 0))
    chain: list[str] = []

    for i, ev in enumerate(sorted_evs):
        label = f"{ev.get('source', '?')}:{ev.get('component', '?')} → {ev.get('type', '?')}"
        if i > 0:
            prev = sorted_evs[i - 1]
            relation = _find_relation(prev.get("type", ""), ev.get("type", ""))
            label += f"  [{relation} {prev.get('type', '?')}]"
        chain.append(label)

    return chain


def infer_root_cause(events: list[dict[str, Any]]) -> str | None:
    """Find the initiating event — the earliest event whose type is a known root."""
    if not events:
        return None

    sorted_evs = sorted(events, key=lambda e: e.get("ts", 0))

    for ev in sorted_evs:
        if ev.get("type") in _ROOT_TYPES:
            payload = ev.get("payload", {})
            detail = ""
            if "description" in payload:
                detail = f": {payload['description'][:120]}"
            elif "prompt" in payload:
                detail = f": {str(payload['prompt'])[:80]}"
            return (
                f"{ev.get('type')} on {ev.get('component')} "
                f"(via {ev.get('source')}){detail}"
            )

    # Fallback: first event in the chain
    ev = sorted_evs[0]
    return f"{ev.get('type')} on {ev.get('component')} (via {ev.get('source')})"


def affected_systems(events: list[dict[str, Any]]) -> list[str]:
    """Unique components touched, in order of first appearance."""
    seen: dict[str, None] = {}
    for ev in sorted(events, key=lambda e: e.get("ts", 0)):
        comp = ev.get("component", "")
        if comp:
            seen[comp] = None
    return list(seen.keys())
