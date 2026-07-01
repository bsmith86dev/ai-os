"""Graph core operations: upsert nodes/edges, traverse neighbors, multi-hop expand.

All functions open and close their own connection — the volume of writes
here is low (a handful per ingested memory) so connection churn is a
non-issue and keeps each call self-contained / crash-safe.
"""
from __future__ import annotations

import re
from typing import Any

from db import connect, now


def slugify(text: str) -> str:
    """Stable node id from entity text: lowercase, alnum + dashes.

    Re-ingesting "GPU leasing" and "gpu  leasing" collapse to the same
    node so the graph reinforces concepts instead of fragmenting them.
    """
    s = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return s or "unknown"


def add_node(text: str, node_type: str = "concept", importance: float = 0.5,
             node_id: str | None = None) -> str:
    """Insert or reinforce a node. Returns the node id."""
    nid = node_id or slugify(text)
    ts = now()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO nodes (id, type, text, importance, mentions, created_at, updated_at)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                mentions   = mentions + 1,
                importance = MIN(1.0, importance + 0.05),
                text       = excluded.text,
                updated_at = excluded.updated_at
            """,
            (nid, node_type, text, importance, ts, ts),
        )
    return nid


def add_edge(from_id: str, relation: str, to_id: str) -> None:
    """Insert or reinforce a directed, typed edge."""
    ts = now()
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO edges (from_id, relation, to_id, weight, created_at, updated_at)
            VALUES (?, ?, ?, 1.0, ?, ?)
            ON CONFLICT(from_id, relation, to_id) DO UPDATE SET
                weight     = weight + 0.5,
                updated_at = excluded.updated_at
            """,
            (from_id, relation, to_id, ts, ts),
        )


def get_node(node_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return dict(row) if row else None


def get_neighbors(node_id: str) -> list[dict[str, Any]]:
    """Outgoing and incoming edges for a node, joined with the far node."""
    out: list[dict[str, Any]] = []
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT e.relation, e.weight, e.to_id AS other, 'out' AS direction,
                   n.text AS other_text, n.type AS other_type, n.importance, n.updated_at
            FROM edges e LEFT JOIN nodes n ON n.id = e.to_id
            WHERE e.from_id = ?
            UNION ALL
            SELECT e.relation, e.weight, e.from_id AS other, 'in' AS direction,
                   n.text AS other_text, n.type AS other_type, n.importance, n.updated_at
            FROM edges e LEFT JOIN nodes n ON n.id = e.from_id
            WHERE e.to_id = ?
            ORDER BY weight DESC
            """,
            (node_id, node_id),
        ).fetchall()
        for r in rows:
            out.append(dict(r))
    return out


def expand(seed_ids: list[str], hops: int = 1, limit: int = 50) -> list[dict[str, Any]]:
    """Breadth-first multi-hop expansion from seed nodes.

    Returns unique nodes reached (excluding the seeds themselves), each
    annotated with the hop distance at which it was first discovered —
    closer nodes are more relevant, which the fusion reranker uses.
    """
    seen: dict[str, int] = {sid: 0 for sid in seed_ids}
    frontier = list(seed_ids)
    for depth in range(1, hops + 1):
        next_frontier: list[str] = []
        for nid in frontier:
            for nb in get_neighbors(nid):
                other = nb["other"]
                if other and other not in seen:
                    seen[other] = depth
                    next_frontier.append(other)
                    if len(seen) >= limit + len(seed_ids):
                        break
        frontier = next_frontier
        if not frontier:
            break

    results: list[dict[str, Any]] = []
    for nid, depth in seen.items():
        if depth == 0:
            continue  # skip seeds
        node = get_node(nid)
        if node:
            node["hop"] = depth
            results.append(node)
    return results[:limit]


def search_nodes(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Cheap lexical seed lookup: match nodes whose text/id contains the query
    or any of its word tokens. Used by fusion to bridge vector hits → graph."""
    tokens = [t for t in re.split(r"\s+", query.strip().lower()) if len(t) > 2]
    if not tokens:
        return []
    clauses = " OR ".join(["LOWER(text) LIKE ? OR id LIKE ?"] * len(tokens))
    params: list[str] = []
    for t in tokens:
        params.extend([f"%{t}%", f"%{t}%"])
    with connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM nodes WHERE {clauses} ORDER BY importance DESC, mentions DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def stats() -> dict[str, int]:
    with connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        e = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    return {"nodes": n, "edges": e}
