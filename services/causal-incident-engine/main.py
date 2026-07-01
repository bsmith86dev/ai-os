"""Causal Incident Engine — Phase 8 of ai-os.

Turns raw events (job completions, GPU anomalies, Wazuh security alerts,
Prometheus resource alerts) into structured incidents with causal chains,
root causes, memory enrichment, and LLM explanations.

Event ingestion (all HTTP, all best-effort):
  POST /event              generic event from orchestrator / any service
  POST /events/wazuh       Wazuh webhook (standard Wazuh format)
  POST /events/prometheus  Alertmanager webhook

Incident API:
  GET  /incidents          list incidents (optionally filter ?status=open|closed)
  GET  /incidents/{id}     full incident record with events + analysis
  POST /incidents/{id}/explain   trigger (or re-trigger) LLM explanation

  GET  /health             liveness
  GET  /stats              incident + event counts

Incident lifecycle:
  Events arrive → classified → assigned to an open incident (same
  category+component within 30 min) or a new one → causal chain rebuilt.
  Background sweeper (every 5 min): incidents with no new events for 15 min
  are closed → enriched with memory refs → explanation generated → written
  back to fusion memory so future agents can recall past incidents.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query

import causal
import classifier as cl
import enricher
import explainer
import store
from models import EventIn, PrometheusWebhook, WazuhWebhook

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="AI-OS Causal Incident Engine", version="1.0.0")

# How long (seconds) an incident can be quiet before it's closed.
_STALE_AFTER = int(__import__("os").getenv("CIE_STALE_AFTER", "900"))   # 15 min
# How often the sweeper runs.
_SWEEP_INTERVAL = int(__import__("os").getenv("CIE_SWEEP_INTERVAL", "300"))  # 5 min


# ---------------------------------------------------------------------------
# Core ingestion pipeline
# ---------------------------------------------------------------------------

def _ingest(
    event_type: str,
    source: str,
    component: str,
    severity: str,
    payload: dict[str, Any],
    timestamp: float | None,
) -> dict[str, Any]:
    """Classify an event, assign/create an incident, rebuild analysis."""
    ts = timestamp or time.time()
    category, effective_sev = cl.classify(event_type, severity)

    # Find or create an open incident for this category+component.
    open_since = ts - store._OPEN_WINDOW
    incident = store.find_open_incident(category, component, since=open_since)

    if incident:
        iid = incident["id"]
        store.touch_incident(iid, effective_sev, ts)
        log.info("event %s → existing incident %s", event_type, iid)
    else:
        iid = store.create_incident(category, component, effective_sev, ts)
        log.info("event %s → new incident %s", event_type, iid)

    eid = store.add_event(iid, event_type, source, component, effective_sev, payload, ts)

    # Rebuild causal chain and root cause from all events in this incident.
    events = store.get_events_for_incident(iid)
    chain = causal.build_causal_chain(events)
    root = causal.infer_root_cause(events)
    systems = causal.affected_systems(events)
    store.update_incident_analysis(iid, chain, systems, root)

    return {
        "incident_id": iid,
        "event_id": eid,
        "category": category,
        "severity": effective_sev,
        "is_new_incident": incident is None,
    }


# ---------------------------------------------------------------------------
# Background sweeper
# ---------------------------------------------------------------------------

def _sweep() -> None:
    """Close stale incidents and enrich+explain+memorize them."""
    cutoff = time.time() - _STALE_AFTER
    stale_ids = store.stale_open_incidents(older_than=cutoff)

    for iid in stale_ids:
        try:
            incident = store.get_incident(iid)
            if not incident:
                continue

            # Enrich with memory refs.
            refs = enricher.enrich(incident)
            if refs:
                store.update_incident_analysis(
                    iid,
                    incident.get("causal_chain", []),
                    incident.get("affected_systems", []),
                    incident.get("root_cause"),
                    memory_refs=refs,
                )
                incident["memory_refs"] = refs

            # Generate LLM explanation.
            explanation = explainer.explain(incident)
            store.update_incident_analysis(
                iid,
                incident.get("causal_chain", []),
                incident.get("affected_systems", []),
                incident.get("root_cause"),
                memory_refs=incident.get("memory_refs", []),
                explanation=explanation,
            )
            incident["explanation"] = explanation

            # Close the incident.
            store.close_incident(iid, time.time())
            log.info("closed incident %s (%s / %s)", iid, incident["category"], incident["severity"])

            # Write to fusion memory so future agents can recall this incident.
            enricher.write_incident_memory(incident)

        except Exception as e:
            log.error("sweeper error on incident %s: %s", iid, e)


def _sweeper_loop() -> None:
    while True:
        time.sleep(_SWEEP_INTERVAL)
        try:
            _sweep()
        except Exception as e:
            log.error("sweeper loop error: %s", e)


@app.on_event("startup")
def _startup() -> None:
    store.init_db()
    t = threading.Thread(target=_sweeper_loop, daemon=True)
    t.start()
    log.info("CIE started. Sweeper interval=%ds, stale_after=%ds", _SWEEP_INTERVAL, _STALE_AFTER)


# ---------------------------------------------------------------------------
# HTTP endpoints — event ingestion
# ---------------------------------------------------------------------------

@app.post("/event")
def ingest_event(ev: EventIn):
    """Generic event ingestion from the orchestrator or any internal service."""
    return _ingest(
        event_type=ev.type,
        source=ev.source,
        component=ev.component,
        severity=ev.severity.value,
        payload=ev.payload,
        timestamp=ev.timestamp,
    )


@app.post("/events/wazuh")
def ingest_wazuh(raw: WazuhWebhook):
    """Wazuh webhook receiver. Configure in Wazuh as a custom integration."""
    normalized = cl.normalize_wazuh(raw.model_dump())
    return _ingest(**normalized)


@app.post("/events/prometheus")
def ingest_prometheus(body: PrometheusWebhook):
    """Alertmanager webhook receiver. Point your Alertmanager webhook here."""
    results = []
    for alert in body.alerts:
        # Skip resolved alerts — they're not incidents.
        if alert.get("status") == "resolved":
            continue
        normalized = cl.normalize_prometheus_alert(alert, body.receiver)
        results.append(_ingest(**normalized))
    return {"ingested": len(results), "results": results}


# ---------------------------------------------------------------------------
# HTTP endpoints — incident API
# ---------------------------------------------------------------------------

@app.get("/incidents")
def list_incidents(
    status: str | None = Query(default=None, pattern="^(open|closed)$"),
    limit: int = Query(default=50, le=200),
):
    return store.list_incidents(status=status, limit=limit)


@app.get("/incidents/{incident_id}")
def get_incident(incident_id: str):
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(404, f"incident not found: {incident_id}")
    events = store.get_events_for_incident(incident_id)
    return {**incident, "events": events}


@app.post("/incidents/{incident_id}/explain")
def trigger_explain(incident_id: str):
    """(Re-)generate an LLM explanation for this incident and save it."""
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(404, f"incident not found: {incident_id}")

    # Enrich if not already done.
    if not incident.get("memory_refs"):
        refs = enricher.enrich(incident)
        incident["memory_refs"] = refs
        store.update_incident_analysis(
            incident_id,
            incident.get("causal_chain", []),
            incident.get("affected_systems", []),
            incident.get("root_cause"),
            memory_refs=refs,
        )

    explanation = explainer.explain(incident)
    store.update_incident_analysis(
        incident_id,
        incident.get("causal_chain", []),
        incident.get("affected_systems", []),
        incident.get("root_cause"),
        memory_refs=incident.get("memory_refs", []),
        explanation=explanation,
    )
    return {"incident_id": incident_id, "explanation": explanation}


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"ok": True, **store.stats()}


@app.get("/stats")
def stats():
    return store.stats()
