"""Event classification: raw event type → (category, severity, component).

Also handles Wazuh and Prometheus format normalization into the canonical
EventIn shape before the main pipeline sees them.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Type → (category, default_severity) mapping
# ---------------------------------------------------------------------------
_TYPE_TABLE: dict[str, tuple[str, str]] = {
    # Job lifecycle
    "job.queued":   ("job_execution", "low"),
    "job.running":  ("job_execution", "low"),
    "job.done":     ("job_execution", "low"),
    "job.error":    ("job_execution", "medium"),
    # GPU resource
    "gpu.acquired": ("gpu_resource", "low"),
    "gpu.released": ("gpu_resource", "low"),
    "gpu.spike":    ("gpu_resource", "medium"),
    "gpu.error":    ("gpu_resource", "high"),
    "gpu.evicted":  ("gpu_resource", "medium"),
    # Auth / security
    "auth.failure":           ("security", "high"),
    "auth.success":           ("security", "low"),
    "security.intrusion":     ("security", "critical"),
    "security.brute_force":   ("security", "critical"),
    "security.anomaly":       ("security", "high"),
    # Resource / infra
    "resource.anomaly":  ("resource_anomaly", "medium"),
    "resource.oom":      ("resource_anomaly", "high"),
    # Service health
    "service.start":  ("service_health", "low"),
    "service.stop":   ("service_health", "medium"),
    "service.error":  ("service_health", "high"),
    "service.crash":  ("service_health", "critical"),
    # Memory
    "memory.write":   ("memory_ops", "low"),
    "memory.error":   ("memory_ops", "medium"),
}

_SEV_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}

# ---------------------------------------------------------------------------
# Wazuh level → severity
# ---------------------------------------------------------------------------
def _wazuh_level_to_severity(level: int) -> str:
    if level >= 13:
        return "critical"
    if level >= 9:
        return "high"
    if level >= 5:
        return "medium"
    return "low"


# Wazuh rule group keywords → event type
_WAZUH_GROUP_MAP = [
    ("authentication_failure", "auth.failure"),
    ("authentication_failed",  "auth.failure"),
    ("brute_force",            "security.brute_force"),
    ("intrusion_detection",    "security.intrusion"),
    ("authentication_success", "auth.success"),
    ("sshd",                   "auth.failure"),  # most sshd rules are failures
]

def normalize_wazuh(raw: dict[str, Any]) -> dict[str, Any]:
    rule = raw.get("rule", {})
    agent = raw.get("agent", {})
    level = int(rule.get("level", 0))
    groups: list[str] = rule.get("groups", [])

    event_type = "security.anomaly"
    for keyword, mapped in _WAZUH_GROUP_MAP:
        if any(keyword in g for g in groups):
            event_type = mapped
            break
    # auth.success shouldn't override more severe match
    if event_type == "auth.success" and level >= 5:
        event_type = "security.anomaly"

    ts_raw = raw.get("timestamp", "")
    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        ts = time.time()

    return {
        "type": event_type,
        "source": "wazuh",
        "component": agent.get("name", "unknown"),
        "severity": _wazuh_level_to_severity(level),
        "timestamp": ts,
        "payload": {
            "rule_id": rule.get("id"),
            "rule_level": level,
            "description": rule.get("description", ""),
            "agent_ip": agent.get("ip"),
            "groups": groups,
            "wazuh_id": raw.get("id"),
        },
    }


# ---------------------------------------------------------------------------
# Prometheus Alertmanager
# ---------------------------------------------------------------------------
def _alertname_to_type(alertname: str) -> str:
    name = alertname.lower()
    if any(k in name for k in ("cpu", "memory", "disk", "load")):
        return "resource.anomaly"
    if any(k in name for k in ("down", "unreachable", "unavailable")):
        return "service.error"
    if any(k in name for k in ("oom", "killed")):
        return "resource.oom"
    return "resource.anomaly"

def normalize_prometheus_alert(alert: dict[str, Any], receiver: str) -> dict[str, Any]:
    labels = alert.get("labels", {})
    annotations = alert.get("annotations", {})
    alertname = labels.get("alertname", "unknown")
    instance = labels.get("instance", labels.get("job", "prometheus"))
    component = re.sub(r":\d+$", "", instance)  # strip port

    ts_raw = alert.get("startsAt", "")
    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        ts = time.time()

    severity = labels.get("severity", "medium")
    if severity not in _SEV_RANK:
        severity = "medium"

    return {
        "type": _alertname_to_type(alertname),
        "source": "prometheus",
        "component": component,
        "severity": severity,
        "timestamp": ts,
        "payload": {
            "alertname": alertname,
            "instance": instance,
            "summary": annotations.get("summary", ""),
            "description": annotations.get("description", ""),
            "labels": labels,
            "status": alert.get("status", "firing"),
        },
    }


# ---------------------------------------------------------------------------
# Main classification
# ---------------------------------------------------------------------------
def classify(event_type: str, severity_hint: str | None = None) -> tuple[str, str]:
    """Return (category, effective_severity)."""
    category, default_sev = _TYPE_TABLE.get(event_type, ("generic", "low"))
    # Let the caller escalate but not downgrade the default severity.
    if severity_hint and _SEV_RANK.get(severity_hint, 0) > _SEV_RANK.get(default_sev, 0):
        return category, severity_hint
    return category, default_sev
