"""Incident and Event data models for the Causal Incident Engine."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"


class EventIn(BaseModel):
    """Schema for generic HTTP event ingestion."""
    type: str                         # e.g. "job.done", "gpu.spike", "auth.failure"
    source: str                       # "orchestrator", "wazuh", "prometheus", "nats"
    component: str                    # "ai-orchestrator", "ai-comfyui", "nats"
    payload: dict[str, Any] = {}
    severity: Severity = Severity.LOW
    timestamp: float | None = None    # unix epoch; defaults to now()


class WazuhWebhook(BaseModel):
    """Wazuh alert webhook payload (standard Wazuh webhook format)."""
    rule: dict[str, Any] = {}
    agent: dict[str, Any] = {}
    timestamp: str = ""
    data: dict[str, Any] = {}
    full_log: str = ""
    id: str = ""


class PrometheusWebhook(BaseModel):
    """Alertmanager webhook payload."""
    receiver: str = ""
    status: str = "firing"
    alerts: list[dict[str, Any]] = Field(default_factory=list)
