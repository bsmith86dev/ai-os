"""Job models and enums for the async job system."""
from enum import Enum
from datetime import datetime
from pydantic import BaseModel


class JobType(str, Enum):
    IMAGE = "image"
    VIDEO = "video"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    DONE = "done"
    ERROR = "error"


class Job(BaseModel):
    """A job in the queue. Stored in NATS KV bucket JOB_STATUS."""
    id: str  # uuid4
    type: JobType
    status: JobStatus
    params: dict  # e.g., {prompt, workflow, seed} for image
    result: dict | None = None  # {view_urls, files, ...} on success
    error: str | None = None  # error message on failure
    created_at: datetime
    updated_at: datetime
    lease_id: str | None = None  # leased GPU lane holder id
    fencing_token: int | None = None  # monotonic fencing token from orchestrator

    class Config:
        use_enum_values = True
