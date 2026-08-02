"""NATS JetStream bus — job queue, status store, and async publish/fetch."""
import json
import os
from datetime import datetime

import nats
from nats.js.api import RetentionPolicy
from nats.js.errors import KeyWrongLastSequenceError

from .models import Job, JobStatus, JobType


class JobBus:
    """NATS/JetStream integration for job dispatch and state."""

    def __init__(self):
        self.nc = None
        self.js = None
        self.kv = None
        self.nats_url = os.getenv("NATS_URL", "nats://localhost:4222")

    async def connect(self):
        """Connect to NATS, ensure streams and KV buckets exist."""
        self.nc = await nats.connect(self.nats_url, connect_timeout=5)
        self.js = self.nc.jetstream()

        # Create JOBS stream if it doesn't exist.
        # Subjects: jobs.submit (new job enqueues) and jobs.* for internal signaling.
        try:
            await self.js.stream_info("JOBS")
        except nats.js.errors.NotFoundError:
            await self.js.add_stream(
                name="JOBS",
                subjects=["jobs.>"],
                retention=RetentionPolicy.WORK_QUEUE,
            )
        except Exception as e:
            raise RuntimeError(f"Stream creation failed: {e}")

        # Create JOB_STATUS KV bucket for status records.
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.kv = await self.js.key_value("JOB_STATUS")
                break
            except nats.js.errors.NotFoundError:
                if attempt == max_retries - 1:
                    # Last attempt: create the bucket
                    self.kv = await self.js.create_key_value(bucket="JOB_STATUS")
                else:
                    # Retry
                    import asyncio
                    await asyncio.sleep(0.5)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"KV bucket connection failed: {e}")
                import asyncio
                await asyncio.sleep(0.5)

    async def submit(self, job: Job) -> str:
        """Enqueue a job and store its initial status. Returns job_id."""
        try:
            await self.kv.put(job.id, job.model_dump_json().encode())
        except Exception as e:
            raise RuntimeError(f"KV put failed: {e}")
        try:
            # Publish to the stream so the worker picks it up.
            await self.js.publish(f"jobs.submit", job.id.encode())
        except Exception as e:
            raise RuntimeError(f"JetStream publish failed: {e}")
        return job.id

    async def get(self, job_id: str) -> Job | None:
        """Fetch job status from KV. Returns None if not found."""
        try:
            entry = await self.kv.get(job_id)
            return Job.model_validate_json(entry.value.decode())
        except nats.js.errors.NotFoundError:
            return None

    async def put(self, job: Job) -> None:
        """Update job status in KV."""
        job.updated_at = datetime.utcnow()
        await self.kv.put(job.id, job.model_dump_json().encode())

    async def cancel(self, job_id: str) -> Job | None:
        """Request cancellation without overwriting a concurrent update."""
        transitions = {
            JobStatus.QUEUED.value: JobStatus.CANCELLED.value,
            JobStatus.RUNNING.value: JobStatus.CANCEL_REQUESTED.value,
            JobStatus.CANCEL_REQUESTED.value: JobStatus.CANCEL_REQUESTED.value,
            JobStatus.CANCELLED.value: JobStatus.CANCELLED.value,
            JobStatus.DONE.value: JobStatus.DONE.value,
            JobStatus.ERROR.value: JobStatus.ERROR.value,
        }

        for attempt in range(3):
            try:
                entry = await self.kv.get(job_id)
            except nats.js.errors.NotFoundError:
                return None

            job = Job.model_validate_json(entry.value.decode())
            next_status = transitions[job.status]
            if next_status == job.status:
                return job

            job.status = next_status
            job.updated_at = datetime.utcnow()
            try:
                await self.kv.update(
                    job.id,
                    job.model_dump_json().encode(),
                    last=entry.revision,
                )
            except KeyWrongLastSequenceError:
                if attempt == 2:
                    raise
                continue
            return job

        raise RuntimeError("unreachable cancellation retry state")

    async def close(self):
        """Disconnect from NATS."""
        if self.nc:
            await self.nc.close()
