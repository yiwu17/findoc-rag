"""Persistent upload/ingestion jobs for Agent-controlled corpus mutation."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from findoc_rag.io import write_text_lf

UploadStatus = Literal[
    "uploaded",
    "queued",
    "validating",
    "ingesting",
    "indexing",
    "ready",
    "failed",
    "cancelled",
]


class UploadJob(BaseModel):
    job_id: str
    filename: str
    status: UploadStatus
    bytes_written: int = Field(default=0, ge=0)
    message: str = ""
    document_key: str | None = None
    document_version_id: str | None = None
    index_id: str | None = None
    created_at: datetime
    updated_at: datetime
    error_code: str | None = None
    tenant_id: str = Field(default="local", pattern=r"^[A-Za-z0-9._-]{1,64}$")
    attempt_count: int = Field(default=0, ge=0)
    cancel_requested: bool = False


class StartUploadProcessingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    document_key: str = Field(min_length=1, max_length=200)
    metadata: dict | None = None


class UploadJobStore:
    """File-backed store so process restarts do not erase Agent job state."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()

    def job_directory(self, job_id: str) -> Path:
        if not job_id.isalnum():
            raise ValueError("Invalid upload job ID")
        directory = (self.root / job_id).resolve()
        if not directory.is_relative_to(self.root):
            raise ValueError("Upload job path escapes its root")
        return directory

    def create(
        self,
        *,
        job_id: str,
        filename: str,
        bytes_written: int,
        tenant_id: str = "local",
    ) -> UploadJob:
        now = datetime.now(UTC)
        job = UploadJob(
            job_id=job_id,
            filename=filename,
            status="uploaded",
            bytes_written=bytes_written,
            message="Upload received; processing requires an explicit start request",
            created_at=now,
            updated_at=now,
            tenant_id=tenant_id,
        )
        self.write(job)
        return job

    def get(self, job_id: str, *, tenant_id: str | None = None) -> UploadJob | None:
        with self._lock:
            path = self.job_directory(job_id) / "job.json"
            if not path.is_file():
                return None
            job = UploadJob.model_validate_json(path.read_text(encoding="utf-8"))
            if tenant_id is not None and job.tenant_id != tenant_id:
                return None
            return job

    def claim(
        self,
        job_id: str,
        request: StartUploadProcessingRequest,
        *,
        tenant_id: str | None = None,
    ) -> UploadJob | None:
        """Atomically enqueue an uploaded job and persist its request."""
        with self._lock:
            job = self.get(job_id, tenant_id=tenant_id)
            if job is None:
                return None
            if job.status != "uploaded":
                raise RuntimeError(job.status)
            updated = job.model_copy(
                update={
                    "status": "queued",
                    "document_key": request.document_key,
                    "message": "Queued for durable background processing",
                    "updated_at": datetime.now(UTC),
                }
            )
            self.write_request(updated, request)
            self.write(updated)
            return updated

    def recover_interrupted_jobs(self) -> int:
        """Requeue leased work after restart; completed and cancelled work stays terminal."""
        with self._lock:
            recovered = 0
            for path in self.root.glob("*/job.json"):
                job = UploadJob.model_validate_json(path.read_text(encoding="utf-8"))
                if job.status not in {"validating", "ingesting", "indexing"}:
                    continue
                self.update(
                    job,
                    status="queued",
                    error_code=None,
                    message="Recovered after service restart and returned to the queue",
                )
                recovered += 1
            return recovered

    def fail_interrupted_jobs(self) -> int:
        """Backward-compatible alias; interrupted jobs are now recovered, not discarded."""
        return self.recover_interrupted_jobs()

    def list(self, *, tenant_id: str | None = None) -> list[UploadJob]:
        with self._lock:
            jobs = [
                UploadJob.model_validate_json(path.read_text(encoding="utf-8"))
                for path in self.root.glob("*/job.json")
            ]
            if tenant_id is not None:
                jobs = [job for job in jobs if job.tenant_id == tenant_id]
            return sorted(jobs, key=lambda job: (job.created_at, job.job_id))

    def acquire_next(self) -> UploadJob | None:
        """Lease the oldest queued job to the single local worker."""
        with self._lock:
            queued = [job for job in self.list() if job.status == "queued"]
            if not queued:
                return None
            job = queued[0]
            return self.update(
                job,
                status="validating",
                attempt_count=job.attempt_count + 1,
                cancel_requested=False,
                error_code=None,
                message="Validating PDF and quality gates",
            )

    def cancel(self, job_id: str, *, tenant_id: str | None = None) -> UploadJob | None:
        with self._lock:
            job = self.get(job_id, tenant_id=tenant_id)
            if job is None:
                return None
            if job.status in {"ready", "failed", "cancelled"}:
                raise RuntimeError(job.status)
            if job.status in {"uploaded", "queued"}:
                return self.update(
                    job,
                    status="cancelled",
                    cancel_requested=True,
                    message="Cancelled before processing started",
                )
            return self.update(
                job,
                cancel_requested=True,
                message="Cancellation requested; current bounded stage will finish first",
            )

    def retry(self, job_id: str, *, tenant_id: str | None = None) -> UploadJob | None:
        with self._lock:
            job = self.get(job_id, tenant_id=tenant_id)
            if job is None:
                return None
            if job.status not in {"failed", "cancelled"}:
                raise RuntimeError(job.status)
            if not (self.job_directory(job_id) / "processing-request.json").is_file():
                raise ValueError("Processing request is missing")
            return self.update(
                job,
                status="queued",
                cancel_requested=False,
                error_code=None,
                message="Queued for retry",
            )

    def write(self, job: UploadJob) -> None:
        directory = self.job_directory(job.job_id)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "job.json"
        temporary = directory / "job.json.part"
        with self._lock:
            write_text_lf(temporary, job.model_dump_json(indent=2) + "\n")
            temporary.replace(target)

    def update(self, job: UploadJob, **changes: object) -> UploadJob:
        updated = job.model_copy(
            update={**changes, "updated_at": datetime.now(UTC)}
        )
        self.write(updated)
        return updated

    def source_path(self, job: UploadJob) -> Path:
        path = self.job_directory(job.job_id) / job.filename
        if not path.is_file():
            raise FileNotFoundError(f"Uploaded PDF is missing: {path}")
        return path

    def write_request(
        self, job: UploadJob, request: StartUploadProcessingRequest
    ) -> None:
        with self._lock:
            path = self.job_directory(job.job_id) / "processing-request.json"
            temporary = path.with_suffix(".json.part")
            write_text_lf(
                temporary,
                json.dumps(request.model_dump(mode="json"), ensure_ascii=False, indent=2)
                + "\n",
            )
            temporary.replace(path)

    def read_request(self, job: UploadJob) -> StartUploadProcessingRequest:
        with self._lock:
            path = self.job_directory(job.job_id) / "processing-request.json"
            return StartUploadProcessingRequest.model_validate_json(
                path.read_text(encoding="utf-8")
            )


UploadHandler = Callable[[UploadJob, StartUploadProcessingRequest], None]


class PersistentUploadWorker:
    """One bounded worker over the file-backed queue; restart recovery is deterministic."""

    def __init__(
        self,
        store: UploadJobStore,
        handler: UploadHandler,
        *,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        self.store = store
        self.handler = handler
        self.poll_interval_seconds = poll_interval_seconds
        self._wake = Event()
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="findoc-upload-worker", daemon=True)
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self.store.acquire_next()
            if job is None:
                self._wake.wait(self.poll_interval_seconds)
                self._wake.clear()
                continue
            try:
                self.handler(job, self.store.read_request(job))
            except Exception as exc:  # noqa: BLE001  # pragma: no cover
                current = self.store.get(job.job_id)
                if current is not None and current.status not in {"ready", "cancelled"}:
                    self.store.update(
                        current,
                        status="failed",
                        error_code=type(exc).__name__,
                        message=str(exc),
                    )
