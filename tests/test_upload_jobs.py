from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest

from findoc_rag.upload_jobs import (
    PersistentUploadWorker,
    StartUploadProcessingRequest,
    UploadJob,
    UploadJobStore,
)


def test_claim_is_single_start_and_persists_request(tmp_path: Path) -> None:
    store = UploadJobStore(tmp_path)
    store.create(job_id="abc123", filename="report.pdf", bytes_written=100)
    request = StartUploadProcessingRequest(
        document_key="company:annual:2024", metadata={"report_year": 2024}
    )

    claimed = store.claim("abc123", request)

    assert claimed is not None
    assert claimed.status == "queued"
    assert (tmp_path / "abc123" / "processing-request.json").is_file()
    with pytest.raises(RuntimeError, match="queued"):
        store.claim("abc123", request)


def test_restart_recovers_in_flight_jobs_to_queue(tmp_path: Path) -> None:
    store = UploadJobStore(tmp_path)
    now = datetime.now(UTC)
    store.write(
        UploadJob(
            job_id="abc123",
            filename="report.pdf",
            status="indexing",
            bytes_written=100,
            created_at=now,
            updated_at=now,
        )
    )

    count = store.fail_interrupted_jobs()
    recovered = store.get("abc123")

    assert count == 1
    assert recovered is not None
    assert recovered.status == "queued"
    assert recovered.error_code is None


def test_job_id_cannot_escape_upload_root(tmp_path: Path) -> None:
    store = UploadJobStore(tmp_path)

    with pytest.raises(ValueError, match="Invalid upload job ID"):
        store.get("../outside")


def test_job_ownership_cancel_and_retry_are_persistent(tmp_path: Path) -> None:
    store = UploadJobStore(tmp_path)
    store.create(
        job_id="abc123",
        filename="report.pdf",
        bytes_written=100,
        tenant_id="tenant-a",
    )
    request = StartUploadProcessingRequest(document_key="company:annual:2024")
    queued = store.claim("abc123", request, tenant_id="tenant-a")

    assert queued is not None
    assert store.get("abc123", tenant_id="tenant-b") is None
    cancelled = store.cancel("abc123", tenant_id="tenant-a")
    assert cancelled is not None and cancelled.status == "cancelled"
    retried = store.retry("abc123", tenant_id="tenant-a")
    assert retried is not None and retried.status == "queued"
    leased = store.acquire_next()
    assert leased is not None and leased.status == "validating"
    assert leased.attempt_count == 1


def test_persistent_worker_consumes_queued_job(tmp_path: Path) -> None:
    store = UploadJobStore(tmp_path)
    store.create(job_id="abc123", filename="report.pdf", bytes_written=100)
    store.claim(
        "abc123",
        StartUploadProcessingRequest(document_key="company:annual:2024"),
    )

    handled = []
    completed_event = Event()

    def handle(job, request) -> None:
        handled.append((job.job_id, request.document_key))
        store.update(job, status="ready", message="done")
        completed_event.set()

    worker = PersistentUploadWorker(store, handle, poll_interval_seconds=0.01)
    worker.start()
    assert completed_event.wait(1.0)
    worker.stop()

    assert handled == [("abc123", "company:annual:2024")]
    completed = store.get("abc123")
    assert completed is not None and completed.status == "ready"
