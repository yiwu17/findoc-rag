from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from findoc_rag.agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    CaseBoardStore,
    EvidenceReference,
    TaskLeaseConflictError,
)
from findoc_rag.agent_orchestration import AgentCollaborationCoordinator

INDEX_ID = "index-v1"
DIGEST = "b" * 64


def evidence(chunk_id: str) -> EvidenceReference:
    return EvidenceReference(
        index_id=INDEX_ID,
        chunk_id=chunk_id,
        content_sha256=DIGEST,
        page_start=12,
        page_end=12,
    )


def proposal() -> BuilderClaimProposal:
    return BuilderClaimProposal(
        claim_id="claim-revenue",
        requirement_id="r1",
        index_id=INDEX_ID,
        claim="2024年营业收入为100亿元",
        evidence=[evidence("builder-chunk")],
        confidence="high",
    )


def challenge() -> BlindAuditResult:
    return BlindAuditResult(
        claim_id="claim-revenue",
        requirement_id="r1",
        index_id=INDEX_ID,
        decision="challenge",
        independent_claim="2024年营业收入为110亿元",
        evidence=[evidence("auditor-chunk")],
        reason_code="better_source",
    )


def test_concurrent_workers_lease_each_task_once(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    store.enqueue_task(
        tenant_id="tenant-a",
        case_id="case-1",
        index_id=INDEX_ID,
        task_type="audit_claim",
        actor_role="claim_auditor",
        requirement_id="r1",
        idempotency_key="audit-once",
        payload={"proposal_event_id": "a" * 32},
    )

    def claim(worker: int) -> str | None:
        task = store.claim_task(
            tenant_id="tenant-a",
            actor_role="claim_auditor",
            worker_id=f"worker-{worker}",
        )
        return task.task_id if task is not None else None

    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(claim, range(32)))

    assert len([result for result in results if result is not None]) == 1


def test_expired_lease_is_reclaimed_and_old_owner_cannot_ack(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    queued = store.enqueue_task(
        tenant_id="tenant-a",
        case_id="case-1",
        index_id=INDEX_ID,
        task_type="audit_claim",
        actor_role="claim_auditor",
        requirement_id="r1",
        idempotency_key="audit-reclaim",
        payload={"proposal_event_id": "a" * 32},
    )
    first = store.claim_task(
        tenant_id="tenant-a",
        actor_role="claim_auditor",
        worker_id="worker-old",
        lease_seconds=0.02,
    )
    assert first is not None and first.task_id == queued.task_id
    time.sleep(0.04)

    reclaimed = store.claim_task(
        tenant_id="tenant-a",
        actor_role="claim_auditor",
        worker_id="worker-new",
    )
    assert reclaimed is not None and reclaimed.task_id == queued.task_id
    assert reclaimed.attempts == 2
    with pytest.raises(TaskLeaseConflictError):
        store.complete_task(
            tenant_id="tenant-a",
            task_id=queued.task_id,
            worker_id="worker-old",
        )
    completed = store.complete_task(
        tenant_id="tenant-a",
        task_id=queued.task_id,
        worker_id="worker-new",
    )
    assert completed.status == "completed"


def test_two_agent_flow_uses_pointer_only_tasks_and_commits_correction(
    tmp_path: Path,
) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    coordinator = AgentCollaborationCoordinator(store)
    coordinator.submit_builder_proposal(
        tenant_id="tenant-a",
        case_id="case-1",
        proposal=proposal(),
        idempotency_key="proposal-1",
    )

    audit_task = store.claim_task(
        tenant_id="tenant-a",
        actor_role="claim_auditor",
        worker_id="auditor-1",
    )
    assert audit_task is not None
    coordinator.submit_audit_result(
        task=audit_task,
        worker_id="auditor-1",
        audit=challenge(),
    )

    response_task = store.claim_task(
        tenant_id="tenant-a",
        actor_role="evidence_builder",
        worker_id="builder-1",
    )
    assert response_task is not None
    coordinator.submit_builder_response(
        task=response_task,
        worker_id="builder-1",
        response=BuilderDisputeResponse(
            claim_id="claim-revenue",
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="accept_correction",
        ),
    )

    resolution_task = store.claim_task(
        tenant_id="tenant-a",
        actor_role="resolver",
        worker_id="resolver-1",
    )
    assert resolution_task is not None
    resolution = coordinator.resolve_task(
        task=resolution_task,
        worker_id="resolver-1",
    )

    assert resolution.status == "corrected_by_auditor"
    assert resolution.final_claim == "2024年营业收入为110亿元"
    assert [event.sequence for event in store.events("tenant-a", "case-1")] == [
        1,
        2,
        3,
        4,
    ]
    tasks = store.tasks("tenant-a", "case-1")
    assert [task.task_type for task in tasks] == [
        "audit_claim",
        "respond_to_dispute",
        "resolve_claim",
    ]
    assert all(task.status == "completed" for task in tasks)
    assert all(
        set(task.payload).issubset(
            {"proposal_event_id", "audit_event_id", "response_event_id"}
        )
        for task in tasks
    )


def test_reconciler_recovers_event_to_task_crash_gap(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    store.append_event(
        tenant_id="tenant-a",
        case_id="case-1",
        expected_version=0,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key="proposal-before-crash",
        payload=proposal().model_dump(mode="json"),
    )

    restarted = AgentCollaborationCoordinator(CaseBoardStore(store.database))
    first = restarted.reconcile_case("tenant-a", "case-1")
    duplicate = restarted.reconcile_case("tenant-a", "case-1")

    assert len(first) == 1
    assert len(duplicate) == 1
    assert first[0].task_id == duplicate[0].task_id
    assert len(store.tasks("tenant-a", "case-1")) == 1


def test_tenant_and_role_boundaries_prevent_cross_claims(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    store.enqueue_task(
        tenant_id="tenant-a",
        case_id="case-1",
        index_id=INDEX_ID,
        task_type="audit_claim",
        actor_role="claim_auditor",
        requirement_id="r1",
        idempotency_key="tenant-bound",
        payload={"proposal_event_id": "a" * 32},
    )

    assert (
        store.claim_task(
            tenant_id="tenant-b",
            actor_role="claim_auditor",
            worker_id="wrong-tenant",
        )
        is None
    )
    assert (
        store.claim_task(
            tenant_id="tenant-a",
            actor_role="evidence_builder",
            worker_id="wrong-role",
        )
        is None
    )
