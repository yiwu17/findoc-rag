from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from findoc_rag.agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    CaseBoardStore,
    ClaimResolution,
    CollaborationError,
    EvidenceReference,
    IdempotencyConflictError,
    IndexIdentityMismatchError,
    PendingDisputeError,
    StaleCaseVersionError,
    resolve_claim,
)

INDEX_ID = "index-v1"
DIGEST = "a" * 64


def evidence(chunk_id: str, *, index_id: str = INDEX_ID) -> EvidenceReference:
    return EvidenceReference(
        index_id=index_id,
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
        subject="测试公司",
        fact_period="2024",
        scope="consolidated",
        claim="2024年营业收入为100亿元",
        evidence=[evidence("builder-chunk")],
        confidence="high",
    )


def insufficient_audit(*, index_id: str = INDEX_ID) -> dict[str, object]:
    return BlindAuditResult(
        claim_id="claim-revenue",
        requirement_id="r1",
        index_id=index_id,
        decision="insufficient",
        reason_code="missing_evidence",
    ).model_dump(mode="json")


def test_resolver_requires_proof_and_never_trusts_agent_role_alone() -> None:
    candidate = proposal()
    challenge = BlindAuditResult(
        claim_id=candidate.claim_id,
        requirement_id="r1",
        index_id=INDEX_ID,
        decision="challenge",
        independent_claim="2024年营业收入为110亿元",
        evidence=[evidence("auditor-chunk")],
        reason_code="better_source",
    )

    with pytest.raises(PendingDisputeError):
        resolve_claim(candidate, challenge)

    unresolved = resolve_claim(
        candidate,
        challenge,
        BuilderDisputeResponse(
            claim_id=candidate.claim_id,
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="defend_original",
        ),
    )
    corrected = resolve_claim(
        candidate,
        challenge,
        BuilderDisputeResponse(
            claim_id=candidate.claim_id,
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="accept_correction",
        ),
    )

    assert unresolved.status == "unresolved"
    assert unresolved.final_claim is None
    assert corrected.status == "corrected_by_auditor"
    assert corrected.final_claim == "2024年营业收入为110亿元"
    assert corrected.evidence[0].chunk_id == "auditor-chunk"


def test_degraded_audit_preserves_builder_claim() -> None:
    candidate = proposal()
    audit = BlindAuditResult(
        claim_id=candidate.claim_id,
        requirement_id="r1",
        index_id=INDEX_ID,
        decision="degraded",
        reason_code="auditor_schema_error",
    )

    resolved = resolve_claim(candidate, audit)

    assert resolved.status == "verification_degraded"
    assert resolved.final_claim == candidate.claim
    assert resolved.evidence == candidate.evidence


def test_resolver_rejects_cross_index_evidence() -> None:
    candidate = proposal()
    audit = BlindAuditResult(
        claim_id=candidate.claim_id,
        requirement_id="r1",
        index_id=INDEX_ID,
        decision="corroborate",
        independent_claim=candidate.claim,
        evidence=[evidence("wrong-index", index_id="index-v2")],
        reason_code="independent_match",
    )

    with pytest.raises(IndexIdentityMismatchError):
        resolve_claim(candidate, audit)


def test_case_board_is_idempotent_versioned_and_restart_safe(tmp_path: Path) -> None:
    database = tmp_path / "case-board.sqlite3"
    store = CaseBoardStore(database)
    case = store.create_case("tenant-a", "case-1", INDEX_ID)
    payload = proposal().model_dump(mode="json")

    first = store.append_event(
        tenant_id="tenant-a",
        case_id="case-1",
        expected_version=case.version,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key="case-1:r1:builder:1",
        payload=payload,
    )
    duplicate = store.append_event(
        tenant_id="tenant-a",
        case_id="case-1",
        expected_version=0,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key="case-1:r1:builder:1",
        payload=payload,
    )

    assert duplicate.event_id == first.event_id
    assert store.get_case("tenant-a", "case-1").version == 1  # type: ignore[union-attr]
    assert len(store.events("tenant-a", "case-1")) == 1

    restarted = CaseBoardStore(database)
    assert restarted.get_case("tenant-a", "case-1").version == 1  # type: ignore[union-attr]
    assert restarted.events("tenant-a", "case-1")[0].payload == payload


def test_case_board_rejects_stale_cross_index_and_idempotency_conflicts(
    tmp_path: Path,
) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    payload = proposal().model_dump(mode="json")
    store.append_event(
        tenant_id="tenant-a",
        case_id="case-1",
        expected_version=0,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key="case-1:r1:builder:1",
        payload=payload,
    )

    with pytest.raises(StaleCaseVersionError):
        store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=0,
            index_id=INDEX_ID,
            event_type="blind_audit_submitted",
            actor_role="claim_auditor",
            requirement_id="r1",
            idempotency_key="case-1:r1:auditor:stale",
            payload=insufficient_audit(),
        )
    with pytest.raises(IndexIdentityMismatchError):
        store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=1,
            index_id="index-v2",
            event_type="blind_audit_submitted",
            actor_role="claim_auditor",
            requirement_id="r1",
            idempotency_key="case-1:r1:auditor:index-drift",
            payload=insufficient_audit(index_id="index-v2"),
        )
    with pytest.raises(IdempotencyConflictError):
        store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=1,
            index_id=INDEX_ID,
            event_type="builder_proposal_submitted",
            actor_role="evidence_builder",
            requirement_id="r1",
            idempotency_key="case-1:r1:builder:1",
            payload=proposal().model_copy(
                update={"claim": "different"}
            ).model_dump(mode="json"),
        )


def test_concurrent_duplicate_delivery_commits_once(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)
    payload = proposal().model_dump(mode="json")

    def submit() -> str:
        return store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=0,
            index_id=INDEX_ID,
            event_type="builder_proposal_submitted",
            actor_role="evidence_builder",
            requirement_id="r1",
            idempotency_key="case-1:r1:builder:1",
            payload=payload,
        ).event_id

    with ThreadPoolExecutor(max_workers=16) as executor:
        event_ids = list(executor.map(lambda _: submit(), range(32)))

    assert len(set(event_ids)) == 1
    assert len(store.events("tenant-a", "case-1")) == 1


def test_concurrent_competing_writes_allow_one_version_winner(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)

    def submit(number: int) -> str:
        try:
            candidate = proposal().model_copy(
                update={
                    "claim_id": f"claim-revenue-{number}",
                    "claim": f"Attempt {number}",
                }
            )
            store.append_event(
                tenant_id="tenant-a",
                case_id="case-1",
                expected_version=0,
                index_id=INDEX_ID,
                event_type="builder_proposal_submitted",
                actor_role="evidence_builder",
                requirement_id="r1",
                idempotency_key=f"case-1:r1:builder:{number}",
                payload=candidate.model_dump(mode="json"),
            )
            return "committed"
        except StaleCaseVersionError:
            return "stale"

    with ThreadPoolExecutor(max_workers=16) as executor:
        outcomes = list(executor.map(submit, range(32)))

    assert outcomes.count("committed") == 1
    assert outcomes.count("stale") == 31
    assert len(store.events("tenant-a", "case-1")) == 1


def test_multiple_claims_resolve_before_case_completion(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)

    for version, requirement_id in enumerate(("r1", "r2")):
        resolution = ClaimResolution(
            claim_id=f"claim-{requirement_id}",
            requirement_id=requirement_id,
            index_id=INDEX_ID,
            status="accepted_builder",
            final_claim=f"Resolved {requirement_id}",
            evidence=[evidence(f"chunk-{requirement_id}")],
            reason_code="independently_corroborated",
        )
        store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=version,
            index_id=INDEX_ID,
            event_type="resolution_committed",
            actor_role="resolver",
            requirement_id=requirement_id,
            idempotency_key=f"case-1:{requirement_id}:resolution",
            payload=resolution.model_dump(mode="json"),
        )

    open_case = store.get_case("tenant-a", "case-1")
    assert open_case is not None and open_case.status == "open" and open_case.version == 2

    store.append_event(
        tenant_id="tenant-a",
        case_id="case-1",
        expected_version=2,
        index_id=INDEX_ID,
        event_type="case_completed",
        actor_role="controller",
        idempotency_key="case-1:complete",
        payload={"resolved_requirements": ["r1", "r2"]},
    )
    completed = store.get_case("tenant-a", "case-1")
    assert completed is not None and completed.status == "resolved"


def test_case_cannot_complete_with_uncommitted_requirement(tmp_path: Path) -> None:
    store = CaseBoardStore(tmp_path / "case-board.sqlite3")
    store.create_case("tenant-a", "case-1", INDEX_ID)

    with pytest.raises(CollaborationError, match="every committed requirement"):
        store.append_event(
            tenant_id="tenant-a",
            case_id="case-1",
            expected_version=0,
            index_id=INDEX_ID,
            event_type="case_completed",
            actor_role="controller",
            idempotency_key="case-1:complete-too-soon",
            payload={"resolved_requirements": ["r1"]},
        )

    case = store.get_case("tenant-a", "case-1")
    assert case is not None and case.version == 0 and case.status == "open"
