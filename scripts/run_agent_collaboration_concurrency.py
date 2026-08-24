from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from findoc_rag.agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    CaseBoardStore,
    ClaimResolution,
    EvidenceReference,
    IndexIdentityMismatchError,
    ResolutionConflictError,
    StaleCaseVersionError,
)
from findoc_rag.io import write_text_lf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "validation" / "agent-collaboration-concurrency.json"
INDEX_ID = "collaboration-experiment-index-v1"
DIGEST = "a" * 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exercise Case Board concurrency and evidence-index invariants."
    )
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def run_case(store: CaseBoardStore, number: int) -> dict[str, object]:
    case_id = f"concurrency-case-{number:04d}"
    tenant_id = f"tenant-{number % 4}"
    case = store.create_case(tenant_id, case_id, INDEX_ID)
    builder_evidence = EvidenceReference(
        index_id=INDEX_ID,
        chunk_id=f"chunk-{number}",
        content_sha256=DIGEST,
        page_start=1,
        page_end=1,
    )
    auditor_evidence = EvidenceReference(
        index_id=INDEX_ID,
        chunk_id=f"counter-{number}",
        content_sha256=DIGEST,
        page_start=2,
        page_end=2,
    )
    builder_payload = BuilderClaimProposal(
        claim_id=f"{case_id}:claim",
        requirement_id="r1",
        index_id=INDEX_ID,
        claim=f"Synthetic claim {number}",
        evidence=[builder_evidence],
        confidence="medium",
    ).model_dump(mode="json")
    builder = store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=case.version,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key=f"{case_id}:builder",
        payload=builder_payload,
    )
    duplicate = store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=0,
        index_id=INDEX_ID,
        event_type="builder_proposal_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key=f"{case_id}:builder",
        payload=builder_payload,
    )
    stale_rejected = False
    try:
        store.append_event(
            tenant_id=tenant_id,
            case_id=case_id,
            expected_version=0,
            index_id=INDEX_ID,
            event_type="blind_audit_submitted",
            actor_role="claim_auditor",
            requirement_id="r1",
            idempotency_key=f"{case_id}:stale",
            payload=BlindAuditResult(
                claim_id=f"{case_id}:claim",
                requirement_id="r1",
                index_id=INDEX_ID,
                decision="insufficient",
                reason_code="stale_attempt",
            ).model_dump(mode="json"),
        )
    except StaleCaseVersionError:
        stale_rejected = True
    drift_rejected = False
    try:
        store.append_event(
            tenant_id=tenant_id,
            case_id=case_id,
            expected_version=1,
            index_id="wrong-index",
            event_type="blind_audit_submitted",
            actor_role="claim_auditor",
            requirement_id="r1",
            idempotency_key=f"{case_id}:index-drift",
            payload=BlindAuditResult(
                claim_id=f"{case_id}:claim",
                requirement_id="r1",
                index_id="wrong-index",
                decision="insufficient",
                reason_code="index_drift",
            ).model_dump(mode="json"),
        )
    except IndexIdentityMismatchError:
        drift_rejected = True
    store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=1,
        index_id=INDEX_ID,
        event_type="blind_audit_submitted",
        actor_role="claim_auditor",
        requirement_id="r1",
        idempotency_key=f"{case_id}:audit",
        payload=BlindAuditResult(
            claim_id=f"{case_id}:claim",
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="challenge",
            independent_claim=f"Corrected synthetic claim {number}",
            evidence=[auditor_evidence],
            reason_code="counterevidence",
        ).model_dump(mode="json"),
    )
    store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=2,
        index_id=INDEX_ID,
        event_type="builder_response_submitted",
        actor_role="evidence_builder",
        requirement_id="r1",
        idempotency_key=f"{case_id}:response",
        payload=BuilderDisputeResponse(
            claim_id=f"{case_id}:claim",
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="accept_correction",
        ).model_dump(mode="json"),
    )
    resolution_payload = ClaimResolution(
        claim_id=f"{case_id}:claim",
        requirement_id="r1",
        index_id=INDEX_ID,
        status="corrected_by_auditor",
        final_claim=f"Corrected synthetic claim {number}",
        evidence=[auditor_evidence],
        reason_code="counterevidence",
    ).model_dump(mode="json")
    resolution = store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=3,
        index_id=INDEX_ID,
        event_type="resolution_committed",
        actor_role="resolver",
        requirement_id="r1",
        idempotency_key=f"{case_id}:resolution",
        payload=resolution_payload,
    )
    resolution_duplicate = store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=3,
        index_id=INDEX_ID,
        event_type="resolution_committed",
        actor_role="resolver",
        requirement_id="r1",
        idempotency_key=f"{case_id}:resolution",
        payload=resolution_payload,
    )
    second_resolution_rejected = False
    try:
        store.append_event(
            tenant_id=tenant_id,
            case_id=case_id,
            expected_version=4,
            index_id=INDEX_ID,
            event_type="resolution_committed",
            actor_role="resolver",
            requirement_id="r1",
            idempotency_key=f"{case_id}:resolution-competitor",
            payload=ClaimResolution(
                claim_id=f"{case_id}:claim",
                requirement_id="r1",
                index_id=INDEX_ID,
                status="accepted_builder",
                final_claim=f"Synthetic claim {number}",
                evidence=[builder_evidence],
                reason_code="competing_resolution",
            ).model_dump(mode="json"),
        )
    except ResolutionConflictError:
        second_resolution_rejected = True
    store.append_event(
        tenant_id=tenant_id,
        case_id=case_id,
        expected_version=4,
        index_id=INDEX_ID,
        event_type="case_completed",
        actor_role="controller",
        idempotency_key=f"{case_id}:complete",
        payload={"resolved_requirements": ["r1"]},
    )
    return {
        "tenant_id": tenant_id,
        "case_id": case_id,
        "duplicate_event_id_equal": builder.event_id == duplicate.event_id,
        "stale_write_rejected": stale_rejected,
        "index_drift_rejected": drift_rejected,
        "duplicate_resolution_equal": (
            resolution.event_id == resolution_duplicate.event_id
        ),
        "second_resolution_rejected": second_resolution_rejected,
    }


def main() -> int:
    args = parse_args()
    if args.cases < 1 or args.workers < 1:
        raise SystemExit("--cases and --workers must be positive")
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="findoc-collaboration-") as temporary:
        database = Path(temporary) / "case-board.sqlite3"
        store = CaseBoardStore(database)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            outcomes = list(
                executor.map(lambda number: run_case(store, number), range(args.cases))
            )
        restarted = CaseBoardStore(database)
        invariant_errors: list[str] = []
        for outcome in outcomes:
            tenant_id = str(outcome["tenant_id"])
            case_id = str(outcome["case_id"])
            case = restarted.get_case(tenant_id, case_id)
            events = restarted.events(tenant_id, case_id)
            if case is None or case.status != "resolved" or case.version != 5:
                invariant_errors.append(f"{case_id}: invalid recovered case state")
            if [event.sequence for event in events] != [1, 2, 3, 4, 5]:
                invariant_errors.append(f"{case_id}: non-contiguous event sequence")
            if any(event.index_id != INDEX_ID for event in events):
                invariant_errors.append(f"{case_id}: mixed index identity")
            if sum(event.event_type == "resolution_committed" for event in events) != 1:
                invariant_errors.append(f"{case_id}: resolution cardinality is not one")
            for key in (
                "duplicate_event_id_equal",
                "stale_write_rejected",
                "index_drift_rejected",
                "duplicate_resolution_equal",
                "second_resolution_rejected",
            ):
                if outcome[key] is not True:
                    invariant_errors.append(f"{case_id}: {key} failed")
    elapsed = perf_counter() - started
    attempted_operations = args.cases * 10
    report = {
        "schema_version": "1",
        "experiment": "agent-collaboration-case-board-concurrency",
        "scope": "infrastructure_only_no_model_quality_claim",
        "executed_at": datetime.now(UTC).isoformat(),
        "configuration": {
            "case_count": args.cases,
            "worker_count": args.workers,
            "tenant_count": min(args.cases, 4),
            "pinned_index_id": INDEX_ID,
            "store": "sqlite_wal",
        },
        "faults_injected_per_case": [
            "duplicate_builder_delivery",
            "stale_case_version",
            "index_identity_drift",
            "duplicate_resolution_delivery",
            "competing_second_resolution",
            "store_restart",
        ],
        "results": {
            "passed": not invariant_errors,
            "invariant_error_count": len(invariant_errors),
            "invariant_errors": invariant_errors[:50],
            "attempted_operation_count": attempted_operations,
            "elapsed_seconds": round(elapsed, 6),
            "attempted_operations_per_second": round(
                attempted_operations / elapsed, 2
            ),
        },
        "validated_invariants": [
            "idempotent duplicate delivery",
            "optimistic stale-write rejection",
            "pinned evidence index identity",
            "one resolution per requirement",
            "contiguous event ordering per case",
            "restart recovery from durable state",
        ],
        "limitations": [
            "SQLite serializes writers and is a single-node prototype, not a distributed throughput claim.",
            "Synthetic events validate collaboration state, not Agent answer quality.",
            "Model-provider rate limits and multi-process network partitions are not exercised.",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf(output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"passed={report['results']['passed']}")
    print(f"cases={args.cases}")
    print(f"output={output}")
    return 0 if report["results"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
