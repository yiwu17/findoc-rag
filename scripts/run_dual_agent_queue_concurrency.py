"""Exercise the event-driven two-Agent queue under duplicate and crash delivery."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from findoc_rag.agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    CaseBoardStore,
    CollaborationTask,
    EvidenceReference,
    TaskLeaseConflictError,
)
from findoc_rag.agent_orchestration import AgentCollaborationCoordinator

INDEX_ID = "frozen-index-v1"
TENANT_ID = "concurrency-eval"
POINTER_KEYS = {"proposal_event_id", "audit_event_id", "response_event_id"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/agent/dual-agent-queue-concurrency.json"),
    )
    return parser.parse_args()


def evidence(chunk_id: str, digest_digit: str) -> EvidenceReference:
    return EvidenceReference(
        index_id=INDEX_ID,
        chunk_id=chunk_id,
        content_sha256=digest_digit * 64,
        page_start=12,
        page_end=12,
    )


def make_proposal(number: int) -> BuilderClaimProposal:
    return BuilderClaimProposal(
        claim_id=f"claim-{number}",
        requirement_id="r1",
        index_id=INDEX_ID,
        subject=f"company-{number}",
        fact_period="2024",
        claim=f"2024 revenue is {100 + number} hundred-million yuan",
        evidence=[evidence(f"builder-{number}", "a")],
        confidence="high",
    )


def make_audit(number: int, proposal: BuilderClaimProposal) -> BlindAuditResult:
    if number % 4 == 0:
        return BlindAuditResult(
            claim_id=proposal.claim_id,
            requirement_id="r1",
            index_id=INDEX_ID,
            decision="challenge",
            independent_claim=(
                f"2024 revenue is {101 + number} hundred-million yuan"
            ),
            evidence=[evidence(f"auditor-{number}", "b")],
            reason_code="independent_source_disagrees",
        )
    return BlindAuditResult(
        claim_id=proposal.claim_id,
        requirement_id="r1",
        index_id=INDEX_ID,
        decision="corroborate",
        independent_claim=proposal.claim,
        evidence=[evidence(f"auditor-{number}", "b")],
        reason_code="independent_match",
    )


def main() -> int:
    args = parse_args()
    if args.cases < 1 or args.workers < 3:
        raise SystemExit("cases must be positive and workers must be at least 3")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dual-agent-queue-") as temporary:
        store = CaseBoardStore(Path(temporary) / "case-board.sqlite3")
        coordinator = AgentCollaborationCoordinator(store, max_append_retries=100)
        for number in range(args.cases):
            store.create_case(TENANT_ID, f"case-{number}", INDEX_ID)

        def submit(number: int) -> str:
            event = coordinator.submit_builder_proposal(
                tenant_id=TENANT_ID,
                case_id=f"case-{number}",
                proposal=make_proposal(number),
                idempotency_key=f"case-{number}:proposal",
            )
            return event.event_id

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            proposal_event_ids = list(
                executor.map(submit, [n for n in range(args.cases) for _ in range(2)])
            )

        stop = threading.Event()
        lock = threading.Lock()
        errors: list[str] = []
        crash_task_ids: set[str] = set()
        processed = {"claim_auditor": 0, "evidence_builder": 0, "resolver": 0}
        roles: list[Literal["claim_auditor", "evidence_builder", "resolver"]] = [
            "claim_auditor",
            "evidence_builder",
            "resolver",
        ]

        def case_number(task: CollaborationTask) -> int:
            return int(task.case_id.removeprefix("case-"))

        def run_worker(worker_number: int) -> None:
            role = roles[worker_number % len(roles)]
            worker_id = f"{role}-{worker_number}"
            while not stop.is_set():
                task = store.claim_task(
                    tenant_id=TENANT_ID,
                    actor_role=role,
                    worker_id=worker_id,
                    lease_seconds=0.2,
                )
                if task is None:
                    time.sleep(0.002)
                    continue
                should_crash = int(task.task_id[:8], 16) % 13 == 0
                if should_crash and task.attempts == 1:
                    with lock:
                        crash_task_ids.add(task.task_id)
                    continue
                try:
                    task = store.renew_task_lease(
                        tenant_id=TENANT_ID,
                        task_id=task.task_id,
                        worker_id=worker_id,
                        lease_seconds=5.0,
                    )
                    number = case_number(task)
                    if role == "claim_auditor":
                        proposal_event_id = task.payload["proposal_event_id"]
                        proposal_event = next(
                            event
                            for event in store.events(TENANT_ID, task.case_id)
                            if event.event_id == proposal_event_id
                        )
                        coordinator.submit_audit_result(
                            task=task,
                            worker_id=worker_id,
                            audit=make_audit(
                                number,
                                BuilderClaimProposal.model_validate(
                                    proposal_event.payload
                                ),
                            ),
                        )
                    elif role == "evidence_builder":
                        coordinator.submit_builder_response(
                            task=task,
                            worker_id=worker_id,
                            response=BuilderDisputeResponse(
                                claim_id=f"claim-{number}",
                                requirement_id="r1",
                                index_id=INDEX_ID,
                                decision="accept_correction",
                            ),
                        )
                    else:
                        coordinator.resolve_task(task=task, worker_id=worker_id)
                    with lock:
                        processed[role] += 1
                except TaskLeaseConflictError:
                    # A duplicate worker won the expired lease; event idempotency
                    # still guarantees a single committed result.
                    continue
                except Exception as exc:  # noqa: BLE001 - experiment records all faults
                    with lock:
                        errors.append(f"{type(exc).__name__}: {exc}")
                    try:
                        store.retry_task(
                            tenant_id=TENANT_ID,
                            task_id=task.task_id,
                            worker_id=worker_id,
                            error=str(exc),
                        )
                    except TaskLeaseConflictError:
                        pass

        worker_pool = ThreadPoolExecutor(max_workers=args.workers)
        futures = [worker_pool.submit(run_worker, number) for number in range(args.workers)]
        deadline = time.monotonic() + args.timeout_seconds
        timed_out = False
        while time.monotonic() < deadline:
            all_tasks = store.tasks(TENANT_ID)
            resolution_count = sum(
                event.event_type == "resolution_committed"
                for number in range(args.cases)
                for event in store.events(TENANT_ID, f"case-{number}")
            )
            if (
                resolution_count == args.cases
                and all_tasks
                and all(task.status == "completed" for task in all_tasks)
            ):
                break
            for number in range(args.cases):
                coordinator.reconcile_case(TENANT_ID, f"case-{number}")
            time.sleep(0.01)
        else:
            timed_out = True
        stop.set()
        worker_pool.shutdown(wait=True)
        for future in futures:
            future.result()

        for number in range(args.cases):
            coordinator.complete_case(
                tenant_id=TENANT_ID,
                case_id=f"case-{number}",
                index_id=INDEX_ID,
                resolved_requirements=["r1"],
                idempotency_key=f"case-{number}:complete",
            )

        all_tasks = store.tasks(TENANT_ID)
        case_events = {
            number: store.events(TENANT_ID, f"case-{number}")
            for number in range(args.cases)
        }
        invariant_errors = list(errors)
        for number, events in case_events.items():
            expected_types = [
                "builder_proposal_submitted",
                (
                    "auditor_challenge_raised"
                    if number % 4 == 0
                    else "blind_audit_submitted"
                ),
            ]
            if number % 4 == 0:
                expected_types.append("builder_response_submitted")
            expected_types.extend(["resolution_committed", "case_completed"])
            actual_types = [event.event_type for event in events]
            if actual_types != expected_types:
                invariant_errors.append(
                    f"case-{number}: event order {actual_types!r} != {expected_types!r}"
                )
            if [event.sequence for event in events] != list(range(1, len(events) + 1)):
                invariant_errors.append(f"case-{number}: non-contiguous event sequence")
            if any(event.index_id != INDEX_ID for event in events):
                invariant_errors.append(f"case-{number}: cross-index event")
        if any(task.status != "completed" for task in all_tasks):
            invariant_errors.append("one or more tasks did not complete")
        if any(not set(task.payload).issubset(POINTER_KEYS) for task in all_tasks):
            invariant_errors.append("task leaked claim or evidence content")
        if len(set(proposal_event_ids)) != args.cases:
            invariant_errors.append("duplicate proposal delivery created extra events")

        report = {
            "generated_at": datetime.now(UTC).isoformat(),
            "configuration": {
                "cases": args.cases,
                "workers": args.workers,
                "duplicate_proposal_attempts": args.cases * 2,
                "lease_seconds": 0.2,
                "active_worker_heartbeat_extension_seconds": 5.0,
                "crash_rule": "first attempt when task_id modulo 13 is zero",
            },
            "results": {
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "timed_out": timed_out,
                "unique_proposal_events": len(set(proposal_event_ids)),
                "total_events": sum(len(events) for events in case_events.values()),
                "total_tasks": len(all_tasks),
                "completed_tasks": sum(
                    task.status == "completed" for task in all_tasks
                ),
                "retried_after_lease_turnover": sum(
                    task.attempts > 1 for task in all_tasks
                ),
                "injected_worker_crashes": len(crash_task_ids),
                "processed_by_role": processed,
                "invariant_error_count": len(invariant_errors),
                "invariant_errors": invariant_errors,
            },
            "communication_contract": {
                "agent_to_agent_direct_messages": 0,
                "shared_conversation_history": False,
                "task_payload_keys": sorted(POINTER_KEYS),
                "shared_data_plane": "pinned Evidence Index",
                "coordination_plane": "SQLite WAL Case Board events and leased tasks",
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if invariant_errors or timed_out else 0


if __name__ == "__main__":
    raise SystemExit(main())
