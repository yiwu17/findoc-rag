"""Lease-based orchestration over the durable two-Agent Case Board.

Agents exchange event IDs and pinned evidence-index references, never conversation
history.  Event replay plus deterministic task keys provides crash compensation.
"""

from __future__ import annotations

from typing import Any

from .agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    CaseBoardStore,
    CaseEvent,
    ClaimResolution,
    CollaborationError,
    CollaborationTask,
    StaleCaseVersionError,
    resolve_claim,
)


class AgentCollaborationCoordinator:
    """Route Case Board events into idempotent, role-bound durable tasks."""

    def __init__(self, store: CaseBoardStore, *, max_append_retries: int = 20) -> None:
        if max_append_retries < 1:
            raise ValueError("max_append_retries must be positive")
        self.store = store
        self.max_append_retries = max_append_retries

    def submit_builder_proposal(
        self,
        *,
        tenant_id: str,
        case_id: str,
        proposal: BuilderClaimProposal,
        idempotency_key: str,
    ) -> CaseEvent:
        event = self._append_with_retry(
            tenant_id=tenant_id,
            case_id=case_id,
            index_id=proposal.index_id,
            event_type="builder_proposal_submitted",
            actor_role="evidence_builder",
            requirement_id=proposal.requirement_id,
            idempotency_key=idempotency_key,
            payload=proposal.model_dump(mode="json"),
        )
        self.reconcile_case(tenant_id, case_id)
        return event

    def submit_audit_result(
        self,
        *,
        task: CollaborationTask,
        worker_id: str,
        audit: BlindAuditResult,
    ) -> CaseEvent:
        self._require_task(task, "audit_claim")
        proposal_event = self._pointed_event(task, "proposal_event_id")
        proposal = BuilderClaimProposal.model_validate(proposal_event.payload)
        expected = (proposal.claim_id, proposal.requirement_id, proposal.index_id)
        actual = (audit.claim_id, audit.requirement_id, audit.index_id)
        if actual != expected:
            raise CollaborationError("Audit result does not match its source proposal")
        event = self._append_with_retry(
            tenant_id=task.tenant_id,
            case_id=task.case_id,
            index_id=task.index_id,
            event_type=(
                "auditor_challenge_raised"
                if audit.decision in {"challenge", "insufficient"}
                else "blind_audit_submitted"
            ),
            actor_role="claim_auditor",
            requirement_id=task.requirement_id,
            idempotency_key=f"result:{task.task_id}",
            payload=audit.model_dump(mode="json"),
        )
        self.reconcile_case(task.tenant_id, task.case_id)
        self.store.complete_task(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            worker_id=worker_id,
        )
        return event

    def submit_builder_response(
        self,
        *,
        task: CollaborationTask,
        worker_id: str,
        response: BuilderDisputeResponse,
    ) -> CaseEvent:
        self._require_task(task, "respond_to_dispute")
        proposal_event = self._pointed_event(task, "proposal_event_id")
        proposal = BuilderClaimProposal.model_validate(proposal_event.payload)
        expected = (proposal.claim_id, proposal.requirement_id, proposal.index_id)
        actual = (response.claim_id, response.requirement_id, response.index_id)
        if actual != expected:
            raise CollaborationError("Builder response does not match its source proposal")
        event = self._append_with_retry(
            tenant_id=task.tenant_id,
            case_id=task.case_id,
            index_id=task.index_id,
            event_type="builder_response_submitted",
            actor_role="evidence_builder",
            requirement_id=task.requirement_id,
            idempotency_key=f"result:{task.task_id}",
            payload=response.model_dump(mode="json"),
        )
        self.reconcile_case(task.tenant_id, task.case_id)
        self.store.complete_task(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            worker_id=worker_id,
        )
        return event

    def resolve_task(
        self, *, task: CollaborationTask, worker_id: str
    ) -> ClaimResolution:
        """Deterministically resolve one task and commit it to the event stream."""

        self._require_task(task, "resolve_claim")
        proposal = BuilderClaimProposal.model_validate(
            self._pointed_event(task, "proposal_event_id").payload
        )
        audit = BlindAuditResult.model_validate(
            self._pointed_event(task, "audit_event_id").payload
        )
        response_event_id = task.payload.get("response_event_id")
        response = None
        if response_event_id is not None:
            response = BuilderDisputeResponse.model_validate(
                self._event_by_id(task, response_event_id).payload
            )
        resolution = resolve_claim(proposal, audit, response)
        self._append_with_retry(
            tenant_id=task.tenant_id,
            case_id=task.case_id,
            index_id=task.index_id,
            event_type="resolution_committed",
            actor_role="resolver",
            requirement_id=task.requirement_id,
            idempotency_key=f"result:{task.task_id}",
            payload=resolution.model_dump(mode="json"),
        )
        self.store.complete_task(
            tenant_id=task.tenant_id,
            task_id=task.task_id,
            worker_id=worker_id,
        )
        return resolution

    def complete_case(
        self,
        *,
        tenant_id: str,
        case_id: str,
        index_id: str,
        resolved_requirements: list[str],
        idempotency_key: str,
    ) -> CaseEvent:
        """Seal a case only after every declared requirement has one resolution."""

        return self._append_with_retry(
            tenant_id=tenant_id,
            case_id=case_id,
            index_id=index_id,
            event_type="case_completed",
            actor_role="controller",
            requirement_id=None,
            idempotency_key=idempotency_key,
            payload={"resolved_requirements": resolved_requirements},
        )

    def reconcile_case(
        self, tenant_id: str, case_id: str
    ) -> list[CollaborationTask]:
        """Replay events and recreate any downstream task missed during a crash."""

        events = self.store.events(tenant_id, case_id)
        proposals: dict[tuple[str, str], CaseEvent] = {}
        audits: dict[tuple[str, str], CaseEvent] = {}
        responses: dict[tuple[str, str], CaseEvent] = {}
        resolutions: set[tuple[str, str]] = set()

        for event in events:
            claim_id = event.payload.get("claim_id")
            requirement_id = event.requirement_id
            if not isinstance(claim_id, str) or requirement_id is None:
                continue
            key = (requirement_id, claim_id)
            if event.event_type == "builder_proposal_submitted":
                proposals[key] = event
            elif event.event_type in {
                "blind_audit_submitted",
                "auditor_challenge_raised",
            }:
                audits[key] = event
            elif event.event_type == "builder_response_submitted":
                responses[key] = event
            elif event.event_type == "resolution_committed":
                resolutions.add(key)

        routed: list[CollaborationTask] = []
        for key, proposal_event in proposals.items():
            requirement_id, _claim_id = key
            audit_event = audits.get(key)
            if audit_event is None:
                routed.append(
                    self.store.enqueue_task(
                        tenant_id=tenant_id,
                        case_id=case_id,
                        index_id=proposal_event.index_id,
                        task_type="audit_claim",
                        actor_role="claim_auditor",
                        requirement_id=requirement_id,
                        idempotency_key=f"route:{proposal_event.event_id}:audit",
                        payload={"proposal_event_id": proposal_event.event_id},
                    )
                )
                continue
            if key in resolutions:
                continue
            audit = BlindAuditResult.model_validate(audit_event.payload)
            if audit.decision in {"challenge", "insufficient"}:
                response_event = responses.get(key)
                if response_event is None:
                    routed.append(
                        self.store.enqueue_task(
                            tenant_id=tenant_id,
                            case_id=case_id,
                            index_id=proposal_event.index_id,
                            task_type="respond_to_dispute",
                            actor_role="evidence_builder",
                            requirement_id=requirement_id,
                            idempotency_key=f"route:{audit_event.event_id}:respond",
                            payload={
                                "proposal_event_id": proposal_event.event_id,
                                "audit_event_id": audit_event.event_id,
                            },
                        )
                    )
                    continue
            else:
                response_event = None
            source_event = response_event or audit_event
            payload = {
                "proposal_event_id": proposal_event.event_id,
                "audit_event_id": audit_event.event_id,
            }
            if response_event is not None:
                payload["response_event_id"] = response_event.event_id
            routed.append(
                self.store.enqueue_task(
                    tenant_id=tenant_id,
                    case_id=case_id,
                    index_id=proposal_event.index_id,
                    task_type="resolve_claim",
                    actor_role="resolver",
                    requirement_id=requirement_id,
                    idempotency_key=f"route:{source_event.event_id}:resolve",
                    payload=payload,
                )
            )
        return routed

    def _append_with_retry(self, **kwargs: Any) -> CaseEvent:
        tenant_id = kwargs["tenant_id"]
        case_id = kwargs["case_id"]
        for _attempt in range(self.max_append_retries):
            case = self.store.get_case(tenant_id, case_id)
            if case is None:
                raise CollaborationError(f"Unknown case {case_id!r}")
            try:
                return self.store.append_event(expected_version=case.version, **kwargs)
            except StaleCaseVersionError:
                continue
        raise StaleCaseVersionError(
            f"Case {case_id!r} remained contended after "
            f"{self.max_append_retries} retries"
        )

    @staticmethod
    def _require_task(task: CollaborationTask, expected_type: str) -> None:
        if task.task_type != expected_type:
            raise CollaborationError(
                f"Expected task {expected_type!r}, received {task.task_type!r}"
            )
        if task.status != "leased":
            raise CollaborationError("Task must hold a live lease before processing")

    def _pointed_event(self, task: CollaborationTask, key: str) -> CaseEvent:
        event_id = task.payload.get(key)
        if not isinstance(event_id, str):
            raise CollaborationError(f"Task is missing event pointer {key!r}")
        return self._event_by_id(task, event_id)

    def _event_by_id(self, task: CollaborationTask, event_id: str) -> CaseEvent:
        for event in self.store.events(task.tenant_id, task.case_id):
            if event.event_id == event_id:
                if event.index_id != task.index_id:
                    raise CollaborationError("Task pointer crossed evidence indexes")
                return event
        raise CollaborationError(f"Task points to unknown event {event_id!r}")
