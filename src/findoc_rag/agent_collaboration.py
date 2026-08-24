"""Proof-carrying, event-sourced collaboration for two bounded Agent roles."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

IDENTIFIER_PATTERN = r"^[A-Za-z0-9._:-]{1,128}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
ActorRole = Literal["controller", "evidence_builder", "claim_auditor", "resolver"]
EventType = Literal[
    "builder_proposal_submitted",
    "blind_audit_submitted",
    "auditor_challenge_raised",
    "builder_response_submitted",
    "resolution_committed",
    "case_completed",
]
TaskType = Literal[
    "audit_claim",
    "respond_to_dispute",
    "resolve_claim",
    "complete_case",
]
TaskStatus = Literal["queued", "leased", "completed", "dead_letter"]


class CollaborationError(RuntimeError):
    """Base error for a collaboration contract or state transition."""


class CaseNotFoundError(CollaborationError):
    pass


class StaleCaseVersionError(CollaborationError):
    pass


class IndexIdentityMismatchError(CollaborationError):
    pass


class IdempotencyConflictError(CollaborationError):
    pass


class ResolutionConflictError(CollaborationError):
    pass


class PendingDisputeError(CollaborationError):
    pass


class TaskLeaseConflictError(CollaborationError):
    pass


class EvidenceReference(BaseModel):
    """Small immutable pointer into the versioned shared evidence plane."""

    model_config = ConfigDict(extra="forbid")

    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    chunk_id: str = Field(min_length=1, max_length=300)
    content_sha256: str = Field(pattern=SHA256_PATTERN)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    bbox: tuple[float, float, float, float] | None = None
    artifact_type: Literal["text", "table_cell", "page_region", "calculation"] = "text"


class CalculationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(min_length=1, max_length=500)
    operands: list[str] = Field(min_length=1, max_length=20)
    result: str = Field(min_length=1, max_length=100)
    tool_revision: str = Field(min_length=1, max_length=100)


class BuilderClaimProposal(BaseModel):
    """One Evidence Builder proposal; no hidden reasoning is exchanged."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(pattern=IDENTIFIER_PATTERN)
    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    subject: str | None = Field(default=None, max_length=100)
    fact_period: str | None = Field(default=None, max_length=50)
    scope: str | None = Field(default=None, max_length=100)
    claim: str = Field(min_length=1, max_length=1500)
    evidence: list[EvidenceReference] = Field(min_length=1, max_length=12)
    calculation: CalculationRecord | None = None
    confidence: Literal["low", "medium", "high"]


class BlindAuditResult(BaseModel):
    """Independent Auditor result produced before inspecting Builder reasoning."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(pattern=IDENTIFIER_PATTERN)
    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    decision: Literal["corroborate", "challenge", "insufficient", "degraded"]
    independent_claim: str | None = Field(default=None, max_length=1500)
    evidence: list[EvidenceReference] = Field(default_factory=list, max_length=12)
    reason_code: str = Field(min_length=1, max_length=100)
    detail: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def validate_proof(self) -> BlindAuditResult:
        if self.decision in {"corroborate", "challenge"} and (
            not self.independent_claim or not self.evidence
        ):
            raise ValueError(
                "corroborate/challenge audit requires an independent claim and evidence"
            )
        if self.decision == "degraded" and self.evidence:
            raise ValueError("degraded audit cannot claim verified evidence")
        return self


class BuilderDisputeResponse(BaseModel):
    """One bounded Builder response to independently produced counter-evidence."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(pattern=IDENTIFIER_PATTERN)
    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    decision: Literal[
        "accept_correction",
        "defend_original",
        "revise",
        "cannot_resolve",
    ]
    revised_claim: str | None = Field(default=None, max_length=1500)
    evidence: list[EvidenceReference] = Field(default_factory=list, max_length=12)
    detail: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def validate_revision(self) -> BuilderDisputeResponse:
        if self.decision == "revise" and (not self.revised_claim or not self.evidence):
            raise ValueError("revised response requires a revised claim and evidence")
        return self


class ClaimResolution(BaseModel):
    """Deterministic per-claim result; one bad claim cannot erase sibling claims."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(pattern=IDENTIFIER_PATTERN)
    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    status: Literal[
        "accepted_builder",
        "corrected_by_auditor",
        "accepted_builder_revision",
        "unresolved",
        "verification_degraded",
    ]
    final_claim: str | None = Field(default=None, max_length=1500)
    evidence: list[EvidenceReference] = Field(default_factory=list, max_length=12)
    reason_code: str = Field(min_length=1, max_length=100)


class CaseCompletion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolved_requirements: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_requirements(self) -> CaseCompletion:
        if len(set(self.resolved_requirements)) != len(self.resolved_requirements):
            raise ValueError("resolved requirements must be unique")
        if any(
            re.fullmatch(r"r[1-9]\d*", item) is None
            for item in self.resolved_requirements
        ):
            raise ValueError("resolved requirements must use requirement IDs")
        return self


EVENT_ACTORS: dict[EventType, ActorRole] = {
    "builder_proposal_submitted": "evidence_builder",
    "blind_audit_submitted": "claim_auditor",
    "auditor_challenge_raised": "claim_auditor",
    "builder_response_submitted": "evidence_builder",
    "resolution_committed": "resolver",
    "case_completed": "controller",
}


def _validate_event_contract(
    *,
    event_type: EventType,
    actor_role: ActorRole,
    index_id: str,
    requirement_id: str | None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if actor_role != EVENT_ACTORS[event_type]:
        raise CollaborationError(
            f"Event {event_type!r} must be submitted by {EVENT_ACTORS[event_type]!r}"
        )
    model: BaseModel
    if event_type == "builder_proposal_submitted":
        model = BuilderClaimProposal.model_validate(payload)
    elif event_type in {"blind_audit_submitted", "auditor_challenge_raised"}:
        model = BlindAuditResult.model_validate(payload)
    elif event_type == "builder_response_submitted":
        model = BuilderDisputeResponse.model_validate(payload)
    elif event_type == "resolution_committed":
        model = ClaimResolution.model_validate(payload)
    else:
        model = CaseCompletion.model_validate(payload)
    model_index_id = getattr(model, "index_id", index_id)
    model_requirement_id = getattr(model, "requirement_id", requirement_id)
    if model_index_id != index_id:
        raise IndexIdentityMismatchError("Event payload uses a different evidence index")
    if model_requirement_id != requirement_id:
        raise CollaborationError("Event payload requirement_id does not match its envelope")
    return model.model_dump(mode="json")


def _validate_claim_identity(
    proposal: BuilderClaimProposal,
    audit: BlindAuditResult,
    response: BuilderDisputeResponse | None,
) -> None:
    expected = (proposal.claim_id, proposal.requirement_id, proposal.index_id)
    if (audit.claim_id, audit.requirement_id, audit.index_id) != expected:
        raise CollaborationError("Auditor result does not match the Builder proposal")
    if response is not None and (
        response.claim_id,
        response.requirement_id,
        response.index_id,
    ) != expected:
        raise CollaborationError("Builder response does not match the disputed claim")


def _validate_evidence_index(index_id: str, values: list[EvidenceReference]) -> None:
    mismatched = sorted({value.index_id for value in values if value.index_id != index_id})
    if mismatched:
        raise IndexIdentityMismatchError(
            f"Evidence references do not match pinned index {index_id!r}: {mismatched}"
        )


def resolve_claim(
    proposal: BuilderClaimProposal,
    audit: BlindAuditResult,
    response: BuilderDisputeResponse | None = None,
) -> ClaimResolution:
    """Resolve one claim without granting either model identity automatic authority."""

    _validate_claim_identity(proposal, audit, response)
    _validate_evidence_index(proposal.index_id, proposal.evidence)
    _validate_evidence_index(proposal.index_id, audit.evidence)
    if response is not None:
        _validate_evidence_index(proposal.index_id, response.evidence)

    common = {
        "claim_id": proposal.claim_id,
        "requirement_id": proposal.requirement_id,
        "index_id": proposal.index_id,
    }
    if audit.decision == "corroborate":
        return ClaimResolution(
            **common,
            status="accepted_builder",
            final_claim=proposal.claim,
            evidence=proposal.evidence,
            reason_code="independently_corroborated",
        )
    if audit.decision == "degraded":
        return ClaimResolution(
            **common,
            status="verification_degraded",
            final_claim=proposal.claim,
            evidence=proposal.evidence,
            reason_code=audit.reason_code,
        )
    if response is None:
        raise PendingDisputeError("A challenge/insufficient audit requires one Builder response")
    if response.decision == "accept_correction" and audit.decision == "challenge":
        return ClaimResolution(
            **common,
            status="corrected_by_auditor",
            final_claim=audit.independent_claim,
            evidence=audit.evidence,
            reason_code=audit.reason_code,
        )
    if response.decision == "revise":
        return ClaimResolution(
            **common,
            status="accepted_builder_revision",
            final_claim=response.revised_claim,
            evidence=response.evidence,
            reason_code="builder_revised_after_counterevidence",
        )
    return ClaimResolution(
        **common,
        status="unresolved",
        final_claim=None,
        evidence=[],
        reason_code=(
            "unresolved_evidence_dispute"
            if response.decision == "defend_original"
            else "insufficient_evidence"
        ),
    )


class CollaborationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    case_id: str = Field(pattern=IDENTIFIER_PATTERN)
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    version: int = Field(ge=0)
    status: Literal["open", "resolved"]
    created_at: datetime
    updated_at: datetime


class CaseEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    tenant_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    case_id: str = Field(pattern=IDENTIFIER_PATTERN)
    sequence: int = Field(ge=1)
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    event_type: EventType
    actor_role: ActorRole
    requirement_id: str | None = Field(default=None, pattern=r"^r[1-9]\d*$")
    idempotency_key: str = Field(pattern=IDENTIFIER_PATTERN)
    payload: dict[str, Any]
    occurred_at: datetime


class CollaborationTask(BaseModel):
    """A durable, pointer-only work item exchanged through the Case Board."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    tenant_id: str = Field(pattern=r"^[A-Za-z0-9._-]{1,64}$")
    case_id: str = Field(pattern=IDENTIFIER_PATTERN)
    requirement_id: str | None = Field(default=None, pattern=r"^r[1-9]\d*$")
    index_id: str = Field(pattern=IDENTIFIER_PATTERN)
    task_type: TaskType
    actor_role: ActorRole
    status: TaskStatus
    payload: dict[str, Any]
    idempotency_key: str = Field(pattern=IDENTIFIER_PATTERN)
    attempts: int = Field(ge=0)
    max_attempts: int = Field(ge=1, le=100)
    available_at: datetime
    lease_owner: str | None = Field(default=None, pattern=IDENTIFIER_PATTERN)
    lease_until: datetime | None = None
    last_error: str | None = Field(default=None, max_length=1000)
    created_at: datetime
    updated_at: datetime


TASK_ACTORS: dict[TaskType, ActorRole] = {
    "audit_claim": "claim_auditor",
    "respond_to_dispute": "evidence_builder",
    "resolve_claim": "resolver",
    "complete_case": "controller",
}


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class CaseBoardStore:
    """SQLite WAL prototype with transactional events and optimistic case versions."""

    def __init__(self, database: Path) -> None:
        self.database = database.resolve()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database,
            timeout=10,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS collaboration_cases (
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    index_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, case_id)
                );
                CREATE TABLE IF NOT EXISTS case_events (
                    event_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    index_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    requirement_id TEXT,
                    idempotency_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    FOREIGN KEY (tenant_id, case_id)
                        REFERENCES collaboration_cases (tenant_id, case_id),
                    UNIQUE (tenant_id, case_id, sequence),
                    UNIQUE (tenant_id, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS claim_resolution_guards (
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    requirement_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, case_id, requirement_id),
                    FOREIGN KEY (event_id) REFERENCES case_events (event_id)
                );
                CREATE TABLE IF NOT EXISTS collaboration_tasks (
                    task_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    requirement_id TEXT,
                    index_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    max_attempts INTEGER NOT NULL,
                    available_at TEXT NOT NULL,
                    lease_owner TEXT,
                    lease_until TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (tenant_id, case_id)
                        REFERENCES collaboration_cases (tenant_id, case_id),
                    UNIQUE (tenant_id, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS case_events_case_sequence
                    ON case_events (tenant_id, case_id, sequence);
                CREATE INDEX IF NOT EXISTS collaboration_cases_status
                    ON collaboration_cases (tenant_id, status, updated_at);
                CREATE INDEX IF NOT EXISTS collaboration_tasks_available
                    ON collaboration_tasks
                    (tenant_id, actor_role, status, available_at, created_at);
                """
            )

    def create_case(self, tenant_id: str, case_id: str, index_id: str) -> CollaborationCase:
        now = datetime.now(UTC)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM collaboration_cases WHERE tenant_id = ? AND case_id = ?",
                (tenant_id, case_id),
            ).fetchone()
            if row is None:
                connection.execute(
                    """
                    INSERT INTO collaboration_cases
                    (tenant_id, case_id, index_id, version, status, created_at, updated_at)
                    VALUES (?, ?, ?, 0, 'open', ?, ?)
                    """,
                    (tenant_id, case_id, index_id, now.isoformat(), now.isoformat()),
                )
                connection.commit()
                return CollaborationCase(
                    tenant_id=tenant_id,
                    case_id=case_id,
                    index_id=index_id,
                    version=0,
                    status="open",
                    created_at=now,
                    updated_at=now,
                )
            connection.commit()
            existing = self._case_from_row(row)
            if existing.index_id != index_id:
                raise IndexIdentityMismatchError(
                    f"Case is already pinned to index {existing.index_id!r}"
                )
            return existing

    def get_case(self, tenant_id: str, case_id: str) -> CollaborationCase | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM collaboration_cases WHERE tenant_id = ? AND case_id = ?",
                (tenant_id, case_id),
            ).fetchone()
        return self._case_from_row(row) if row is not None else None

    def append_event(
        self,
        *,
        tenant_id: str,
        case_id: str,
        expected_version: int,
        index_id: str,
        event_type: EventType,
        actor_role: ActorRole,
        idempotency_key: str,
        payload: dict[str, Any],
        requirement_id: str | None = None,
    ) -> CaseEvent:
        payload = _validate_event_contract(
            event_type=event_type,
            actor_role=actor_role,
            index_id=index_id,
            requirement_id=requirement_id,
            payload=payload,
        )
        canonical = _canonical_json(payload)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = connection.execute(
                "SELECT * FROM case_events WHERE tenant_id = ? AND idempotency_key = ?",
                (tenant_id, idempotency_key),
            ).fetchone()
            if duplicate is not None:
                event = self._event_from_row(duplicate)
                if (
                    event.case_id != case_id
                    or event.index_id != index_id
                    or event.event_type != event_type
                    or event.actor_role != actor_role
                    or event.requirement_id != requirement_id
                    or _canonical_json(event.payload) != canonical
                ):
                    connection.rollback()
                    raise IdempotencyConflictError(
                        "Idempotency key was reused with different event content"
                    )
                connection.commit()
                return event
            case_row = connection.execute(
                "SELECT * FROM collaboration_cases WHERE tenant_id = ? AND case_id = ?",
                (tenant_id, case_id),
            ).fetchone()
            if case_row is None:
                connection.rollback()
                raise CaseNotFoundError(case_id)
            case = self._case_from_row(case_row)
            if case.index_id != index_id:
                connection.rollback()
                raise IndexIdentityMismatchError(
                    f"Event index {index_id!r} does not match case index {case.index_id!r}"
                )
            if case.version != expected_version:
                connection.rollback()
                raise StaleCaseVersionError(
                    f"Expected case version {expected_version}, current version is {case.version}"
                )
            if case.status == "resolved":
                connection.rollback()
                raise ResolutionConflictError("Case is already resolved")
            event_id = uuid4().hex
            sequence = case.version + 1
            now = datetime.now(UTC)
            connection.execute(
                """
                INSERT INTO case_events
                (event_id, tenant_id, case_id, sequence, index_id, event_type,
                 actor_role, requirement_id, idempotency_key, payload_json, occurred_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    tenant_id,
                    case_id,
                    sequence,
                    index_id,
                    event_type,
                    actor_role,
                    requirement_id,
                    idempotency_key,
                    canonical,
                    now.isoformat(),
                ),
            )
            next_status = "resolved" if event_type == "case_completed" else "open"
            if event_type == "resolution_committed":
                if requirement_id is None:
                    connection.rollback()
                    raise CollaborationError("Resolution event requires requirement_id")
                try:
                    connection.execute(
                        """
                        INSERT INTO claim_resolution_guards
                        (tenant_id, case_id, requirement_id, event_id)
                        VALUES (?, ?, ?, ?)
                        """,
                        (tenant_id, case_id, requirement_id, event_id),
                    )
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    raise ResolutionConflictError(
                        f"Requirement {requirement_id!r} already has a resolution"
                    ) from exc
            elif event_type == "case_completed":
                committed = {
                    row["requirement_id"]
                    for row in connection.execute(
                        """
                        SELECT requirement_id FROM claim_resolution_guards
                        WHERE tenant_id = ? AND case_id = ?
                        """,
                        (tenant_id, case_id),
                    ).fetchall()
                }
                declared = set(payload["resolved_requirements"])
                if committed != declared:
                    connection.rollback()
                    raise CollaborationError(
                        "Case completion must declare every committed requirement exactly once"
                    )
            connection.execute(
                """
                UPDATE collaboration_cases
                SET version = ?, status = ?, updated_at = ?
                WHERE tenant_id = ? AND case_id = ?
                """,
                (sequence, next_status, now.isoformat(), tenant_id, case_id),
            )
            connection.commit()
        return CaseEvent(
            event_id=event_id,
            tenant_id=tenant_id,
            case_id=case_id,
            sequence=sequence,
            index_id=index_id,
            event_type=event_type,
            actor_role=actor_role,
            requirement_id=requirement_id,
            idempotency_key=idempotency_key,
            payload=payload,
            occurred_at=now,
        )

    def events(self, tenant_id: str, case_id: str) -> list[CaseEvent]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM case_events
                WHERE tenant_id = ? AND case_id = ?
                ORDER BY sequence
                """,
                (tenant_id, case_id),
            ).fetchall()
        return [self._event_from_row(row) for row in rows]

    def enqueue_task(
        self,
        *,
        tenant_id: str,
        case_id: str,
        index_id: str,
        task_type: TaskType,
        actor_role: ActorRole,
        idempotency_key: str,
        payload: dict[str, Any],
        requirement_id: str | None = None,
        max_attempts: int = 5,
        available_at: datetime | None = None,
    ) -> CollaborationTask:
        """Publish one durable task; duplicate delivery returns the original task."""

        if actor_role != TASK_ACTORS[task_type]:
            raise CollaborationError(
                f"Task {task_type!r} must be assigned to {TASK_ACTORS[task_type]!r}"
            )
        if not 1 <= max_attempts <= 100:
            raise CollaborationError("max_attempts must be between 1 and 100")
        canonical = _canonical_json(payload)
        now = datetime.now(UTC)
        ready_at = available_at or now
        if ready_at.tzinfo is None:
            raise CollaborationError("available_at must be timezone-aware")
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND idempotency_key = ?
                """,
                (tenant_id, idempotency_key),
            ).fetchone()
            if duplicate is not None:
                task = self._task_from_row(duplicate)
                if (
                    task.case_id != case_id
                    or task.index_id != index_id
                    or task.task_type != task_type
                    or task.actor_role != actor_role
                    or task.requirement_id != requirement_id
                    or task.max_attempts != max_attempts
                    or _canonical_json(task.payload) != canonical
                ):
                    connection.rollback()
                    raise IdempotencyConflictError(
                        "Idempotency key was reused with different task content"
                    )
                connection.commit()
                return task
            case_row = connection.execute(
                "SELECT * FROM collaboration_cases WHERE tenant_id = ? AND case_id = ?",
                (tenant_id, case_id),
            ).fetchone()
            if case_row is None:
                connection.rollback()
                raise CaseNotFoundError(case_id)
            case = self._case_from_row(case_row)
            if case.index_id != index_id:
                connection.rollback()
                raise IndexIdentityMismatchError(
                    f"Task index {index_id!r} does not match case index {case.index_id!r}"
                )
            if case.status == "resolved":
                connection.rollback()
                raise ResolutionConflictError("Cannot enqueue work for a resolved case")
            task_id = uuid4().hex
            connection.execute(
                """
                INSERT INTO collaboration_tasks
                (task_id, tenant_id, case_id, requirement_id, index_id, task_type,
                 actor_role, status, payload_json, idempotency_key, attempts,
                 max_attempts, available_at, lease_owner, lease_until, last_error,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, 0, ?, ?, NULL, NULL,
                        NULL, ?, ?)
                """,
                (
                    task_id,
                    tenant_id,
                    case_id,
                    requirement_id,
                    index_id,
                    task_type,
                    actor_role,
                    canonical,
                    idempotency_key,
                    max_attempts,
                    ready_at.isoformat(),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            row = connection.execute(
                "SELECT * FROM collaboration_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            connection.commit()
        if row is None:  # pragma: no cover - protected by the transaction
            raise CollaborationError("Task insert did not return a row")
        return self._task_from_row(row)

    def claim_task(
        self,
        *,
        tenant_id: str,
        actor_role: ActorRole,
        worker_id: str,
        lease_seconds: float = 30.0,
    ) -> CollaborationTask | None:
        """Atomically lease the oldest available task for one bounded Agent role."""

        if lease_seconds <= 0:
            raise CollaborationError("lease_seconds must be positive")
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                UPDATE collaboration_tasks
                SET status = 'dead_letter', lease_owner = NULL, lease_until = NULL,
                    last_error = COALESCE(last_error, 'lease_expired_after_max_attempts'),
                    updated_at = ?
                WHERE tenant_id = ? AND actor_role = ? AND status = 'leased'
                  AND lease_until <= ? AND attempts >= max_attempts
                """,
                (now.isoformat(), tenant_id, actor_role, now.isoformat()),
            )
            row = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND actor_role = ? AND attempts < max_attempts
                  AND (
                    (status = 'queued' AND available_at <= ?)
                    OR (status = 'leased' AND lease_until <= ?)
                  )
                ORDER BY available_at, created_at, task_id
                LIMIT 1
                """,
                (tenant_id, actor_role, now.isoformat(), now.isoformat()),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            connection.execute(
                """
                UPDATE collaboration_tasks
                SET status = 'leased', lease_owner = ?, lease_until = ?,
                    attempts = attempts + 1, updated_at = ?
                WHERE task_id = ?
                """,
                (worker_id, lease_until.isoformat(), now.isoformat(), row["task_id"]),
            )
            claimed = connection.execute(
                "SELECT * FROM collaboration_tasks WHERE task_id = ?",
                (row["task_id"],),
            ).fetchone()
            connection.commit()
        if claimed is None:  # pragma: no cover - protected by the transaction
            raise CollaborationError("Claimed task disappeared")
        return self._task_from_row(claimed)

    def complete_task(
        self, *, tenant_id: str, task_id: str, worker_id: str
    ) -> CollaborationTask:
        """Acknowledge work only when the caller still owns the active lease."""

        now = datetime.now(UTC)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
            self._require_task_lease(row, worker_id=worker_id, now=now)
            connection.execute(
                """
                UPDATE collaboration_tasks
                SET status = 'completed', lease_owner = NULL, lease_until = NULL,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (now.isoformat(), task_id),
            )
            completed = connection.execute(
                "SELECT * FROM collaboration_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            connection.commit()
        if completed is None:  # pragma: no cover - protected by the transaction
            raise CollaborationError("Completed task disappeared")
        return self._task_from_row(completed)

    def renew_task_lease(
        self,
        *,
        tenant_id: str,
        task_id: str,
        worker_id: str,
        lease_seconds: float = 30.0,
    ) -> CollaborationTask:
        """Extend a live lease while a slow model or tool call is still running."""

        if lease_seconds <= 0:
            raise CollaborationError("lease_seconds must be positive")
        now = datetime.now(UTC)
        lease_until = now + timedelta(seconds=lease_seconds)
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
            self._require_task_lease(row, worker_id=worker_id, now=now)
            connection.execute(
                """
                UPDATE collaboration_tasks
                SET lease_until = ?, updated_at = ? WHERE task_id = ?
                """,
                (lease_until.isoformat(), now.isoformat(), task_id),
            )
            renewed = connection.execute(
                "SELECT * FROM collaboration_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            connection.commit()
        if renewed is None:  # pragma: no cover - protected by the transaction
            raise CollaborationError("Renewed task disappeared")
        return self._task_from_row(renewed)

    def retry_task(
        self,
        *,
        tenant_id: str,
        task_id: str,
        worker_id: str,
        error: str,
        delay_seconds: float = 0.0,
    ) -> CollaborationTask:
        """Release failed work for retry, or dead-letter it after the attempt limit."""

        if delay_seconds < 0:
            raise CollaborationError("delay_seconds cannot be negative")
        now = datetime.now(UTC)
        available_at = now + timedelta(seconds=delay_seconds)
        error = error[:1000]
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
            self._require_task_lease(row, worker_id=worker_id, now=now)
            next_status = "dead_letter" if row["attempts"] >= row["max_attempts"] else "queued"
            connection.execute(
                """
                UPDATE collaboration_tasks
                SET status = ?, available_at = ?, lease_owner = NULL,
                    lease_until = NULL, last_error = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (
                    next_status,
                    available_at.isoformat(),
                    error,
                    now.isoformat(),
                    task_id,
                ),
            )
            retried = connection.execute(
                "SELECT * FROM collaboration_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            connection.commit()
        if retried is None:  # pragma: no cover - protected by the transaction
            raise CollaborationError("Retried task disappeared")
        return self._task_from_row(retried)

    def get_task(self, tenant_id: str, task_id: str) -> CollaborationTask | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT * FROM collaboration_tasks
                WHERE tenant_id = ? AND task_id = ?
                """,
                (tenant_id, task_id),
            ).fetchone()
        return self._task_from_row(row) if row is not None else None

    def tasks(
        self, tenant_id: str, case_id: str | None = None
    ) -> list[CollaborationTask]:
        with closing(self._connect()) as connection:
            if case_id is None:
                rows = connection.execute(
                    """
                    SELECT * FROM collaboration_tasks
                    WHERE tenant_id = ? ORDER BY created_at, task_id
                    """,
                    (tenant_id,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT * FROM collaboration_tasks
                    WHERE tenant_id = ? AND case_id = ? ORDER BY created_at, task_id
                    """,
                    (tenant_id, case_id),
                ).fetchall()
        return [self._task_from_row(row) for row in rows]

    @staticmethod
    def _require_task_lease(
        row: sqlite3.Row | None, *, worker_id: str, now: datetime
    ) -> None:
        if row is None:
            raise CaseNotFoundError("Task not found")
        lease_until = (
            datetime.fromisoformat(row["lease_until"])
            if row["lease_until"] is not None
            else None
        )
        if (
            row["status"] != "leased"
            or row["lease_owner"] != worker_id
            or lease_until is None
            or lease_until <= now
        ):
            raise TaskLeaseConflictError("Worker does not own an active task lease")

    @staticmethod
    def _case_from_row(row: sqlite3.Row) -> CollaborationCase:
        return CollaborationCase(
            tenant_id=row["tenant_id"],
            case_id=row["case_id"],
            index_id=row["index_id"],
            version=row["version"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> CaseEvent:
        return CaseEvent(
            event_id=row["event_id"],
            tenant_id=row["tenant_id"],
            case_id=row["case_id"],
            sequence=row["sequence"],
            index_id=row["index_id"],
            event_type=row["event_type"],
            actor_role=row["actor_role"],
            requirement_id=row["requirement_id"],
            idempotency_key=row["idempotency_key"],
            payload=json.loads(row["payload_json"]),
            occurred_at=datetime.fromisoformat(row["occurred_at"]),
        )

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> CollaborationTask:
        return CollaborationTask(
            task_id=row["task_id"],
            tenant_id=row["tenant_id"],
            case_id=row["case_id"],
            requirement_id=row["requirement_id"],
            index_id=row["index_id"],
            task_type=row["task_type"],
            actor_role=row["actor_role"],
            status=row["status"],
            payload=json.loads(row["payload_json"]),
            idempotency_key=row["idempotency_key"],
            attempts=row["attempts"],
            max_attempts=row["max_attempts"],
            available_at=datetime.fromisoformat(row["available_at"]),
            lease_owner=row["lease_owner"],
            lease_until=(
                datetime.fromisoformat(row["lease_until"])
                if row["lease_until"] is not None
                else None
            ),
            last_error=row["last_error"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
