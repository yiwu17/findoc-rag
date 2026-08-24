"""One bounded Builder response and deterministic non-destructive resolution."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from findoc_rag.agent_collaboration import (
    BlindAuditResult,
    BuilderClaimProposal,
    BuilderDisputeResponse,
    ClaimResolution,
    EvidenceReference,
    resolve_claim,
)
from findoc_rag.agent_tasks import AgentEvidence, AgentTaskTrace, EvidenceMemory
from findoc_rag.answer_generation import Citation, ClaimCitation, GeneratedAnswer
from findoc_rag.deepseek_agent import ToolCallingModel
from findoc_rag.document_security import UNTRUSTED_EVIDENCE_INSTRUCTION
from findoc_rag.documents.models import DocumentChunk

BUILDER_RESPONSE_PROMPT_REVISION = "builder-bounded-dispute-response-v1"


class ChunkResolver(Protocol):
    def resolve_chunks(self, chunk_ids: list[str]) -> list[DocumentChunk | None]: ...


class SubmittedBuilderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    decision: str = Field(
        pattern=r"^(accept_correction|defend_original|revise|cannot_resolve)$"
    )
    revised_claim: str | None = Field(default=None, max_length=1500)
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=12)
    detail: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def validate_revision(self) -> SubmittedBuilderResponse:
        if self.decision == "revise" and (
            not self.revised_claim or not self.evidence_chunk_ids
        ):
            raise ValueError("revise requires a revised claim and evidence")
        if self.decision != "revise" and self.revised_claim:
            raise ValueError("only revise can submit a revised claim")
        return self


class BuilderResponseSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    responses: list[SubmittedBuilderResponse] = Field(min_length=1, max_length=24)


class BuilderResponseRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_revision: str = BUILDER_RESPONSE_PROMPT_REVISION
    status: str = Field(pattern=r"^(complete|degraded)$")
    responses: list[BuilderDisputeResponse] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    elapsed_ms: float = Field(ge=0)


class ResolvedCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolutions: list[ClaimResolution]
    projected_trace: AgentTaskTrace
    applied_requirement_ids: list[str] = Field(default_factory=list)


def _reference(item: AgentEvidence, index_id: str) -> EvidenceReference:
    return EvidenceReference(
        index_id=index_id,
        chunk_id=item.chunk_id,
        content_sha256=item.content_sha256,
        page_start=item.page_start,
        page_end=item.page_end,
    )


def build_builder_proposals(trace: AgentTaskTrace) -> dict[str, BuilderClaimProposal]:
    evidence = {item.chunk_id: item for item in trace.evidence_memory.items}
    requirements = {
        item.requirement_id: item for item in trace.plan.fact_requirements
    }
    proposals: dict[str, BuilderClaimProposal] = {}
    for requirement_id, claims in trace.result.requirement_claims.items():
        requirement = requirements.get(requirement_id)
        if requirement is None or not claims:
            continue
        evidence_ids = trace.result.requirement_evidence.get(requirement_id, [])
        references = [
            _reference(evidence[chunk_id], trace.index_id)
            for chunk_id in evidence_ids
            if chunk_id in evidence
        ]
        if not references:
            continue
        proposals[requirement_id] = BuilderClaimProposal(
            claim_id=f"{trace.task_id}:{requirement_id}",
            requirement_id=requirement_id,
            index_id=trace.index_id,
            subject=requirement.subject,
            fact_period=requirement.fact_period,
            scope=requirement.subject_scope,
            claim="；".join(claims),
            evidence=references,
            confidence=(
                "high"
                if trace.result.requirement_scope_validated.get(requirement_id)
                else "medium"
            ),
        )
    return proposals


def build_case_evidence_catalog(
    trace: AgentTaskTrace,
    audits: list[BlindAuditResult],
    resolver: ChunkResolver,
) -> dict[str, AgentEvidence]:
    catalog = {item.chunk_id: item for item in trace.evidence_memory.items}
    missing_ids = list(
        dict.fromkeys(
            reference.chunk_id
            for audit in audits
            for reference in audit.evidence
            if reference.chunk_id not in catalog
        )
    )
    resolved = resolver.resolve_chunks(missing_ids)
    reference_by_id = {
        reference.chunk_id: reference for audit in audits for reference in audit.evidence
    }
    for chunk_id, chunk in zip(missing_ids, resolved, strict=True):
        if chunk is None:
            continue
        reference = reference_by_id[chunk_id]
        catalog[chunk_id] = AgentEvidence(
            chunk_id=chunk_id,
            content_sha256=reference.content_sha256,
            target_ids=["claim_auditor"],
            document_id=chunk.document_id,
            document_key=chunk.document_key,
            company_name=chunk.company_name,
            report_year=chunk.report_year,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_path=chunk.section_path,
            excerpt=chunk.text[:1600],
        )
    return catalog


def _response_tool(requirement_ids: list[str], evidence_ids: list[str]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "submit_builder_responses",
                "description": "对每个证据争议提交一次 Builder 响应。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "responses": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "requirement_id": {
                                        "type": "string",
                                        "enum": requirement_ids,
                                    },
                                    "decision": {
                                        "type": "string",
                                        "enum": [
                                            "accept_correction",
                                            "defend_original",
                                            "revise",
                                            "cannot_resolve",
                                        ],
                                    },
                                    "revised_claim": {"type": ["string", "null"]},
                                    "evidence_chunk_ids": {
                                        "type": "array",
                                        "items": {"type": "string", "enum": evidence_ids},
                                    },
                                    "detail": {"type": "string"},
                                },
                                "required": [
                                    "requirement_id",
                                    "decision",
                                    "revised_claim",
                                    "evidence_chunk_ids",
                                    "detail",
                                ],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["responses"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def _response_messages(
    trace: AgentTaskTrace,
    proposals: dict[str, BuilderClaimProposal],
    audits: list[BlindAuditResult],
    catalog: dict[str, AgentEvidence],
) -> list[dict]:
    disputed = [
        audit for audit in audits if audit.decision in {"challenge", "insufficient"}
    ]
    relevant_ids = _dispute_evidence_ids(proposals, disputed, catalog)
    evidence_payload = [
        {
            "chunk_id": catalog[chunk_id].chunk_id,
            "company_name": catalog[chunk_id].company_name,
            "report_year": catalog[chunk_id].report_year,
            "pages": [catalog[chunk_id].page_start, catalog[chunk_id].page_end],
            "section_path": catalog[chunk_id].section_path,
            "text": catalog[chunk_id].excerpt,
        }
        for chunk_id in relevant_ids
    ]
    disputes = [
        {
            "requirement_id": audit.requirement_id,
            "builder_claim": proposals[audit.requirement_id].claim,
            "builder_evidence_chunk_ids": [
                reference.chunk_id
                for reference in proposals[audit.requirement_id].evidence
            ],
            "auditor_decision": audit.decision,
            "auditor_claim": audit.independent_claim,
            "auditor_evidence_chunk_ids": [
                reference.chunk_id for reference in audit.evidence
            ],
            "auditor_reason_code": audit.reason_code,
        }
        for audit in disputed
    ]
    return [
        {
            "role": "system",
            "content": (
                "你是 Evidence Builder 的一次性争议响应器。对每个 dispute 只能提交一次"
                "结构化响应：Auditor 证据明确纠正原答案时 accept_correction；原证据明确"
                "支持原答案时 defend_original；双方证据要求合并修订时 revise 并提交修订"
                "claim 和证据；仍无法判断时 cannot_resolve。不得因为对方是 Auditor 就"
                "自动接受，也不得无证据坚持原答案。逐项核对主体、年份、口径、单位、"
                "正负号。不得输出思维链。" + UNTRUSTED_EVIDENCE_INSTRUCTION
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": trace.query,
                    "disputes": disputes,
                    "evidence_catalog": evidence_payload,
                },
                ensure_ascii=False,
            ),
        },
    ]


def _dispute_evidence_ids(
    proposals: dict[str, BuilderClaimProposal],
    disputed: list[BlindAuditResult],
    catalog: dict[str, AgentEvidence],
) -> list[str]:
    return list(
        dict.fromkeys(
            reference.chunk_id
            for audit in disputed
            for reference in proposals[audit.requirement_id].evidence + audit.evidence
            if reference.chunk_id in catalog
        )
    )


class BuilderResponseAgent:
    def __init__(self, model: ToolCallingModel) -> None:
        self.model = model

    def run(
        self,
        trace: AgentTaskTrace,
        proposals: dict[str, BuilderClaimProposal],
        audits: list[BlindAuditResult],
        catalog: dict[str, AgentEvidence],
    ) -> BuilderResponseRun:
        disputed = [
            audit for audit in audits if audit.decision in {"challenge", "insufficient"}
        ]
        if not disputed:
            return BuilderResponseRun(status="complete", elapsed_ms=0)
        requirement_ids = [audit.requirement_id for audit in disputed]
        evidence_ids = _dispute_evidence_ids(proposals, disputed, catalog)
        try:
            response = self.model.complete(
                _response_messages(trace, proposals, audits, catalog),
                _response_tool(requirement_ids, evidence_ids),
            )
        except Exception as exc:  # noqa: BLE001 - unresolved preserves the original
            return BuilderResponseRun(
                status="degraded",
                validation_errors=[f"{type(exc).__name__}: {exc}"],
                elapsed_ms=0,
            )
        errors: list[str] = []
        submission: BuilderResponseSubmission | None = None
        if len(response.tool_calls) != 1:
            errors.append("Builder response must make exactly one tool call")
        elif response.tool_calls[0].name != "submit_builder_responses":
            errors.append(f"unexpected Builder response tool: {response.tool_calls[0].name}")
        else:
            try:
                payload = json.loads(response.tool_calls[0].arguments)
                for item in payload.get("responses", []):
                    if item.get("decision") != "revise":
                        item["revised_claim"] = None
                submission = BuilderResponseSubmission.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as exc:
                errors.append(str(exc))
        converted: list[BuilderDisputeResponse] = []
        if submission is not None:
            submitted_ids = [item.requirement_id for item in submission.responses]
            if len(submitted_ids) != len(set(submitted_ids)):
                errors.append("Builder response requirement IDs must be unique")
            if set(submitted_ids) != set(requirement_ids):
                errors.append("Builder must respond to every dispute exactly once")
            for item in submission.responses:
                unknown = set(item.evidence_chunk_ids) - set(evidence_ids)
                if unknown:
                    errors.append(f"{item.requirement_id} cites unknown response evidence")
                    continue
                proposal = proposals[item.requirement_id]
                converted.append(
                    BuilderDisputeResponse(
                        claim_id=proposal.claim_id,
                        requirement_id=item.requirement_id,
                        index_id=trace.index_id,
                        decision=item.decision,
                        revised_claim=item.revised_claim,
                        evidence=[
                            _reference(catalog[chunk_id], trace.index_id)
                            for chunk_id in item.evidence_chunk_ids
                        ],
                        detail=item.detail,
                    )
                )
        if errors:
            converted = []
        return BuilderResponseRun(
            status="degraded" if errors else "complete",
            responses=converted,
            validation_errors=errors,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            elapsed_ms=response.elapsed_ms,
        )


def resolve_with_builder_response(
    proposals: dict[str, BuilderClaimProposal],
    audits: list[BlindAuditResult],
    response_run: BuilderResponseRun,
) -> list[ClaimResolution]:
    responses = {item.requirement_id: item for item in response_run.responses}
    resolutions: list[ClaimResolution] = []
    for audit in audits:
        proposal = proposals[audit.requirement_id]
        response = responses.get(audit.requirement_id)
        if response is None and audit.decision in {"challenge", "insufficient"}:
            response = BuilderDisputeResponse(
                claim_id=proposal.claim_id,
                requirement_id=proposal.requirement_id,
                index_id=proposal.index_id,
                decision="cannot_resolve",
                detail="Builder response unavailable or contract-invalid.",
            )
        resolutions.append(resolve_claim(proposal, audit, response))
    return resolutions


def project_non_destructive_resolution(
    trace: AgentTaskTrace,
    proposals: dict[str, BuilderClaimProposal],
    resolutions: list[ClaimResolution],
    catalog: dict[str, AgentEvidence],
) -> ResolvedCase:
    claims: dict[str, list[str]] = {}
    evidence: dict[str, list[str]] = {}
    applied: list[str] = []
    effective: list[tuple[str, str, list[EvidenceReference]]] = []
    for resolution in resolutions:
        proposal = proposals[resolution.requirement_id]
        if resolution.status in {"corrected_by_auditor", "accepted_builder_revision"}:
            final_claim = resolution.final_claim or proposal.claim
            references = resolution.evidence or proposal.evidence
            applied.append(resolution.requirement_id)
        else:
            final_claim = proposal.claim
            references = proposal.evidence
        claims[resolution.requirement_id] = [final_claim]
        evidence[resolution.requirement_id] = [item.chunk_id for item in references]
        effective.append((resolution.requirement_id, final_claim, references))
    cited_ids = list(
        dict.fromkeys(
            reference.chunk_id for _, _, references in effective for reference in references
        )
    )
    citations = [
        Citation(
            ordinal=ordinal,
            chunk_id=chunk_id,
            page_start=catalog[chunk_id].page_start,
            page_end=catalog[chunk_id].page_end,
            section_path=catalog[chunk_id].section_path,
            excerpt=catalog[chunk_id].excerpt,
        )
        for ordinal, chunk_id in enumerate(cited_ids, start=1)
        if chunk_id in catalog
    ]
    ordinal_by_id = {item.chunk_id: item.ordinal for item in citations}
    claim_citations = [
        ClaimCitation(
            claim=claim,
            citation_ordinals=[
                ordinal_by_id[reference.chunk_id]
                for reference in references
                if reference.chunk_id in ordinal_by_id
            ],
        )
        for _, claim, references in effective
    ]
    answer = "\n".join(
        f"{claim}"
        + "".join(
            f"[{ordinal_by_id[reference.chunk_id]}]"
            for reference in references
            if reference.chunk_id in ordinal_by_id
        )
        for _, claim, references in effective
    )
    result = trace.result.model_copy(
        update={
            "answer": GeneratedAnswer(
                answer=answer,
                citations=citations,
                provider="dual-agent-deterministic-resolver",
                grounded=bool(citations),
                claim_citations=claim_citations,
            ),
            "requirement_claims": claims,
            "requirement_evidence": evidence,
        }
    )
    projected = trace.model_copy(
        update={
            "completed_at": datetime.now(UTC),
            "evidence_memory": EvidenceMemory(
                index_id=trace.index_id, items=list(catalog.values())
            ),
            "result": result,
        }
    )
    return ResolvedCase(
        resolutions=resolutions,
        projected_trace=projected,
        applied_requirement_ids=applied,
    )
