"""Independent evidence retrieval and blind claim construction for Agent 2."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from findoc_rag.agent_collaboration import BlindAuditResult, EvidenceReference
from findoc_rag.agent_tasks import (
    AgentEvidence,
    AgentSearchBackend,
    AgentTaskTrace,
    FactEvidenceType,
    FactSubjectScope,
)
from findoc_rag.deepseek_agent import ToolCallingModel
from findoc_rag.document_security import UNTRUSTED_EVIDENCE_INSTRUCTION
from findoc_rag.indexing import SearchFilters, SearchHit
from findoc_rag.service import SearchRequest

AUDITOR_PROMPT_REVISION = "independent-claim-auditor-v1"
AUDITOR_RETRIEVAL_REVISION = "blind-requirement-search-v1"
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?%?")
SPACE_PATTERN = re.compile(r"\s+")
UNIT_PATTERN = re.compile(r"(?:万亿元|千万元|百万元|亿元|万元|千元|元|个百分点|基点|BP|bp)")
CLAIM_CHARACTER_PATTERN = re.compile(r"[\u3400-\u9fffA-Za-z0-9%+.-]")
CLAIM_YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20|21)\d{2}(?!\d)")
CLAIM_AMOUNT_PATTERN = re.compile(
    r"(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>万亿元|千万元|百万元|亿元|万元|千元|元)"
)
CLAIM_PERCENT_PATTERN = re.compile(
    r"(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>个百分点|基点|BP|bp|%)"
)
CLAIM_PLAIN_NUMBER_PATTERN = re.compile(r"(?<!\d)[-+]?\d[\d,]*(?:\.\d+)?(?!\d)")
AMOUNT_FACTORS = {
    "万亿元": Decimal(1000000000000),
    "亿元": Decimal(100000000),
    "千万元": Decimal(10000000),
    "百万元": Decimal(1000000),
    "万元": Decimal(10000),
    "千元": Decimal(1000),
    "元": Decimal(1),
}


class IndependentAuditError(RuntimeError):
    """The blind Auditor could not produce a contract-valid result."""


class BlindFactRequirement(BaseModel):
    """Case Board view with Builder candidate evidence deliberately removed."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    description: str = Field(min_length=1, max_length=300)
    subject: str | None = Field(default=None, max_length=100)
    subject_scope: FactSubjectScope = "unspecified"
    fact_period: str | None = Field(default=None, max_length=50)
    evidence_type: FactEvidenceType = "other"


class IndependentAuditRequest(BaseModel):
    """The complete pre-comparison envelope visible to Agent 2."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    query: str = Field(min_length=1, max_length=2000)
    index_id: str
    document_scope: SearchFilters
    requirements: list[BlindFactRequirement] = Field(min_length=1, max_length=24)

    @classmethod
    def from_trace(cls, trace: AgentTaskTrace) -> IndependentAuditRequest:
        return cls(
            task_id=trace.task_id,
            query=trace.query,
            index_id=trace.index_id,
            document_scope=trace.plan.document_scope or SearchFilters(),
            requirements=[
                BlindFactRequirement(
                    requirement_id=requirement.requirement_id,
                    description=blind_requirement_text(
                        requirement.description, requirement.fact_period
                    ),
                    subject=requirement.subject,
                    subject_scope=requirement.subject_scope,
                    fact_period=requirement.fact_period,
                    evidence_type=requirement.evidence_type,
                )
                for requirement in trace.plan.fact_requirements
            ],
        )


class IndependentEvidencePacket(BaseModel):
    """Evidence retrieved without Builder claims or Builder evidence IDs."""

    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    index_id: str
    query: str = Field(min_length=1, max_length=2000)
    retrieval_trace_id: str
    evidence: list[AgentEvidence] = Field(default_factory=list, max_length=12)
    elapsed_ms: float = Field(ge=0)


class IndependentEvidenceBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: str = AUDITOR_RETRIEVAL_REVISION
    index_id: str
    packets: list[IndependentEvidencePacket]


class IndependentFactSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str = Field(pattern=r"^r[1-9]\d*$")
    status: Literal["claim", "insufficient"]
    claim: str | None = Field(default=None, max_length=1500)
    evidence_chunk_ids: list[str] = Field(default_factory=list, max_length=5)
    reason_code: str = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_claim_proof(self) -> IndependentFactSubmission:
        if self.status == "claim" and (not self.claim or not self.evidence_chunk_ids):
            raise ValueError("independent claim requires text and evidence")
        if self.status == "insufficient" and (self.claim or self.evidence_chunk_ids):
            raise ValueError("insufficient result cannot carry an unverified claim")
        return self


class IndependentAuditSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    facts: list[IndependentFactSubmission] = Field(min_length=1, max_length=24)


class IndependentAuditRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_revision: str = AUDITOR_PROMPT_REVISION
    index_id: str
    evidence_batch: IndependentEvidenceBatch
    submission: IndependentAuditSubmission | None = None
    status: Literal["complete", "degraded"]
    validation_errors: list[str] = Field(default_factory=list)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    model_elapsed_ms: float = Field(ge=0)


def _chunk_digest(hit: SearchHit) -> str:
    return hashlib.sha256(hit.chunk.model_dump_json().encode("utf-8")).hexdigest()


def _as_evidence(hit: SearchHit, *, requirement_id: str) -> AgentEvidence:
    return AgentEvidence(
        chunk_id=hit.chunk.chunk_id,
        content_sha256=_chunk_digest(hit),
        target_ids=[requirement_id],
        document_id=hit.chunk.document_id,
        document_key=hit.chunk.document_key,
        company_name=hit.chunk.company_name,
        report_year=hit.chunk.report_year,
        page_start=hit.chunk.page_start,
        page_end=hit.chunk.page_end,
        section_path=hit.chunk.section_path,
        excerpt=hit.chunk.text[:1600],
    )


def blind_requirement_text(description: str, fact_period: str | None) -> str:
    """Remove answer-like quantities while retaining the atomic obligation."""

    period_numbers = set(NUMBER_PATTERN.findall(fact_period or ""))

    def replace_number(match: re.Match[str]) -> str:
        return match.group() if match.group() in period_numbers else " "

    sanitized = NUMBER_PATTERN.sub(replace_number, description)
    sanitized = UNIT_PATTERN.sub(" ", sanitized)
    return SPACE_PATTERN.sub(" ", sanitized).strip(" ，,。；;：:")


def build_independent_audit_query(
    request: IndependentAuditRequest, requirement_id: str
) -> str:
    """Build a query without reading result claims or result evidence bindings."""

    requirement = next(
        item for item in request.requirements if item.requirement_id == requirement_id
    )
    parts = [
        requirement.description,
        requirement.subject or "",
        requirement.fact_period or "",
        {
            "table_value": "年报 表格 指标",
            "narrative": "年报 正文",
            "audit_risk": "关键审计事项 风险",
            "audit_response": "关键审计事项 审计应对",
            "accounting_policy": "会计政策",
            "other": "年报",
        }[requirement.evidence_type],
    ]
    query = SPACE_PATTERN.sub(" ", " ".join(part for part in parts if part)).strip()
    return query or request.query


class IndependentEvidenceRetriever:
    """A separate evidence path that never consumes Builder claims or citations."""

    def __init__(
        self,
        backend: AgentSearchBackend,
        *,
        top_k: int = 5,
        candidate_k: int = 15,
        mode: Literal["lexical", "dense", "hybrid"] = "lexical",
    ) -> None:
        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        self.backend = backend
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.mode = mode

    def retrieve(self, request: IndependentAuditRequest) -> IndependentEvidenceBatch:
        if request.index_id != self.backend.manifest.index_id:
            raise IndependentAuditError("Auditor backend is not pinned to the case index")
        packets: list[IndependentEvidencePacket] = []
        for requirement in request.requirements:
            query = build_independent_audit_query(request, requirement.requirement_id)
            started = perf_counter()
            response = self.backend.search(
                SearchRequest(
                    query=query,
                    mode=self.mode,
                    top_k=self.top_k,
                    candidate_k=self.candidate_k,
                    rerank=False,
                    filters=request.document_scope,
                    scope_routing=True,
                    adaptive_candidate_budget=False,
                ),
                request_id=(
                    f"audit-{request.task_id}-{requirement.requirement_id}-{uuid4().hex[:8]}"
                ),
            )
            if response.index_id != request.index_id:
                raise IndependentAuditError("Retrieval response changed the pinned index")
            packets.append(
                IndependentEvidencePacket(
                    requirement_id=requirement.requirement_id,
                    index_id=response.index_id,
                    query=query,
                    retrieval_trace_id=response.trace_id,
                    evidence=[
                        _as_evidence(hit, requirement_id=requirement.requirement_id)
                        for hit in response.hits
                    ],
                    elapsed_ms=(perf_counter() - started) * 1000,
                )
            )
        return IndependentEvidenceBatch(index_id=request.index_id, packets=packets)


def _audit_tool(requirement_ids: list[str], evidence_ids: list[str]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "submit_independent_claims",
                "description": "提交独立取证得到的逐事实答案；证据不足则逐项标记。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "facts": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "requirement_id": {
                                        "type": "string",
                                        "enum": requirement_ids,
                                    },
                                    "status": {
                                        "type": "string",
                                        "enum": ["claim", "insufficient"],
                                    },
                                    "claim": {"type": ["string", "null"]},
                                    "evidence_chunk_ids": {
                                        "type": "array",
                                        "items": {"type": "string", "enum": evidence_ids},
                                    },
                                    "reason_code": {"type": "string"},
                                },
                                "required": [
                                    "requirement_id",
                                    "status",
                                    "claim",
                                    "evidence_chunk_ids",
                                    "reason_code",
                                ],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["facts"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def _audit_messages(
    request: IndependentAuditRequest, batch: IndependentEvidenceBatch
) -> list[dict]:
    requirements = []
    for requirement in request.requirements:
        requirements.append(
            {
                "requirement_id": requirement.requirement_id,
                "description": requirement.description,
                "subject": requirement.subject,
                "subject_scope": requirement.subject_scope,
                "fact_period": requirement.fact_period,
                "evidence_type": requirement.evidence_type,
            }
        )
    evidence_catalog = {
        item.chunk_id: {
            "chunk_id": item.chunk_id,
            "company_name": item.company_name,
            "report_year": item.report_year,
            "pages": [item.page_start, item.page_end],
            "section_path": item.section_path,
            "text": item.excerpt,
        }
        for packet in batch.packets
        for item in packet.evidence
    }
    packet_bindings = [
        {
            "requirement_id": packet.requirement_id,
            "evidence_chunk_ids": [item.chunk_id for item in packet.evidence],
        }
        for packet in batch.packets
    ]
    return [
        {
            "role": "system",
            "content": (
                "你是独立 Claim Auditor。你看不到 Evidence Builder 的答案、推理过程和"
                "引用，只能根据原始任务、去除答案数值后的 requirement 以及你独立检索"
                "到的证据生成候选 claim。逐项检查主体、年份、口径、单位和正负号。"
                "证据不足时提交 insufficient，禁止猜测。不得输出思维链。"
                + UNTRUSTED_EVIDENCE_INSTRUCTION
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": request.query,
                    "requirements": requirements,
                    "evidence_catalog": list(evidence_catalog.values()),
                    "requirement_evidence_bindings": packet_bindings,
                },
                ensure_ascii=False,
            ),
        },
    ]


class IndependentClaimAuditor:
    """Retrieve first, then generate claims in a context isolated from Builder output."""

    def __init__(self, retriever: IndependentEvidenceRetriever, model: ToolCallingModel) -> None:
        self.retriever = retriever
        self.model = model

    def run(self, trace: AgentTaskTrace) -> IndependentAuditRun:
        request = IndependentAuditRequest.from_trace(trace)
        batch = self.retriever.retrieve(request)
        requirement_ids = [item.requirement_id for item in request.requirements]
        evidence_ids = list(
            dict.fromkeys(
                item.chunk_id for packet in batch.packets for item in packet.evidence
            )
        )
        try:
            response = self.model.complete(
                _audit_messages(request, batch),
                _audit_tool(requirement_ids, evidence_ids),
            )
        except Exception as exc:  # noqa: BLE001 - degradation must preserve Builder output
            return IndependentAuditRun(
                index_id=trace.index_id,
                evidence_batch=batch,
                status="degraded",
                validation_errors=[f"{type(exc).__name__}: {exc}"],
                model_elapsed_ms=0,
            )
        errors: list[str] = []
        submission: IndependentAuditSubmission | None = None
        if len(response.tool_calls) != 1:
            errors.append("Auditor must make exactly one tool call")
        elif response.tool_calls[0].name != "submit_independent_claims":
            errors.append(f"unexpected Auditor tool: {response.tool_calls[0].name}")
        else:
            try:
                submission = IndependentAuditSubmission.model_validate_json(
                    response.tool_calls[0].arguments
                )
            except ValidationError as exc:
                errors.append(str(exc))
        if submission is not None:
            submitted_ids = [item.requirement_id for item in submission.facts]
            if len(submitted_ids) != len(set(submitted_ids)):
                errors.append("Auditor requirement IDs must be unique")
            if set(submitted_ids) != set(requirement_ids):
                errors.append("Auditor must classify every requirement exactly once")
            independent_evidence = {
                item.chunk_id for packet in batch.packets for item in packet.evidence
            }
            for fact in submission.facts:
                if any(
                    chunk_id not in independent_evidence
                    for chunk_id in fact.evidence_chunk_ids
                ):
                    errors.append(
                        f"{fact.requirement_id} cites outside the independent evidence batch"
                    )
        if errors:
            submission = None
        return IndependentAuditRun(
            index_id=trace.index_id,
            evidence_batch=batch,
            submission=submission,
            status="degraded" if errors else "complete",
            validation_errors=errors,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            model_elapsed_ms=response.elapsed_ms,
        )

    @staticmethod
    def blind_results(trace: AgentTaskTrace, run: IndependentAuditRun) -> list[BlindAuditResult]:
        """Compare only after the blind turn; disagreement becomes a challenge, not truth."""

        if run.status != "complete" or run.submission is None:
            return [
                BlindAuditResult(
                    claim_id=f"{trace.task_id}:{requirement.requirement_id}",
                    requirement_id=requirement.requirement_id,
                    index_id=trace.index_id,
                    decision="degraded",
                    reason_code="independent_auditor_degraded",
                    detail="; ".join(run.validation_errors)[:1000],
                )
                for requirement in trace.plan.fact_requirements
            ]
        independent_items = {
            item.chunk_id: item
            for packet in run.evidence_batch.packets
            for item in packet.evidence
        }
        results: list[BlindAuditResult] = []
        for fact in run.submission.facts:
            if fact.status == "insufficient":
                results.append(
                    BlindAuditResult(
                        claim_id=f"{trace.task_id}:{fact.requirement_id}",
                        requirement_id=fact.requirement_id,
                        index_id=trace.index_id,
                        decision="insufficient",
                        reason_code=fact.reason_code,
                    )
                )
                continue
            references = [
                EvidenceReference(
                    index_id=trace.index_id,
                    chunk_id=chunk_id,
                    content_sha256=independent_items[chunk_id].content_sha256,
                    page_start=independent_items[chunk_id].page_start,
                    page_end=independent_items[chunk_id].page_end,
                )
                for chunk_id in fact.evidence_chunk_ids
            ]
            builder_claim = "；".join(
                trace.result.requirement_claims.get(fact.requirement_id, [])
            )
            decision, reason_code = _compare_independent_claims(
                builder_claim, fact.claim or ""
            )
            results.append(
                BlindAuditResult(
                    claim_id=f"{trace.task_id}:{fact.requirement_id}",
                    requirement_id=fact.requirement_id,
                    index_id=trace.index_id,
                    decision=decision,
                    independent_claim=fact.claim,
                    evidence=references,
                    reason_code=reason_code or fact.reason_code,
                    detail=(
                        "Independent claim compared after the isolated model turn; "
                        "a challenge still requires one bounded Builder response."
                    ),
                )
            )
        return results


def _normalized_claim(value: str) -> str:
    return "".join(CLAIM_CHARACTER_PATTERN.findall(value)).lower()


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value.replace(",", "").lstrip("+"))
    except InvalidOperation:
        return None


def _numeric_facts(value: str) -> dict[str, set[Decimal | int]]:
    normalized = unicodedata.normalize("NFKC", value)
    masked = list(normalized)
    years: set[Decimal | int] = set()
    amounts: set[Decimal | int] = set()
    percentages: set[Decimal | int] = set()

    def mask(start: int, end: int) -> None:
        masked[start:end] = " " * (end - start)

    for match in CLAIM_YEAR_PATTERN.finditer(normalized):
        years.add(int(match.group()))
        mask(*match.span())
    working = "".join(masked)
    for match in CLAIM_AMOUNT_PATTERN.finditer(working):
        number = _decimal(match.group("number"))
        if number is not None:
            amounts.add(number * AMOUNT_FACTORS[match.group("unit")])
        mask(*match.span())
    working = "".join(masked)
    for match in CLAIM_PERCENT_PATTERN.finditer(working):
        number = _decimal(match.group("number"))
        if number is not None:
            percentages.add(
                number / 100
                if match.group("unit") in {"基点", "BP", "bp"}
                else number
            )
        mask(*match.span())
    plain: set[Decimal | int] = set()
    for match in CLAIM_PLAIN_NUMBER_PATTERN.finditer("".join(masked)):
        number = _decimal(match.group())
        if number is not None:
            plain.add(number)
    return {
        "years": years,
        "amounts": amounts,
        "percentages": percentages,
        "plain": plain,
    }


def _compare_independent_claims(
    builder_claim: str, independent_claim: str
) -> tuple[Literal["corroborate", "challenge", "insufficient"], str]:
    if not builder_claim:
        return "challenge", "builder_missing_required_claim"
    builder_normalized = _normalized_claim(builder_claim)
    auditor_normalized = _normalized_claim(independent_claim)
    if builder_normalized == auditor_normalized:
        return "corroborate", "independent_exact_match"
    builder_facts = _numeric_facts(builder_claim)
    auditor_facts = _numeric_facts(independent_claim)
    if (
        builder_facts["years"]
        and auditor_facts["years"]
        and builder_facts["years"].isdisjoint(auditor_facts["years"])
    ):
        return "challenge", "independent_period_disagreement"
    matched_numeric_type = False
    for fact_type in ("amounts", "percentages", "plain"):
        builder_values = builder_facts[fact_type]
        auditor_values = auditor_facts[fact_type]
        if builder_values and auditor_values:
            if builder_values.isdisjoint(auditor_values):
                return "challenge", f"independent_{fact_type}_disagreement"
            matched_numeric_type = True
    if matched_numeric_type:
        return "corroborate", "independent_numeric_overlap"
    builder_values = set().union(
        builder_facts["amounts"],
        builder_facts["percentages"],
        builder_facts["plain"],
    )
    auditor_values = set().union(
        auditor_facts["amounts"],
        auditor_facts["percentages"],
        auditor_facts["plain"],
    )
    if builder_values and auditor_values:
        return "challenge", "independent_numeric_type_disagreement"
    if builder_normalized in auditor_normalized or auditor_normalized in builder_normalized:
        return "corroborate", "independent_text_containment"
    return "insufficient", "semantic_dispute_requires_bounded_response"
