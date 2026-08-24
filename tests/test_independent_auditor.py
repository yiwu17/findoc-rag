import json
from datetime import UTC, datetime
from types import SimpleNamespace

from findoc_rag.agent_tasks import (
    AgentEvidence,
    AgentTaskPlan,
    AgentTaskResult,
    AgentTaskTrace,
    AtomicFactRequirement,
    EvidenceMemory,
    SufficiencyDecision,
)
from findoc_rag.answer_generation import GeneratedAnswer
from findoc_rag.builder_response import (
    BuilderResponseAgent,
    build_builder_proposals,
    build_case_evidence_catalog,
    project_non_destructive_resolution,
    resolve_with_builder_response,
)
from findoc_rag.deepseek_agent import ModelToolCall, ToolModelResponse
from findoc_rag.documents.models import BoundingBox, DocumentChunk, ElementReference
from findoc_rag.independent_auditor import (
    IndependentClaimAuditor,
    IndependentEvidenceRetriever,
    _compare_independent_claims,
    blind_requirement_text,
)
from findoc_rag.indexing import SearchFilters, SearchHit
from findoc_rag.service import SearchRequest, SearchResponse


def _hit(chunk_id: str = "chunk-independent", value: str = "100") -> SearchHit:
    text = f"甲公司2024年营业收入为{value}亿元。"
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-a",
        document_key="doc:a",
        chunk_index=0,
        text=text,
        section_path=["主要会计数据"],
        page_start=8,
        page_end=8,
        element_references=[
            ElementReference(
                element_id=f"element-{chunk_id}",
                page_number=8,
                bbox=BoundingBox(x0=0, y0=0, x1=1, y1=1),
            )
        ],
        character_count=len(text),
        estimated_token_count=len(text),
        company_name="甲公司",
        report_year=2024,
    )
    return SearchHit(rank=1, chunk=chunk, score=1.0)


class FakeBackend:
    def __init__(self) -> None:
        self.manifest = SimpleNamespace(index_id="index-a")
        self.calls: list[SearchRequest] = []

    def search(self, request: SearchRequest, request_id: str) -> SearchResponse:
        self.calls.append(request)
        return SearchResponse(
            request_id=request_id,
            trace_id=f"search-{len(self.calls)}",
            index_id="index-a",
            mode="lexical",
            reranked=False,
            base_candidate_k=15,
            effective_candidate_k=15,
            candidate_budget_reason="test",
            took_ms=1,
            hits=[_hit()],
        )

    def resolve_chunks(self, chunk_ids: list[str]) -> list[DocumentChunk | None]:
        chunks = {"chunk-independent": _hit().chunk}
        return [chunks.get(chunk_id) for chunk_id in chunk_ids]


class ScriptedModel:
    provider = "test"
    model = "auditor"
    endpoint = "https://example.invalid"
    available = True

    def __init__(self, payload: dict | None = None, error: Exception | None = None) -> None:
        self.payload = payload
        self.error = error
        self.calls: list[tuple[list[dict], list[dict]]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> ToolModelResponse:
        self.calls.append((messages, tools))
        if self.error is not None:
            raise self.error
        return ToolModelResponse(
            tool_calls=[
                ModelToolCall(
                    call_id="audit-call",
                    name="submit_independent_claims",
                    arguments=json.dumps(self.payload, ensure_ascii=False),
                )
            ],
            finish_reason="tool_calls",
            input_tokens=50,
            output_tokens=20,
            elapsed_ms=5,
        )


class BuilderScriptedModel(ScriptedModel):
    def complete(self, messages: list[dict], tools: list[dict]) -> ToolModelResponse:
        self.calls.append((messages, tools))
        if self.error is not None:
            raise self.error
        return ToolModelResponse(
            tool_calls=[
                ModelToolCall(
                    call_id="builder-response-call",
                    name="submit_builder_responses",
                    arguments=json.dumps(self.payload, ensure_ascii=False),
                )
            ],
            finish_reason="tool_calls",
            input_tokens=40,
            output_tokens=10,
            elapsed_ms=4,
        )


def _trace(builder_value: str = "999") -> AgentTaskTrace:
    requirement = AtomicFactRequirement(
        requirement_id="r1",
        description=f"甲公司2024年营业收入为{builder_value}亿元",
        subject="营业收入",
        subject_scope="group",
        fact_period="2024",
        evidence_type="table_value",
        candidate_evidence_chunk_ids=["builder-secret-chunk"],
    )
    now = datetime.now(UTC)
    return AgentTaskTrace(
        task_id="a" * 32,
        task_type="extract",
        runtime="deepseek_tool_calling",
        status="completed",
        stop_reason="sufficient_evidence",
        query="甲公司2024年营业收入是多少？",
        index_id="index-a",
        created_at=now,
        completed_at=now,
        rounds_completed=1,
        plan=AgentTaskPlan(
            task_type="extract",
            document_scope=SearchFilters(company_names=["甲公司"], report_years=[2024]),
            fact_requirements=[requirement],
        ),
        tool_calls=[],
        evidence_memory=EvidenceMemory(
            index_id="index-a",
            items=[
                AgentEvidence(
                    chunk_id="builder-secret-chunk",
                    content_sha256="b" * 64,
                    target_ids=["r1"],
                    document_id="document-a",
                    document_key="doc:a",
                    company_name="甲公司",
                    report_year=2024,
                    page_start=7,
                    page_end=7,
                    section_path=["主要会计数据"],
                    excerpt=f"甲公司2024年营业收入为{builder_value}亿元。",
                )
            ],
        ),
        sufficiency=SufficiencyDecision(
            status="sufficient", evidence_count_by_target={}, gaps=[]
        ),
        result=AgentTaskResult(
            outcome="answer",
            answer=GeneratedAnswer(
                answer="builder", citations=[], provider="test", grounded=True
            ),
            target_evidence={},
            requirement_claims={"r1": [f"甲公司2024年营业收入为{builder_value}亿元"]},
            requirement_evidence={"r1": ["builder-secret-chunk"]},
        ),
    )


def _submission(value: str = "100", chunk_id: str = "chunk-independent") -> dict:
    return {
        "facts": [
            {
                "requirement_id": "r1",
                "status": "claim",
                "claim": f"甲公司2024年营业收入为{value}亿元",
                "evidence_chunk_ids": [chunk_id],
                "reason_code": "independent_evidence",
            }
        ]
    }


def test_blind_requirement_removes_answer_value_but_keeps_period() -> None:
    assert blind_requirement_text("甲公司2024年营业收入为1,212.988亿元", "2024") == (
        "甲公司2024年营业收入为"
    )


def test_claim_comparison_normalizes_equivalent_amount_units() -> None:
    decision, reason = _compare_independent_claims(
        "2024年营业收入为121,298.8百万元",
        "2024年营业收入为1,212.988亿元",
    )

    assert decision == "corroborate"
    assert reason == "independent_numeric_overlap"


def test_claim_comparison_allows_extra_percentage_detail_after_overlap() -> None:
    decision, _ = _compare_independent_claims(
        "不良贷款率1.36%，拨备覆盖率213.97%",
        "不良贷款率1.36%",
    )

    assert decision == "corroborate"


def test_claim_comparison_challenges_real_amount_and_period_conflicts() -> None:
    amount_decision, amount_reason = _compare_independent_claims(
        "2024年营业收入为100亿元",
        "2024年营业收入为90亿元",
    )
    period_decision, period_reason = _compare_independent_claims(
        "2024年营业收入为100亿元",
        "2023年营业收入为100亿元",
    )

    assert (amount_decision, amount_reason) == (
        "challenge",
        "independent_amounts_disagreement",
    )
    assert (period_decision, period_reason) == (
        "challenge",
        "independent_period_disagreement",
    )


def test_auditor_retrieval_and_prompt_do_not_receive_builder_claim_or_evidence() -> None:
    backend = FakeBackend()
    model = ScriptedModel(_submission())
    auditor = IndependentClaimAuditor(IndependentEvidenceRetriever(backend), model)

    run = auditor.run(_trace())

    assert run.status == "complete"
    assert "999" not in backend.calls[0].query
    messages = json.dumps(model.calls[0][0], ensure_ascii=False)
    assert "999" not in messages
    assert "builder-secret-chunk" not in messages


def test_independent_numeric_disagreement_becomes_challenge() -> None:
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(FakeBackend()), ScriptedModel(_submission())
    )
    trace = _trace(builder_value="999")

    [result] = auditor.blind_results(trace, auditor.run(trace))

    assert result.decision == "challenge"
    assert result.reason_code == "independent_amounts_disagreement"
    assert result.independent_claim == "甲公司2024年营业收入为100亿元"
    assert result.evidence[0].chunk_id == "chunk-independent"


def test_model_failure_degrades_without_erasing_builder_claim() -> None:
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(FakeBackend()),
        ScriptedModel(error=RuntimeError("offline")),
    )
    trace = _trace()

    run = auditor.run(trace)
    [result] = auditor.blind_results(trace, run)

    assert run.status == "degraded"
    assert result.decision == "degraded"
    assert trace.result.requirement_claims["r1"] == ["甲公司2024年营业收入为999亿元"]


def test_auditor_cannot_cite_outside_the_independent_evidence_batch() -> None:
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(FakeBackend()),
        ScriptedModel(_submission(chunk_id="unknown-chunk")),
    )

    run = auditor.run(_trace())

    assert run.status == "degraded"
    assert any("outside the independent evidence batch" in error for error in run.validation_errors)


def _builder_response(decision: str, revised_claim: str | None = None) -> dict:
    return {
        "responses": [
            {
                "requirement_id": "r1",
                "decision": decision,
                "revised_claim": revised_claim,
                "evidence_chunk_ids": [],
                "detail": "bounded test response",
            }
        ]
    }


def _disputed_case(decision: str):
    trace = _trace()
    backend = FakeBackend()
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(backend), ScriptedModel(_submission())
    )
    [audit] = auditor.blind_results(trace, auditor.run(trace))
    proposals = build_builder_proposals(trace)
    catalog = build_case_evidence_catalog(trace, [audit], backend)
    response_run = BuilderResponseAgent(
        BuilderScriptedModel(_builder_response(decision))
    ).run(trace, proposals, [audit], catalog)
    resolutions = resolve_with_builder_response(proposals, [audit], response_run)
    projected = project_non_destructive_resolution(
        trace, proposals, resolutions, catalog
    )
    return response_run, resolutions, projected


def test_builder_acceptance_applies_auditor_correction() -> None:
    response_run, [resolution], projected = _disputed_case("accept_correction")

    assert response_run.status == "complete"
    assert resolution.status == "corrected_by_auditor"
    assert projected.applied_requirement_ids == ["r1"]
    assert "100亿元" in projected.projected_trace.result.answer.answer
    assert "999亿元" not in projected.projected_trace.result.answer.answer


def test_builder_acceptance_ignores_redundant_revised_claim_field() -> None:
    trace = _trace()
    backend = FakeBackend()
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(backend), ScriptedModel(_submission())
    )
    [audit] = auditor.blind_results(trace, auditor.run(trace))
    proposals = build_builder_proposals(trace)
    catalog = build_case_evidence_catalog(trace, [audit], backend)

    response_run = BuilderResponseAgent(
        BuilderScriptedModel(
            _builder_response(
                "accept_correction", revised_claim="甲公司2024年营业收入为100亿元"
            )
        )
    ).run(trace, proposals, [audit], catalog)

    assert response_run.status == "complete"
    assert response_run.responses[0].decision == "accept_correction"
    assert response_run.responses[0].revised_claim is None


def test_builder_defense_stays_unresolved_and_preserves_original() -> None:
    _, [resolution], projected = _disputed_case("defend_original")

    assert resolution.status == "unresolved"
    assert projected.applied_requirement_ids == []
    assert "999亿元" in projected.projected_trace.result.answer.answer


def test_builder_response_failure_preserves_original() -> None:
    trace = _trace()
    backend = FakeBackend()
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(backend), ScriptedModel(_submission())
    )
    [audit] = auditor.blind_results(trace, auditor.run(trace))
    proposals = build_builder_proposals(trace)
    catalog = build_case_evidence_catalog(trace, [audit], backend)
    response_run = BuilderResponseAgent(
        BuilderScriptedModel(error=RuntimeError("offline"))
    ).run(trace, proposals, [audit], catalog)

    resolutions = resolve_with_builder_response(proposals, [audit], response_run)
    projected = project_non_destructive_resolution(
        trace, proposals, resolutions, catalog
    )

    assert response_run.status == "degraded"
    assert projected.applied_requirement_ids == []
    assert "999亿元" in projected.projected_trace.result.answer.answer
