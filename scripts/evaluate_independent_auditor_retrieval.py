"""Evaluate Agent 2's blind evidence path before spending tokens on claim generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from findoc_rag.agent_evaluation import AgentHardDataset, AgentHardEvidenceSource
from findoc_rag.agent_tasks import AgentTaskTrace
from findoc_rag.config import ObservabilitySettings, RerankerSettings, load_settings
from findoc_rag.independent_auditor import (
    IndependentAuditRequest,
    IndependentEvidenceRetriever,
)
from findoc_rag.service import RetrievalService

DEFAULT_RUNS = (
    (
        "calibration",
        Path("data/evaluation/agent-hard-v3-calibration-extract.json"),
        Path(
            "reports/agent/"
            "agent-hard-v3-calibration-deepseek-p4e-bounded-proof-context-v7.json"
        ),
        Path("data/indexes/agent-hard-v3/calibration"),
    ),
    (
        "dev",
        Path("data/evaluation/agent-hard-v3-dev-extract.json"),
        Path(
            "reports/agent/"
            "agent-hard-v3-dev-deepseek-p4e-bounded-proof-context-posthoc-v7.json"
        ),
        Path("data/indexes/agent-hard-v3/development"),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/validation/independent-auditor-retrieval.json"),
    )
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--candidate-k", type=int, default=24)
    parser.add_argument("--mode", choices=("lexical", "dense", "hybrid"), default="lexical")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _overlaps_source(item: dict, source: AgentHardEvidenceSource) -> bool:
    if item["document_key"] != source.document_key:
        return False
    return not source.pages or any(
        item["page_start"] <= page <= item["page_end"] for page in source.pages
    )


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _trace_from_report(payload: dict) -> AgentTaskTrace:
    """Remove computed fields emitted by older report serializers."""

    verification = payload.get("evidence_verification")
    if isinstance(verification, dict):
        for field in ("request_count", "input_tokens", "output_tokens"):
            verification.pop(field, None)
    return AgentTaskTrace.model_validate(payload)


def _evaluate_split(
    *,
    name: str,
    dataset_path: Path,
    source_report_path: Path,
    index_path: Path,
    top_k: int,
    candidate_k: int,
    mode: str,
) -> dict:
    dataset = AgentHardDataset.model_validate_json(dataset_path.read_bytes())
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    if source_report.get("dataset_sha256") != _sha256(dataset_path):
        raise SystemExit(f"{name}: source report does not match the dataset")
    source_by_case = {item["case_id"]: item for item in source_report["items"]}
    settings = load_settings()
    backend = RetrievalService(
        settings.retrieval.model_copy(update={"index_dir": index_path.resolve()}),
        ObservabilitySettings(enabled=False),
        RerankerSettings(enabled=False),
        scope_settings=settings.scope_routing,
    )
    retriever = IndependentEvidenceRetriever(
        backend,
        top_k=top_k,
        candidate_k=candidate_k,
        mode=mode,  # type: ignore[arg-type]
    )
    rows: list[dict] = []
    requirement_count = 0
    requirement_gold_hits = 0
    requirement_builder_overlaps = 0
    requirement_empty = 0
    case_full_gold_coverage = 0
    eligible_case_count = 0
    total_elapsed_ms = 0.0
    for case in dataset.cases:
        source = source_by_case.get(case.case_id)
        if source is None or source.get("status") != "executed":
            raise SystemExit(f"{name}: missing executed source trace for {case.case_id}")
        trace = _trace_from_report(source["trace"])
        if trace.index_id != backend.manifest.index_id:
            raise SystemExit(f"{name}: trace/index identity mismatch for {case.case_id}")
        if trace.result.outcome != "answer" or not trace.plan.fact_requirements:
            rows.append(
                {
                    "case_id": case.case_id,
                    "status": "not_applicable",
                    "reason": "only answered cases with atomic requirements are audited",
                    "packets": [],
                }
            )
            continue
        eligible_case_count += 1
        batch = retriever.retrieve(IndependentAuditRequest.from_trace(trace))
        case_evidence: dict[str, dict] = {}
        packet_rows: list[dict] = []
        for packet in batch.packets:
            evidence = [item.model_dump(mode="json") for item in packet.evidence]
            case_evidence.update({item["chunk_id"]: item for item in evidence})
            builder_ids = set(
                trace.result.requirement_evidence.get(packet.requirement_id, [])
            )
            retrieved_ids = {item["chunk_id"] for item in evidence}
            gold_hit = any(
                _overlaps_source(item, gold_source)
                for item in evidence
                for gold_source in case.evidence_sources
            )
            builder_overlap = bool(retrieved_ids & builder_ids)
            requirement_count += 1
            requirement_gold_hits += int(gold_hit)
            requirement_builder_overlaps += int(builder_overlap)
            requirement_empty += int(not evidence)
            total_elapsed_ms += packet.elapsed_ms
            packet_rows.append(
                {
                    "requirement_id": packet.requirement_id,
                    "query": packet.query,
                    "retrieval_trace_id": packet.retrieval_trace_id,
                    "elapsed_ms": packet.elapsed_ms,
                    "retrieved": [
                        {
                            "chunk_id": item["chunk_id"],
                            "document_key": item["document_key"],
                            "page_start": item["page_start"],
                            "page_end": item["page_end"],
                        }
                        for item in evidence
                    ],
                    "any_gold_page_hit": gold_hit,
                    "builder_evidence_overlap": builder_overlap,
                }
            )
        covered_sources = sum(
            any(_overlaps_source(item, gold_source) for item in case_evidence.values())
            for gold_source in case.evidence_sources
        )
        full_coverage = covered_sources == len(case.evidence_sources)
        case_full_gold_coverage += int(full_coverage)
        rows.append(
            {
                "case_id": case.case_id,
                "status": "executed",
                "index_id": batch.index_id,
                "gold_source_count": len(case.evidence_sources),
                "covered_gold_source_count": covered_sources,
                "full_gold_source_coverage": full_coverage,
                "packets": packet_rows,
            }
        )
    return {
        "split": name,
        "dataset_path": dataset_path.resolve().as_posix(),
        "dataset_sha256": _sha256(dataset_path),
        "source_report_path": source_report_path.resolve().as_posix(),
        "source_report_sha256": _sha256(source_report_path),
        "index_path": index_path.resolve().as_posix(),
        "index_id": backend.manifest.index_id,
        "case_count": len(rows),
        "eligible_case_count": eligible_case_count,
        "requirement_count": requirement_count,
        "metrics": {
            "case_full_gold_source_coverage_rate": _rate(
                case_full_gold_coverage, eligible_case_count
            ),
            "requirement_any_gold_page_hit_rate": _rate(
                requirement_gold_hits, requirement_count
            ),
            "requirement_builder_evidence_overlap_rate": _rate(
                requirement_builder_overlaps, requirement_count
            ),
            "requirement_empty_retrieval_rate": _rate(
                requirement_empty, requirement_count
            ),
            "mean_retrieval_latency_ms": _rate(total_elapsed_ms, requirement_count),
        },
        "items": rows,
    }


def main() -> None:
    args = parse_args()
    runs = [
        _evaluate_split(
            name=name,
            dataset_path=dataset,
            source_report_path=source,
            index_path=index,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            mode=args.mode,
        )
        for name, dataset, source, index in DEFAULT_RUNS
    ]
    report = {
        "schema_version": "1",
        "experiment": "independent_claim_auditor_retrieval_readiness",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "scope": "calibration_and_dev_only_frozen_test_untouched",
        "retrieval": {
            "revision": "blind-requirement-search-v1",
            "mode": args.mode,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "builder_claim_visible": False,
            "builder_evidence_visible": False,
        },
        "model_execution": {
            "status": "not_run",
            "reason": "provider_api_key_unavailable_in_current_environment",
        },
        "runs": runs,
        "decision_rule": {
            "retrieval_ready": all(
                (run["metrics"]["case_full_gold_source_coverage_rate"] or 0) >= 0.90
                and (run["metrics"]["requirement_any_gold_page_hit_rate"] or 0)
                >= 0.90
                and (run["metrics"]["requirement_empty_retrieval_rate"] or 0) == 0
                for run in runs
            ),
            "correction_authority": False,
            "reason": (
                "Independent retrieval is only a prerequisite. Correction authority still "
                "requires fresh blind model claims with fixed > regressed."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"retrieval_ready={report['decision_rule']['retrieval_ready']}")
    for run in runs:
        print(f"{run['split']}={json.dumps(run['metrics'], ensure_ascii=False)}")
    print(f"report={args.output.resolve()}")


if __name__ == "__main__":
    main()
