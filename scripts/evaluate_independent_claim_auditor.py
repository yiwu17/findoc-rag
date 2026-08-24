"""Run the real blind Claim Auditor on calibration/dev without mutating Builder output."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from findoc_rag.agent_evaluation import AgentHardDataset
from findoc_rag.agent_tasks import AgentTaskTrace
from findoc_rag.config import ObservabilitySettings, RerankerSettings, load_settings
from findoc_rag.deepseek_agent import DeepSeekToolCallingModel
from findoc_rag.independent_auditor import (
    IndependentClaimAuditor,
    IndependentEvidenceRetriever,
)
from findoc_rag.service import RetrievalService

NUMERIC_VALUE = re.compile(r"^-?\d+(?:\.\d+)?%?$")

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
        default=Path("reports/agent/agent-hard-v3-independent-auditor-shadow.json"),
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--endpoint", default="")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--candidate-k", type=int, default=24)
    parser.add_argument(
        "--retry-degraded-from",
        type=Path,
        help="Reuse completed rows and rerun only degraded eligible cases.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trace_from_report(payload: dict) -> AgentTaskTrace:
    verification = payload.get("evidence_verification")
    if isinstance(verification, dict):
        for field in ("request_count", "input_tokens", "output_tokens"):
            verification.pop(field, None)
    return AgentTaskTrace.model_validate(payload)


def _normalized_text(value: str) -> str:
    return re.sub(r"[\s,，]", "", unicodedata.normalize("NFKC", value).lower())


def _matches_expected(answer: str, acceptable_values: list[str]) -> bool:
    normalized_answer = _normalized_text(answer)
    for value in acceptable_values:
        normalized_value = _normalized_text(value)
        if NUMERIC_VALUE.fullmatch(normalized_value):
            boundary = "" if normalized_value.endswith("%") else r"(?!\d)"
            if re.search(
                rf"(?<![\d.]){re.escape(normalized_value)}{boundary}",
                normalized_answer,
            ):
                return True
        elif normalized_value in normalized_answer:
            return True
    return False


def _score_independent_candidate(case, row: dict) -> dict:
    answer = "；".join(
        result.get("independent_claim") or ""
        for result in row.get("blind_results") or []
        if result.get("independent_claim")
    )
    fact_matches = [
        _matches_expected(answer, fact.acceptable_values) for fact in case.expected_facts
    ]
    evidence_by_chunk = {
        evidence["chunk_id"]: evidence
        for packet in row["audit"]["evidence_packets"]
        for evidence in packet["evidence"]
    }
    cited = [
        reference
        for result in row.get("blind_results") or []
        for reference in result.get("evidence") or []
    ]
    covered_sources = sum(
        any(
            reference["chunk_id"] in evidence_by_chunk
            and evidence_by_chunk[reference["chunk_id"]]["document_key"]
            == source.document_key
            and (
                not source.pages
                or any(
                    reference["page_start"] <= page <= reference["page_end"]
                    for page in source.pages
                )
            )
            for reference in cited
        )
        for source in case.evidence_sources
    )
    source_coverage = (
        covered_sources / len(case.evidence_sources) if case.evidence_sources else 1.0
    )
    return {
        "fact_matches": fact_matches,
        "fact_accuracy": sum(fact_matches) / len(fact_matches) if fact_matches else 1.0,
        "citation_source_coverage": source_coverage,
        "case_pass": all(fact_matches) and source_coverage == 1.0,
    }


def _compact_run(run) -> dict:
    return {
        "status": run.status,
        "prompt_revision": run.prompt_revision,
        "index_id": run.index_id,
        "input_tokens": run.input_tokens,
        "output_tokens": run.output_tokens,
        "model_elapsed_ms": run.model_elapsed_ms,
        "validation_errors": run.validation_errors,
        "submission": (
            run.submission.model_dump(mode="json") if run.submission is not None else None
        ),
        "evidence_packets": [
            {
                "requirement_id": packet.requirement_id,
                "query": packet.query,
                "retrieval_trace_id": packet.retrieval_trace_id,
                "elapsed_ms": packet.elapsed_ms,
                "evidence": [
                    {
                        "chunk_id": item.chunk_id,
                        "content_sha256": item.content_sha256,
                        "document_key": item.document_key,
                        "page_start": item.page_start,
                        "page_end": item.page_end,
                    }
                    for item in packet.evidence
                ],
            }
            for packet in run.evidence_batch.packets
        ],
    }


def _evaluate_split(
    name: str,
    dataset_path: Path,
    source_path: Path,
    index_path: Path,
    model,
    args,
    prior_items: list[dict] | None = None,
) -> dict:
    dataset = AgentHardDataset.model_validate_json(dataset_path.read_bytes())
    source_report = json.loads(source_path.read_text(encoding="utf-8"))
    if source_report.get("dataset_sha256") != _sha256(dataset_path):
        raise SystemExit(f"{name}: source report does not match dataset")
    source_by_case = {item["case_id"]: item for item in source_report["items"]}
    settings = load_settings()
    backend = RetrievalService(
        settings.retrieval.model_copy(update={"index_dir": index_path.resolve()}),
        ObservabilitySettings(enabled=False),
        RerankerSettings(enabled=False),
        scope_settings=settings.scope_routing,
    )
    auditor = IndependentClaimAuditor(
        IndependentEvidenceRetriever(
            backend,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            mode="lexical",
        ),
        model,
    )
    decisions: Counter[str] = Counter()
    rows: list[dict] = []
    model_calls = 0
    input_tokens = 0
    output_tokens = 0
    model_elapsed_ms = 0.0
    new_model_calls = 0
    prior_by_case = {item["case_id"]: item for item in prior_items or []}
    for case in dataset.cases:
        source = source_by_case[case.case_id]
        trace = _trace_from_report(source["trace"])
        if trace.result.outcome != "answer" or not trace.plan.fact_requirements:
            rows.append(
                {
                    "case_id": case.case_id,
                    "status": "not_applicable",
                    "baseline_case_pass": bool(source["score"]["case_pass"]),
                }
            )
            continue
        prior = prior_by_case.get(case.case_id)
        if (
            prior is not None
            and prior.get("status") == "executed"
            and (prior.get("audit") or {}).get("status") == "complete"
        ):
            rows.append(prior)
            decisions.update(
                item["decision"] for item in prior.get("blind_results") or []
            )
            audit = prior["audit"]
            model_calls += int(
                audit.get("input_tokens") is not None
                or audit.get("output_tokens") is not None
            )
            input_tokens += audit.get("input_tokens") or 0
            output_tokens += audit.get("output_tokens") or 0
            model_elapsed_ms += audit.get("model_elapsed_ms") or 0
            print(f"{name}/{case.case_id}: reused complete")
            continue
        run = auditor.run(trace)
        results = auditor.blind_results(trace, run)
        decisions.update(result.decision for result in results)
        model_calls += int(run.input_tokens is not None or run.output_tokens is not None)
        new_model_calls += int(run.input_tokens is not None or run.output_tokens is not None)
        input_tokens += run.input_tokens or 0
        output_tokens += run.output_tokens or 0
        model_elapsed_ms += run.model_elapsed_ms
        rows.append(
            {
                "case_id": case.case_id,
                "status": "executed",
                "baseline_case_pass": bool(source["score"]["case_pass"]),
                "audit": _compact_run(run),
                "blind_results": [item.model_dump(mode="json") for item in results],
            }
        )
        print(
            f"{name}/{case.case_id}: {run.status} "
            f"{dict(Counter(result.decision for result in results))}"
        )
    case_by_id = {case.case_id: case for case in dataset.cases}
    for row in rows:
        if row["status"] == "executed":
            row["independent_candidate_score"] = _score_independent_candidate(
                case_by_id[row["case_id"]], row
            )
    eligible = [row for row in rows if row["status"] == "executed"]
    degraded = [row for row in eligible if row["audit"]["status"] == "degraded"]
    fixed = [
        row["case_id"]
        for row in eligible
        if not row["baseline_case_pass"]
        and row["independent_candidate_score"]["case_pass"]
    ]
    regressed = [
        row["case_id"]
        for row in eligible
        if row["baseline_case_pass"]
        and not row["independent_candidate_score"]["case_pass"]
    ]
    return {
        "split": name,
        "dataset_path": dataset_path.resolve().as_posix(),
        "dataset_sha256": _sha256(dataset_path),
        "source_report_path": source_path.resolve().as_posix(),
        "source_report_sha256": _sha256(source_path),
        "index_path": index_path.resolve().as_posix(),
        "index_id": backend.manifest.index_id,
        "metrics": {
            "case_count": len(rows),
            "eligible_case_count": len(eligible),
            "degraded_case_count": len(degraded),
            "model_call_count": model_calls,
            "new_model_call_count": new_model_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model_elapsed_ms": model_elapsed_ms,
            "mean_model_latency_ms": model_elapsed_ms / model_calls if model_calls else None,
            "decisions": dict(sorted(decisions.items())),
            "shadow_fixed": 0,
            "shadow_regressed": 0,
            "builder_case_pass_rate": (
                sum(row["baseline_case_pass"] for row in eligible) / len(eligible)
                if eligible
                else None
            ),
            "independent_candidate_case_pass_rate": (
                sum(row["independent_candidate_score"]["case_pass"] for row in eligible)
                / len(eligible)
                if eligible
                else None
            ),
            "independent_candidate_fixed_case_ids": fixed,
            "independent_candidate_regressed_case_ids": regressed,
        },
        "items": rows,
    }


def main() -> None:
    args = parse_args()
    model = DeepSeekToolCallingModel(model=args.model, endpoint=args.endpoint)
    if not model.available:
        raise SystemExit("shared Agent 1 provider credential is unavailable")
    prior_runs: dict[str, dict] = {}
    if args.retry_degraded_from is not None:
        prior_report = json.loads(args.retry_degraded_from.read_text(encoding="utf-8"))
        prior_runs = {run["split"]: run for run in prior_report.get("runs") or []}
    runs = [
        _evaluate_split(
            name,
            dataset,
            source,
            index,
            model,
            args,
            (prior_runs.get(name) or {}).get("items"),
        )
        for name, dataset, source, index in DEFAULT_RUNS
    ]
    report = {
        "schema_version": "1",
        "experiment": "independent_claim_auditor_real_model_shadow",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "scope": "calibration_and_dev_only_frozen_test_untouched",
        "resumed_from": (
            args.retry_degraded_from.resolve().as_posix()
            if args.retry_degraded_from is not None
            else None
        ),
        "provider": {
            "name": model.provider,
            "model": model.model,
            "endpoint": model.endpoint,
            "credential_policy": "same_model_client_configuration_as_agent_1",
        },
        "runs": runs,
        "conclusion": {
            "real_dual_agent_executed": all(
                run["metrics"]["model_call_count"] > 0 for run in runs
            ),
            "correction_authority_enabled": False,
            "reason": "Shadow run produces challenges but does not mutate Builder output.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"report={args.output.resolve()}")


if __name__ == "__main__":
    main()
