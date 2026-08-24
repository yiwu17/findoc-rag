"""Inject claim-only numeric faults and test the full dual-Agent repair loop."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from findoc_rag.agent_collaboration import BlindAuditResult
from findoc_rag.agent_evaluation import AgentHardDataset, score_agent_hard_case
from findoc_rag.agent_tasks import AgentTaskTrace
from findoc_rag.builder_response import (
    BuilderResponseAgent,
    build_builder_proposals,
    build_case_evidence_catalog,
    project_non_destructive_resolution,
    resolve_with_builder_response,
)
from findoc_rag.config import ObservabilitySettings, RerankerSettings, load_settings
from findoc_rag.deepseek_agent import DeepSeekToolCallingModel
from findoc_rag.independent_auditor import _compare_independent_claims
from findoc_rag.service import RetrievalService

NUMBER_WITH_UNIT = re.compile(
    r"(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)"
    r"(?P<space>\s*)"
    r"(?P<unit>万亿元|千万元|百万元|亿元|万元|千元|元|个百分点|基点|BP|bp|%)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--auditor-report",
        type=Path,
        default=Path(
            "reports/agent/agent-hard-v3-independent-auditor-shadow-filtered-v4.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/agent/agent-hard-v3-dual-agent-repair-faults.json"),
    )
    parser.add_argument("--max-cases-per-split", type=int, default=5)
    parser.add_argument(
        "--retry-degraded-from",
        type=Path,
        help="Reuse protocol-valid fault rows and rerun only degraded rows.",
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--endpoint", default="")
    return parser.parse_args()


def _trace_from_report(payload: dict) -> AgentTaskTrace:
    verification = payload.get("evidence_verification")
    if isinstance(verification, dict):
        for field in ("request_count", "input_tokens", "output_tokens"):
            verification.pop(field, None)
    return AgentTaskTrace.model_validate(payload)


def _mutated_number(raw: str) -> str:
    places = len(raw.partition(".")[2])
    value = Decimal(raw.replace(",", ""))
    mutated = value + Decimal(1) if value >= 0 else value - Decimal(1)
    if "," in raw:
        return f"{mutated:,.{places}f}"
    return f"{mutated:.{places}f}"


def _inject_numeric_fault(claim: str) -> str | None:
    if NUMBER_WITH_UNIT.search(claim) is None:
        return None
    return NUMBER_WITH_UNIT.sub(
        lambda match: (
            _mutated_number(match.group("number"))
            + match.group("space")
            + match.group("unit")
        ),
        claim,
    )


def _fault_trace(
    trace: AgentTaskTrace, requirement_id: str, original_claim: str, faulty_claim: str
) -> AgentTaskTrace:
    claims = {key: list(values) for key, values in trace.result.requirement_claims.items()}
    position = claims[requirement_id].index(original_claim)
    claims[requirement_id][position] = faulty_claim
    answer = trace.result.answer.model_copy(
        update={"answer": trace.result.answer.answer.replace(original_claim, faulty_claim)}
    )
    result = trace.result.model_copy(
        update={"requirement_claims": claims, "answer": answer}
    )
    return trace.model_copy(update={"result": result})


def _evaluate_split(
    run: dict,
    model,
    max_cases: int,
    prior_items: list[dict] | None = None,
) -> dict:
    dataset = AgentHardDataset.model_validate_json(Path(run["dataset_path"]).read_bytes())
    source = json.loads(Path(run["source_report_path"]).read_text(encoding="utf-8"))
    source_by_case = {item["case_id"]: item for item in source["items"]}
    audit_by_case = {item["case_id"]: item for item in run["items"]}
    settings = load_settings()
    backend = RetrievalService(
        settings.retrieval.model_copy(
            update={"index_dir": Path(run["index_path"]).resolve()}
        ),
        ObservabilitySettings(enabled=False),
        RerankerSettings(enabled=False),
        scope_settings=settings.scope_routing,
    )
    response_agent = BuilderResponseAgent(model)
    rows: list[dict] = []
    response_decisions: Counter[str] = Counter()
    resolution_statuses: Counter[str] = Counter()
    input_tokens = 0
    output_tokens = 0
    elapsed_ms = 0.0
    new_model_calls = 0
    prior_by_case = {item["case_id"]: item for item in prior_items or []}
    for case in dataset.cases:
        if len(rows) >= max_cases:
            break
        source_row = source_by_case[case.case_id]
        audit_row = audit_by_case[case.case_id]
        if audit_row["status"] != "executed" or not source_row["score"]["case_pass"]:
            continue
        audits = [
            BlindAuditResult.model_validate(item)
            for item in audit_row["blind_results"]
        ]
        if any(audit.decision != "corroborate" for audit in audits):
            continue
        trace = _trace_from_report(source_row["trace"])
        target: tuple[str, str, str, BlindAuditResult] | None = None
        for audit in audits:
            for original_claim in trace.result.requirement_claims.get(
                audit.requirement_id, []
            ):
                faulty_claim = _inject_numeric_fault(original_claim)
                if faulty_claim is None:
                    continue
                decision, reason = _compare_independent_claims(
                    faulty_claim, audit.independent_claim or ""
                )
                if decision == "challenge":
                    target = (
                        audit.requirement_id,
                        original_claim,
                        faulty_claim,
                        audit.model_copy(
                            update={"decision": decision, "reason_code": reason}
                        ),
                    )
                    break
            if target is not None:
                break
        if target is None:
            continue
        requirement_id, original_claim, faulty_claim, challenged_audit = target
        prior = prior_by_case.get(case.case_id)
        if (
            prior is not None
            and prior.get("requirement_id") == requirement_id
            and not prior.get("validation_errors")
        ):
            rows.append(prior)
            response = prior.get("builder_response")
            if response is not None:
                response_decisions[response["decision"]] += 1
            resolution_statuses[prior["resolution"]["status"]] += 1
            input_tokens += prior.get("input_tokens") or 0
            output_tokens += prior.get("output_tokens") or 0
            elapsed_ms += prior.get("elapsed_ms") or 0
            print(f"{run['split']}/{case.case_id}/{requirement_id}: reused valid")
            continue
        faulty_trace = _fault_trace(
            trace, requirement_id, original_claim, faulty_claim
        )
        faulty_score = score_agent_hard_case(case, faulty_trace)
        if faulty_score.case_pass:
            continue
        challenged_audits = [
            challenged_audit
            if audit.requirement_id == requirement_id
            else audit
            for audit in audits
        ]
        proposals = build_builder_proposals(faulty_trace)
        catalog = build_case_evidence_catalog(
            faulty_trace, challenged_audits, backend.index
        )
        response_run = response_agent.run(
            faulty_trace, proposals, challenged_audits, catalog
        )
        resolutions = resolve_with_builder_response(
            proposals, challenged_audits, response_run
        )
        resolved = project_non_destructive_resolution(
            faulty_trace, proposals, resolutions, catalog
        )
        repaired_score = score_agent_hard_case(case, resolved.projected_trace)
        response_decisions.update(item.decision for item in response_run.responses)
        new_model_calls += int(
            response_run.input_tokens is not None
            or response_run.output_tokens is not None
        )
        input_tokens += response_run.input_tokens or 0
        output_tokens += response_run.output_tokens or 0
        elapsed_ms += response_run.elapsed_ms
        target_response = next(
            (
                item
                for item in response_run.responses
                if item.requirement_id == requirement_id
            ),
            None,
        )
        target_resolution = next(
            item for item in resolutions if item.requirement_id == requirement_id
        )
        resolution_statuses[target_resolution.status] += 1
        rows.append(
            {
                "case_id": case.case_id,
                "requirement_id": requirement_id,
                "fault_type": "claim_numeric_value_plus_one",
                "original_claim": original_claim,
                "faulty_claim": faulty_claim,
                "auditor_claim": challenged_audit.independent_claim,
                "fault_detected": challenged_audit.decision == "challenge",
                "faulty_case_pass": faulty_score.case_pass,
                "builder_response": (
                    target_response.model_dump(mode="json")
                    if target_response is not None
                    else None
                ),
                "resolution": target_resolution.model_dump(mode="json"),
                "repair_applied": requirement_id in resolved.applied_requirement_ids,
                "repaired_case_pass": repaired_score.case_pass,
                "input_tokens": response_run.input_tokens,
                "output_tokens": response_run.output_tokens,
                "elapsed_ms": response_run.elapsed_ms,
                "validation_errors": response_run.validation_errors,
            }
        )
        print(
            f"{run['split']}/{case.case_id}/{requirement_id}: "
            f"response={target_response.decision if target_response else 'degraded'} "
            f"resolution={target_resolution.status} repaired={repaired_score.case_pass}"
        )
    repaired = [row for row in rows if row["repaired_case_pass"]]
    applied = [row for row in rows if row["repair_applied"]]
    return {
        "split": run["split"],
        "index_id": run["index_id"],
        "metrics": {
            "fault_case_count": len(rows),
            "fault_detection_rate": (
                sum(row["fault_detected"] for row in rows) / len(rows)
                if rows
                else None
            ),
            "builder_response_model_call_count": len(rows),
            "new_model_call_count": new_model_calls,
            "response_decisions": dict(sorted(response_decisions.items())),
            "resolution_statuses": dict(sorted(resolution_statuses.items())),
            "repair_applied_count": len(applied),
            "repair_applied_rate": len(applied) / len(rows) if rows else None,
            "case_repair_count": len(repaired),
            "case_repair_rate": len(repaired) / len(rows) if rows else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "mean_model_latency_ms": elapsed_ms / len(rows) if rows else None,
        },
        "items": rows,
    }


def main() -> None:
    args = parse_args()
    report = json.loads(args.auditor_report.read_text(encoding="utf-8"))
    model = DeepSeekToolCallingModel(model=args.model, endpoint=args.endpoint)
    if not model.available:
        raise SystemExit("shared Agent 1 provider credential is unavailable")
    prior_runs: dict[str, dict] = {}
    if args.retry_degraded_from is not None:
        prior_report = json.loads(args.retry_degraded_from.read_text(encoding="utf-8"))
        prior_runs = {run["split"]: run for run in prior_report.get("runs") or []}
    runs = [
        _evaluate_split(
            run,
            model,
            args.max_cases_per_split,
            (prior_runs.get(run["split"]) or {}).get("items"),
        )
        for run in report["runs"]
    ]
    total = sum(run["metrics"]["fault_case_count"] for run in runs)
    repaired = sum(run["metrics"]["case_repair_count"] for run in runs)
    output = {
        "schema_version": "1",
        "experiment": "dual_agent_claim_fault_repair",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "scope": "calibration_and_dev_only_frozen_test_untouched",
        "resumed_from": (
            args.retry_degraded_from.resolve().as_posix()
            if args.retry_degraded_from is not None
            else None
        ),
        "fault_policy": (
            "Mutate only the Builder claim after the stored blind Auditor turn; "
            "never expose gold values to either model."
        ),
        "auditor_report_path": args.auditor_report.resolve().as_posix(),
        "provider": {
            "name": model.provider,
            "model": model.model,
            "endpoint": model.endpoint,
            "credential_policy": "same_model_client_configuration_as_agent_1",
        },
        "runs": runs,
        "conclusion": {
            "fault_case_count": total,
            "case_repair_count": repaired,
            "case_repair_rate": repaired / total if total else None,
            "automatic_correction_enabled": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"report={args.output.resolve()}")


if __name__ == "__main__":
    main()
