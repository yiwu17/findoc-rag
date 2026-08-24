"""Run one Builder dispute response, deterministic resolution, and paired scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from findoc_rag.agent_collaboration import BlindAuditResult
from findoc_rag.agent_evaluation import (
    AgentHardDataset,
    diagnose_agent_requirements,
    score_agent_hard_case,
)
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
from findoc_rag.service import RetrievalService

DEFAULT_AUDITOR_REPORT = Path(
    "reports/agent/agent-hard-v3-independent-auditor-shadow-v3.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--auditor-report", type=Path, default=DEFAULT_AUDITOR_REPORT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/agent/agent-hard-v3-builder-response-resolution.json"),
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--endpoint", default="")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trace_from_report(payload: dict) -> AgentTaskTrace:
    verification = payload.get("evidence_verification")
    if isinstance(verification, dict):
        for field in ("request_count", "input_tokens", "output_tokens"):
            verification.pop(field, None)
    return AgentTaskTrace.model_validate(payload)


def _evaluate_run(auditor_run: dict, model) -> dict:
    dataset_path = Path(auditor_run["dataset_path"])
    source_path = Path(auditor_run["source_report_path"])
    index_path = Path(auditor_run["index_path"])
    if _sha256(dataset_path) != auditor_run["dataset_sha256"]:
        raise SystemExit(f"{auditor_run['split']}: dataset identity changed")
    if _sha256(source_path) != auditor_run["source_report_sha256"]:
        raise SystemExit(f"{auditor_run['split']}: Builder source report changed")
    dataset = AgentHardDataset.model_validate_json(dataset_path.read_bytes())
    source_report = json.loads(source_path.read_text(encoding="utf-8"))
    source_by_case = {item["case_id"]: item for item in source_report["items"]}
    audit_by_case = {item["case_id"]: item for item in auditor_run["items"]}
    settings = load_settings()
    backend = RetrievalService(
        settings.retrieval.model_copy(update={"index_dir": index_path.resolve()}),
        ObservabilitySettings(enabled=False),
        RerankerSettings(enabled=False),
        scope_settings=settings.scope_routing,
    )
    if backend.manifest.index_id != auditor_run["index_id"]:
        raise SystemExit(f"{auditor_run['split']}: index identity changed")
    response_agent = BuilderResponseAgent(model)
    rows: list[dict] = []
    response_decisions: Counter[str] = Counter()
    resolution_statuses: Counter[str] = Counter()
    input_tokens = 0
    output_tokens = 0
    elapsed_ms = 0.0
    model_calls = 0
    for case in dataset.cases:
        source = source_by_case[case.case_id]
        audit_row = audit_by_case[case.case_id]
        if audit_row["status"] != "executed":
            rows.append(
                {
                    "case_id": case.case_id,
                    "status": "not_applicable",
                    "baseline_case_pass": bool(source["score"]["case_pass"]),
                }
            )
            continue
        trace = _trace_from_report(source["trace"])
        audits = [
            BlindAuditResult.model_validate(item)
            for item in audit_row["blind_results"]
        ]
        proposals = build_builder_proposals(trace)
        missing_proposals = {
            audit.requirement_id for audit in audits
        } - set(proposals)
        if missing_proposals:
            raise SystemExit(
                f"{case.case_id}: missing Builder proposals {sorted(missing_proposals)}"
            )
        catalog = build_case_evidence_catalog(trace, audits, backend.index)
        response_run = response_agent.run(trace, proposals, audits, catalog)
        resolutions = resolve_with_builder_response(proposals, audits, response_run)
        resolved = project_non_destructive_resolution(
            trace, proposals, resolutions, catalog
        )
        score = score_agent_hard_case(case, resolved.projected_trace)
        diagnostics = diagnose_agent_requirements(resolved.projected_trace)
        response_decisions.update(item.decision for item in response_run.responses)
        resolution_statuses.update(item.status for item in resolutions)
        model_calls += int(
            response_run.input_tokens is not None
            or response_run.output_tokens is not None
        )
        input_tokens += response_run.input_tokens or 0
        output_tokens += response_run.output_tokens or 0
        elapsed_ms += response_run.elapsed_ms
        rows.append(
            {
                "case_id": case.case_id,
                "status": "executed",
                "baseline_case_pass": bool(source["score"]["case_pass"]),
                "response_run": response_run.model_dump(mode="json"),
                "resolutions": [item.model_dump(mode="json") for item in resolutions],
                "applied_requirement_ids": resolved.applied_requirement_ids,
                "score": score.model_dump(mode="json"),
                "requirement_diagnostics": diagnostics.model_dump(mode="json"),
                "projected_result": resolved.projected_trace.result.model_dump(mode="json"),
            }
        )
        print(
            f"{auditor_run['split']}/{case.case_id}: {response_run.status} "
            f"responses={dict(Counter(item.decision for item in response_run.responses))} "
            f"applied={resolved.applied_requirement_ids} pass={score.case_pass}"
        )
    eligible = [row for row in rows if row["status"] == "executed"]
    fixed = [
        row["case_id"]
        for row in eligible
        if not row["baseline_case_pass"] and row["score"]["case_pass"]
    ]
    regressed = [
        row["case_id"]
        for row in eligible
        if row["baseline_case_pass"] and not row["score"]["case_pass"]
    ]
    return {
        "split": auditor_run["split"],
        "dataset_path": dataset_path.resolve().as_posix(),
        "dataset_sha256": _sha256(dataset_path),
        "source_report_path": source_path.resolve().as_posix(),
        "source_report_sha256": _sha256(source_path),
        "index_path": index_path.resolve().as_posix(),
        "index_id": backend.manifest.index_id,
        "metrics": {
            "case_count": len(rows),
            "eligible_case_count": len(eligible),
            "builder_response_model_call_count": model_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model_elapsed_ms": elapsed_ms,
            "mean_model_latency_ms": elapsed_ms / model_calls if model_calls else None,
            "response_decisions": dict(sorted(response_decisions.items())),
            "resolution_statuses": dict(sorted(resolution_statuses.items())),
            "applied_requirement_count": sum(
                len(row["applied_requirement_ids"]) for row in eligible
            ),
            "baseline_case_pass_rate": (
                sum(row["baseline_case_pass"] for row in eligible) / len(eligible)
                if eligible
                else None
            ),
            "resolved_case_pass_rate": (
                sum(row["score"]["case_pass"] for row in eligible) / len(eligible)
                if eligible
                else None
            ),
            "fixed_case_ids": fixed,
            "regressed_case_ids": regressed,
        },
        "items": rows,
    }


def main() -> None:
    args = parse_args()
    auditor_report = json.loads(args.auditor_report.read_text(encoding="utf-8"))
    model = DeepSeekToolCallingModel(model=args.model, endpoint=args.endpoint)
    if not model.available:
        raise SystemExit("shared Agent 1 provider credential is unavailable")
    runs = [_evaluate_run(run, model) for run in auditor_report["runs"]]
    fixed = [case_id for run in runs for case_id in run["metrics"]["fixed_case_ids"]]
    regressed = [
        case_id for run in runs for case_id in run["metrics"]["regressed_case_ids"]
    ]
    report = {
        "schema_version": "1",
        "experiment": "builder_response_deterministic_resolution",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "scope": "calibration_and_dev_only_frozen_test_untouched",
        "auditor_report_path": args.auditor_report.resolve().as_posix(),
        "auditor_report_sha256": _sha256(args.auditor_report),
        "provider": {
            "name": model.provider,
            "model": model.model,
            "endpoint": model.endpoint,
            "credential_policy": "same_model_client_configuration_as_agent_1",
        },
        "runs": runs,
        "conclusion": {
            "fixed_case_ids": fixed,
            "regressed_case_ids": regressed,
            "promotion_gate_fixed_gt_regressed": len(fixed) > len(regressed),
            "automatic_correction_enabled": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"report={args.output.resolve()}")


if __name__ == "__main__":
    main()
