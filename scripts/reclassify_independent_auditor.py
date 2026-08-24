"""Reclassify stored blind claims with deterministic numeric compatibility rules."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from findoc_rag.agent_collaboration import BlindAuditResult
from findoc_rag.agent_tasks import AgentTaskTrace
from findoc_rag.independent_auditor import _compare_independent_claims


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/agent/agent-hard-v3-independent-auditor-shadow-v3.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/agent/agent-hard-v3-independent-auditor-shadow-filtered-v4.json"
        ),
    )
    return parser.parse_args()


def _trace_from_report(payload: dict) -> AgentTaskTrace:
    verification = payload.get("evidence_verification")
    if isinstance(verification, dict):
        for field in ("request_count", "input_tokens", "output_tokens"):
            verification.pop(field, None)
    return AgentTaskTrace.model_validate(payload)


def main() -> None:
    args = parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    total_before: Counter[str] = Counter()
    total_after: Counter[str] = Counter()
    for run in report["runs"]:
        source = json.loads(Path(run["source_report_path"]).read_text(encoding="utf-8"))
        source_by_case = {item["case_id"]: item for item in source["items"]}
        before: Counter[str] = Counter()
        after: Counter[str] = Counter()
        for row in run["items"]:
            if row["status"] != "executed":
                continue
            trace = _trace_from_report(source_by_case[row["case_id"]]["trace"])
            rewritten: list[dict] = []
            for payload in row["blind_results"]:
                result = BlindAuditResult.model_validate(payload)
                before[result.decision] += 1
                if result.decision in {"corroborate", "challenge"}:
                    builder_claim = "；".join(
                        trace.result.requirement_claims.get(result.requirement_id, [])
                    )
                    decision, reason = _compare_independent_claims(
                        builder_claim, result.independent_claim or ""
                    )
                    result = result.model_copy(
                        update={"decision": decision, "reason_code": reason}
                    )
                after[result.decision] += 1
                rewritten.append(result.model_dump(mode="json"))
            row["blind_results"] = rewritten
        run["metrics"]["decisions_before_filter"] = dict(sorted(before.items()))
        run["metrics"]["decisions"] = dict(sorted(after.items()))
        run["metrics"]["challenge_reduction"] = before["challenge"] - after["challenge"]
        total_before.update(before)
        total_after.update(after)
    report["experiment"] = "independent_claim_auditor_filtered_shadow"
    report["evaluated_at"] = datetime.now(UTC).isoformat()
    report["reclassified_from"] = args.input.resolve().as_posix()
    report["deterministic_filter_revision"] = "numeric-compatibility-v2"
    report["conclusion"] = {
        "decisions_before": dict(sorted(total_before.items())),
        "decisions_after": dict(sorted(total_after.items())),
        "challenge_reduction": total_before["challenge"] - total_after["challenge"],
        "model_calls_added": 0,
        "correction_authority_enabled": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["conclusion"], ensure_ascii=False))
    print(f"report={args.output.resolve()}")


if __name__ == "__main__":
    main()
