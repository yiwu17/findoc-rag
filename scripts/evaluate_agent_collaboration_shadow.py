from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from findoc_rag.io import write_text_lf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = [
    ROOT
    / "reports"
    / "agent"
    / "agent-hard-v3-calibration-deepseek-p4e-bounded-proof-context-v7.json",
    ROOT
    / "reports"
    / "agent"
    / "agent-hard-v3-dev-deepseek-p4e-bounded-proof-context-posthoc-v7.json",
]
DEFAULT_OUTPUT = (
    ROOT / "reports" / "validation" / "agent-collaboration-shadow-baseline.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project existing calibration/dev verifier traces into shadow mode."
    )
    parser.add_argument("--dual-report", action="append", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _resolve_source(report: dict[str, Any], dual_path: Path) -> Path:
    raw = report.get("verification_source_path")
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"Dual report has no verification_source_path: {dual_path}")
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve(strict=True)


def _case_pass(item: dict[str, Any]) -> bool:
    return bool((item.get("score") or {}).get("case_pass"))


def _behavior(item: dict[str, Any]) -> bool:
    return bool((item.get("score") or {}).get("behavior_correct"))


def _claims(trace: dict[str, Any]) -> tuple[int, int]:
    result = (trace.get("result") or {})
    claims = result.get("requirement_claims") or {}
    evidence = result.get("requirement_evidence") or {}
    claim_count = sum(len(values) for values in claims.values() if isinstance(values, list))
    proof_bound = sum(
        len(values)
        for requirement_id, values in claims.items()
        if isinstance(values, list) and evidence.get(requirement_id)
    )
    return claim_count, proof_bound


def evaluate_pair(dual_path: Path) -> dict[str, Any]:
    dual = json.loads(dual_path.read_text(encoding="utf-8"))
    source_path = _resolve_source(dual, dual_path)
    single = json.loads(source_path.read_text(encoding="utf-8"))
    for key in ("dataset_sha256", "index_id"):
        if dual.get(key) != single.get(key):
            raise ValueError(f"{key} differs between {source_path} and {dual_path}")
    single_by_case = {item["case_id"]: item for item in single.get("items") or []}
    dual_by_case = {item["case_id"]: item for item in dual.get("items") or []}
    case_ids = sorted(set(single_by_case) & set(dual_by_case))
    decisions: Counter[str] = Counter()
    fixed: list[str] = []
    regressed: list[str] = []
    main_failure_alerts: list[str] = []
    main_success_interventions: list[str] = []
    model_called = 0
    proposal_claim_count = 0
    proposal_claim_with_evidence_count = 0
    repair_count = 0
    for case_id in case_ids:
        before = single_by_case[case_id]
        after = dual_by_case[case_id]
        before_pass = _case_pass(before)
        after_pass = _case_pass(after)
        if after_pass and not before_pass:
            fixed.append(case_id)
        elif before_pass and not after_pass:
            regressed.append(case_id)
        trace = before.get("trace") or {}
        claim_count, proof_count = _claims(trace)
        proposal_claim_count += claim_count
        proposal_claim_with_evidence_count += proof_count
        verification = ((after.get("trace") or {}).get("evidence_verification") or {})
        decision = str(verification.get("final_decision") or "no_workflow")
        decisions[decision] += 1
        if verification.get("turns"):
            model_called += 1
        if decision == "accept_repaired":
            repair_count += 1
        intervened = decision in {"abstain", "manual_review", "error"} or (
            verification.get("routed") is True
            and not verification.get("turns")
            and "rejected" in str(verification.get("route_reason", ""))
        )
        if intervened and before_pass:
            main_success_interventions.append(case_id)
        elif intervened and not before_pass:
            main_failure_alerts.append(case_id)
    single_passes = sum(_case_pass(single_by_case[case_id]) for case_id in case_ids)
    dual_passes = sum(_case_pass(dual_by_case[case_id]) for case_id in case_ids)
    single_behavior = sum(_behavior(single_by_case[case_id]) for case_id in case_ids)
    dual_behavior = sum(_behavior(dual_by_case[case_id]) for case_id in case_ids)
    count = len(case_ids)
    return {
        "dataset_id": dual.get("dataset_id"),
        "dataset_sha256": dual.get("dataset_sha256"),
        "index_id": dual.get("index_id"),
        "source_report": source_path.as_posix(),
        "legacy_dual_report": dual_path.resolve().as_posix(),
        "paired_case_count": count,
        "builder_fact_ledger_projection": {
            "claim_count": proposal_claim_count,
            "claim_with_evidence_count": proposal_claim_with_evidence_count,
            "evidence_binding_rate": (
                proposal_claim_with_evidence_count / proposal_claim_count
                if proposal_claim_count
                else None
            ),
        },
        "legacy_auditor": {
            "model_called_case_count": model_called,
            "final_decisions": dict(sorted(decisions.items())),
            "automatic_repair_count": repair_count,
            "main_failure_alert_case_ids": main_failure_alerts,
            "main_success_intervention_case_ids": main_success_interventions,
        },
        "paired_quality": {
            "single_case_pass_rate": single_passes / count if count else None,
            "legacy_dual_case_pass_rate": dual_passes / count if count else None,
            "shadow_case_pass_rate": single_passes / count if count else None,
            "single_behavior_accuracy": single_behavior / count if count else None,
            "legacy_dual_behavior_accuracy": dual_behavior / count if count else None,
            "shadow_behavior_accuracy": single_behavior / count if count else None,
            "fixed_case_ids": fixed,
            "regressed_case_ids": regressed,
            "shadow_fixed_case_ids": [],
            "shadow_regressed_case_ids": [],
        },
    }


def main() -> int:
    args = parse_args()
    paths = [path.resolve(strict=True) for path in (args.dual_report or DEFAULT_REPORTS)]
    datasets = [evaluate_pair(path) for path in paths]
    report = {
        "schema_version": "1",
        "experiment": "agent-collaboration-calibration-dev-shadow-baseline",
        "scope": "offline_projection_no_new_model_calls",
        "executed_at": datetime.now(UTC).isoformat(),
        "datasets": datasets,
        "conclusion": {
            "safe_to_enable_shadow": all(
                not item["paired_quality"]["shadow_regressed_case_ids"]
                for item in datasets
            ),
            "safe_to_grant_correction_authority": all(
                item["legacy_auditor"]["automatic_repair_count"] > 0
                and len(item["paired_quality"]["fixed_case_ids"])
                > len(item["paired_quality"]["regressed_case_ids"])
                for item in datasets
            ),
            "next_required_experiment": (
                "Implement proof-carrying correct decisions and independent evidence tools; "
                "then run fresh calibration/dev traces."
            ),
        },
        "limitations": [
            "Legacy verifier traces are separate-context reviews, not blind independent retrieval.",
            "Shadow projection preserves Builder output, so it proves non-destructive observation only.",
            "No frozen-test trace is used for tuning or promotion decisions.",
        ],
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf(output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"safe_to_enable_shadow={report['conclusion']['safe_to_enable_shadow']}")
    print(
        "safe_to_grant_correction_authority="
        f"{report['conclusion']['safe_to_grant_correction_authority']}"
    )
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
