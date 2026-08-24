"""Release gate for paired single-Agent and verifier-enabled frozen runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from findoc_rag.agent_evaluation import AgentHardDataset


class FrozenReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(min_length=1, max_length=100)
    verdict: Literal["approve", "reject"]
    query_semantics_verified: bool
    evidence_verified: bool
    reference_answer_verified: bool
    calculation_verified: bool | None = None
    notes: str = Field(default="", max_length=1000)


class FrozenReviewItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    reviews: list[FrozenReview] = Field(default_factory=list)


class FrozenReviewLedger(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1"] = "1"
    dataset_id: str
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    gold_creator_ids: list[str] = Field(min_length=1)
    required_independent_reviewers: int = Field(default=2, ge=1)
    items: list[FrozenReviewItem]


def dataset_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_review_ledger_template(
    dataset_path: Path,
    *,
    gold_creator_ids: list[str],
) -> FrozenReviewLedger:
    dataset = AgentHardDataset.model_validate_json(dataset_path.read_bytes())
    return FrozenReviewLedger(
        dataset_id=dataset.dataset_id,
        dataset_sha256=dataset_sha256(dataset_path),
        gold_creator_ids=gold_creator_ids,
        items=[FrozenReviewItem(case_id=case.case_id) for case in dataset.cases],
    )


def _review_audit(
    dataset: AgentHardDataset,
    dataset_digest: str,
    ledger: FrozenReviewLedger | None,
) -> tuple[dict[str, Any], list[str]]:
    blockers: list[str] = []
    if ledger is None:
        return {
            "ledger_present": False,
            "fully_reviewed_case_count": 0,
            "required_case_count": len(dataset.cases),
        }, ["independent review ledger is missing"]
    if ledger.dataset_id != dataset.dataset_id:
        blockers.append("review ledger dataset_id does not match frozen dataset")
    if ledger.dataset_sha256 != dataset_digest:
        blockers.append("review ledger dataset SHA-256 does not match frozen dataset")
    item_by_id = {item.case_id: item for item in ledger.items}
    expected_ids = {case.case_id for case in dataset.cases}
    if set(item_by_id) != expected_ids:
        blockers.append("review ledger case membership does not match frozen dataset")

    fully_reviewed: list[str] = []
    rejected: list[str] = []
    creator_ids = set(ledger.gold_creator_ids)
    for case in dataset.cases:
        item = item_by_id.get(case.case_id)
        if item is None:
            continue
        approved = {
            review.reviewer_id
            for review in item.reviews
            if review.verdict == "approve"
            and review.reviewer_id not in creator_ids
            and review.query_semantics_verified
            and review.evidence_verified
            and review.reference_answer_verified
            and (
                case.task_type != "calculate"
                or review.calculation_verified is True
            )
        }
        if any(review.verdict == "reject" for review in item.reviews):
            rejected.append(case.case_id)
        if len(approved) >= ledger.required_independent_reviewers:
            fully_reviewed.append(case.case_id)
    if rejected:
        blockers.append(f"{len(rejected)} frozen cases have a rejecting human review")
    if len(fully_reviewed) != len(dataset.cases):
        blockers.append(
            "independent double review is incomplete: "
            f"{len(fully_reviewed)}/{len(dataset.cases)} cases"
        )
    return {
        "ledger_present": True,
        "required_independent_reviewers": ledger.required_independent_reviewers,
        "fully_reviewed_case_count": len(fully_reviewed),
        "required_case_count": len(dataset.cases),
        "rejected_case_ids": rejected,
    }, blockers


def _run_audit(
    label: str,
    path: Path | None,
    *,
    dataset_digest: str,
    expected_index_id: str | None,
) -> tuple[dict[str, Any], list[str], dict[str, Any] | None]:
    blockers: list[str] = []
    if path is None or not path.is_file():
        return {"present": False}, [f"{label} frozen report is missing"], None
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        blockers.append(f"{label} report status is not complete")
    if report.get("dataset_sha256") != dataset_digest:
        blockers.append(f"{label} report dataset SHA-256 does not match")
    if report.get("index_scope") != "frozen_test":
        blockers.append(f"{label} report is not bound to frozen_test scope")
    if expected_index_id and report.get("index_id") != expected_index_id:
        blockers.append(f"{label} report index_id does not match sealed frozen index")
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        blockers.append(f"{label} report has no metrics")
    prompt_revisions = _collect_prompt_revisions(report)
    unexpected_revisions = sorted(prompt_revisions - _current_prompt_revisions())
    if not prompt_revisions:
        blockers.append(f"{label} report has no prompt revision identity")
    elif unexpected_revisions:
        blockers.append(
            f"{label} report was produced by non-current prompt revisions: "
            + ", ".join(unexpected_revisions)
        )
    return {
        "present": True,
        "path": path.resolve().as_posix(),
        "status": report.get("status"),
        "index_id": report.get("index_id"),
        "metrics": metrics,
        "prompt_revisions": sorted(prompt_revisions),
        "current_prompt_contract": not unexpected_revisions,
    }, blockers, report


def _collect_prompt_revisions(value: Any) -> set[str]:
    revisions: set[str] = set()
    if isinstance(value, dict):
        revision = value.get("prompt_revision")
        if isinstance(revision, str) and revision:
            revisions.add(revision)
        for nested in value.values():
            revisions.update(_collect_prompt_revisions(nested))
    elif isinstance(value, list):
        for nested in value:
            revisions.update(_collect_prompt_revisions(nested))
    return revisions


def _current_prompt_revisions() -> set[str]:
    from findoc_rag.deepseek_agent import (
        AGENT_PROMPT_REVISION,
        CALCULATE_PROMPT_REVISION,
        EXTRACT_PROMPT_REVISION,
        VISUAL_GRAPH_PROMPT_REVISION,
    )
    from findoc_rag.evidence_verifier import (
        VERIFIER_ABLATION_PROMPT_REVISION,
        VERIFIER_PROMPT_REVISION,
    )

    return {
        AGENT_PROMPT_REVISION,
        CALCULATE_PROMPT_REVISION,
        EXTRACT_PROMPT_REVISION,
        VISUAL_GRAPH_PROMPT_REVISION,
        VERIFIER_PROMPT_REVISION,
        VERIFIER_ABLATION_PROMPT_REVISION,
    }


def _ablation(single: dict[str, Any] | None, dual: dict[str, Any] | None) -> dict[str, Any] | None:
    if single is None or dual is None:
        return None
    single_metrics = single.get("metrics") or {}
    dual_metrics = dual.get("metrics") or {}
    keys = (
        "end_to_end_case_pass_rate",
        "end_to_end_fact_accuracy",
        "behavior_accuracy",
        "claim_citation_completeness",
    )
    deltas = {}
    for key in keys:
        before = single_metrics.get(key)
        after = dual_metrics.get(key)
        deltas[key] = {
            "single_agent": before,
            "dual_agent": after,
            "absolute_delta": (
                after - before
                if isinstance(before, (int, float)) and isinstance(after, (int, float))
                else None
            ),
        }
    dual_items = dual.get("items") or []
    routed = [
        item
        for item in dual_items
        if (
            ((item.get("trace") or {}).get("evidence_verification") or {}).get("routed")
            is True
        )
    ]
    verification_workflow = [
        item
        for item in dual_items
        if (item.get("trace") or {}).get("evidence_verification") is not None
    ]
    model_called = [
        item
        for item in verification_workflow
        if ((item.get("trace") or {}).get("evidence_verification") or {}).get("turns")
    ]
    pre_model_gate = [item for item in routed if item not in model_called]
    decisions: dict[str, int] = {}
    for item in routed:
        decision = item["trace"]["evidence_verification"].get("final_decision", "unknown")
        decisions[decision] = decisions.get(decision, 0) + 1
    single_by_case = {item["case_id"]: item for item in single.get("items") or []}
    dual_by_case = {item["case_id"]: item for item in dual_items}
    fixed: list[str] = []
    regressed: list[str] = []
    for case_id in sorted(set(single_by_case) & set(dual_by_case)):
        before = bool((single_by_case[case_id].get("score") or {}).get("case_pass"))
        after = bool((dual_by_case[case_id].get("score") or {}).get("case_pass"))
        if after and not before:
            fixed.append(case_id)
        elif before and not after:
            regressed.append(case_id)
    return {
        "paired_case_count": len(dual_items),
        "metric_deltas": deltas,
        "verification_workflow_case_count": len(verification_workflow),
        "verifier_routed_case_count": len(routed),
        "verifier_model_called_case_count": len(model_called),
        "pre_model_gate_case_count": len(pre_model_gate),
        "verifier_final_decisions": dict(sorted(decisions.items())),
        "fixed_case_ids": fixed,
        "regressed_case_ids": regressed,
        "net_case_change": len(fixed) - len(regressed),
        "single_operations": single_metrics.get("operations"),
        "dual_operations": dual_metrics.get("operations"),
    }


def audit_frozen_release(
    dataset_path: Path,
    *,
    review_ledger_path: Path | None = None,
    single_agent_report_path: Path | None = None,
    dual_agent_report_path: Path | None = None,
    expected_index_id: str | None = None,
) -> dict[str, Any]:
    dataset = AgentHardDataset.model_validate_json(dataset_path.read_bytes())
    digest = dataset_sha256(dataset_path)
    blockers: list[str] = []
    if dataset.index_scope != "frozen_test":
        blockers.append("dataset index_scope is not frozen_test")
    ledger = (
        FrozenReviewLedger.model_validate_json(review_ledger_path.read_bytes())
        if review_ledger_path is not None and review_ledger_path.is_file()
        else None
    )
    review, review_blockers = _review_audit(dataset, digest, ledger)
    single, single_blockers, single_report = _run_audit(
        "single_agent",
        single_agent_report_path,
        dataset_digest=digest,
        expected_index_id=expected_index_id,
    )
    dual, dual_blockers, dual_report = _run_audit(
        "dual_agent",
        dual_agent_report_path,
        dataset_digest=digest,
        expected_index_id=expected_index_id,
    )
    blockers.extend(review_blockers)
    blockers.extend(single_blockers)
    blockers.extend(dual_blockers)
    return {
        "schema_version": "1",
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": digest,
        "frozen_case_count": len(dataset.cases),
        "expected_index_id": expected_index_id,
        "ready_for_external_claims": not blockers,
        "blockers": blockers,
        "independent_review": review,
        "single_agent_run": single,
        "dual_agent_run": dual,
        "paired_ablation": _ablation(single_report, dual_report),
    }
