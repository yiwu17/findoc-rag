from __future__ import annotations

import json
from pathlib import Path

import pytest

from findoc_rag.deepseek_agent import AGENT_PROMPT_REVISION
from findoc_rag.evaluation.frozen_release import (
    FrozenReview,
    audit_frozen_release,
    build_review_ledger_template,
)
from findoc_rag.evidence_verifier import VERIFIER_PROMPT_REVISION

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "evaluation" / "agent-hard-v3-frozen.json"
FROZEN_REVIEWS = (
    ROOT / "data" / "evaluation" / "agent-hard-v3-frozen-review.json"
)


def _complete_run(path: Path, dataset_sha256: str, *, dual: bool) -> None:
    verification = (
        {
            "routed": True,
            "final_decision": "accept_original",
        }
        if dual
        else None
    )
    path.write_text(
        json.dumps(
            {
                "status": "complete",
                "dataset_sha256": dataset_sha256,
                "index_scope": "frozen_test",
                "index_id": "index-frozen",
                "metrics": {
                    "end_to_end_case_pass_rate": 0.5 + (0.1 if dual else 0),
                    "end_to_end_fact_accuracy": 0.8,
                    "behavior_accuracy": 1.0,
                    "claim_citation_completeness": 0.9,
                    "operations": {"model_request_count": 10 + (2 if dual else 0)},
                },
                "items": [
                    {
                        "case_id": "case",
                        "trace": {
                            "prompt_revision": AGENT_PROMPT_REVISION,
                            "evidence_verification": (
                                {**verification, "prompt_revision": VERIFIER_PROMPT_REVISION}
                                if verification is not None
                                else None
                            ),
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def test_unsigned_review_ledger_blocks_external_claims(tmp_path: Path) -> None:
    ledger = build_review_ledger_template(
        FROZEN,
        gold_creator_ids=["gold-author"],
    )
    ledger_path = tmp_path / "reviews.json"
    ledger_path.write_text(ledger.model_dump_json(), encoding="utf-8")

    report = audit_frozen_release(FROZEN, review_ledger_path=ledger_path)

    assert report["ready_for_external_claims"] is False
    assert report["independent_review"]["fully_reviewed_case_count"] == 0
    assert any("double review is incomplete" in item for item in report["blockers"])


def test_repository_frozen_gold_has_complete_human_review() -> None:
    report = audit_frozen_release(FROZEN, review_ledger_path=FROZEN_REVIEWS)

    review = report["independent_review"]
    assert review["fully_reviewed_case_count"] == 48
    assert review["required_case_count"] == 48
    assert review["rejected_case_ids"] == []


def test_complete_independent_reviews_and_paired_runs_open_gate(tmp_path: Path) -> None:
    ledger = build_review_ledger_template(
        FROZEN,
        gold_creator_ids=["gold-author"],
    )
    approvals = [
        FrozenReview(
            reviewer_id=reviewer,
            verdict="approve",
            query_semantics_verified=True,
            evidence_verified=True,
            reference_answer_verified=True,
            calculation_verified=True,
        )
        for reviewer in ("reviewer-a", "reviewer-b")
    ]
    for item in ledger.items:
        item.reviews = approvals
    ledger_path = tmp_path / "reviews.json"
    ledger_path.write_text(ledger.model_dump_json(), encoding="utf-8")
    single = tmp_path / "single.json"
    dual = tmp_path / "dual.json"
    _complete_run(single, ledger.dataset_sha256, dual=False)
    _complete_run(dual, ledger.dataset_sha256, dual=True)

    report = audit_frozen_release(
        FROZEN,
        review_ledger_path=ledger_path,
        single_agent_report_path=single,
        dual_agent_report_path=dual,
        expected_index_id="index-frozen",
    )

    assert report["ready_for_external_claims"] is True
    assert report["paired_ablation"]["metric_deltas"][
        "end_to_end_case_pass_rate"
    ]["absolute_delta"] == pytest.approx(0.1)
    assert report["paired_ablation"]["verifier_routed_case_count"] == 1


def test_stale_prompt_revision_blocks_release(tmp_path: Path) -> None:
    ledger = build_review_ledger_template(FROZEN, gold_creator_ids=["gold-author"])
    approvals = [
        FrozenReview(
            reviewer_id=reviewer,
            verdict="approve",
            query_semantics_verified=True,
            evidence_verified=True,
            reference_answer_verified=True,
            calculation_verified=True,
        )
        for reviewer in ("reviewer-a", "reviewer-b")
    ]
    for item in ledger.items:
        item.reviews = approvals
    ledger_path = tmp_path / "reviews.json"
    ledger_path.write_text(ledger.model_dump_json(), encoding="utf-8")
    single = tmp_path / "single.json"
    dual = tmp_path / "dual.json"
    _complete_run(single, ledger.dataset_sha256, dual=False)
    _complete_run(dual, ledger.dataset_sha256, dual=True)
    dual_payload = json.loads(dual.read_text(encoding="utf-8"))
    dual_payload["items"][0]["trace"]["prompt_revision"] = "stale-prompt-v1"
    dual.write_text(json.dumps(dual_payload), encoding="utf-8")

    report = audit_frozen_release(
        FROZEN,
        review_ledger_path=ledger_path,
        single_agent_report_path=single,
        dual_agent_report_path=dual,
        expected_index_id="index-frozen",
    )

    assert report["ready_for_external_claims"] is False
    assert any("non-current prompt revisions" in item for item in report["blockers"])
