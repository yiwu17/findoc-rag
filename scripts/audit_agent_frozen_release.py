"""Audit the paired single/dual-Agent frozen release gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from findoc_rag.evaluation.frozen_release import audit_frozen_release


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/agent-hard-v3-frozen.json"),
    )
    parser.add_argument(
        "--review-ledger",
        type=Path,
        default=Path("data/evaluation/agent-hard-v3-frozen-review.json"),
    )
    parser.add_argument(
        "--single-agent-report",
        type=Path,
        default=Path("reports/agent/agent-hard-v3-frozen-single-agent.json"),
    )
    parser.add_argument(
        "--dual-agent-report",
        type=Path,
        default=Path("reports/agent/agent-hard-v3-frozen-dual-agent.json"),
    )
    parser.add_argument("--expected-index-id", default="ef0210d6e04c3a281cdf")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/validation/agent-hard-v3-frozen-release.json"),
    )
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    report = audit_frozen_release(
        args.dataset,
        review_ledger_path=args.review_ledger,
        single_agent_report_path=args.single_agent_report,
        dual_agent_report_path=args.dual_agent_report,
        expected_index_id=args.expected_index_id or None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ready_for_external_claims={report['ready_for_external_claims']}")
    print(f"blocker_count={len(report['blockers'])}")
    print(f"output={args.output.resolve()}")
    if args.require_ready and not report["ready_for_external_claims"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
