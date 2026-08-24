"""Create an unsigned independent-review ledger for the sealed Agent frozen split."""

from __future__ import annotations

import argparse
from pathlib import Path

from findoc_rag.evaluation.frozen_release import build_review_ledger_template


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/agent-hard-v3-frozen.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/agent-hard-v3-frozen-review.json"),
    )
    parser.add_argument(
        "--gold-creator-id",
        action="append",
        default=["assistant-source-review"],
    )
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing review ledger: {args.output}")
    ledger = build_review_ledger_template(
        args.dataset,
        gold_creator_ids=list(dict.fromkeys(args.gold_creator_id)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(ledger.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"cases={len(ledger.items)}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
