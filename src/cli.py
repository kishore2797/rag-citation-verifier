"""CLI runner for post-generation RAG citation and claim verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .verifier import SourceChunk, format_markdown_report, verify_answer


def build_sample_fixture() -> tuple[str, list[SourceChunk]]:
    """Return a realistic sample RAG answer and source chunks covering all flag types."""
    sources = [
        SourceChunk(
            chunk_id="sec-q4-1",
            index=1,
            title="Q4 Financial Release",
            text=(
                "Acme Cloud grew Q4 2025 recurring revenue by 28% year-over-year to $42.5 million, "
                "driven by enterprise expansion across North America."
            ),
        ),
        SourceChunk(
            chunk_id="ops-sla-2",
            index=2,
            title="Platform Reliability SLA",
            text=(
                "The Retrieval Gateway maintained 99.95% uptime during Q4 2025 with a p95 query "
                "latency of 185 ms across three availability zones."
            ),
        ),
        SourceChunk(
            chunk_id="sec-guidance-3",
            index=3,
            title="FY2026 Guidance",
            text=(
                "Management projects FY2026 gross margin of 74% and plans to add 120 engineers."
            ),
        ),
    ]

    answer = (
        "Acme Cloud grew Q4 2025 recurring revenue by 28% year-over-year to $42.5 million [1]. "
        "The Retrieval Gateway maintained 99.95% uptime with a p95 latency of 185 ms [sec-q4-1]. "
        "Management expects FY2026 gross margin to reach 89% [3]. "
        "Enterprise expansion across North America accelerated in Q4 2025."
    )
    return answer, sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify RAG answer claims against cited source chunks."
    )
    parser.add_argument("--answer-file", type=Path, default=None)
    parser.add_argument("--sources-file", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        dest="output_format",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--fail-on-ungrounded",
        action="store_true",
        help="Exit with status 1 if any claim is flagged.",
    )
    args = parser.parse_args(argv)

    if args.answer_file and args.sources_file:
        answer_text = args.answer_file.read_text(encoding="utf-8")
        raw_sources = json.loads(args.sources_file.read_text(encoding="utf-8"))
        sources = raw_sources
    else:
        answer_text, sources = build_sample_fixture()

    report = verify_answer(answer_text, sources, support_threshold=args.threshold)
    rendered = (
        report.to_json(indent=2)
        if args.output_format == "json"
        else format_markdown_report(report)
    )
    print(rendered)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")

    if args.fail_on_ungrounded and report.flagged_claims > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
