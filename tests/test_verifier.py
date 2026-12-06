"""Unit tests covering grounded claims, UNSUPPORTED_NUMBER, UNCITED_CLAIM, CITATION_MISMATCH, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from src.verifier import (
    SourceChunk,
    extract_citations,
    format_markdown_report,
    split_claims,
    verify_answer,
)


class TestClaimSplittingAndCitations(unittest.TestCase):
    def test_split_claims_preserves_decimals_abbreviations_and_citations(self) -> None:
        text = (
            "Revenue reached $42.5 million in Q4 2025 (e.g. North America) [1]. "
            "Uptime remained 99.95% across zones [ops-sla-2]! "
            "Did latency stay under 200 ms [2]?"
        )
        claims = split_claims(text)
        self.assertEqual(len(claims), 3)
        self.assertTrue(claims[0].endswith("[1]."))
        self.assertTrue(claims[1].endswith("[ops-sla-2]!"))

        clean, markers = extract_citations("Latency was 185 ms [ops-sla-2][2]. See [docs](https://example.com).")
        self.assertEqual(markers, ["ops-sla-2", "2"])
        self.assertNotIn("[ops-sla-2]", clean)
        self.assertIn("[docs](https://example.com)", clean)

    def test_empty_answer_returns_perfect_groundedness_and_zero_claims(self) -> None:
        report = verify_answer("   ", [])
        self.assertEqual(report.total_claims, 0)
        self.assertEqual(report.groundedness_score, 1.0)


class TestVerificationFlags(unittest.TestCase):
    def setUp(self) -> None:
        self.sources = [
            SourceChunk(
                chunk_id="ntrs-001",
                index=1,
                title="AutoNav Spec",
                text=(
                    "Mars Perseverance rover AutoNav achieved 34% faster terrain traversal "
                    "on Sol 412 using stereo hazard avoidance at 120V bus power."
                ),
            ),
            SourceChunk(
                chunk_id="ntrs-002",
                index=2,
                title="PIXL Calibration",
                text=(
                    "PIXL X-ray spectrometer completed calibration on 2024-06-15 with 0.12 mm "
                    "spot accuracy and 99.4% spectral fidelity."
                ),
            ),
        ]

    def test_fully_grounded_answer_with_numeric_and_doc_id_citations(self) -> None:
        answer = (
            "Mars Perseverance rover AutoNav achieved 34% faster terrain traversal on Sol 412 [1]. "
            "PIXL X-ray spectrometer completed calibration on 2024-06-15 with 0.12 mm spot accuracy [ntrs-002]."
        )
        report = verify_answer(answer, self.sources)
        self.assertEqual(report.total_claims, 2)
        self.assertEqual(report.grounded_claims, 2)
        self.assertEqual(report.flagged_claims, 0)
        self.assertEqual(report.groundedness_score, 1.0)
        self.assertTrue(all(len(c.flags) == 0 for c in report.claims))

    def test_flags_unsupported_number_and_date(self) -> None:
        answer = (
            "Mars Perseverance rover AutoNav achieved 68% faster terrain traversal on Sol 412 [1]."
        )
        report = verify_answer(answer, self.sources)
        self.assertEqual(report.flagged_claims, 1)
        self.assertIn("UNSUPPORTED_NUMBER", report.claims[0].flags)
        self.assertIn("68%", report.claims[0].missing_numbers)
        self.assertFalse(report.claims[0].grounded)

    def test_flags_uncited_claim_and_suggests_matching_chunk(self) -> None:
        answer = "PIXL X-ray spectrometer completed calibration on 2024-06-15 with 0.12 mm spot accuracy."
        report = verify_answer(answer, self.sources)
        self.assertEqual(report.flagged_claims, 1)
        self.assertEqual(report.claims[0].flags, ["UNCITED_CLAIM"])
        self.assertEqual(report.claims[0].suggested_chunk_id, "ntrs-002")

    def test_flags_citation_mismatch_when_other_chunk_supports_claim(self) -> None:
        # Claim about PIXL wrongly cites chunk [1] (AutoNav) instead of [2] (ntrs-002)
        answer = (
            "PIXL X-ray spectrometer completed calibration on 2024-06-15 with 0.12 mm "
            "spot accuracy [1]."
        )
        report = verify_answer(answer, self.sources)
        self.assertEqual(report.flagged_claims, 1)
        self.assertIn("CITATION_MISMATCH", report.claims[0].flags)
        self.assertEqual(report.claims[0].suggested_chunk_id, "ntrs-002")
        self.assertGreaterEqual(report.claims[0].suggested_support_score, 0.55)

    def test_multi_citation_synthesis_combines_cited_chunks(self) -> None:
        answer = (
            "AutoNav achieved 34% faster terrain traversal while PIXL delivered 99.4% spectral fidelity [1][ntrs-002]."
        )
        report = verify_answer(answer, self.sources)
        self.assertEqual(report.grounded_claims, 1)
        self.assertEqual(report.claims[0].resolved_chunk_ids, ["ntrs-001", "ntrs-002"])

    def test_markdown_report_and_cli_modes(self) -> None:
        report = verify_answer(
            "PIXL X-ray spectrometer completed calibration on 2024-06-15 [1].",
            self.sources,
        )
        md = format_markdown_report(report)
        self.assertIn("## RAG Citation Verification Report", md)
        self.assertIn("`CITATION_MISMATCH`", md)

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "report.json"
            proc = subprocess.run(
                [sys.executable, "-m", "src.cli", "--format", "json", "--out", str(out_json)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["total_claims"], 4)
            self.assertEqual(payload["grounded_claims"], 1)
            self.assertGreaterEqual(payload["flag_counts"]["UNSUPPORTED_NUMBER"], 1)
            self.assertEqual(payload["flag_counts"]["UNCITED_CLAIM"], 1)
            self.assertEqual(payload["flag_counts"]["CITATION_MISMATCH"], 1)

            gate_proc = subprocess.run(
                [sys.executable, "-m", "src.cli", "--fail-on-ungrounded"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gate_proc.returncode, 1)


if __name__ == "__main__":
    unittest.main()
