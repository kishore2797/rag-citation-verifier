"""Zero-dependency post-generation RAG citation and claim grounding verifier."""

from .verifier import (
    ClaimVerification,
    SourceChunk,
    VerificationReport,
    extract_citations,
    format_markdown_report,
    split_claims,
    verify_answer,
)

__all__ = [
    "ClaimVerification",
    "SourceChunk",
    "VerificationReport",
    "extract_citations",
    "format_markdown_report",
    "split_claims",
    "verify_answer",
]
