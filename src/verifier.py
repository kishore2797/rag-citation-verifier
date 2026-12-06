"""Post-generation grounding checker for RAG answers and source citations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Iterable

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "must", "no", "not", "of", "on", "or", "our",
    "out", "over", "per", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "you",
})

CITATION_MARKER_RE = re.compile(r"\[([A-Za-z0-9_.:#-]+)\](?!\()")
NUMBER_OR_DATE_RE = re.compile(
    r"(?:\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|[$€£]?\d[\d,]*(?:\.\d+)?%?)"
)
ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9-]{1,}(?:\s+[A-Z][A-Za-z0-9-]{1,})*)\b")

_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Ms|Mrs|Prof|Inc|Ltd|U\.S|U\.K)\.$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SourceChunk:
    """A retrieved source chunk eligible for citation verification."""

    chunk_id: str
    text: str
    index: int | None = None
    title: str = ""


@dataclass(frozen=True)
class ClaimVerification:
    """Verification outcome and diagnostics for a single sentence claim."""

    claim_index: int
    raw_claim: str
    clean_claim: str
    cited_markers: list[str]
    resolved_chunk_ids: list[str]
    support_score: float
    token_overlap: float
    numeric_match_ratio: float
    entity_match_ratio: float
    missing_numbers: list[str]
    missing_entities: list[str]
    flags: list[str]
    grounded: bool
    suggested_chunk_id: str | None = None
    suggested_support_score: float = 0.0


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate RAG answer groundedness report."""

    answer: str
    total_claims: int
    grounded_claims: int
    flagged_claims: int
    groundedness_score: float
    support_threshold: float
    flag_counts: dict[str, int]
    claims: list[ClaimVerification] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def split_claims(answer_text: str) -> list[str]:
    """Split an answer into sentence-level claims without breaking decimals or abbreviations."""
    if not isinstance(answer_text, str) or not answer_text.strip():
        return []

    normalized = " ".join(answer_text.strip().split())
    claims: list[str] = []
    start = 0
    length = len(normalized)

    for i, ch in enumerate(normalized):
        if ch not in ".!?":
            continue

        # Protect decimal numbers like 3.14 or 99.5%
        if ch == "." and i > 0 and i + 1 < length:
            if normalized[i - 1].isdigit() and normalized[i + 1].isdigit():
                continue

        # Include any trailing closing quote/bracket or citation markers attached before space
        end = i + 1
        while end < length and normalized[end] in "\"')]":
            end += 1

        # Must be followed by whitespace or end-of-string to terminate a sentence
        if end < length and not normalized[end].isspace():
            continue

        candidate = normalized[start:end].strip()
        if _ABBREV_RE.search(candidate):
            continue

        if candidate:
            claims.append(candidate)
        start = end

    tail = normalized[start:].strip()
    if tail:
        claims.append(tail)

    return claims


def extract_citations(claim_text: str) -> tuple[str, list[str]]:
    """Extract `[n]` or `[doc-id]` citation markers and return `(clean_text, markers)`."""
    markers = CITATION_MARKER_RE.findall(claim_text)
    cleaned = CITATION_MARKER_RE.sub("", claim_text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned).strip()
    return cleaned, markers


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _normalize_numeric_token(token: str) -> str:
    cleaned = token.strip().lstrip("$€£").replace(",", "")
    return cleaned


def _extract_numbers_and_dates(text: str) -> list[str]:
    found = NUMBER_OR_DATE_RE.findall(text)
    seen: list[str] = []
    for raw in found:
        norm = _normalize_numeric_token(raw)
        if norm and norm not in seen:
            seen.append(norm)
    return seen


def _extract_entities(clean_claim: str) -> list[str]:
    entities: list[str] = []
    for match in ENTITY_RE.finditer(clean_claim):
        ent = match.group(0).strip()
        # Skip plain sentence-opening words unless multi-word or all-caps acronym
        if match.start() == 0 and " " not in ent and not ent.isupper():
            continue
        if ent.lower() in STOPWORDS:
            continue
        if ent not in entities:
            entities.append(ent)
    return entities


def _score_claim_against_text(claim_clean: str, source_text: str) -> dict[str, Any]:
    claim_tokens = _tokenize_content(claim_clean)
    source_tokens = _tokenize_content(source_text)

    if claim_tokens:
        token_overlap = len(claim_tokens & source_tokens) / len(claim_tokens)
    else:
        token_overlap = 1.0

    claim_numbers = _extract_numbers_and_dates(claim_clean)
    source_numbers = set(_extract_numbers_and_dates(source_text))
    missing_numbers: list[str] = []
    for num in claim_numbers:
        if num in source_numbers:
            continue
        # Also match raw substring without trailing % or with commas in source
        bare = num.rstrip("%")
        if bare and (bare in source_numbers or f"{bare}%" in source_numbers):
            continue
        missing_numbers.append(num)

    numeric_ratio = (
        (len(claim_numbers) - len(missing_numbers)) / len(claim_numbers)
        if claim_numbers
        else 1.0
    )

    entities = _extract_entities(claim_clean)
    source_lower = source_text.lower()
    missing_entities = [ent for ent in entities if ent.lower() not in source_lower]
    entity_ratio = (
        (len(entities) - len(missing_entities)) / len(entities)
        if entities
        else 1.0
    )

    support_score = (
        0.50 * token_overlap
        + 0.30 * numeric_ratio
        + 0.20 * entity_ratio
    )
    if missing_numbers:
        support_score *= 0.65

    return {
        "support_score": round(min(1.0, max(0.0, support_score)), 4),
        "token_overlap": round(token_overlap, 4),
        "numeric_match_ratio": round(numeric_ratio, 4),
        "entity_match_ratio": round(entity_ratio, 4),
        "missing_numbers": missing_numbers,
        "missing_entities": missing_entities,
    }


def _normalize_sources(sources: Iterable[SourceChunk | dict[str, Any]]) -> list[SourceChunk]:
    normalized: list[SourceChunk] = []
    for pos, item in enumerate(sources, start=1):
        if isinstance(item, SourceChunk):
            normalized.append(
                SourceChunk(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    index=item.index if item.index is not None else pos,
                    title=item.title,
                )
            )
        elif isinstance(item, dict):
            chunk_id = str(item.get("chunk_id") or item.get("id") or pos)
            text = str(item.get("text") or item.get("content") or "")
            idx = item.get("index")
            title = str(item.get("title") or "")
            normalized.append(
                SourceChunk(
                    chunk_id=chunk_id,
                    text=text,
                    index=int(idx) if idx is not None else pos,
                    title=title,
                )
            )
        else:
            raise TypeError("Each source must be a SourceChunk or dict")
    return normalized


def _resolve_marker(
    marker: str,
    by_index: dict[int, SourceChunk],
    by_id: dict[str, SourceChunk],
) -> SourceChunk | None:
    if marker.isdigit():
        return by_index.get(int(marker))
    lowered = marker.lower()
    if lowered in by_id:
        return by_id[lowered]
    base = lowered.split("#", 1)[0]
    return by_id.get(base)


def verify_answer(
    answer_text: str,
    sources: Iterable[SourceChunk | dict[str, Any]],
    support_threshold: float = 0.55,
) -> VerificationReport:
    """Verify every sentence claim in `answer_text` against provided `sources`."""
    if not (0.0 <= support_threshold <= 1.0):
        raise ValueError("support_threshold must be between 0.0 and 1.0")

    source_list = _normalize_sources(sources)
    by_index = {chunk.index: chunk for chunk in source_list if chunk.index is not None}
    by_id = {chunk.chunk_id.lower(): chunk for chunk in source_list}

    raw_claims = split_claims(answer_text)
    verified_claims: list[ClaimVerification] = []
    flag_counts: dict[str, int] = {
        "UNSUPPORTED_NUMBER": 0,
        "UNCITED_CLAIM": 0,
        "CITATION_MISMATCH": 0,
    }

    for idx, raw_claim in enumerate(raw_claims, start=1):
        clean_claim, markers = extract_citations(raw_claim)
        resolved_chunks: list[SourceChunk] = []
        unresolved_markers: list[str] = []

        for marker in markers:
            chunk = _resolve_marker(marker, by_index, by_id)
            if chunk is None:
                unresolved_markers.append(marker)
            elif chunk not in resolved_chunks:
                resolved_chunks.append(chunk)

        # Find the best supporting chunk across the full source list
        best_overall_chunk: SourceChunk | None = None
        best_overall_metrics: dict[str, Any] | None = None
        for chunk in source_list:
            metrics = _score_claim_against_text(clean_claim, chunk.text)
            if (
                best_overall_metrics is None
                or metrics["support_score"] > best_overall_metrics["support_score"]
            ):
                best_overall_chunk = chunk
                best_overall_metrics = metrics

        flags: list[str] = []
        cited_ids = [c.chunk_id for c in resolved_chunks]

        if not markers:
            flags.append("UNCITED_CLAIM")
            metrics = _score_claim_against_text(clean_claim, "")
            if best_overall_metrics and best_overall_metrics["missing_numbers"]:
                flags.append("UNSUPPORTED_NUMBER")
                metrics["missing_numbers"] = best_overall_metrics["missing_numbers"]
        elif not resolved_chunks:
            metrics = _score_claim_against_text(clean_claim, "")
            flags.append("CITATION_MISMATCH")
        else:
            combined_cited_text = "\n".join(c.text for c in resolved_chunks)
            metrics = _score_claim_against_text(clean_claim, combined_cited_text)

            if metrics["missing_numbers"]:
                flags.append("UNSUPPORTED_NUMBER")

            # Flag mismatch if cited chunks fail threshold (or miss numbers) while an uncited chunk supports it
            cited_insufficient = (
                metrics["support_score"] < support_threshold
                or bool(metrics["missing_numbers"])
                or bool(unresolved_markers)
            )
            if (
                cited_insufficient
                and best_overall_chunk is not None
                and best_overall_metrics is not None
                and best_overall_chunk.chunk_id not in cited_ids
                and best_overall_metrics["support_score"] >= support_threshold
                and best_overall_metrics["support_score"] > metrics["support_score"]
            ):
                flags.append("CITATION_MISMATCH")

        for flag in flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

        grounded = len(flags) == 0 and metrics["support_score"] >= support_threshold
        verified_claims.append(
            ClaimVerification(
                claim_index=idx,
                raw_claim=raw_claim,
                clean_claim=clean_claim,
                cited_markers=markers,
                resolved_chunk_ids=cited_ids,
                support_score=metrics["support_score"],
                token_overlap=metrics["token_overlap"],
                numeric_match_ratio=metrics["numeric_match_ratio"],
                entity_match_ratio=metrics["entity_match_ratio"],
                missing_numbers=metrics["missing_numbers"],
                missing_entities=metrics["missing_entities"],
                flags=flags,
                grounded=grounded,
                suggested_chunk_id=best_overall_chunk.chunk_id if best_overall_chunk else None,
                suggested_support_score=(
                    best_overall_metrics["support_score"] if best_overall_metrics else 0.0
                ),
            )
        )

    total_claims = len(verified_claims)
    grounded_claims = sum(1 for c in verified_claims if c.grounded)
    flagged_claims = total_claims - grounded_claims
    groundedness_score = (
        round(grounded_claims / total_claims, 4) if total_claims > 0 else 1.0
    )

    return VerificationReport(
        answer=answer_text,
        total_claims=total_claims,
        grounded_claims=grounded_claims,
        flagged_claims=flagged_claims,
        groundedness_score=groundedness_score,
        support_threshold=support_threshold,
        flag_counts=flag_counts,
        claims=verified_claims,
    )


def format_markdown_report(report: VerificationReport) -> str:
    """Render a VerificationReport as a structured Markdown summary table."""
    lines = [
        "## RAG Citation Verification Report",
        "",
        f"- **Groundedness Score:** {report.groundedness_score * 100:.1f}% "
        f"({report.grounded_claims}/{report.total_claims} claims grounded)",
        f"- **Support Threshold:** {report.support_threshold:.2f}",
        f"- **Flag Summary:** "
        f"`UNSUPPORTED_NUMBER`: {report.flag_counts.get('UNSUPPORTED_NUMBER', 0)} · "
        f"`UNCITED_CLAIM`: {report.flag_counts.get('UNCITED_CLAIM', 0)} · "
        f"`CITATION_MISMATCH`: {report.flag_counts.get('CITATION_MISMATCH', 0)}",
        "",
        "| # | Status | Cited | Support | Flags | Suggested Source | Claim |",
        "| :---: | :---: | :--- | ---: | :--- | :--- | :--- |",
    ]

    for claim in report.claims:
        status = "GROUNDED" if claim.grounded else "FLAGGED"
        cited = ", ".join(f"`[{m}]`" for m in claim.cited_markers) or "*(none)*"
        flags = ", ".join(f"`{f}`" for f in claim.flags) or "—"
        suggested = (
            f"`{claim.suggested_chunk_id}` ({claim.suggested_support_score:.2f})"
            if claim.suggested_chunk_id
            else "—"
        )
        safe_claim = claim.clean_claim.replace("|", "\\|")
        lines.append(
            f"| {claim.claim_index} | **{status}** | {cited} | "
            f"{claim.support_score:.2f} | {flags} | {suggested} | {safe_claim} |"
        )

    return "\n".join(lines)
