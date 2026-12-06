# rag-citation-verifier

[![CI](https://github.com/kishore2797/rag-citation-verifier/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Zero-dependency **Python 3** post-generation grounding checker for RAG answers. Splits generated responses into sentence-level claims, resolves `[n]` and `[doc-id]` citation markers to source chunks, scores lexical, numeric/date, and entity support, and flags hallucinations and misattributed citations.

---

## Architecture

```mermaid
flowchart LR
  Answer["Generated RAG Answer + SourceChunks"] --> Split["split_claims()<br/>Sentence Segmentation"]
  Split --> Extract["extract_citations()<br/>Parse [n] & [doc-id] Markers"]
  Extract --> Score["Support Scorer<br/>Tokens (50%) · Numbers/Dates (30%) · Entities (20%)"]
  Score --> Flags["Diagnostic Flags<br/>UNSUPPORTED_NUMBER · UNCITED_CLAIM · CITATION_MISMATCH"]
  Flags --> Report["VerificationReport<br/>(Groundedness Score · Markdown / JSON CLI)"]
```

### Verification Flags
| Flag | Trigger Condition |
| :--- | :--- |
| `UNSUPPORTED_NUMBER` | Claim contains a number, currency amount, percentage, or date missing from its cited source chunks. |
| `UNCITED_CLAIM` | Sentence makes an assertion with zero `[n]` or `[doc-id]` citation markers. |
| `CITATION_MISMATCH` | Cited chunk(s) do not adequately support the claim (or marker is unknown), while another uncited chunk in the corpus does. |

---

## Usage

### Python API

```python
from src.verifier import SourceChunk, verify_answer, format_markdown_report

sources = [
    SourceChunk(
        chunk_id="sec-q4-1",
        index=1,
        text="Acme Cloud grew Q4 2025 recurring revenue by 28% year-over-year to $42.5 million.",
    ),
]

answer = "Acme Cloud grew Q4 2025 recurring revenue by 28% to $42.5 million [1]."
report = verify_answer(answer, sources)
print(format_markdown_report(report))
```

### CLI Demo & Gate

```bash
# Run built-in sample fixture (Markdown table)
python3 -m src.cli

# Export structured JSON report
python3 -m src.cli --format json --out report.json

# Fail CI if any claim is ungrounded
python3 -m src.cli --fail-on-ungrounded
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

[MIT](./LICENSE)
