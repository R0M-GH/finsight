"""
Filing Text Parser
==================
Utilities for processing raw SEC filing text:
  - chunk_filing:          split a large filing into manageable chunks
  - extract_key_sections:  pull out the most analytically relevant sections
  - clean_filing_text:     strip boilerplate and normalize whitespace

SEC 10-K filings can be 100,000+ words. We need to extract the ~8,000 tokens
that matter most for financial analysis and pass those to Nemotron.
"""

import re
from typing import Optional


# ── Section Headers (EDGAR standard Item numbering) ───────────────────────────

# Sections we care about most, in priority order
PRIORITY_SECTIONS = [
    # Financial highlights and management commentary
    r"item\s+7[A-Z.]?\s*[.—–-]?\s*management.s\s+discussion",
    r"item\s+7\s*[.—–-]?\s*management",
    r"management.s\s+discussion\s+and\s+analysis",
    r"md&a",

    # Forward guidance
    r"outlook",
    r"forward.looking",
    r"guidance",
    r"fiscal\s+\d{4}\s+outlook",

    # Financial statements
    r"consolidated\s+statements?\s+of\s+(income|operations|earnings)",
    r"results\s+of\s+operations",
    r"revenue\s+recognition",
    r"segment\s+(information|results|reporting)",

    # Risk factors
    r"item\s+1a\s*[.—–-]?\s*risk\s+factors",
    r"risk\s+factors",

    # Business overview
    r"item\s+1\s*[.—–-]?\s*business",
]

SECTION_BOUNDARY = re.compile(
    r"(item\s+\d+[a-z]?\s*[.—–\-]?\s+[A-Z][^\n]{5,80})",
    re.IGNORECASE
)


def clean_filing_text(text: str) -> str:
    """
    Remove EDGAR boilerplate and normalize the raw filing text.
    - Strips XBRL tags and HTML entities
    - Collapses excessive whitespace
    - Removes page headers/footers and exhibit markers
    """
    # Strip basic HTML tags if present
    text = re.sub(r"<[^>]+>", " ", text)

    # Replace HTML entities
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace(
        "&gt;", ">").replace("&nbsp;", " ").replace("&#8212;", "—")

    # Remove EDGAR filing header metadata
    text = re.sub(
        r"<SEC-DOCUMENT>.*?<DOCUMENT>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r"<TYPE>[^\n]*\n", "", text)

    # Normalize whitespace
    text = re.sub(r"\t+", " ", text)
    text = re.sub(r" {3,}", " ", text)  # Multiple spaces → single
    text = re.sub(r"\n{4,}", "\n\n\n", text)  # Excessive blank lines

    # Remove obvious page numbers / repeated headers
    text = re.sub(r"\n\s*\d+\s*\n", "\n", text)
    text = re.sub(r"Table of Contents\s*\n", "", text, flags=re.IGNORECASE)

    return text.strip()


def extract_key_sections(text: str, max_chars: int = 12000) -> str:
    """
    Extract the most analytically relevant sections from a filing.

    Strategy:
    1. Find Results of Operations (primary source for actual numbers)
    2. Find MD&A section
    3. Find consolidated income statement
    4. Find Risk Factors
    5. Concatenate up to max_chars
    """
    text_lower = text.lower()
    sections_found = []
    seen_starts = set()

    # Each section gets up to 6,000 chars — actual numbers are buried deep
    CHARS_PER_SECTION = 6000

    # Try to find each priority section
    for pattern_str in PRIORITY_SECTIONS:
        pattern = re.compile(pattern_str, re.IGNORECASE)
        match = pattern.search(text_lower)
        if match:
            start = match.start()
            # Deduplicate sections that start within 500 chars of each other
            if any(abs(start - s) < 500 for s in seen_starts):
                continue
            seen_starts.add(start)
            section_text = text[start:start + CHARS_PER_SECTION]
            sections_found.append((start, section_text))
            if len(sections_found) >= 5:
                break

    if sections_found:
        # Sort by position in document (earlier sections first)
        sections_found.sort(key=lambda x: x[0])
        combined = "\n\n[...]\n\n".join(s[1] for _, s in sections_found)
        return combined[:max_chars]

    # Fallback: return the middle 60% of the document where financial content lives
    start_idx = len(text) // 5
    end_idx = start_idx + max_chars
    return text[start_idx:end_idx]


def chunk_filing(text: str, chunk_size: int = 4000, overlap: int = 200) -> list[str]:
    """
    Split a filing into overlapping chunks for processing.
    The overlap ensures that content spanning chunk boundaries isn't missed.

    Used when a filing is too long for a single LLM context window.
    """
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to break at a paragraph boundary
        if end < text_len:
            last_newline = text.rfind("\n\n", start, end)
            if last_newline > start + (chunk_size // 2):
                end = last_newline

        chunks.append(text[start:end])
        start = end - overlap  # overlap for continuity

    return chunks


def extract_financial_tables(text: str) -> str:
    """
    Attempt to extract tabular financial data from filing text.
    Looks for patterns like rows of numbers that resemble income statements.
    """
    # Pattern: lines with a label followed by numbers (typical financial table)
    table_pattern = re.compile(
        r"([A-Za-z\s,()]{5,40})\s+([\$\d,()]+)\s+([\$\d,()]+)",
        re.MULTILINE
    )

    tables = []
    for match in table_pattern.finditer(text):
        label, val1, val2 = match.groups()
        label = label.strip()
        # Filter out noise — only keep lines that look like financial metrics
        if any(kw in label.lower() for kw in [
            "revenue", "income", "profit", "loss", "margin", "cash",
            "expenses", "earnings", "assets", "liabilities", "equity",
            "shares", "capital", "cost", "operating", "net", "total"
        ]):
            tables.append(f"{label}: {val1} | {val2}")

    if tables:
        return "FINANCIAL DATA POINTS:\n" + "\n".join(tables[:50])
    return ""


def get_filing_context(text: str, extractor_max_chars: int = 6000) -> str:
    """
    Prepare filing text for the extractor node.
    Combines key sections + any extractable financial tables.
    """
    cleaned = clean_filing_text(text)
    key_sections = extract_key_sections(cleaned, max_chars=extractor_max_chars - 1000)
    tables = extract_financial_tables(cleaned)

    if tables:
        return key_sections + "\n\n" + tables
    return key_sections
