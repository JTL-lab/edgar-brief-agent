"""Split risk sections into paragraph-level analysis units.

The retrieval chunks in :mod:`edgar_brief.chunking` pack text up to a
fixed size, so inserting one paragraph shifts every later chunk
boundary. That is fine for search and bad for comparing two years.
Units follow the filing's own paragraphs instead, so an edit to one
paragraph changes one unit.
"""

from __future__ import annotations

import re

import pandas as pd

UNIT_COLUMNS = [
    "unit_id",
    "cik",
    "ticker",
    "company",
    "industry",
    "fiscal_year",
    "section",
    "section_title",
    "filing_url",
    "position",
    "text",
    "n_chars",
]
_METADATA = UNIT_COLUMNS[1:9]
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
_PAGE_NUMBER = re.compile(r"\d{1,3}")


def _paragraphs(text: str) -> list[str]:
    """Split text into paragraphs, repairing page-break artefacts.

    Filings converted from paged documents leave a bare page number
    between paragraphs and can cut a sentence in two. Page numbers are
    dropped, and a paragraph that starts with a lower-case letter is
    joined to the one before it.
    """
    paragraphs: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph or _PAGE_NUMBER.fullmatch(paragraph):
            continue
        if paragraphs and paragraph[0].islower():
            paragraphs[-1] = f"{paragraphs[-1]} {paragraph}"
        else:
            paragraphs.append(paragraph)
    return paragraphs


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Break an over-long paragraph at sentence ends."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(paragraph):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_units(
    text: str, *, min_chars: int = 250, max_chars: int = 1600
) -> list[str]:
    """Split section text into units of roughly one paragraph.

    Headings and bullet fragments are too short to carry meaning alone,
    so short paragraphs are merged forward until a unit reaches
    ``min_chars``; this also attaches a heading to the text it
    introduces. Paragraphs over ``max_chars`` are split at sentence
    ends so every unit fits the embedding model's 512-token input.

    Args:
        text: Section text with blank lines between paragraphs.
        min_chars: Smallest unit, except possibly the last.
        max_chars: Largest unit (a single longer sentence is kept whole).

    Returns:
        The units, in document order.
    """
    units: list[str] = []
    pending = ""
    for paragraph in _paragraphs(text):
        candidate = f"{pending}\n{paragraph}".strip()
        if len(candidate) > max_chars and pending:
            # Adding this paragraph would overflow: close the unit first.
            units.append(pending)
            candidate = paragraph
        if len(candidate) > max_chars:
            *full, candidate = _split_long(candidate, max_chars)
            units.extend(full)
        if len(candidate) >= min_chars:
            units.append(candidate)
            pending = ""
        else:
            pending = candidate
    if pending:
        units.append(pending)
    return units


def build_units(
    filings: pd.DataFrame,
    *,
    section: str = "risk_factors",
    min_chars: int = 250,
    max_chars: int = 1600,
) -> pd.DataFrame:
    """Build the unit table for one section of every stored filing.

    Args:
        filings: Output of :func:`edgar_brief.ingestion.load_filings`.
        section: Section to analyse. Risk factors are the default
            because companies must update them every year and they are
            organised by topic.
        min_chars: See :func:`split_units`.
        max_chars: See :func:`split_units`.

    Returns:
        One row per unit with :data:`UNIT_COLUMNS`. ``unit_id`` looks
        like ``MSFT-2026-risk_factors-u0042``.
    """
    rows = []
    for filing in filings[filings["section"] == section].itertuples():
        texts = split_units(
            filing.text, min_chars=min_chars, max_chars=max_chars
        )
        for position, text in enumerate(texts):
            rows.append(
                {
                    "unit_id": (
                        f"{filing.ticker or filing.cik}-{filing.fiscal_year}"
                        f"-{section}-u{position:04d}"
                    ),
                    **{name: getattr(filing, name) for name in _METADATA},
                    "position": position,
                    "text": text,
                    "n_chars": len(text),
                }
            )
    return pd.DataFrame(rows, columns=UNIT_COLUMNS)
