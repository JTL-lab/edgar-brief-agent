"""Split filing sections into overlapping, retrieval-sized passages."""

from __future__ import annotations

from typing import Any

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

# rough English average, used without a tokenizer
CHARS_PER_TOKEN = 4 

CHUNK_COLUMNS = [
    "chunk_id",
    "cik",
    "ticker",
    "company",
    "industry",
    "fiscal_year",
    "section",
    "section_title",
    "filing_date",
    "filing_url",
    "chunk_index",
    "text",
]
_METADATA_COLUMNS = [
    c for c in CHUNK_COLUMNS if c not in {"chunk_id", "chunk_index", "text"}
]


def build_splitter(
    chunk_size_tokens: int = 350,
    chunk_overlap_tokens: int = 50,
    tokenizer: Any | None = None,
) -> RecursiveCharacterTextSplitter:
    """Create a splitter that respects paragraph and sentence boundaries.

    Args:
        chunk_size_tokens: Target maximum chunk length in tokens.
        chunk_overlap_tokens: Tokens shared between neighbouring chunks,
            so a sentence cut at a boundary still appears whole in one.
        tokenizer: The embedding model's Hugging Face tokenizer. When
            given, lengths are measured in real tokens. Otherwise we
            approximate from character counts.

    Returns:
        A configured ``RecursiveCharacterTextSplitter``.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]
    if tokenizer is not None:
        return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            separators=separators,
        )
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_tokens * CHARS_PER_TOKEN,
        chunk_overlap=chunk_overlap_tokens * CHARS_PER_TOKEN,
        separators=separators,
    )


def make_chunk_id(
    ticker: str, fiscal_year: int, section: str, index: int
) -> str:
    """Build a readable, unique passage id such as ``MSFT-2025-mdna-0007``.

    Readable ids let a person (or the LLM) cite a passage and let a
    reviewer see at a glance where a quote came from.
    """
    return f"{ticker}-{fiscal_year}-{section}-{index:04d}"


def chunk_filings(
    filings: pd.DataFrame, splitter: RecursiveCharacterTextSplitter
) -> pd.DataFrame:
    """Split every filing section into chunks with inherited metadata.

    Args:
        filings: Table produced by :mod:`edgar_brief.ingestion`.
        splitter: Splitter from :func:`build_splitter`.

    Returns:
        One row per chunk with ``CHUNK_COLUMNS``.
    """
    rows: list[dict[str, Any]] = []
    for record in filings.to_dict("records"):
        pieces = splitter.split_text(record["text"])
        for index, piece in enumerate(pieces):
            row = {name: record[name] for name in _METADATA_COLUMNS}
            row["fiscal_year"] = int(record["fiscal_year"])
            row["cik"] = int(record["cik"])
            row["chunk_index"] = index
            row["chunk_id"] = make_chunk_id(
                record["ticker"],
                row["fiscal_year"],
                record["section"],
                index,
            )
            row["text"] = piece.strip()
            rows.append(row)
    return pd.DataFrame(rows, columns=CHUNK_COLUMNS)
