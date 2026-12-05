"""Download 10-K filings and store their key sections as a tidy table.

The output is one row per (company, fiscal year, section), 
written to a Parquet file for efficient proccessing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from edgar import Company

from edgar_brief.companies import (
    CompanyRef,
    configure_identity,
    resolve_companies,
)
from edgar_brief.config import Settings

logger = logging.getLogger(__name__)

# section key -> (10-K item, human title, TenK attribute in edgartools)
SECTIONS: dict[str, tuple[str, str, str]] = {
    "business": ("Item 1", "Business", "business"),
    "risk_factors": ("Item 1A", "Risk Factors", "risk_factors"),
    "mdna": (
        "Item 7",
        "Management's Discussion and Analysis",
        "management_discussion",
    ),
}

FILING_COLUMNS = [
    "cik",
    "ticker",
    "company",
    "industry",
    "fiscal_year",
    "filing_date",
    "accession_number",
    "filing_url",
    "section",
    "section_title",
    "text",
    "n_chars",
]
_KEY_COLUMNS = ["cik", "accession_number", "section"]


@dataclass
class IngestReport:
    """What happened during an ingestion run.

    Attributes:
        filings: All rows now stored, including earlier runs.
        resolved: Companies matched from the user's queries.
        failures: Query or company -> reason it produced no data.
        skipped_sections: Human-readable notes on sections that were
            missing or too short to keep.
        reused: Tickers served from the local cache without a download.
    """

    filings: pd.DataFrame
    resolved: list[CompanyRef] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    skipped_sections: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks.

    Args:
        text: Raw section text.

    Returns:
        Text with non-breaking spaces replaced, runs of spaces collapsed,
        and at most one blank line between paragraphs.
    """
    text = text.replace("\xa0", " ").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fiscal_year_of(filing: Any) -> int:
    """Return the fiscal year a filing reports on.

    Uses the period of report (the fiscal year end). Falls back to the
    year before the filing date, since 10-Ks are filed after year end.
    """
    period = getattr(filing, "period_of_report", None)
    if period:
        return int(str(period)[:4])
    return int(str(filing.filing_date)[:4]) - 1


def extract_sections(
    tenk: Any, *, min_chars: int = 500
) -> tuple[dict[str, str], list[str]]:
    """Pull the configured sections out of a parsed 10-K.

    Args:
        tenk: An edgartools ``TenK`` object.
        min_chars: Sections shorter than this are treated as parse
            failures (for example a stub that only says "see Part II").

    Returns:
        ``(sections, skipped)`` where ``sections`` maps section key to
        cleaned text and ``skipped`` lists the keys that were dropped.
    """
    sections: dict[str, str] = {}
    skipped: list[str] = []
    for key, (_, _, attribute) in SECTIONS.items():
        try:
            raw = getattr(tenk, attribute, None)
        except Exception:  # noqa: BLE001 - a bad filing must not stop a run
            logger.exception("Failed to parse section '%s'", key)
            raw = None
        text = clean_text(str(raw)) if raw else ""
        if len(text) < min_chars:
            skipped.append(key)
            continue
        sections[key] = text
    return sections, skipped


def fetch_company_rows(
    ref: CompanyRef, *, n_filings: int = 2, min_chars: int = 500
) -> tuple[list[dict[str, Any]], list[str]]:
    """Download a company's most recent 10-Ks and return section rows.

    Args:
        ref: The company to fetch.
        n_filings: How many of the latest annual reports to pull. Two
            enables year-over-year comparison.
        min_chars: Minimum section length to keep.

    Returns:
        ``(rows, notes)`` where ``rows`` follow ``FILING_COLUMNS`` and
        ``notes`` describe any skipped sections.
    """
    filings = (
        Company(ref.cik)
        .get_filings(form="10-K", amendments=False)
        .head(n_filings)
    )
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    for filing in filings:
        fiscal_year = fiscal_year_of(filing)
        sections, skipped = extract_sections(filing.obj(), min_chars=min_chars)
        notes.extend(
            f"{ref.ticker} FY{fiscal_year}: {key} missing or too short"
            for key in skipped
        )
        for key, text in sections.items():
            rows.append(
                {
                    "cik": ref.cik,
                    "ticker": ref.ticker,
                    "company": ref.name,
                    "industry": ref.industry,
                    "fiscal_year": fiscal_year,
                    "filing_date": str(filing.filing_date),
                    "accession_number": str(filing.accession_number),
                    "filing_url": str(filing.filing_url),
                    "section": key,
                    "section_title": SECTIONS[key][1],
                    "text": text,
                    "n_chars": len(text),
                }
            )
    return rows, notes


def load_filings(path: Path) -> pd.DataFrame:
    """Load the stored filings table, or an empty one if none exists."""
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=FILING_COLUMNS)


def upsert_filings(
    existing: pd.DataFrame, new_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    """Merge new rows into the table, replacing rows with the same key.

    The key is (company, filing, section), so re-running ingestion never
    creates duplicates.
    """
    if not new_rows:
        return existing.reset_index(drop=True)
    new = pd.DataFrame(new_rows, columns=FILING_COLUMNS)
    if existing.empty:
        combined = new
    else:
        combined = pd.concat([existing, new], ignore_index=True)
    combined = combined.drop_duplicates(subset=_KEY_COLUMNS, keep="last")
    return combined.sort_values(
        ["ticker", "fiscal_year", "section"], ascending=[True, False, True]
    ).reset_index(drop=True)


def ingest_companies(
    queries: list[str], settings: Settings, *, refresh: bool = False
) -> IngestReport:
    """Resolve companies, download their 10-Ks, and persist the sections.

    Companies already in the local table are reused unless ``refresh``
    is set, so adding one company to a list of twenty costs one
    download, not twenty.

    Args:
        queries: Company names or tickers.
        settings: Pipeline settings (identity, paths, filing count).
        refresh: Re-download even if the company is already stored.

    Returns:
        An :class:`IngestReport` describing the run.
    """
    configure_identity(settings.edgar_identity)
    resolved, failures = resolve_companies(queries)
    existing = load_filings(settings.filings_path)
    known_ciks = set(existing["cik"].astype(int)) if len(existing) else set()

    new_rows: list[dict[str, Any]] = []
    skipped_sections: list[str] = []
    reused: list[str] = []
    for ref in resolved:
        if ref.cik in known_ciks and not refresh:
            reused.append(ref.ticker)
            continue
        logger.info("Downloading 10-K filings for %s", ref.name)
        try:
            rows, notes = fetch_company_rows(
                ref,
                n_filings=settings.filings_per_company,
                min_chars=settings.min_section_chars,
            )
        except Exception as exc:  # noqa: BLE001 - keep going on one failure
            logger.exception("Download failed for %s", ref.name)
            failures[ref.name] = f"Download failed: {exc}"
            continue
        skipped_sections.extend(notes)
        if not rows:
            failures[ref.name] = (
                "No usable 10-K sections found. Foreign issuers file "
                "20-F reports instead of 10-Ks."
            )
            continue
        new_rows.extend(rows)

    filings = upsert_filings(existing, new_rows)
    if new_rows:
        settings.filings_path.parent.mkdir(parents=True, exist_ok=True)
        filings.to_parquet(settings.filings_path, index=False)

    return IngestReport(
        filings=filings,
        resolved=resolved,
        failures=failures,
        skipped_sections=skipped_sections,
        reused=reused,
    )


def coverage_table(filings: pd.DataFrame) -> pd.DataFrame:
    """Summarise stored data as characters per company, year, and section.

    A quick data-quality view: a blank cell means a section failed to
    parse for that filing.
    """
    if filings.empty:
        return pd.DataFrame()
    return filings.pivot_table(
        index=["ticker", "company", "fiscal_year"],
        columns="section",
        values="n_chars",
        aggfunc="sum",
    ).sort_index(ascending=[True, True, False])
