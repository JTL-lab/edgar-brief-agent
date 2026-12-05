from types import SimpleNamespace

import pandas as pd
import pytest

from edgar_brief import ingestion
from edgar_brief.companies import CompanyRef
from edgar_brief.ingestion import (
    clean_text,
    coverage_table,
    extract_sections,
    fiscal_year_of,
    ingest_companies,
    load_filings,
    upsert_filings,
)

LONG = "This sentence describes the business in detail. " * 20
REF = CompanyRef("Acme", "Acme Robotics Inc", "ACME", 1, "Testing")


def fake_filing(year, *, mdna=LONG):
    tenk = SimpleNamespace(
        business=LONG, risk_factors=LONG, management_discussion=mdna
    )
    return SimpleNamespace(
        period_of_report=f"{year}-12-31",
        filing_date=f"{year + 1}-02-01",
        accession_number=f"0000000001-{year % 100}-000001",
        filing_url=f"https://www.sec.gov/{year}",
        obj=lambda: tenk,
    )


class FakeCompany:
    filings = [fake_filing(2025), fake_filing(2024, mdna="See Part II.")]
    requests = 0

    def __init__(self, cik):
        self.cik = cik

    def get_filings(self, form, amendments):
        assert (form, amendments) == ("10-K", False)
        type(self).requests += 1
        return SimpleNamespace(head=lambda n: self.filings[:n])


@pytest.fixture(autouse=True)
def fake_edgar(monkeypatch):
    FakeCompany.requests = 0
    monkeypatch.setattr(ingestion, "Company", FakeCompany)
    monkeypatch.setattr(ingestion, "configure_identity", lambda identity: None)
    monkeypatch.setattr(
        ingestion,
        "resolve_companies",
        lambda queries: (
            [REF] if "Acme" in queries else [],
            {q: "not found" for q in queries if q != "Acme"},
        ),
    )


def test_clean_text_collapses_whitespace_keeps_paragraphs():
    raw = "First\xa0line  here \n\n\n\n Second\tparagraph\r\n"
    assert clean_text(raw) == "First line here\n\nSecond paragraph"


def test_fiscal_year_prefers_period_then_falls_back():
    assert fiscal_year_of(fake_filing(2025)) == 2025
    no_period = SimpleNamespace(
        period_of_report=None, filing_date="2026-02-01"
    )
    assert fiscal_year_of(no_period) == 2025


def test_extract_sections_drops_short_or_missing():
    tenk = SimpleNamespace(
        business=LONG, risk_factors=None, management_discussion="x"
    )
    sections, skipped = extract_sections(tenk, min_chars=100)
    assert list(sections) == ["business"]
    assert skipped == ["risk_factors", "mdna"]


def test_ingest_writes_rows_and_reports_problems(settings):
    report = ingest_companies(["Acme", "Unknown Co"], settings)

    assert len(report.filings) == 5  # 3 sections + 2 (stub MD&A dropped)
    assert set(report.filings["fiscal_year"]) == {2024, 2025}
    assert report.failures == {"Unknown Co": "not found"}
    assert report.skipped_sections == [
        "ACME FY2024: mdna missing or too short"
    ]
    stored = load_filings(settings.filings_path)
    assert len(stored) == 5
    assert (stored["n_chars"] == stored["text"].str.len()).all()


def test_ingest_reuses_cache_unless_refresh(settings):
    ingest_companies(["Acme"], settings)
    again = ingest_companies(["Acme"], settings)
    assert again.reused == ["ACME"]
    assert FakeCompany.requests == 1
    assert len(again.filings) == 5

    ingest_companies(["Acme"], settings, refresh=True)
    assert FakeCompany.requests == 2
    assert len(load_filings(settings.filings_path)) == 5  # no duplicates


def test_download_error_is_isolated(settings, monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(ingestion, "fetch_company_rows", boom)
    report = ingest_companies(["Acme"], settings)
    assert "network down" in report.failures["Acme Robotics Inc"]
    assert report.filings.empty


def test_upsert_replaces_same_key(filings):
    row = filings.iloc[0].to_dict() | {"text": "updated", "n_chars": 7}
    merged = upsert_filings(filings, [row])
    assert len(merged) == len(filings)
    assert "updated" in set(merged["text"])


def test_coverage_table_shape(filings):
    table = coverage_table(filings)
    assert table.loc[("ACME", "Acme Robotics Inc", 2025), "mdna"] > 0
    assert pd.isna(table.loc[("ACME", "Acme Robotics Inc", 2024), "mdna"])
