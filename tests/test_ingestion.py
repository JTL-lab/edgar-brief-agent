"""Tests for downloading and storing annual reports ("ingestion").

Ingestion fetches a company's annual reports (Form 10-K) from the SEC,
pulls out the three sections the project uses (Business, Risk Factors,
and Management's Discussion, known as "MD&A"), tidies the text, and
saves everything in one table on disk.

No test here contacts the SEC. A fake company with two fake reports
(fiscal years 2025 and 2024) stands in for it.
"""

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

# A realistic amount of section text (about 1,000 characters), long
# enough to pass the project's "is this a real section?" length check.
LONG = "This sentence describes the business in detail. " * 20
# The one company the fake SEC knows about.
REF = CompanyRef("Acme", "Acme Robotics Inc", "ACME", 1, "Testing")


def fake_filing(year, *, mdna=LONG):
    """Build a pretend annual report for the given fiscal year.

    All three sections contain real-looking text unless ``mdna`` is
    overridden, which lets a test simulate a report whose MD&A section
    is just a one-line placeholder.
    """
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
    """Stand-in for a company on the SEC website.

    It has two reports. The 2025 one is complete. The 2024 one has an
    MD&A section that only says "See Part II.", which is something
    real companies do, and which should be treated as missing.

    ``requests`` counts how many times the "SEC" was asked for
    filings, so tests can prove when a download did or did not happen.
    """

    filings = [fake_filing(2025), fake_filing(2024, mdna="See Part II.")]
    requests = 0

    def __init__(self, cik):
        self.cik = cik

    def get_filings(self, form, amendments):
        # The project must ask for original annual reports only, not
        # later corrections ("amendments").
        assert (form, amendments) == ("10-K", False)
        type(self).requests += 1
        return SimpleNamespace(head=lambda n: self.filings[:n])


@pytest.fixture(autouse=True)
def fake_edgar(monkeypatch):
    """Replace every SEC connection with a fake, for every test here.

    The name lookup recognises only "Acme"; any other name is reported
    as "not found". The download counter is reset before each test.
    """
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
    """Messy spacing is tidied, but paragraph breaks are kept.

    Text taken from web pages is full of odd spacing: doubled spaces,
    tabs, invisible "non-breaking" spaces, and long runs of blank
    lines.

    What is checked: all of that is reduced to single spaces, while
    the break between two paragraphs survives as one blank line.
    Paragraph breaks matter because the text is later cut into
    passages at paragraph boundaries.
    """
    raw = "First\xa0line  here \n\n\n\n Second\tparagraph\r\n"
    assert clean_text(raw) == "First line here\n\nSecond paragraph"


def test_fiscal_year_prefers_period_then_falls_back():
    """Each report is labelled with the right fiscal year.

    What is checked:

    * Normally the year comes from the period the report covers (a
      report for the year ending December 2025 is "2025").
    * If that date is missing, the project estimates it from the date
      the report was filed: reports are filed a few months after the
      year ends, so one filed in February 2026 is taken to be "2025".

    Assumption: the fallback is an estimate that fits typical filing
    patterns; it is only used when the proper date is absent.
    """
    assert fiscal_year_of(fake_filing(2025)) == 2025
    no_period = SimpleNamespace(
        period_of_report=None, filing_date="2026-02-01"
    )
    assert fiscal_year_of(no_period) == 2025


def test_extract_sections_drops_short_or_missing():
    """Empty or placeholder sections are left out and reported.

    The pretend report here has a full Business section, no Risk
    Factors section at all, and an MD&A section that is one character
    long.

    What is checked: only Business is kept. The other two are returned
    in a separate "skipped" list, so the user is told what is missing
    instead of the gap going unnoticed.
    """
    tenk = SimpleNamespace(
        business=LONG, risk_factors=None, management_discussion="x"
    )
    sections, skipped = extract_sections(tenk, min_chars=100)
    assert list(sections) == ["business"]
    assert skipped == ["risk_factors", "mdna"]


def test_ingest_writes_rows_and_reports_problems(settings):
    """A full ingestion run saves the right data and reports problems.

    We ask for two companies: "Acme" (which the fake SEC knows) and
    "Unknown Co" (which it does not).

    What is checked:

    * Five sections are saved: three from the 2025 report and two from
      2024, whose placeholder MD&A is dropped.
    * Both fiscal years are present.
    * "Unknown Co" is listed as a failure, without stopping Acme.
    * The dropped 2024 MD&A is mentioned by name in the run's report.
    * Reading the saved file back gives the same five rows, and the
      recorded length of each section matches its actual text.
    """
    report = ingest_companies(["Acme", "Unknown Co"], settings)

    assert len(report.filings) == 5  # 3 sections + 2 (stub MD&A dropped)
    assert set(report.filings["fiscal_year"]) == {2024, 2025}
    assert report.failures == {"Unknown Co": "not found"}
    assert report.skipped_sections == [
        "ACME FY2024: mdna missing or too short"
    ]
    # Read the saved file back from disk and check it is consistent.
    stored = load_filings(settings.filings_path)
    assert len(stored) == 5
    assert (stored["n_chars"] == stored["text"].str.len()).all()


def test_ingest_reuses_cache_unless_refresh(settings):
    """Reports already downloaded are not downloaded again.

    What is checked, in three steps:

    1. Ingest Acme: the "SEC" is contacted once.
    2. Ingest Acme again: the saved copy is reused, so the "SEC" is
       still only contacted once in total, and the same five rows come
       back.
    3. Ingest with ``refresh=True`` (the user explicitly asks for a
       fresh copy): the "SEC" is contacted a second time, and the new
       rows replace the old ones instead of being added alongside, so
       there are still five rows and no duplicates.

    Why it matters: it keeps repeat runs fast and avoids putting
    unnecessary load on the SEC's servers.
    """
    ingest_companies(["Acme"], settings)
    again = ingest_companies(["Acme"], settings)
    assert again.reused == ["ACME"]
    assert FakeCompany.requests == 1
    assert len(again.filings) == 5

    ingest_companies(["Acme"], settings, refresh=True)
    assert FakeCompany.requests == 2
    assert len(load_filings(settings.filings_path)) == 5  # no duplicates


def test_download_error_is_isolated(settings, monkeypatch):
    """A network failure for one company does not crash the run.

    Here the download step is replaced by one that always fails with
    "network down".

    What is checked: the run finishes normally, the failure is recorded
    against the company's name along with the reason, and no partial
    data is saved.
    """

    def boom(*args, **kwargs):
        raise ConnectionError("network down")

    monkeypatch.setattr(ingestion, "fetch_company_rows", boom)
    report = ingest_companies(["Acme"], settings)
    assert "network down" in report.failures["Acme Robotics Inc"]
    assert report.filings.empty


def test_upsert_replaces_same_key(filings):
    """Saving a section twice updates it instead of duplicating it.

    "Upsert" means "update if it exists, otherwise insert". A section
    is identified by its company, year and section name.

    What is checked: we take an existing row, change its text to
    "updated", and save it again. The table has the same number of
    rows as before, and the new text is the one stored.
    """
    row = filings.iloc[0].to_dict() | {"text": "updated", "n_chars": 7}
    merged = upsert_filings(filings, [row])
    assert len(merged) == len(filings)
    assert "updated" in set(merged["text"])


def test_coverage_table_shape(filings):
    """The coverage summary shows what was and was not collected.

    After ingesting, the project prints a table with one line per
    company and year, and one column per section, showing how much
    text was collected.

    What is checked, using the shared sample data: Acme's 2025 MD&A
    shows a size greater than zero, while Acme's 2024 MD&A (which the
    sample data does not include) shows as blank. A blank cell is how
    a user spots a missing section at a glance.
    """
    table = coverage_table(filings)
    assert table.loc[("ACME", "Acme Robotics Inc", 2025), "mdna"] > 0
    assert pd.isna(table.loc[("ACME", "Acme Robotics Inc", 2024), "mdna"])
