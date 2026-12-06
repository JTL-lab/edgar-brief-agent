"""Tests for looking up a company from what the user typed.

A user may type a stock ticker ("MSFT") or a name ("Caterpillar"). The
project must turn that into one specific company registered with the
SEC, and must refuse to guess when the match is poor.

No test here contacts the SEC. The real lookup is replaced by a tiny
fake directory containing just two companies, Microsoft and
Caterpillar, so we know exactly what should be found.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from edgar_brief import companies
from edgar_brief.companies import (
    CompanyNotFoundError,
    MissingIdentityError,
    configure_identity,
    resolve_companies,
    resolve_company,
)

# The pretend SEC directory: ticker -> (official name, SEC id number).
DIRECTORY = {
    "MSFT": ("MICROSOFT CORP", 789019),
    "CAT": ("CATERPILLAR INC", 18230),
}


class FakeCompany:
    """Stand-in for the SEC's "look up by ticker or id" service.

    It finds a company only if the key is one of the two tickers or id
    numbers in ``DIRECTORY``; anything else is marked "not found".
    """

    def __init__(self, key):
        self.not_found = True
        for ticker, (name, cik) in DIRECTORY.items():
            if key in (ticker, cik):
                self.name, self.cik, self._ticker = name, cik, ticker
                self.industry = "Testing"
                self.not_found = False

    def get_ticker(self):
        return self._ticker


def fake_find_company(query, top_n=5):
    """Stand-in for the SEC's "search by name" service.

    Returns both directory companies with a match score out of 100:
    95 when the typed text is part of the company's name (a confident
    match), otherwise 65 (a weak match, below the project's cut-off of
    80). Typing "nothing" returns no results at all.
    """
    rows = [
        {
            "cik": cik,
            "ticker": ticker,
            "company": name,
            "score": 95 if query.lower() in name.lower() else 65,
        }
        for ticker, (name, cik) in DIRECTORY.items()
    ]
    if query == "nothing":
        rows = []
    rows.sort(key=lambda row: -row["score"])
    frame = pd.DataFrame(rows, columns=["cik", "ticker", "company", "score"])
    return SimpleNamespace(results=frame)


@pytest.fixture(autouse=True)
def fake_edgar(monkeypatch):
    """Swap the real SEC lookups for the fakes above, in every test.

    ``autouse=True`` means this happens automatically, so no test in
    this file can reach the internet by accident.
    """
    monkeypatch.setattr(companies, "Company", FakeCompany)
    monkeypatch.setattr(companies, "find_company", fake_find_company)


def test_ticker_resolves_exactly():
    """Typing a stock ticker finds exactly that company.

    What is checked: "MSFT" returns Microsoft, with its SEC id number
    and a match score of 100 (meaning "certain", because a ticker is an
    exact identifier and no guessing was needed).
    """
    ref = resolve_company("MSFT")
    assert (ref.name, ref.cik, ref.match_score) == (
        "MICROSOFT CORP",
        789019,
        100.0,
    )


def test_name_resolves_through_search():
    """Typing a company name finds the company through a name search.

    What is checked: "Caterpillar" is not a ticker, so the project
    falls back to searching by name and picks the top result. We also
    check that it remembers what the user originally typed (useful for
    error messages) and reports how confident the match was (95).
    """
    ref = resolve_company("Caterpillar")
    assert ref.ticker == "CAT"
    assert ref.query == "Caterpillar"
    assert ref.match_score == 95


def test_low_score_match_is_rejected_with_candidates():
    """A poor match is refused instead of silently guessing.

    What is checked: a misspelled name only gets a weak match (65,
    below the cut-off of 80). The project must stop with a "company
    not found" error, and the error must list the closest candidates
    (here Microsoft) so the user can correct the typo.

    Why it matters: briefing a seller on the wrong company would be
    worse than producing no brief at all.
    """
    with pytest.raises(CompanyNotFoundError, match="MICROSOFT CORP"):
        resolve_company("Mcrosft Typo")


def test_no_results_and_empty_query_raise():
    """Searching for nothing, or finding nothing, gives a clear error.

    What is checked: both a search with zero results and a blank entry
    (only spaces) stop with a "company not found" error, instead of
    crashing in some confusing way further on.
    """
    with pytest.raises(CompanyNotFoundError):
        resolve_company("nothing")
    with pytest.raises(CompanyNotFoundError):
        resolve_company("   ")


def test_resolve_companies_dedupes_and_collects_failures():
    """A list of companies is handled sensibly as a whole.

    What is checked, using a list of four entries:

    * "MSFT" and "Microsoft" are the same company, so it appears only
      once in the result.
    * "nothing" cannot be found. It is reported in a separate list of
      failures, and the other companies are still processed. One bad
      name does not spoil the whole batch.
    * The order the user typed is kept.
    """
    resolved, failures = resolve_companies(
        ["MSFT", "Microsoft", "nothing", "Caterpillar"]
    )
    assert [ref.ticker for ref in resolved] == ["MSFT", "CAT"]
    assert list(failures) == ["nothing"]


def test_missing_identity_raises_helpful_error():
    """Forgetting to set up an SEC identity gives a helpful message.

    Background: the SEC asks everyone who downloads filings to state
    who they are (a name and email). The project reads this from a
    setting called ``EDGAR_IDENTITY``.

    What is checked: if that setting is missing, the project stops
    immediately with an error that names the setting to fill in.
    """
    with pytest.raises(MissingIdentityError, match="EDGAR_IDENTITY"):
        configure_identity(None)
