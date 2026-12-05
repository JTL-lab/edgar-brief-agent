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

DIRECTORY = {
    "MSFT": ("MICROSOFT CORP", 789019),
    "CAT": ("CATERPILLAR INC", 18230),
}


class FakeCompany:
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
    monkeypatch.setattr(companies, "Company", FakeCompany)
    monkeypatch.setattr(companies, "find_company", fake_find_company)


def test_ticker_resolves_exactly():
    ref = resolve_company("MSFT")
    assert (ref.name, ref.cik, ref.match_score) == (
        "MICROSOFT CORP",
        789019,
        100.0,
    )


def test_name_resolves_through_search():
    ref = resolve_company("Caterpillar")
    assert ref.ticker == "CAT"
    assert ref.query == "Caterpillar"
    assert ref.match_score == 95


def test_low_score_match_is_rejected_with_candidates():
    with pytest.raises(CompanyNotFoundError, match="MICROSOFT CORP"):
        resolve_company("Mcrosft Typo")


def test_no_results_and_empty_query_raise():
    with pytest.raises(CompanyNotFoundError):
        resolve_company("nothing")
    with pytest.raises(CompanyNotFoundError):
        resolve_company("   ")


def test_resolve_companies_dedupes_and_collects_failures():
    resolved, failures = resolve_companies(
        ["MSFT", "Microsoft", "nothing", "Caterpillar"]
    )
    assert [ref.ticker for ref in resolved] == ["MSFT", "CAT"]
    assert list(failures) == ["nothing"]


def test_missing_identity_raises_helpful_error():
    with pytest.raises(MissingIdentityError, match="EDGAR_IDENTITY"):
        configure_identity(None)
