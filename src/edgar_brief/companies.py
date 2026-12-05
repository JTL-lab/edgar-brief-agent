"""Resolve free-text company names or tickers to SEC registrants."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

from edgar import Company, find_company, set_identity

logger = logging.getLogger(__name__)

_TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9.\-]{0,5}$")
DEFAULT_MIN_SCORE = 80.0


class CompanyNotFoundError(LookupError):
    """Raised when a query cannot be matched to an SEC registrant."""


class MissingIdentityError(RuntimeError):
    """Raised when no SEC identity has been configured."""


@dataclass(frozen=True)
class CompanyRef:
    """A resolved SEC registrant.

    Attributes:
        query: The text the user typed.
        name: The registrant's official name.
        ticker: Primary ticker symbol.
        cik: SEC Central Index Key, the stable unique identifier.
        industry: SIC industry description, if the SEC provides one.
        match_score: Name-match confidence from 0 to 100 (100 for an
            exact ticker match).
    """

    query: str
    name: str
    ticker: str
    cik: int
    industry: str | None = None
    match_score: float = 100.0

    def to_dict(self) -> dict[str, object]:
        """Return a plain ``dict`` for serialisation."""
        return asdict(self)


def configure_identity(identity: str | None) -> None:
    """Tell the SEC who is making requests.

    Args:
        identity: A ``"Name email@example.com"`` string.

    Raises:
        MissingIdentityError: If ``identity`` is empty.
    """
    if not identity or not identity.strip():
        raise MissingIdentityError(
            "EDGAR_IDENTITY is not set. The SEC requires a name and email "
            "for automated requests. Copy .env.example to .env and set "
            'EDGAR_IDENTITY="Your Name you@example.com".'
        )
    set_identity(identity.strip())


def _ref_from_company(
    query: str, company: Company, score: float
) -> CompanyRef:
    """Build a :class:`CompanyRef` from an edgartools ``Company``."""
    return CompanyRef(
        query=query,
        name=str(company.name),
        ticker=str(company.get_ticker() or ""),
        cik=int(company.cik),
        industry=company.industry or None,
        match_score=float(score),
    )


def resolve_company(
    query: str, *, min_score: float = DEFAULT_MIN_SCORE
) -> CompanyRef:
    """Resolve one company name or ticker.

    Inputs that look like a ticker (``"MSFT"``) are tried as an exact
    ticker first. Everything else goes through the SEC's company-name
    search and the best match is accepted only if it clears
    ``min_score``, so a typo fails loudly instead of silently briefing
    the wrong company.

    Args:
        query: Company name or ticker, for example ``"Microsoft"``.
        min_score: Minimum name-match score (0 to 100) to accept.

    Returns:
        The resolved registrant.

    Raises:
        CompanyNotFoundError: If nothing matches well enough.
    """
    text = query.strip()
    if not text:
        raise CompanyNotFoundError("Company query is empty.")

    if _TICKER_PATTERN.match(text):
        company = Company(text)
        if not company.not_found:
            return _ref_from_company(query, company, 100.0)

    results = find_company(text, top_n=5).results
    if results.empty:
        raise CompanyNotFoundError(
            f"No SEC registrant found for '{query}'. Try the ticker symbol."
        )

    best = results.iloc[0]
    if float(best["score"]) < min_score:
        candidates = ", ".join(
            f"{row.company} ({row.ticker})" for row in results.itertuples()
        )
        raise CompanyNotFoundError(
            f"No confident match for '{query}'. Closest: {candidates}. "
            "Try the ticker symbol."
        )

    ref = _ref_from_company(query, Company(int(best["cik"])), best["score"])
    logger.info(
        "Resolved '%s' -> %s (%s, score %.0f)",
        query,
        ref.name,
        ref.ticker,
        ref.match_score,
    )
    return ref


def resolve_companies(
    queries: list[str], *, min_score: float = DEFAULT_MIN_SCORE
) -> tuple[list[CompanyRef], dict[str, str]]:
    """Resolve several queries, collecting failures instead of raising.

    Args:
        queries: Company names or tickers.
        min_score: Minimum name-match score to accept.

    Returns:
        A pair ``(resolved, failures)`` where ``failures`` maps each
        unresolved query to the reason. Duplicate companies are dropped.
    """
    resolved: dict[int, CompanyRef] = {}
    failures: dict[str, str] = {}
    for query in queries:
        try:
            ref = resolve_company(query, min_score=min_score)
        except CompanyNotFoundError as exc:
            failures[query] = str(exc)
            continue
        resolved.setdefault(ref.cik, ref)
    return list(resolved.values()), failures
