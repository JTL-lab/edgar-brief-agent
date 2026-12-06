"""End-to-end orchestration of data ingest -> index -> brief.

Each stage is a plain function that takes its dependencies as
arguments, so stages can be run separately and tests with mocks.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from langchain_core.language_models import BaseChatModel

from edgar_brief.agent import build_agent, run_agent
from edgar_brief.catalog import Topic, build_topic_index, load_catalog
from edgar_brief.chunking import build_splitter, chunk_filings
from edgar_brief.config import Settings
from edgar_brief.embeddings import Embedder, SentenceTransformerEmbedder
from edgar_brief.grounding import check_email, drop_unsupported, verify_brief
from edgar_brief.index import VectorIndex
from edgar_brief.ingestion import IngestReport, ingest_companies, load_filings
from edgar_brief.llm import build_chat_model, explain_llm_error
from edgar_brief.outreach import draft_email, format_finding
from edgar_brief.prompts import get_prompt
from edgar_brief.schemas import BriefResult
from edgar_brief.tools import BriefSession, build_tools

logger = logging.getLogger(__name__)

_COVERAGE_KEY = ["cik", "fiscal_year", "section"]


class CompanyNotIngestedError(LookupError):
    """Raised when a brief is requested for a company with no local data."""


def load_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    """Load the configured embedding model."""
    return SentenceTransformerEmbedder(settings.embedding_model)


def build_index(
    settings: Settings, embedder: Embedder | None = None
) -> VectorIndex:
    """Chunk every stored filing, embed the chunks, and save the index.

    Args:
        settings: Supplies paths and chunking parameters.
        embedder: Embedding model; loaded from settings if omitted.

    Returns:
        The freshly built index.

    Raises:
        FileNotFoundError: If no filings have been ingested.
    """
    filings = load_filings(settings.filings_path)
    if filings.empty:
        raise FileNotFoundError(
            "No filings found. Run `edgar-brief ingest <companies>` first."
        )
    embedder = embedder or load_embedder(settings)
    splitter = build_splitter(
        settings.chunk_size_tokens,
        settings.chunk_overlap_tokens,
        tokenizer=getattr(embedder, "tokenizer", None),
    )
    chunks = chunk_filings(filings, splitter)
    logger.info(
        "Embedding %d chunks from %d filing sections",
        len(chunks),
        len(filings),
    )
    index = VectorIndex.build(chunks, embedder)
    index.save(settings.index_dir)
    return index


def index_is_current(settings: Settings) -> bool:
    """Return True if the saved index covers every stored filing section."""
    records_path = settings.index_dir / "records.parquet"
    if not records_path.exists():
        return False
    filings = load_filings(settings.filings_path)
    indexed = pd.read_parquet(records_path, columns=_COVERAGE_KEY)

    def keys(frame: pd.DataFrame) -> set[tuple[Any, ...]]:
        return set(frame[_COVERAGE_KEY].itertuples(index=False, name=None))

    return keys(filings) <= keys(indexed)


def load_or_build_index(
    settings: Settings, embedder: Embedder | None = None
) -> VectorIndex:
    """Load the saved index, rebuilding it first if filings were added."""
    embedder = embedder or load_embedder(settings)
    if index_is_current(settings):
        return VectorIndex.load(settings.index_dir, embedder)
    return build_index(settings, embedder)


def list_companies(settings: Settings) -> pd.DataFrame:
    """List the companies available for briefing.

    Reads only the index's metadata, so it is fast and does not load
    the embedding model.

    Returns:
        One row per company with ``cik``, ``ticker``, ``company``,
        ``industry``, and ``fiscal_years`` (newest first). Empty if no
        index has been built.
    """
    columns = ["cik", "ticker", "company", "industry", "fiscal_year"]
    records_path = settings.index_dir / "records.parquet"
    if not records_path.exists():
        return pd.DataFrame(columns=[*columns[:4], "fiscal_years"])
    records = pd.read_parquet(records_path, columns=columns)
    years = (
        records.groupby("cik")["fiscal_year"]
        .agg(lambda values: sorted({int(v) for v in values}, reverse=True))
        .rename("fiscal_years")
    )
    companies = records.drop_duplicates("cik")[columns[:4]]
    return (
        companies.merge(years, on="cik")
        .sort_values("company")
        .reset_index(drop=True)
    )


def lookup_company(records: pd.DataFrame, query: str | int) -> dict[str, Any]:
    """Find an indexed company by CIK, ticker, or name.

    Args:
        records: The index's chunk records.
        query: A CIK, a ticker, or part of the company name
            (case-insensitive).

    Returns:
        ``{"cik", "name", "ticker", "industry", "fiscal_years"}`` with
        fiscal years newest first.

    Raises:
        CompanyNotIngestedError: If nothing, or more than one company,
            matches.
    """
    companies = records.drop_duplicates("cik")
    text = str(query).strip().lower()
    if text.isdigit():
        matches = companies[companies["cik"] == int(text)]
    else:
        matches = companies[companies["ticker"].str.lower() == text]
        if matches.empty:
            matches = companies[companies["company"].str.lower() == text]
        if matches.empty:
            matches = companies[
                companies["company"]
                .str.lower()
                .str.contains(text, regex=False)
            ]

    available = ", ".join(sorted(companies["ticker"]))
    if matches.empty:
        raise CompanyNotIngestedError(
            f"'{query}' is not in the local index (available: "
            f'{available}). Run `edgar-brief run "{query}"` to download '
            "it."
        )
    if len(matches) > 1:
        names = ", ".join(matches["company"])
        raise CompanyNotIngestedError(
            f"'{query}' matches several companies ({names}). Use the ticker."
        )
    row = matches.iloc[0]
    years = records.loc[records["cik"] == row["cik"], "fiscal_year"].unique()
    return {
        "cik": int(row["cik"]),
        "name": row["company"],
        "ticker": row["ticker"],
        "industry": row["industry"],
        "fiscal_years": sorted((int(y) for y in years), reverse=True),
    }


def generate_brief(
    company: str | int,
    settings: Settings,
    *,
    filing_index: VectorIndex | None = None,
    chat_model: BaseChatModel | None = None,
    topics: list[Topic] | None = None,
) -> BriefResult:
    """Produce an evidence-checked brief and outreach email for a company.

    Args:
        company: CIK, ticker, or name of an already-ingested company.
        settings: Pipeline settings.
        filing_index: Pre-loaded index, to avoid reloading per company.
        chat_model: Pre-built chat model (or a fake, in tests).
        topics: Advisory catalog; the bundled one is used if omitted.

    Returns:
        A :class:`BriefResult`.
    """
    filing_index = filing_index or load_or_build_index(settings)
    chat_model = chat_model or build_chat_model(settings)
    topics = topics or load_catalog()
    topic_index = build_topic_index(topics, filing_index.embedder)

    info = lookup_company(filing_index.records, company)
    session = BriefSession(cik=info["cik"], company=info["name"])
    tools = build_tools(
        session,
        filing_index,
        topic_index,
        retrieval_k=settings.retrieval_k,
        topic_k=settings.topic_k,
        max_searches=settings.max_searches,
    )
    agent = build_agent(
        chat_model,
        tools,
        prompt_version=settings.prompt_version,
        n_priorities=settings.n_priorities,
        max_searches=settings.max_searches,
        context_token_budget=settings.context_token_budget,
    )
    latest_year = info["fiscal_years"][0]
    user_message = get_prompt(settings.prompt_version, "user").format(
        company=info["name"],
        ticker=info["ticker"],
        industry=info["industry"] or "not specified",
        fiscal_years=", ".join(str(y) for y in info["fiscal_years"]),
        latest_year=latest_year,
    )
    logger.info("Generating brief for %s", info["name"])
    brief, tool_calls, usage = run_agent(
        agent, user_message, max_steps=settings.max_agent_steps
    )

    # Verify every claim, then keep only what the filing supports.
    topic_names = {topic.id: topic.name for topic in topics}
    checks = verify_brief(
        brief,
        session.passages,
        set(topic_names),
        company_terms=(info["name"], info["ticker"]),
    )
    if settings.unverified_policy == "drop":
        brief = drop_unsupported(brief, checks)

    # The email is written last, from verified claims only.
    verified = [c for c in checks if c.supported]
    email = draft_email(
        chat_model,
        company=info["name"],
        fiscal_year=latest_year,
        recipient_role=brief.recipient_role,
        findings=[
            format_finding(c.claim_text, c.quote)
            for c in verified
            if c.kind != "overview"
        ],
        topics=sorted(
            {
                topic_names[topic_id]
                for priority in brief.priorities
                for topic_id in priority.recommended_topic_ids
                if topic_id in topic_names
            }
        ),
        prompt_version=settings.prompt_version,
    )
    email_flags = check_email(
        email,
        evidence=[f"{c.claim_text} {c.quote}" for c in verified],
        allowed=(str(latest_year), "20", "[Your Name]"),
    )

    return BriefResult(
        company=info,
        brief=brief,
        email=email,
        checks=checks,
        email_flags=email_flags,
        passages=session.passages,
        tool_calls=tool_calls,
        metadata={
            "generated_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "prompt_version": settings.prompt_version,
            "retrieval_k": settings.retrieval_k,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "unverified_policy": settings.unverified_policy,
            "evidence_saved": len(session.evidence),
            **usage,
        },
    )


def run_pipeline(
    companies: list[str],
    settings: Settings,
    *,
    refresh: bool = False,
    chat_model: BaseChatModel | None = None,
    embedder: Embedder | None = None,
) -> tuple[list[BriefResult], IngestReport, dict[str, str]]:
    """Go from a list of company names to finished briefs.

    Args:
        companies: Company names or tickers.
        settings: Pipeline settings.
        refresh: Re-download filings that are already stored.
        chat_model: Pre-built chat model (or a fake, in tests).
        embedder: Pre-built embedder (or a fake, in tests).

    Returns:
        ``(results, ingest_report, errors)`` where ``errors`` maps a
        company name to the reason its brief failed. One company
        failing does not stop the others.
    """
    report = ingest_companies(companies, settings, refresh=refresh)
    stored = set(report.filings["cik"].astype(int))
    targets = [ref for ref in report.resolved if ref.cik in stored]
    errors: dict[str, str] = dict(report.failures)
    if not targets:
        return [], report, errors

    filing_index = load_or_build_index(settings, embedder)
    chat_model = chat_model or build_chat_model(settings)
    topics = load_catalog()
    results: list[BriefResult] = []
    for ref in targets:
        try:
            results.append(
                generate_brief(
                    ref.cik,
                    settings,
                    filing_index=filing_index,
                    chat_model=chat_model,
                    topics=topics,
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate per-company errors
            logger.exception("Brief failed for %s", ref.name)
            reason = explain_llm_error(exc, settings.llm_model)
            errors[ref.name] = f"Brief failed: {reason or exc}"
    return results, report, errors
