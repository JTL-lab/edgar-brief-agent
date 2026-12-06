"""The tools the agent can call, plus per-brief session state."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, tool

from edgar_brief.context import PASSAGE_SEPARATOR
from edgar_brief.grounding import quote_coverage
from edgar_brief.index import SearchHit, VectorIndex
from edgar_brief.ingestion import SECTIONS

logger = logging.getLogger(__name__)

MAX_QUOTE_WORDS = 60  # prompt asks for 40; allow some slack
_NO_FILTER_WORDS = {"", "any", "all", "none", "null"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class BriefSession:
    """State for one brief: the target company and what the tools saw.

    The tools are bound to a single company, so the model cannot
    retrieve another company's filing by mistake. Recording every
    retrieved passage lets the pipeline verify quotes afterwards and
    measure retrieval quality.

    Attributes:
        cik: Target company's SEC identifier.
        company: Target company's name.
        passages: Retrieved filing passages keyed by ``passage_id``.
        topics_seen: Catalog topics returned so far, keyed by id.
        evidence: Quotes the agent saved as notes, in order.
        searches: Number of filing searches run so far.
        signals: Corpus statistics for this company (see
            :mod:`edgar_brief.analytics`), if any were computed.
    """

    cik: int
    company: str
    passages: dict[str, dict[str, Any]] = field(default_factory=dict)
    topics_seen: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence: list[dict[str, str]] = field(default_factory=list)
    searches: int = 0
    signals: list[dict[str, Any]] = field(default_factory=list)


def _clean_filter(value: Any) -> Any:
    """Treat blank or "any"-style arguments as "no filter"."""
    if isinstance(value, str) and value.strip().lower() in _NO_FILTER_WORDS:
        return None
    return value


def closest_sentences(quote: str, passage: str, n: int = 2) -> str:
    """Return the passage sentences that share the most words with a quote.

    Sent back with a rejected quote. By then the passage has usually
    been cleared from the model's view, so without this it could only
    search again; with it, it can copy the exact wording and retry.
    """
    wanted = set(re.findall(r"\w+", quote.lower()))
    sentences = [s.strip() for s in _SENTENCE_END.split(passage) if s.strip()]
    ranked = sorted(
        range(len(sentences)),
        key=lambda i: (
            -len(wanted & set(re.findall(r"\w+", sentences[i].lower())))
        ),
    )
    return " ".join(sentences[i] for i in sorted(ranked[:n]))


def format_passages(hits: list[SearchHit]) -> str:
    """Render filing passages for the model, each with its id."""
    blocks = []
    for hit in hits:
        record = hit.record
        item = SECTIONS[record["section"]][0]
        blocks.append(
            f"[passage_id: {record['chunk_id']}] "
            f"FY{record['fiscal_year']} | {item} {record['section_title']}\n"
            f"{record['text']}"
        )
    return PASSAGE_SEPARATOR.join(blocks)


def format_topics(hits: list[SearchHit]) -> str:
    """Render catalog topics for the model, each with its id."""
    return "\n".join(
        f"[topic_id: {hit.record['id']}] {hit.record['name']} "
        f"({hit.record['category']}): {hit.record['description']}"
        for hit in hits
    )


def format_signals(company: str, signals: list[dict[str, Any]]) -> str:
    """Render the company's corpus signals for the model.

    Kept to one short line per topic: this text stays in the model's
    context for the whole run, and context is the scarce resource.
    """
    lines = [f"Topics that stand out in {company}'s risk section:"]
    for signal in signals:
        line = (
            f"{int(signal['rank'])}. [topic_id: {signal['topic_id']}] "
            f"{signal['topic_name']}: {signal['share']:.0%} of risk text "
            f"vs peer median {signal['peer_median']:.0%}"
        )
        if signal["has_prior_year"] and signal["share"]:
            changed = signal["changed_share"] / signal["share"]
            line += f"; {changed:.0%} new wording this year"
        lines.append(line)
    lines.append(
        "Statistics only, not evidence: search the filing for quotes."
    )
    return "\n".join(lines)


def build_tools(
    session: BriefSession,
    filing_index: VectorIndex,
    topic_index: VectorIndex,
    *,
    retrieval_k: int = 4,
    topic_k: int = 4,
    max_searches: int = 8,
) -> list[BaseTool]:
    """Create the agent's tools, bound to one company's session.

    Args:
        session: Mutable state for this brief.
        filing_index: Index over 10-K passages for all companies.
        topic_index: Index over the advisory topic catalog.
        retrieval_k: Passages returned per filing search.
        topic_k: Topics returned per catalog search.
        max_searches: Filing searches allowed per brief. A fixed
            research budget stops a model that keeps searching and
            never writes the brief.

    Returns:
        ``[search_filing, save_evidence, search_advisory_topics]``,
        plus ``get_account_signals`` first if ``session.signals`` is
        not empty.
    """

    @tool
    def search_filing(
        query: str,
        section: str | None = None,
        fiscal_year: int | None = None,
    ) -> str:
        """Search the company's 10-K annual reports for relevant passages.

        Args:
            query: What to look for, in plain English, for example
                "investments in AI infrastructure" or "supply chain risk".
            section: Optional. Restrict to "business" (Item 1),
                "risk_factors" (Item 1A), or "mdna" (Item 7). Leave
                empty to search all three.
            fiscal_year: Optional. Restrict to one fiscal year, for
                example 2025. Leave empty to search all available years.
        """
        if session.searches >= max_searches:
            return (
                f"Search limit reached ({max_searches} searches). Do not "
                "search again. Match topics to your priorities and "
                "return the AccountBrief now, using your saved evidence."
            )
        section = _clean_filter(section)
        fiscal_year = _clean_filter(fiscal_year)
        if section is not None and section not in SECTIONS:
            options = ", ".join(SECTIONS)
            return f"Unknown section '{section}'. Use one of: {options}."
        if fiscal_year is not None:
            try:
                fiscal_year = int(fiscal_year)
            except (TypeError, ValueError):
                return "fiscal_year must be a four-digit year like 2025."

        # Ask for extra hits, then put passages the model has not seen
        # first. Models often repeat a similar query; without this a
        # repeat returns the same passages and wastes a search.
        hits = filing_index.search(
            query,
            k=retrieval_k + len(session.passages),
            filters={
                "cik": session.cik,
                "section": section,
                "fiscal_year": fiscal_year,
            },
        )
        hits = sorted(
            hits, key=lambda hit: hit.record["chunk_id"] in session.passages
        )[:retrieval_k]
        if not hits:
            return (
                "No passages matched those filters. Try again without "
                "the section or fiscal_year filter."
            )
        session.searches += 1
        logger.info(
            "Search %d of %d: %s", session.searches, max_searches, query
        )
        for hit in hits:
            session.passages[hit.record["chunk_id"]] = hit.record
        return format_passages(hits) + (
            f"\n\n[Search {session.searches} of {max_searches}. These "
            "passages are cleared after your next step and are not "
            "shown again by later searches. Call save_evidence now, in "
            "this step, for each quote you may want to use. You can "
            "save several quotes at once.]"
        )

    @tool
    def save_evidence(passage_id: str, quote: str, shows: str) -> str:
        """Save a quote from a retrieved passage as a note for the brief.

        Search results are cleared from view after one step, so save
        every quote you may want to cite. The quote is checked against
        the passage immediately.

        Args:
            passage_id: The passage_id the quote comes from.
            quote: The exact words, copied from the passage, at most 40
                words.
            shows: One sentence on what this quote shows about the
                company.
        """
        passage = session.passages.get(passage_id.strip())
        if passage is None:
            logger.info("Evidence rejected: unknown passage %s", passage_id)
            return (
                f"Not saved: no passage with id '{passage_id}' has been "
                "retrieved. Use a passage_id from search_filing results."
            )
        if len(quote.split()) > MAX_QUOTE_WORDS:
            logger.info("Evidence rejected: quote too long")
            return (
                "Not saved: the quote is too long. Save only the one "
                "sentence (at most 40 words) that best makes the point. "
                "The closest text in that passage is:\n"
                f'"{closest_sentences(quote, passage["text"])}"'
            )
        if quote_coverage(quote, passage["text"]) < 1.0:
            logger.info("Evidence rejected: not verbatim: %.80s", quote)
            return (
                "Not saved: that quote is not in the passage word for "
                "word. Do not paraphrase or use ellipses. The closest "
                "text in that passage is:\n"
                f'"{closest_sentences(quote, passage["text"])}"\n'
                "Copy one sentence from it exactly and call "
                "save_evidence again now. Do not search again for this."
            )
        session.evidence.append(
            {"passage_id": passage_id.strip(), "quote": quote, "shows": shows}
        )
        logger.info("Saved evidence %d: %s", len(session.evidence), shows)
        return (
            f"Saved as evidence {len(session.evidence)} from "
            f"FY{passage['fiscal_year']} {passage['section_title']}."
        )

    @tool
    def search_advisory_topics(query: str) -> str:
        """Find advisory topics relevant to a business priority.

        Args:
            query: A short description of the company's priority or
                concern, for example "rising cloud infrastructure costs".
        """
        hits = topic_index.search(query, k=topic_k)
        for hit in hits:
            session.topics_seen[hit.record["id"]] = hit.record
        return format_topics(hits)

    @tool
    def get_account_signals() -> str:
        """Get statistics on which topics this company's risk section stresses.

        Shows the advisory topics that stand out in the company's 10-K
        risk section compared with industry peers and with its own
        filing last year. Call this once, before searching.
        """
        logger.info("Signals shown: %d topics", len(session.signals))
        return format_signals(session.company, session.signals)

    tools = [search_filing, save_evidence, search_advisory_topics]
    return [get_account_signals, *tools] if session.signals else tools
