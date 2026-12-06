"""The brief for one company: header, priorities, sources and trace."""

from __future__ import annotations

import json
from collections.abc import Callable

import pandas as pd
import streamlit as st

from edgar_brief.analytics.signals import SignalStore, signal_for
from edgar_brief.catalog import Topic
from edgar_brief.report import (
    STATUS_LABELS,
    highlight_quote_html,
    render_markdown,
    source_label,
)
from edgar_brief.schemas import BriefResult, CitedStatement, EvidenceCheck
from edgar_brief.ui.email_view import show_email_tab
from edgar_brief.ui.insights_view import show_insights, signal_facts
from edgar_brief.ui.theme import (
    STATUS_COLORS,
    card,
    display_name,
    facts,
    hero,
)


def citation_link(check: EvidenceCheck) -> str:
    """Markdown for an inline citation number linking into the filing."""
    if check.deep_link:
        return f"[[{check.number}]]({check.deep_link})"
    return f"[{check.number}, not verified]"


def show_cautions(check: EvidenceCheck) -> None:
    """Warn the reader about anything that needs a manual check."""
    if not check.supported:
        st.error(STATUS_LABELS["unsupported"], icon=":material/error:")
    if check.unsupported_specifics:
        terms = ", ".join(check.unsupported_specifics)
        st.warning(
            f"Check before use. Not found in the cited passage: {terms}",
            icon=":material/warning:",
        )


def show_source(result: BriefResult, check: EvidenceCheck) -> None:
    """Show where a claim comes from and let the reader verify it."""
    st.badge(STATUS_LABELS[check.status], color=STATUS_COLORS[check.status])
    if not check.supported:
        return
    st.caption(f"{source_label(check)} · passage `{check.passage_id}`")
    st.link_button(
        "Open the filing at this quote",
        check.deep_link,
        icon=":material/open_in_new:",
    )
    passage = result.passages.get(check.passage_id)
    if passage:
        with st.expander("Read the quote in context"):
            st.html(
                "<div style='line-height:1.6'>"
                + highlight_quote_html(passage["text"], check.quote)
                + "</div>"
            )


def show_statements(
    statements: list[CitedStatement], checks: list[EvidenceCheck]
) -> None:
    """Render cited statements as a list with any cautions underneath."""
    for statement, check in zip(statements, checks, strict=True):
        st.markdown(f"- {statement.text} {citation_link(check)}")
        show_cautions(check)


def show_brief_tab(result: BriefResult, topics: list[Topic]) -> None:
    """The main brief: overview, priorities, and changes."""
    topic_names = {topic.id: topic.name for topic in topics}
    brief = result.brief

    st.caption(
        "Note: numbers in brackets indicate citations, and link directly "
        "to the quoted text in the SEC filing."
    )
    with card("overview"):
        st.subheader("Overview")
        if brief.overview:
            show_statements(brief.overview, result.shown_checks("overview"))
        else:
            st.write("No verified overview statements.")

    st.subheader("Top priorities")
    if not brief.priorities:
        st.write("No verified priorities.")
    pairs = zip(brief.priorities, result.shown_checks("priority"), strict=True)
    for number, (priority, check) in enumerate(pairs, start=1):
        with card(f"priority_{number}"):
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.markdown(f"#### {number}. {priority.title}")
                st.markdown(f"{priority.text} {citation_link(check)}")
                st.markdown(f"> {priority.evidence_quote}")
                show_cautions(check)
                show_source(result, check)
            with right:
                st.html('<p class="eyebrow">Recommended advisory topics</p>')
                for topic_id in priority.recommended_topic_ids:
                    name = topic_names.get(topic_id)
                    if name:
                        st.badge(name, color="blue")
                    else:
                        st.badge(f"{topic_id} (not in catalog)", color="red")
                st.write(priority.topic_rationale)
                signal = signal_for(
                    priority.recommended_topic_ids, result.signals
                )
                if signal:
                    st.html(
                        '<p class="eyebrow">Data signal: '
                        f"{signal['topic_name']}</p>"
                    )
                    facts(signal_facts(signal))

    if brief.changes_since_last_year:
        with card("changes"):
            st.subheader("What changed since last year")
            show_statements(
                brief.changes_since_last_year, result.shown_checks("change")
            )


def show_sources_tab(result: BriefResult) -> None:
    """Every citation in one table, for cross-referencing."""
    st.caption(
        "One row per claim. Open a link to see the quote highlighted in "
        "the original filing on sec.gov."
    )
    shown = [check for check in result.checks if not check.removed]
    table = pd.DataFrame(
        {
            "#": [c.number for c in shown],
            "Claim": [c.claim_text for c in shown],
            "Quote from the filing": [c.quote for c in shown],
            "Source": [source_label(c) for c in shown],
            "Check": [STATUS_LABELS[c.status] for c in shown],
            "Filing": [c.deep_link for c in shown],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Claim": st.column_config.TextColumn(width="large"),
            "Quote from the filing": st.column_config.TextColumn(
                width="large"
            ),
            "Filing": st.column_config.LinkColumn(display_text="Open"),
        },
    )
    removed = [check for check in result.checks if check.removed]
    if removed:
        with st.expander(f"Removed claims ({len(removed)})"):
            st.write(
                "The model made these claims, but their quotes could not "
                "be found in the filing, so they were left out."
            )
            for check in removed:
                st.markdown(f'- {check.claim_text} (quoted: "{check.quote}")')


def show_trace_tab(result: BriefResult) -> None:
    """How the agent produced the brief."""
    meta = result.metadata
    left, right = st.columns(2, gap="large")
    with left, card("settings"):
        st.markdown("**Run settings**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Setting": list(meta),
                    "Value": [str(v) for v in meta.values()],
                }
            ),
            hide_index=True,
        )
    with right, card("steps"):
        st.markdown("**Agent steps**")
        if not result.tool_calls:
            st.write("No tool calls recorded.")
        for step, call in enumerate(result.tool_calls, start=1):
            args = call["args"]
            detail = args.get("query") or args.get("shows") or ""
            filters = ", ".join(
                f"{key}={args[key]}"
                for key in ("section", "fiscal_year")
                if args.get(key)
            )
            suffix = f" ({filters})" if filters else ""
            st.markdown(f"{step}. `{call['tool']}` {detail}{suffix}")


def show_company_header(
    name: str, ticker: str, industry: str | None, detail: str
) -> None:
    """The header band with the company's name and filing details."""
    with hero("Account brief"):
        st.title(f"{display_name(name)} ({ticker})")
        st.caption(f"{industry or 'Industry n/a'} · {detail}")


def show_result(
    result: BriefResult,
    topics: list[Topic],
    store: SignalStore | None,
    on_redraft: Callable[[], None] | None = None,
) -> None:
    """Render one company's brief.

    Args:
        result: The saved brief.
        topics: Advisory catalog.
        store: Corpus analytics, if built.
        on_redraft: Action that rewrites the emails, run from the
            email tab when the user asks for new drafts.
    """
    company = result.company
    total = len(result.checks)
    verified = sum(check.supported for check in result.checks)
    removed = sum(check.removed for check in result.checks)
    years = ", ".join(f"FY{year}" for year in company["fiscal_years"])

    show_company_header(
        company["name"],
        company["ticker"],
        company.get("industry"),
        f"SEC Form 10-K, {years} · generated "
        f"{result.metadata.get('generated_at', '')}",
    )
    cols = st.columns(4)
    cols[0].metric("Claims verified", f"{verified} of {total}", border=True)
    cols[1].metric("Unverified claims removed", removed, border=True)
    cols[2].metric("Passages read", len(result.passages), border=True)
    cols[3].metric("Agent steps", len(result.tool_calls), border=True)

    brief_tab, insights_tab, email_tab, sources_tab, trace_tab = st.tabs(
        [
            ":material/article: Brief",
            ":material/insights: Insights",
            ":material/mail: Outreach email",
            ":material/link: Sources",
            ":material/route: How it was made",
        ]
    )
    with brief_tab:
        show_brief_tab(result, topics)
    with insights_tab:
        show_insights(store, company["cik"], topics)
    with email_tab:
        show_email_tab(result, on_redraft)
    with sources_tab:
        show_sources_tab(result)
    with trace_tab:
        show_trace_tab(result)

    st.divider()
    left, right, _ = st.columns([2, 2, 3])
    left.download_button(
        "Download brief (Markdown)",
        render_markdown(result, topics),
        file_name=f"{company['ticker']}_brief.md",
        icon=":material/download:",
    )
    right.download_button(
        "Download data (JSON)",
        json.dumps(result.to_dict(), indent=2, default=str),
        file_name=f"{company['ticker']}_brief.json",
        icon=":material/download:",
    )
