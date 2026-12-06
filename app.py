"""Streamlit demo for the Account Brief Agent.

Run with::

    streamlit run app.py

This file is the page shell and includes all cached resources,
actions, the sidebar, and the choice of view. Views are available
in live in :mod:`edgar_brief.ui`.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import streamlit as st

from edgar_brief.analytics.signals import SignalStore, load_signals
from edgar_brief.catalog import Topic, load_catalog
from edgar_brief.config import GROQ_MODELS, Settings, load_settings
from edgar_brief.index import VectorIndex
from edgar_brief.ingestion import ingest_companies
from edgar_brief.llm import build_chat_model, explain_llm_error
from edgar_brief.pipeline import (
    generate_brief,
    list_companies,
    load_or_build_index,
    redraft_emails,
)
from edgar_brief.report import load_brief, save_brief
from edgar_brief.schemas import BriefResult
from edgar_brief.ui.brief_view import show_company_header, show_result
from edgar_brief.ui.insights_view import show_insights
from edgar_brief.ui.portfolio_view import show_portfolio
from edgar_brief.ui.theme import apply_theme, hero

VIEWS = ("Account", "Portfolio")

st.set_page_config(
    page_title="Account Brief Agent",
    page_icon=":material/fact_check:",
    layout="wide",
)


# --------------------------------------------------------------------------
# Cached resources: loaded once per session, not on every interaction.
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the filing index...")
def get_index(_settings: Settings, version: float) -> VectorIndex:
    """Load the vector index. ``version`` changes when it is rebuilt."""
    return load_or_build_index(_settings)


@st.cache_resource(show_spinner=False)
def get_chat_model(_settings: Settings, model_id: str):  # noqa: ANN201
    """Build the chat model once per model id."""
    return build_chat_model(_settings)


@st.cache_data
def get_topics() -> list[Topic]:
    """Load the advisory topic catalog."""
    return load_catalog()


@st.cache_resource(show_spinner=False)
def get_signal_store(
    _settings: Settings, version: float
) -> SignalStore | None:
    """Load the corpus analytics. ``version`` changes when rebuilt."""
    return load_signals(_settings)


def signals_version(settings: Settings) -> float:
    """Modification time of the analytics, used as a cache key."""
    path = settings.analytics_dir / "meta.json"
    return path.stat().st_mtime if path.exists() else 0.0


def index_version(settings: Settings) -> float:
    """Modification time of the index, used as a cache key."""
    path = settings.index_dir / "meta.json"
    return path.stat().st_mtime if path.exists() else 0.0


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
def remember_failure(ticker: str, exc: Exception, model: str) -> None:
    """Store a failure so it is shown at the top of the next page run."""
    st.session_state["generation_error"] = {
        "ticker": ticker,
        "summary": explain_llm_error(exc, model),
        "detail": str(exc),
    }


def run_generation(
    ticker: str, settings: Settings, topics: list[Topic]
) -> None:
    """Run the agent for one company and save the result.

    A failure is stored in the session and shown at the top of the
    page, outside the progress box, so the reason is never hidden.
    """
    st.session_state.pop("generation_error", None)
    with st.status(
        f"Researching the filing with {settings.llm_model}. On the free "
        "model tier this takes about 3 to 6 minutes.",
        expanded=True,
    ) as status:
        try:
            st.write("Loading the filing index...")
            index = get_index(settings, index_version(settings))
            st.write("Agent is searching the 10-K and saving evidence...")
            result = generate_brief(
                ticker,
                settings,
                filing_index=index,
                chat_model=get_chat_model(settings, settings.llm_model),
                topics=topics,
            )
            save_brief(result, topics, settings.briefs_dir)
        except Exception as exc:  # noqa: BLE001 - show any failure in the UI
            status.update(
                label="Generation failed", state="error", expanded=False
            )
            remember_failure(ticker, exc, settings.llm_model)
            return
        status.update(label="Brief ready", state="complete")
    st.rerun()


def run_redraft(
    result: BriefResult, settings: Settings, topics: list[Topic]
) -> None:
    """Rewrite a saved brief's emails; the research is not repeated.

    The outcome (a time, or the reason it failed) is left in the
    session for the email tab to show beside its button.
    """
    ticker = result.company["ticker"]
    error = ""
    try:
        updated = redraft_emails(
            result,
            settings,
            chat_model=get_chat_model(settings, settings.llm_model),
            topics=topics,
        )
        save_brief(updated, topics, settings.briefs_dir)
    except Exception as exc:  # noqa: BLE001 - show any failure in the UI
        error = explain_llm_error(exc, settings.llm_model) or (
            f"New drafts could not be written: {exc}"
        )
    st.session_state["redraft_outcome"] = {
        "ticker": ticker,
        "error": error,
        "time": datetime.now().strftime("%H:%M:%S"),
        # Tells the email tab to load the new text into its boxes.
        "refresh_boxes": not error,
    }
    st.rerun()


def show_generation_error(ticker: str) -> None:
    """Explain why the last model call for this company failed."""
    failure = st.session_state.get("generation_error")
    if not failure or failure["ticker"] != ticker:
        return
    st.error(
        failure["summary"] or f"Generation failed: {failure['detail']}",
        icon=":material/error:",
    )
    if failure["summary"]:
        with st.expander("Technical details"):
            st.code(failure["detail"], language=None, wrap_lines=True)


def run_ingestion(query: str, settings: Settings) -> None:
    """Download and index a new company."""
    with st.status(f"Adding {query}...", expanded=True) as status:
        try:
            st.write("Downloading 10-K filings from SEC EDGAR...")
            report = ingest_companies([query], settings)
            if report.failures:
                reason = "; ".join(report.failures.values())
                status.update(label="Could not add company", state="error")
                st.error(reason)
                return
            st.write("Embedding and indexing the new filings...")
            get_index.clear()
            get_index(settings, -1.0)
        except Exception as exc:  # noqa: BLE001 - show any failure in the UI
            status.update(label="Could not add company", state="error")
            st.error(str(exc))
            return
        status.update(label="Company added", state="complete")
    get_index.clear()
    st.rerun()


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def apply_link_parameters(labels: dict[str, str]) -> None:
    """Open the view and company named in the page address, if any.

    Lets a page be bookmarked or shared, for example
    ``?view=Portfolio`` or ``?company=MSFT``. Applied once per
    session, so later clicks in the sidebar are not overridden.
    """
    if st.session_state.get("link_applied"):
        return
    st.session_state["link_applied"] = True
    view = st.query_params.get("view", "").title()
    company = st.query_params.get("company", "").upper()
    if view in VIEWS:
        st.session_state["view"] = view
    if company in labels:
        st.session_state["company"] = company


def sidebar(base: Settings, labels: dict[str, str]) -> dict:
    """Draw the sidebar and return what the user chose."""
    choice: dict = {"ticker": None}
    with st.sidebar:
        st.header(":material/fact_check: Account Brief")
        st.caption(
            "Evidence-cited sales briefs from SEC 10-K filings. Every "
            "claim links to its source."
        )
        st.session_state.setdefault("view", VIEWS[0])
        choice["view"] = st.segmented_control(
            "View",
            VIEWS,
            key="view",
            label_visibility="collapsed",
            width="stretch",
        )
        if labels:
            choice["ticker"] = st.selectbox(
                "Company", list(labels), format_func=labels.get, key="company"
            )
        choice["generate"] = st.button(
            "Generate new brief",
            type="primary",
            disabled=not labels,
            icon=":material/auto_awesome:",
            width="stretch",
        )
        st.caption(
            "Takes about 3 to 6 minutes on the free model tier, which "
            "also allows only a few briefs per day."
        )

        with st.expander("Add a company", icon=":material/add_business:"):
            with st.form("add_company", border=False):
                choice["query"] = st.text_input(
                    "Name or ticker", placeholder="e.g. Caterpillar or CAT"
                )
                choice["add"] = st.form_submit_button("Download and index")

        with st.expander("Settings", icon=":material/tune:"):
            choice["n_priorities"] = st.slider("Priorities per brief", 1, 5, 3)
            choice["retrieval_k"] = st.slider(
                "Passages per search", 1, 5, base.retrieval_k
            )
            models = list(dict.fromkeys([base.llm_model, *GROQ_MODELS]))
            if base.llm_provider != "groq":
                models = [base.llm_model]
            choice["llm_model"] = st.selectbox(
                "Model",
                models,
                help=(
                    "Each model has its own free daily allowance. If one "
                    "is used up, switch to another."
                ),
            )
            choice["keep_unverified"] = st.toggle(
                "Show unverified claims",
                value=False,
                help=(
                    "Off: claims whose quote is not found in the filing "
                    "are removed. On: they are kept and marked."
                ),
            )
        st.caption(f"Model: {choice['llm_model']} via {base.llm_provider}")
    return choice


def show_account(
    ticker: str,
    settings: Settings,
    topics: list[Topic],
    store: SignalStore | None,
    companies,  # noqa: ANN001 - DataFrame of indexed companies
) -> None:
    """One company: its saved brief, or an invitation to generate one."""
    show_generation_error(ticker)
    result = load_brief(settings.briefs_dir, ticker)
    if result is not None:
        show_result(
            result,
            topics,
            store,
            on_redraft=lambda: run_redraft(result, settings, topics),
        )
        return
    company = companies.set_index("ticker").loc[ticker]
    show_company_header(
        company["company"],
        ticker,
        company.get("industry"),
        "SEC Form 10-K",
    )
    st.info(
        "No saved brief for this company yet. Click **Generate new "
        "brief** in the sidebar."
    )
    if store is not None:
        st.header("Insights")
        show_insights(store, int(company["cik"]), topics)


def main() -> None:
    """Lay out the sidebar and the chosen view."""
    apply_theme()
    base = load_settings()
    topics = get_topics()
    companies = list_companies(base)
    labels = {
        row.ticker: f"{row.company} ({row.ticker})"
        for row in companies.itertuples()
    }
    apply_link_parameters(labels)
    choice = sidebar(base, labels)
    ticker = choice["ticker"]
    settings = replace(
        base,
        n_priorities=choice["n_priorities"],
        retrieval_k=choice["retrieval_k"],
        llm_model=choice["llm_model"],
        unverified_policy="flag" if choice["keep_unverified"] else "drop",
    )

    if choice["add"] and choice["query"].strip():
        run_ingestion(choice["query"].strip(), settings)
    if choice["generate"] and ticker:
        run_generation(ticker, settings, topics)

    if ticker is None:
        with hero("Getting started"):
            st.title("Account Brief Agent")
        st.info(
            "No companies are indexed yet. Use **Add a company** in the "
            'sidebar, or run `edgar-brief ingest "Microsoft"` followed '
            "by `edgar-brief index`."
        )
        return

    store = get_signal_store(settings, signals_version(settings))
    if choice["view"] == "Portfolio":
        show_portfolio(store, topics)
    else:
        show_account(ticker, settings, topics, store, companies)


main()
