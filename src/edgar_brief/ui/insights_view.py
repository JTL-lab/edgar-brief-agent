"""One company's corpus statistics: emphasis, peers, change."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from edgar_brief.analytics.signals import SignalStore, account_signals
from edgar_brief.analytics.specificity import company_specificity
from edgar_brief.catalog import Topic
from edgar_brief.ui.charts import bullet_chart
from edgar_brief.ui.theme import card


def new_wording(signal: dict[str, Any]) -> float | None:
    """Fraction of a topic's wording that is new, if a prior year exists."""
    if not signal["has_prior_year"] or not signal["share"]:
        return None
    return min(1.0, signal["changed_share"] / signal["share"])


def signal_facts(signal: dict[str, Any]) -> list[tuple[str, str]]:
    """A signal as short "value, label" pairs for display."""
    items = [
        (f"{signal['share']:.1%}", "of risk text"),
        (f"{signal['peer_median']:.1%}", "peer median"),
        (
            f"{signal['peer_rank']} of {signal['n_peers'] + 1}",
            f"in {signal['peer_group']}",
        ),
    ]
    fraction = new_wording(signal)
    if fraction is not None:
        items.append((f"{fraction:.0%}", "new wording"))
    return items


def _headline_metrics(store: SignalStore, cik: int, fiscal_year: int) -> None:
    """Company-level numbers: how much changed, how specific it is."""
    changes = store.change_summary
    own = changes[
        (changes["cik"] == cik) & (changes["fiscal_year"] == fiscal_year)
    ]
    cols = st.columns(4)
    if not own.empty:
        row = own.iloc[0]
        latest = changes[
            changes["fiscal_year"]
            == changes.groupby("cik")["fiscal_year"].transform("max")
        ]
        cols[0].metric(
            "Risk wording that is new",
            f"{row['change_intensity']:.0%}",
            help="Share of this year's risk section wording that was "
            "not in last year's filing.",
            border=True,
        )
        cols[1].metric(
            "Typical across all companies",
            f"{latest['change_intensity'].median():.0%}",
            border=True,
        )
        cols[2].metric(
            "Paragraphs removed", int(row["n_removed"]), border=True
        )
    if "specificity" in store.units:
        specificity = company_specificity(store.units)
        if cik in specificity.index:
            cols[3].metric(
                "Company-specific wording",
                f"{specificity.loc[cik]:.0%}",
                f"{specificity.loc[cik] - specificity.median():+.0%} vs "
                "typical",
                help="How unlike other companies' risk text this "
                "company's wording is, as a percentile. Low values "
                "mean mostly standard wording.",
                border=True,
            )


def _signal_table(signals: list[dict[str, Any]]) -> None:
    """The ranked topics with every number behind the ranking."""
    table = pd.DataFrame(
        {
            "Rank": [int(s["rank"]) for s in signals],
            "Topic": [s["topic_name"] for s in signals],
            "Share of risk text": [s["share"] for s in signals],
            "Peer median": [s["peer_median"] for s in signals],
            "Peer rank": [
                f"{s['peer_rank']} of {s['n_peers'] + 1}" for s in signals
            ],
            "New wording": [new_wording(s) for s in signals],
            "Specificity": [s.get("specificity") for s in signals],
            "Priority score": [s["score"] for s in signals],
            "Stable under reweighting": [s["stability"] for s in signals],
        }
    )
    shares = ["Share of risk text", "Peer median"]
    whole = ["New wording", "Specificity", "Stable under reweighting"]
    table[shares + whole] = table[shares + whole] * 100
    share = st.column_config.NumberColumn(format="%.1f%%")
    percent = st.column_config.NumberColumn(format="%.0f%%")
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Share of risk text": share,
            "Peer median": share,
            "New wording": percent,
            "Stable under reweighting": percent,
            "Specificity": st.column_config.ProgressColumn(
                format="%.0f%%",
                min_value=0,
                max_value=100,
                help="How company-specific the wording on this topic "
                "is (percentile among comparable paragraphs).",
            ),
            "Priority score": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def show_insights(
    store: SignalStore | None, cik: int, topics: list[Topic]
) -> None:
    """Show the corpus statistics for one company."""
    signals = account_signals(store, cik, topics, top_n=5) if store else []
    if not signals:
        st.info(
            "No corpus analytics for this company yet. Run `edgar-brief "
            "corpus` to download peer filings, then `edgar-brief analyze`."
        )
        return
    first = signals[0]
    meta = store.meta
    st.caption(
        f"Statistics on the FY{first['fiscal_year']} risk section, "
        f"compared with {first['n_peers']} peers in "
        f"{first['peer_group']}. Computed from {meta['n_filings']} "
        f"filings of {meta['n_companies']} companies with text "
        f"embeddings; no language model is involved. Built "
        f"{meta['built_at']}."
    )
    _headline_metrics(store, cik, first["fiscal_year"])

    with card("standout"):
        st.subheader("Where this company stands out")
        frame = pd.DataFrame(
            {
                "Topic": [s["topic_name"] for s in signals],
                "share": [s["share"] for s in signals],
                "peer_median": [s["peer_median"] for s in signals],
                "Peer rank": [
                    f"{s['peer_rank']} of {s['n_peers'] + 1}" for s in signals
                ],
            }
        )
        st.altair_chart(
            bullet_chart(frame, label="Topic", extra_tooltip=("Peer rank",)),
            width="stretch",
        )
        _signal_table(signals)

    st.subheader("Example passages")
    units = store.units.set_index("unit_id")
    for signal in signals:
        unit_id = signal["example_unit_id"]
        if unit_id not in units.index:
            continue
        unit = units.loc[unit_id]
        status = unit["status"] or "no prior year to compare"
        with st.expander(f"{signal['topic_name']} ({status})"):
            st.write(unit["text"])
            st.link_button(
                "Open the filing",
                unit["filing_url"],
                icon=":material/open_in_new:",
            )
