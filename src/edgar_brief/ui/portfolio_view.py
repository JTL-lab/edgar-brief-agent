"""All accounts for one topic: who to contact about what."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from edgar_brief.analytics.portfolio import (
    rank_accounts,
    sector_topic_shares,
    sectors,
    topic_overview,
)
from edgar_brief.analytics.signals import SignalStore
from edgar_brief.catalog import Topic
from edgar_brief.ui.charts import bullet_chart, sector_heatmap
from edgar_brief.ui.theme import card, display_name, hero

ALL_SECTORS = "All sectors"
CHART_ROWS = 12


def _open_account(ticker: str) -> None:
    """Button callback: switch to the account view for ``ticker``."""
    st.session_state["company"] = ticker
    st.session_state["view"] = "Account"


def _account_table(ranked: pd.DataFrame) -> str | None:
    """Show the ranking; return the ticker of the selected row, if any."""
    table = pd.DataFrame(
        {
            "Company": ranked["company"].map(display_name),
            "Ticker": ranked["ticker"],
            "Sector": ranked["peer_group"],
            "Priority score": ranked["score"],
            "Share of risk text": ranked["share"],
            "Peer median": ranked["peer_median"],
            "Peer rank": [
                f"{int(rank)} of {int(peers) + 1}"
                for rank, peers in zip(
                    ranked["peer_rank"], ranked["n_peers"], strict=True
                )
            ],
            "New wording": ranked["new_wording"],
            "Specificity": ranked["specificity"],
            "Rank for this account": ranked["rank"].astype(int),
        }
    )
    shares = ["Share of risk text", "Peer median"]
    whole = ["New wording", "Specificity"]
    table[shares + whole] = table[shares + whole] * 100
    share = st.column_config.NumberColumn(format="%.1f%%")
    percent = st.column_config.NumberColumn(format="%.0f%%")
    event = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="portfolio_table",
        column_config={
            "Priority score": st.column_config.ProgressColumn(
                format="%.2f", min_value=0, max_value=1
            ),
            "Share of risk text": share,
            "Peer median": share,
            "New wording": percent,
            "Specificity": percent,
            "Rank for this account": st.column_config.NumberColumn(
                help="Where this topic ranks among the account's own "
                "topics. 1 means it is the account's top priority."
            ),
        },
    )
    rows = event.selection.rows
    return table["Ticker"].iloc[rows[0]] if rows else None


def show_portfolio(store: SignalStore | None, topics: list[Topic]) -> None:
    """Rank every account for a chosen topic."""
    with hero("Portfolio"):
        st.title("Targeted Account Outreach by Topic")
        st.caption(
            "Pick an advisory topic to see the companies whose risk "
            "disclosures stress it most, relative to peers and to last "
            "year."
        )
    if store is None:
        st.info(
            "No corpus analytics yet. Run `edgar-brief corpus`, then "
            "`edgar-brief analyze`."
        )
        return

    names = {topic.id: topic.name for topic in topics}
    overview = topic_overview(store).set_index("topic_id")
    topic_ids = [t for t in overview.index if t in names]
    left, _ = st.columns([2, 3])
    topic_id = left.selectbox(
        "Advisory topic",
        topic_ids,
        format_func=lambda t: (
            f"{names[t]} (top-3 for {overview.loc[t, 'n_top']} accounts)"
        ),
        key="portfolio_topic",
    )
    sector = st.pills(
        "Sector",
        [ALL_SECTORS, *sectors(store)],
        default=ALL_SECTORS,
        key="portfolio_sector",
    )
    chosen_sector = None if sector in (None, ALL_SECTORS) else sector
    ranked = rank_accounts(store, topic_id, sector=chosen_sector)
    if ranked.empty:
        st.info("No account in this selection writes about this topic.")
        return

    cols = st.columns(3)
    cols[0].metric("Accounts that raise it", len(ranked), border=True)
    cols[1].metric(
        "Accounts where it is a top-3 topic",
        int((ranked["rank"] <= 3).sum()),
        border=True,
    )
    cols[2].metric(
        "Median share of risk text",
        f"{ranked['share'].median():.1%}",
        border=True,
    )

    with card("ranking"):
        st.subheader(f"Accounts ranked for {names[topic_id]}")
        top = ranked.head(CHART_ROWS).assign(
            Account=lambda f: (
                f["ticker"]
                + " · "
                + f["company"].map(display_name).str.slice(0, 28)
            )
        )
        st.altair_chart(
            bullet_chart(top, label="Account", value_name="This account"),
            width="stretch",
        )
        st.caption(
            f"The {len(top)} highest-scoring accounts. Bars show each "
            "account's share of risk text on the topic, and ticks show the "
            "median of its own peer group. You can select a row below to "
            "open its account!"
        )
        ticker = _account_table(ranked)
        if ticker:
            st.button(
                f"Open {ticker}",
                type="primary",
                icon=":material/arrow_forward:",
                on_click=_open_account,
                args=(ticker,),
            )

    with card("sectors"):
        st.subheader("How much each sector writes about each topic")
        shares = sector_topic_shares(store)
        shares = shares[shares["topic_id"].isin(topic_ids)]
        order = {topic: position for position, topic in enumerate(topic_ids)}
        frame = pd.DataFrame(
            {
                "Sector": shares["peer_group"],
                "Topic": shares["topic_id"].map(names),
                "Median share": shares["median_share"],
                "_order": shares["topic_id"].map(order),
            }
        ).sort_values("_order")
        st.altair_chart(
            sector_heatmap(frame.drop(columns="_order")), width="stretch"
        )
        st.caption(
            "Median share of the risk section on each topic, by sector. "
            "Topics are ordered by how many accounts have them among "
            "their top three."
        )
