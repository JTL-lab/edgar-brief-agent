"""Views across all accounts, for a seller with many companies.

The per-company signals answer "what should I raise with this
account?". These functions turn the same table around to answer "which
accounts should I contact about this topic?". They only read stored
signals, so they are instant and involve no model.
"""

from __future__ import annotations

import pandas as pd

from edgar_brief.analytics.peers import ALL_COMPANIES
from edgar_brief.analytics.signals import SignalStore

ACCOUNT_COLUMNS = [
    "cik",
    "ticker",
    "company",
    "peer_group",
    "fiscal_year",
    "share",
    "peer_median",
    "peer_rank",
    "n_peers",
    "new_wording",
    "specificity",
    "score",
    "rank",
    "stability",
    "example_unit_id",
]


def _with_new_wording(signals: pd.DataFrame) -> pd.DataFrame:
    """Add the fraction of a topic's text that is new this year."""
    signals = signals.copy()
    signals["new_wording"] = (
        signals["changed_share"] / signals["share"].where(signals["share"] > 0)
    ).clip(upper=1.0)
    return signals


def rank_accounts(
    store: SignalStore,
    topic_id: str,
    *,
    sector: str | None = None,
) -> pd.DataFrame:
    """Rank every account for one advisory topic.

    Scores are comparable between companies because each component is
    a percentile over the whole corpus (see ``scoring.py``).

    Args:
        store: Loaded analytics.
        topic_id: Advisory topic to rank accounts for.
        sector: Keep only accounts in this peer group.

    Returns:
        One row per account that writes about the topic, best first,
        with :data:`ACCOUNT_COLUMNS`. ``rank`` is the topic's position
        among that account's own topics (1 = its top priority).
    """
    signals = store.topic_signals
    rows = signals[
        (signals["topic_id"] == topic_id) & signals["score"].notna()
    ]
    if sector:
        rows = rows[rows["peer_group"] == sector]
    rows = _with_new_wording(rows).sort_values("score", ascending=False)
    return rows.reindex(columns=ACCOUNT_COLUMNS).reset_index(drop=True)


def topic_overview(store: SignalStore, *, top_n: int = 3) -> pd.DataFrame:
    """Summarise each topic across the corpus.

    Returns:
        One row per topic with ``n_accounts`` (companies that write
        about it), ``n_top`` (companies where it is among their
        ``top_n`` topics) and ``median_share`` among all companies,
        ordered by ``n_top``.
    """
    signals = store.topic_signals
    grouped = signals.groupby("topic_id")
    overview = pd.DataFrame(
        {
            "n_accounts": grouped["share"].apply(lambda s: int((s > 0).sum())),
            "n_top": grouped["rank"].apply(lambda r: int((r <= top_n).sum())),
            "median_share": grouped["share"].median(),
        }
    )
    return overview.sort_values(
        ["n_top", "median_share"], ascending=False
    ).reset_index()


def sector_topic_shares(store: SignalStore) -> pd.DataFrame:
    """Median topic share for each sector, in long form.

    Companies outside every sector (the catch-all group) are left out:
    a median over a few unrelated companies describes no sector.

    Returns:
        Columns ``peer_group``, ``topic_id``, ``median_share``; the
        input for a sector-by-topic heat map.
    """
    signals = store.topic_signals
    return (
        signals[signals["peer_group"] != ALL_COMPANIES]
        .groupby(["peer_group", "topic_id"])["share"]
        .median()
        .rename("median_share")
        .reset_index()
    )


def sectors(store: SignalStore) -> list[str]:
    """Sector peer groups in the analytics, alphabetically."""
    groups = store.topic_signals["peer_group"].dropna().unique()
    return sorted(group for group in groups if group != ALL_COMPANIES)
