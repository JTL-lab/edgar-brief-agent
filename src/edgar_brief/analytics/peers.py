"""Compare a company's topic emphasis with its industry peers."""

from __future__ import annotations

import json
from importlib import resources

import numpy as np
import pandas as pd

ALL_COMPANIES = "All companies"


def load_universe() -> dict[str, list[str]]:
    """Load the bundled peer universe: sector name -> tickers.

    Sectors are curated by hand because SEC industry codes are too fine
    and too inconsistent for peer comparison (Microsoft and Oracle, for
    example, can carry different codes).
    """
    source = resources.files("edgar_brief").joinpath("data/peer_universe.json")
    return json.loads(source.read_text(encoding="utf-8"))


def peer_groups(
    companies: pd.DataFrame,
    universe: dict[str, list[str]] | None = None,
    *,
    min_peers: int = 4,
) -> pd.Series:
    """Assign every company to a peer group.

    Order of preference: the curated sector, then companies sharing the
    same SEC industry description, then the whole corpus. A group is
    used only if it gives the company at least ``min_peers`` peers,
    since a median of two or three companies says little.

    Args:
        companies: One row per company with ``cik``, ``ticker``,
            ``industry``.
        universe: Sector -> tickers; the bundled one if omitted.
        min_peers: Smallest number of other companies in a group.

    Returns:
        Group name indexed by ``cik``.
    """
    universe = load_universe() if universe is None else universe
    sector_of = {
        ticker: sector
        for sector, tickers in universe.items()
        for ticker in tickers
    }
    frame = companies.drop_duplicates("cik").set_index("cik")
    sector = frame["ticker"].map(sector_of)
    industry = frame["industry"]

    def usable(labels: pd.Series) -> pd.Series:
        sizes = labels.map(labels.value_counts())
        return labels.where(sizes > min_peers)

    return (
        usable(sector)
        .fillna(usable(industry))
        .fillna(ALL_COMPANIES)
        .rename("peer_group")
    )


def benchmark(shares: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Compare each company's topic share with its peer group.

    Peer statistics are leave-one-out: the company itself is excluded,
    so with a small group it cannot pull the benchmark towards its own
    value. The median is used instead of the mean because shares are
    skewed (most companies write little on a topic, a few write a lot).

    Args:
        shares: One row per company and topic with ``cik``,
            ``topic_id``, ``share`` (each company's latest year).
        groups: Peer group indexed by ``cik``.

    Returns:
        ``shares`` plus ``peer_group``, ``n_peers``, ``peer_median``,
        ``peer_gap`` (share minus median), ``peer_rank`` (1 = highest
        in the group, company included) and ``peer_percentile`` (share
        of peers with a lower value; ties count half).
    """
    frame = shares.merge(groups, left_on="cik", right_index=True)
    parts = []
    for (name, topic_id), group in frame.groupby(["peer_group", "topic_id"]):
        # A company with no sector or industry group is compared with
        # every other company, not only with the other leftovers.
        if name == ALL_COMPANIES:
            pool = frame[frame["topic_id"] == topic_id]
        else:
            pool = group
        ciks, values = pool["cik"].to_numpy(), pool["share"].to_numpy()
        rows = []
        for cik, share in zip(group["cik"], group["share"], strict=True):
            others = values[ciks != cik]
            lower = (others < share).sum()
            ties = (others == share).sum()
            rows.append(
                {
                    "n_peers": others.size,
                    "peer_median": np.median(others) if others.size else 0.0,
                    "peer_percentile": (lower + 0.5 * ties) / others.size
                    if others.size
                    else 0.0,
                    "peer_rank": int((others > share).sum()) + 1,
                }
            )
        parts.append(
            pd.concat(
                [group.reset_index(drop=True), pd.DataFrame(rows)], axis=1
            )
        )
    result = pd.concat(parts, ignore_index=True)
    result["peer_gap"] = result["share"] - result["peer_median"]
    return result
