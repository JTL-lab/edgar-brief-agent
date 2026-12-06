"""Run the analytics steps in order and store the results.

``build_signals`` is the only function that touches disk or the
embedding model; the modules it calls are pure functions over tables
and arrays, which keeps them easy to test.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from edgar_brief.analytics.change import (
    MODIFIED,
    NEW,
    change_summary,
    detect_changes,
    peer_match_similarity,
)
from edgar_brief.analytics.peers import benchmark, peer_groups
from edgar_brief.analytics.scoring import score_topics, weight_sensitivity
from edgar_brief.analytics.specificity import (
    add_specificity,
    weighted_specificity,
)
from edgar_brief.analytics.topics import (
    NO_TOPIC,
    assign_topics,
    embed_topics,
    standardize,
    topic_shares,
)
from edgar_brief.analytics.units import build_units
from edgar_brief.catalog import Topic, load_catalog
from edgar_brief.config import Settings
from edgar_brief.embeddings import Embedder
from edgar_brief.ingestion import load_filings

logger = logging.getLogger(__name__)

_TABLES = ("units", "topic_signals", "change_summary", "removed")


@dataclass
class SignalStore:
    """The analytics results.

    Attributes:
        units: One row per risk-section unit, with its topic and its
            change status against the previous year.
        topic_signals: One row per company and topic for the company's
            latest year: emphasis, peer comparison, change, score.
        change_summary: One row per compared filing.
        removed: Prior-year units with no counterpart a year later.
        meta: Settings and corpus statistics used for the run.
    """

    units: pd.DataFrame
    topic_signals: pd.DataFrame
    change_summary: pd.DataFrame
    removed: pd.DataFrame
    meta: dict[str, Any]

    def save(self, settings: Settings) -> None:
        """Write every table and the metadata to the analytics folder."""
        directory = settings.analytics_dir
        directory.mkdir(parents=True, exist_ok=True)
        for name in _TABLES:
            getattr(self, name).to_parquet(
                directory / f"{name}.parquet", index=False
            )
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=2))


def load_signals(settings: Settings) -> SignalStore | None:
    """Load stored analytics, or ``None`` if none have been built."""
    directory = settings.analytics_dir
    if not (directory / "meta.json").exists():
        return None
    tables = {
        name: pd.read_parquet(directory / f"{name}.parquet")
        for name in _TABLES
    }
    meta = json.loads((directory / "meta.json").read_text())
    return SignalStore(**tables, meta=meta)


def _latest(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows belonging to each company's most recent fiscal year."""
    newest = frame.groupby("cik")["fiscal_year"].transform("max")
    return frame[frame["fiscal_year"] == newest]


def _changed_shares(units: pd.DataFrame) -> pd.DataFrame:
    """Share of the latest filing that is new wording, per topic."""
    latest = _latest(units)
    total = latest.groupby("cik")["n_chars"].sum()
    changed = latest[latest["topic_id"] != NO_TOPIC].assign(
        new_chars=lambda f: f["n_chars"] * f["changed_fraction"].fillna(0)
    )
    chars = changed.groupby(["cik", "topic_id"])["new_chars"].sum()
    share = chars / total.reindex(chars.index.get_level_values("cik")).values
    return share.rename("changed_share").reset_index()


def _share_deltas(shares: pd.DataFrame) -> pd.DataFrame:
    """Change in topic share between the latest year and the one before."""
    ordered = shares.sort_values(["cik", "topic_id", "fiscal_year"])
    ordered["delta_share"] = ordered.groupby(["cik", "topic_id"])[
        "share"
    ].diff()
    return _latest(ordered)[["cik", "topic_id", "delta_share"]]


def _examples(units: pd.DataFrame) -> pd.DataFrame:
    """Pick one unit to illustrate each company-topic pair.

    A new or reworded unit is preferred, then the most
    company-specific one, since that is the text worth quoting.
    """
    latest = _latest(units)
    latest = latest[latest["topic_id"] != NO_TOPIC].assign(
        changed=lambda frame: frame["status"].isin([NEW, MODIFIED])
    )
    best = latest.sort_values(
        ["changed", "specificity"], ascending=False
    ).drop_duplicates(["cik", "topic_id"])
    return best[["cik", "topic_id", "unit_id"]].rename(
        columns={"unit_id": "example_unit_id"}
    )


def build_signals(
    settings: Settings,
    embedder: Embedder,
    topics: list[Topic] | None = None,
    universe: dict[str, list[str]] | None = None,
) -> SignalStore:
    """Compute and store every signal from the ingested filings.

    Args:
        settings: Paths and analytics thresholds.
        embedder: Embedding model (pass a cached one to avoid repeat
            work).
        topics: Advisory catalog; the bundled one if omitted.
        universe: Sector -> tickers for peer groups; the bundled one if
            omitted.

    Returns:
        The stored :class:`SignalStore`.

    Raises:
        FileNotFoundError: If no risk sections have been ingested.
    """
    topics = topics or load_catalog()
    topic_ids = [topic.id for topic in topics]
    filings = load_filings(settings.filings_path)
    units = build_units(
        filings,
        min_chars=settings.unit_min_chars,
        max_chars=settings.unit_max_chars,
    )
    if units.empty:
        raise FileNotFoundError(
            "No risk-factor sections found. Run `edgar-brief corpus` or "
            "`edgar-brief ingest <companies>` first."
        )
    logger.info("Embedding %d risk-section units", len(units))
    vectors = embedder.embed_documents(units["text"].tolist())

    # 1. Topic emphasis.
    z_scores, (mean, std) = standardize(
        vectors @ embed_topics(topics, embedder).T
    )
    units["topic_id"], units["topic_z"] = assign_topics(
        z_scores, topic_ids, min_z=settings.topic_min_z
    )
    shares = topic_shares(units, topic_ids)
    # How unlike other companies' wording each unit is.
    units = add_specificity(units, vectors)

    # 2. Peer comparison, on each company's latest year.
    groups = peer_groups(units, universe, min_peers=settings.min_peers)
    signals = benchmark(_latest(shares), groups)

    # 3. Change since the previous year.
    units, removed = detect_changes(
        units,
        vectors,
        match_threshold=settings.change_match_threshold,
        unchanged_threshold=settings.change_unchanged_threshold,
    )
    keys = ["cik", "topic_id"]
    signals = (
        signals.merge(_changed_shares(units), on=keys, how="left")
        .merge(_share_deltas(shares), on=keys, how="left")
        .merge(_examples(units), on=keys, how="left")
        .merge(
            weighted_specificity(
                _latest(units)[lambda f: f["topic_id"] != NO_TOPIC], keys
            ).reset_index(),
            on=keys,
            how="left",
        )
    )
    signals["changed_share"] = signals["changed_share"].fillna(0.0)

    # 4. Priority score, and how much it depends on the weights.
    signals = score_topics(signals)
    signals = signals.merge(
        weight_sensitivity(signals, top_n=settings.n_priorities), on=keys
    )
    names = units.drop_duplicates("cik")[["cik", "ticker", "company"]]
    signals = signals.merge(names, on="cik")

    reference = peer_match_similarity(units, vectors, groups)
    store = SignalStore(
        units=units,
        topic_signals=signals,
        change_summary=change_summary(units, removed),
        removed=removed,
        meta={
            "built_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            ),
            "embedding_model": embedder.name,
            "n_companies": int(units["cik"].nunique()),
            "n_filings": int(units.groupby(["cik", "fiscal_year"]).ngroups),
            "n_units": len(units),
            "shortlist_size": settings.n_priorities,
            "topic_min_z": settings.topic_min_z,
            "change_match_threshold": settings.change_match_threshold,
            "change_unchanged_threshold": settings.change_unchanged_threshold,
            "share_of_text_with_topic": float(
                units.loc[units["topic_id"] != NO_TOPIC, "n_chars"].sum()
                / units["n_chars"].sum()
            ),
            # Reference distribution for change_match_threshold.
            "peer_match_similarity_quantiles": {
                str(q): float(np.quantile(reference, q))
                for q in (0.5, 0.9, 0.95, 0.99)
            }
            if reference.size
            else {},
            "topic_similarity_mean": dict(
                zip(topic_ids, mean.tolist(), strict=True)
            ),
            "topic_similarity_std": dict(
                zip(topic_ids, std.tolist(), strict=True)
            ),
        },
    )
    store.save(settings)
    return store


def account_signals(
    store: SignalStore,
    cik: int,
    topics: list[Topic] | None = None,
    *,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return a company's highest-scoring topics as plain dictionaries.

    Args:
        store: Loaded analytics.
        cik: Company identifier.
        topics: Advisory catalog, for topic names.
        top_n: Number of topics to return.

    Returns:
        Signals ordered by rank; empty if the company is not in the
        analytics or has no topic above the threshold.
    """
    names = {topic.id: topic.name for topic in topics or load_catalog()}
    rows = store.topic_signals
    rows = rows[(rows["cik"] == cik) & rows["score"].notna()]
    rows = rows.sort_values("rank").head(top_n)
    prior = store.change_summary
    has_prior = bool(
        (
            (prior["cik"] == cik)
            & prior["fiscal_year"].isin(rows["fiscal_year"])
        ).any()
    )
    fields = [
        "topic_id",
        "fiscal_year",
        "share",
        "n_units",
        "peer_group",
        "n_peers",
        "peer_median",
        "peer_rank",
        "peer_percentile",
        "changed_share",
        "delta_share",
        "specificity",
        "score",
        "rank",
        "stability",
        "example_unit_id",
    ]
    signals = []
    for row in rows.reindex(columns=fields).to_dict("records"):
        row = {
            key: (
                None if isinstance(value, float) and np.isnan(value) else value
            )
            for key, value in row.items()
        }
        row["topic_name"] = names.get(row["topic_id"], row["topic_id"])
        row["has_prior_year"] = has_prior
        row["shortlist_size"] = store.meta.get("shortlist_size", 3)
        signals.append(row)
    return signals


def signal_for(
    topic_ids: list[str], signals: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return the best-ranked signal among a priority's topics, if any."""
    matches = [s for s in signals if s["topic_id"] in topic_ids]
    return min(matches, key=lambda s: s["rank"]) if matches else None


def describe_signal(signal: dict[str, Any]) -> str:
    """Describe one signal in a sentence a seller can repeat."""
    share = signal["share"]
    group_size = signal["n_peers"] + 1
    parts = [
        f"{share:.1%} of the FY{signal['fiscal_year']} risk section "
        f"(peer median {signal['peer_median']:.1%}; rank "
        f"{signal['peer_rank']} of {group_size} in "
        f"{signal['peer_group']})"
    ]
    if signal["has_prior_year"]:
        changed = signal["changed_share"] / share if share else 0.0
        parts.append(f"{changed:.0%} of that wording is new since last year")
    parts.append(
        f"priority score {signal['score']:.2f}, in the top "
        f"{signal['shortlist_size']} under {signal['stability']:.0%} of "
        "weightings"
    )
    return "; ".join(parts) + "."
