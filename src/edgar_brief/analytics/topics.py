"""Assign each unit to an advisory topic and measure topic emphasis.

This is zero-shot classification: no labelled training data, only the
similarity between a unit's embedding and each topic description's
embedding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edgar_brief.catalog import Topic
from edgar_brief.embeddings import Embedder

NO_TOPIC = ""  # unit matched no topic strongly enough


def embed_topics(topics: list[Topic], embedder: Embedder) -> np.ndarray:
    """Embed each topic as "name. description" (same text as retrieval)."""
    texts = [f"{topic.name}. {topic.description}" for topic in topics]
    return embedder.embed_documents(texts)


def standardize(
    similarity: np.ndarray, stats: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Convert raw cosine similarity to a z-score per topic.

    Raw similarities are not comparable between topics: a broad topic
    such as enterprise risk sits close to every risk paragraph, so
    picking the largest raw value would assign nearly everything to it.
    Standardising each topic's column asks a better question: is this
    unit unusually close to the topic compared with the rest of the
    corpus?

    Args:
        similarity: Shape ``(n_units, n_topics)``.
        stats: ``(mean, std)`` per topic from an earlier run, to score
            new units on the same scale. Computed from ``similarity``
            if omitted.

    Returns:
        ``(z_scores, (mean, std))``.
    """
    if stats is None:
        stats = (similarity.mean(axis=0), similarity.std(axis=0) + 1e-9)
    mean, std = stats
    return (similarity - mean) / std, stats


def assign_topics(
    z_scores: np.ndarray, topic_ids: list[str], *, min_z: float
) -> tuple[list[str], np.ndarray]:
    """Give each unit its best topic, or none if the match is weak.

    Args:
        z_scores: Standardised similarity, ``(n_units, n_topics)``.
        topic_ids: Topic id for each column.
        min_z: Smallest z-score that counts as a match. Units below it
            are left unassigned, because much of a risk section (tax,
            litigation, share price) is outside the catalog.

    Returns:
        ``(topic_id per unit, best z-score per unit)``.
    """
    best = z_scores.argmax(axis=1)
    best_z = z_scores[np.arange(len(z_scores)), best]
    assigned = [
        topic_ids[column] if z >= min_z else NO_TOPIC
        for column, z in zip(best, best_z, strict=True)
    ]
    return assigned, best_z


def topic_shares(units: pd.DataFrame, topic_ids: list[str]) -> pd.DataFrame:
    """Share of each filing's risk text devoted to each topic.

    Shares are weighted by characters, not unit counts, so one long
    discussion counts for more than a one-line mention. Every topic
    gets a row for every filing (zero if absent) so that peer
    statistics include the companies that do not mention a topic.

    Args:
        units: Unit table with a ``topic_id`` column.
        topic_ids: All catalog topic ids.

    Returns:
        Columns ``cik``, ``fiscal_year``, ``topic_id``, ``share``,
        ``n_units``.
    """
    keys = ["cik", "fiscal_year"]
    total = units.groupby(keys)["n_chars"].sum().rename("total_chars")
    by_topic = (
        units[units["topic_id"] != NO_TOPIC]
        .groupby([*keys, "topic_id"])
        .agg(chars=("n_chars", "sum"), n_units=("unit_id", "count"))
    )
    grid = pd.MultiIndex.from_tuples(
        [(*filing, topic) for filing in total.index for topic in topic_ids],
        names=[*keys, "topic_id"],
    )
    shares = by_topic.reindex(grid, fill_value=0).reset_index()
    shares = shares.merge(total.reset_index(), on=keys)
    shares["share"] = shares["chars"] / shares["total_chars"]
    return shares[[*keys, "topic_id", "share", "n_units"]]
