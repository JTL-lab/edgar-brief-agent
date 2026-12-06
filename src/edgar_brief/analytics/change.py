"""Measure how a company's risk text changed since the previous year.

Each unit in the newer filing is paired with its most similar unit in
the older one. Matching on meaning (embedding similarity), not on
position, means a paragraph that was moved is still recognised.
"""

from __future__ import annotations

from difflib import SequenceMatcher

import numpy as np
import pandas as pd

UNCHANGED = "unchanged"
MODIFIED = "modified"
NEW = "new"


def _words(text: str) -> list[str]:
    return text.lower().split()


def word_similarity(a: str, b: str) -> float:
    """Share of words two texts have in common, in order (0 to 1)."""
    return SequenceMatcher(None, _words(a), _words(b), autojunk=False).ratio()


def classify_units(
    new_texts: list[str],
    old_texts: list[str],
    new_vectors: np.ndarray,
    old_vectors: np.ndarray,
    *,
    match_threshold: float,
    unchanged_threshold: float = 0.95,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Label each unit of the newer filing against the older filing.

    Two measures are used because they answer different questions.
    Embedding similarity decides whether a unit has a counterpart at
    all (same subject, possibly reworded). Word overlap then decides
    whether that counterpart was edited.

    Args:
        new_texts: Units of the newer filing.
        old_texts: Units of the older filing.
        new_vectors: Unit-length embeddings of ``new_texts``.
        old_vectors: Unit-length embeddings of ``old_texts``.
        match_threshold: Cosine similarity below which a unit has no
            counterpart and counts as new (or, for the old filing,
            removed).
        unchanged_threshold: Word overlap at or above which a matched
            pair counts as unchanged.

    Returns:
        ``(labels, removed)``. ``labels`` has one row per new unit with
        ``status``, ``match_index`` (row in the old filing),
        ``match_similarity`` and ``word_similarity``. ``removed`` is a
        boolean array over the old units.
    """
    similarity = new_vectors @ old_vectors.T
    match_index = similarity.argmax(axis=1)
    match_similarity = similarity.max(axis=1)

    statuses, overlaps = [], []
    for i, j in enumerate(match_index):
        if match_similarity[i] < match_threshold:
            statuses.append(NEW)
            overlaps.append(np.nan)
            continue
        overlap = word_similarity(new_texts[i], old_texts[j])
        overlaps.append(overlap)
        statuses.append(
            UNCHANGED if overlap >= unchanged_threshold else MODIFIED
        )
    labels = pd.DataFrame(
        {
            "status": statuses,
            "match_index": match_index,
            "match_similarity": match_similarity,
            "word_similarity": overlaps,
        }
    )
    removed = similarity.max(axis=0) < match_threshold
    return labels, removed


def detect_changes(
    units: pd.DataFrame,
    vectors: np.ndarray,
    *,
    match_threshold: float,
    unchanged_threshold: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label every unit against the same company's previous filing.

    Args:
        units: Unit table; row ``i`` corresponds to ``vectors[i]``.
        vectors: Unit embeddings.
        match_threshold: See :func:`classify_units`.
        unchanged_threshold: See :func:`classify_units`.

    Returns:
        ``(units, removed)``. ``units`` gains ``status`` (empty for a
        company's earliest year, which has nothing to compare with),
        ``match_unit_id``, ``match_similarity``, ``word_similarity``
        and ``changed_fraction``: the share of the unit's wording that
        is new (1 for a new unit, 1 minus word overlap for a matched
        one). The labels describe a unit; ``changed_fraction`` is what
        gets added up, because it has no cut-off: a paragraph with two
        words changed counts for little and a rewrite counts for a
        lot. ``removed`` lists prior-year units with no counterpart,
        tagged with the year they disappeared in
        (``removed_in``).
    """
    units = units.reset_index(drop=True).assign(
        status="",
        match_unit_id="",
        match_similarity=np.nan,
        word_similarity=np.nan,
        changed_fraction=np.nan,
    )
    removed_parts = []
    for _, company in units.groupby("cik"):
        years = sorted(company["fiscal_year"].unique())
        for older, newer in zip(years, years[1:], strict=False):
            old = company[company["fiscal_year"] == older]
            new = company[company["fiscal_year"] == newer]
            labels, removed = classify_units(
                new["text"].tolist(),
                old["text"].tolist(),
                vectors[new.index],
                vectors[old.index],
                match_threshold=match_threshold,
                unchanged_threshold=unchanged_threshold,
            )
            units.loc[new.index, "status"] = labels["status"].to_numpy()
            units.loc[new.index, "match_similarity"] = labels[
                "match_similarity"
            ].to_numpy()
            units.loc[new.index, "word_similarity"] = labels[
                "word_similarity"
            ].to_numpy()
            units.loc[new.index, "changed_fraction"] = (
                1.0 - labels["word_similarity"].fillna(0.0).to_numpy()
            )
            matched = labels["status"].to_numpy() != NEW
            match_ids = old["unit_id"].to_numpy()[labels["match_index"]]
            units.loc[new.index, "match_unit_id"] = np.where(
                matched, match_ids, ""
            )
            removed_parts.append(old[removed].assign(removed_in=newer))
    removed_units = (
        pd.concat(removed_parts, ignore_index=True)
        if removed_parts
        else units.head(0).assign(removed_in=pd.Series(dtype="int64"))
    )
    return units, removed_units


def change_summary(units: pd.DataFrame, removed: pd.DataFrame) -> pd.DataFrame:
    """Summarise change per company and year, weighted by characters.

    Returns:
        One row per compared filing with ``share_new``,
        ``share_modified``, ``share_unchanged`` (they sum to 1),
        ``change_intensity`` (share of the filing's wording that is
        new: the length-weighted mean of ``changed_fraction``) and
        ``n_removed``.
    """
    compared = units[units["status"] != ""]
    keys = ["cik", "ticker", "fiscal_year"]
    chars = compared.pivot_table(
        index=keys,
        columns="status",
        values="n_chars",
        aggfunc="sum",
        fill_value=0,
    ).reindex(columns=[NEW, MODIFIED, UNCHANGED], fill_value=0)
    summary = chars.div(chars.sum(axis=1), axis=0)
    summary.columns = [f"share_{name}" for name in summary.columns]
    weighted = compared["n_chars"] * compared["changed_fraction"]
    summary["change_intensity"] = (
        weighted.groupby([compared[key] for key in keys]).sum()
        / compared.groupby(keys)["n_chars"].sum()
    )
    n_removed = removed.groupby(["cik", "removed_in"]).size()
    summary = summary.reset_index()
    summary["n_removed"] = [
        int(n_removed.get((cik, year), 0))
        for cik, year in zip(
            summary["cik"], summary["fiscal_year"], strict=True
        )
    ]
    return summary


def peer_match_similarity(
    units: pd.DataFrame,
    vectors: np.ndarray,
    groups: pd.Series,
    *,
    sample: int = 4000,
    seed: int = 0,
) -> np.ndarray:
    """Best-match similarity between filings of *different* companies.

    This is the reference distribution for ``match_threshold``. Two
    peers in one industry write about the same subjects but never share
    a paragraph, so the similarity a unit reaches against a peer's
    filing is what "same subject, not the same paragraph" looks like. A
    genuine year-over-year counterpart should score above nearly all of
    these values.

    Args:
        units: Unit table; row ``i`` corresponds to ``vectors[i]``.
        vectors: Unit embeddings.
        groups: Peer group indexed by ``cik``.
        sample: Maximum number of similarities to return.
        seed: Random seed for the sample.

    Returns:
        Best-match similarities, one per sampled unit.
    """
    units = units.reset_index(drop=True)
    latest = units[
        units["fiscal_year"]
        == units.groupby("cik")["fiscal_year"].transform("max")
    ]
    by_group = latest.assign(group=latest["cik"].map(groups)).groupby("group")
    values = []
    for _, members in by_group:
        ciks = members["cik"].unique()
        for a, b in zip(ciks, np.roll(ciks, 1), strict=True):
            if a == b:
                continue
            rows_a = members.index[members["cik"] == a]
            rows_b = members.index[members["cik"] == b]
            values.append((vectors[rows_a] @ vectors[rows_b].T).max(axis=1))
    if not values:
        return np.array([])
    pooled = np.concatenate(values)
    rng = np.random.default_rng(seed)
    if pooled.size > sample:
        pooled = rng.choice(pooled, size=sample, replace=False)
    return pooled
