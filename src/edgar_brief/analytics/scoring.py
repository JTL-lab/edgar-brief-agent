"""Combine the signals into one priority score per company and topic.

The score is a weighted sum of three components, each expressed as a
percentile across the whole corpus. It is deliberately a transparent
formula and not a trained model: there are no labelled outcomes (such
as which topics led to a sale) to train on, and a seller must be able
to see why a topic ranks first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Component name -> feature column it is computed from.
COMPONENTS = {
    "emphasis": "share",
    "peer_gap": "peer_gap",
    "change": "changed_share",
}
DEFAULT_WEIGHTS = {"emphasis": 0.4, "peer_gap": 0.3, "change": 0.3}


def add_percentiles(features: pd.DataFrame) -> pd.DataFrame:
    """Add a 0-to-1 percentile column for each score component.

    The raw features have different units and long right tails.
    Percentile ranks put them on one scale and stop a single extreme
    value from dominating the sum. Ranks are taken over every company
    and topic, so 0.9 means "higher than 90% of all company-topic
    pairs in the corpus".
    """
    features = features.copy()
    for component, column in COMPONENTS.items():
        features[f"{component}_pct"] = features[column].rank(pct=True)
    return features


def score_topics(
    features: pd.DataFrame, weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """Score and rank topics within each company.

    Topics the company does not write about (share of zero) get no
    score, so a topic cannot rank highly only because peers ignore it.

    Args:
        features: One row per company and topic with the columns named
            in :data:`COMPONENTS`.
        weights: Component weights; normalised to sum to 1.

    Returns:
        ``features`` plus percentile columns, ``score`` (0 to 1, NaN
        for absent topics) and ``rank`` within the company (1 = top).
    """
    weights = weights or DEFAULT_WEIGHTS
    total = sum(weights.values())
    scored = add_percentiles(features)
    scored["score"] = sum(
        scored[f"{name}_pct"] * weight / total
        for name, weight in weights.items()
    )
    scored.loc[scored["share"] <= 0, "score"] = np.nan
    scored["rank"] = scored.groupby("cik")["score"].rank(
        ascending=False, method="first"
    )
    return scored


def weight_sensitivity(
    features: pd.DataFrame,
    *,
    top_n: int = 3,
    n_draws: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """How often each topic stays in the top ``top_n`` as weights vary.

    The weights are a judgement call, so the ranking should not hinge
    on them. Weights are drawn uniformly from all combinations that sum
    to 1 (a flat Dirichlet distribution) and the ranking is recomputed
    for each draw.

    Args:
        features: Same input as :func:`score_topics`.
        top_n: Size of the shortlist shown to the seller.
        n_draws: Number of random weightings.
        seed: Random seed, so the result is reproducible.

    Returns:
        Columns ``cik``, ``topic_id``, ``stability``: the share of
        draws in which the topic ranks in the company's top ``top_n``.
        A value near 1 means the topic is a priority however the
        components are weighted.
    """
    scored = add_percentiles(features)
    present = (scored["share"] > 0).to_numpy()
    components = scored[[f"{name}_pct" for name in COMPONENTS]].to_numpy()
    draws = np.random.default_rng(seed).dirichlet(
        np.ones(len(COMPONENTS)), size=n_draws
    )
    hits = np.zeros(len(scored))
    for weights in draws:
        score = pd.Series(
            np.where(present, components @ weights, np.nan),
            index=scored.index,
        )
        rank = score.groupby(scored["cik"]).rank(
            ascending=False, method="first"
        )
        hits += (rank <= top_n).to_numpy()
    return scored[["cik", "topic_id"]].assign(stability=hits / n_draws)
