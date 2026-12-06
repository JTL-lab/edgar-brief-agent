"""Sanity checks for the topic assignment, without hand labels.

There is no labelled set of risk paragraphs yet, so the topic
threshold cannot be scored against ground truth. For a few topics,
though, a relevant paragraph almost always contains one of a handful
of unmistakable words ("cyber", "climate"). The share of assigned
units that contain such a word is a rough stand-in for precision.

It is a proxy, not a measurement: a keyword can appear in passing, and
a paragraph can be on topic without it. It is used to compare
thresholds, and should be replaced by hand labels when they exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edgar_brief.analytics.topics import NO_TOPIC, assign_topics

# Topic id -> regular expression that on-topic text nearly always matches.
KEYWORD_CHECKS = {
    "cybersecurity": r"cyber|security breach|ransomware|malware",
    "data-privacy": r"privacy|personal data|personal information|gdpr",
    "sustainability": r"climate|greenhouse|sustainab|emission|esg",
    "talent-strategy": r"personnel|talent|employees|workforce",
    "ai-governance": r"artificial intelligence|\bai\b",
    "geopolitical-risk": r"geopolit|tariff|sanction|trade|war\b",
    "ma-integration": r"acquisition|acquire|divest|merger",
    "supply-chain-resilience": r"supply chain|supplier|shortage",
}


def keyword_precision(
    units: pd.DataFrame,
    z_scores: np.ndarray,
    topic_ids: list[str],
    thresholds: list[float],
) -> pd.DataFrame:
    """Compare candidate thresholds on keyword precision and coverage.

    Args:
        units: Unit table with ``text`` and ``n_chars``.
        z_scores: Standardised topic similarity for the same rows.
        topic_ids: Topic id for each column of ``z_scores``.
        thresholds: Candidate values of ``min_z``.

    Returns:
        One row per threshold with ``precision`` (mean over the checked
        topics of the share of assigned units containing a keyword),
        ``coverage`` (share of all text assigned to any topic) and
        ``n_checked`` (assigned units behind the precision figure).
    """
    text = units["text"].str.lower()
    rows = []
    for threshold in thresholds:
        assigned = pd.Series(
            assign_topics(z_scores, topic_ids, min_z=threshold)[0],
            index=units.index,
        )
        per_topic, n_checked = [], 0
        for topic_id, pattern in KEYWORD_CHECKS.items():
            members = text[assigned == topic_id]
            if len(members):
                per_topic.append(members.str.contains(pattern).mean())
                n_checked += len(members)
        covered = units.loc[assigned != NO_TOPIC, "n_chars"].sum()
        rows.append(
            {
                "min_z": threshold,
                "precision": float(np.mean(per_topic)) if per_topic else 0.0,
                "coverage": float(covered / units["n_chars"].sum()),
                "n_checked": n_checked,
            }
        )
    return pd.DataFrame(rows)
