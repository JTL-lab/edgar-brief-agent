"""Measure how company-specific each risk paragraph is.

Much of a risk section is boilerplate: wording that many companies
use almost unchanged ("our business could be harmed by general
economic conditions"). A paragraph that no other company comes close
to is more likely to describe something particular to this company,
which makes it a better opening for a conversation.

The measure needs no labels. For each paragraph it asks how similar
the closest paragraphs of *other* companies are.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Number of other companies whose closest paragraph is averaged. One
# would make the measure hinge on a single look-alike; a handful shows
# whether the wording is common.
NEAREST_COMPANIES = 5
# Paragraphs are ranked against others of similar length (this many
# equal-sized length bands). Embeddings of long passages sit closer to
# everything, so without this short paragraphs would look specific
# only because they are short.
LENGTH_BANDS = 10


def nearest_company_similarity(
    vectors: np.ndarray,
    company_ids: np.ndarray,
    *,
    k: int = NEAREST_COMPANIES,
    block_size: int = 1024,
) -> np.ndarray:
    """Mean similarity to the closest paragraph of the ``k`` nearest companies.

    For each paragraph, the best-matching paragraph of every other
    company is found, and the ``k`` highest of those values are
    averaged. Taking one value per company stops a company that repeats
    itself across years from counting several times.

    Args:
        vectors: Unit-normalised embeddings, one row per paragraph.
        company_ids: Company identifier for each row.
        k: Number of other companies to average over (fewer are used
            when the corpus is smaller).
        block_size: Rows compared at once, to bound memory.

    Returns:
        One value per paragraph, high for boilerplate. NaN when there
        is no other company to compare with.
    """
    company_ids = np.asarray(company_ids)
    # Sort columns by company so each company is one contiguous slice.
    order = np.argsort(company_ids, kind="stable")
    sorted_ids = company_ids[order]
    companies, starts = np.unique(sorted_ids, return_index=True)
    result = np.full(len(vectors), np.nan)
    if len(companies) < 2:
        return result
    k = min(k, len(companies) - 1)
    by_company = vectors[order].T
    own_column = np.searchsorted(companies, company_ids)

    for start in range(0, len(vectors), block_size):
        rows = slice(start, start + block_size)
        similarity = vectors[rows] @ by_company
        # Best match within each company: shape (rows, companies).
        best = np.maximum.reduceat(similarity, starts, axis=1)
        best[np.arange(best.shape[0]), own_column[rows]] = -np.inf
        top = np.partition(best, -k, axis=1)[:, -k:]
        result[rows] = top.mean(axis=1)
    return result


def add_specificity(units: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """Add ``peer_similarity`` and ``specificity`` to the unit table.

    ``specificity`` is the percentile rank of ``1 - peer_similarity``
    among paragraphs of similar length: 0.9 means the paragraph is
    less like other companies' text than 90% of comparable paragraphs.
    A rank is used because the raw similarities sit in a narrow band
    that is hard to read.

    Args:
        units: Unit table aligned row-for-row with ``vectors``.
        vectors: Unit-normalised embeddings.

    Returns:
        A copy of ``units`` with the two columns added.
    """
    units = units.copy()
    units["peer_similarity"] = nearest_company_similarity(
        vectors, units["cik"].to_numpy()
    )
    bands = min(LENGTH_BANDS, max(1, len(units) // 20))
    length_band = pd.qcut(
        units["n_chars"].rank(method="first"), bands, labels=False
    )
    units["specificity"] = (
        (1 - units["peer_similarity"]).groupby(length_band).rank(pct=True)
    )
    return units


def weighted_specificity(units: pd.DataFrame, by: list[str]) -> pd.Series:
    """Length-weighted mean specificity for each group of units.

    Weighting by length matches how topic shares are computed, so a
    long distinctive paragraph counts for more than a short one.
    """
    scored = units.dropna(subset=["specificity"])
    weighted = scored["specificity"] * scored["n_chars"]
    totals = scored.groupby(by)["n_chars"].sum()
    return (weighted.groupby([scored[c] for c in by]).sum() / totals).rename(
        "specificity"
    )


def company_specificity(units: pd.DataFrame) -> pd.Series:
    """Specificity of each company's latest risk section, by ``cik``."""
    newest = units.groupby("cik")["fiscal_year"].transform("max")
    return weighted_specificity(units[units["fiscal_year"] == newest], ["cik"])
