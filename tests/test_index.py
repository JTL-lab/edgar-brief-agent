"""Tests for the search index and the catalog of advisory topics.

The index is the project's search engine. It holds every passage from
the downloaded reports and, given a question, returns the passages most
related to it, each with a relevance score.

The topic catalog is a fixed list of advisory subjects (for example
"supply chain resilience") that a brief can recommend to a customer.
It is searched in the same way.

These tests use the invented Acme and Globex passages and the simple
word-matching stand-in for the real language model (see
``conftest.py``). 

Assumption: because the stand-in matches on shared words, the search 
phrases below reuse words from the passage they are meant to find.
"""

import pytest

from edgar_brief.catalog import build_topic_index, load_catalog
from edgar_brief.index import VectorIndex


def test_search_returns_most_relevant_passage(filing_index):
    """A search brings back the passage that is actually about the topic.

    What we check: searching for "cloud computing costs gross
    margin" returns, as its top result, a passage from the MD&A
    section, which is the only place the sample text discusses cloud
    costs and margin. The relevance score is a sensible number between
    0 and 1 (the tiny allowance above 1 is for rounding).
    """
    hits = filing_index.search("cloud computing costs gross margin", k=1)
    assert hits[0].record["section"] == "mdna"
    assert 0 < hits[0].score <= 1.0001


def test_filters_restrict_results(filing_index):
    """A search can be limited to one company, section and year.

    What we check:

    * Limiting the search to company number 2 (Globex Bank) returns
      only Globex passages, even though we ask for up to ten results
      and Acme's text also talks about risks.
    * Limiting to Acme's Risk Factors section for 2024 returns only
      passages from 2024.

    Why it matters: this is what stops a brief about one company from
    quoting another company's filing.
    """
    hits = filing_index.search("significant risks", k=10, filters={"cik": 2})
    assert hits and {hit.record["ticker"] for hit in hits} == {"GBX"}

    hits = filing_index.search(
        "risks",
        k=10,
        filters={"cik": 1, "section": "risk_factors", "fiscal_year": 2024},
    )
    assert {hit.record["fiscal_year"] for hit in hits} == {2024}


def test_none_filter_is_ignored_and_no_match_is_empty(filing_index):
    """Blank filters are ignored, and impossible ones return nothing.

    What we check:

    * A filter left blank (section = nothing) means "any section", so
      results still come back.
    * A filter that matches nothing (a company number that does not
      exist) returns an empty list instead of causing an error.
    """
    assert filing_index.search("risks", k=2, filters={"section": None})
    assert filing_index.search("risks", filters={"cik": 999}) == []


def test_scores_are_sorted(filing_index):
    """Results come back best match first.

    What we check: the relevance scores of the results are already in
    descending order, so the first result is always the strongest.
    """
    scores = [hit.score for hit in filing_index.search("automation", k=5)]
    assert scores == sorted(scores, reverse=True)


def test_save_and_load_round_trip(filing_index, embedder, tmp_path):
    """An index saved to disk works the same after being loaded back.

    Building the index is the slow step, so it is saved and reused.

    What we check: after saving and reloading, the index holds the
    same number of passages and returns the same results, in the same
    order, for the same question.
    """
    filing_index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path, embedder)
    query = "lidar sensor supplier"
    assert len(loaded) == len(filing_index)
    assert [h.record["chunk_id"] for h in loaded.search(query)] == [
        h.record["chunk_id"] for h in filing_index.search(query)
    ]


def test_load_rejects_wrong_embedder_or_missing_index(
    filing_index, embedder, tmp_path
):
    """Loading fails loudly when the saved index cannot be trusted.

    What we check:

    * Loading from a folder with no saved index gives a clear "file
      not found" error.
    * Loading an index with a different language model from the one
      that built it is refused, with a message telling the user to
      rebuild.

    Why it matters: each model describes text with its own numbers.
    Mixing two models would quietly return nonsense search results. 
    """
    with pytest.raises(FileNotFoundError):
        VectorIndex.load(tmp_path / "missing", embedder)
    filing_index.save(tmp_path)
    # Pretend the user switched to a different model after saving.
    embedder.name = "another-model"
    with pytest.raises(ValueError, match="Rebuild"):
        VectorIndex.load(tmp_path, embedder)


def test_catalog_is_well_formed():
    """The built-in list of advisory topics is complete and consistent.

    This checks the real catalog file shipped with the project.

    What we check:

    * There are at least 25 topics.
    * No two topics share the same id.
    * Every topic has a description of at least two sentences (we
      count full stops), because a one-line description gives the
      search too little to match against.
    """
    topics = load_catalog()
    assert len(topics) >= 25
    assert len({topic.id for topic in topics}) == len(topics)
    assert all(topic.description.count(".") >= 2 for topic in topics)


def test_topic_index_matches_by_meaning(embedder):
    """Describing a business problem finds the matching advisory topic.

    What we check: searching the catalog for "supplier disruption
    and logistics constraints" returns the supply chain resilience
    topic among its top three suggestions.
    """
    index = build_topic_index(load_catalog(), embedder)
    hits = index.search("supplier disruption and logistics constraints", k=3)
    assert "supply-chain-resilience" in [hit.record["id"] for hit in hits]
