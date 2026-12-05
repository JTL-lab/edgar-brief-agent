"""Tests for chunking report sections into short passages.

An annual report section can run to tens of thousands of words, far
too much to search precisely or to hand to an AI model at once. The
project therefore cuts each section into short passages, called
chunks, and searches those instead.

These tests use the invented Acme and Globex filings from
``conftest.py``, cut with a deliberately tiny size limit (about 40
tokens, we assume a token is roughly three quarters of a word) so that 
even a few sentences produce several passages.
"""

from edgar_brief.chunking import build_splitter, chunk_filings, make_chunk_id


def test_chunk_ids_are_unique_and_readable(chunks):
    """Every passage gets its own id that a person can read.

    The id is what a citation points to, so two passages must never
    share one.

    What we check:

    * No id appears twice.
    * Ids follow the pattern company-year-section-number, for example
      ``ACME-2025-mdna-0003``, so anyone can tell at a glance where a
      passage came from.
    * The first passage of Acme's 2025 Business section exists under
      the id we would expect.
    """
    assert chunks["chunk_id"].is_unique
    assert make_chunk_id("ACME", 2025, "mdna", 3) == "ACME-2025-mdna-0003"
    assert "ACME-2025-business-0000" in set(chunks["chunk_id"])


def test_chunks_inherit_metadata_and_respect_size(chunks, filings):
    """Passages keep their source details and stay within the size limit.

    What we check:

    * Every company in the filings still appears among the passages.
    * Every passage carries the web address of the filing it came from
      (needed later to build a link back to the source).
    * No passage is longer than the limit. The limit is 40 tokens, and
      we allow a generous 4 characters per token, so 160 characters.
    * No passage is empty.
    """
    assert set(chunks["cik"]) == set(filings["cik"])
    assert chunks["filing_url"].notna().all()
    assert chunks["text"].str.len().max() <= 40 * 4
    assert (chunks["text"].str.len() > 0).all()


def test_no_text_is_lost(chunks, filings):
    """Cutting a section into passages does not drop any words.

    What we check: we take every word of Acme's Business section and
    confirm it can be found in at least one of the passages cut from
    that section.

    Why it matters: if cutting lost text, a fact in the filing could
    become impossible to find or cite.
    """
    business = filings[filings["section"] == "business"].iloc[0]
    pieces = chunks[
        (chunks["section"] == "business") & (chunks["cik"] == business["cik"])
    ]["text"]
    for word in business["text"].split():
        assert any(word in piece for piece in pieces)


def test_overlap_repeats_text_between_neighbours(filings):
    """Neighbouring passages can share a little text at the join.

    A sentence that falls right on a cut would otherwise be split in
    two, with neither half making sense alone. "Overlap" repeats the
    end of one passage at the start of the next to prevent that.

    What we check: with an overlap of 8 tokens switched on, the last
    word of the first passage also appears in the second passage.

    Note: the other tests in this file use an overlap of zero, which
    is why this one builds its own passages.
    """
    splitter = build_splitter(chunk_size_tokens=20, chunk_overlap_tokens=8)
    chunks = chunk_filings(filings.head(1), splitter)
    first, second = chunks["text"].iloc[0], chunks["text"].iloc[1]
    assert first.split()[-1] in second
