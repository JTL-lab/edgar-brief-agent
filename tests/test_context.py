"""Tests for keeping the AI's working memory within its size limit.

Background: the free AI service(s) used by this project only accepts
requests up to a certain token size for now. Passages from a filing 
are inherently long, so after a few searches the conversation will be 
too big to send.

In practice: search results are shown to the AI for one turn, 
then replaced by a one-line reminder. The notes are always kept.

These tests build small pretend conversations and check what the AI
would be shown. The conversations are made of:

* ``HumanMessage``: the request from the user.
* ``AIMessage``: the AI's turn, in which it asks to use a tool.
* ``ToolMessage``: what the tool sent back (for example search results).
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from edgar_brief.context import (
    PASSAGE_SEPARATOR,
    estimate_tokens,
    fit_messages,
)


def search_result(call_id, ids, words=200):
    """Build a pretend page of search results.

    Each passage is labelled with an id (such as "A-1") followed by 200
    filler words, so the page is realistically large. Passages are
    listed best match first, as the real search does.
    """
    blocks = [
        f"[passage_id: {i}] FY2025 | Item 1\n" + "word " * words for i in ids
    ]
    return ToolMessage(
        content=PASSAGE_SEPARATOR.join(blocks),
        name="search_filing",
        tool_call_id=call_id,
    )


def ai(call_id, name="search_filing"):
    """Build a pretend AI turn in which it asks to use one tool."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {"query": "q"}, "id": call_id}],
    )


def test_seen_search_results_become_stubs_and_notes_survive():
    """Old search results are put away; the AI's notes are kept.

    The pretend conversation: the AI searches the filing, saves a
    quote as a note, then looks up advisory topics.

    What is checked:

    * The search results, which the AI has already had a turn to read,
      are replaced by a short "Search results cleared" reminder.
    * The reminder still lists which passages were shown (A-1, A-2),
      so the AI can cite them or search again.
    * The reminder stays linked to the search that produced it (the AI
      service rejects a conversation where that link is broken).
    * The saved note and the topic results are passed through
      completely untouched.
    * The project's own full record of the conversation is not
      altered. Only the copy sent to the AI is shortened, so the later
      fact-check still has the full text.
    """
    note = ToolMessage(
        content="Saved as evidence 1.", name="save_evidence", tool_call_id="2"
    )
    topics = ToolMessage(
        content="[topic_id: cloud-cost] ...",
        name="search_advisory_topics",
        tool_call_id="3",
    )
    messages = [
        HumanMessage("brief Acme"),
        ai("1"),
        search_result("1", ["A-1", "A-2"]),
        ai("2", "save_evidence"),
        note,
        ai("3", "search_advisory_topics"),
        topics,
    ]
    # A budget of 10,000 is far more than needed, so nothing here is
    # removed for size; only the "already read" rule applies.
    fitted = fit_messages(messages, token_budget=10_000)

    assert "Search results cleared" in fitted[2].content
    assert "A-1, A-2" in fitted[2].content
    assert fitted[2].tool_call_id == "1"
    assert fitted[4] is note and fitted[6] is topics
    assert "word word" in messages[2].content  # input not modified


def test_fresh_results_are_visible_for_one_turn():
    """Brand-new search results are shown to the AI in full.

    What is checked: when search results have just arrived and the AI
    has not yet had a turn to read them, they are passed on exactly as
    they are. (If they were cleared straight away, the AI could never
    read anything.)
    """
    messages = [HumanMessage("go"), ai("1"), search_result("1", ["A-1"])]
    fitted = fit_messages(messages, token_budget=10_000)
    assert fitted[2].content == messages[2].content


def test_over_budget_fresh_results_lose_lowest_ranked_passages():
    """If new results are too big, the weakest matches are cut first.

    Here the AI ran two searches at once and got back six long
    passages, more than the size limit of 1,000 tokens allows.

    What is checked:

    * The conversation really is over the limit to begin with.
    * After trimming, it fits within the limit.
    * The best match from each search (A-1 and B-1) is still there.
    * At least one of the weakest matches (A-3 or B-3) has gone.
    * A note tells the AI that passages were left out, so it knows it
      can search again more narrowly.
    """
    messages = [
        HumanMessage("go"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_filing", "args": {}, "id": "1"},
                {"name": "search_filing", "args": {}, "id": "2"},
            ],
        ),
        search_result("1", ["A-1", "A-2", "A-3"]),
        search_result("2", ["B-1", "B-2", "B-3"]),
    ]
    budget = 1000
    assert estimate_tokens(messages) > budget
    fitted = fit_messages(messages, token_budget=budget)

    assert estimate_tokens(fitted) <= budget
    kept = fitted[2].content + fitted[3].content
    assert "A-1" in kept and "B-1" in kept  # top hits survive
    assert "A-3" not in kept or "B-3" not in kept
    assert "Further passages omitted" in kept


def test_never_trims_below_one_passage_and_terminates():
    """Trimming always leaves the AI at least one passage to read.

    This is an extreme case: the size limit is set to 1 token, which
    nothing could ever fit.

    What is checked: the trimming does not delete everything and does
    not get stuck trying forever. It stops once a single passage, the
    best match (A-1), is left.
    """
    messages = [
        HumanMessage("go"),
        ai("1"),
        search_result("1", ["A-1", "A-2"]),
    ]
    fitted = fit_messages(messages, token_budget=1)
    assert "A-1" in fitted[2].content and "A-2" not in fitted[2].content
