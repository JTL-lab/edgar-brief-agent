"""Tests for the agent's tools, the email writer, and the AI connection.

The AI agent cannot read a filing directly and instead uses three primary
"tools", which are effectively actions it can ask the project to perform:

* ``search_filing``: search the company's annual reports.
* ``save_evidence``: write down an exact quote as a note for later.
* ``search_advisory_topics``: look up advisory topics to recommend.

This file checks that each tool behaves safely and helpfully. It also
covers the small helper that drafts the outreach email, and the code
that connects to the AI service, including how errors from that
service are handled.

This test framework is set up so that no real agent or internet connection
is used. Searches run on the invented Acme and Globex passages from ``conftest.py``.
"""

import pytest
from langchain_core.messages import AIMessage

from edgar_brief.catalog import build_topic_index, load_catalog
from edgar_brief.llm import message_text
from edgar_brief.outreach import (
    DEFAULT_SUBJECT,
    draft_email,
    format_finding,
    parse_email,
)
from edgar_brief.tools import BriefSession, build_tools
from tests.conftest import ScriptedChatModel


@pytest.fixture
def session():
    """A fresh research session for Acme (company number 1).

    The session is the project's own record of one piece of research:
    which passages the AI was shown, which quotes it saved, and how
    many searches it has used.
    """
    return BriefSession(cik=1, company="Acme Robotics Inc")


@pytest.fixture
def tools(session, filing_index, embedder):
    """The three tools, set up for the Acme session, looked up by name."""
    topic_index = build_topic_index(load_catalog(), embedder)
    built = build_tools(session, filing_index, topic_index, retrieval_k=3)
    return {tool.name: tool for tool in built}


def test_tool_names_and_schemas(tools):
    """The AI is offered exactly the three intended tools.

    What is checked: the tools have the expected names, and the filing
    search accepts three inputs: what to search for, and optionally
    which section and which year. Notably there is no input for
    choosing a company. The company is fixed in advance, so the AI
    cannot wander into another company's filing.
    """
    assert list(tools) == [
        "search_filing",
        "save_evidence",
        "search_advisory_topics",
    ]
    assert set(tools["search_filing"].args) == {
        "query",
        "section",
        "fiscal_year",
    }


def test_search_filing_is_scoped_to_company_and_records_passages(
    tools, session
):
    """Searching only ever returns the company being researched.

    The search words here ("significant risks interest rates") are
    taken from the other company's text (Globex Bank), to try to tempt
    the search into returning it.

    What is checked:

    * Every result is labelled with an Acme passage id.
    * Nothing about Globex appears.
    * Every passage shown to the AI is recorded in the session, and
      all recorded passages belong to Acme. This record is what the
      fact-check later compares the AI's quotes against.
    """
    output = tools["search_filing"].invoke(
        {"query": "significant risks interest rates"}
    )
    assert "[passage_id: ACME-" in output
    assert "Globex" not in output
    assert session.passages
    assert all(p["cik"] == 1 for p in session.passages.values())
    assert all(pid in output for pid in session.passages)


def test_search_filing_filters_and_lenient_arguments(tools):
    """The search handles filters and imperfect requests gracefully.

    AI models do not always fill in a request perfectly, so the tool
    is forgiving where it safely can be and gives a clear message
    otherwise.

    What is checked:

    * Asking for fiscal year 2024 returns only 2024 passages.
    * A section left as empty text is treated as "any section".
    * A section name that does not exist gets a reply saying so, so
      the AI can correct itself.
    * A valid combination that has no text (Acme's 2024 MD&A, which
      the sample data lacks) gets a plain "no passages matched" reply.
    """
    search = tools["search_filing"]
    output = search.invoke({"query": "competition", "fiscal_year": 2024})
    assert "FY2024" in output and "FY2025" not in output
    assert "[passage_id" in search.invoke({"query": "risks", "section": ""})
    assert "Unknown section" in search.invoke(
        {"query": "x", "section": "item9"}
    )
    assert "No passages matched" in search.invoke(
        {"query": "x", "section": "mdna", "fiscal_year": 2024}
    )


def test_search_topics_records_seen_topics(tools, session):
    """Looking up advisory topics finds a relevant one and records it.

    What is checked: describing a cloud spending problem returns the
    cloud cost topic, labelled with its id, and the session notes that
    the AI has seen that topic.
    """
    output = tools["search_advisory_topics"].invoke(
        {"query": "cloud spending and vendor commitment management"}
    )
    assert "[topic_id: cloud-cost]" in output
    assert "cloud-cost" in session.topics_seen


def test_save_evidence_accepts_exact_quotes_only(tools, session):
    """The AI's notes may only contain exact quotes from the filing.

    This is the first line of defence against invented quotes: a bad
    quote is rejected at the moment the AI tries to write it down.

    What is checked. First the AI searches, so that a passage about
    the lidar supplier is on record. Then four attempts to save a note:

    1. A reworded version of the passage: refused, with a reminder
       that quotes must be word for word. The refusal also shows the
       nearest real sentence from the passage. This matters because
       the passage has usually been cleared from the AI's view by
       then; in a live run without this help, the AI could not retry
       and wasted its remaining searches.
    2. A quote of 61 words: refused as too long (the limit is 60).
    3. A quote attributed to a passage that does not exist: refused.

       After these three, nothing has been saved.

    4. A genuine quote (differing only in capital letters): accepted,
       numbered "evidence 1", and labelled with its year and section.
    """
    save = tools["save_evidence"]
    tools["search_filing"].invoke({"query": "lidar sensor supplier"})
    # Find the id of the passage that mentions lidar.
    passage_id = next(
        pid for pid, p in session.passages.items() if "lidar" in p["text"]
    )

    rejected = save.invoke(
        {
            "passage_id": passage_id,
            "quote": "relies on one vendor",
            "shows": "x",
        }
    )
    assert "Not saved" in rejected and "word for word" in rejected
    # The rejection quotes the passage's own closest sentence, so the
    # AI can copy it exactly without spending another search.
    assert "single supplier of lidar sensors" in rejected
    too_long = save.invoke(
        {"passage_id": passage_id, "quote": "word " * 61, "shows": "x"}
    )
    assert "too long" in too_long
    unknown = save.invoke({"passage_id": "nope", "quote": "q", "shows": "x"})
    assert "no passage with id" in unknown
    assert session.evidence == []

    saved = save.invoke(
        {
            "passage_id": passage_id,
            "quote": "a single supplier of LIDAR sensors",
            "shows": "Supplier concentration.",
        }
    )
    assert saved.startswith("Saved as evidence 1 from FY2025 Risk Factors")
    assert session.evidence[0]["passage_id"] == passage_id


def test_search_results_warn_that_they_will_be_cleared(tools):
    """Search results remind the AI to save quotes straight away.

    Search results are removed from the AI's view after one turn (see
    ``test_context.py``).

    What is checked: every page of results ends with an instruction to
    save evidence now, so the AI does not lose what it just read.
    """
    output = tools["search_filing"].invoke({"query": "risks"})
    assert "Call save_evidence now" in output


def test_search_budget_is_enforced(session, filing_index, embedder):
    """The AI gets a fixed number of searches and no more.

    Without a limit, an AI can keep searching indefinitely, using up
    time and the free daily allowance. Here the limit is set to 2 (the
    real default is 8).

    What is checked:

    * Each result says how much of the budget is used ("Search 1 of
      2", "Search 2 of 2").
    * A third search is refused: the reply says the limit is reached
      and contains no passages.
    * The session's count of searches stays at 2.
    """
    topic_index = build_topic_index(load_catalog(), embedder)
    search = build_tools(session, filing_index, topic_index, max_searches=2)[0]
    assert "[Search 1 of 2." in search.invoke({"query": "risks"})
    assert "[Search 2 of 2." in search.invoke({"query": "automation"})
    refused = search.invoke({"query": "cloud"})
    assert "Search limit reached" in refused and "[passage_id" not in refused
    assert session.searches == 2


def test_parse_email_variants():
    """The AI's email reply is split into a subject and a body.

    What is checked:

    * A reply that starts with a subject line (even one in bold) has
      that line taken as the subject.
    * A reply with no subject line is given a standard subject, and
      all of its text is kept as the body. Nothing is lost.
    """
    assert parse_email("**Subject:** Hi\n\nBody").subject == "Hi"
    plain = parse_email("Just a body\nwith two lines")
    assert plain.subject == DEFAULT_SUBJECT
    assert plain.body == "Just a body\nwith two lines"


def test_draft_email_prompt_contains_only_supplied_facts():
    """The email writer is given the verified facts and nothing else.

    The email is written by the AI in a separate step. To keep it
    honest, the instructions sent to the AI contain only the facts
    the project supplies.

    How: a "recorder" version of the pretend AI keeps a copy of the
    instructions it receives, so we can read them.

    What is checked: the instructions name the recipient and company,
    state the fiscal year (so the AI does not guess a year), and list
    the finding with its quote and the topic to recommend. The AI's
    scripted reply is also split correctly into subject and body.
    """
    seen = {}

    class Recorder(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen["prompt"] = messages[0].content
            return super()._generate(messages, *args, **kwargs)

    model = Recorder(responses=[AIMessage(content="Subject: S\n\nB")])
    email = draft_email(
        model,
        company="Acme",
        fiscal_year=2025,
        recipient_role="CFO",
        findings=[format_finding("Margin is under pressure.", "margin fell")],
        topics=["Pricing"],
    )
    assert email.subject == "S"
    assert "CFO at Acme" in seen["prompt"]
    assert "fiscal year 2025 annual report" in seen["prompt"]
    assert (
        '- Margin is under pressure. (Quote: "margin fell")' in seen["prompt"]
    )
    assert "- Pricing" in seen["prompt"]


def test_message_text_handles_block_content():
    """An AI reply is read correctly whichever format it arrives in.

    Some AI services return a reply as one piece of text; others
    return it as a list of pieces.

    What is checked: both forms come out as one plain piece of text.
    """
    blocks = AIMessage(
        content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    )
    assert message_text(blocks) == "ab"
    assert message_text("plain") == "plain"


def test_huggingface_model_accepts_forced_tool_use_with_many_tools(
    settings, tools
):
    """Guard against the first error seen in a live run.

    What happened: with the Hugging Face AI service, the very first
    real run crashed with "must provide exactly one tool". The agent
    tells the AI "you must use one of your tools" using the word
    "any", and that service only understands the word "required".

    What is checked: when the project connects to Hugging Face, the
    instruction is translated to "required", all three tools are still
    offered, and nothing is added when no such instruction is given.

    Assumption: only the request the project would send is checked. No
    request is actually sent (the token in the test settings is a
    dummy).
    """
    # Regression: create_agent binds several tools with tool_choice="any",
    # which the stock ChatHuggingFace rejects.
    from dataclasses import replace

    from edgar_brief.llm import build_chat_model

    model = build_chat_model(replace(settings, llm_provider="huggingface"))
    bound = model.bind_tools(list(tools.values()), tool_choice="any")
    assert bound.kwargs["tool_choice"] == "required"
    assert len(bound.kwargs["tools"]) == 3
    assert "tool_choice" not in model.bind_tools(list(tools.values())).kwargs


def test_missing_groq_key_gives_actionable_error(settings, monkeypatch):
    """A missing AI access key produces a clear instruction.

    The default AI service (Groq) needs a personal access key, stored
    in a setting called ``GROQ_API_KEY``.

    What is checked: with the key removed, the project stops with an
    error that names the missing setting, instead of an obscure
    failure from deep inside the connection code.
    """
    from edgar_brief.llm import MissingCredentialsError, build_chat_model

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(MissingCredentialsError, match="GROQ_API_KEY"):
        build_chat_model(settings)


def test_groq_model_is_built_from_settings(settings, monkeypatch):
    """The AI connection is set up according to the project settings.

    What is checked: with a (dummy) key present, the project creates a
    Groq connection that uses the model named in the settings and the
    configured limit on reply length. No request is sent.
    """
    from edgar_brief.llm import build_chat_model

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    model = build_chat_model(settings)
    assert type(model).__name__ == "ChatGroq"
    assert model.model_name == settings.llm_model
    assert model.max_tokens == settings.llm_max_tokens


def test_malformed_tool_call_errors_are_retryable():
    """The project recognises the kind of error worth trying again.

    Occasionally an AI garbles its own reply, and the service rejects
    it with an error mentioning "tool_use_failed". Asking again
    usually works. Other errors, such as a wrong access key, will fail
    the same way every time.

    What is checked: the garbled-reply error is recognised as worth
    retrying, and a wrong-key error is not.
    """
    from edgar_brief.agent import is_malformed_tool_call

    groq_error = RuntimeError(
        "Error code: 400 - {'code': 'tool_use_failed', 'message': "
        "'Failed to parse tool call arguments as JSON'}"
    )
    assert is_malformed_tool_call(groq_error)
    assert not is_malformed_tool_call(RuntimeError("401 invalid api key"))


def test_explain_llm_error_translates_free_tier_limits():
    """Technical errors from the AI service are put into plain English.

    The free AI service has usage limits, and its error messages are
    long and technical. The project translates the common ones into
    advice. The error texts below are modelled on real ones.

    What is checked:

    * Daily allowance used up: the explanation names the model, says
      the allowance is used up, suggests switching model, and passes
      on the waiting time the service suggested.
    * Too many requests in one minute: it says to wait and try again.
    * A single request that is too large: it names the setting to
      lower.
    * An unrelated error (a wrong key): no explanation is offered, so
      the original message is shown as it is and never mislabelled.
    """
    from edgar_brief.llm import explain_llm_error

    daily = RuntimeError(
        "Error code: 429 - Rate limit reached for model `m` on tokens per "
        "day (TPD): Limit 200000, Used 199052. Please try again in "
        "6m36.576s. 'code': 'rate_limit_exceeded'"
    )
    message = explain_llm_error(daily, "openai/gpt-oss-120b")
    assert "daily allowance for openai/gpt-oss-120b is used up" in message
    assert "Switch to another model" in message
    assert "6m36.576s" in message

    minute = RuntimeError("429 rate_limit_exceeded tokens per minute")
    assert "rate-limited right now" in explain_llm_error(minute, "m")
    too_large = RuntimeError("413 Request too large for model")
    assert "CONTEXT_TOKEN_BUDGET" in explain_llm_error(too_large, "m")
    assert explain_llm_error(RuntimeError("401 invalid key"), "m") is None


def test_repeated_search_shows_new_passages_first(
    session, filing_index, embedder
):
    """Asking the same question twice brings up passages not yet seen.

    Seen in live runs: the AI often repeats a search with almost the
    same words. If the same top passages came back each time, the
    repeat would teach it nothing and use up one of its few searches.

    What is checked, with two passages returned per search: the second
    identical search returns passages that were not in the first
    result (there are enough unseen Acme passages to fill it).
    """
    topic_index = build_topic_index(load_catalog(), embedder)
    search = build_tools(session, filing_index, topic_index, retrieval_k=2)[0]
    search.invoke({"query": "risks to the business"})
    first = set(session.passages)
    assert len(first) == 2

    output = search.invoke({"query": "risks to the business"})
    assert not any(passage_id in output for passage_id in first)
    assert len(session.passages) == 4
