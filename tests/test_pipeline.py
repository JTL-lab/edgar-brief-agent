"""End-to-end tests for full agent graph driven by a scripted model.

"End to end" means these tests run full pipeline for one company,
including researching the filing, writing a brief, every claim is
fact-checked, the email is drafted, and the report is produced.

The agent here is replaced by a stand-in that reads its replies from
a script (see ``ScriptedChatModel`` in ``conftest.py``) to test potential
failure modes (e.g. two invented quotes, a made-up advisory topic, a wrong
citation, an unsourced number in the email) so we can confirm that all are
caught.

The company is the invented "Acme Robotics" from ``conftest.py``.
"""

import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from edgar_brief import cli, pipeline
from edgar_brief.agent import repair_tool_call
from edgar_brief.catalog import load_catalog
from edgar_brief.pipeline import (
    CompanyNotIngestedError,
    build_index,
    generate_brief,
    index_is_current,
    lookup_company,
)
from edgar_brief.report import load_brief, render_markdown, save_brief
from edgar_brief.schemas import BriefResult
from tests.conftest import ScriptedChatModel, make_row

# A sentence that really is in Acme's invented filing...
REAL_QUOTE = "Cloud computing costs rose sharply as we trained larger models"
# ...and one that is not
FAKE_QUOTE = "We plan to acquire three competitors next year"


def tool_call(name, args, call_id):
    """Build one scripted AI turn: "please use this tool with these inputs"."""
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def brief_args(passage_id):
    """The brief the pretend AI hands in as its final answer.

    It contains five claims, a mix of honest and dishonest on purpose:

    1. Overview: genuine quote.
    2. Overview: INVENTED quote ("clear leader in Europe").
    3. Priority "Rising cloud costs": genuine quote, real topic.
    4. Priority "Acquisitions": INVENTED quote and a made-up topic.
    5. Change since last year: genuine quote, but citing a passage id
       that does not exist ("wrong-id").

    expectec result:
     - verify claims 1, 3 and 5
     - reject claims 2 and 4
     - repair the citation on 5.
    """
    return {
        "overview": [
            {
                "text": "Acme saw strong demand for warehouse automation.",
                "evidence_quote": "driven by demand for warehouse automation",
                "passage_id": passage_id,
            },
            {
                "text": "Acme is the market leader in Europe.",
                "evidence_quote": "We are the clear leader in Europe",
                "passage_id": passage_id,
            },
        ],
        "priorities": [
            {
                "title": "Rising cloud costs",
                "text": "Model training is squeezing gross margin.",
                "evidence_quote": REAL_QUOTE,
                "passage_id": passage_id,
                "recommended_topic_ids": ["cloud-cost"],
                "topic_rationale": "FinOps addresses cloud spend.",
            },
            {
                "title": "Acquisitions",
                "text": "Growth through deals.",
                "evidence_quote": FAKE_QUOTE,
                "passage_id": passage_id,
                "recommended_topic_ids": ["made-up-topic"],
                "topic_rationale": "Integration support.",
            },
        ],
        "changes_since_last_year": [
            {
                "text": "Cloud cost is a new pressure on margin.",
                "evidence_quote": "reducing gross margin by two points",
                "passage_id": "wrong-id",
            }
        ],
        "recipient_role": "Chief Financial Officer",
    }


# The email the pretend AI writes. It mentions three numbers: 2025 (the
# fiscal year) and 20 (minutes) are expected, but "30%" has no source
# anywhere in the evidence and should be flagged.
EMAIL_REPLY = AIMessage(
    content=(
        "Subject: Your cloud costs\n\nIn your fiscal year 2025 annual "
        "report you note margin pressure. Peers saved 30%. Could we talk "
        "for 20 minutes?\n\n[Your Name]"
    )
)


def scripted_model(passage_id):
    """The pretend AI's full script, five replies in order.

    1. Search the filing for cloud costs.
    2. Save a genuine quote as a note.
    3. Look up advisory topics.
    4. Hand in the brief described in ``brief_args``.
    5. Write the outreach email.
    """
    search = {"query": "cloud computing costs gross margin", "section": "mdna"}
    note = {"passage_id": passage_id, "quote": REAL_QUOTE, "shows": "Cost."}
    return ScriptedChatModel(
        responses=[
            tool_call("search_filing", search, "1"),
            tool_call("save_evidence", note, "2"),
            tool_call("search_advisory_topics", {"query": "cloud"}, "3"),
            tool_call("AccountBrief", brief_args(passage_id), "4"),
            EMAIL_REPLY,
        ]
    )


class PromptRecorder(ScriptedChatModel):
    """A pretend AI that also keeps a copy of what it was last told.

    Lets a test read the exact instructions the project sent.
    """

    prompts: list = []

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages[-1].content)
        return super()._generate(messages, *args, **kwargs)


@pytest.fixture
def mdna_id(filing_index):
    """The id of the Acme passage that talks about cloud computing costs.

    The script needs it so the pretend AI can cite a real passage.
    """
    records = filing_index.records
    match = records[records["text"].str.contains("Cloud computing costs")]
    return match["chunk_id"].iloc[0]


@pytest.fixture
def result(settings, filing_index, mdna_id):
    """The outcome of one complete run for Acme with the scripted AI.

    Several tests below inspect different parts of this same outcome.
    """
    return generate_brief(
        "ACME",
        settings,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )


def test_lookup_company_by_ticker_name_and_cik(filing_index):
    """A company can be picked by ticker, name, or SEC number.

    This is the lookup among companies already downloaded (as opposed
    to the SEC-wide search tested in ``test_companies.py``).

    What is checked:

    * A ticker works in any letter case ("acme").
    * A company name works ("Globex Bank").
    * The SEC id number works, and the answer lists the years
      available, newest first.
    * A company that has not been downloaded gives an error listing
      the ones that have (ACME, GBX).
    * An entry that fits more than one company (the letter "c") is
      refused as ambiguous instead of picking one at random.
    """
    records = filing_index.records
    assert lookup_company(records, "acme")["cik"] == 1
    assert lookup_company(records, "Globex Bank")["ticker"] == "GBX"
    info = lookup_company(records, 1)
    assert info["fiscal_years"] == [2025, 2024]
    with pytest.raises(CompanyNotIngestedError, match="ACME, GBX"):
        lookup_company(records, "Initech")
    with pytest.raises(CompanyNotIngestedError, match="several"):
        lookup_company(records, "c")


def test_every_claim_is_checked_and_unverified_ones_are_dropped(
    result, mdna_id
):
    """The headline test: invented claims are caught and removed.

    The pretend AI hands in five claims, two of them with invented
    quotes (see ``brief_args``).

    What is checked:

    * All five are fact-checked, and the verdicts are exactly as
      expected: the three genuine ones verified word for word, the two
      invented ones "unsupported" and marked as removed.
    * The share of verified claims is reported as 0.6 (3 out of 5).
    * The brief the user sees contains only the three verified claims:
      one overview point, one priority, one change.
    * The claim that cited a non-existent passage had its citation
      corrected to the right one and was given a link into the filing.
    * The made-up advisory topic is recorded as unknown.
    """
    assert [(c.kind, c.status, c.removed) for c in result.checks] == [
        ("overview", "verbatim", False),
        ("overview", "unsupported", True),
        ("priority", "verbatim", False),
        ("priority", "unsupported", True),
        ("change", "verbatim", False),
    ]
    assert result.grounded_share == 0.6

    # Only verified claims remain in the brief shown to the user.
    assert len(result.brief.overview) == 1
    assert [p.title for p in result.brief.priorities] == ["Rising cloud costs"]
    assert len(result.brief.changes_since_last_year) == 1

    # Claim 5 (position 4, counting from zero) cited "wrong-id".
    change = result.checks[4]
    assert change.citation_corrected and change.passage_id == mdna_id
    assert change.deep_link.startswith("https://www.sec.gov/Archives/1/2025#")
    assert result.checks[3].unknown_topic_ids == ["made-up-topic"]


def test_result_metadata_trace_and_round_trip(result, mdna_id):
    """A full record of the run is kept and survives being saved.

    What is checked:

    * The result names the company and lists the AI's research steps
      in order (search, save a note, look up topics).
    * It records how many notes were saved, which passages the AI was
      shown, and which rule was applied to unverified claims ("drop").
    * Converting the result to the format used for saving to a file,
      and then reading it back, gives an identical brief, identical
      fact-check results and identical email warnings.

    Why it matters: the saved file is what the demo app displays and
    what any later analysis would use, so nothing may be lost in it.
    """
    assert result.company["name"] == "Acme Robotics Inc"
    assert [call["tool"] for call in result.tool_calls] == [
        "search_filing",
        "save_evidence",
        "search_advisory_topics",
    ]
    assert result.metadata["evidence_saved"] == 1
    assert mdna_id in result.passages
    assert result.metadata["unverified_policy"] == "drop"

    # Save-format round trip: to text and back again.
    saved = json.loads(json.dumps(result.to_dict(), default=str))
    restored = BriefResult.from_dict(saved)
    assert restored.brief == result.brief
    assert restored.checks == result.checks
    assert restored.email_flags == result.email_flags


def test_email_is_built_from_verified_claims_only(
    settings, filing_index, mdna_id
):
    """The outreach email cannot repeat a claim that failed the check.

    The email is written after the fact-check, and the AI is given
    only one verified finding to build on.

    How: a recording version of the pretend AI lets us read the
    instructions it was sent for the email. The pretend AI gives the
    same short email every time it is asked, so the project asks once
    for a rewrite and then keeps what it has.

    What is checked:

    * The instructions name the company and the fiscal year, and are
      addressed to the executive who owns the recommended topic (for
      cloud costs, the Chief Information Officer).
    * They include the verified priority and its genuine quote.
    * They do not include the rejected "Growth through deals" claim or
      the made-up topic.
    * The rewrite request lists what was wrong with the first draft
      (it was too short).
    * In the finished email, the unsourced figure "30" is flagged for
      the seller to check. "2025" and "20" are not flagged, because
      the fiscal year and the meeting length are expected.
    * The greeting and sign-off are the placeholders the seller fills
      in, even though the pretend AI did not write a greeting.
    """
    model = PromptRecorder(responses=scripted_model(mdna_id).responses)
    model.prompts.clear()
    result = generate_brief(
        "ACME", settings, filing_index=filing_index, chat_model=model
    )
    # The last thing the AI was told is the request to improve the email,
    # which repeats the original email-writing instructions.
    email_prompt = model.prompts[-1]

    assert "Chief Information Officer at Acme Robotics Inc" in email_prompt
    assert "fiscal year 2025 annual report" in email_prompt
    assert "Model training is squeezing gross margin." in email_prompt
    assert REAL_QUOTE in email_prompt
    assert "Growth through deals" not in email_prompt  # dropped claim
    assert "made-up-topic" not in email_prompt
    assert "Too short" in email_prompt
    assert result.email.subject == "Your cloud costs"
    assert result.email.recipient_role == "Chief Information Officer"
    assert result.email.angle == "From the filing"
    assert result.email_flags == ["30"]  # 2025 and 20 are expected
    assert result.email.body.startswith("Hi [First Name],")
    assert result.email.body.endswith("[Your Name]")
    assert result.email_alternatives == []  # only one verified priority


def test_model_stops_seeing_old_search_results(
    settings, filing_index, mdna_id
):
    """Inside a real run, search results are put away after one turn.

    ``test_context.py`` checks this rule on its own; this test
    confirms it is actually switched on during a full run.

    How: a "spy" version of the pretend AI keeps a copy of everything
    it is shown at each turn.

    What is checked:

    * On the turn right after the search, the AI sees the full passage
      text.
    * One turn later, it sees only the short "Search results cleared"
      reminder, which still names the passage.
    * The fact-check still verifies the quote, because the project
      keeps its own complete copy of every passage.
    """
    seen: list[list] = []

    class Spy(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    model = Spy(responses=scripted_model(mdna_id).responses)
    result = generate_brief(
        "ACME", settings, filing_index=filing_index, chat_model=model
    )

    def search_output(messages):
        """Pick out the search results from what the AI was shown."""
        return next(m.content for m in messages if m.type == "tool")

    assert "Cloud computing costs" in search_output(seen[1])  # fresh
    assert "Search results cleared" in search_output(seen[2])  # one turn on
    assert mdna_id in search_output(seen[2])
    # The stored record is complete, so verification still works.
    assert result.checks[2].status == "verbatim"


def test_malformed_final_answer_is_retried(settings, filing_index, mdna_id):
    """If the AI garbles its final answer once, the project asks again.

    Guards against an error seen in a live run: several minutes of
    research were lost because the AI's final answer arrived garbled
    and the run simply stopped.

    How: this pretend AI fails once, with the same kind of error the
    real service gives, at the moment it should hand in the brief. On
    the second attempt it behaves normally.

    What is checked: the failure really happened, the run still
    finished with a proper brief, and the AI produced four research
    replies in total, meaning the failed attempt was repeated and not
    counted as a reply.
    """

    class FlakyOnce(ScriptedChatModel):
        failed: bool = False

        def _generate(self, messages, *args, **kwargs):
            # Reply number 3 (counting from zero) is the final answer.
            if self.calls == 3 and not self.failed:
                self.failed = True
                raise RuntimeError("400 tool_use_failed: Failed to parse")
            return super()._generate(messages, *args, **kwargs)

    model = FlakyOnce(responses=scripted_model(mdna_id).responses)
    result = generate_brief(
        "ACME", settings, filing_index=filing_index, chat_model=model
    )
    assert model.failed
    assert len(result.brief.priorities) == 1
    assert result.metadata["model_calls"] == 4


class ProviderError(Exception):
    """Mimics a provider's 400 error carrying the rejected generation.

    When the AI service rejects a garbled reply, its error message
    includes the text the AI actually wrote. This pretend error does
    the same, so the "repair" feature has something to work with.
    """

    def __init__(self, generation):
        super().__init__("400 tool_use_failed")
        self.body = {
            "error": {
                "code": "tool_use_failed",
                "failed_generation": generation,
            }
        }


def test_repair_tool_call_rules():
    """A slightly mislabelled AI answer is repaired; a broken one is not.

    Seen in a live run: the AI wrote a complete, correct brief but
    labelled it "name=AccountBrief" instead of "AccountBrief", and
    the service rejected it. The content was fine; only the label was
    wrong.

    What is checked:

    * That exact mistake is repaired: the label is corrected and the
      content is kept unchanged.
    * An answer that was cut off part-way is NOT repaired, because
      guessing the missing part would mean inventing content.
    * An answer whose label matches none of the known tools is NOT
      repaired.
    * An unrelated error (a timeout) is left alone.
    """
    names = ["search_filing", "save_evidence", "AccountBrief"]
    good = json.dumps({"name": "name=AccountBrief", "arguments": {"a": 1}})
    repaired = repair_tool_call(ProviderError(good), names)
    assert repaired.tool_calls[0]["name"] == "AccountBrief"
    assert repaired.tool_calls[0]["args"] == {"a": 1}

    truncated = good[:-5]  # the same answer with its ending cut off
    unknown = json.dumps({"name": "something_else", "arguments": {}})
    assert repair_tool_call(ProviderError(truncated), names) is None
    assert repair_tool_call(ProviderError(unknown), names) is None
    assert repair_tool_call(RuntimeError("timeout"), names) is None


def test_misnamed_final_answer_is_repaired_without_retry(
    settings, filing_index, mdna_id
):
    """In a full run, a mislabelled final answer is rescued.

    Same situation as the previous test, but inside a complete run.
    The pretend AI's final answer is rejected for its wrong label.

    What is checked: the run still finishes. The repaired brief goes
    through the normal fact-check (the genuine priority is verified,
    the invented one is removed), and the email is written as usual.
    A repaired answer gets no special treatment.

    Why repair instead of asking again: in the live run, asking again
    produced the same mistake each time, and each attempt costs time
    and part of the daily allowance.
    """
    generation = json.dumps(
        {"name": "name=AccountBrief", "arguments": brief_args(mdna_id)}
    )

    class MisnamesFinalAnswer(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            if self.calls == 3:
                self.calls += 1  # the scripted final answer is consumed
                raise ProviderError(generation)
            return super()._generate(messages, *args, **kwargs)

    model = MisnamesFinalAnswer(responses=scripted_model(mdna_id).responses)
    result = generate_brief(
        "ACME", settings, filing_index=filing_index, chat_model=model
    )
    assert [p.title for p in result.brief.priorities] == ["Rising cloud costs"]
    assert result.checks[2].status == "verbatim"
    assert result.email.subject == "Your cloud costs"


def test_flag_policy_keeps_unverified_claims(settings, filing_index, mdna_id):
    """The alternative setting keeps unverified claims but marks them.

    By default, claims that fail the check are removed. A user can
    choose instead to keep them and have them clearly marked, which is
    useful for seeing what the AI tried to say.

    What is checked, with that setting switched on:

    * Both priorities are still in the brief and nothing is marked as
      removed.
    * The report labels the unverified claim "NOT VERIFIED" in capital
      letters, and its citation number reads "[4, not verified]".
    * The made-up topic is shown as "not in catalog".
    """
    result = generate_brief(
        "ACME",
        replace(settings, unverified_policy="flag"),
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    assert len(result.brief.priorities) == 2
    assert not any(c.removed for c in result.checks)
    markdown = render_markdown(result, load_catalog())
    assert "NOT VERIFIED" in markdown
    assert "[4, not verified]" in markdown
    assert "made-up-topic (not in catalog)" in markdown


def test_report_cites_every_claim_and_lists_sources(result, tmp_path):
    """The finished report shows its sources and is honest about gaps.

    The report is the document a seller would actually read.

    What is checked:

    * The title names the company, and a summary line states that 3 of
      5 claims were backed by a quote and 2 were removed.
    * Every statement ends with a numbered citation that is a link
      into the SEC filing (checked for citations 1, 3 and 5).
    * The priority shows its quote, the part of the annual report it
      comes from, and the full name of the recommended topic.
    * A Sources section lists each citation with a link to open the
      filing at the quote, and notes the citation that was corrected.
    * A "Removed claims" section lists what was taken out.
    * The email section names the recipient (the executive who owns
      the recommended topic), says why the email leads with this
      finding, and warns about the unsourced figure "30".

    Saving and reopening is also checked:

    * The report is saved under the company's ticker.
    * Reopening the saved brief gives back the same brief.
    * Asking for a company with no saved brief gives "nothing".
    * A damaged or out-of-date saved file is treated as "nothing"
      instead of crashing, so it can simply be generated again.
    """
    topics = load_catalog()
    markdown = render_markdown(result, topics)

    assert "# Account Brief: Acme Robotics Inc (ACME)" in markdown
    assert "3 of 5 claims backed by a quote" in markdown
    assert "2 unverified claim(s) removed" in markdown
    # Inline numbered citations that link into the filing.
    assert "warehouse automation. [[1]](https://www.sec.gov/" in markdown
    assert "gross margin. [[3]](https://www.sec.gov/" in markdown
    assert "pressure on margin. [[5]](https://www.sec.gov/" in markdown
    assert f"> {REAL_QUOTE}" in markdown
    assert (
        "FY2025 10-K, Item 7 Management's Discussion and Analysis" in markdown
    )
    assert "Cloud Cost Optimization (FinOps)" in markdown
    # Sources section and transparency about removals.
    assert "**[3]** FY2025 10-K, Item 7" in markdown
    assert "Open the filing at this quote" in markdown
    assert "passage reference corrected automatically" in markdown
    assert "## Removed claims" in markdown
    assert "Acme is the market leader in Europe." in markdown
    assert "**To:** Chief Information Officer" in markdown
    assert "Why this angle (From the filing)" in markdown
    assert "these numbers are not in the cited evidence: 30" in markdown

    md_path, json_path = save_brief(result, topics, tmp_path)
    assert md_path.name == "ACME_brief.md"
    assert load_brief(tmp_path, "ACME").brief == result.brief
    assert load_brief(tmp_path, "NOPE") is None
    json_path.write_text('{"company": {}}')  # stale or corrupt file
    assert load_brief(tmp_path, "ACME") is None


def test_build_index_and_currency_check(settings, filings, embedder):
    """The project knows when its search index is out of date.

    The index is built from the downloaded filings. If new filings are
    added afterwards, the index must be rebuilt or the new company
    would be invisible to search.

    What is checked, step by step:

    1. With no filings downloaded, building an index gives a clear
       "file not found" error.
    2. Once filings exist but no index has been built, the index is
       reported as not up to date.
    3. After building, the index has at least one passage per filing
       section and is reported as up to date.
    4. After a new company is added to the filings, the index is
       reported as out of date again.
    """
    with pytest.raises(FileNotFoundError):
        build_index(settings, embedder)

    settings.filings_path.parent.mkdir(parents=True)
    filings.to_parquet(settings.filings_path, index=False)
    assert not index_is_current(settings)
    index = build_index(settings, embedder)
    assert len(index) >= len(filings)
    assert index_is_current(settings)

    # Add one more company's filing, as a new download would.
    extra = make_row(3, "NEW", "New Co", 2025, "business", "New company text.")
    filings.loc[len(filings)] = extra
    filings.to_parquet(settings.filings_path, index=False)
    assert not index_is_current(settings)


def test_cli_reports_missing_data_cleanly(monkeypatch, settings, capsys):
    """The command-line tool explains itself when there is no data.

    "CLI" is the command-line interface: the commands a user types in
    a terminal.

    What is checked: running the "index" command before any filings
    have been downloaded ends with a short, readable message ("No
    filings found") and the code 2, which this project uses to mean
    "something the user needs to fix first", and not with a wall of
    technical error text.
    """
    monkeypatch.setattr(cli, "load_settings", lambda **overrides: settings)
    assert cli.main(["index"]) == 2
    assert "No filings found" in capsys.readouterr().err


def test_cli_brief_command(
    monkeypatch, settings, filing_index, mdna_id, capsys
):
    """The "brief" command works from start to finish.

    What is checked: running the command a user would type for Acme
    (with the sample index and the scripted AI swapped in) finishes
    with the success code 0, prints the brief on screen, and saves the
    report file in the output folder.
    """
    monkeypatch.setattr(cli, "load_settings", lambda **overrides: settings)
    monkeypatch.setattr(
        pipeline, "load_or_build_index", lambda s: filing_index
    )
    monkeypatch.setattr(
        pipeline, "build_chat_model", lambda s: scripted_model(mdna_id)
    )
    assert cli.main(["brief", "ACME"]) == 0
    out = capsys.readouterr().out
    assert "# Account Brief: Acme Robotics Inc (ACME)" in out
    assert (settings.briefs_dir / "ACME_brief.md").exists()
